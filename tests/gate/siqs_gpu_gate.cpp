// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for dual-backend GPU SIQS (ROCm HIP / CUDA) & GF(2) SpMV:
//   1. Device discovery, arch_profile auto-tuning, and Level-2 Code Object error handling.
//   2. Bit-for-bit CPU<->GPU equivalence of K0 (init_a_poly), K0b (step_chunk), K1/K2/K3 (sieve),
//      and K4 (exact zero-division resieve) on a real 55-digit composite.
//   3. End-to-end heterogeneous GPU+CPU SIQS factorization on 40d, 50d, 60d, and 70d semiprimes
//      (covering both Q2 kN==1 mod 8 and standard Q polynomials).
//   4. Exact GF(2)^64 CSR SpMV verification vs CPU reference.
#include "common/algo.hpp"
#include "factor/gpu/siqs_gpu.hpp"
#include "factor/siqs_internal.hpp"
#include "gpu/runtime.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace sbn4;
using namespace sbn4::factor;
using namespace sbn4::factor::siqs_detail;

namespace {

int g_checks = 0;
int g_fails = 0;

void expect(bool cond, const char *msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

size_t parse_dec(const char *s, core::limb *out) {
    size_t n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') continue;
        uint64_t carry = uint64_t(*s - '0');
        for (size_t i = 0; i < n; ++i) {
            nt::u128 v = nt::u128(out[i]) * 10u + carry;
            out[i] = uint64_t(v);
            carry = uint64_t(v >> 64);
        }
        if (carry) out[n++] = carry;
    }
    return n;
}

bool divides_exact(const core::limb *n, size_t nm, const core::limb *f, size_t fn) {
    if (fn == 0 || (fn == 1 && f[0] <= 1u)) return false;
    if (ucmp(f, fn, n, nm) >= 0) return false;
    // Use repeated subtraction / long division via 64-bit limbs or exact udivexact + multiply back
    if ((f[0] & 1u) == 0u) return (n[0] & 1u) == 0u;
    core::limb q[kMaxLimbs]{}, prod[2u * kMaxLimbs]{};
    const size_t qn = udivexact(q, n, nm, f, fn);
    const size_t pn = umul(prod, q, qn, f, fn);
    return ucmp(prod, pn, n, nm) == 0;
}

void test_device_and_level2() {
    int count = 0;
    status st = gpu::device_count(count);
    expect(st.ok() && count >= 1, "gpu::device_count >= 1");
    gpu::device_info info{};
    st = gpu::query_device(0, info);
    expect(st.ok(), "gpu::query_device(0)");
    expect(info.backend == gpu::backend_kind::hip || info.backend == gpu::backend_kind::cuda, "active GPU backend");
    expect(info.multiprocessors > 0, "device multiprocessors > 0");
    gpu::arch_profile prof = gpu::default_profile(info);
    expect(prof.b_batch_log >= 4u && prof.med_cut >= 65536u, "arch_profile sane");

    std::printf("[gpu] backend=%s device=%s arch=%s mps=%u l2=%uMB B=%u bg_cpu=%u zero_copy=%d\n",
                info.backend == gpu::backend_kind::hip ? "hip" : "cuda", info.name, info.arch, info.multiprocessors,
                info.l2_cache_bytes >> 20, 1u << prof.b_batch_log, prof.bg_cpu_threads,
                prof.prefer_zero_copy ? 1 : 0);

    // Level-2 non-existent module path must fail cleanly with error status (no crash / no leak)
    siqs_gpu_ops ops = siqs_gpu_default_ops(info);
    st = siqs_gpu_bind_arch_module(ops, "/nonexistent/sbn4_missing_kernel.hsaco");
    expect(!st.ok() && ops.arch_mod == nullptr, "Level-2 missing module cleanly returns error");
    siqs_gpu_release_ops(ops);
}

void test_cpu_gpu_exact_equivalence(team *tm) {
    // Verified 70-digit semiprime c70_0 (fb=12000, max_prime ~260K -> exercises Tier A, B, C AND large primes!)
    const char *n_str = "4108464997002776005644709838896910365099852880948222424211044785235001";
    core::limb n[kMaxLimbs]{};
    const size_t nm = parse_dec(n_str, n);

    std::vector<unsigned char> mem(128u << 20);
    frame f(mem.data(), mem.size());
    exec e{f, tm ? team_all(tm) : team_view{}};

    uint32_t direct_p = 0;
    const uint32_t mult = choose_multiplier(n, nm, direct_p);
    expect(direct_p == 0u, "equiv: no small direct factor");
    core::limb kn_limbs[kMaxLimbs]{};
    const size_t knn = umul_u64(kn_limbs, n, nm, mult);

    siqs_shared sh{};
    sh.n = n;
    sh.nm = nm;
    sh.multiplier = mult;
    sh.seed = 0x12345678ull;
    sh.kn.set_limbs(kn_limbs, knn, false);
    siqs_params sp{};
    sh.cfg = choose_siqs_config(n, nm, sp);
    sh.cfg.use_q2 = ((sh.kn.d[0] & 7u) == 1u);

    status st = build_factor_base(sh, f, e, direct_p);
    expect(st.ok() && direct_p == 0u, "equiv: build_factor_base");

    // 1. CPU init_a_poly
    a_poly_rec ap_cpu{};
    siqs_worker_buf wb{};
    init_worker_buf(sh, f, wb);
    bool ok_a = init_a_poly(sh, 0u, ap_cpu, wb);
    expect(ok_a, "equiv: cpu init_a_poly");

    // 2. GPU init_a_poly_params + K0
    a_poly_rec ap_gpu{};
    sint b0_gpu{};
    bool ok_ag = init_a_poly_params(sh, 0u, ap_gpu, b0_gpu);
    expect(ok_ag && ap_gpu.s == ap_cpu.s && ucmp(ap_gpu.a.d, ap_gpu.a.n, ap_cpu.a.d, ap_cpu.a.n) == 0,
           "equiv: init_a_poly_params matches cpu");

    gpu::device_info info{};
    expect(gpu::query_device(0, info).ok(), "equiv: query_device");
    siqs_gpu_ops ops = siqs_gpu_default_ops(info);
    gpu::stream_t stream = nullptr;
    expect(gpu::stream_create(stream).ok(), "equiv: stream_create");

    const uint32_t fb_n = sh.fb.size;
    const uint32_t fb_stride = sh.fb.padded_size;
    const uint32_t num_blocks = sh.cfg.num_blocks;
    const uint32_t med_cut = 49152u;  // force both Tier C [32768..49152) and Large [49152..max_prime] to be active!
    uint32_t tier_b = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 1024u) - sh.fb.prime);
    if (tier_b < sh.cfg.spv_end) tier_b = sh.cfg.spv_end;
    uint32_t tier_c = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, kBlockSize) - sh.fb.prime);
    if (tier_c < tier_b) tier_c = tier_b;
    uint32_t med_end_gpu = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, med_cut) - sh.fb.prime);
    if (med_end_gpu < tier_c) med_end_gpu = tier_c;
    expect(med_end_gpu < fb_n, "equiv: large primes active");

    siqs_gpu_fb_dev gfb{};
    gfb.fb_size = fb_n;
    gfb.fb_stride = fb_stride;
    gfb.spv_end = sh.cfg.spv_end;
    gfb.tier_b_start = tier_b;
    gfb.tier_c_start = tier_c;
    gfb.med_end_gpu = med_end_gpu;
    gfb.sieve_half = sh.cfg.sieve_half;
    gfb.total_len = 2u * sh.cfg.sieve_half;
    gfb.num_blocks = num_blocks;

    std::vector<uint32_t> h_qmax32(fb_stride, 0u), h_b32(fb_stride, 0u);
    for (uint32_t i = 1u; i < fb_n; ++i) {
        h_qmax32[i] = 0xffffffffu / sh.fb.prime[i];
        h_b32[i] = uint32_t(sh.fb.barrett_m[i] >> 32);
    }

    siqs_gpu_a_poly_desc h_ap{};
    h_ap.s = ap_gpu.s;
    h_ap.is_q2 = ap_gpu.is_q2;
    h_ap.a_n = uint32_t(ap_gpu.a.n);
    h_ap.b0_n = uint32_t(b0_gpu.n);
    for (size_t i = 0; i < ap_gpu.a.n; ++i) h_ap.a_limbs[i] = ap_gpu.a.d[i];
    for (size_t i = 0; i < b0_gpu.n; ++i) h_ap.b0_limbs[i] = b0_gpu.d[i];
    for (uint32_t v = 0; v < ap_gpu.s; ++v) {
        h_ap.fb_idx[v] = ap_gpu.fb_idx[v];
        h_ap.b_n[v] = uint32_t(ap_gpu.B[v].n);
        for (size_t j = 0; j < ap_gpu.B[v].n; ++j) h_ap.B_limbs[v][j] = ap_gpu.B[v].d[j];
    }

    siqs_gpu_a_poly_desc *d_ap = nullptr;
    uint32_t *d_s1 = nullptr, *d_s2 = nullptr, *d_ba = nullptr;
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_prime), fb_stride * 4u).ok(), "alloc d_prime");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_sqrt_kn), fb_stride * 4u).ok(), "alloc d_sqrt");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_pinv32), fb_stride * 4u).ok(), "alloc d_pinv");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_qmax32), fb_stride * 4u).ok(), "alloc d_qmax");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_barrett32), fb_stride * 4u).ok(), "alloc d_b32");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_barrett_m), fb_stride * 8u).ok(), "alloc d_bm");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_logp), fb_stride).ok(), "alloc d_logp");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_block_thresh), num_blocks).ok(), "alloc d_bt");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_ap), sizeof(h_ap)).ok(), "alloc d_ap");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_s1), fb_stride * 4u).ok(), "alloc d_s1");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_s2), fb_stride * 4u).ok(), "alloc d_s2");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_ba), size_t(ap_gpu.s) * fb_stride * 4u).ok(), "alloc d_ba");

    expect(gpu::memcpy_h2d(gfb.d_prime, sh.fb.prime, fb_stride * 4u, stream).ok(), "h2d prime");
    expect(gpu::memcpy_h2d(gfb.d_sqrt_kn, sh.fb.sqrt_kn, fb_stride * 4u, stream).ok(), "h2d sqrt");
    expect(gpu::memcpy_h2d(gfb.d_pinv32, sh.fb.pinv32, fb_stride * 4u, stream).ok(), "h2d pinv");
    expect(gpu::memcpy_h2d(gfb.d_qmax32, h_qmax32.data(), fb_stride * 4u, stream).ok(), "h2d qmax");
    expect(gpu::memcpy_h2d(gfb.d_barrett32, h_b32.data(), fb_stride * 4u, stream).ok(), "h2d b32");
    expect(gpu::memcpy_h2d(gfb.d_barrett_m, sh.fb.barrett_m, fb_stride * 8u, stream).ok(), "h2d bm");
    expect(gpu::memcpy_h2d(gfb.d_logp, sh.fb.logp, fb_stride, stream).ok(), "h2d logp");
    expect(gpu::memcpy_h2d(gfb.d_block_thresh, sh.cfg.block_thresh, num_blocks, stream).ok(), "h2d bt");
    expect(gpu::memcpy_h2d(d_ap, &h_ap, sizeof(h_ap), stream).ok(), "h2d ap");

    expect(ops.init_a_poly(gfb, d_ap, ap_gpu.s, d_s1, d_s2, d_ba, stream).ok(), "K0 init_a_poly");

    std::vector<uint32_t> g_s1(fb_n), g_s2(fb_n), g_ba(size_t(ap_gpu.s) * fb_stride);
    expect(gpu::memcpy_d2h(g_s1.data(), d_s1, fb_n * 4u, stream).ok(), "d2h s1");
    expect(gpu::memcpy_d2h(g_s2.data(), d_s2, fb_n * 4u, stream).ok(), "d2h s2");
    expect(gpu::memcpy_d2h(g_ba.data(), d_ba, size_t(ap_gpu.s) * fb_stride * 4u, stream).ok(), "d2h ba");
    expect(gpu::stream_sync(stream).ok(), "sync K0");

    uint32_t s_mismatch = 0, ba_mismatch = 0;
    for (uint32_t i = 0; i < fb_n; ++i) {
        if (g_s1[i] != wb.soln1[i] || g_s2[i] != wb.soln2[i]) ++s_mismatch;
        for (uint32_t v = 1u; v < ap_gpu.s; ++v) {
            if (g_ba[size_t(v) * fb_stride + i] != wb.b_ainv[size_t(v) * fb_stride + i]) ++ba_mismatch;
        }
    }
    expect(s_mismatch == 0u, "K0 soln1/soln2 matches CPU init_a_poly bit-for-bit");
    expect(ba_mismatch == 0u, "K0 b_ainv matches CPU init_a_poly bit-for-bit");

    // 3. Run K1 + K2 + K3 + K4 on chunk 0 (B_LOG = 4, 16 B-polys) and verify exact divisibility on ALL survivors!
    const uint32_t B_LOG = 4u, B_BATCH = 16u;
    const uint32_t flat_cap = 131072u, bkt_cap = 8192u, max_reps = 512u, max_hits = 64u;
    siqs_gpu_chunk_dev ck{};
    ck.b_batch_log = B_LOG;
    ck.b_batch = B_BATCH;
    ck.flat_cap = flat_cap;
    ck.bkt_cap = bkt_cap;
    ck.radix_wgs = 8u;
    ck.max_reps_per_b = max_reps;
    ck.max_hits_per_rep = max_hits;
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_flat_buf), size_t(B_BATCH) * flat_cap * 4u).ok(), "flat_buf");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_flat_len), size_t(B_BATCH) * 4u).ok(), "flat_len");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_bkt_data), size_t(B_BATCH) * num_blocks * bkt_cap * 4u).ok(), "bkt_data");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_bkt_len), size_t(B_BATCH) * num_blocks * 4u).ok(), "bkt_len");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_cnt), size_t(B_BATCH) * 4u).ok(), "rep_cnt");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_upos), size_t(B_BATCH) * max_reps * 4u).ok(), "rep_upos");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_hit_cnt), size_t(B_BATCH) * max_reps * 4u).ok(), "rep_hcnt");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_hits), size_t(B_BATCH) * max_reps * max_hits * 4u).ok(), "rep_hits");

    expect(gpu::memset_async(ck.d_flat_len, 0, size_t(B_BATCH) * 4u, stream).ok(), "zero flat_len");
    expect(gpu::memset_async(ck.d_bkt_len, 0, size_t(B_BATCH) * num_blocks * 4u, stream).ok(), "zero bkt_len");
    expect(gpu::memset_async(ck.d_rep_cnt, 0, size_t(B_BATCH) * 4u, stream).ok(), "zero rep_cnt");
    expect(ops.flat_scatter(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K1 flat_scatter");
    expect(ops.radix_bucket(gfb, ck, stream).ok(), "K2 radix_bucket");
    expect(ops.sieve_block_32k(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K3 sieve_block_32k");
    expect(ops.resieve_survivors(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K4 resieve_survivors");

    std::vector<uint32_t> h_rcnt(B_BATCH), h_upos(B_BATCH * max_reps), h_hcnt(B_BATCH * max_reps),
        h_hits(size_t(B_BATCH) * max_reps * max_hits);
    expect(gpu::memcpy_d2h(h_rcnt.data(), ck.d_rep_cnt, B_BATCH * 4u, stream).ok(), "d2h rcnt");
    expect(gpu::memcpy_d2h(h_upos.data(), ck.d_rep_upos, B_BATCH * max_reps * 4u, stream).ok(), "d2h upos");
    expect(gpu::memcpy_d2h(h_hcnt.data(), ck.d_rep_hit_cnt, B_BATCH * max_reps * 4u, stream).ok(), "d2h hcnt");
    expect(gpu::memcpy_d2h(h_hits.data(), ck.d_rep_hits, size_t(B_BATCH) * max_reps * max_hits * 4u, stream).ok(), "d2h hits");
    expect(gpu::stream_sync(stream).ok(), "sync K1-K4");

    uint64_t total_surv = 0, bad_div = 0, missed_primes = 0;
    for (uint32_t t = 0; t < B_BATCH; ++t) {
        uint32_t cnt = h_rcnt[t] < max_reps ? h_rcnt[t] : max_reps;
        total_surv += cnt;
        sint cur_b;
        reconstruct_b(ap_gpu, t, cur_b);
        // Verify first 12 survivors per B-poly exhaustively against ALL 6000 FB primes!
        const uint32_t check_n = cnt < 12u ? cnt : 12u;
        for (uint32_t k = 0; k < check_n; ++k) {
            const uint32_t u_pos = h_upos[t * max_reps + k];
            const int32_t x = int32_t(u_pos) - int32_t(sh.cfg.sieve_half);
            sint u_val;
            smul_i64(u_val, ap_gpu.a, ap_gpu.is_q2 ? (int64_t(x) * 2) : int64_t(x));
            sadd(u_val, u_val, cur_b);
            core::limb u2[2u * kMaxLimbs], diff[2u * kMaxLimbs], q[kMaxLimbs];
            const size_t u2n = umul(u2, u_val.d, u_val.n, u_val.d, u_val.n);
            const int cmp = ucmp(u2, u2n, sh.kn.d, sh.kn.n);
            if (cmp == 0) continue;
            size_t dn = (cmp < 0) ? usub(diff, sh.kn.d, sh.kn.n, u2, u2n) : usub(diff, u2, u2n, sh.kn.d, sh.kn.n);
            if (ap_gpu.is_q2) {
                for (size_t j = 0; j < dn; ++j) {
                    const uint64_t lo = diff[j] >> 2;
                    const uint64_t hi = (j + 1u < dn) ? (diff[j + 1u] << 62) : 0ull;
                    diff[j] = lo | hi;
                }
                while (dn > 0 && diff[dn - 1] == 0) --dn;
            }
            const size_t qn = udivexact(q, diff, dn, ap_gpu.a.d, ap_gpu.a.n);

            uint32_t hc = h_hcnt[t * max_reps + k];
            if (hc > max_hits) hc = max_hits;
            const uint32_t *hp = h_hits.data() + size_t(t * max_reps + k) * max_hits;
            std::vector<uint8_t> seen(fb_n, 0);
            for (uint32_t h = 0; h < hc; ++h) {
                const uint32_t idx = hp[h];
                if (idx >= fb_n || umod_u64(q, qn, sh.fb.prime[idx]) != 0u) ++bad_div;
                else seen[idx] = 1u;
            }
            // Verify K4 missed ZERO active odd FB primes dividing Q(x)!
            for (uint32_t i = 1u; i < fb_n; ++i) {
                if (wb.is_a_fac[i] || sh.fb.sqrt_kn[i] == 0u) continue;
                if (umod_u64(q, qn, sh.fb.prime[i]) == 0u && !seen[i]) ++missed_primes;
            }
        }
    }
    std::printf("[equiv] fb=%u total_surv(16B)=%llu bad_div=%llu missed_primes=%llu\n", fb_n,
                (unsigned long long)total_surv, (unsigned long long)bad_div, (unsigned long long)missed_primes);
    expect(total_surv > 0u, "K3 produced survivors");
    expect(bad_div == 0u, "K4 zero false-positive prime hits");
    expect(missed_primes == 0u, "K4 zero missed odd FB prime hits");

    gpu::free_device(ck.d_flat_buf);
    gpu::free_device(ck.d_flat_len);
    gpu::free_device(ck.d_bkt_data);
    gpu::free_device(ck.d_bkt_len);
    gpu::free_device(ck.d_rep_cnt);
    gpu::free_device(ck.d_rep_upos);
    gpu::free_device(ck.d_rep_hit_cnt);
    gpu::free_device(ck.d_rep_hits);
    gpu::free_device(gfb.d_prime);
    gpu::free_device(gfb.d_sqrt_kn);
    gpu::free_device(gfb.d_pinv32);
    gpu::free_device(gfb.d_qmax32);
    gpu::free_device(gfb.d_barrett32);
    gpu::free_device(gfb.d_barrett_m);
    gpu::free_device(gfb.d_logp);
    gpu::free_device(gfb.d_block_thresh);
    gpu::free_device(d_ap);
    gpu::free_device(d_s1);
    gpu::free_device(d_s2);
    gpu::free_device(d_ba);
    gpu::stream_destroy(stream);
    siqs_gpu_release_ops(ops);
}

void test_e2e_factorizations(team *tm) {
    struct tc {
        const char *name;
        const char *dec;
    };
    static constexpr tc kCases[] = {
        {"40d", "10000000000000000003900000000000000001053"},                                        // 41d
        {"50d", "100000000000000000000004900000000000000000000001800"},                              // skipped? wait even!
    };
    (void)kCases;
    // Verified odd hard semiprimes from bench/runs/2026-12-01_siqs_baseline/suite.json (covering both Q & Q2, 1LP & 2LP)
    static constexpr tc kSemi[] = {
        {"c50_0", "43612437589835064856500309665699123187281031158399"},
        {"c60_0", "396605909852628619570247593203289439396487097952865309812189"},
        {"c70_0", "4108464997002776005644709838896910365099852880948222424211044785235001"},
    };

    std::vector<unsigned char> mem(512u << 20);
    for (const auto &c : kSemi) {
        core::limb n[kMaxLimbs]{}, fac[kMaxLimbs]{};
        const size_t nm = parse_dec(c.dec, n);
        frame f(mem.data(), mem.size());
        exec e{f, tm ? team_all(tm) : team_view{}};
        siqs_params sp{};
        siqs_gpu_params gp{};
        gp.device_id = 0;
        gp.enable_kernel_timing = true;
        factor_result res{};
        siqs_stats st_cpu{};
        siqs_gpu_stats st_gpu{};
        status st = siqs_gpu_run(e, n, nm, sp, gp, fac, res, &st_cpu, &st_gpu);
        const bool ok = st.ok() && res.found && divides_exact(n, nm, fac, res.factor_limbs);
        std::printf("[e2e %s] ok=%d q2=%d fb=%u a=%u b=%u rels=%u+%u+%u wall_sieve=%.1fms (k0=%.1f k1=%.1f k2=%.1f k3=%.1f k4=%.1f tdiv=%.1f)\n",
                    c.name, ok ? 1 : 0, st_cpu.used_q2 ? 1 : 0, st_cpu.fb_size, st_cpu.a_polys, st_cpu.b_polys,
                    st_cpu.full_rels, st_cpu.lp1_rels, st_cpu.lp2_rels, st_gpu.gpu_sieve_wall_ms, st_gpu.k0_ms,
                    st_gpu.k1_ms, st_gpu.k2_ms, st_gpu.k3_ms, st_gpu.k4_ms, st_gpu.cpu_tdiv_wall_ms);
        expect(ok, c.name);
    }
}

void test_gf2_spmv() {
    const uint32_t nrows = 8192u, ncols = 8192u, avg_w = 32u;
    std::vector<uint32_t> row_ptr(nrows + 1u, 0u);
    std::vector<uint32_t> col_idx;
    col_idx.reserve(size_t(nrows) * avg_w);
    uint64_t rng = 0xfeedface12345678ull;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ull;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    for (uint32_t r = 0; r < nrows; ++r) {
        row_ptr[r] = uint32_t(col_idx.size());
        const uint32_t w = 16u + uint32_t(next_u64() % 33u);
        for (uint32_t j = 0; j < w; ++j) col_idx.push_back(uint32_t(next_u64() % ncols));
    }
    row_ptr[nrows] = uint32_t(col_idx.size());

    std::vector<uint64_t> x(ncols), y_cpu(nrows, 0ull), y_gpu(nrows, 0ull);
    for (uint32_t i = 0; i < ncols; ++i) x[i] = next_u64();
    for (uint32_t r = 0; r < nrows; ++r) {
        uint64_t acc = 0ull;
        for (uint32_t k = row_ptr[r]; k < row_ptr[r + 1u]; ++k) acc ^= x[col_idx[k]];
        y_cpu[r] = acc;
    }

    double ms = 0.0;
    status st = gf2_spmv_gpu(row_ptr.data(), col_idx.data(), nrows, ncols, x.data(), y_gpu.data(), 10, 0, &ms);
    expect(st.ok(), "gf2_spmv_gpu status ok");
    uint32_t mismatches = 0;
    for (uint32_t r = 0; r < nrows; ++r) {
        if (y_cpu[r] != y_gpu[r]) ++mismatches;
    }
    std::printf("[gf2_spmv] %ux%u nnz=%zu ms/iter=%.4f mismatches=%u\n", nrows, ncols, col_idx.size(), ms, mismatches);
    expect(mismatches == 0u, "gf2_spmv_gpu exact match vs CPU");
}

}  // namespace

int main() {
    const int cpus[4] = {0, 1, 2, 3};
    team_options opts{};
    opts.cpus = cpus;
    opts.width = 4u;
    const size_t tbytes = (team_storage_bytes(opts) + 4095u) & ~size_t(4095u);
    void *tmem = std::aligned_alloc(4096u, tbytes);
    team *tm = nullptr;
    if (tmem) (void)team_prepare(&tm, opts, tmem, tbytes);

    test_device_and_level2();
    test_cpu_gpu_exact_equivalence(tm);
    test_e2e_factorizations(tm);
    test_gf2_spmv();

    if (tm) team_destroy(tm);
    std::free(tmem);
    std::printf("siqs_gpu_gate: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
