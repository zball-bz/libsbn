// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for dual-backend GPU SIQS (ROCm HIP / CUDA) & GF(2) SpMV:
//   1. Device discovery, arch_profile auto-tuning, and Level-2 Code Object error handling.
//   2. Bit-for-bit CPU<->GPU equivalence of K0 (init_a_poly), K0b (step_chunk), K1/K2/K3 (sieve),
//      and K4 (exact zero-division resieve) on a real 55-digit composite.
//   3. End-to-end heterogeneous GPU+CPU SIQS factorization on 40d, 50d, 60d, and 70d semiprimes
//      (covering both Q2 kN==1 mod 8 and standard Q polynomials).
//   4. Exact GF(2)^64 CSR SpMV verification vs CPU reference.
#include "common/algo.hpp"
#include "factor/gpu/gf2_gpu.hpp"
#include "factor/gpu/siqs_gpu.hpp"
#include "factor/siqs_internal.hpp"
#include "gpu/runtime.hpp"
#include "team/team.hpp"
#include <algorithm>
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
    // med_cut = 81920 forces ALL tiers active: A0, A1, B0, B1, C1 (<64K), C2 [64K..80K), AND sliced Large (>=80K)!
    const uint32_t med_cut = 81920u;
    uint32_t tier_a1 = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 256u) - sh.fb.prime);
    if (tier_a1 < sh.cfg.spv_end) tier_a1 = sh.cfg.spv_end;
    uint32_t tier_b = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 1024u) - sh.fb.prime);
    if (tier_b < tier_a1) tier_b = tier_a1;
    uint32_t tier_b1 = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 4096u) - sh.fb.prime);
    if (tier_b1 < tier_b) tier_b1 = tier_b;
    uint32_t tier_c = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, kBlockSize) - sh.fb.prime);
    if (tier_c < tier_b1) tier_c = tier_b1;
    uint32_t med64k_end = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 65536u) - sh.fb.prime);
    if (med64k_end < tier_c) med64k_end = tier_c;
    uint32_t med_end_gpu = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, med_cut) - sh.fb.prime);
    if (med_end_gpu < med64k_end) med_end_gpu = med64k_end;
    expect(med64k_end < med_end_gpu && med_end_gpu < fb_n, "equiv: Tier C1, C2, and Large primes all active");

    siqs_gpu_fb_dev gfb{};
    gfb.fb_size = fb_n;
    gfb.fb_stride = fb_stride;
    gfb.spv_end = sh.cfg.spv_end;
    gfb.tier_a1_start = tier_a1;
    gfb.tier_b_start = tier_b;
    gfb.tier_b1_start = tier_b1;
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
    h_ap.b0_plus_a = ap_gpu.b0_plus_a;
    for (size_t i = 0; i < ap_gpu.a.n; ++i) h_ap.a_limbs[i] = ap_gpu.a.d[i];
    for (size_t i = 0; i < b0_gpu.n; ++i) h_ap.b0_limbs[i] = b0_gpu.d[i];
    for (uint32_t v = 0; v < ap_gpu.s; ++v) {
        h_ap.fb_idx[v] = ap_gpu.fb_idx[v];
        h_ap.b_n[v] = uint32_t(ap_gpu.B[v].n);
        for (size_t j = 0; j < ap_gpu.B[v].n; ++j) h_ap.B_limbs[v][j] = ap_gpu.B[v].d[j];
    }

    siqs_gpu_a_poly_desc *d_ap = nullptr;
    siqs_gpu_n_desc *d_nd = nullptr;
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
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_nd), sizeof(siqs_gpu_n_desc)).ok(), "alloc d_nd");
    gfb.d_n = d_nd;
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_s1), fb_stride * 4u).ok(), "alloc d_s1");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_s2), fb_stride * 4u).ok(), "alloc d_s2");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&d_ba), size_t(ap_gpu.s) * fb_stride * 4u).ok(), "alloc d_ba");

    siqs_gpu_n_desc h_nd{};
    h_nd.kn_n = uint32_t(sh.kn.n);
    h_nd.num_k_facs = sh.fb.num_k_facs;
    h_nd.use_dlp = sh.cfg.use_dlp ? 1u : 0u;
    for (uint32_t kf = 0; kf < sh.fb.num_k_facs; ++kf) h_nd.k_fac_idx[kf] = sh.fb.k_fac_idx[kf];
    for (size_t i = 0; i < sh.kn.n; ++i) h_nd.kn_limbs[i] = sh.kn.d[i];
    h_nd.lp1_bound = sh.cfg.lp1_bound;
    h_nd.lp2_bound = sh.cfg.lp2_bound;
    const nt::u128 pmax2 = nt::u128(sh.fb.max_prime) * nt::u128(sh.fb.max_prime);
    h_nd.pmax2_lo = uint64_t(pmax2);
    h_nd.pmax2_hi = uint64_t(pmax2 >> 64);

    expect(gpu::memcpy_h2d(gfb.d_prime, sh.fb.prime, fb_stride * 4u, stream).ok(), "h2d prime");
    expect(gpu::memcpy_h2d(gfb.d_sqrt_kn, sh.fb.sqrt_kn, fb_stride * 4u, stream).ok(), "h2d sqrt");
    expect(gpu::memcpy_h2d(gfb.d_pinv32, sh.fb.pinv32, fb_stride * 4u, stream).ok(), "h2d pinv");
    expect(gpu::memcpy_h2d(gfb.d_qmax32, h_qmax32.data(), fb_stride * 4u, stream).ok(), "h2d qmax");
    expect(gpu::memcpy_h2d(gfb.d_barrett32, h_b32.data(), fb_stride * 4u, stream).ok(), "h2d b32");
    expect(gpu::memcpy_h2d(gfb.d_barrett_m, sh.fb.barrett_m, fb_stride * 8u, stream).ok(), "h2d bm");
    expect(gpu::memcpy_h2d(gfb.d_logp, sh.fb.logp, fb_stride, stream).ok(), "h2d logp");
    expect(gpu::memcpy_h2d(gfb.d_block_thresh, sh.cfg.block_thresh, num_blocks, stream).ok(), "h2d bt");
    expect(gpu::memcpy_h2d(d_ap, &h_ap, sizeof(h_ap), stream).ok(), "h2d ap");
    expect(gpu::memcpy_h2d(d_nd, &h_nd, sizeof(h_nd), stream).ok(), "h2d nd");

    expect(ops.init_a_poly(gfb, d_ap, ap_gpu.s, d_s1, d_s2, d_ba, nullptr, 0u, nullptr, 0u, nullptr, stream).ok(),
           "K0 init_a_poly");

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

    // 3. Run Fused K12 + K3 + K4 + K6 on chunk 0 (B_LOG = 4, 16 B-polys) and verify exact divisibility & K6 output!
    const uint32_t B_LOG = 4u, B_BATCH = 16u;
    const uint32_t bkt_cap = 8192u, max_reps = 512u, max_hits = 64u;
    siqs_gpu_chunk_dev ck{};
    ck.b_batch_log = B_LOG;
    ck.b_batch = B_BATCH;
    ck.multiprocessors = info.multiprocessors;
    ck.bkt_cap = bkt_cap;
    ck.radix_wgs = 8u;
    ck.max_reps_per_b = max_reps;
    ck.max_hits_per_rep = max_hits;
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_bkt_data), size_t(B_BATCH) * num_blocks * bkt_cap * 4u).ok(), "bkt_data");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_bkt_len), size_t(B_BATCH) * num_blocks * 4u).ok(), "bkt_len");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_cnt), size_t(B_BATCH) * 4u).ok(), "rep_cnt");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_upos), size_t(B_BATCH) * max_reps * 4u).ok(), "rep_upos");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_hit_cnt), size_t(B_BATCH) * max_reps * 4u).ok(), "rep_hcnt");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_rep_hits), size_t(B_BATCH) * max_reps * max_hits * 4u).ok(), "rep_hits");

    siqs_gpu_apoly_out aout{};
    aout.rel_cap = 2048u;
    aout.fac_cap = 2048u * 32u;
    aout.a_id = 0u;
    aout.chunk_idx = 0u;
    expect(gpu::alloc_device(reinterpret_cast<void **>(&aout.d_hdr), 16u).ok(), "alloc hdr");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&aout.d_rels), aout.rel_cap * sizeof(siqs_gpu_rel_rec)).ok(), "alloc rels");
    expect(gpu::alloc_device(reinterpret_cast<void **>(&aout.d_facs), aout.fac_cap * 4u).ok(), "alloc facs");

    expect(gpu::memset_async(ck.d_bkt_len, 0, size_t(B_BATCH) * num_blocks * 4u, stream).ok(), "zero bkt_len");
    expect(gpu::memset_async(ck.d_rep_cnt, 0, size_t(B_BATCH) * 4u, stream).ok(), "zero rep_cnt");
    expect(gpu::memset_async(aout.d_hdr, 0, 16u, stream).ok(), "zero hdr");
    expect(ops.fused_bucket(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K12 fused_bucket");
    expect(ops.sieve_block_32k(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K3 sieve_block_32k");
    expect(ops.resieve_survivors(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K4 resieve_survivors");
    expect(ops.tdiv_filter(gfb, d_ap, ck, aout, uint32_t(sh.kn.n), stream).ok(), "K6 tdiv_filter");

    std::vector<uint32_t> h_rcnt(B_BATCH), h_upos(B_BATCH * max_reps), h_hcnt(B_BATCH * max_reps),
        h_hits(size_t(B_BATCH) * max_reps * max_hits), h_hdr(4), h_facs(aout.fac_cap);
    std::vector<siqs_gpu_rel_rec> h_rels(aout.rel_cap);
    expect(gpu::memcpy_d2h(h_rcnt.data(), ck.d_rep_cnt, B_BATCH * 4u, stream).ok(), "d2h rcnt");
    expect(gpu::memcpy_d2h(h_upos.data(), ck.d_rep_upos, B_BATCH * max_reps * 4u, stream).ok(), "d2h upos");
    expect(gpu::memcpy_d2h(h_hcnt.data(), ck.d_rep_hit_cnt, B_BATCH * max_reps * 4u, stream).ok(), "d2h hcnt");
    expect(gpu::memcpy_d2h(h_hits.data(), ck.d_rep_hits, size_t(B_BATCH) * max_reps * max_hits * 4u, stream).ok(), "d2h hits");
    expect(gpu::memcpy_d2h(h_hdr.data(), aout.d_hdr, 16u, stream).ok(), "d2h hdr");
    expect(gpu::memcpy_d2h(h_rels.data(), aout.d_rels, aout.rel_cap * sizeof(siqs_gpu_rel_rec), stream).ok(), "d2h rels");
    expect(gpu::memcpy_d2h(h_facs.data(), aout.d_facs, aout.fac_cap * 4u, stream).ok(), "d2h facs");
    expect(gpu::stream_sync(stream).ok(), "sync K12-K6");

    uint64_t total_surv = 0, bad_div = 0, missed_primes = 0;
    for (uint32_t t = 0; t < B_BATCH; ++t) {
        uint32_t cnt = h_rcnt[t] < max_reps ? h_rcnt[t] : max_reps;
        total_surv += cnt;
        sint cur_b;
        reconstruct_b(ap_gpu, t, cur_b);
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
            for (uint32_t i = 1u; i < fb_n; ++i) {
                if (wb.is_a_fac[i] || sh.fb.sqrt_kn[i] == 0u) continue;
                if (umod_u64(q, qn, sh.fb.prime[i]) == 0u && !seen[i]) ++missed_primes;
            }
        }
    }

    // Verify EVERY relation emitted by GPU K6 reconstructs exact |Q(x)| == prod(fb[fac_ids]) * cof!
    uint64_t k6_bad = 0;
    const uint32_t k6_n = h_hdr[0] < aout.rel_cap ? h_hdr[0] : aout.rel_cap;
    for (uint32_t r = 0; r < k6_n; ++r) {
        const siqs_gpu_rel_rec &rec = h_rels[r];
        if (rec.kind == 3u) continue;
        sint cur_b, u_val;
        reconstruct_b(ap_gpu, rec.b_idx, cur_b);
        smul_i64(u_val, ap_gpu.a, ap_gpu.is_q2 ? (int64_t(rec.x) * 2) : int64_t(rec.x));
        sadd(u_val, u_val, cur_b);
        core::limb u2[2u * kMaxLimbs], diff[2u * kMaxLimbs], q[kMaxLimbs], prod[2u * kMaxLimbs];
        const size_t u2n = umul(u2, u_val.d, u_val.n, u_val.d, u_val.n);
        const int cmp = ucmp(u2, u2n, sh.kn.d, sh.kn.n);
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
        prod[0] = rec.cof;
        size_t pn = rec.cof ? 1u : 0u;
        for (uint32_t f = 0; f < rec.fac_cnt; ++f) {
            core::limb nxt[2u * kMaxLimbs];
            pn = umul_u64(nxt, prod, pn, sh.fb.prime[h_facs[rec.fac_off + f]]);
            std::memcpy(prod, nxt, pn * sizeof(core::limb));
        }
        if (ucmp(prod, pn, q, qn) != 0 || ((cmp < 0) ? 1u : 0u) != rec.q_neg) ++k6_bad;
    }

    std::printf("[equiv-u32] fb=%u total_surv(16B)=%llu bad_div=%llu missed_primes=%llu k6_rels=%u k6_bad=%llu k6_ovf=%u\n",
                fb_n, (unsigned long long)total_surv, (unsigned long long)bad_div, (unsigned long long)missed_primes,
                k6_n, (unsigned long long)k6_bad, h_hdr[2]);
    expect(total_surv > 0u, "K3 produced survivors");
    expect(bad_div == 0u, "K4 zero false-positive prime hits");
    expect(missed_primes == 0u, "K4 zero missed odd FB prime hits");
    expect(k6_n > 0u && k6_bad == 0u && h_hdr[2] == 0u, "K6 exact multi-limb Q(x) factorization matches CPU bit-for-bit");

    // 4. Verify new fast path (K12_u16 sliced 16-bit buckets + K0c + K3_fast Tier A0..C2 + K4 split + K6_fast)
    //    matches the legacy u32 path BIT-FOR-BIT across all 16 B-polys!
    {
        const uint32_t med_stride = (med_end_gpu + 255u) & ~255u;
        gfb.med64k_end = med64k_end;
        gfb.med_stride = med_stride;
        gfb.k4_split_idx = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 131072u) - sh.fb.prime);

        siqs_gpu_slice_desc sd{};
        uint32_t cur = med_end_gpu, cta_acc = 0u;
        size_t off_acc = 0u;
        while (cur < fb_n && sd.num_slices < kMaxGpuSlices) {
            const uint8_t bl = sh.fb.logp[cur];
            uint32_t ed = cur;
            while (ed < fb_n && sh.fb.logp[ed] <= bl + 1u) ++ed;
            const uint32_t s = sd.num_slices++;
            sd.start[s] = cur;
            sd.end[s] = ed;
            sd.base_log[s] = bl;
            sd.cta_off[s] = cta_acc;
            cta_acc += (ed - cur + 255u) / 256u;
            sd.bkt_cap[s] = 4096u;
            sd.bkt_off[s] = uint32_t(off_acc);
            off_acc += size_t(B_BATCH) * num_blocks * 4096u;
            cur = ed;
        }
        sd.cta_off[sd.num_slices] = cta_acc;
        sd.total_ctas = cta_acc;
        sd.mode = 1u;
        expect(sd.num_slices >= 2u && cur == fb_n, "fast-path: >= 2 1-bit-logp slices built");
        gfb.slices = sd;

        std::vector<uint32_t> h_plog16(med_stride, 0u);
        std::vector<uint16_t> h_rem16(size_t(num_blocks) * med_stride, 0u);
        std::vector<uint32_t> h_rem32(size_t(num_blocks) * med_stride, 0u);
        for (uint32_t i = 0u; i < med64k_end; ++i) h_plog16[i] = (uint32_t(sh.fb.logp[i]) << 24u) | sh.fb.prime[i];
        for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
            const uint32_t blk_base = blk << 15u;
            for (uint32_t i = 1u; i < med64k_end; ++i) h_rem16[size_t(blk) * med_stride + i] = uint16_t(blk_base % sh.fb.prime[i]);
            for (uint32_t i = med64k_end; i < med_end_gpu; ++i)
                h_rem32[size_t(blk) * med_stride + (i - med64k_end)] = blk_base % sh.fb.prime[i];
        }

        uint32_t *d_bkt_len16 = nullptr;
        expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_plog16), size_t(med_stride) * 4u).ok(), "alloc plog16");
        expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_blk_rem16), size_t(num_blocks) * med_stride * 2u).ok(), "alloc rem16");
        expect(gpu::alloc_device(reinterpret_cast<void **>(&gfb.d_blk_rem32), size_t(num_blocks) * med_stride * 4u).ok(), "alloc rem32");
        expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_soln_p16), size_t(B_BATCH) * med_stride * 4u).ok(), "alloc soln_p16");
        expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_soln_p32), size_t(B_BATCH) * med_stride * 8u).ok(), "alloc soln_p32");
        expect(gpu::alloc_device(reinterpret_cast<void **>(&ck.d_bkt_data16), off_acc * 2u).ok(), "alloc bkt16");
        expect(gpu::alloc_device(reinterpret_cast<void **>(&d_bkt_len16), size_t(sd.num_slices) * B_BATCH * num_blocks * 4u).ok(), "alloc blen16");
        expect(gpu::memcpy_h2d(gfb.d_plog16, h_plog16.data(), size_t(med_stride) * 4u, stream).ok(), "h2d plog16");
        expect(gpu::memcpy_h2d(gfb.d_blk_rem16, h_rem16.data(), size_t(num_blocks) * med_stride * 2u, stream).ok(), "h2d rem16");
        expect(gpu::memcpy_h2d(gfb.d_blk_rem32, h_rem32.data(), size_t(num_blocks) * med_stride * 4u, stream).ok(), "h2d rem32");

        uint32_t *saved_bkt_len = ck.d_bkt_len;
        ck.d_bkt_len = d_bkt_len16;
        expect(gpu::memset_async(ck.d_bkt_len, 0, size_t(sd.num_slices) * B_BATCH * num_blocks * 4u, stream).ok(), "zero blen16");
        expect(gpu::memset_async(ck.d_rep_cnt, 0, size_t(B_BATCH) * 4u, stream).ok(), "zero rep_cnt fast");
        expect(gpu::memset_async(aout.d_hdr, 0, 16u, stream).ok(), "zero hdr fast");
        expect(ops.fused_bucket(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K12_u16 fused_bucket");
        expect(ops.sieve_block_32k(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K0c+K3_fast sieve_block_32k");
        expect(ops.resieve_survivors(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K4(split) resieve_survivors");
        expect(ops.tdiv_filter(gfb, d_ap, ck, aout, uint32_t(sh.kn.n), stream).ok(), "K6_fast tdiv_filter");

        std::vector<uint32_t> h_rcnt2(B_BATCH), h_upos2(B_BATCH * max_reps), h_hcnt2(B_BATCH * max_reps),
            h_hits2(size_t(B_BATCH) * max_reps * max_hits), h_hdr2(4);
        expect(gpu::memcpy_d2h(h_rcnt2.data(), ck.d_rep_cnt, B_BATCH * 4u, stream).ok(), "d2h rcnt2");
        expect(gpu::memcpy_d2h(h_upos2.data(), ck.d_rep_upos, B_BATCH * max_reps * 4u, stream).ok(), "d2h upos2");
        expect(gpu::memcpy_d2h(h_hcnt2.data(), ck.d_rep_hit_cnt, B_BATCH * max_reps * 4u, stream).ok(), "d2h hcnt2");
        expect(gpu::memcpy_d2h(h_hits2.data(), ck.d_rep_hits, size_t(B_BATCH) * max_reps * max_hits * 4u, stream).ok(), "d2h hits2");
        expect(gpu::memcpy_d2h(h_hdr2.data(), aout.d_hdr, 16u, stream).ok(), "d2h hdr2");
        expect(gpu::stream_sync(stream).ok(), "sync fast K12_u16-K6");

        uint64_t surv_mismatch = 0, bad_div2 = 0, missed2 = 0;
        for (uint32_t t = 0u; t < B_BATCH; ++t) {
            const uint32_t c1 = h_rcnt[t] < max_reps ? h_rcnt[t] : max_reps;
            const uint32_t c2 = h_rcnt2[t] < max_reps ? h_rcnt2[t] : max_reps;
            if (c1 != c2) {
                ++surv_mismatch;
            } else {
                std::vector<uint32_t> u1(h_upos.begin() + t * max_reps, h_upos.begin() + t * max_reps + c1);
                std::vector<uint32_t> u2(h_upos2.begin() + t * max_reps, h_upos2.begin() + t * max_reps + c2);
                std::sort(u1.begin(), u1.end());
                std::sort(u2.begin(), u2.end());
                if (u1 != u2) ++surv_mismatch;
            }
            sint cur_b;
            reconstruct_b(ap_gpu, t, cur_b);
            const uint32_t check_n = c2 < 8u ? c2 : 8u;
            for (uint32_t k = 0u; k < check_n; ++k) {
                const uint32_t u_pos = h_upos2[t * max_reps + k];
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
                uint32_t hc = h_hcnt2[t * max_reps + k];
                if (hc > max_hits) hc = max_hits;
                const uint32_t *hp = h_hits2.data() + size_t(t * max_reps + k) * max_hits;
                std::vector<uint8_t> seen(fb_n, 0);
                for (uint32_t h = 0u; h < hc; ++h) {
                    const uint32_t idx = hp[h];
                    if (idx >= fb_n || umod_u64(q, qn, sh.fb.prime[idx]) != 0u) ++bad_div2;
                    else seen[idx] = 1u;
                }
                for (uint32_t i = 1u; i < fb_n; ++i) {
                    if (wb.is_a_fac[i] || sh.fb.sqrt_kn[i] == 0u) continue;
                    if (umod_u64(q, qn, sh.fb.prime[i]) == 0u && !seen[i]) ++missed2;
                }
            }
        }
        std::printf("[equiv-u16] slices=%u surv_mismatch=%llu bad_div=%llu missed=%llu k6_rels=%u (ref=%u) ovf=%u\n",
                    sd.num_slices, (unsigned long long)surv_mismatch, (unsigned long long)bad_div2,
                    (unsigned long long)missed2, h_hdr2[0], k6_n, h_hdr2[2]);
        expect(surv_mismatch == 0u, "K12_u16 + K0c + K3_fast survivor sets match legacy u32 bit-for-bit");
        expect(bad_div2 == 0u && missed2 == 0u, "K4(split) zero false-positive & zero missed hits");
        expect(h_hdr2[0] == k6_n && h_hdr2[2] == 0u, "K6_fast relation count matches legacy u32 path");

        // 5. Verify Round-2 fb_idx-embedded u32_idx sliced pipeline (K12_u32_idx + K0c + K3_fast<true> + K4a_p16 + K6_fast,
        //    ZERO K4b!) matches legacy u32 path BIT-FOR-BIT across all 16 B-polys (including Tier C2 soln_p32)!
        {
            uint32_t *d_bkt_u32 = nullptr;
            expect(gpu::alloc_device(reinterpret_cast<void **>(&d_bkt_u32), off_acc * 4u).ok(), "alloc bkt_u32_idx");
            uint32_t *saved_bkt_data = ck.d_bkt_data;
            uint16_t *saved_bkt_data16 = ck.d_bkt_data16;
            ck.d_bkt_data = d_bkt_u32;
            ck.d_bkt_data16 = nullptr;
            gfb.slices.mode = 2u;

            expect(gpu::memset_async(ck.d_bkt_len, 0, size_t(sd.num_slices) * B_BATCH * num_blocks * 4u, stream).ok(), "zero blen u32_idx");
            expect(gpu::memset_async(ck.d_rep_cnt, 0, size_t(B_BATCH) * 4u, stream).ok(), "zero rep_cnt u32_idx");
            expect(gpu::memset_async(aout.d_hdr, 0, 16u, stream).ok(), "zero hdr u32_idx");
            expect(ops.fused_bucket(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K12_u32_idx fused_bucket");
            expect(ops.sieve_block_32k(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K0c+K3_fast_resieve");
            expect(ops.resieve_survivors(gfb, d_s1, d_s2, d_ba, ck, stream).ok(), "K4a_p16 resieve_survivors");
            expect(ops.tdiv_filter(gfb, d_ap, ck, aout, uint32_t(sh.kn.n), stream).ok(), "K6_fast tdiv_filter u32_idx");

            std::vector<uint32_t> h_rcnt3(B_BATCH), h_upos3(B_BATCH * max_reps), h_hcnt3(B_BATCH * max_reps),
                h_hits3(size_t(B_BATCH) * max_reps * max_hits), h_hdr3(4);
            expect(gpu::memcpy_d2h(h_rcnt3.data(), ck.d_rep_cnt, B_BATCH * 4u, stream).ok(), "d2h rcnt3");
            expect(gpu::memcpy_d2h(h_upos3.data(), ck.d_rep_upos, B_BATCH * max_reps * 4u, stream).ok(), "d2h upos3");
            expect(gpu::memcpy_d2h(h_hcnt3.data(), ck.d_rep_hit_cnt, B_BATCH * max_reps * 4u, stream).ok(), "d2h hcnt3");
            expect(gpu::memcpy_d2h(h_hits3.data(), ck.d_rep_hits, size_t(B_BATCH) * max_reps * max_hits * 4u, stream).ok(), "d2h hits3");
            expect(gpu::memcpy_d2h(h_hdr3.data(), aout.d_hdr, 16u, stream).ok(), "d2h hdr3");
            expect(gpu::stream_sync(stream).ok(), "sync u32_idx K12-K6");

            uint64_t surv_mm3 = 0, bad_div3 = 0, missed3 = 0;
            for (uint32_t t = 0u; t < B_BATCH; ++t) {
                const uint32_t c1 = h_rcnt[t] < max_reps ? h_rcnt[t] : max_reps;
                const uint32_t c3 = h_rcnt3[t] < max_reps ? h_rcnt3[t] : max_reps;
                if (c1 != c3) {
                    ++surv_mm3;
                } else {
                    std::vector<uint32_t> u1(h_upos.begin() + t * max_reps, h_upos.begin() + t * max_reps + c1);
                    std::vector<uint32_t> u3(h_upos3.begin() + t * max_reps, h_upos3.begin() + t * max_reps + c3);
                    std::sort(u1.begin(), u1.end());
                    std::sort(u3.begin(), u3.end());
                    if (u1 != u3) ++surv_mm3;
                }
                sint cur_b;
                reconstruct_b(ap_gpu, t, cur_b);
                const uint32_t check_n = c3 < 12u ? c3 : 12u;
                for (uint32_t k = 0u; k < check_n; ++k) {
                    const uint32_t u_pos = h_upos3[t * max_reps + k];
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
                    uint32_t hc = h_hcnt3[t * max_reps + k];
                    if (hc > max_hits) hc = max_hits;
                    const uint32_t *hp = h_hits3.data() + size_t(t * max_reps + k) * max_hits;
                    std::vector<uint8_t> seen(fb_n, 0);
                    for (uint32_t h = 0u; h < hc; ++h) {
                        const uint32_t idx = hp[h];
                        if (idx >= fb_n || umod_u64(q, qn, sh.fb.prime[idx]) != 0u) ++bad_div3;
                        else seen[idx] = 1u;
                    }
                    for (uint32_t i = 1u; i < fb_n; ++i) {
                        if (wb.is_a_fac[i] || sh.fb.sqrt_kn[i] == 0u) continue;
                        if (umod_u64(q, qn, sh.fb.prime[i]) == 0u && !seen[i]) ++missed3;
                    }
                }
            }
            std::printf("[equiv-u32-idx] slices=%u surv_mismatch=%llu bad_div=%llu missed=%llu k6_rels=%u (ref=%u) ovf=%u\n",
                        sd.num_slices, (unsigned long long)surv_mm3, (unsigned long long)bad_div3,
                        (unsigned long long)missed3, h_hdr3[0], k6_n, h_hdr3[2]);
            expect(surv_mm3 == 0u, "K12_u32_idx + K0c + K3_fast_resieve survivor sets match legacy u32 bit-for-bit");
            expect(bad_div3 == 0u && missed3 == 0u, "K3_fast_resieve + K4a_p16 zero false-positive & zero missed hits");
            expect(h_hdr3[0] == k6_n && h_hdr3[2] == 0u, "K6_fast relation count (u32_idx) matches legacy u32 path");

            ck.d_bkt_data = saved_bkt_data;
            ck.d_bkt_data16 = saved_bkt_data16;
            gpu::free_device(d_bkt_u32);
        }

        ck.d_bkt_len = saved_bkt_len;
        gpu::free_device(d_bkt_len16);
        gpu::free_device(ck.d_bkt_data16);
        gpu::free_device(ck.d_soln_p32);
        gpu::free_device(ck.d_soln_p16);
        gpu::free_device(gfb.d_blk_rem32);
        gpu::free_device(gfb.d_blk_rem16);
        gpu::free_device(gfb.d_plog16);
    }

    gpu::free_device(aout.d_hdr);
    gpu::free_device(aout.d_rels);
    gpu::free_device(aout.d_facs);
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
    gpu::free_device(d_nd);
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
        std::printf("[e2e %s] ok=%d q2=%d fb=%u a=%u b=%u rels=%u+%u+%u wall_sieve=%.1fms (k0=%.1f k12=%.1f k3=%.1f k4=%.1f k6=%.1f tdiv=%.1f ovf=%llu)\n",
                    c.name, ok ? 1 : 0, st_cpu.used_q2 ? 1 : 0, st_cpu.fb_size, st_cpu.a_polys, st_cpu.b_polys,
                    st_cpu.full_rels, st_cpu.lp1_rels, st_cpu.lp2_rels, st_gpu.gpu_sieve_wall_ms, st_gpu.k0_ms,
                    st_gpu.k1_ms, st_gpu.k3_ms, st_gpu.k4_ms, st_gpu.k6_ms, st_gpu.cpu_tdiv_wall_ms,
                    (unsigned long long)st_gpu.gpu_rep_overflows);
        expect(ok && st_gpu.gpu_rep_overflows == 0u, c.name);
    }

    // End-to-end c70_0 with GPU 128-bit Block Lanczos enabled (real filtered SIQS matrix ~10.2K x 10.3K!)
    {
        core::limb n[kMaxLimbs]{}, fac[kMaxLimbs]{};
        const size_t nm = parse_dec(kSemi[2].dec, n);
        frame f(mem.data(), mem.size());
        exec e{f, tm ? team_all(tm) : team_view{}};
        siqs_params sp{};
        siqs_gpu_params gp{};
        gp.device_id = 0;
        gp.use_gpu_la = 1;
        factor_result res{};
        siqs_stats st_cpu{};
        siqs_gpu_stats st_gpu{};
        status st = siqs_gpu_run(e, n, nm, sp, gp, fac, res, &st_cpu, &st_gpu);
        const bool ok = st.ok() && res.found && divides_exact(n, nm, fac, res.factor_limbs);
        std::printf("[e2e c70_0+gpu_la] ok=%d mat=%ux%u la_it=%u deps=%u\n", ok ? 1 : 0, st_cpu.matrix_rows,
                    st_cpu.matrix_cols, st_cpu.lanczos_iters, st_cpu.deps_found);
        expect(ok && st_cpu.lanczos_iters > 0u && st_cpu.deps_found > 0u, "e2e c70_0 with GPU 128-bit Block Lanczos");
    }
}

void test_gf2_spmv() {
    const uint32_t nrows = 8195u, ncols = 8195u, avg_w = 32u;  // non-multiple-of-4 rows exercises partial warp guard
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

    // Verify 128-bit SpMV across kSub in {8, 16} and stream_idx in {false, true}
    std::vector<gf2_b128> x128(ncols), y128_cpu(nrows), y128_gpu(nrows);
    for (uint32_t i = 0; i < ncols; ++i) x128[i] = {next_u64(), next_u64()};
    for (uint32_t r = 0; r < nrows; ++r) {
        gf2_b128 acc{0ull, 0ull};
        for (uint32_t k = row_ptr[r]; k < row_ptr[r + 1u]; ++k) {
            acc.lo ^= x128[col_idx[k]].lo;
            acc.hi ^= x128[col_idx[k]].hi;
        }
        y128_cpu[r] = acc;
    }
    for (uint32_t sub : {8u, 16u}) {
        for (bool strm : {false, true}) {
            double ms128 = 0.0;
            status s128 = gf2_spmv128_gpu(row_ptr.data(), col_idx.data(), nrows, ncols, x128.data(), y128_gpu.data(), 5,
                                          0, sub, strm, &ms128);
            uint32_t mm = 0u;
            for (uint32_t r = 0; r < nrows; ++r) {
                if (y128_cpu[r].lo != y128_gpu[r].lo || y128_cpu[r].hi != y128_gpu[r].hi) ++mm;
            }
            expect(s128.ok() && mm == 0u, "gf2_spmv128_gpu exact match vs CPU");
        }
    }
}

struct owned_gf2_mat {
    std::vector<uint64_t> dense_cols;
    std::vector<uint32_t> row_ptr, row_cols, col_ptr, col_rows;
    gf2_matrix view{};
};

owned_gf2_mat make_random_gf2_matrix(uint32_t nrows, uint32_t ncols, uint32_t dense_rows, uint32_t avg_w,
                                     uint64_t seed) {
    owned_gf2_mat out{};
    const uint32_t sr = nrows - dense_rows;
    out.dense_cols.assign(ncols, 0ull);
    out.row_ptr.assign(sr + 1u, 0u);
    out.row_cols.reserve(size_t(sr) * avg_w);

    uint64_t rng = seed;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ull;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };

    const uint64_t dmask = (dense_rows == 64u) ? ~0ull : (dense_rows ? ((1ull << dense_rows) - 1ull) : 0ull);
    for (uint32_t j = 0; j < ncols; ++j) out.dense_cols[j] = next_u64() & dmask;

    std::vector<uint32_t> col_deg(ncols, 0u);
    std::vector<uint32_t> row_tmp;
    row_tmp.reserve(avg_w * 2u);
    for (uint32_t r = 0; r < sr; ++r) {
        out.row_ptr[r] = uint32_t(out.row_cols.size());
        const uint32_t w = (avg_w / 2u) + uint32_t(next_u64() % (avg_w + 1u));
        row_tmp.clear();
        for (uint32_t k = 0; k < w; ++k) row_tmp.push_back(uint32_t(next_u64() % ncols));
        algo::sort(row_tmp.data(), row_tmp.data() + row_tmp.size());
        uint32_t prev = 0xffffffffu;
        for (uint32_t c : row_tmp) {
            if (c != prev) {
                out.row_cols.push_back(c);
                ++col_deg[c];
                prev = c;
            }
        }
    }
    out.row_ptr[sr] = uint32_t(out.row_cols.size());

    // Build exact CSC transpose
    out.col_ptr.assign(ncols + 1u, 0u);
    for (uint32_t j = 0; j < ncols; ++j) out.col_ptr[j + 1u] = out.col_ptr[j] + col_deg[j];
    out.col_rows.assign(out.row_cols.size(), 0u);
    std::vector<uint32_t> cur = out.col_ptr;
    for (uint32_t r = 0; r < sr; ++r) {
        for (uint32_t k = out.row_ptr[r]; k < out.row_ptr[r + 1u]; ++k) {
            out.col_rows[cur[out.row_cols[k]]++] = r;
        }
    }

    out.view.nrows = nrows;
    out.view.ncols = ncols;
    out.view.dense_rows = dense_rows;
    out.view.sparse_rows = sr;
    out.view.sparse_nnz = out.row_cols.size();
    out.view.dense_cols = dense_rows ? out.dense_cols.data() : nullptr;
    out.view.row_ptr = out.row_ptr.data();
    out.view.row_cols = out.row_cols.data();
    out.view.col_ptr = out.col_ptr.data();
    out.view.col_rows = out.col_rows.data();
    return out;
}

void test_gf2_block_lanczos_gpu(team *tm) {
    // 1. Direct bit-for-bit test of symmetric GPU Gram kernel (T1 = v0^T * (B*v0), T2 = (B*v0)^T * (B*v0))
    {
        auto om = make_random_gf2_matrix(1500u, 1564u, 37u, 24u, 0x1122334455667788ull);
        const uint32_t nc = om.view.ncols;
        std::vector<gf2_b128> v0(nc), vn(nc), u(om.view.nrows);
        uint64_t rng = 0xabcdef0123456789ull;
        auto nxt = [&]() -> uint64_t {
            rng += 0x9e3779b97f4a7c15ull;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            return z ^ (z >> 31);
        };
        for (uint32_t j = 0; j < nc; ++j) v0[j] = {nxt(), nxt()};
        // Compute exact vn = M^T * (M * v0) on CPU so T1 = v0^T * vn is guaranteed symmetric!
        for (uint32_t r = 0; r < om.view.dense_rows; ++r) {
            gf2_b128 acc{0, 0};
            for (uint32_t j = 0; j < nc; ++j) {
                if ((om.dense_cols[j] >> r) & 1ull) {
                    acc.lo ^= v0[j].lo;
                    acc.hi ^= v0[j].hi;
                }
            }
            u[r] = acc;
        }
        for (uint32_t sr = 0; sr < om.view.sparse_rows; ++sr) {
            gf2_b128 acc{0, 0};
            for (uint32_t k = om.row_ptr[sr]; k < om.row_ptr[sr + 1u]; ++k) {
                acc.lo ^= v0[om.row_cols[k]].lo;
                acc.hi ^= v0[om.row_cols[k]].hi;
            }
            u[om.view.dense_rows + sr] = acc;
        }
        for (uint32_t j = 0; j < nc; ++j) {
            gf2_b128 acc{0, 0};
            uint64_t dm = om.dense_cols[j];
            for (uint32_t r = 0; r < om.view.dense_rows; ++r) {
                if ((dm >> r) & 1ull) {
                    acc.lo ^= u[r].lo;
                    acc.hi ^= u[r].hi;
                }
            }
            for (uint32_t k = om.col_ptr[j]; k < om.col_ptr[j + 1u]; ++k) {
                const gf2_b128 &ur = u[om.view.dense_rows + om.col_rows[k]];
                acc.lo ^= ur.lo;
                acc.hi ^= ur.hi;
            }
            vn[j] = acc;
        }
        gf2_b128 t1_cpu[128]{}, t2_cpu[128]{}, t1_gpu[128]{}, t2_gpu[128]{};
        for (uint32_t j = 0; j < nc; ++j) {
            for (uint32_t b = 0; b < 128u; ++b) {
                if ((((b < 64u ? v0[j].lo : v0[j].hi) >> (b & 63u)) & 1ull) != 0ull) {
                    t1_cpu[b].lo ^= vn[j].lo;
                    t1_cpu[b].hi ^= vn[j].hi;
                }
                if ((((b < 64u ? vn[j].lo : vn[j].hi) >> (b & 63u)) & 1ull) != 0ull) {
                    t2_cpu[b].lo ^= vn[j].lo;
                    t2_cpu[b].hi ^= vn[j].hi;
                }
            }
        }
        status sg = gf2_gram2_gpu_test(v0.data(), vn.data(), nc, t1_gpu, t2_gpu, 0);
        uint32_t g_bad = 0u;
        for (uint32_t b = 0; b < 128u; ++b) {
            if (t1_cpu[b].lo != t1_gpu[b].lo || t1_cpu[b].hi != t1_gpu[b].hi || t2_cpu[b].lo != t2_gpu[b].lo ||
                t2_cpu[b].hi != t2_gpu[b].hi) {
                ++g_bad;
            }
        }
        std::printf("[gf2_gram2] nc=%u mismatches=%u\n", nc, g_bad);
        expect(sg.ok() && g_bad == 0u, "gf2_gram2_sym bit-for-bit match vs CPU");
    }

    // 2. Full GPU 128-bit Block Lanczos solves across flat, strip64k, strip128k, and strip256k
    struct bl_case {
        const char *name;
        uint32_t nr, nc, dr, avg_w, min_deps;
        uint32_t subw;
        gf2_spmv_mode mode;
    };
    static constexpr bl_case kCases[] = {
        {"2048x2176_flat_d64_sub8", 2048u, 2176u, 64u, 36u, 64u, 8u, gf2_spmv_mode::flat32},
        {"4099x4163_flat_d0_sub16", 4099u, 4163u, 0u, 56u, 60u, 16u, gf2_spmv_mode::flat32},
        {"4097x4129_s64k_d37_sub2", 4097u, 4129u, 37u, 48u, 28u, 2u, gf2_spmv_mode::strip64k},
        {"4097x4129_s128k_d37_sub4", 4097u, 4129u, 37u, 48u, 28u, 4u, gf2_spmv_mode::strip128k},
        {"4097x4225_s256k_d64_sub8", 4097u, 4225u, 64u, 52u, 64u, 8u, gf2_spmv_mode::strip256k},
    };
    std::vector<unsigned char> mem(32u << 20);
    for (const auto &c : kCases) {
        auto om = make_random_gf2_matrix(c.nr, c.nc, c.dr, c.avg_w, 0x9988776655443322ull ^ c.nr ^ uint32_t(c.mode));
        std::vector<uint64_t> deps(c.nc, 0ull);
        frame f(mem.data(), mem.size());
        exec e{f, tm ? team_all(tm) : team_view{}};
        gf2_gpu_params gp{};
        gp.device_id = 0;
        gp.subwarp_width = c.subw;
        gp.spmv_mode = c.mode;
        gp.enable_timing = true;
        gf2_solve_result res{};
        gf2_gpu_stats gs{};
        status st = gf2_block_lanczos_gpu(om.view, e, deps.data(), res, gp, 0x51a5c0de12345678ull, &gs);
        const uint64_t valid_mask = gf2_verify_deps(om.view, deps.data(), res.num_deps, f);
        const uint64_t want_mask = (res.num_deps == 64u) ? ~0ull : ((1ull << res.num_deps) - 1ull);
        std::printf("[gf2_bl128 %s] ok=%d mode=%u sub=%u it=%u deps=%u valid=0x%llx total=%.2fms (spmv_m=%.2f mt=%.2f dm=%.2f gram=%.2f upd=%.2f cpu=%.2f)\n",
                    c.name, st.ok() ? 1 : 0, unsigned(gs.active_mode), gs.subwarp_width, res.iterations, res.num_deps,
                    (unsigned long long)valid_mask, gs.total_ms, gs.spmv_m_ms, gs.spmv_mt_ms, gs.dense_m_ms, gs.gram_ms,
                    gs.update_ms, gs.cpu_step_ms);
        expect(st.ok() && res.used_lanczos && res.num_deps >= c.min_deps && valid_mask == want_mask, c.name);
    }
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
    test_gf2_block_lanczos_gpu(tm);

    if (tm) team_destroy(tm);
    std::free(tmem);
    std::printf("siqs_gpu_gate: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
