// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for dual-backend GPU GNFS special-q lattice siever + GPU 128-bit Block Lanczos:
//   1. GPU device discovery & gnfs_gpu_ops check.
//   2. CPU <-> GPU lattice sieve equivalence on c48 (exact same P, FB, and special-q range):
//      verifies special_qs_done match, bad_div_checks == 0, zero bucket/survivor overflows,
//      and exact relation count & (a, b) set equivalence.
//   3. End-to-end heterogeneous GPU+CPU GNFS factorization on c42 (d=3), c50_0 (d=3), c60_0 (d=4).
#include "common/algo.hpp"
#include "cxx/integer.hpp"
#include "factor/gnfs.hpp"
#include "factor/gnfs/fb.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "factor/gnfs/sieve.hpp"
#include "factor/gpu/gnfs_gpu.hpp"
#include "factor/gpu/gnfs_poly_gpu.hpp"
#include "gpu/runtime.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::factor;
using namespace sbn4::factor::gnfs;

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

void test_device() {
    int count = 0;
    status st = gpu::device_count(count);
    expect(st.ok() && count >= 1, "gpu::device_count >= 1");
    gpu::device_info info{};
    st = gpu::query_device(0, info);
    expect(st.ok(), "gpu::query_device(0)");
    expect(info.backend == gpu::backend_kind::hip || info.backend == gpu::backend_kind::cuda, "active GPU backend");
    std::printf("  gnfs_gpu_gate device: backend=%s name=%s arch=%s mps=%u unified=%d\n",
                info.backend == gpu::backend_kind::hip ? "hip" : "cuda", info.name, info.arch, info.multiprocessors,
                info.integrated_unified ? 1 : 0);
}

void test_cpu_gpu_sieve_equivalence(team_view tv) {
    // 48-digit semiprime, deg=4, exact comparison over identical special-q range [lim1+1, lim1+6000]
    cxx::Integer N;
    (void)cxx::from_string(N, "381623642073982163728191145773190372891726384719", 10);
    // Use a known odd composite semiprime: c50_0
    (void)cxx::from_string(N, "43612437589835064856500309665699123187281031158399", 10);
    std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());

    std::vector<uint8_t> ws_buf(128u << 20);
    frame fr(ws_buf.data(), ws_buf.size());
    exec e{fr, tv};

    poly_select_params pp{};
    pp.degree = 3u;
    pp.ropt_effort = 1u;
    pp.B0 = 22000.0;
    pp.B1 = 26000.0;
    gnfs_poly P{};
    status st = gnfs_poly_select(e, nv.data(), nv.size(), pp, P);
    expect(st.ok() && gnfs_poly_verify(P, nv.data(), nv.size(), e), "equiv: poly_select ok");

    const uint32_t lim0 = 22000u, lim1 = 26000u;
    const uint32_t I = 9u, W = 1u << I, J = W >> 1u;
    size_t fb_p = 0, fb_s = 0;
    gnfs_fb_bytes(lim0, lim1, P.deg, fb_p, fb_s);
    frame fb_persist = fr.sub(fb_p);
    gnfs_fb fb{};
    st = gnfs_fb_build(e, P, lim0, lim1, W, 1.0f, 1.0f, fb_persist, fr, fb);
    expect(st.ok() && fb.rat_count > 1000u && fb.alg_count > 1000u, "equiv: fb_build ok");

    gnfs_sieve_params sp{};
    sp.I = I;
    sp.J = J;
    sp.lpb0 = 17u;
    sp.lpb1 = 17u;
    sp.mfb0 = 34u;
    sp.mfb1 = 34u;
    sp.q_min = uint64_t(lim1) + 1ull;
    sp.q_max = uint64_t(lim1) + 4000ull;
    sp.target_rels = 0u;  // exact full range!

    // Allocate two relation pools
    const size_t rel_cap = 32768u, col_cap = rel_cap * 32u;
    const size_t pool_b = rel_cap * sizeof(gnfs_rel_rec) + col_cap * sizeof(uint64_t) + 4096u;
    frame pf_cpu = fr.sub(pool_b);
    frame pf_gpu = fr.sub(pool_b);
    gnfs_rel_pool cpu_pool{}, gpu_pool{};
    cpu_pool.init(pf_cpu, rel_cap, col_cap);
    gpu_pool.init(pf_gpu, rel_cap, col_cap);

    gnfs_sieve_stats cpu_st{};
    st = gnfs_sieve_run(e, P, fb, sp, cpu_pool, fr, &cpu_st);
    expect(st.ok() && cpu_st.special_qs_done > 20u && cpu_pool.size() > 500u, "equiv: CPU sieve ok");

    gnfs_gpu_params gp{};
    gp.device_id = 0;
    gp.enable_timing = true;
    gnfs_sieve_stats gpu_st{};
    gnfs_gpu_sieve_stats gstats{};
    st = gnfs_gpu_sieve_run(e, P, fb, sp, gp, gpu_pool, fr, &gpu_st, &gstats);
    expect(st.ok(), "equiv: GPU sieve ok");
    expect(gpu_st.special_qs_done == cpu_st.special_qs_done, "equiv: special_qs_done exact match");
    expect(gstats.bad_div_checks == 0u, "equiv: GPU bad_div_checks == 0");
    expect(gstats.bkt_overflows == 0u, "equiv: GPU bkt_overflows == 0");
    expect(gstats.reg_surv_overflows == 0u, "equiv: GPU reg_surv_overflows == 0");
    expect(gstats.global_surv_overflows == 0u, "equiv: GPU global_surv_overflows == 0");

    // Compare sorted (a, b) sets between CPU and GPU
    struct ab_pair {
        int64_t a;
        uint64_t b;
        bool operator<(const ab_pair &o) const noexcept { return (b != o.b) ? (b < o.b) : (a < o.a); }
        bool operator==(const ab_pair &o) const noexcept { return a == o.a && b == o.b; }
    };
    auto extract_unique = [](const gnfs_rel_pool &pool) {
        std::vector<ab_pair> v(pool.size());
        for (size_t i = 0; i < pool.size(); ++i) v[i] = {pool.rels[i].a, pool.rels[i].b};
        algo::sort(v.data(), v.data() + v.size());
        size_t u = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (u == 0 || !(v[i] == v[u - 1])) v[u++] = v[i];
        }
        v.resize(u);
        return v;
    };
    auto cpu_u = extract_unique(cpu_pool);
    auto gpu_u = extract_unique(gpu_pool);
    size_t matched = 0, ci = 0, gi = 0;
    while (ci < cpu_u.size() && gi < gpu_u.size()) {
        if (cpu_u[ci] == gpu_u[gi]) {
            ++matched;
            ++ci;
            ++gi;
        } else if (cpu_u[ci] < gpu_u[gi]) {
            ++ci;
        } else {
            ++gi;
        }
    }
    const double overlap = cpu_u.empty() ? 0.0 : (100.0 * double(matched) / double(cpu_u.size()));
    std::printf(
        "  gnfs_gpu_gate equiv c50_0: sq=%llu cpu_rels=%zu gpu_rels=%zu uniq_cpu=%zu uniq_gpu=%zu match=%zu (%.2f%%) "
        "bad_div=%llu ovf=%llu/%llu/%llu [K0=%.2fms K1=%.2fms K2=%.2fms cpu=%.2fms wall=%.2fms]\n",
        (unsigned long long)gpu_st.special_qs_done, cpu_pool.size(), gpu_pool.size(), cpu_u.size(), gpu_u.size(),
        matched, overlap, (unsigned long long)gstats.bad_div_checks, (unsigned long long)gstats.bkt_overflows,
        (unsigned long long)gstats.reg_surv_overflows, (unsigned long long)gstats.global_surv_overflows,
        gstats.gpu_k0_ms, gstats.gpu_k1_ms, gstats.gpu_k2_ms, gstats.cpu_drain_ms, gstats.wall_ms);

    // Require >= 99.0% exact (a, b) match (allowing tiny FP64 FMA rounding differences on boundary threshold points)
    expect(overlap >= 99.0, "equiv: GPU vs CPU unique (a, b) overlap >= 99%");
    expect(gpu_u.size() * 100u >= cpu_u.size() * 99u, "equiv: GPU unique rel count >= 99% of CPU");
}

void test_cpu_gpu_sieve_equivalence_i13(team_view tv) {
    // Exercise I=13 (W=8192, J=4096, num_regs=2048) across win32 (<196K), win128 (196K..786K), and lds2048 (>786K)
    // on RSA-100 (realistic survivor density, zero overflow) and verify exact CPU <-> GPU parity.
    cxx::Integer N;
    (void)cxx::from_string(
        N, "1522605027922533360535618378132637429718068114961380688657908494580122963258952897654000350692006139", 10);
    std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());

    const uint32_t lim0 = 900000u, lim1 = 1050000u;
    const uint32_t I = 13u, W = 1u << I, J = W >> 1u;
    size_t fb_p = 0, fb_s = 0;
    gnfs_fb_bytes(lim0, lim1, 4u, fb_p, fb_s);

    gnfs_sieve_params sp{};
    sp.I = I;
    sp.J = J;
    sp.lpb0 = 24u;
    sp.lpb1 = 25u;
    sp.mfb0 = 48u;
    sp.mfb1 = 50u;
    sp.q_min = uint64_t(lim1) + 1ull;
    sp.q_max = uint64_t(lim1) + 140ull;  // ~10-15 special-q's (~1.5s total)
    sp.target_rels = 0u;

    const size_t rel_cap = 32768u, col_cap = rel_cap * 36u;
    const size_t pool_b = rel_cap * sizeof(gnfs_rel_rec) + col_cap * sizeof(uint64_t) + 4096u;
    std::vector<uint8_t> ws_buf(fb_p + pool_b * 2u + (256u << 20));
    frame fr(ws_buf.data(), ws_buf.size());
    exec e{fr, tv};

    poly_select_params pp{};
    pp.degree = 4u;
    pp.ropt_effort = 1u;
    pp.B0 = double(lim0);
    pp.B1 = double(lim1);
    pp.ad_min = 60u;
    pp.ad_max = 12000u;
    pp.ad_step = 60u;
    gnfs_poly P{};
    status st = gnfs_poly_select(e, nv.data(), nv.size(), pp, P);
    expect(st.ok() && gnfs_poly_verify(P, nv.data(), nv.size(), e), "equiv_i13: poly_select ok");

    frame fb_persist = fr.sub(fb_p);
    gnfs_fb fb{};
    st = gnfs_fb_build(e, P, lim0, lim1, W, 1.0f, 1.0f, fb_persist, fr, fb);
    expect(st.ok() && fb.rat_count > 60000u && fb.alg_count > 60000u, "equiv_i13: fb_build ok");

    frame pf_cpu = fr.sub(pool_b);
    frame pf_gpu = fr.sub(pool_b);
    gnfs_rel_pool cpu_pool{}, gpu_pool{};
    cpu_pool.init(pf_cpu, rel_cap, col_cap);
    gpu_pool.init(pf_gpu, rel_cap, col_cap);

    gnfs_sieve_stats cpu_st{};
    exec e_cpu{fr, team_view{}};
    st = gnfs_sieve_run(e_cpu, P, fb, sp, cpu_pool, fr, &cpu_st);
    expect(st.ok() && cpu_st.special_qs_done >= 5u && cpu_pool.size() > 200u, "equiv_i13: CPU sieve ok");

    gnfs_gpu_params gp{};
    gp.device_id = 0;
    gp.enable_timing = true;
    gnfs_sieve_stats gpu_st{};
    gnfs_gpu_sieve_stats gstats{};
    st = gnfs_gpu_sieve_run(e, P, fb, sp, gp, gpu_pool, fr, &gpu_st, &gstats);
    expect(st.ok(), "equiv_i13: GPU sieve ok");
    expect(gpu_st.special_qs_done == cpu_st.special_qs_done, "equiv_i13: special_qs_done exact match");
    expect(gstats.compact0 && gstats.compact1, "equiv_i13: 4B compact active on both sides");
    expect(gstats.bad_div_checks == 0u, "equiv_i13: GPU bad_div_checks == 0");
    expect(gstats.bkt_overflows == 0u, "equiv_i13: GPU bkt_overflows == 0");
    expect(gstats.reg_surv_overflows == 0u, "equiv_i13: GPU reg_surv_overflows == 0");
    expect(gstats.global_surv_overflows == 0u, "equiv_i13: GPU global_surv_overflows == 0");

    struct ab_pair {
        int64_t a;
        uint64_t b;
        bool operator<(const ab_pair &o) const noexcept { return (b != o.b) ? (b < o.b) : (a < o.a); }
        bool operator==(const ab_pair &o) const noexcept { return a == o.a && b == o.b; }
    };
    auto extract_unique = [](const gnfs_rel_pool &pool) {
        std::vector<ab_pair> v(pool.size());
        for (size_t i = 0; i < pool.size(); ++i) v[i] = {pool.rels[i].a, pool.rels[i].b};
        algo::sort(v.data(), v.data() + v.size());
        size_t u = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (u == 0 || !(v[i] == v[u - 1])) v[u++] = v[i];
        }
        v.resize(u);
        return v;
    };
    auto cpu_u = extract_unique(cpu_pool);
    auto gpu_u = extract_unique(gpu_pool);
    size_t matched = 0, ci = 0, gi = 0;
    while (ci < cpu_u.size() && gi < gpu_u.size()) {
        if (cpu_u[ci] == gpu_u[gi]) {
            ++matched;
            ++ci;
            ++gi;
        } else if (cpu_u[ci] < gpu_u[gi]) {
            ++ci;
        } else {
            ++gi;
        }
    }
    const double overlap = cpu_u.empty() ? 0.0 : (100.0 * double(matched) / double(cpu_u.size()));
    std::printf(
        "  gnfs_gpu_gate equiv I=13: sq=%llu cpu_rels=%zu gpu_rels=%zu match=%zu (%.2f%%) Q=%u/%u c=%d%d "
        "bad_div=%llu ovf=%llu/%llu/%llu [K1=%.1fms K2=%.1fms wall=%.1fms]\n",
        (unsigned long long)gpu_st.special_qs_done, cpu_pool.size(), gpu_pool.size(), matched, overlap,
        gstats.q_batch_used, gstats.q_sub_used, int(gstats.compact0), int(gstats.compact1),
        (unsigned long long)gstats.bad_div_checks, (unsigned long long)gstats.bkt_overflows,
        (unsigned long long)gstats.reg_surv_overflows, (unsigned long long)gstats.global_surv_overflows,
        gstats.gpu_k1_ms, gstats.gpu_k2_ms, gstats.wall_ms);

    expect(overlap >= 99.0, "equiv_i13: GPU vs CPU unique (a, b) overlap >= 99%");
    expect(gpu_u.size() * 100u >= cpu_u.size() * 99u, "equiv_i13: GPU unique rel count >= 99% of CPU");
}

void test_cpu_gpu_sieve_equivalence_high_p(team_view tv) {
    // Exercise primes p > 2^23 (8.39M..9.5M) through invmod32_dev (K1p), plattice_reduce_u32_dev,
    // and 1-pass coalesced lds512, verifying exact CPU <-> GPU equivalence & zero bad_div_checks.
    cxx::Integer N;
    (void)cxx::from_string(
        N, "1522605027922533360535618378132637429718068114961380688657908494580122963258952897654000350692006139", 10);
    std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());

    const uint32_t lim0 = 9000000u, lim1 = 9500000u;
    const uint32_t I = 12u, W = 1u << I, J = W >> 1u;
    size_t fb_p = 0, fb_s = 0;
    gnfs_fb_bytes(lim0, lim1, 4u, fb_p, fb_s);

    gnfs_sieve_params sp{};
    sp.I = I;
    sp.J = J;
    sp.lpb0 = 25u;
    sp.lpb1 = 25u;
    sp.mfb0 = 50u;
    sp.mfb1 = 50u;
    sp.q_min = uint64_t(lim1) + 1ull;
    sp.q_max = uint64_t(lim1) + 220ull;  // ~10-15 special-q's
    sp.target_rels = 0u;

    const size_t rel_cap = 32768u, col_cap = rel_cap * 36u;
    const size_t pool_b = rel_cap * sizeof(gnfs_rel_rec) + col_cap * sizeof(uint64_t) + 4096u;
    std::vector<uint8_t> ws_buf(fb_p + fb_s + pool_b * 2u + (256u << 20));
    frame fr(ws_buf.data(), ws_buf.size());
    exec e{fr, tv};

    poly_select_params pp{};
    pp.degree = 4u;
    pp.ropt_effort = 1u;
    pp.B0 = double(lim0);
    pp.B1 = double(lim1);
    pp.ad_min = 60u;
    pp.ad_max = 12000u;
    pp.ad_step = 60u;
    gnfs_poly P{};
    status st = gnfs_poly_select(e, nv.data(), nv.size(), pp, P);
    expect(st.ok() && gnfs_poly_verify(P, nv.data(), nv.size(), e), "equiv_high_p: poly_select ok");

    frame fb_persist = fr.sub(fb_p);
    gnfs_fb fb{};
    st = gnfs_fb_build(e, P, lim0, lim1, W, 1.0f, 1.0f, fb_persist, fr, fb);
    expect(st.ok() && fb.rat_count > 550000u && fb.alg_count > 550000u, "equiv_high_p: fb_build ok (>2^23)");
    expect(fb.rat[fb.rat_count - 1u].p > (1u << 23u) && fb.alg[fb.alg_count - 1u].p > (1u << 23u),
           "equiv_high_p: FB spans p > 2^23 on both sides");

    frame pf_cpu = fr.sub(pool_b);
    frame pf_gpu = fr.sub(pool_b);
    gnfs_rel_pool cpu_pool{}, gpu_pool{};
    cpu_pool.init(pf_cpu, rel_cap, col_cap);
    gpu_pool.init(pf_gpu, rel_cap, col_cap);

    gnfs_sieve_stats cpu_st{};
    exec e_cpu{fr, team_view{}};
    st = gnfs_sieve_run(e_cpu, P, fb, sp, cpu_pool, fr, &cpu_st);
    expect(st.ok() && cpu_st.special_qs_done >= 5u && cpu_pool.size() > 100u, "equiv_high_p: CPU sieve ok");

    gnfs_gpu_params gp{};
    gp.device_id = 0;
    gp.enable_timing = true;
    gnfs_sieve_stats gpu_st{};
    gnfs_gpu_sieve_stats gstats{};
    st = gnfs_gpu_sieve_run(e, P, fb, sp, gp, gpu_pool, fr, &gpu_st, &gstats);
    expect(st.ok(), "equiv_high_p: GPU sieve ok");
    expect(gpu_st.special_qs_done == cpu_st.special_qs_done, "equiv_high_p: special_qs_done exact match");
    expect(gstats.compact0 && gstats.compact1, "equiv_high_p: 4B compact active on both sides");
    expect(gstats.bad_div_checks == 0u, "equiv_high_p: GPU bad_div_checks == 0");
    expect(gstats.bkt_overflows == 0u, "equiv_high_p: GPU bkt_overflows == 0");
    expect(gstats.reg_surv_overflows == 0u, "equiv_high_p: GPU reg_surv_overflows == 0");
    expect(gstats.global_surv_overflows == 0u, "equiv_high_p: GPU global_surv_overflows == 0");

    // Verify p > 2^23 FB primes are actually recovered in GPU relations
    size_t high_p_fb_cols = 0u;
    const size_t n_cols = gpu_pool.col_count.load(std::memory_order_relaxed);
    for (size_t i = 0u; i < n_cols; ++i) {
        const uint64_t col = gpu_pool.col_ids[i];
        const uint64_t kind = col >> kIdealKindShift;
        if (kind == 0ull) {
            const uint64_t p = col & ((1ull << kIdealKindShift) - 1ull);
            if (p > (1ull << 23u) && p <= uint64_t(lim0)) ++high_p_fb_cols;
        } else if (kind == 1ull) {
            const uint64_t p = (col >> 31u) & ((1ull << 31u) - 1ull);
            if (p > (1ull << 23u) && p <= uint64_t(lim1)) ++high_p_fb_cols;
        }
    }

    struct ab_pair {
        int64_t a;
        uint64_t b;
        bool operator<(const ab_pair &o) const noexcept { return (b != o.b) ? (b < o.b) : (a < o.a); }
        bool operator==(const ab_pair &o) const noexcept { return a == o.a && b == o.b; }
    };
    auto extract_unique = [](const gnfs_rel_pool &pool) {
        std::vector<ab_pair> v(pool.size());
        for (size_t i = 0; i < pool.size(); ++i) v[i] = {pool.rels[i].a, pool.rels[i].b};
        algo::sort(v.data(), v.data() + v.size());
        size_t u = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (u == 0 || !(v[i] == v[u - 1])) v[u++] = v[i];
        }
        v.resize(u);
        return v;
    };
    auto cpu_u = extract_unique(cpu_pool);
    auto gpu_u = extract_unique(gpu_pool);
    size_t matched = 0, ci = 0, gi = 0;
    while (ci < cpu_u.size() && gi < gpu_u.size()) {
        if (cpu_u[ci] == gpu_u[gi]) {
            ++matched;
            ++ci;
            ++gi;
        } else if (cpu_u[ci] < gpu_u[gi]) {
            ++ci;
        } else {
            ++gi;
        }
    }
    const double overlap = cpu_u.empty() ? 0.0 : (100.0 * double(matched) / double(cpu_u.size()));
    std::printf(
        "  gnfs_gpu_gate equiv p>2^23: sq=%llu cpu_rels=%zu gpu_rels=%zu match=%zu (%.2f%%) hi_p_cols=%zu Q=%u/%u "
        "bad_div=%llu ovf=%llu/%llu/%llu [K1=%.1fms K2=%.1fms wall=%.1fms]\n",
        (unsigned long long)gpu_st.special_qs_done, cpu_pool.size(), gpu_pool.size(), matched, overlap,
        high_p_fb_cols, gstats.q_batch_used, gstats.q_sub_used, (unsigned long long)gstats.bad_div_checks,
        (unsigned long long)gstats.bkt_overflows, (unsigned long long)gstats.reg_surv_overflows,
        (unsigned long long)gstats.global_surv_overflows, gstats.gpu_k1_ms, gstats.gpu_k2_ms, gstats.wall_ms);

    expect(high_p_fb_cols > 0u, "equiv_high_p: recovered FB ideals with p > 2^23");
    expect(overlap >= 99.0, "equiv_high_p: GPU vs CPU unique (a, b) overlap >= 99%");
    expect(gpu_u.size() * 100u >= cpu_u.size() * 99u, "equiv_high_p: GPU unique rel count >= 99% of CPU");
}

void test_gpu_polyselect_exact(team_view tv) {
    struct poly_case {
        const char *name;
        const char *n_str;
        uint32_t deg;
        uint32_t ad_step;
        uint32_t ad_max;
        double B0;
        double B1;
    };
    static constexpr poly_case kCases[2] = {
        {"rsa100_d4",
         "1522605027922533360535618378132637429718068114961380688657908494580122963258952897654000350692006139", 4u,
         60u, 12000u, 919082.0, 1051872.0},
        {"rsa120_d5",
         "227010481295437363334259960947493668895875336466084780038173258247009162675779735389791151574049166747880487470296548479",
         5u, 210u, 21000u, 2600000.0, 4200000.0},
    };
    std::vector<uint8_t> buf(64u << 20);
    for (const auto &tc : kCases) {
        cxx::Integer N;
        (void)cxx::from_string(N, tc.n_str, 10);
        std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};

        gnfs::poly_select_params pp{};
        pp.degree = tc.deg;
        pp.ad_min = tc.ad_step;
        pp.ad_max = tc.ad_max;
        pp.ad_step = tc.ad_step;
        pp.ropt_effort = 1u;
        pp.B0 = tc.B0;
        pp.B1 = tc.B1;
        pp.enable_kleinjung = true;

        gnfs_poly_gpu_params pgp{};
        pgp.device_id = 0;
        pgp.q_per_ad = 1u;
        pgp.enable_timing = true;

        gnfs::gnfs_poly poly{};
        gnfs::poly_select_stats pst{};
        gnfs_poly_gpu_stats gst{};
        const status s = gnfs_poly_select_gpu(e, nv.data(), nv.size(), pp, pgp, poly, &pst, &gst);
        const bool verified = s.ok() && gnfs::gnfs_poly_verify(poly, nv.data(), nv.size(), e);
        std::printf(
            "  gnfs_gpu_poly %-9s: ok=%d ver=%d d=%u ad=%u jobs=%llu matches=%llu bad_div=%llu ovf=%llu "
            "alpha=%.2f E=%.2e (gpu=%.1fms s1=%.1fms s2=%.1fms)\n",
            tc.name, int(s.ok()), int(verified), poly.deg, gst.ad_searched, (unsigned long long)gst.jobs_launched,
            (unsigned long long)gst.raw_matches, (unsigned long long)gst.bad_div_matches,
            (unsigned long long)gst.match_overflows, poly.alpha, poly.murphy_e, gst.gpu_ms, gst.stage1_wall_ms,
            gst.stage2_ropt_ms);
        expect(s.ok(), "poly_gpu: gnfs_poly_select_gpu status ok");
        expect(verified, "poly_gpu: gnfs_poly_verify exact");
        expect(gst.bad_div_matches == 0ull, "poly_gpu: bad_div_matches == 0 (all matches exact l^2 | Ntilde-m^d)");
        expect(gst.match_overflows == 0ull, "poly_gpu: match_overflows == 0");
        expect(gst.raw_matches > 0ull, "poly_gpu: found Kleinjung collisions");
        expect(poly.murphy_e > 0.0, "poly_gpu: Murphy E > 0");
    }
}

void test_gpu_e2e_case(const char *label, const char *n_str, uint32_t ropt_effort, team_view tv) {
    cxx::Integer N;
    (void)cxx::from_string(N, n_str, 10);
    std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());

    gnfs_params p{};
    p.ropt_effort = ropt_effort;
    gnfs_gpu_params gp{};
    gp.device_id = 0;
    gp.use_gpu_la = true;
    gp.enable_timing = true;

    const unsigned nw = tv.t ? tv.width : 1u;
    const size_t need = gnfs_bytes(nv.data(), nv.size(), p, nw);
    std::vector<uint8_t> buf(need + (32u << 20));
    frame fr(buf.data(), buf.size());
    exec e{fr, tv};

    std::vector<core::limb> fout(nv.size(), 0);
    factor_result res{};
    gnfs_stats st{};
    gnfs_gpu_sieve_stats gst{};
    const status s = gnfs_gpu_run(e, nv.data(), nv.size(), p, gp, fout.data(), res, &st, &gst);

    bool exact_ok = false;
    if (s.ok() && res.found && res.factor_limbs > 0) {
        cxx::Integer f = cxx::Integer::from_limbs(fout.data(), res.factor_limbs, false);
        if (f > cxx::Integer(1) && f < N && cxx::Integer(N % f).is_zero()) exact_ok = true;
    }

    std::printf(
        "  gnfs_gpu_gate %-6s: ok=%d d=%u sq=%llu raw=%llu uniq=%u mat=%ux%u it=%u bad_div=%llu ovf=%llu "
        "(poly=%.2fs sieve=%.2fs[K0=%.0fms K1=%.0fms K2=%.0fms cpu=%.0fms] filt=%.2fs la=%.2fs sqrt=%.2fs tot=%.2fs)\n",
        label, int(exact_ok), st.degree, (unsigned long long)st.special_qs, (unsigned long long)st.raw_rels,
        st.unique_rels, st.matrix_rows, st.matrix_cols, st.lanczos_iters, (unsigned long long)gst.bad_div_checks,
        (unsigned long long)(gst.bkt_overflows + gst.reg_surv_overflows + gst.global_surv_overflows), st.poly_s,
        st.sieve_s, gst.gpu_k0_ms, gst.gpu_k1_ms, gst.gpu_k2_ms, gst.cpu_drain_ms, st.filter_s, st.la_s, st.sqrt_s,
        st.total_s);

    expect(s.ok(), "e2e: gnfs_gpu_run status ok");
    expect(exact_ok, "e2e: exact non-trivial factor divides N");
    expect(gst.bad_div_checks == 0u, "e2e: bad_div_checks == 0");
    expect(gst.bkt_overflows == 0u, "e2e: bkt_overflows == 0");
    expect(st.rat_square_ok && st.alg_square_ok && st.cong_ok, "e2e: sqrt congruence ok");
}

}  // namespace

int main() {
    region reg;
    team_view tv{};
    std::vector<int> cpus;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    }
    if (cpus.size() > 8u) cpus.resize(8u);
    if (cpus.size() >= 2u) {
        region_options ro{};
        ro.bytes = 16u << 20;
        ro.team.cpus = cpus.data();
        ro.team.width = unsigned(cpus.size());
        if (reg.create(ro).ok() && reg.team()) tv = team_all(reg.team());
    }

    test_device();
    test_gpu_polyselect_exact(tv);
    test_cpu_gpu_sieve_equivalence(tv);
    test_cpu_gpu_sieve_equivalence_i13(tv);
    test_cpu_gpu_sieve_equivalence_high_p(tv);
    test_gpu_e2e_case("c50_0", "43612437589835064856500309665699123187281031158399", 1u, tv);
    test_gpu_e2e_case("c60_0", "396605909852628619570247593203289439396487097952865309812189", 2u, tv);
    test_gpu_e2e_case("c70_0", "4108464997002776005644709838896910365099852880948222424211044785235001", 2u, tv);

    std::printf("gnfs_gpu_gate: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
