// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for GNFS (src/factor/gnfs/* and unified parallel src/factor/filter.cpp):
//   1. Degree-general F_p[x] root finding & irreducibility (deg 3, 4, 5, 6) vs brute-force
//   2. 2D special-q Gauss reduction & Franke-Kleinjung plattice exact enumeration vs brute-force
//   3. Polynomial selection (Base-m + Kleinjung + size-opt + 2D ropt + Murphy alpha/E) & exact verification
//   4. Parallel unified ideal filter (arbitrary LPs + 40 dense QC rows + DAG replay)
//   5. End-to-end GNFS factorization (c36 d=3, c42 d=3, c48 d=4 non-monic Kleinjung, 1T & 4T team)
//      with zero heap allocation verified by allocation_watch!
#include "cxx/integer.hpp"
#include "factor/filter.hpp"
#include "factor/gnfs.hpp"
#include "factor/gnfs/batch_smooth.hpp"
#include "factor/gnfs/fb.hpp"
#include "factor/gnfs/lattice.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "factor/gnfs/sieve.hpp"
#include "factor/gnfs/sqrt.hpp"
#include "nt/word.hpp"
#include "plan/mod.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sched.h>
#include <unistd.h>
#include <vector>

namespace {

using sbn4::Integer;
using sbn4::exec;
using sbn4::frame;
using sbn4::core::limb;
using namespace sbn4::factor;
using namespace sbn4::factor::gnfs;

Integer limbs_to_int(const limb *a, size_t nm) {
    size_t n = nm;
    while (n && a[n - 1] == 0) --n;
    return Integer::from_limbs(a, n, false);
}

std::vector<limb> int_to_vec(const Integer &x) {
    if (x.is_zero()) return {0};
    return std::vector<limb>(x.limbs(), x.limbs() + x.size());
}

bool is_prime_int(const Integer &x) {
    if (x <= Integer(1)) return false;
    auto v = int_to_vec(x);
    std::vector<uint8_t> buf(256u << 10);
    frame fr(buf.data(), buf.size());
    exec e{fr, {}};
    bool is_p = false;
    sbn4::nt::proof how{};
    auto st = sbn4::plan::is_prime_one(e, is_p, &how, v.data(), v.size());
    CHECK(st.ok());
    return is_p;
}

Integer make_prime(gate::rng &g, size_t bits) {
    const size_t nm = (bits + 63) / 64;
    std::vector<limb> m(nm, 0);
    for (;;) {
        for (size_t i = 0; i < nm; ++i) m[i] = g();
        const size_t rem = bits % 64;
        if (rem) m[nm - 1] &= (limb(1) << rem) - 1;
        m[(bits - 1) / 64] |= limb(1) << ((bits - 1) % 64);
        m[0] |= 1;
        Integer p = limbs_to_int(m.data(), nm);
        if (is_prime_int(p)) return p;
    }
}

void test_fp_roots_and_irred() {
    gate::rng g(0x9a11f001ull);
    const uint64_t test_primes[] = {2, 3, 5, 7, 13, 37, 101, 257, 1009};
    for (uint64_t p : test_primes) {
        for (uint32_t deg = 3u; deg <= 6u; ++deg) {
            for (int trial = 0; trial < 8; ++trial) {
                uint64_t c[kMaxDegree + 1]{};
                for (uint32_t i = 0; i <= deg; ++i) c[i] = g() % p;
                c[deg] = 1u + (g() % (p - 1u));

                uint64_t got[kMaxDegree]{};
                const uint32_t ngot = poly_roots_mod_u64(c, deg, p, got);

                std::vector<uint64_t> ref;
                for (uint64_t x = 0; x < p; ++x) {
                    uint64_t v = c[deg];
                    for (uint32_t i = deg; i-- > 0;) v = (v * x + c[i]) % p;
                    if (v == 0) ref.push_back(x);
                }
                CHECK(ngot == ref.size());
                for (uint32_t j = 0; j < ngot; ++j) CHECK(got[j] == ref[j]);
                if (ngot > 0) CHECK(!poly_is_irreducible_mod_u64(c, deg, p));
            }
        }
    }

    // Test 60-bit prime root finding & irreducibility on known split and irreducible polynomials
    const uint64_t big_p = (1ull << 60) - 93ull;  // check prime
    uint64_t p60 = (1ull << 60) - 1ull;
    while (!sbn4::nt::is_prime(p60)) p60 -= 2ull;
    (void)big_p;
    // Build (x - 11)(x - 23)(x - 37)(x - 41)(x - 53) mod p60
    const uint64_t rs[5] = {11, 23, 37, 41, 53};
    uint64_t prod[6] = {1, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j >= 1; --j) {
            const uint64_t term = uint64_t((sbn4::nt::u128(prod[j]) * (p60 - rs[i])) % p60);
            prod[j] = (prod[j - 1] + term) % p60;
        }
        prod[0] = uint64_t((sbn4::nt::u128(prod[0]) * (p60 - rs[i])) % p60);
    }
    uint64_t got60[6]{};
    const uint32_t n60 = poly_roots_mod_u64(prod, 5u, p60, got60);
    CHECK(n60 == 5u);
    for (int i = 0; i < 5; ++i) CHECK(got60[i] == rs[i]);
    CHECK(!poly_is_irreducible_mod_u64(prod, 5u, p60));
}

void test_qlattice_and_plattice() {
    gate::rng g(0x9a11f002ull);

    // 1. Verify 2D skewed Gauss reduction determinant & congruence invariants
    for (int t = 0; t < 100; ++t) {
        uint64_t q = 10007ull + (g() % 100000ull) * 2ull;
        while (!sbn4::nt::is_prime(q)) q += 2ull;
        const uint64_t rq = 1ull + (g() % (q - 1ull));
        const double skew = 0.25 + double(g() % 200u);
        qlattice L{};
        qlattice_reduce(q, rq, skew, L);
        const __int128 det = __int128(L.a0) * L.b1 - __int128(L.a1) * L.b0;
        CHECK(det == __int128(q) || det == -__int128(q));
        CHECK(sbn4::nt::smod(L.a0 - L.b0 * int64_t(rq), q) == 0);
        CHECK(sbn4::nt::smod(L.a1 - L.b1 * int64_t(rq), q) == 0);
    }

    // 2. Exhaustively verify Franke-Kleinjung plattice walk against brute-force (i, j) enumeration!
    const uint32_t W = 256u;
    const uint32_t J = 128u;
    const uint64_t N_pts = uint64_t(W) * uint64_t(J);
    const int64_t i_half = int64_t(W >> 1);
    const uint32_t w_mask = W - 1u;

    for (int t = 0; t < 200; ++t) {
        uint32_t p = W + 1u + uint32_t(g() % 4096u) * 2u;
        while (!sbn4::nt::is_prime(p)) p += 2u;
        const uint32_t rp = 1u + uint32_t(g() % (p - 1u));

        plattice_step st{};
        plattice_reduce(p, rp, W, st);

        std::vector<uint64_t> fk_pts;
        uint64_t k = uint64_t(W >> 1);
        for (;;) {
            const uint32_t x = uint32_t(k) & w_mask;
            k += (x >= st.a0) ? st.inc0 : ((x < st.w_minus_a1) ? st.inc1 : st.inc2);
            if (k >= N_pts) break;
            fk_pts.push_back(k);
        }

        std::vector<uint64_t> brute_pts;
        for (uint32_t j = 1u; j < J; ++j) {
            for (uint32_t x = 0; x < W; ++x) {
                const int64_t i = int64_t(x) - i_half;
                const uint64_t lhs = sbn4::nt::smod(i, p);
                const uint64_t rhs = (uint64_t(j) * uint64_t(rp)) % p;
                if (lhs == rhs) brute_pts.push_back(uint64_t(j) * W + x);
            }
        }
        CHECK(fk_pts.size() == brute_pts.size());
        for (size_t idx = 0; idx < fk_pts.size() && idx < brute_pts.size(); ++idx) {
            CHECK(fk_pts[idx] == brute_pts[idx]);
        }
    }
}

void test_poly_select_and_ropt() {
    gate::rng g(0x9a11f003ull);
    std::vector<uint8_t> buf(4u << 20);
    frame fr(buf.data(), buf.size());
    exec e{fr, {}};

    for (size_t half_bits : {size_t(70), size_t(95), size_t(120)}) {
        const Integer p = make_prime(g, half_bits);
        const Integer q = make_prime(g, half_bits);
        const Integer N = p * q;
        auto nv = int_to_vec(N);

        poly_select_params pp{};
        pp.degree = (half_bits <= 75) ? 3u : 4u;
        pp.ropt_effort = 1u;
        pp.enable_kleinjung = true;

        gnfs_poly P{};
        poly_select_stats ps{};
        bool lucky = false;
        limb lf[16]{};
        size_t lfn = 0;
        sbn4::status st{};
        {
            allocation_watch_start();
            st = gnfs_poly_select(e, nv.data(), nv.size(), pp, P, &ps, &lucky, lf, &lfn);
            CHECK(allocation_watch_stop() == 0u);
        }
        CHECK(st.ok());
        CHECK(!lucky);
        CHECK(gnfs_poly_verify(P, nv.data(), nv.size(), e));
        CHECK(P.deg == pp.degree);
        CHECK(P.skew > 0.0 && P.murphy_e > 0.0);
        std::printf("  gnfs_gate poly %zub: deg=%u g1=%.0f lognorm=%.2f alpha=%.2f E=%.3e cands=%u ropt=%u\n",
                    half_bits * 2u, P.deg, P.g1_d, P.lognorm, P.alpha, P.murphy_e, ps.candidates_tested,
                    ps.ropt_tested);
    }
}

void test_bad_ideal_hensel_tree() {
    // Construct a deliberately ramified polynomial with repeated roots at p=2, 3, 5 AND 2^2 | c_d:
    //   f(x) = 4*x^3 + 12*x^2 + 9*x + 27  (at p=2: 4x^3+12x^2+9x+27 == x+1; wait make p=3 repeated:
    //   f(x) = 9*x^3 + 9*x^2 + 3*x + 2 -> projective bad at p=3: 3 | c3 and 3 | c2!)
    //   Better: f(x) = 4*x^3 + 4*x^2 + x + 5 => mod 2: x + 1, projective bad (2 | c3 && 2 | c2)!
    //   And mod 3: f(x) = x^3 + x^2 + x + 2 = (x-1)^2 * (x+3) - wait check (x-1)^2 (x+2) = x^3 - 3x + 2 => mod 3: x^3 + 2 = (x+2)^3!
    gnfs_poly P{};
    P.deg = 3u;
    P.c[3].set_u64(4);
    P.c[2].set_u64(12);
    P.c[1].set_u64(9);
    P.c[0].set_u64(2);  // mod 3: 4x^3 + 2 = (x+2)^3 (triple root r=1? 4*1+2=6=0 mod 3 -> triple root at r=1!)
                        // mod 2: projective bad (2|4 and 2|12)!
    P.g1.set_u64(1);
    P.g0.set_u64(100);
    std::vector<uint8_t> pbuf(4u << 20), sbuf(4u << 20);
    frame pf(pbuf.data(), pbuf.size()), sf(sbuf.data(), sbuf.size());
    exec e{sf, {}};

    gnfs_fb fb{};
    sbn4::status st{};
    {
        allocation_watch_start();
        st = gnfs_fb_build(e, P, 200u, 200u, 64u, 1.0f, 1.0f, pf, sf, fb);
        CHECK(allocation_watch_stop() == 0u);
    }
    CHECK(st.ok());
    CHECK(fb.bad_root_count >= 2u);  // detected both p=2 projective bad AND p=3 affine triple root!
    CHECK(fb.qc_count == kNumQC);
    // Test classifying primitive pairs hitting p=2 projective (b even, a odd) and p=3 affine (a == b mod 3)
    uint64_t cols[2]{};
    const int n2 = gnfs_classify_alg_prime(fb, P, 2, 3, 5, 2, cols);
    CHECK(n2 >= 0);
    const int n3 = gnfs_classify_alg_prime(fb, P, 3, 2, 4, 1, cols);
    CHECK(n3 >= 0);
}

void test_batch_smooth() {
    gate::rng g(0x9a11f009ull);
    std::vector<uint8_t> persist_buf(512u << 10);
    std::vector<uint8_t> scratch_buf(8u << 20);
    frame pf(persist_buf.data(), persist_buf.size());
    frame sf(scratch_buf.data(), scratch_buf.size());
    exec e{sf, {}};

    // Test 1: full range [2, 2000] on 256 diverse 64..127-bit numbers (even, powers, smooth, rough, zero, 1)
    batch_smooth_ctx ctx1{};
    {
        allocation_watch_start();
        auto st = batch_smooth_build(e, 2u, 2000u, pf, sf, ctx1);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
        CHECK(ctx1.P_n > 0u);
    }

    // Collect primes <= 2000 and rough primes > 2000 for exact ground-truth construction
    std::vector<uint64_t> sm_p, lg_p;
    for (uint64_t p = 2; p <= 2000; ++p)
        if (sbn4::nt::is_prime(p)) sm_p.push_back(p);
    for (uint64_t p = 2003; lg_p.size() < 200; p += 2)
        if (sbn4::nt::is_prime(p)) lg_p.push_back(p);

    constexpr size_t K = 256;
    std::vector<sbn4::nt::u128> vals(K), exp_sm(K), exp_rg(K), got_sm(K), got_rg(K);
    vals[0] = 0;
    exp_sm[0] = 0;
    exp_rg[0] = 0;
    vals[1] = 1;
    exp_sm[1] = 1;
    exp_rg[1] = 1;
    vals[2] = sbn4::nt::u128(1) << 120;
    exp_sm[2] = vals[2];
    exp_rg[2] = 1;
    for (size_t i = 3; i < K; ++i) {
        sbn4::nt::u128 sm = 1, rg = 1;
        const int n_sm = int(g() % 7u);
        for (int j = 0; j < n_sm; ++j) {
            const uint64_t p = sm_p[g() % sm_p.size()];
            if (sm <= (sbn4::nt::u128(1) << 62) / p) sm *= p;
        }
        const int n_rg = int(g() % 3u);
        for (int j = 0; j < n_rg; ++j) {
            const uint64_t q = (j == 0 && (i & 1u)) ? (1000000007ull + 2ull * (g() % 50000u)) : lg_p[g() % lg_p.size()];
            uint64_t qp = q;
            while (!sbn4::nt::is_prime(qp)) qp += 2ull;
            if (rg <= (sbn4::nt::u128(1) << 62) / qp) rg *= qp;
        }
        vals[i] = sm * rg;
        exp_sm[i] = sm;
        exp_rg[i] = rg;
    }

    {
        allocation_watch_start();
        auto st = batch_smooth_extract(e, ctx1, vals.data(), K, got_sm.data(), got_rg.data(), sf);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
    }
    for (size_t i = 0; i < K; ++i) {
        CHECK(got_sm[i] == exp_sm[i]);
        CHECK(got_rg[i] == exp_rg[i]);
    }

    // Test 2: interval [1000, 5000] (primes < 1000 must stay in rough_out!)
    pf = frame(persist_buf.data(), persist_buf.size());
    batch_smooth_ctx ctx2{};
    CHECK(batch_smooth_build(e, 1000u, 5000u, pf, sf, ctx2).ok());
    const sbn4::nt::u128 v_mix = sbn4::nt::u128(2 * 3 * 5 * 7 * 997ull) * sbn4::nt::u128(1009ull * 1009ull) *
                                 sbn4::nt::u128(4999ull) * sbn4::nt::u128(1000003ull);
    sbn4::nt::u128 gs = 0, gr = 0;
    CHECK(batch_smooth_extract(e, ctx2, &v_mix, 1, &gs, &gr, sf).ok());
    CHECK(gs == sbn4::nt::u128(1009ull * 1009ull) * sbn4::nt::u128(4999ull));
    CHECK(gr == sbn4::nt::u128(2 * 3 * 5 * 7 * 997ull) * sbn4::nt::u128(1000003ull));
}

void test_gnfs_semiprimes(const sbn4::team_view &tv) {
    gate::rng g(0x9a11f010ull);
    struct case_spec {
        const char *label;
        size_t half_bits;
        uint32_t force_deg;
        bool use_team;
        bool enable_kl;
        bool use_bs;
        bool use_spool;
    };
    const case_spec cases[] = {
        {"c36_d3_1T", 60, 3, false, false, false, false},
        {"c42_d3_4T", 70, 3, true, true, true, false},
        {"c42_spool", 70, 3, true, true, false, true},
        {"c48_d4_4T", 80, 4, true, true, false, false},
    };

    char wd_path[128]{};
    std::snprintf(wd_path, sizeof(wd_path), "build/gnfs_gate_wd_%ld", long(::getpid()));

    for (const auto &c : cases) {
        if (gate::asan && c.half_bits >= 80) continue;
        const Integer p = make_prime(g, c.half_bits);
        const Integer q = make_prime(g, c.half_bits);
        const Integer N = p * q;
        auto nv = int_to_vec(N);

        gnfs_params gp{};
        gp.degree = c.force_deg;
        gp.enable_kleinjung = c.enable_kl;
        gp.use_batch_smooth = c.use_bs;
        gp.ropt_effort = 1u;
        if (c.use_spool) gp.work_dir = wd_path;
        // Tight small-case bounds so gate stays super fast (<= 5 s total!)
        if (c.half_bits <= 60) {
            gp.lim0 = 6000;
            gp.lim1 = 6000;
            gp.lpb0 = 15;
            gp.lpb1 = 15;
            gp.mfb0 = 30;
            gp.mfb1 = 30;
            gp.I = 8;
        } else if (c.half_bits <= 70) {
            gp.lim0 = 12000;
            gp.lim1 = 12000;
            gp.lpb0 = 16;
            gp.lpb1 = 16;
            gp.mfb0 = 32;
            gp.mfb1 = 32;
            gp.I = 9;
        } else {
            gp.lim0 = 24000;
            gp.lim1 = 28000;
            gp.lpb0 = 17;
            gp.lpb1 = 17;
            gp.mfb0 = 34;
            gp.mfb1 = 34;
            gp.I = 9;
        }

        const unsigned nw = (c.use_team && tv.t) ? tv.width : 1u;
        const size_t need = gnfs_bytes(nv.data(), nv.size(), gp, nw);
        std::vector<uint8_t> buf(need + (8u << 20));
        frame fr(buf.data(), buf.size());
        exec e{fr, c.use_team ? tv : sbn4::team_view{}};

        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats gst{};
        sbn4::status st{};
        {
            allocation_watch_start();
            st = gnfs_run(e, nv.data(), nv.size(), gp, fout.data(), res, &gst);
            CHECK(allocation_watch_stop() == 0u);
        }
        if (c.use_spool) (void)::rmdir(wd_path);
        CHECK(st.ok());
        CHECK(res.found);
        if (res.found) {
            const Integer f = limbs_to_int(fout.data(), res.factor_limbs);
            CHECK(f == p || f == q);
            CHECK(Integer(N % f).is_zero());
        }
        std::printf(
            "  gnfs_gate %-10s: deg=%u sq=%llu free=%u raw=%llu uniq=%u mat=%ux%u it=%u deps=%u/%u "
            "sq(r=%u a=%u c=%u fail=%u) (poly=%.2fs sieve=%.2fs filt=%.2fs la=%.2fs sqrt=%.2fs tot=%.2fs)\n",
            c.label, gst.degree, (unsigned long long)gst.special_qs, gst.free_rels, (unsigned long long)gst.raw_rels,
            gst.unique_rels, gst.matrix_rows, gst.matrix_cols, gst.lanczos_iters, gst.deps_tried, gst.deps_found,
            unsigned(gst.rat_square_ok), unsigned(gst.alg_square_ok), unsigned(gst.cong_ok),
            unsigned(gst.sqrt_fail_stage), gst.poly_s, gst.sieve_s, gst.filter_s, gst.la_s, gst.sqrt_s, gst.total_s);
    }
}

void test_gnfs_resume_and_merge(const sbn4::team_view &tv) {
    gate::rng g(0x9a11f099ull);
    const unsigned pbits = gate::asan ? 48u : 54u;
    const Integer p = make_prime(g, pbits);
    const Integer q = make_prime(g, pbits);
    const Integer N = p * q;
    const Integer N_wrong = N + Integer(2);
    auto nv = int_to_vec(N);
    auto nv_wrong = int_to_vec(N_wrong);

    char wd_a[160]{}, wd_b[160]{}, poly_p[200]{};
    std::snprintf(wd_a, sizeof(wd_a), "build/gnfs_gate_resA_%ld", long(::getpid()));
    std::snprintf(wd_b, sizeof(wd_b), "build/gnfs_gate_resB_%ld", long(::getpid()));
    std::snprintf(poly_p, sizeof(poly_p), "%s/poly.bin", wd_a);

    gnfs_params base{};
    base.degree = 3u;
    base.lim0 = gate::asan ? 3000u : 5000u;
    base.lim1 = gate::asan ? 3000u : 5000u;
    base.lpb0 = gate::asan ? 13u : 14u;
    base.lpb1 = gate::asan ? 13u : 14u;
    base.mfb0 = gate::asan ? 26u : 28u;
    base.mfb1 = gate::asan ? 26u : 28u;
    base.I = 8u;
    base.ropt_effort = 1u;
    base.enable_kleinjung = false;
    base.work_dir = wd_a;

    const unsigned nw = tv.t ? tv.width : 1u;
    const size_t need = gnfs_bytes(nv.data(), nv.size(), base, nw);
    std::vector<uint8_t> buf(need + (8u << 20));

    // 1. Stage-decoupled --poly-only -> persists poly.bin & verifies N-hash rejection
    {
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};
        gnfs_params gp = base;
        gp.poly_only = true;
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats gst{};
        allocation_watch_start();
        const auto st = gnfs_run(e, nv.data(), nv.size(), gp, fout.data(), res, &gst);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
        CHECK(!res.found);
        CHECK(gnfs_file_exists(poly_p));

        gnfs_poly bad_p{};
        allocation_watch_start();
        const auto st_bad = gnfs_poly_load(poly_p, nv_wrong.data(), nv_wrong.size(), e, bad_p);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(!st_bad.ok());
    }

    // 2. Sieve shard A: q in [5001, 5600] into wd_a, then simulate a hard crash mid-flush by appending junk bytes!
    uint64_t rels_a = 0;
    {
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};
        gnfs_params gp = base;
        gp.resume_workdir = true;
        gp.sieve_only = true;
        gp.q_min = gate::asan ? 3001u : 5001u;
        gp.q_max = gate::asan ? 3500u : 5600u;
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats gst{};
        allocation_watch_start();
        const auto st = gnfs_run(e, nv.data(), nv.size(), gp, fout.data(), res, &gst);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
        CHECK(gst.raw_rels > 0u);
        rels_a = gst.raw_rels;
    }
    auto append_junk = [](const char *dir, const char *name) {
        char fp[256];
        std::snprintf(fp, sizeof(fp), "%s/%s", dir, name);
        std::FILE *f = std::fopen(fp, "ab");
        if (f) {
            const uint8_t junk[137]{0xAB};
            (void)std::fwrite(junk, 1, sizeof(junk), f);
            std::fclose(f);
        }
    };
    append_junk(wd_a, "rels_meta.bin");
    append_junk(wd_a, "rels_cols.bin");
    append_junk(wd_a, "rels_ab.bin");

    // 3. Sieve shard B: q in [5601, 6400] into wd_b reusing wd_a/poly.bin
    uint64_t rels_b = 0;
    {
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};
        gnfs_params gp = base;
        gp.work_dir = wd_b;
        gp.poly_file = poly_p;
        gp.sieve_only = true;
        gp.q_min = gate::asan ? 3501u : 5601u;
        gp.q_max = gate::asan ? 4200u : 6400u;
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats gst{};
        allocation_watch_start();
        const auto st = gnfs_run(e, nv.data(), nv.size(), gp, fout.data(), res, &gst);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
        CHECK(gst.raw_rels > 0u);
        rels_b = gst.raw_rels;
    }

    // 4. Merge shard B -> shard A (tests crash-tail ftruncate recovery + cross-shard append, zero heap!)
    {
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};
        gnfs_poly loaded{};
        CHECK(gnfs_poly_load(poly_p, nv.data(), nv.size(), e, loaded).ok());
        size_t added = 0;
        allocation_watch_start();
        const auto st = gnfs_spool_merge_dirs(wd_a, wd_b, nv.data(), nv.size(), loaded, fr, &added);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
        CHECK(added == rels_b);
    }

    // 5. Resume wd_a (keeps poly.bin + merged rels, tops up any remaining waves if needed, extracts exact factor!)
    {
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};
        gnfs_params gp = base;
        gp.resume_workdir = true;
        std::vector<limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats gst{};
        allocation_watch_start();
        const auto st = gnfs_run(e, nv.data(), nv.size(), gp, fout.data(), res, &gst);
        CHECK(allocation_watch_stop() == 0u);
        CHECK(st.ok());
        CHECK(res.found);
        CHECK(gst.raw_rels >= rels_a + rels_b);
        if (res.found) {
            const Integer f = limbs_to_int(fout.data(), res.factor_limbs);
            CHECK(f == p || f == q);
            CHECK(Integer(N % f).is_zero());
        }
        std::printf("  gnfs_gate c33_resume: shardA=%llu shardB=%llu final_raw=%llu mat=%ux%u tot=%.2fs\n",
                    (unsigned long long)rels_a, (unsigned long long)rels_b, (unsigned long long)gst.raw_rels,
                    gst.matrix_rows, gst.matrix_cols, gst.total_s);
    }

    // Cleanup shard B & both empty dirs
    {
        gnfs_rel_spool tmp{};
        std::snprintf(tmp.dir_path, sizeof(tmp.dir_path), "%s", wd_b);
        tmp.close_and_cleanup(true);
        char pb[200];
        std::snprintf(pb, sizeof(pb), "%s/poly.bin", wd_b);
        gnfs_unlink_file(pb);
        (void)::rmdir(wd_b);
        (void)::rmdir(wd_a);
    }
}

}  // namespace

int main() {
    sbn4::region reg;
    sbn4::team_view tv{};
    std::vector<int> cpus;
    if (!gate::asan) {
        cpu_set_t set;
        if (sched_getaffinity(0, sizeof set, &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        if (cpus.size() > 4u) cpus.resize(4u);
        if (cpus.size() >= 2u) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            (void)sched_setaffinity(0, sizeof self, &self);
            sbn4::region_options ropt{};
            ropt.bytes = 16u << 20;
            ropt.team.cpus = cpus.data();
            ropt.team.width = unsigned(cpus.size());
            auto tst = reg.create(ropt);
            CHECK(tst.ok() && reg.team() != nullptr);
            if (reg.team()) tv = sbn4::team_all(reg.team());
        }
    }

    test_fp_roots_and_irred();
    test_qlattice_and_plattice();
    test_poly_select_and_ropt();
    test_bad_ideal_hensel_tree();
    test_batch_smooth();
    test_gnfs_semiprimes(tv);
    test_gnfs_resume_and_merge(tv);

    return gate::finish("gnfs_gate");
}
