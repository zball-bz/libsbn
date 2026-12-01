// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for integer factorization (src/factor/, src/api/factor.hpp):
//   - Pollard P-1: Stage 1, Stage 1 simultaneous 2-factor collision backtrack, Stage 2 BSGS & src/poly/ multipoint
//     eval (including j_lo == 1 and D >= 210), Stage 2 simultaneous 2-factor acc == 0 backtrack (`factor fallback`),
//     > 1038-bit non-Montgomery fallback (1152b), and zero heap allocation (allocation_watch).
//   - General EECM/ECM (BBLP Thm 5.3 a = +1 Edwards Stage 1 + birational map -> Montgomery Stage 2A/2B):
//     * Boundary / trivial inputs (even, prime 2, curves == 0, B1 < 2)
//     * 8-lane AVX-512 IFMA Stage 1 across D = 2, 3, 4, 5, 10, 20 (56b, 128b, 192b, 256b, 512b, 1024b)
//     * Differential parity between Tier 2A (8-lane SIMD affine BSGS) and Tier 2B (src/poly/ multipoint eval)
//       on identical curves, including j_lo == 1 and multi-giant blocks
//     * > 1038-bit arbitrary-precision scalar fallback (1152b, Stage 1 + Stage 2 BSGS + Stage 2 Poly)
//     * Multi-threaded sbn4::team (width = 4) with atomic early-stop and zero heap allocation (allocation_watch).
#include "api/factor.hpp"
#include "api/mod.hpp"
#include "cxx/integer.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using sbn4::Integer;
using sbn4::exec;
using sbn4::frame;
using sbn4::core::limb;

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

// Deterministic exact-bitlength random prime.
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

// Construct a prime p >= 2^(min_bits - 1) such that p - 1 = (smooth product of small primes <= smooth_B) * extra_q.
// Guarantees p - 1 is smooth_B-smooth if extra_q == 1, or has largest prime factor extra_q if extra_q > smooth_B!
Integer make_pm1_prime(uint64_t smooth_B, uint64_t extra_q, size_t min_bits, uint64_t start_k = 1) {
    static constexpr uint32_t k_small[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
        101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199
    };
    Integer base(1);
    if (extra_q > 1) sbn4::cxx::mul(base, base, Integer(extra_q));
    size_t idx = 0;
    while (base.size() * 64 < min_bits + 4) {
        uint32_t pr = k_small[idx % (sizeof(k_small) / sizeof(k_small[0]))];
        if (pr <= smooth_B) sbn4::cxx::mul(base, base, Integer(pr));
        ++idx;
        if (idx > 500) sbn4::cxx::mul(base, base, Integer(2));
    }
    // Multiply by tiny smooth odd/even multipliers m <= smooth_B until base * m + 1 is prime!
    for (uint64_t k = start_k;; ++k) {
        // Check k is smooth_B-smooth.
        uint64_t t = k;
        for (uint32_t pr : k_small) {
            if (pr > smooth_B) break;
            while (t % pr == 0) t /= pr;
        }
        if (t != 1) continue;
        Integer p;
        sbn4::cxx::mul(p, base, Integer(k * 2));
        sbn4::cxx::add(p, p, Integer(1));
        if (is_prime_int(p)) return p;
    }
}

void verify_nontrivial_factor(const Integer &N, const limb *f_limbs, size_t fn, const char *tag) {
    CHECK_MSG(fn > 0, "%s: empty factor", tag);
    Integer f = limbs_to_int(f_limbs, fn);
    CHECK_MSG(f > Integer(1), "%s: factor <= 1", tag);
    CHECK_MSG(f < N, "%s: factor >= N", tag);
    Integer r;
    (void)sbn4::cxx::rem(r, N, f);
    CHECK_MSG(r.is_zero(), "%s: factor does not divide N", tag);
}

// Run pm1_run with exact pm1_bytes quote + optional allocation watch.
sbn4::factor_result run_pm1_checked(const Integer &N, const sbn4::pm1_params &p, std::vector<limb> &fout,
                                    bool watch, const char *tag) {
    auto nvec = int_to_vec(N);
    const size_t nm = nvec.size();
    fout.assign(nm, 0);
    size_t scratch_b = 0;
    CHECK_MSG(sbn4::pm1_bytes(nm, p, scratch_b).ok(), "%s: pm1_bytes failed", tag);
    std::vector<uint8_t> mem(scratch_b + 128);
    void *aligned = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem.data()) + 63) & ~uintptr_t(63));
    frame fr(aligned, scratch_b);
    exec e{fr, {}};
    sbn4::factor_result res{};
    auto call = [&]() { return sbn4::pm1_run(e, nvec.data(), nm, p, fout.data(), res); };
    sbn4::status st = watch ? gate::watched(call, tag) : call();
    CHECK_MSG(st.ok(), "%s: pm1_run status=%u", tag, unsigned(st.c));
    return res;
}

// Run ecm_run with exact ecm_bytes quote + optional team + optional allocation watch.
sbn4::factor_result run_ecm_checked(const Integer &N, const sbn4::ecm_params &p, std::vector<limb> &fout,
                                    sbn4::team_view tv, bool watch, const char *tag) {
    auto nvec = int_to_vec(N);
    const size_t nm = nvec.size();
    fout.assign(nm, 0);
    const unsigned threads = (tv.t && tv.width > 1) ? tv.width : 1u;
    size_t scratch_b = 0;
    CHECK_MSG(sbn4::ecm_bytes(nm, p, scratch_b, threads).ok(), "%s: ecm_bytes failed", tag);
    std::vector<uint8_t> mem(scratch_b + 128);
    void *aligned = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem.data()) + 63) & ~uintptr_t(63));
    frame fr(aligned, scratch_b);
    exec e{fr, tv};
    sbn4::factor_result res{};
    auto call = [&]() { return sbn4::ecm_run(e, nvec.data(), nm, p, fout.data(), res); };
    sbn4::status st = watch ? gate::watched(call, tag) : call();
    CHECK_MSG(st.ok(), "%s: ecm_run status=%u", tag, unsigned(st.c));
    return res;
}

// ============================================================================
// 1. Pollard P-1 tests (Stage 1, Stage 1 backtrack, Stage 2 BSGS & Poly, Stage 2 collision backtrack, >1038b)
// ============================================================================
void test_pm1(gate::rng &g) {
    // 1a. Stage 1 hits across 128b, 256b, 512b, and 1152b (nm > 16 non-Montgomery fallback!).
    const size_t widths[] = {128, 256, 512, 1152};
    for (size_t bits : widths) {
        const size_t pbits = (bits <= 128) ? 60 : 72;
        Integer p = make_pm1_prime(80, 1, pbits);
        Integer q = make_prime(g, bits - pbits);
        Integer N;
        sbn4::cxx::mul(N, p, q);

        sbn4::pm1_params pm{};
        pm.B1 = 100;
        pm.stage2 = sbn4::stage2_policy::none;
        std::vector<limb> fout;
        auto res = run_pm1_checked(N, pm, fout, bits == 256, "pm1_stage1");
        CHECK_MSG(res.found && res.stage == 1, "pm1_stage1 miss bits=%zu", bits);
        if (res.found) verify_nontrivial_factor(N, fout.data(), res.factor_limbs, "pm1_stage1");
    }

    // 1b. Stage 1 simultaneous 2-factor collision backtrack: BOTH p1-1 and p2-1 are B1-smooth!
    {
        Integer p1 = make_pm1_prime(60, 101, 64);
        Integer p2 = make_pm1_prime(60, 197, 64);
        Integer N;
        sbn4::cxx::mul(N, p1, p2);
        sbn4::pm1_params pm{};
        pm.B1 = 250;
        pm.stage2 = sbn4::stage2_policy::none;
        std::vector<limb> fout;
        auto res = run_pm1_checked(N, pm, fout, true, "pm1_s1_backtrack");
        CHECK_MSG(res.found && res.stage == 1, "pm1_s1_backtrack failed");
        if (res.found) verify_nontrivial_factor(N, fout.data(), res.factor_limbs, "pm1_s1_backtrack");
    }

    // 1c & 1d. Stage 2 BSGS AND Stage 2 Poly hits across 128b, 256b, 512b, 1152b (including j_lo == 1)!
    struct s2_case {
        size_t bits;
        uint64_t B1;
        uint64_t extra_q;
        uint64_t B2;
    };
    const s2_case s2_cases[] = {
        {128, 120, 199, 600},       // exercises j_lo == 1!
        {128, 200, 1009, 4000},     // D = 210
        {256, 200, 1499, 5000},     // D = 210
        {512, 200, 2003, 6000},     // D = 210
        {1152, 200, 1009, 4000},    // > 1038b non-Montgomery fallback!
        {256, 500, 15013, 30000},   // larger Stage 2 span
    };
    for (const auto &tc : s2_cases) {
        const size_t pbits = (tc.bits <= 128) ? 60 : 72;
        Integer p = make_pm1_prime(tc.B1 - 10, tc.extra_q, pbits);
        Integer q = make_prime(g, tc.bits - pbits);
        Integer N;
        sbn4::cxx::mul(N, p, q);

        // Verify Stage 1 alone misses!
        {
            sbn4::pm1_params pm{};
            pm.B1 = tc.B1;
            pm.stage2 = sbn4::stage2_policy::none;
            std::vector<limb> fout;
            auto r1 = run_pm1_checked(N, pm, fout, false, "pm1_s2_precheck");
            CHECK_MSG(!r1.found, "pm1_s2_precheck unexpectedly hit in S1 bits=%zu", tc.bits);
        }

        // Test BOTH BSGS and Poly!
        for (auto pol : {sbn4::stage2_policy::bsgs, sbn4::stage2_policy::poly}) {
            sbn4::pm1_params pm{};
            pm.B1 = tc.B1;
            pm.B2 = tc.B2;
            pm.stage2 = pol;
            std::vector<limb> fout;
            const bool watch = (tc.bits == 256 && tc.B1 == 200);
            auto r2 = run_pm1_checked(N, pm, fout, watch, pol == sbn4::stage2_policy::bsgs ? "pm1_s2_bsgs" : "pm1_s2_poly");
            CHECK_MSG(r2.found && r2.stage == 2, "pm1_s2 miss bits=%zu pol=%u q=%llu", tc.bits, unsigned(pol),
                      (unsigned long long)tc.extra_q);
            if (r2.found) verify_nontrivial_factor(N, fout.data(), r2.factor_limbs, "pm1_s2");
        }
    }

    // 1e. Stage 2 simultaneous 2-factor collision (`acc == 0` backtrack / `factor fallback`)!
    // Both p1-1 and p2-1 have Stage 2 primes inside the SAME giant block!
    {
        Integer p1 = make_pm1_prime(150, 1009, 120);
        Integer p2 = make_pm1_prime(150, 1021, 120);
        Integer N;
        sbn4::cxx::mul(N, p1, p2);
        for (auto pol : {sbn4::stage2_policy::bsgs, sbn4::stage2_policy::poly}) {
            sbn4::pm1_params pm{};
            pm.B1 = 200;
            pm.B2 = 4000;
            pm.stage2 = pol;
            std::vector<limb> fout;
            auto res = run_pm1_checked(N, pm, fout, true, "pm1_s2_collision");
            CHECK_MSG(res.found && res.stage == 2, "pm1_s2_collision failed pol=%u", unsigned(pol));
            if (res.found) verify_nontrivial_factor(N, fout.data(), res.factor_limbs, "pm1_s2_collision");
        }
    }
}

// ============================================================================
// 2. General EECM / ECM tests (Stage 1 AVX-512, Stage 2A BSGS, Stage 2B Poly, >1038b, team)
// ============================================================================
void test_ecm_boundaries() {
    // Even composite -> factor 2.
    {
        Integer N(1000000006ULL);
        sbn4::ecm_params ep{};
        ep.B1 = 100;
        ep.curves = 8;
        std::vector<limb> fout;
        auto res = run_ecm_checked(N, ep, fout, {}, true, "ecm_even");
        CHECK(res.found && res.factor_limbs == 1 && fout[0] == 2);
    }
    // Prime 2 -> not found.
    {
        Integer N(2);
        sbn4::ecm_params ep{};
        ep.B1 = 100;
        ep.curves = 8;
        std::vector<limb> fout;
        auto res = run_ecm_checked(N, ep, fout, {}, true, "ecm_two");
        CHECK(!res.found);
    }
    // curves == 0 -> not found.
    {
        Integer N(15);
        sbn4::ecm_params ep{};
        ep.B1 = 100;
        ep.curves = 0;
        std::vector<limb> fout;
        auto res = run_ecm_checked(N, ep, fout, {}, true, "ecm_zero_curves");
        CHECK(!res.found);
    }
    // B1 < 2 -> unsupported(domain).
    {
        sbn4::ecm_params ep{};
        ep.B1 = 1;
        size_t sb = 0;
        CHECK(!sbn4::ecm_bytes(4, ep, sb, 1).ok());
    }
}

void test_ecm_stage1_widths(gate::rng &g) {
    // Exercise D = 2 (nm=1), D = 3 (128b), D = 4 (192b), D = 5 (256b), D = 10 (512b), D = 20 (1024b)!
    struct width_case {
        size_t total_bits;
        size_t factor_bits;
        uint64_t B1;
        uint32_t curves;
    };
    const width_case cases[] = {
        {56,   20, 400,  32},   // D = 2 (nm = 1)
        {128,  24, 800,  48},   // D = 3
        {192,  26, 1200, 64},   // D = 4
        {256,  28, 1500, 64},   // D = 5
        {512,  26, 1200, 64},   // D = 10
        {1024, 24, 800,  48},   // D = 20 (boundary 1024 <= 1038!)
    };
    for (const auto &tc : cases) {
        Integer p = make_prime(g, tc.factor_bits);
        Integer q = make_prime(g, tc.total_bits - tc.factor_bits);
        Integer N;
        sbn4::cxx::mul(N, p, q);

        sbn4::ecm_params ep{};
        ep.B1 = tc.B1;
        ep.stage2 = sbn4::stage2_policy::none;
        ep.curves = tc.curves;
        ep.seed = 1;
        std::vector<limb> fout;
        const bool watch = (tc.total_bits == 256 || tc.total_bits == 1024);
        auto res = run_ecm_checked(N, ep, fout, {}, watch, "ecm_s1_width");
        CHECK_MSG(res.found && res.stage == 1, "ecm_s1_width miss bits=%zu", tc.total_bits);
        if (res.found) verify_nontrivial_factor(N, fout.data(), res.factor_limbs, "ecm_s1_width");
    }
}

void test_ecm_stage2_bsgs_vs_poly(gate::rng &g) {
    // Differential parity test: find a curve batch where Stage 1 misses and Stage 2A (8-lane SIMD affine BSGS)
    // hits a factor, then run the EXACT same (N, seed, B1, B2) with Stage 2B (src/poly/ multipoint eval) and
    // verify BOTH find the exact same factor in Stage 2!
    struct s2_ecm_case {
        size_t total_bits;
        size_t factor_bits;
        uint64_t B1;
        uint64_t B2;
    };
    const s2_ecm_case cases[] = {
        {128, 28, 120, 8000},     // exercises j_lo == 1 AND D = 210 on D_ring = 3!
        {256, 30, 180, 18000},    // D_ring = 5, multiple giant steps
        {512, 28, 160, 12000},    // D_ring = 10
    };
    for (const auto &tc : cases) {
        Integer p = make_prime(g, tc.factor_bits);
        Integer q = make_prime(g, tc.total_bits - tc.factor_bits);
        Integer N;
        sbn4::cxx::mul(N, p, q);

        // Scan batches of 8 curves until we find a batch where Stage 1 misses and Stage 2A hits!
        uint64_t hit_seed = 0;
        std::vector<limb> f_bsgs;
        sbn4::factor_result r_bsgs{};
        for (uint64_t batch = 0; batch < 40; ++batch) {
            const uint64_t sd = 1 + batch * 8;
            sbn4::ecm_params p1{};
            p1.B1 = tc.B1;
            p1.stage2 = sbn4::stage2_policy::none;
            p1.curves = 8;
            p1.seed = sd;
            std::vector<limb> tmp;
            auto r1 = run_ecm_checked(N, p1, tmp, {}, false, "ecm_s2_s1check");
            if (r1.found) continue;   // want a pure Stage 2 hit!

            sbn4::ecm_params p2a = p1;
            p2a.B2 = tc.B2;
            p2a.stage2 = sbn4::stage2_policy::bsgs;
            r_bsgs = run_ecm_checked(N, p2a, f_bsgs, {}, tc.total_bits == 256, "ecm_s2a_bsgs");
            if (r_bsgs.found) {
                CHECK_MSG(r_bsgs.stage == 2, "ecm_s2a expected stage 2, got %u", unsigned(r_bsgs.stage));
                verify_nontrivial_factor(N, f_bsgs.data(), r_bsgs.factor_limbs, "ecm_s2a_bsgs");
                hit_seed = sd;
                break;
            }
        }
        CHECK_MSG(hit_seed != 0, "ecm_s2 failed to find Stage 2 hit bits=%zu", tc.total_bits);
        if (hit_seed == 0) continue;

        // Run the EXACT SAME 8-curve batch with Stage 2B (src/poly/ multipoint evaluation)!
        sbn4::ecm_params p2b{};
        p2b.B1 = tc.B1;
        p2b.B2 = tc.B2;
        p2b.stage2 = sbn4::stage2_policy::poly;
        p2b.curves = 8;
        p2b.seed = hit_seed;
        std::vector<limb> f_poly;
        auto r_poly = run_ecm_checked(N, p2b, f_poly, {}, tc.total_bits == 256, "ecm_s2b_poly");
        CHECK_MSG(r_poly.found && r_poly.stage == 2, "ecm_s2b_poly missed hit that bsgs found (bits=%zu seed=%llu)!",
                  tc.total_bits, (unsigned long long)hit_seed);
        if (r_poly.found) {
            verify_nontrivial_factor(N, f_poly.data(), r_poly.factor_limbs, "ecm_s2b_poly");
            CHECK_MSG(limbs_to_int(f_poly.data(), r_poly.factor_limbs) ==
                          limbs_to_int(f_bsgs.data(), r_bsgs.factor_limbs),
                      "ecm_s2b_poly vs bsgs factor mismatch bits=%zu", tc.total_bits);
        }
    }
}

void test_ecm_large_scalar_fallback(gate::rng &g) {
    // 1152-bit composite (> 1038b AVX-512 limit -> exercises arbitrary-precision scalar Edwards + Stage 2 BSGS/Poly!).
    Integer p = make_prime(g, 24);
    Integer q = make_prime(g, 1128);
    Integer N;
    sbn4::cxx::mul(N, p, q);

    // Stage 1 scalar hit.
    {
        sbn4::ecm_params ep{};
        ep.B1 = 800;
        ep.stage2 = sbn4::stage2_policy::none;
        ep.curves = 24;
        ep.seed = 1;
        std::vector<limb> fout;
        auto res = run_ecm_checked(N, ep, fout, {}, true, "ecm_scalar_s1");
        CHECK_MSG(res.found && res.stage == 1, "ecm_scalar_s1 miss");
        if (res.found) verify_nontrivial_factor(N, fout.data(), res.factor_limbs, "ecm_scalar_s1");
    }

    // Stage 2 scalar BSGS + Poly hit (small B1 = 80 so Stage 1 misses, B2 = 5000 hits!).
    uint64_t hit_seed = 0;
    for (uint64_t sd = 1; sd <= 30; ++sd) {
        sbn4::ecm_params p1{};
        p1.B1 = 80;
        p1.stage2 = sbn4::stage2_policy::none;
        p1.curves = 1;
        p1.seed = sd;
        std::vector<limb> tmp;
        if (run_ecm_checked(N, p1, tmp, {}, false, "ecm_scalar_pre").found) continue;

        sbn4::ecm_params p2 = p1;
        p2.B2 = 5000;
        p2.stage2 = sbn4::stage2_policy::bsgs;
        auto r2 = run_ecm_checked(N, p2, tmp, {}, false, "ecm_scalar_s2_bsgs");
        if (r2.found) {
            CHECK(r2.stage == 2);
            verify_nontrivial_factor(N, tmp.data(), r2.factor_limbs, "ecm_scalar_s2_bsgs");
            hit_seed = sd;
            break;
        }
    }
    CHECK_MSG(hit_seed != 0, "ecm_scalar_s2 failed to find Stage 2 hit");
    if (hit_seed != 0) {
        sbn4::ecm_params p2p{};
        p2p.B1 = 80;
        p2p.B2 = 5000;
        p2p.stage2 = sbn4::stage2_policy::poly;
        p2p.curves = 1;
        p2p.seed = hit_seed;
        std::vector<limb> fout;
        auto rp = run_ecm_checked(N, p2p, fout, {}, true, "ecm_scalar_s2_poly");
        CHECK_MSG(rp.found && rp.stage == 2, "ecm_scalar_s2_poly missed hit");
        if (rp.found) verify_nontrivial_factor(N, fout.data(), rp.factor_limbs, "ecm_scalar_s2_poly");
    }
}

void test_ecm_team_parallel(gate::rng &g) {
    sbn4::team_options opt{};
    opt.width = 4;
    const size_t t_bytes = sbn4::team_storage_bytes(opt);
    std::vector<uint8_t> t_mem(t_bytes + 4096);
    void *aligned_t = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(t_mem.data()) + 4095) & ~uintptr_t(4095));
    sbn4::team *tm = nullptr;
    auto tst = sbn4::team_prepare(&tm, opt, aligned_t, t_bytes);
    if (!tst.ok()) return;

    Integer p = make_prime(g, 30);
    Integer q = make_prime(g, 226);
    Integer N;
    sbn4::cxx::mul(N, p, q);

    sbn4::ecm_params ep{};
    ep.B1 = 400;
    ep.B2 = 40000;
    ep.curves = 64;
    ep.seed = 1;
    ep.stage2 = sbn4::stage2_policy::bsgs;

    std::vector<limb> fout;
    auto res = run_ecm_checked(N, ep, fout, sbn4::team_view{tm, 0, opt.width}, true, "ecm_team_w4");
    CHECK_MSG(res.found, "ecm_team_w4 missed 30-bit factor");
    if (res.found) verify_nontrivial_factor(N, fout.data(), res.factor_limbs, "ecm_team_w4");

    sbn4::team_destroy(tm);
}

}  // namespace

int main() {
    gate::rng g(0x464143544F525F34ULL);
    test_pm1(g);
    test_ecm_boundaries();
    test_ecm_stage1_widths(g);
    test_ecm_stage2_bsgs_vs_poly(g);
    test_ecm_large_scalar_fallback(g);
    if (!gate::asan) test_ecm_team_parallel(g);
    return gate::finish("ecm_factor_gate");
}
