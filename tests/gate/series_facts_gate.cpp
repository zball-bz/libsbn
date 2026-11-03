// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting analysis (series/facts.hpp): against exact node values computed here (a small bigint, leaf by
// leaf: T = T Q(k) + U P(k), D = D Q(k), U = U R(k); binary T = T Q(k) 2^stride + D P(k)):
//   - the verdicts: the catalog's series accepted with their recipes; divergent, non-positive and non-prime terms
//     refused; factors common to P, Q, R cancelled;
//   - capacity: the bit length of T, D, U of random nodes never above series_bits, and not far above;
//   - contribution: series_attenuation(a) never above the exact -log2 |U / D| of [begin, a), and close to it;
//   - the interval log sums contain the directly summed value;
//   - tails and term counts: e's bound against log2 n! (lgamma), the counts of e, Chudnovsky, zeta(3), log 2 and acoth
//     against their decay rates.
#include "series/catalog.hpp"
#include "series/facts.hpp"
#include "support/gate.hpp"
#include "support/series_ref.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;
using u128 = unsigned __int128;
using namespace series_ref;

int main() {
    const double t0 = gate::seconds();
    gate::rng g(20261102);
    // the verdicts and recipes
    series_facts F{};
    CHECK(series_analyze(e_minus_one(), F).ok() && F.kind == recipe::hyper);
    CHECK(series_analyze(chudnovsky(), F).ok() && F.kind == recipe::common && F.deg_p == 4 && F.deg_q == 3 && F.deg_r == 3);
    CHECK(std::fabs(F.log2_rho - (std::log2(6.0 * 2 * 6) - std::log2(10939058860032000.0))) < 1e-9);
    CHECK(series_analyze(zeta3(), F).ok() && F.kind == recipe::common && std::fabs(F.log2_rho + 10) < 1e-9);
    CHECK(series_analyze(acoth(26), F).ok() && F.kind == recipe::common);
    CHECK(series_analyze(log2_binary(), F).ok() && F.kind == recipe::binary);
    auto refused = [&](const series_term &t) {
        const status s = series_analyze(t, F);
        return s.c == code::unsupported ? s.value : 0u;
    };
    {
        series_term t = e_minus_one();   // R = k + 1, Q = k: lim R / Q = 1
        t.R.f[t.R.nf++] = lin(1, 1);
        CHECK(refused(t) == series_limit_divergent);
        t.R.f[0] = lin(2, 0);   // 2k / k
        CHECK(refused(t) == series_limit_divergent);
        t.R.f[0] = lin(1, 0, 2);   // k^2 / k
        CHECK(refused(t) == series_limit_divergent);
        t = e_minus_one();
        t.Q.f[0] = lin(1, -3);   // k - 3 at k = 1
        CHECK(refused(t) == series_limit_positive);
        t = e_minus_one();
        t.Q.c[t.Q.nc++] = pp(4, 1);
        CHECK(refused(t) == series_limit_prime);
        t = log2_binary();
        t.R.f[t.R.nf++] = lin(1, 0);
        CHECK(refused(t) == series_limit_shape);
    }
    {   // a factor and a constant prime in P, Q and R cancel; the rest stays
        series_term t = acoth(6);
        for (product *x : {&t.P, &t.Q, &t.R}) x->f[x->nf++] = lin(3, 2), x->c[x->nc++] = pp(7, 1);
        CHECK(series_analyze(t, F).ok() && F.term.P.nf == 0 && F.term.Q.nf == 1 && F.term.R.nf == 1 &&
              F.term.P.nc == 0 && F.term.R.nc == 0 && F.term.Q.nc == 2);
    }

    // the interval log sums against direct sums
    {
        bool ok = true;
        for (int t = 0; t < 3000 && ok; ++t) {
            const uint64_t alpha = 1 + g.below(t % 2 ? 7 : 100000);
            const uint64_t a = g.below(t % 3 ? 1000 : 100000000), len = g.below(t % 5 ? 3000 : 40);
            int64_t beta = int64_t(g.below(2000)) - 1000;
            if (__int128(alpha) * a + beta < 1) beta = 1 - int64_t(alpha * a);
            const log_interval s = log2_linear_sum(alpha, beta, a, a + len);
            long double d = 0;
            for (uint64_t k = a; k < a + len; ++k) d += std::log2((long double)alpha * k + beta);
            ok = s.lo <= double(d) + 1e-9 * (1 + double(d)) && double(d) <= s.hi + 1e-9 * (1 + double(d)) &&
                 s.hi - s.lo < 1e-6 * (1 + double(d)) + 1e-6;
            if (!ok) std::fprintf(stderr, "log sum %llu %lld [%llu, +%llu): %.12g not in [%.12g, %.12g]\n",
                                  (unsigned long long)alpha, (long long)beta, (unsigned long long)a, (unsigned long long)len,
                                  double(d), s.lo, s.hi);
        }
        CHECK(ok);
    }

    // capacity and contribution against exact nodes of the catalog and of random terms
    std::vector<series_term> terms = {e_minus_one(), chudnovsky(), zeta3(), acoth(26), acoth(4801), log2_binary()};
    for (int t = 0; t < 12; ++t) {   // random common terms
        series_term r = acoth(2 + g.below(50));
        r.R.nf = 0, r.Q.nf = 0;
        const unsigned dq = 1 + unsigned(g.below(3));
        for (unsigned i = 0; i < dq; ++i) r.Q.f[r.Q.nf++] = lin(1 + g.below(t % 2 ? 3 : 4000), int64_t(g.below(5)));
        for (unsigned i = 0; i < dq; ++i) r.R.f[r.R.nf++] = lin(1 + g.below(3), int64_t(g.below(5)));
        r.R.sign1 = unsigned(g.below(2));
        r.P.f[r.P.nf++] = lin(1 + g.below(9), int64_t(g.below(9)));
        terms.push_back(r);
    }
    bool cap_ok = true, att_ok = true;
    double worst_slack = 0;
    for (const series_term &t : terms) {
        if (!series_analyze(t, F).ok()) continue;   // random ones may diverge
        for (int q = 0; q < 25 && cap_ok && att_ok; ++q) {
            uint64_t a = F.term.begin + g.below(q % 4 ? 300 : 3);
            if (q % 5 == 0) a = F.term.begin;
            const uint64_t b = a + 1 + g.below(q % 3 ? 60 : 400);
            const node n = exact(F, a, b);
            const uint64_t bt = series_bits(F, part::t, a, b), bd = series_bits(F, part::d, a, b);
            const uint64_t bu = series_bits(F, part::u, a, b);
            const bool ok = n.T.bits() <= bt && n.D.bits() <= bd && n.U.bits() <= bu;
            if (!ok)
                std::fprintf(stderr, "capacity [%llu, %llu): T %llu / %llu, D %llu / %llu, U %llu / %llu\n",
                             (unsigned long long)a, (unsigned long long)b, n.T.bits(), (unsigned long long)bt, n.D.bits(),
                             (unsigned long long)bd, n.U.bits(), (unsigned long long)bu);
            cap_ok = cap_ok && ok;
            {   // the exponents of two: exact for D and U
                auto ctz = [](const big &v) {
                    uint64_t z = 0;
                    for (uint64_t w : v.w) {
                        if (w) return z + uint64_t(__builtin_ctzll(w));
                        z += 64;
                    }
                    return z;
                };
                const bool tok = ctz(n.D) == series_twos(F, part::d, a, b) &&
                                 (F.kind != recipe::common || ctz(n.U) == series_twos(F, part::u, a, b));
                if (!tok) std::fprintf(stderr, "twos [%llu, %llu): D %llu / %llu\n", (unsigned long long)a, (unsigned long long)b,
                                       (unsigned long long)ctz(n.D), (unsigned long long)series_twos(F, part::d, a, b));
                cap_ok = cap_ok && tok;
                // series_twos_min of the node's factored length: a lower bound at every position (the engine's rooms
                // of a whole tree level rest on it)
                const uint64_t fl = b - a - (F.term.first.present && a == F.term.begin ? 1 : 0);
                const bool mok = series_twos_min(F, part::d, fl) <= ctz(n.D) &&
                                 (F.kind != recipe::common || series_twos_min(F, part::u, fl) <= ctz(n.U));
                if (!mok) std::fprintf(stderr, "twos_min [%llu, %llu): D %llu / %llu\n", (unsigned long long)a, (unsigned long long)b,
                                       (unsigned long long)series_twos_min(F, part::d, fl), (unsigned long long)ctz(n.D));
                cap_ok = cap_ok && mok;
            }
            worst_slack = std::max(worst_slack, double(bd - n.D.bits()) / double(n.D.bits() + 64));
            if (F.kind != recipe::binary) {   // attenuation of [begin, b) against the exact node from begin
                const node r = exact(F, F.term.begin, b);
                const double want = r.D.log2() - r.U.log2(), got = series_attenuation(F, b);
                const bool aok = got <= want + 1e-9 * (1 + std::fabs(want)) && got >= want - 1e-6 * (1 + std::fabs(want)) - 1e-6;
                if (!aok) std::fprintf(stderr, "attenuation [%llu, %llu): %.12g against %.12g\n",
                                       (unsigned long long)F.term.begin, (unsigned long long)b, got, want);
                att_ok = att_ok && aok;
            }
        }
    }
    CHECK(cap_ok);
    CHECK(att_ok);
    {   // the absolute tail from begin is a bound (finite: an acoth's first factor 2k + 1 is 1 at k = 0, and the edge
        // bound had taken it for 0, 2026-11-02) at least the first term's magnitude, for every series of the catalog
        bool tail_ok = true;
        for (const series_term &t : {e_minus_one(), chudnovsky(), zeta3(), acoth(26), acoth(4801), log2_binary()}) {
            CHECK(series_analyze(t, F).ok());
            const uint64_t a = F.term.begin;
            const double v = series_abs_tail_log2(F, a);
            const node one = exact(F, a, a + 1);
            double first = one.T.log2() - one.D.log2();   // binary: the recipe's scale 2^(shift - stride a)
            if (F.kind == recipe::binary) first += double(F.term.shift) - double(F.term.stride) * double(a);
            const bool good = v < 1e299 && first <= v + 1e-9 && series_kept_words(F, 1000, a, 1) != UINT64_MAX;
            if (!good) std::fprintf(stderr, "abs tail at begin: recipe %u, %.3f against the first term's %.3f\n", unsigned(F.kind), v, first);
            tail_ok = tail_ok && good;
        }
        CHECK(tail_ok);
    }
    {   // series_twos_min is not vacuous: e's Q = k over 1000 terms (sum_t floor(1000 / 2^t) = 1000 - popcount(1000))
        CHECK(series_analyze(e_minus_one(), F).ok());
        CHECK(series_twos_min(F, part::d, 1000) == 1000 - 6);
        uint64_t worst = UINT64_MAX;
        for (uint64_t a = 1; a < 3000; a += 7) worst = std::min(worst, series_twos(F, part::d, a, a + 1000));
        CHECK(worst >= 994 && worst <= 1000);
    }
    CHECK(worst_slack < 0.6);   // D's bound within 60 % (+ a word) of the true length

    // tails and term counts
    {
        CHECK(series_analyze(e_minus_one(), F).ok());
        bool ok = true;
        for (uint64_t n : {5ull, 20ull, 100ull, 1000ull, 100000ull, 100000000ull}) {
            // -log2 sum_{k >= n} 1/k! = log2 n! - log2(1 + 1/(n+1) + ...) within [log2 n! - log2(1 + 2/n), log2 n!]
            const double lf = double(std::lgamma((long double)n + 1) / std::log(2.0L));
            const double got = series_tail_bits(F, n);
            ok = ok && got <= lf + 1e-9 * lf && got >= lf - std::log2(1 + 4.0 / double(n)) - 1e-6 * lf - 2;
        }
        CHECK(ok);
        // counts: e for 2^20 .. 2^34 bits within 2 of the least n with log2 n! >= bits
        for (double bits : {1048576.0, 33554432.0, 17179869184.0}) {
            const uint64_t n = series_terms(F, bits);
            uint64_t lo = 1, hi = uint64_t(1) << 40;
            while (hi - lo > 1) {
                const uint64_t mid = (lo + hi) / 2;
                (double(std::lgamma((long double)mid + 1) / std::log(2.0L)) >= bits ? hi : lo) = mid;
            }
            CHECK(n >= hi && n <= hi + 2);
        }
        // Chudnovsky: log2 53360^3 = 47.11 bits per term; zeta(3): 10; log 2: 1; acoth(m): 2 log2 m
        struct rate { series_term t; double per_term; };
        const rate rates[] = {{chudnovsky(), 3 * std::log2(53360.0)}, {zeta3(), 10.0}, {log2_binary(), 1.0},
                              {acoth(26), 2 * std::log2(26.0)}, {acoth(4801), 2 * std::log2(4801.0)}};
        for (const rate &r : rates) {
            CHECK(series_analyze(r.t, F).ok());
            for (double bits : {1e5, 1e8, 1e10}) {
                const uint64_t n = series_terms(F, bits);
                const double ideal = bits / r.per_term;
                const bool okn = n > 0 && double(n) >= ideal - 3 - 2 * std::log2(ideal) && double(n) <= ideal + 3 + 2 * std::log2(ideal);
                if (!okn) std::fprintf(stderr, "terms %g bits: %llu against %.1f\n", bits, (unsigned long long)n, ideal);
                CHECK(okn);
                CHECK(series_tail_bits(F, n) >= bits && series_tail_bits(F, n - 1) < bits);
            }
        }
    }
    std::printf("series_facts_gate: verdicts, cancellation, log sums, capacity and attenuation against exact nodes "
                "(worst D slack %.2f), tails and counts; %.2f s\n",
                worst_slack, gate::seconds() - t0);
    return gate::finish("series_facts_gate");
}
