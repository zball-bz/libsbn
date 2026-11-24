// SPDX-License-Identifier: LGPL-3.0-or-later
// The formula catalog's series (series/catalog.hpp).
#include "series/catalog.hpp"
#include "nt/factor.hpp"
#include "common/algo.hpp"
#include <initializer_list>
#include <utility>

namespace sbn4::series {
namespace {

series_term blank() noexcept {
    series_term t{};
    t.P.cofactor = t.Q.cofactor = t.R.cofactor = 1;
    t.a[0] = 1;
    return t;
}
using u128 = unsigned __int128;
// The prime powers of each m (< 2^104, exponent e each) times x's constant: by nt::factor_word (log(n)'s x reach 2^64:
// dividing by every p to sqrt(m) is out of the question there). Primes past the entries go, the largest first, into odd
// unfactored entries of one exponent below 2^64 each (the cancellation leaves them out); a prime past a word, or more
// than the entries hold: nc = max + 1, which series_analyze refuses.
void constants_of(product &x, std::initializer_list<std::pair<u128, uint32_t>> ms) noexcept {
    if (x.nc > max_constant_primes) return;
    constexpr unsigned most = 4 * nt::word_factor_max + max_constant_primes;
    prime_power all[most];
    unsigned n = 0;
    bool fail = false;
    auto add = [&](uint64_t p, uint32_t e, uint32_t unfactored) {
        for (unsigned j = 0; j < n; ++j)
            if (all[j].p == p) {
                all[j].e += e;
                return;
            }
        if (n < most) all[n++] = {p, e, unfactored};
        else fail = true;
    };
    for (unsigned i = 0; i < x.nc; ++i) add(x.c[i].p, x.c[i].e, x.c[i].unfactored);
    for (const auto &[m, e] : ms) {
        if (m <= 1) continue;
        nt::word_factor f[nt::word_factor_max];
        const unsigned k = nt::factor_word(m, f);
        for (unsigned i = 0; i < k; ++i) {
            if (f[i].p >> 64) fail = true;
            else add(uint64_t(f[i].p), f[i].e * e, 0);
        }
    }
    sbn4::algo::sort(all, all + n, [](const prime_power &l, const prime_power &r) { return l.p < r.p; });
    // pack from the largest: an entry merges into an unfactored one of its exponent while their product is a word
    while (!fail && n > max_constant_primes) {
        bool merged = false;
        for (unsigned i = n; i-- > 0 && !merged;) {
            if (all[i].p == 2) continue;
            for (unsigned j = n; j-- > 0 && !merged;)
                if (j != i && all[j].p != 2 && all[j].e == all[i].e && all[j].p <= UINT64_MAX / all[i].p) {
                    all[j].p *= all[i].p, all[j].unfactored = 1;
                    for (unsigned t = i; t + 1 < n; ++t) all[t] = all[t + 1];
                    --n, merged = true;
                }
        }
        if (!merged) fail = true;
    }
    if (fail) {
        x.nc = max_constant_primes + 1;
        return;
    }
    for (unsigned i = 0; i < n; ++i) x.c[i] = all[i];
    x.nc = n;
}
void constant_of(product &x, uint64_t m, uint32_t e) noexcept { constants_of(x, {{m, e}}); }

// c u^i v^j into r (6 limbs: u, v < 2^64, i + j = 5, c < 2^8)
void monomial(uint64_t *r, uint64_t c, uint64_t u, uint64_t v, unsigned i, unsigned j) noexcept {
    for (unsigned t = 0; t < 6; ++t) r[t] = 0;
    r[0] = c;
    auto times = [&](uint64_t m) {
        u128 carry = 0;
        for (unsigned t = 0; t < 6; ++t) {
            const u128 p = u128(r[t]) * m + carry;
            r[t] = uint64_t(p), carry = p >> 64;
        }
    };
    for (unsigned t = 0; t < i; ++t) times(u);
    for (unsigned t = 0; t < j; ++t) times(v);
}
void add6(uint64_t *r, const uint64_t *x) noexcept {
    u128 c = 0;
    for (unsigned t = 0; t < 6; ++t) {
        const u128 s = u128(r[t]) + x[t] + c;
        r[t] = uint64_t(s), c = s >> 64;
    }
}
// sum of c_i u^(5-i) v^i with signed c_i into a wide coefficient (limbs at w, sign bit `bit` of neg)
void quintic(uint64_t *w, uint32_t &neg, unsigned bit, const int c[6], uint64_t u, uint64_t v) noexcept {
    uint64_t pos[6] = {}, mns[6] = {}, m[6];
    for (unsigned i = 0; i < 6; ++i) {
        if (!c[i]) continue;
        monomial(m, uint64_t(c[i] < 0 ? -c[i] : c[i]), u, v, 5 - i, i);
        add6(c[i] < 0 ? mns : pos, m);
    }
    int cmp = 0;
    for (unsigned t = 6; cmp == 0 && t-- > 0;)
        if (pos[t] != mns[t]) cmp = pos[t] > mns[t] ? 1 : -1;
    const uint64_t *hi = cmp >= 0 ? pos : mns, *lo = cmp >= 0 ? mns : pos;
    uint64_t b = 0;
    for (unsigned t = 0; t < 6; ++t) {
        const u128 d = u128(hi[t]) - lo[t] - b;
        w[t] = uint64_t(d), b = uint64_t(d >> 64) & 1;
    }
    if (cmp < 0) neg |= 1u << bit;
}

}  // namespace

series_term e_minus_one() noexcept {
    series_term t = blank();
    t.begin = 1;
    t.Q.f[t.Q.nf++] = lin(1, 0);
    return t;
}

series_term chudnovsky() noexcept {
    // p(k) = (6k - 5)(2k - 1)(6k - 1), q(k) = k^3 640320^3 / 24, a(k) = A + B k; for k >= 1
    // term_k = a(k) prod_{j=1..k} (-p(j) / q(j)): P = -a p, Q = q, R = -p
    series_term t = blank();
    t.begin = 0;
    t.first = {13591409, 1, 1, 0, 1};
    t.a[0] = 13591409, t.a[1] = 545140134, t.a_degree = 1;
    for (product *x : {&t.P, &t.R}) {
        x->sign0 = 1;
        x->f[x->nf++] = lin(6, -5);
        x->f[x->nf++] = lin(2, -1);
        x->f[x->nf++] = lin(6, -1);
    }
    t.Q.f[t.Q.nf++] = lin(1, 0, 3);
    t.Q.c[t.Q.nc++] = pp(2, 15), t.Q.c[t.Q.nc++] = pp(3, 2), t.Q.c[t.Q.nc++] = pp(5, 3);
    t.Q.c[t.Q.nc++] = pp(23, 3), t.Q.c[t.Q.nc++] = pp(29, 3);   // 640320^3 / 24 = 2^15 3^2 5^3 23^3 29^3
    return t;
}

series_term zeta3() noexcept {
    // term_k / term_(k-1) = -k^5 / (32 (2k + 1)^5) a(k) / a(k-1): P = -a k^5, Q = 32 (2k + 1)^5, R = -k^5
    series_term t = blank();
    t.begin = 0;
    t.first = {77, 1, 1, 0, 1};
    t.a[0] = 77, t.a[1] = 250, t.a[2] = 205, t.a_degree = 2;
    t.P.sign0 = 1, t.P.f[t.P.nf++] = lin(1, 0, 5);
    t.R.sign0 = 1, t.R.f[t.R.nf++] = lin(1, 0, 5);
    t.Q.c[t.Q.nc++] = pp(2, 5), t.Q.f[t.Q.nf++] = lin(2, 1, 5);
    return t;
}

series_term acoth(uint64_t m) noexcept {
    // term_k / term_(k-1) = (2k - 1) / ((2k + 1) m^2): P = 1, Q = (2k + 1) m^2, R = 2k + 1
    series_term t = blank();
    t.begin = 0;
    t.Q.f[t.Q.nf++] = lin(2, 1);
    constant_of(t.Q, m, 2);
    t.R.f[t.R.nf++] = lin(2, 1);
    return t;
}

series_term acot(uint64_t m) noexcept {
    series_term t = acoth(m);   // term_k / term_(k-1) = -(2k - 1) / ((2k + 1) m^2): R = -(2k + 1)
    t.R.sign0 = 1;
    return t;
}

series_term log2_binary() noexcept {
    series_term t = blank();
    t.begin = 1;
    t.Q.f[t.Q.nf++] = lin(1, 0);
    t.stride = 1, t.shift = 0;
    return t;
}

series_term log2_zuniga() noexcept {
    series_term t = blank();
    t.begin = 1;
    t.a[0] = -99, t.a[1] = 598, t.a_degree = 1;
    t.P.c[t.P.nc++] = pp(3, 1);
    t.Q.c[t.Q.nc++] = pp(2, 3), t.Q.c[t.Q.nc++] = pp(3, 3);   // 216
    t.Q.f[t.Q.nf++] = lin(6, -1), t.Q.f[t.Q.nf++] = lin(6, -5);
    t.R.f[t.R.nf++] = lin(1, 0), t.R.f[t.R.nf++] = lin(2, -1);
    return t;
}

series_term catalan_pilehrood() noexcept {
    series_term t = blank();
    t.begin = 1;
    t.a[0] = 15, t.a[1] = -184, t.a[2] = 580, t.a_degree = 2;
    t.Q.c[t.Q.nc++] = pp(3, 2);
    t.Q.f[t.Q.nf++] = lin(6, -1, 2), t.Q.f[t.Q.nf++] = lin(6, -5, 2);
    t.R.c[t.R.nc++] = pp(2, 5);
    t.R.f[t.R.nf++] = lin(1, 0, 3), t.R.f[t.R.nf++] = lin(2, -1);
    return t;
}

series_term zeta3_zuniga() noexcept {
    series_term t = blank();
    t.begin = 1;
    constexpr int64_t a[12] = {-3143448000, 156286859400, -3292502315430, 38721705264979, -282805786014979,
                               1352700034136826, -4348596587040104, 9451223531851808, -13684352515879536,
                               12632254526031264, -6719460725627136, 1565994397644288};
    for (unsigned i = 0; i < 12; ++i) t.a[i] = a[i];
    t.a_degree = 11;
    t.Q.c[t.Q.nc++] = pp(2, 1), t.Q.c[t.Q.nc++] = pp(3, 3), t.Q.c[t.Q.nc++] = pp(5, 1);   // 270
    for (const auto [al, be] : {std::pair{9, -8}, {9, -7}, {9, -5}, {9, -4}, {9, -2}, {9, -1}, {10, -9}, {10, -7},
                                {10, -3}, {10, -1}, {12, -11}, {12, -7}, {12, -5}, {12, -1}})
        t.Q.f[t.Q.nf++] = lin(uint64_t(al), be);
    t.R.sign0 = 1;
    t.R.f[t.R.nf++] = lin(1, 0, 5), t.R.f[t.R.nf++] = lin(2, -1, 3);
    for (const auto [al, be] : {std::pair{3, -2}, {3, -1}, {4, -3}, {4, -1}, {6, -5}, {6, -1}})
        t.R.f[t.R.nf++] = lin(uint64_t(al), be);
    return t;
}

series_term bm_refinement(uint64_t n) noexcept {
    // c_k = ((2k)!)^3 / ((k!)^4 (16 n)^2k): c_0 = 1 the first leaf, then P = 1, Q = 32 n^2 k, R = (2k + 1)^3, k < 2n
    series_term t = blank();
    t.begin = 0;
    t.first = {1, 1, 1, 0, 1};
    constants_of(t.Q, {{32, 1}, {n, 2}});
    t.Q.f[t.Q.nf++] = lin(1, 0);
    t.R.f[t.R.nf++] = lin(2, 1, 3);
    t.end = 2 * n;
    return t;
}

series_term times_constant(series_term t, uint64_t m) noexcept {
    constant_of(t.P, m, 1);
    return t;
}

series_term zuniga_log(uint64_t u, uint64_t v) noexcept {
    series_term t = blank();
    t.begin = 1;
    // J. Zuniga, Fast Ramanujan-type Series for Logarithms I (arXiv:2506.08245, 2025), eq. (45) at p = u / v (proven
    // there; valid for |p - 7| < 4 sqrt 3, which is where it converges: series_analyze refuses the rest), in the form of
    // docs/proofs/series.md (A, B: (u + v) times the paper's quartics).
    // a(k) = A k + B on 6 limbs (|A| ~ 288 u^5 < 2^329; series_analyze narrows it to int64 when it fits)
    static constexpr int ca[6] = {-2, 18, 128, 128, 18, -2}, cb[6] = {1, -5, -20, -20, -5, 1};
    t.a[0] = 0, t.a_degree = 1, t.a_words = 6;
    quintic(t.a_wide, t.a_negative, 0, cb, u, v);
    quintic(t.a_wide + 6, t.a_negative, 1, ca, u, v);
    // Q's constant 6 u^2 v^2 (u + v)^2: the primes of each (u, v, u + v coprime; 2 and 3 may repeat: they merge)
    constants_of(t.Q, {{2, 1}, {3, 1}, {u, 2}, {v, 2}, {u128(u) + v, 2}});
    t.Q.f[t.Q.nf++] = lin(6, -1), t.Q.f[t.Q.nf++] = lin(6, -5);
    constant_of(t.R, u - v, 6);
    t.R.f[t.R.nf++] = lin(1, 0), t.R.f[t.R.nf++] = lin(2, -1);
    return t;
}

}  // namespace sbn4::series
