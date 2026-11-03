// SPDX-License-Identifier: LGPL-3.0-or-later
// The formula catalog's series (series/catalog.hpp).
#include "series/catalog.hpp"
#include "nt/factor.hpp"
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
// the prime powers of m into x's constant (exponent e each), by nt::factor_word (log(n)'s x reach 2^32: dividing by
// every p to sqrt(m) took 65536 steps there)
void constant_of(product &x, uint64_t m, uint32_t e) noexcept {
    nt::word_factor f[nt::word_factor_max];
    const unsigned k = nt::factor_word(m, f);
    for (unsigned i = 0; i < k; ++i) x.c[x.nc++] = pp(uint64_t(f[i].p), f[i].e * e);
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

}  // namespace sbn4::series
