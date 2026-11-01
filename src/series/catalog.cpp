// SPDX-License-Identifier: LGPL-3.0-or-later
// The formula catalog's series (series/catalog.hpp).
#include "series/catalog.hpp"
#include <initializer_list>

namespace sbn4::series {
namespace {

series_term blank() noexcept {
    series_term t{};
    t.P.cofactor = t.Q.cofactor = t.R.cofactor = 1;
    t.a[0] = 1;
    return t;
}
// the prime powers of m into x's constant (exponent e each), the rest as the cofactor
void constant_of(product &x, uint64_t m, uint32_t e) noexcept {
    for (uint64_t p = 2; p * p <= m; ++p)
        if (m % p == 0) {
            uint32_t k = 0;
            while (m % p == 0) m /= p, ++k;
            x.c[x.nc++] = pp(p, k * e);
        }
    if (m > 1) x.c[x.nc++] = pp(m, e);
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

series_term log2_binary() noexcept {
    series_term t = blank();
    t.begin = 1;
    t.Q.f[t.Q.nf++] = lin(1, 0);
    t.stride = 1, t.shift = 0;
    return t;
}

}  // namespace sbn4::series
