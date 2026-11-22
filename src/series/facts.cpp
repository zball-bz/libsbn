// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's analysis (series/facts.hpp; docs/design/bsplit.md section 3.2).
#include "series/facts.hpp"
#include "nt/word.hpp"
#include "common/algo.hpp"
#include <cfloat>
#include <cmath>
#include <cstring>
#include <initializer_list>

namespace sbn4::series {
namespace {

using u128 = unsigned __int128;
using i128 = __int128;
constexpr double ln2 = 0.693147180559945309417232121458176568;
constexpr double unit = 16 * DBL_EPSILON;   // a short chain of binary64 operations, relative
constexpr double none = -1e300;

double as_real(u128 x) noexcept {   // (times 2^64 is exact; ldexp is a library call)
    const uint64_t hi = uint64_t(x >> 64);
    return hi ? double(hi) * 0x1p64 + double(uint64_t(x)) : double(uint64_t(x));
}
// alpha k + beta as an exact integer (the caller knows it is >= 1)
u128 factor_at(const linear_factor &f, uint64_t k) noexcept {
    const u128 p = u128(f.alpha) * k;
    return f.beta < 0 ? p - (u128(uint64_t(-(f.beta + 1))) + 1) : p + u128(uint64_t(f.beta));
}
unsigned bitlen(u128 x) noexcept {
    const uint64_t hi = uint64_t(x >> 64), lo = uint64_t(x);
    return hi ? 128 - unsigned(__builtin_clzll(hi)) : lo ? 64 - unsigned(__builtin_clzll(lo)) : 0;
}
unsigned ceil_log2(uint64_t n) noexcept { return n <= 1 ? 0 : 64 - unsigned(__builtin_clzll(n - 1)); }
log_interval operator+(log_interval x, log_interval y) noexcept {
    const double lo = x.lo + y.lo, hi = x.hi + y.hi, e = DBL_EPSILON * (std::fabs(lo) + std::fabs(hi));
    return {lo - e, hi + e};
}
log_interval scaled(log_interval x, double m) noexcept {
    const double lo = x.lo * m, hi = x.hi * m, e = DBL_EPSILON * (std::fabs(lo) + std::fabs(hi));
    return {lo - e, hi + e};
}
log_interval point(double v) noexcept {
    const double e = unit * (std::fabs(v) + 1);
    return {v - e, v + e};
}

bool is_one(const product &x) noexcept { return !x.nc && !x.nf && x.cofactor == 1 && !x.sign0 && !x.sign1; }
unsigned degree(const product &x) noexcept {
    unsigned d = 0;
    for (unsigned i = 0; i < x.nf; ++i) d += x.f[i].power;
    return d;
}
// The radius of a product's log2 (product_log2_edge, product_log2_at): its 1 + nc + nf nonnegative terms, each within a
// relative 1.53 eps, summed with (nc + nf) roundings of eps / 2: (1.53 + (nc + nf) / 2) eps of the value
// (docs/proofs/series.md#terms); unit up to 28 terms, beyond it the count's own
double product_unit(const product &x) noexcept { return sbn4::algo::max(unit, (2 + double(x.nc + x.nf) / 2) * DBL_EPSILON); }
// log2 |c| of a product's constant
double log2_constant(const product &x) noexcept {
    double v = std::log2(double(x.cofactor));
    for (unsigned i = 0; i < x.nc; ++i) v += x.c[i].e * std::log2(double(x.c[i].p));
    return v;
}
// bit length of the constant: exact (a small multiprecision product), 0 when above 2^4096
unsigned bits_constant(const product &x, unsigned &twos) noexcept {
    uint64_t w[66] = {1};
    unsigned n = 1;
    twos = 0;
    auto mul1 = [&](uint64_t m) {
        u128 carry = 0;
        for (unsigned i = 0; i < n; ++i) {
            const u128 t = u128(w[i]) * m + carry;
            w[i] = uint64_t(t), carry = t >> 64;
        }
        if (carry) w[n++] = uint64_t(carry);
        return n <= 64;
    };
    for (unsigned i = 0; i < x.nc; ++i) {
        if (x.c[i].p == 2) {
            twos += x.c[i].e;
            continue;
        }
        for (uint32_t e = 0; e < x.c[i].e; ++e)
            if (!mul1(x.c[i].p)) return 0;
    }
    if (!mul1(x.cofactor)) return 0;
    unsigned top = n;
    while (top > 1 && !w[top - 1]) --top;
    const unsigned b = (top - 1) * 64 + (64 - unsigned(__builtin_clzll(w[top - 1])));
    return b + twos > 4096 ? 0 : b + twos;
}

// Canonical order and merging: factors by (alpha, beta), primes by p; equal ones add their powers.
void canonical(product &x) noexcept {
    sbn4::algo::sort(x.f, x.f + x.nf, [](const linear_factor &l, const linear_factor &r) {
        return l.alpha != r.alpha ? l.alpha < r.alpha : l.beta < r.beta;
    });
    unsigned m = 0;
    for (unsigned i = 0; i < x.nf; ++i)
        if (m && x.f[m - 1].alpha == x.f[i].alpha && x.f[m - 1].beta == x.f[i].beta) x.f[m - 1].power += x.f[i].power;
        else x.f[m++] = x.f[i];
    x.nf = m;
    sbn4::algo::sort(x.c, x.c + x.nc, [](const prime_power &l, const prime_power &r) { return l.p < r.p; });
    m = 0;
    for (unsigned i = 0; i < x.nc; ++i)
        if (m && x.c[m - 1].p == x.c[i].p) x.c[m - 1].e += x.c[i].e, x.c[m - 1].unfactored &= x.c[i].unfactored;
        else x.c[m++] = x.c[i];
    x.nc = m;
    for (unsigned i = x.nf; i < max_factors; ++i) x.f[i] = {};
    for (unsigned i = x.nc; i < max_constant_primes; ++i) x.c[i] = {};
}
// Remove from each of xs the factors and constant parts common to all of them.
void cancel_common(product *const *xs, unsigned count) noexcept {
    product &a = *xs[0];
    for (unsigned i = 0; i < a.nf; ++i) {
        uint32_t m = a.f[i].power;
        for (unsigned j = 1; j < count; ++j) {
            uint32_t pj = 0;
            for (unsigned t = 0; t < xs[j]->nf; ++t)
                if (xs[j]->f[t].alpha == a.f[i].alpha && xs[j]->f[t].beta == a.f[i].beta) pj = xs[j]->f[t].power;
            m = sbn4::algo::min(m, pj);
        }
        if (!m) continue;
        const linear_factor key = a.f[i];
        for (unsigned j = 0; j < count; ++j)
            for (unsigned t = 0; t < xs[j]->nf; ++t)
                if (xs[j]->f[t].alpha == key.alpha && xs[j]->f[t].beta == key.beta) xs[j]->f[t].power -= m;
    }
    for (unsigned i = 0; i < a.nc; ++i) {
        uint32_t m = a.c[i].e;
        for (unsigned j = 1; j < count; ++j) {
            uint32_t ej = 0;
            for (unsigned t = 0; t < xs[j]->nc; ++t)
                if (xs[j]->c[t].p == a.c[i].p) ej = xs[j]->c[t].e;
            m = sbn4::algo::min(m, ej);
        }
        if (!m) continue;
        const uint64_t key = a.c[i].p;
        for (unsigned j = 0; j < count; ++j)
            for (unsigned t = 0; t < xs[j]->nc; ++t)
                if (xs[j]->c[t].p == key) xs[j]->c[t].e -= m;
    }
    uint64_t g = a.cofactor;
    for (unsigned j = 1; j < count; ++j) {
        uint64_t x = g, y = xs[j]->cofactor;
        while (y) { const uint64_t t = x % y; x = y, y = t; }
        g = x;
    }
    for (unsigned j = 0; j < count; ++j) {
        product &x = *xs[j];
        x.cofactor /= g;
        unsigned m = 0;
        for (unsigned i = 0; i < x.nf; ++i)
            if (x.f[i].power) x.f[m++] = x.f[i];
        x.nf = m;
        m = 0;
        for (unsigned i = 0; i < x.nc; ++i)
            if (x.c[i].e) x.c[m++] = x.c[i];
        x.nc = m;
        for (unsigned i = x.nf; i < max_factors; ++i) x.f[i] = {};
        for (unsigned i = x.nc; i < max_constant_primes; ++i) x.c[i] = {};
    }
}

bool check_product(const product &x, uint64_t k1, uint32_t &why) noexcept {
    if (x.nf > max_factors || x.nc > max_constant_primes || x.sign0 > 1 || x.sign1 > 1 || x.cofactor < 1) {
        why = series_limit_shape;
        return false;
    }
    for (unsigned i = 0; i < x.nf; ++i) {
        const linear_factor &f = x.f[i];
        if (f.alpha < 1 || f.power < 1) { why = series_limit_shape; return false; }
        const i128 v = i128(u128(f.alpha) * k1) + f.beta;
        if (v < 1) { why = series_limit_positive; return false; }
    }
    for (unsigned i = 0; i < x.nc; ++i) {
        if (x.c[i].e < 1 || x.c[i].unfactored > 1) { why = series_limit_shape; return false; }
        if (x.c[i].unfactored ? x.c[i].p < 3 || !(x.c[i].p & 1) : !nt::is_prime(x.c[i].p)) {
            why = series_limit_prime;
            return false;
        }
    }
    return true;
}

// sum_{k in [a, b)} log2 |X(k)| of a product without its sign (factors >= 1 on the range)
log_interval product_log2_sum(const product &x, double log2_c, uint64_t a, uint64_t b) noexcept {
    const double h = double(b - a);
    log_interval s = point(log2_c * h);
    for (unsigned i = 0; i < x.nf; ++i)
        s = s + scaled(log2_linear_sum(x.f[i].alpha, x.f[i].beta, a, b), double(x.f[i].power));
    return s;
}
// log2 of the product's magnitude bound at n for all k >= n scaled by (k / n)^degree: factors alpha n + max(beta, 0)
// (upper) or alpha n + min(beta, 0) (lower); the constant included
double product_log2_edge(const product &x, double log2_c, uint64_t n, bool upper) noexcept {
    double v = log2_c;
    for (unsigned i = 0; i < x.nf; ++i) {
        const linear_factor &f = x.f[i];
        const u128 base = u128(f.alpha) * n;
        const u128 e = upper ? (f.beta > 0 ? base + uint64_t(f.beta) : base)
                             : (f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base);
        v += f.power * std::log2(as_real(e));
    }
    const double a = product_unit(x) * (std::fabs(v) + 1);
    return upper ? v + a : v - a;
}
// log2 of the product's magnitude at k itself (its factors' values, >= 1 at factored indices), rounded up or down
double product_log2_at(const product &x, double log2_c, uint64_t k, bool upper) noexcept {
    double v = log2_c;
    for (unsigned i = 0; i < x.nf; ++i) {
        const linear_factor &f = x.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 e = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        v += f.power * std::log2(as_real(e));
    }
    const double a = product_unit(x) * (std::fabs(v) + 1);
    return upper ? v + a : v - a;
}
// log2 of an upper bound of |a(k)| at n (sum |a_i| n^i), which bounds |a(k)| (k / n)^deg for k >= n
double poly_log2_upper(const series_term &t, uint64_t n) noexcept {
    if (t.a_words < 2) {   // word coefficients (|a_i| <= 2^63, n^i <= 2^682): binary64, rounded up
        // every term and partial sum is nonnegative, so the 3 (deg + 1) roundings of 2^-53 each leave the sum within a
        // relative 3 (deg + 1) 2^-52 below the exact one (and the magnitudes' conversions are among them)
        double s = 0, p = 1;
        for (unsigned i = 0; i <= t.a_degree; ++i, p *= double(n)) {
            const int64_t c = t.a[i];
            s += (c < 0 ? double(uint64_t(-(c + 1)) + 1) : double(c)) * p;
        }
        if (s <= 0) return none;
        const double v = std::log2(s * (1 + 3 * double(t.a_degree + 1) * 0x1p-52));
        return v + unit * (std::fabs(v) + 1);
    }
    long double s = 0, p = 1;
    for (unsigned i = 0; i <= t.a_degree; ++i, p *= (long double)n) s += a_magnitude(t, i) * p;
    if (s <= 0) return none;
    const double v = double(std::log2(s));
    return v + unit * (std::fabs(v) + 1);
}
unsigned poly_bits_upper(const series_term &t, uint64_t k) noexcept {   // bit length of sum |a_i| k^i (saturating)
    u128 s = 0, p = 1;
    bool big = t.a_words >= 2;   // wide: through logarithms
    for (unsigned i = 0; i <= t.a_degree && !big; ++i) {
        const uint64_t c = t.a[i] < 0 ? uint64_t(-(t.a[i] + 1)) + 1 : uint64_t(t.a[i]);
        const u128 term = p * c;
        if (c && term / c != p) big = true;
        s += term;
        if (s < term) big = true;
        if (i < t.a_degree) {
            if (p && (p * k) / p != k) big = true;
            p *= k;
        }
    }
    if (big) {   // beyond 128 bits: through logarithms
        const double v = poly_log2_upper(t, k);
        return unsigned(std::ceil(v)) + 1;
    }
    return bitlen(s);
}

// ceil(n / d), d >= 1: none for d = 1, a 64-bit division where n and d fit (u128 division is a library call; the
// bit-length breakpoints take one each)
inline u128 ceil_div(u128 n, uint64_t d) noexcept {
    if (d == 1) return n;
    if (!(n >> 63) && d < (uint64_t(1) << 63)) return (uint64_t(n) + d - 1) / d;
    return (n + d - 1) / d;
}
// sum over [a, b) of the bit lengths: sides[0] the R factors, sides[1] the Q factors (each with its constant's bits
// per term); mode 0: sum of side 1, mode 1: sum of side 0, mode 2: sum of max(side 0, side 1)
uint64_t bit_sweep(const product &r, unsigned bits_cr, const product &q, unsigned bits_cq, uint64_t a, uint64_t b,
                   unsigned mode) noexcept {
    const product *sides[2] = {&r, &q};
    const unsigned cbits[2] = {bits_cr, bits_cq};
    if (b - a <= 32) {   // short ranges term by term, each factor's values by steps of alpha (bsplit.md 9.2 H: below some
                         // 32 terms the breakpoints' divisions and their order cost more than the terms)
        if (mode < 2) {
            const product &x = *sides[mode == 0 ? 1 : 0];
            uint64_t s = uint64_t(cbits[mode == 0 ? 1 : 0]) * (b - a);
            for (unsigned i = 0; i < x.nf; ++i) {
                const linear_factor &f = x.f[i];
                u128 v = factor_at(f, a);
                uint64_t t = 0;
                for (uint64_t k = a; k < b; ++k, v += f.alpha) t += bitlen(v);
                s += t * f.power;
            }
            return s;
        }
        u128 v[2][max_factors];
        for (unsigned side = 0; side < 2; ++side)
            for (unsigned i = 0; i < sides[side]->nf; ++i) v[side][i] = factor_at(sides[side]->f[i], a);
        uint64_t s = 0;
        for (uint64_t k = a; k < b; ++k) {
            uint64_t w[2] = {cbits[0], cbits[1]};
            for (unsigned side = 0; side < 2; ++side)
                for (unsigned i = 0; i < sides[side]->nf; ++i) {
                    w[side] += uint64_t(bitlen(v[side][i])) * sides[side]->f[i].power;
                    v[side][i] += sides[side]->f[i].alpha;
                }
            s += sbn4::algo::max(w[0], w[1]);
        }
        return s;
    }
    if (mode < 2) {   // one side: per factor its exact bit-length sum
        const product &x = *sides[mode == 0 ? 1 : 0];
        uint64_t s = uint64_t(cbits[mode == 0 ? 1 : 0]) * (b - a);
        for (unsigned i = 0; i < x.nf; ++i) {
            const linear_factor &f = x.f[i];
            uint64_t k = a;
            unsigned w = bitlen(factor_at(f, a));
            while (k < b) {
                // the first k' > k with a longer value: alpha k' + beta >= 2^w
                const u128 target = u128(1) << w;
                const i128 num = i128(target) - f.beta;
                u128 kn = num <= 0 ? 0 : ceil_div(u128(num), f.alpha);
                const uint64_t next = kn >= b ? b : uint64_t(kn);
                s += uint64_t(next - k) * w * f.power;
                k = next;
                if (k < b) w = bitlen(factor_at(f, k));   // a large alpha can pass several lengths in one step
            }
        }
        return s;
    }
    // both sides: every factor's next breakpoint (the first k with a longer value), merged in order; between two
    // breakpoints the sides' sums are constant, at each one the factors there change by their new lengths
    struct cursor {
        const linear_factor *f;
        u128 next;      // >= b: none before b
        unsigned w, side;
    };
    cursor cur[2 * max_factors];
    unsigned n = 0;
    uint64_t w[2] = {cbits[0], cbits[1]};
    auto next_of = [](const linear_factor &f, unsigned len) {
        const i128 num = i128(u128(1) << len) - f.beta;
        return num <= 0 ? u128(0) : ceil_div(u128(num), f.alpha);
    };
    for (unsigned side = 0; side < 2; ++side)
        for (unsigned i = 0; i < sides[side]->nf; ++i) {
            const linear_factor &f = sides[side]->f[i];
            const unsigned len = bitlen(factor_at(f, a));
            w[side] += uint64_t(len) * f.power;
            cur[n++] = cursor{&f, next_of(f, len), len, side};
        }
    uint64_t s = 0, k = a;
    for (;;) {
        u128 m = b;
        for (unsigned i = 0; i < n; ++i) m = sbn4::algo::min(m, cur[i].next);
        const uint64_t kk = uint64_t(m);
        s += (kk - k) * sbn4::algo::max(w[0], w[1]);
        if (kk >= b) break;
        for (unsigned i = 0; i < n; ++i)
            if (cur[i].next == m) {
                cursor &c = cur[i];
                const unsigned len = bitlen(factor_at(*c.f, kk));   // (a large alpha can pass several lengths)
                w[c.side] += uint64_t(len - c.w) * c.f->power;
                c.w = len, c.next = next_of(*c.f, len);
            }
        k = kk;
    }
    return s;
}

}  // namespace

log_interval log2_linear_sum(uint64_t alpha, int64_t beta, uint64_t a, uint64_t b) noexcept {
    if (a >= b) return {0, 0};
    const linear_factor f{alpha, beta, 1, 0};
    log_interval sum{0, 0};
    uint64_t k = a;
    // z = k + beta / alpha from the exact integer alpha k + beta (a large negative beta cannot cancel against k)
    auto position = [&](uint64_t i) { return as_real(factor_at(f, i)) / double(alpha); };
    // directly while z < 8 (8.5: the comparison is rounded) and for short ranges: one log2 of the values' product, its
    // exponent kept apart (scaling by 2^-800 is exact; values below 2^127, so the product stays below 2^927). Each value
    // converts within a relative 2^-51 (as_real: two roundings and a sum), each product rounds within 2^-53: the product
    // is within a relative n 2^-50 of the exact one for these n <= 25 terms (at most 9 of z < 8.5, then at most the last
    // 16), its log2 within 1.5 n 2^-50 of the exact sum, and point() covers log2's own rounding and the exponent's sum
    // (bsplit.md 9.2 H: one libm call instead of one a term)
    {
        double m = 1;
        int64_t ex = 0;
        unsigned n = 0;
        while (k < b && (b - k <= 16 || position(k) < 8.5)) {
            m *= as_real(factor_at(f, k));
            if (m > 0x1p800) m *= 0x1p-800, ex += 800;
            ++k, ++n;
        }
        if (n) {
            const log_interval v = point(double(ex) + std::log2(m));
            const double r = 1.5 * double(n) * 0x1p-50;
            sum = log_interval{v.lo - r, v.hi + r};
        }
    }
    if (k == b) return sum;
    // ln Gamma(z + h) - ln Gamma(z) = h ln z + (z + h - 1/2) log1p(h / z) - h - h / (12 z (z + h)) + E,
    // |E| <= 1 / (360 z^3) + 1 / (360 (z + h)^3)
    const double h = double(b - k), z = position(k);
    const double r = std::log1p(h / z), lz = std::log(z);
    const double terms[4] = {h * lz, (z + h - 0.5) * r, -h, -h / (12 * z * (z + h))};
    double g = 0, mass = 0;
    for (double t : terms) g += t, mass += std::fabs(t);
    const double analytic = (1 / (z * z * z) + 1 / ((z + h) * (z + h) * (z + h))) / 360;
    const double rounding = unit * mass + (r + h / (z * z)) * (4 * DBL_EPSILON * z);   // and z's own rounding
    const double scale = h * std::log2(double(alpha));
    const double value = scale + g / ln2;
    const double radius = (analytic + rounding) / ln2 * (1 + unit) + unit * (std::fabs(scale) + 1) + unit * std::fabs(value);
    return sum + log_interval{value - radius, value + radius};
}

status series_analyze(const series_term &in, series_facts &out) noexcept {
    std::memset(&out, 0, sizeof out);
    auto refuse = [](uint32_t why) {
        status s;
        s.c = code::unsupported, s.about = subject::size_limit, s.value = why;
        return s;
    };
    series_term t = in;
    if (t.a_degree > max_a_degree || t.first.present > 1 || (t.first.present && (!t.first.d || !t.first.u)))
        return refuse(series_limit_shape);
    const uint64_t k1 = t.begin + t.first.present;
    uint32_t why = 0;
    for (product *x : {&t.P, &t.Q, &t.R})
        if (!check_product(*x, k1, why)) return refuse(why);
    // a(k): wide coefficients within the limbs, narrowed where they all fit int64; the unused entries zero (terms
    // compare by their bytes)
    if (t.a_words == 1 || (t.a_words >= 2 && uint64_t(t.a_degree + 1) * t.a_words > max_a_limbs) || t.reserved)
        return refuse(series_limit_shape);
    if (t.a_words >= 2) {
        bool narrow = true;
        for (unsigned i = 0; i <= t.a_degree; ++i) {
            uint64_t w[max_a_limbs];
            bool neg;
            const unsigned n = a_coefficient(t, i, w, neg);
            if (n > 1 || (n == 1 && w[0] > (neg ? uint64_t(1) << 63 : (uint64_t(1) << 63) - 1))) narrow = false;
        }
        if (narrow) {
            for (unsigned i = 0; i <= t.a_degree; ++i) {
                uint64_t w[max_a_limbs];
                bool neg;
                const unsigned n = a_coefficient(t, i, w, neg);
                t.a[i] = !n ? 0 : neg ? int64_t(uint64_t(0) - w[0]) : int64_t(w[0]);
            }
            t.a_words = 0;
        } else {
            for (unsigned i = 0; i <= max_a_degree; ++i) t.a[i] = 0;
            for (unsigned i = (t.a_degree + 1) * t.a_words; i < max_a_limbs; ++i) t.a_wide[i] = 0;
            t.a_negative &= (2u << t.a_degree) - 1;
            for (unsigned i = 0; i <= t.a_degree; ++i) {   // a zero coefficient's sign cleared
                uint64_t w[max_a_limbs];
                bool neg;
                if (!a_coefficient(t, i, w, neg)) t.a_negative &= ~(1u << i);
            }
        }
    }
    if (t.a_words < 2) {
        for (unsigned i = 0; i < max_a_limbs; ++i) t.a_wide[i] = 0;
        t.a_negative = 0;
    }
    for (unsigned i = t.a_degree + 1; i <= max_a_degree; ++i) t.a[i] = 0;
    {   // a zero multiplier
        bool zero = true;
        for (unsigned i = 0; i <= t.a_degree; ++i) {
            uint64_t w[max_a_limbs];
            bool neg;
            if (a_coefficient(t, i, w, neg)) zero = false;
        }
        if (zero) return refuse(series_limit_shape);
    }
    for (product *x : {&t.P, &t.Q, &t.R}) canonical(*x);
    // the recipe
    if (t.stride) {
        if (!is_one(t.R) || t.first.present) return refuse(series_limit_shape);
        out.kind = recipe::binary;
        product *xs[2] = {&t.P, &t.Q};
        cancel_common(xs, 2);
    } else if (is_one(t.R) && !t.Q.sign0 && !t.Q.sign1) {
        out.kind = recipe::hyper;
    } else {
        out.kind = recipe::common;
        product *xs[3] = {&t.P, &t.Q, &t.R};
        cancel_common(xs, 3);
    }
    if (t.stride == 0) t.shift = 0;
    if (t.end && t.end <= k1) return refuse(series_limit_shape);   // a finite sum past its first leaf
    out.term = t;
    out.factored = k1;
    out.deg_p = degree(t.P) + t.a_degree, out.deg_q = degree(t.Q), out.deg_r = degree(t.R);
    out.bits_cp = bits_constant(t.P, out.twos_cp);
    out.bits_cq = bits_constant(t.Q, out.twos_cq);
    out.bits_cr = bits_constant(t.R, out.twos_cr);
    if (!out.bits_cp || !out.bits_cq || !out.bits_cr) return refuse(series_limit_shape);
    out.log2_cp = log2_constant(t.P), out.log2_cq = log2_constant(t.Q), out.log2_cr = log2_constant(t.R);
    // convergence: geometric decay of R / Q (binary: 2^-stride)
    out.log2_rho = none;
    if (out.kind != recipe::binary && !t.end) {   // (a finite sum needs no decay)
        if (out.deg_r > out.deg_q) return refuse(series_limit_divergent);
        if (out.deg_r == out.deg_q) {
            double lr = out.log2_cr - out.log2_cq;
            for (unsigned i = 0; i < t.R.nf; ++i) lr += t.R.f[i].power * std::log2(double(t.R.f[i].alpha));
            for (unsigned i = 0; i < t.Q.nf; ++i) lr -= t.Q.f[i].power * std::log2(double(t.Q.f[i].alpha));
            if (lr >= -1e-9) return refuse(series_limit_divergent);   // lim |R / Q| >= 1 (within rounding)
            out.log2_rho = lr;
        }
    }
    return ok_status();
}

namespace {
uint64_t bits_of(const series_facts &F, part x, uint64_t a, uint64_t b, bounds_memo *m) noexcept;
}
uint64_t series_bits(const series_facts &F, part x, uint64_t a, uint64_t b) noexcept { return bits_of(F, x, a, b, nullptr); }
namespace {
// series_bits; the first leaf's rest [factored, b) through the memo (its d, u, t parts: one each for all three parts)
uint64_t bits_of(const series_facts &F, part x, uint64_t a, uint64_t b, bounds_memo *m) noexcept {
    const series_term &t = F.term;
    if (a >= b) return 0;
    if (t.first.present && a == t.begin) {   // the explicit first leaf, then [factored, b)
        const unsigned bt = bitlen(t.first.t), bd = bitlen(t.first.d), bu = bitlen(t.first.u);
        if (b == F.factored) return x == part::t ? bt : x == part::d ? bd : bu;
        const uint64_t rd = series_bits(F, part::d, F.factored, b, m);
        if (x == part::d) return bd + rd;
        const uint64_t ru = F.kind == recipe::common ? series_bits(F, part::u, F.factored, b, m) : 0;
        if (x == part::u) return bu + ru;
        const uint64_t rt = series_bits(F, part::t, F.factored, b, m);
        return sbn4::algo::max<uint64_t>(bt + rd, bu + rt) + 1;   // T = t D_rest + u T_rest
    }
    const uint64_t len = b - a;
    // D and U: the interval log sum's upper bound + 1 (bitlen(prod x) <= floor(sum log2 x) + 1), the exact sums of the
    // factors' bit lengths only where it fails (bsplit.md 9.2 H, 2026-11-04: before, the smaller of the two, which was
    // the log bound but where nearly every value sits just below a power of two, then by a bit or two; the bit lengths
    // round each factor up, about half a bit each)
    auto by_logs = [&](const product &y, double log2_c, unsigned mode) {
        const log_interval l = product_log2_sum(y, log2_c, a, b);
        const double up = std::floor(l.hi) + 1;
        return up >= 0 && up < 0x1p62 ? uint64_t(up) : bit_sweep(t.R, F.bits_cr, t.Q, F.bits_cq, a, b, mode);
    };
    switch (x) {
        case part::d: return by_logs(t.Q, F.log2_cq, 0);
        case part::u: return F.kind == recipe::common ? by_logs(t.R, F.log2_cr, 1) : 1;
        case part::t: break;
    }
    // max_k bits P(k) (every factor and |a| grow with k: at b - 1), then the products around it
    uint64_t bp = F.bits_cp + poly_bits_upper(t, b - 1);
    for (unsigned i = 0; i < t.P.nf; ++i) bp += uint64_t(bitlen(factor_at(t.P.f[i], b - 1))) * t.P.f[i].power;
    const uint64_t around = F.kind == recipe::common ? bit_sweep(t.R, F.bits_cr, t.Q, F.bits_cq, a, b, 2)
                                                     : bit_sweep(t.R, F.bits_cr, t.Q, F.bits_cq, a, b, 0);
    const uint64_t scale = F.kind == recipe::binary ? uint64_t(t.stride) * (len - 1) : 0;
    return bp + around + scale + ceil_log2(len);
}
}  // namespace

namespace {
// sum_{k in [a, b)} v2(alpha k + beta) of a factor >= 1 on the range (values below 2^127)
uint64_t twos_sum(const linear_factor &f, uint64_t a, uint64_t b) noexcept {
    const unsigned s = unsigned(__builtin_ctzll(f.alpha));
    const uint64_t odd = f.alpha >> s, len = b - a;
    uint64_t sum = 0;
    i128 beta = f.beta;
    if (s) {   // alpha = 2^s odd: v2(beta) < s gives v2(beta) at every k, else s + v2(odd k + beta / 2^s)
        const unsigned vb = beta == 0 ? 128 : unsigned(__builtin_ctzll(uint64_t(beta < 0 ? -beta : beta)));
        if (vb < s) return uint64_t(vb) * len;
        sum = uint64_t(s) * len;
        beta /= i128(1) << s;   // exact
    }
    // odd k + beta = 0 mod 2^t exactly for k = -beta / odd mod 2^t: one class mod 2^t for every t
    u128 inv = nt::binvert(odd);
    inv *= 2 - u128(odd) * inv;   // the inverse mod 2^128
    const u128 r_full = u128(-beta) * inv;
    const u128 top = u128(odd) * (b - 1) + (beta > 0 ? u128(beta) : 0);   // the largest value
    for (unsigned t = 1; t < 128; ++t) {
        const u128 mod = u128(1) << t, mask = mod - 1;
        if (mod > top) break;
        const u128 r = r_full & mask;
        auto upto = [&](u128 x) { return (x >> t) + ((x & mask) > r ? 1 : 0); };   // #{k < x: k = r mod 2^t}
        sum += uint64_t(upto(b) - upto(a));
    }
    return sum;
}
uint64_t product_twos(const product &x, unsigned twos_c, uint64_t a, uint64_t b) noexcept {
    uint64_t s = uint64_t(twos_c) * (b - a);
    for (unsigned i = 0; i < x.nf; ++i) s += x.f[i].power * twos_sum(x.f[i], a, b);
    return s;
}
}  // namespace

uint64_t series_twos(const series_facts &F, part x, uint64_t a, uint64_t b) noexcept {
    const series_term &t = F.term;
    if (a >= b || x == part::t) return 0;
    if (x == part::u && F.kind != recipe::common) return 0;
    uint64_t s = 0;
    if (t.first.present && a == t.begin) {
        s = unsigned(__builtin_ctzll(x == part::d ? t.first.d : t.first.u));
        ++a;
        if (a >= b) return s;
    }
    return s + (x == part::d ? product_twos(t.Q, F.twos_cq, a, b) : product_twos(t.R, F.twos_cr, a, b));
}

uint64_t series_twos_min(const series_facts &F, part x, uint64_t len) noexcept {
    if (!len || x == part::t) return 0;
    if (x == part::u && F.kind != recipe::common) return 0;
    const product &y = x == part::d ? F.term.Q : F.term.R;
    uint64_t s = uint64_t(x == part::d ? F.twos_cq : F.twos_cr) * len;
    const uint64_t odd_classes = len - uint64_t(__builtin_popcountll(len));   // sum_{t >= 1} floor(len / 2^t)
    for (unsigned i = 0; i < y.nf; ++i) {
        const linear_factor &f = y.f[i];
        const unsigned sa = unsigned(__builtin_ctzll(f.alpha));
        uint64_t m = odd_classes;
        if (sa) {   // as twos_sum: v2(beta) < s gives v2(beta) at every k, else s + the odd part's classes
            const uint64_t ab = f.beta < 0 ? uint64_t(-(f.beta + 1)) + 1 : uint64_t(f.beta);
            const unsigned vb = ab == 0 ? 128 : unsigned(__builtin_ctzll(ab));
            m = vb < sa ? uint64_t(vb) * len : uint64_t(sa) * len + odd_classes;
        }
        s += uint64_t(f.power) * m;
    }
    return s;
}

double series_attenuation(const series_facts &F, uint64_t a) noexcept {
    const series_term &t = F.term;
    if (F.kind == recipe::binary) return double(t.stride) * double(a) - double(t.shift);
    if (a <= t.begin) return 0;
    double s = 0;
    if (t.first.present) s = std::log2(double(t.first.d)) - std::log2(double(t.first.u)) - unit * 64;
    if (a <= F.factored) return s;
    const log_interval q = product_log2_sum(t.Q, F.log2_cq, F.factored, a);
    if (F.kind == recipe::hyper) return s + q.lo;
    const log_interval r = product_log2_sum(t.R, F.log2_cr, F.factored, a);
    const double v = s + q.lo - r.hi;
    return v - unit * (std::fabs(q.lo) + std::fabs(r.hi));
}

namespace {
double log2_add(double x, double y) noexcept {   // log2(2^x + 2^y), rounded up
    if (x < y) std::swap(x, y);
    if (y <= none / 2) return x;
    return x + std::log2(1 + std::exp2(y - x)) + 1e-12 * (std::fabs(x) + 1);
}
}  // namespace

// An upper bound of log2 sum_{k in [a, b)} |term_k| (a >= the first factored index) without a geometric tail:
// chunks [x, y) of relative width 1/64 (single terms below 64), in each the largest term at most
//     2^-attenuation(x) |P a|(y - 1) / |Q|(x) max(1, |R|(y - 1) / |Q|(x))^(y - 1 - x)
// (the factors are >= 1 and grow with k from the first factored index on, so their values at the chunk's ends bound
// them inside it; binary: the step 2^-stride), times the chunk's terms. The terms may grow (Brent-McMillan's B, the
// incomplete gamma, gamma.md 3) or the sum be finite and its ratio past 1 (the refinement C).
double series_range_log2(const series_facts &F, uint64_t a, uint64_t b) noexcept {
    const series_term &t = F.term;
    if (a >= b) return none;
    // chunks of relative width 1/64 (one term below 64), each bounded by its first term's weight times the most growth
    // over it (R at its end over Q at its start) and its count. A chunk 48 bits below the sum so far doubles the next
    // one's width (falling terms: O(log) chunks); a wide chunk not that far below (its growth bound loosens with the
    // width) is taken again at 1/64, so every chunk kept wide adds below 2^-48 of the sum.
    // The attenuation at a chunk's start is carried along the walk (bsplit.md 9.2 H): series_attenuation's sums from
    // the first factored index to a once, then each chunk's span added (its direct product below 17 terms) instead of
    // two Stirling sums from the first factored index a chunk; the same interval bounds, summed.
    const double s0 = t.first.present ? std::log2(double(t.first.d)) - std::log2(double(t.first.u)) - unit * 64 : 0;
    log_interval qa{0, 0}, ra{0, 0};
    uint64_t cur = F.factored;
    auto attenuation = [&](uint64_t x) {
        if (F.kind == recipe::binary || x <= F.factored) return series_attenuation(F, x);
        if (x > cur) {
            qa = qa + product_log2_sum(t.Q, F.log2_cq, cur, x);
            if (F.kind != recipe::hyper) ra = ra + product_log2_sum(t.R, F.log2_cr, cur, x);
            cur = x;
        }
        if (F.kind == recipe::hyper) return s0 + qa.lo;
        const double v = s0 + qa.lo - ra.hi;
        return v - unit * (std::fabs(qa.lo) + std::fabs(ra.hi));
    };
    auto chunk = [&](uint64_t x, uint64_t y) {
        const double la = poly_log2_upper(t, y - 1);
        if (!(la > none / 2)) return none;
        const double qx = product_log2_at(t.Q, F.log2_cq, x, false);
        double lm = product_log2_at(t.P, F.log2_cp, y - 1, true) + la - qx;
        double step;
        if (F.kind == recipe::binary) step = -double(t.stride);
        else if (F.kind == recipe::hyper) step = -qx;
        else step = product_log2_at(t.R, F.log2_cr, y - 1, true) - qx;
        lm += sbn4::algo::max(0.0, step) * double(y - 1 - x) - attenuation(x) + std::log2(double(y - x));
        return lm + unit * (std::fabs(lm) + 1);
    };
    double sum = none;
    uint64_t widen = 1;
    for (uint64_t x = a; x < b;) {
        const uint64_t w = sbn4::algo::max<uint64_t>(1, x / 64);
        uint64_t y;
        double c;
        for (;;) {
            y = b - x <= w * widen ? b : x + w * widen;
            c = chunk(x, y);
            if (widen > 1 && c > none / 2 && c >= sum - 48) {
                widen = 1;
                continue;
            }
            break;
        }
        if (c > none / 2) sum = log2_add(sum, c);
        widen = c < sum - 48 ? sbn4::algo::min<uint64_t>(widen * 2, uint64_t(1) << 40) : 1;
        x = y;
    }
    return sum;
}

double series_tail_bits(const series_facts &F, uint64_t n) noexcept {
    const series_term &t = F.term;
    if (n < F.factored || n == 0) return none;
    if (t.end) {   // a finite sum: what is left of it
        if (n >= t.end) return 1e300;
        const double r = series_range_log2(F, n, t.end);
        return r <= none / 2 ? 1e300 : -r;
    }
    // the amplitude: |P(k) / Q(k)| <= M (k / n)^(deg P - deg Q) for k >= n
    const double la = poly_log2_upper(t, n);
    if (la == none) return 1e300;   // a(k) = 0: no tail
    const double lm = product_log2_edge(t.P, F.log2_cp, n, true) + la - product_log2_edge(t.Q, F.log2_cq, n, false);
    const double grow = F.deg_p > F.deg_q ? double(F.deg_p - F.deg_q) / double(n) / ln2 : 0;   // log2 of e^(d / n)
    double lq;   // log2 of the geometric ratio bound
    double head;  // -log2 of the weight at n
    if (F.kind == recipe::binary) {
        lq = -double(t.stride) + grow;
        head = double(t.stride) * double(n) - double(t.shift);
    } else {
        const double lr = F.kind == recipe::hyper ? 0 : product_log2_edge(t.R, F.log2_cr, n, true);
        lq = lr - product_log2_edge(t.Q, F.log2_cq, n, false) + grow;
        head = series_attenuation(F, n);
    }
    lq += unit * (std::fabs(lq) + 1);
    if (lq >= -1e-12) return none;
    const double one_minus = -std::expm1(lq * ln2);   // 1 - 2^lq
    const double v = head - lm + std::log2(one_minus);
    return v - unit * (std::fabs(head) + std::fabs(lm) + 1);
}

namespace {
double abs_tail_of(const series_facts &F, uint64_t a, bounds_memo *m) noexcept {
    const series_term &t = F.term;
    if (a < t.begin) a = t.begin;
    double first = none;   // log2 |t / d| of the first leaf at begin
    if (t.first.present && a == t.begin) {
        first = t.first.t ? std::log2(double(t.first.t)) - std::log2(double(t.first.d)) + 1e-9 : none;
        a = F.factored;
    }
    auto add = log2_add;
    if (t.end) {   // a finite sum: its range (from the factored terms on: the tail bound's, which the memo shares)
        if (a < F.factored) return add(series_range_log2(F, a, t.end), first);
        const double tb = series_tail_bits(F, a, m);
        return add(tb >= 1e299 ? none : -tb, first);
    }
    // the geometric bound from n0 on, the terms' own bounds (2^(log2 |P/Q|(k) - attenuation(k))) on [a, n0); where the
    // geometric bound starts past 4096 terms (the terms grow first: gamma.md 3), the range bound up to there
    uint64_t n0 = sbn4::algo::max<uint64_t>(a, 1);
    double tail = series_tail_bits(F, n0, m);
    for (uint64_t step = 1; tail <= none / 2 && n0 - a <= 4096; step *= 2) n0 = a + step, tail = series_tail_bits(F, n0, m);
    if (tail <= none / 2) {
        for (uint64_t step = 8192; tail <= none / 2 && step < (uint64_t(1) << 62); step *= 2)
            n0 = a + step, tail = series_tail_bits(F, n0, m);
        if (tail <= none / 2) return 1e300;
        // the least such n0 by bisection (the geometric bound holds from there on), then [a, n0) by ranges
        uint64_t lo = n0 - (n0 - a) / 2, hi = n0;
        while (hi - lo > 1) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (series_tail_bits(F, mid, m) > none / 2) hi = mid;
            else lo = mid;
        }
        n0 = hi, tail = series_tail_bits(F, n0, m);
        return add(add(-tail, series_range_log2(F, a, n0)), first);
    }
    double sum = -tail;
    for (uint64_t k = a; k < n0; ++k) {   // at k = 0 every factor is >= 1 (a first leaf at 0 moved a past it)
        const double la = poly_log2_upper(t, k);
        if (la == none) continue;
        // the term's own factors (the edge bounds hold for all k past n and drop a positive beta of Q: at k = 0 an
        // acoth's 2k + 1 became 0 and the tail no bound, 2026-11-02)
        const double lm = product_log2_at(t.P, F.log2_cp, k, true) + la - product_log2_at(t.Q, F.log2_cq, k, false);
        sum = add(sum, lm - series_attenuation(F, k));
    }
    return add(sum, first);
}
}  // namespace

double series_abs_tail_log2(const series_facts &F, uint64_t a) noexcept { return abs_tail_of(F, a, nullptr); }

namespace {
bounds_memo::entry &memo_slot(bounds_memo &m, uint32_t key, uint64_t a, uint64_t b) noexcept {
    // (the top bits of the products: every bit of a, b and the key reaches them; the part must, or a node's three parts
    // take one slot)
    const uint64_t h = (a * 0x9e3779b97f4a7c15ull) ^ (b * 0xc2b2ae3d27d4eb4full) ^ (uint64_t(key) * 0xd6e8feb86659fd93ull);
    static_assert(bounds_memo::size == 256, "the slot is the hash's top 8 bits");
    bounds_memo::entry &x = m.e[h >> 56];
    if (x.key != key || x.a != a || x.b != b) x.key = key, x.a = a, x.b = b, x.valid = 0;
    return x;
}
}  // namespace

uint64_t series_bits(const series_facts &F, part x, uint64_t a, uint64_t b, bounds_memo *m) noexcept {
    if (!m) return bits_of(F, x, a, b, nullptr);
    {
        bounds_memo::entry &e = memo_slot(*m, uint32_t(x) + 1, a, b);
        if (e.valid & 1) return e.bits;
    }
    const uint64_t v = bits_of(F, x, a, b, m);   // (its first-leaf parts may take other slots: the entry looked up again)
    bounds_memo::entry &e = memo_slot(*m, uint32_t(x) + 1, a, b);
    e.bits = v, e.valid |= 1;
    return v;
}
uint64_t series_twos(const series_facts &F, part x, uint64_t a, uint64_t b, bounds_memo *m) noexcept {
    if (!m) return series_twos(F, x, a, b);
    bounds_memo::entry &e = memo_slot(*m, uint32_t(x) + 1, a, b);
    if (!(e.valid & 2)) e.twos = series_twos(F, x, a, b), e.valid |= 2;
    return e.twos;
}
namespace {
// a double in a memo entry (key 4: the absolute tail at a; 5: the tail bound at n)
double memo_double(bounds_memo &m, uint32_t key, uint64_t a, double (*f)(const series_facts &, uint64_t, bounds_memo *),
                   const series_facts &F) noexcept {
    {
        const bounds_memo::entry &e = memo_slot(m, key, a, 0);
        if (e.valid & 1) {
            double v;
            std::memcpy(&v, &e.bits, 8);
            return v;
        }
    }
    const double v = f(F, a, &m);   // (its own lookups may take the slot: looked up again)
    bounds_memo::entry &e = memo_slot(m, key, a, 0);
    std::memcpy(&e.bits, &v, 8), e.valid |= 1;
    return v;
}
double tail_of(const series_facts &F, uint64_t n, bounds_memo *) noexcept { return series_tail_bits(F, n); }
}  // namespace
double series_abs_tail_log2(const series_facts &F, uint64_t a, bounds_memo *m) noexcept {
    return m ? memo_double(*m, 4, a, abs_tail_of, F) : abs_tail_of(F, a, nullptr);
}
double series_tail_bits(const series_facts &F, uint64_t n, bounds_memo *m) noexcept {
    return m ? memo_double(*m, 5, n, tail_of, F) : series_tail_bits(F, n);
}

uint64_t series_kept_words(const series_facts &F, double bits, uint64_t a, unsigned blocks) noexcept {
    return series_kept_words(F, bits, a, blocks, nullptr);
}
uint64_t series_kept_words(const series_facts &F, double bits, uint64_t a, unsigned blocks, bounds_memo *m) noexcept {
    const double tail = series_abs_tail_log2(F, a, m);
    if (tail >= 1e299) return UINT64_MAX;   // no bound: keep everything
    const double need = bits + tail + std::log2(16.0 * sbn4::algo::max(blocks, 1u)) + 1e-6 * (std::fabs(bits) + 1);
    return need <= 0 ? 2 : uint64_t(std::ceil(need / 64)) + 1;
}

namespace {
// The least n in (lo, cap] with f(n) >= 0, f monotone and f(lo) = flo < 0 (-1e300: the bound does not hold there yet):
// from a guess, galloping up past it while f fails, then interpolation between the bracket's values (the tail bounds are
// close to linear in n for geometric series, n log n for faster ones) with the Illinois correction (an end kept twice
// in a row has its value halved for the next interpolation), bisection where a value is not finite. 0 when f(cap) < 0.
// Any n returned satisfies f; the least where f is monotone.
template <class Fn> uint64_t least_passing(Fn &&f, uint64_t lo, double flo, uint64_t cap, uint64_t guess) noexcept {
    uint64_t n = sbn4::algo::min(sbn4::algo::max(guess, lo + 1), cap), hi = 0;
    double fhi = 0, v = f(n);
    if (v >= 0) {
        hi = n, fhi = v;
    } else {
        uint64_t step = sbn4::algo::max<uint64_t>(1, (n - lo) / 8);
        for (;;) {
            lo = n, flo = v;
            if (n == cap) return 0;
            n = cap - n <= step ? cap : n + step;
            step *= 2;
            if ((v = f(n)) >= 0) {
                hi = n, fhi = v;
                break;
            }
        }
    }
    int kept = 0;   // the end kept by the last probe: -1 lo, 1 hi
    double glo = flo, ghi = fhi;   // the values the interpolation uses
    while (hi - lo > 1) {
        uint64_t m = lo + (hi - lo) / 2;
        if (glo > -1e299 && ghi < 1e299 && ghi > glo) {
            const double x = double(lo) + double(hi - lo) * (-glo / (ghi - glo));
            m = x >= double(hi) ? hi - 1 : sbn4::algo::max(lo + 1, sbn4::algo::min(hi - 1, uint64_t(std::ceil(x))));
        }
        v = f(m);
        if (v >= 0) {
            hi = m, fhi = ghi = v;
            glo = kept == -1 ? glo / 2 : flo;   // lo kept twice: its weight halved
            kept = -1;
        } else {
            lo = m, flo = glo = v;
            ghi = kept == 1 ? ghi / 2 : fhi;
            kept = 1;
        }
    }
    return hi;
}
}  // namespace

// The least n with series_tail_bits(n) >= bits (bsplit.md 9.2 H): a guess from the rate (binary: stride bits a term;
// geometric: -log2 rho; faster: d log2 n! for d = deg Q - deg R with the constants and alphas' rate, a few Newton steps),
// then least_passing on the tail bound itself, a few evaluations instead of a doubling and a bisection (2 log2 N). A
// finite sum (gamma.md 5: its tail a range bound over [n, end), costly) is found first on its single terms' bounds (each
// below the range's first chunk), then the range bound from there.
uint64_t series_terms(const series_facts &F, double bits) noexcept { return series_terms(F, bits, nullptr); }
uint64_t series_terms(const series_facts &F, double bits, bounds_memo *mm) noexcept {
    const series_term &t = F.term;
    const uint64_t k1 = sbn4::algo::max<uint64_t>(F.factored, 1), limit = (uint64_t(1) << 62) - 1;
    const double f1 = series_tail_bits(F, k1, mm) - bits;
    if (f1 >= 0) return k1;
    const uint64_t cap = t.end ? t.end : limit;
    auto tail = [&](uint64_t n) { return series_tail_bits(F, n, mm) - bits; };
    uint64_t guess = k1 + 1;
    if (t.end) {   // the single terms' bounds: the least n whose term is below 2^-bits
        auto one = [&](uint64_t n) {
            const double r = series_range_log2(F, n, n + 1);
            return r <= none / 2 ? 1e300 : -r - bits;
        };
        guess = least_passing(one, k1, -1e300, cap - 1, k1 + 1);
        if (!guess) guess = cap;
    } else if (F.kind == recipe::binary) {
        guess = uint64_t(sbn4::algo::max(1.0, std::ceil((bits + double(t.shift)) / double(t.stride)))) + 1;
    } else if (F.log2_rho > none / 2) {
        guess = k1 + uint64_t(sbn4::algo::min(double(limit / 2), std::ceil(bits / -F.log2_rho))) + 1;
    } else if (F.deg_q > F.deg_r) {   // d (n log2 n - n log2 e) + c n = bits
        double c = F.log2_cq - F.log2_cr;
        for (unsigned i = 0; i < t.Q.nf; ++i) c += t.Q.f[i].power * std::log2(double(t.Q.f[i].alpha));
        for (unsigned i = 0; i < t.R.nf; ++i) c -= t.R.f[i].power * std::log2(double(t.R.f[i].alpha));
        const double d = double(F.deg_q - F.deg_r), log2e = 1.4426950408889634;
        double n = sbn4::algo::max(4.0, bits / (d * std::log2(sbn4::algo::max(4.0, bits))));
        for (int it = 0; it < 6; ++it) {
            const double g = d * (n * std::log2(n) - n * log2e) + c * n - bits, dg = d * std::log2(n) + c;
            if (!(dg > 0)) break;
            n = sbn4::algo::max(2.0, n - g / dg);
        }
        guess = k1 + uint64_t(sbn4::algo::min(double(limit / 2), std::ceil(n)));
    }
    return least_passing(tail, k1, f1 > none / 2 ? f1 : -1e300, cap, guess);
}

}  // namespace sbn4::series
