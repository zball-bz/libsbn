// SPDX-License-Identifier: LGPL-3.0-or-later
// A ball's radius (contract 04 "ball"; docs/design/ball-radius.md 4): an upper bound m 2^(e - 30) with a 30-bit mantissa
// m in [2^29, 2^30) in a word and an int64 exponent, 16 bytes. Zero is m = 0, e = 0; +inf (no information) is m = 0,
// e = inf_exp: one comparison tells finite nonzero, zero and +inf apart. Every operation rounds up (an upper bound of the
// exact result, a few ulps above the least one allowed); the exponent stays within [emin, emax]: above it the result is
// +inf, below it the least positive value (both still upper bounds). Products of two mantissas stay below 2^60, so a
// three-term multiply-add fits a word with no overflow check (ball-radius.md 1). Lower bounds (dividing by a radius's
// complement) have their own calls (_lower).
#pragma once
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sbn4::ball {

struct mag {
    uint64_t m;   // [2^29, 2^30), or 0 (zero, +inf)
    int64_t e;    // value m 2^(e - 30) in [2^(e - 1), 2^e)
};

inline constexpr int mag_bits = 30;
// (contract 04: the radius is 16 B; contract 01 "结构布局")
static_assert(sizeof(mag) == 16 && std::is_trivially_copyable_v<mag> && std::has_unique_object_representations_v<mag>);
inline constexpr int64_t mag_emax = int64_t(1) << 62, mag_emin = -(int64_t(1) << 62);
inline constexpr int64_t mag_inf_exp = INT64_MAX;

constexpr mag mag_zero() noexcept { return mag{0, 0}; }
constexpr mag mag_inf() noexcept { return mag{0, mag_inf_exp}; }
constexpr bool mag_is_zero(const mag &a) noexcept { return a.m == 0 && a.e == 0; }
constexpr bool mag_is_inf(const mag &a) noexcept { return a.m == 0 && a.e == mag_inf_exp; }
constexpr bool mag_is_finite(const mag &a) noexcept { return a.e != mag_inf_exp || a.m != 0; }

namespace detail {
constexpr int bitlen(uint64_t x) noexcept { return x ? 64 - __builtin_clzll(x) : 0; }
// the exponent's range: above emax +inf, below emin the least positive value
constexpr mag clamp(uint64_t m, int64_t e) noexcept {
    if (e > mag_emax) return mag_inf();
    if (e < mag_emin) return mag{uint64_t(1) << (mag_bits - 1), mag_emin};
    return mag{m, e};
}
}  // namespace detail

// An upper bound of x 2^(e - 30) (+ less than one unit of x when inexact): x != 0, |e| at most 2^62 + 128
constexpr mag mag_up(uint64_t x, int64_t e, bool inexact = false) noexcept {
    const int b = detail::bitlen(x);
    uint64_t m;
    if (b > mag_bits) {
        const int s = b - mag_bits;
        m = x >> s;
        if (inexact || (x & ((uint64_t(1) << s) - 1))) ++m;
        e += s;
    } else {   // (inexact: below x + 1, one unit of x = 2^(30 - b) of m)
        m = (x + (inexact ? 1 : 0)) << (mag_bits - b);
        e -= mag_bits - b;
    }
    if (m == uint64_t(1) << mag_bits) m >>= 1, ++e;
    return detail::clamp(m, e);
}
// A lower bound of x 2^(e - 30) (x != 0; truncated: below the value by less than one unit of the mantissa)
constexpr mag mag_down(uint64_t x, int64_t e) noexcept {
    const int b = detail::bitlen(x);
    uint64_t m;
    if (b > mag_bits) m = x >> (b - mag_bits), e += b - mag_bits;
    else m = x << (mag_bits - b), e -= mag_bits - b;
    if (e > mag_emax) return mag{(uint64_t(1) << mag_bits) - 1, mag_emax};
    if (e < mag_emin) return mag_zero();
    return mag{m, e};
}
// 2^k exactly (within the range)
constexpr mag mag_pow2(int64_t k) noexcept { return detail::clamp(uint64_t(1) << (mag_bits - 1), k + 1); }

// a + b, rounded up
constexpr mag mag_add(const mag &a, const mag &b) noexcept {
    if (!a.m) return a.e ? a : b;   // (a zero: b; a +inf: +inf)
    if (!b.m) return b.e ? b : a;
    const mag &x = a.e >= b.e ? a : b, &y = a.e >= b.e ? b : a;
    const uint64_t d = uint64_t(x.e - y.e);
    if (d >= 62) return mag_up(x.m, x.e, true);
    const uint64_t X = x.m << 32, Ys = y.m << 32, Y = Ys >> d;   // (below 2^62 each: the sum below 2^63)
    return mag_up(X + Y, x.e - 32, (Y << d) != Ys);
}
// a b, rounded up
constexpr mag mag_mul(const mag &a, const mag &b) noexcept {
    if (!a.m || !b.m) {
        if (mag_is_inf(a) || mag_is_inf(b)) return (mag_is_zero(a) || mag_is_zero(b)) ? mag_zero() : mag_inf();
        return mag_zero();
    }
    const __int128 e = __int128(a.e) + b.e - mag_bits;
    if (e > mag_emax + 64) return mag_inf();
    if (e < mag_emin - 64) return detail::clamp(0, mag_emin - 1);
    return mag_up(a.m * b.m, int64_t(e));
}
// a b + c, rounded up (one rounding for the product, one for the sum)
constexpr mag mag_addmul(const mag &c, const mag &a, const mag &b) noexcept { return mag_add(c, mag_mul(a, b)); }
// a 2^k
constexpr mag mag_mul_2exp(const mag &a, int64_t k) noexcept {
    if (!a.m) return a;
    const __int128 e = __int128(a.e) + k;
    return e > mag_emax ? mag_inf() : e < mag_emin ? detail::clamp(0, mag_emin - 1) : mag{a.m, int64_t(e)};
}
// -1, 0, 1 for a <, =, > b (+inf the largest)
constexpr int mag_cmp(const mag &a, const mag &b) noexcept {
    if (!a.m || !b.m) {
        const int ra = a.m ? 1 : mag_is_inf(a) ? 2 : 0, rb = b.m ? 1 : mag_is_inf(b) ? 2 : 0;
        if (ra != rb) return ra < rb ? -1 : 1;
        return 0;
    }
    if (a.e != b.e) return a.e < b.e ? -1 : 1;
    return a.m == b.m ? 0 : a.m < b.m ? -1 : 1;
}
constexpr mag mag_max(const mag &a, const mag &b) noexcept { return mag_cmp(a, b) >= 0 ? a : b; }

// An upper bound of |x| for x = (top limbs ..) 2^(64 g): x's two top limbs t (nonzero), t2 and whether any limb below
// them is nonzero; g = the exponent (in limbs) of t's limb: x < (t + 1) 2^(64 g)
constexpr mag mag_of_limbs(uint64_t t, uint64_t t2, bool rest, int64_t g) noexcept {
    const int b = detail::bitlen(t);
    const uint64_t X = b == 64 ? t : (t << (64 - b)) | (t2 >> b);
    const bool lost = rest || (b < 64 ? (t2 << (64 - b)) != 0 : t2 != 0);
    // X holds the bits from x's top bit down 64 places: x <= (X + lost) 2^(64 g + b - 64)
    return mag_up(X, 64 * g + b - 64 + mag_bits, lost);
}

// A lower bound of |x| for x = (top limbs ..) 2^(64 g): x's top limb t (nonzero), the next t2 (x >= the bits from x's top
// bit down 64 places)
constexpr mag mag_low_of_limbs(uint64_t t, uint64_t t2, int64_t g) noexcept {
    const int b = detail::bitlen(t);
    const uint64_t X = b == 64 ? t : (t << (64 - b)) | (t2 >> b);
    return mag_down(X, 64 * g + b - 64 + mag_bits);
}

// A lower bound of max(a - b, 0) (a, b upper bounds of their own: the caller's a is a lower bound of what it stands for)
constexpr mag mag_sub_lower(const mag &a, const mag &b) noexcept {
    if (!a.m) return a.e ? a : mag_zero();   // (+inf - b: +inf)
    if (!b.m) return b.e ? mag_zero() : a;   // (a - +inf: 0)
    if (mag_cmp(a, b) <= 0) return mag_zero();
    const uint64_t d = uint64_t(a.e - b.e);   // (a > b: a.e >= b.e)
    const uint64_t X = a.m << 32;
    uint64_t Y = 1;   // (d >= 62: b below one unit of X)
    if (d < 62) {
        const uint64_t Ys = b.m << 32;
        Y = (Ys >> d) + ((Ys >> d << d) != Ys ? 1 : 0);
    }
    return X > Y ? mag_down(X - Y, a.e - 32) : mag_zero();
}

namespace detail {
// clamp an exponent computed in 128 bits for mag_up's range
constexpr bool wide_out(__int128 e, mag &r) noexcept {
    if (e > mag_emax + 64) return r = mag_inf(), true;
    if (e < mag_emin - 64) return r = mag{uint64_t(1) << (mag_bits - 1), mag_emin}, true;
    return false;
}
// floor(sqrt(M)), M < 2^62
inline uint64_t isqrt(uint64_t M) noexcept {
    uint64_t s = uint64_t(std::sqrt(double(M)));
    while (s * s > M) --s;
    while ((s + 1) * (s + 1) <= M) ++s;
    return s;
}
}  // namespace detail

// a b rounded down (a lower bound of the product)
constexpr mag mag_mul_lower(const mag &a, const mag &b) noexcept {
    if (mag_is_zero(a) || mag_is_zero(b)) return mag_zero();
    if (mag_is_inf(a) || mag_is_inf(b)) return mag{(uint64_t(1) << mag_bits) - 1, mag_emax};
    const __int128 e = __int128(a.e) + b.e - mag_bits;
    if (e > mag_emax) return mag{(uint64_t(1) << mag_bits) - 1, mag_emax};
    if (e < mag_emin + 64) return mag_zero();
    return mag_down(a.m * b.m, int64_t(e));
}
constexpr mag mag_min(const mag &a, const mag &b) noexcept { return mag_cmp(a, b) <= 0 ? a : b; }

// a / b, rounded up (b: the caller's lower bound of the divisor); a / 0 = +inf, 0 / b = 0, a / +inf = 0
constexpr mag mag_div(const mag &a, const mag &b) noexcept {
    if (mag_is_zero(a) || mag_is_inf(b)) return mag_zero();
    if (mag_is_inf(a) || mag_is_zero(b)) return mag_inf();
    const uint64_t N = a.m << 33, q = N / b.m;   // q in (2^32, 2^34): a / b = (N / b.m) 2^(a.e - b.e - 33)
    const __int128 e = __int128(a.e) - b.e - 3;
    mag r{};
    if (detail::wide_out(e, r)) return r;
    return mag_up(q, int64_t(e), q * b.m != N);
}
// a / b rounded down (b: an upper bound of the divisor); a / +inf = 0
constexpr mag mag_div_lower(const mag &a, const mag &b) noexcept {
    if (mag_is_zero(a) || mag_is_inf(b)) return mag_zero();
    if (mag_is_inf(a) || mag_is_zero(b)) return mag_inf();
    const uint64_t q = (a.m << 33) / b.m;
    const __int128 e = __int128(a.e) - b.e - 3;
    if (e > mag_emax) return mag{(uint64_t(1) << mag_bits) - 1, mag_emax};
    if (e < mag_emin + 64) return mag_zero();
    return mag_down(q, int64_t(e));
}
// sqrt(a) rounded up / down
inline mag mag_sqrt(const mag &a, bool up = true) noexcept {
    if (!a.m) return a;
    // a = m 2^t (t = a.e - 30) = M 2^(t - s), M = m 2^s in [2^60, 2^62), t - s even: sqrt(a) = sqrt(M) 2^((t - s) / 2)
    const int64_t t = a.e - mag_bits;
    const int s = (t & 1) ? 31 : 32;   // (t - 31 even for odd t)
    const uint64_t M = a.m << s, S = detail::isqrt(M);   // S in [2^30, 2^31)
    const int64_t E = (t - s) / 2 + mag_bits;
    return up ? mag_up(S, E, S * S != M) : mag_down(S, E);
}
// 1 / sqrt(a) rounded up
inline mag mag_rsqrt(const mag &a) noexcept { return mag_div(mag_pow2(0), mag_sqrt(a, false)); }

// a as a double rounded up (+inf above the double range; below it the least normal double)
inline double mag_get_d(const mag &a) noexcept {
    if (!a.m) return a.e ? HUGE_VAL : 0.0;
    if (a.e > 1000) return HUGE_VAL;
    if (a.e < -1000) return 0x1p-1000;
    return std::ldexp(double(a.m), int(a.e - mag_bits));   // (exact)
}
// log2 of a as a double (no clamp: estimates of tiny or huge radii; zero -inf, +inf +inf), within a few ulps
inline double mag_log2(const mag &a) noexcept {
    if (!a.m) return a.e ? HUGE_VAL : -HUGE_VAL;
    return double(a.e - mag_bits) + std::log2(double(a.m));
}
// An upper bound of a double d >= 0 (+inf, NaN: +inf)
inline mag mag_set_d(double d) noexcept {
    if (!(d < HUGE_VAL)) return mag_inf();
    if (d <= 0) return mag_zero();
    int k = 0;
    const double f = std::frexp(d, &k);                 // d = f 2^k, f in [1/2, 1)
    const uint64_t M = uint64_t(std::ldexp(f, 53));      // exact: d = M 2^(k - 53)
    return mag_up(M, int64_t(k) - 53 + mag_bits);
}
// A lower bound of a double d >= 0 (+inf: the largest finite mag)
inline mag mag_set_d_lower(double d) noexcept {
    if (!(d > 0)) return mag_zero();
    if (!(d < HUGE_VAL)) return mag{(uint64_t(1) << mag_bits) - 1, mag_emax};
    int k = 0;
    const double f = std::frexp(d, &k);
    return mag_down(uint64_t(std::ldexp(f, 53)), int64_t(k) - 53 + mag_bits);
}
// cbrt(a) rounded up / down: a = (m 2^s) 2^(3 q), s in 0 .. 2, m 2^s exact in a double; libm's cbrt within an ulp, times
// 1 +- 2^-40
inline mag mag_cbrt(const mag &a, bool up = true) noexcept {
    if (!a.m) return a;
    const int64_t t = a.e - mag_bits, q = t >= 0 ? t / 3 : -((-t + 2) / 3), s = t - 3 * q;
    const double c = std::cbrt(std::ldexp(double(a.m), int(s)));
    return mag_mul_2exp(up ? mag_set_d(c * (1 + 0x1p-40)) : mag_set_d_lower(c * (1 - 0x1p-40)), q);
}
// a^k rounded up / down (k >= 0; binary powering)
constexpr mag mag_pow(const mag &a, uint64_t k, bool up = true) noexcept {
    mag r = mag_pow2(0), b = a;
    for (; k; k >>= 1) {
        if (k & 1) r = up ? mag_mul(r, b) : mag_mul_lower(r, b);
        if (k > 1) b = up ? mag_mul(b, b) : mag_mul_lower(b, b);
    }
    return r;
}
// a^(1/n) rounded up / down (n >= 1): a = (m 2^s) 2^(n q), s in [0, n); (m 2^s)^(1/n) = 2^((log2 m + s) / n), the
// exponent in [0, 1 + 30 / n) within 2^-50 in a double; libm's exp2 within an ulp, times 1 +- 2^-40
inline mag mag_root(const mag &a, uint64_t n, bool up = true) noexcept {
    if (!a.m || n == 1) return a;
    const int64_t t = a.e - mag_bits;
    const __int128 nn = __int128(n);
    __int128 q = t >= 0 ? __int128(t) / nn : -((-__int128(t) + nn - 1) / nn);
    const __int128 s = __int128(t) - nn * q;   // [0, n)
    const double v = (std::log2(double(a.m)) + double(s)) / double(n);
    const double c = std::exp2(v);
    return mag_mul_2exp(up ? mag_set_d(c * (1 + 0x1p-40)) : mag_set_d_lower(c * (1 - 0x1p-40)), int64_t(q));
}
// exp(a) - 1 rounded up: libm's expm1 of a's exact double (within an ulp: glibc's documented bound) times 1 + 2^-40;
// below 2^-1000 a + a^2 (exp(a) - 1 <= a + (e - 2) a^2 for a <= 1); +inf from 710 on
inline mag mag_expm1(const mag &a) noexcept {
    if (!a.m) return a;
    if (a.e <= -1000) return mag_add(a, mag_mul(a, a));
    if (a.e > 10) return mag_inf();   // (a >= 1024)
    return mag_set_d(std::expm1(mag_get_d(a)) * (1 + 0x1p-40));
}
// exp(a) rounded up
inline mag mag_exp(const mag &a) noexcept { return mag_add(mag_pow2(0), mag_expm1(a)); }

// ---- fused radius formulas (ball/ball.hpp): a nonnegative quantity v 2^k with v a double (0: zero) and k an int64 ----
// A formula runs on these in round to nearest and converts once at its end (dq_up: times 1 + 2^-48, then up to 30 bits:
// at most 12 roundings of 2^-53 each before it); lower bounds are rounded down where they are made (dq_low, dq_sub_low).
// v stays within [2^-200, 2^200] for nonzero quantities (mantissas, top limbs and their products and quotients), k within
// +-2^63 when the inputs' exponents are within +-dq_lim (radii) and the fp range (midpoints: 2^61 bits).
struct dq {
    double v;
    int64_t k;
};
inline constexpr int64_t dq_lim = int64_t(1) << 60;
constexpr bool dq_in(const mag &a) noexcept { return uint64_t(a.e + dq_lim) <= uint64_t(2 * dq_lim); }
namespace detail {
// 2^d for d <= 0 (0 below -1022)
inline double p2neg(int64_t d) noexcept {
    return d < -1022 ? 0.0 : __builtin_bit_cast(double, uint64_t(1023 + d) << 52);
}
inline int64_t dexp(double v) noexcept { return int64_t((__builtin_bit_cast(uint64_t, v) >> 52) & 0x7ff) - 1023; }
}  // namespace detail
inline dq dq_of(const mag &a) noexcept { return dq{double(a.m), a.e - mag_bits}; }   // (exact)
inline dq dq_mul(const dq &a, const dq &b) noexcept { return dq{a.v * b.v, a.k + b.k}; }
inline dq dq_div(const dq &a, const dq &b) noexcept { return dq{a.v / b.v, a.k - b.k}; }   // (b nonzero)
inline dq dq_add(const dq &a, const dq &b) noexcept {
    const int64_t ka = a.v != 0 ? a.k : INT64_MIN / 2, kb = b.v != 0 ? b.k : INT64_MIN / 2, K = ka > kb ? ka : kb;
    return dq{a.v * detail::p2neg(ka - K) + b.v * detail::p2neg(kb - K), K};
}
// a + b + c + d at one scale (zero terms ignored)
inline dq dq_sum(const dq &a, const dq &b, const dq &c, const dq &d) noexcept {
    constexpr int64_t no = INT64_MIN / 2;
    const int64_t ka = a.v != 0 ? a.k : no, kb = b.v != 0 ? b.k : no, kc = c.v != 0 ? c.k : no, kd = d.v != 0 ? d.k : no;
    const int64_t k1 = ka > kb ? ka : kb, k2 = kc > kd ? kc : kd, K = k1 > k2 ? k1 : k2;
    return dq{(a.v * detail::p2neg(ka - K) + b.v * detail::p2neg(kb - K)) +
                  (c.v * detail::p2neg(kc - K) + d.v * detail::p2neg(kd - K)),
              K};
}
// max(a - b, 0) rounded down (a, b exact: one rounding, then 1 - 2^-51; a b dropped below a's 2^-800 is within it)
inline dq dq_sub_low(const dq &a, const dq &b) noexcept {
    const int64_t ka = a.v != 0 ? a.k : INT64_MIN / 2, kb = b.v != 0 ? b.k : INT64_MIN / 2, K = ka > kb ? ka : kb;
    const double d = a.v * detail::p2neg(ka - K) - b.v * detail::p2neg(kb - K);
    return d > 0 ? dq{d * (1 - 0x1p-51), K} : dq{0, 0};
}
// 1 / sqrt(a), a nonzero
inline dq dq_rsqrt(const dq &a) noexcept {
    const bool odd = a.k & 1;
    const double v = odd ? 2 * a.v : a.v;
    return dq{1 / std::sqrt(v), -((a.k - (odd ? 1 : 0)) / 2)};
}
// a < 2^dq_top(a) (a nonzero; one above the least such when the fudge crosses a power of 2)
inline int64_t dq_top(const dq &a) noexcept { return a.k + detail::dexp(a.v) + 1; }
// An upper bound as a mag: v (1 + 2^-48) cut to 30 bits plus one unit
inline mag dq_up(const dq &a) noexcept {
    if (!(a.v > 0)) return mag_zero();
    const uint64_t b = __builtin_bit_cast(uint64_t, a.v * (1 + 0x1p-48));
    uint64_t m = ((((b << 12) >> 12) | (uint64_t(1) << 52)) >> 23) + 1;   // (2^29, 2^30]
    int64_t e = a.k + int64_t((b >> 52) & 0x7ff) - 1023 + 1;
    const bool c = m == uint64_t(1) << mag_bits;
    m = c ? uint64_t(1) << (mag_bits - 1) : m;
    e += c;
    return detail::clamp(m, e);
}

}  // namespace sbn4::ball
