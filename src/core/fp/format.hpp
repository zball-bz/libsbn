// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp number format (contract 04 "fp"; docs/design/layout.md 4.2): limb-aligned numbers with an absolute error
// bound, and each operation's result size. Every tier uses these: the S kernels (core/fp/kernel.hpp) and the entries
// at any size (api/fp.hpp).
//
// A number x = (d, e, ns): n = ns & ~sign_bit limbs d[0..n), sign s = ns >> 63, value (-1)^s * sum d[i] * 2^(64 (e - n + i)).
// n = 0 is zero; otherwise d[n-1] != 0. The grid of x is g = e - n (its lowest limb has unit 2^(64 g)).
//
// Every operation promises |result - exact| < 2^leps for exact, normalized, nonzero inputs and nothing else (no
// rounding mode, no inexact flag); results may differ between paths, builds and versions within the bound. Output:
// z[0..n_z) normalized (n_z = 0: e = ns = 0); the operation may write z[0..need) as workspace. z must not overlap the
// inputs. The caller's MXCSR is the default (round to nearest, exceptions masked): sqrt and rsqrt seed in double
// precision (docs/proofs/fp-rsqrt.md section 8, fp-sqrt.md). Ranges (contract 04): |e| <= 2^55, n <= 2^55,
// |leps| <= 2^61; the ball layer keeps them, checked builds assert them.
#pragma once
#include "common/algo.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sbn4::fp {

using limb = uint64_t;
struct fx {
    const limb *d;
    int64_t e;
    uint64_t ns;
};
struct fxr {
    int64_t e;
    uint64_t ns;
};
// (contract 01 "结构布局": the assembly kernels and the C shims, e.g. bench/ndjson/fpcomp.h, read these fields at fixed
// offsets)
static_assert(sizeof(fx) == 24 && offsetof(fx, d) == 0 && offsetof(fx, e) == 8 && offsetof(fx, ns) == 16);
static_assert(sizeof(fxr) == 16 && offsetof(fxr, e) == 0 && offsetof(fxr, ns) == 8);
static_assert(std::is_trivially_copyable_v<fx> && std::is_trivially_copyable_v<fxr> && std::is_standard_layout_v<fx> &&
              std::is_standard_layout_v<fxr>);

inline constexpr uint64_t sign_bit = uint64_t(1) << 63;
inline constexpr int64_t max_length = int64_t(1) << 55, max_exponent = int64_t(1) << 55, max_leps = int64_t(1) << 61;
constexpr int64_t len(uint64_t ns) noexcept { return int64_t(ns & ~sign_bit); }

// add / sub output capacity in limbs: max(ea, eb) + 1 - max(min(ga, gb), L1), L1 = floor((leps - 1) / 64).
constexpr int64_t addsub_need(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t ga = a.e - len(a.ns), gb = b.e - len(b.ns), l1 = (leps - 1) >> 6;
    int64_t lo = ga < gb ? ga : gb;
    if (l1 > lo) lo = l1;
    const int64_t top = (a.e > b.e ? a.e : b.e) + 1;
    return top > lo ? top - lo : 0;
}
// add / sub exactness (contract 04, O(1)): the kernel drops the limbs below max(min(ga, gb), L) with L = floor((leps -
// 1 + sigma) / 64), sigma = 1 for opposite effective signs, else 0 (docs/proofs/fp-addsub.md); for either sign no limb
// is dropped, and the result is exact, when floor(leps / 64) <= min(ga, gb).
constexpr bool addsub_exact(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t ga = a.e - len(a.ns), gb = b.e - len(b.ns);
    return (leps >> 6) <= (ga < gb ? ga : gb);
}

// mul / sqr (docs/proofs/fp-mul.md). k = ea + eb - L2 (L2 = floor((leps - 2) / 64)) result limbs below the product's
// top; the S tier takes k <= core::fp::mul_max_limbs (contract 03; the M / L tiers beyond: api/fp.hpp).
//   m = min(na, nb) >= k: the top k limbs of each operand, their high product (core::mulhigh's bound): z = k limbs at
//     grid L2. Error < 2 units from the truncated operands (A' <= B^k - 1) + < 2 from the high product = < 4 units =
//     2^(64 L2 + 2) <= 2^leps.
//   m < k: the short operand exact, the long one truncated to its top min(M, k) limbs, their full product (m + min(M, k)
//     limbs); error < 1 unit of grid L2. Exact when M <= k.
//   The product's top limb may be zero (one limb at most): n - 1, e - 1, no shift.
struct mulshape {
    int64_t k, ka, kb;   // operand windows: the top ka / kb limbs
    bool full;
};
constexpr mulshape mul_shape(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t na = len(a.ns), nb = len(b.ns), k = a.e + b.e - ((leps - 2) >> 6);
    if (k <= 0) return {k, 0, 0, false};
    if (na >= k && nb >= k) return {k, k, k, false};
    return {k, na < k ? na : k, nb < k ? nb : k, true};
}
constexpr int64_t mul_need(const fx &a, const fx &b, int64_t leps) noexcept {
    const mulshape s = mul_shape(a, b, leps);
    return s.k <= 0 ? 0 : s.full ? s.ka + s.kb : s.k;
}
// mul / sqr exactness (contract 04, O(1)): the full shape (min(na, nb) < k: na = nb = k is the high product's) with
// both windows the whole operands (max(na, nb) <= k).
constexpr bool mul_exact(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t na = len(a.ns), nb = len(b.ns), k = a.e + b.e - ((leps - 2) >> 6);
    return k >= (na > nb ? na : nb) && k > (na < nb ? na : nb);
}

// div / inv (docs/proofs/fp-div.md, docs/proofs/fp-inv.md). e_top = ea - eb + 1 (|a / b| < B^e_top), for inv e_top = 1 - eb
// (1 / |b| <= B^e_top); k = e_top - L2 quotient limbs at grid L2 (L2 = floor((leps - 2) / 64)); z = k limbs, the top one
// may be zero (stripped); inv's short route answers b = B^(eb-1) (1 + t), t < 2 B^-k, with z = 1 at e_top + 1. Error < 4
// units of grid L2 <= 2^leps. k <= 0: zero. The S tier takes k <= core::fp::div_max_limbs (contract 03).
constexpr int64_t div_need(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t k = a.e - b.e + 1 - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t inv_need(const fx &b, int64_t leps) noexcept {
    const int64_t k = 1 - b.e - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}

// sqrt / rsqrt (docs/proofs/fp-sqrt.md, fp-rsqrt.md), x > 0: e_top = ceil(e / 2) (sqrt x < B^e_top), resp. floor((2 - e) /
// 2) (1 / sqrt x <= B^e_top, equal only for x = B^(e-1) with e odd); k = e_top - L2 result limbs at grid L2, the top one
// nonzero; error < 4 units of grid L2 <= 2^leps. k <= 0: zero. The S tier takes k <= core::fp::root_max_limbs (contract 03).
constexpr int64_t sqrt_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = ((x.e + 1) >> 1) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t rsqrt_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = ((2 - x.e) >> 1) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}

// cbrt (docs/proofs/fp-cbrt.md), x of either sign: e_top = ceil(e / 3) (cbrt |x| < B^e_top, at least B^(e_top - 1));
// k = e_top - L2 result limbs at grid L2, the top one nonzero; error < 4 units of grid L2 <= 2^leps. k <= 0: zero.
// The S tier takes k <= core::fp::cbrt_max_limbs (contract 03).
constexpr int64_t cbrt_need(const fx &x, int64_t leps) noexcept {
    const int64_t et = x.e + 2 >= 0 ? (x.e + 2) / 3 : -((-(x.e + 2) + 2) / 3);   // floor((e + 2) / 3) = ceil(e / 3)
    const int64_t k = et - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// x^(1/n), n >= 1 (docs/proofs/fp-pow.md section 1; n even: x >= 0): |x| in [B^(x.e - 1), B^x.e), so its root is below
// B^ceil(x.e / n) and that is the limb exponent exactly for x.e > 0, at most one above it otherwise (the result's top limb
// then zero, stripped); x = 0: -2^60 (k <= 0, the result zero). k = e_top - L2 result limbs at grid L2.
constexpr int64_t root_top(const fx &x, uint64_t n) noexcept {
    if (!len(x.ns)) return -(int64_t(1) << 60);
    if (x.e > 0) return 1 + int64_t(uint64_t(x.e - 1) / n);
    return -int64_t(uint64_t(-x.e) / n);
}
constexpr int64_t root_need(const fx &x, uint64_t n, int64_t leps) noexcept {
    const int64_t k = root_top(x, n) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}

// exp / expm1 (docs/proofs/fp-exp.md section 1.1). e_top >= the limb exponent of the result (|f(x)| < B^e_top), O(1)
// from x's top limb in binary64 with margins: at most one above the exact one (the result's top limb then zero,
// stripped); k = e_top - L2 result limbs at grid L2 (L2 = floor((leps - 2) / 64)); error < 4 units of grid L2 <= 2^leps.
// k <= 0: zero. x >= B: exp's e_top is a huge positive value (beyond the format; the S tier's k bound rejects it).
// The S tier takes exp_need <= core::fp::exp_max_limbs (expm1: core::fp::expm1_s_tier, its need within it as well and,
// where it runs exp on its grid, exp's).
constexpr int64_t exp_top(const fx &x) noexcept {
    const bool neg = x.ns & sign_bit;
    if (x.e >= 2) return neg ? -(int64_t(1) << 60) : int64_t(1) << 60;
    if (x.e <= 0) return neg ? 0 : 1;   // |x| < 1: exp(x) in (1/e, e)
    constexpr double c = 1.0 / (64.0 * 0.6931471805599453);   // 1 / (64 log 2)
    const double t = double(x.d[len(x.ns) - 1]);                // x.e = 1: |x| in [t, t + 1)
    if (!neg) return int64_t((t + 2.0) * c * (1.0 + 0x1p-40)) + 1;
    const double v = t * c * (1.0 - 0x1p-40);   // exp(x) <= exp(-t): e_top = floor(-v) + 1 = 1 - ceil(v)
    const int64_t f = int64_t(v);
    return 1 - (double(f) < v ? f + 1 : f);
}
constexpr int64_t exp_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = exp_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// expm1: |x| >= 1: exp's (x > 0) or 0 (x < 0: |expm1(x)| < 1); |x| < 1: |expm1(x)| < 1.72 |x|, so x.e, or x.e + 1 when
// x's top limb is at least 2^63 and x > 0.
constexpr int64_t expm1_top(const fx &x) noexcept {
    const bool neg = x.ns & sign_bit;
    if (x.e >= 1) return neg ? 0 : exp_top(x);
    return x.e + (!neg && (x.d[len(x.ns) - 1] >> 63) ? 1 : 0);
}
constexpr int64_t expm1_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = expm1_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// expm1's tiny arguments (docs/proofs/fp-exp.md section 5): |x| < 2^-z with 4 z >= -64 L2 + 8, where x + x^2 / 2 +
// x^3 / 6 is within 2^(64 L2 - 8) (the kernel takes them without exp)
constexpr bool expm1_tiny(const fx &x, int64_t leps) noexcept {
    if (x.e > 0) return false;
    const int64_t z = -64 * x.e + int64_t(__builtin_clzll(x.d[len(x.ns) - 1]));
    return 4 * z >= -64 * ((leps - 2) >> 6) + 8;
}

// log, x > 0, and log1p, x > -1 (docs/proofs/fp-log.md section 1). e_top >= the limb exponent of the result (|f(x)| <
// B^e_top), at most one above the exact one (the result's top limb then zero, stripped); log x = 0 (x = 1): -2^60 (k <=
// 0, the result zero). log: |log x| >= 1 outside [1/e, B) up to one limb, else from the closeness of x to 1: x = 1 + f
// with j zero limbs under the units limb, f < B^-j, log x < f: -j; x = 1 - g below 1 with j all-ones limbs on top,
// g <= B^-j, |log x| < 2 g: 0 for j = 0, 1 - j above (O(j) limbs read). log1p: x >= 1: 1; |x| < 1: |x| e_top's of x for
// x >= 0 (log(1 + x) <= x), x.e + 1 for x < 0 from |x| >= 1/2 on (|log(1 + x)| < 2 |x| below). k = e_top - L2 result
// limbs on grid L2 (L2 = floor((leps - 2) / 64)); error < 4 units of grid L2 <= 2^leps. k <= 0: zero.
constexpr bool log_domain(const fx &x) noexcept { return !(x.ns & sign_bit); }
constexpr bool log1p_domain(const fx &x) noexcept { return !(x.ns & sign_bit) || x.e <= 0; }
constexpr int64_t log_top(const fx &x) noexcept {
    const int64_t n = len(x.ns);
    const limb t = x.d[n - 1];
    if (x.e >= 2 || x.e <= -1) return 1;   // x >= B or x < 1 / B: |log x| > 44
    if (x.e == 1) {                        // x in [1, B)
        if (t >= 2) return 1;
        int64_t i = n - 2;
        while (i >= 0 && !x.d[i]) --i;
        if (i < 0) return -(int64_t(1) << 60);   // x = 1
        return -(n - 2 - i);                     // f >= B^-(j + 1), j = n - 2 - i zero limbs
    }
    if (t < 0x5f00000000000000ull) return 1;   // x < 0.371: |log x| > 0.99
    int64_t j = 0;
    while (j < n && x.d[n - 1 - j] == ~limb(0)) ++j;
    return j == 0 ? 0 : 1 - j;
}
constexpr int64_t log_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = log_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t log1p_top(const fx &x) noexcept {
    if (x.e >= 1) return 1;   // (x >= 1: log(1 + x) >= log 2)
    return x.e + ((x.ns & sign_bit) && (x.d[len(x.ns) - 1] >> 63) ? 1 : 0);
}
constexpr int64_t log1p_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = log1p_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// log1p's tiny arguments (docs/proofs/fp-log.md section 6): |x| < 2^-z with 4 z >= -64 L2 + 8, where x - x^2 / 2 +
// x^3 / 3 is within 2^(64 L2 - 9) (the kernel takes them without the reduction)
constexpr bool log1p_tiny(const fx &x, int64_t leps) noexcept { return expm1_tiny(x, leps); }

// sin, cos, atan (docs/proofs/fp-trig.md section 1). e_top >= the limb exponent of the result (|f(x)| < B^e_top): sin
// x.e for |x| < 1 (|sin x| <= |x|), else 0 (|sin x| < 1 for x != 0); cos 0 (|cos x| < 1 for x != 0); atan x.e for |x| <
// 1 (|atan x| <= |x|), else 1 (|atan x| < pi / 2). k = e_top - L2 result limbs on grid L2 = floor((leps - 2) / 64), the
// top ones possibly zero (stripped); error < 4 units of grid L2 <= 2^leps. k <= 0: zero.
constexpr int64_t sin_top(const fx &x) noexcept { return x.e <= 0 ? x.e : 0; }
constexpr int64_t cos_top(const fx &) noexcept { return 0; }
constexpr int64_t atan_top(const fx &x) noexcept { return x.e <= 0 ? x.e : 1; }
constexpr int64_t sin_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = sin_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t cos_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = cos_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t atan_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = atan_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// asin |x| <= pi / 2 |x| for |x| <= 1: x.e, + 1 when pi / 2 times x's top limb may reach B (|x| = 1: 1); acos 1 (in [0,
// pi]); atan2(y, x): x > 0: min(1, y.e - x.e + 1) (|atan2| <= |y / x|), else 1 (|atan2| <= pi); y zero, x > 0: zero.
// Zero operands of atan2: len 0 (not both).
constexpr int64_t asin_top(const fx &x) noexcept {
    if (x.e > 0) return 1;
    return x.e + (double(x.d[len(x.ns) - 1]) * 1.5707963267948966 * (1 + 0x1p-40) >= 0x1p64 ? 1 : 0);
}
constexpr int64_t acos_top(const fx &) noexcept { return 1; }
constexpr int64_t atan2_top(const fx &y, const fx &x) noexcept {
    if (!len(y.ns)) return len(x.ns) && (x.ns & sign_bit) ? 1 : -(int64_t(1) << 60);
    if (!len(x.ns) || (x.ns & sign_bit)) return 1;
    const int64_t t = y.e - x.e + 1;
    return t < 1 ? t : 1;
}
constexpr int64_t asin_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = asin_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t acos_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = acos_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t atan2_need(const fx &y, const fx &x, int64_t leps) noexcept {
    const int64_t k = atan2_top(y, x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr bool asin_domain(const fx &x) noexcept {   // |x| <= 1
    if (x.e < 1) return true;
    if (x.e > 1 || x.d[len(x.ns) - 1] != 1) return false;
    for (int64_t i = 0; i + 1 < int64_t(len(x.ns)); ++i)
        if (x.d[i]) return false;
    return true;
}
// sinh, cosh, tanh, asinh, acosh, atanh (docs/proofs/fp-hyp.md section 1). e_top >= the limb exponent of the result
// (|f(x)| < B^e_top), at most one above the exact one: sinh |x| < 1: x.e, + 1 when sinh(1) |x| may reach B^x.e (sinh s <=
// s sinh 1 on s < 1), else exp_top(|x|) (sinh s < e^s); cosh |x| < 1: 1 (cosh in [1, 1.55)), else exp_top(|x|); tanh x.e
// for |x| < 1 (|tanh x| <= |x|), else 0 (|tanh x| < 1); asinh x.e for |x| < 1 (asinh s <= s), else 1 (asinh s <= log(3 s)
// < B over the format); acosh (x >= 1) 1 from x >= 2 (acosh x <= log(2 x) < B), else x = 1 + t with j zero limbs under
// the units, t < B^-j, acosh <= sqrt(2 t) < sqrt 2 B^(-j / 2): 1 - ceil(j / 2), x = 1: -2^60 (zero); atanh (|x| < 1)
// x.e for x.e < 0 (+ 1 at the top limb's edge: atanh s <= s (1 + s^2)), x.e = 0: 1 from |x| >= 1/2, else 0 (atanh 1/2 <
// 0.55). k = e_top - L2 result limbs on grid L2 = floor((leps - 2) / 64); error < 4 units of grid L2 <= 2^leps. k <= 0:
// zero. Domains: acosh x >= 1, atanh |x| < 1 (else unsupported, subject::domain).
constexpr int64_t sinh_top(const fx &x) noexcept {
    if (x.e >= 1) return exp_top(fx{x.d, x.e, x.ns & ~sign_bit});
    return x.e + (double(x.d[len(x.ns) - 1]) * 1.1752011936438014 * (1 + 0x1p-40) >= 0x1p64 ? 1 : 0);
}
constexpr int64_t cosh_top(const fx &x) noexcept { return x.e >= 1 ? exp_top(fx{x.d, x.e, x.ns & ~sign_bit}) : 1; }
constexpr int64_t tanh_top(const fx &x) noexcept { return x.e <= 0 ? x.e : 0; }
constexpr int64_t asinh_top(const fx &x) noexcept { return x.e <= 0 ? x.e : 1; }
constexpr bool acosh_domain(const fx &x) noexcept { return !(x.ns & sign_bit) && x.e >= 1; }   // (x >= 1: x.e >= 1, x nonzero)
constexpr int64_t acosh_top(const fx &x) noexcept {
    const int64_t n = len(x.ns);
    if (x.e >= 2 || x.d[n - 1] >= 2) return 1;
    int64_t i = n - 2;
    while (i >= 0 && !x.d[i]) --i;
    if (i < 0) return -(int64_t(1) << 60);   // x = 1
    const int64_t j = n - 2 - i;             // t >= B^-(j + 1)
    return 1 - (j + 1) / 2;
}
constexpr bool atanh_domain(const fx &x) noexcept { return x.e <= 0; }   // |x| < 1
constexpr int64_t atanh_top(const fx &x) noexcept {
    const limb t = x.d[len(x.ns) - 1];
    if (x.e == 0) return t >> 63 ? 1 : 0;
    return x.e + (double(t) * (1 + 0x1p-40) >= 0x1p64 ? 1 : 0);
}
constexpr int64_t sinh_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = sinh_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t cosh_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = cosh_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t tanh_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = tanh_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t asinh_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = asinh_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t acosh_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = acosh_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t atanh_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = atanh_top(x) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}

// pow |x|^y (x, y nonzero; docs/proofs/fp-pow.md section 7): e_top from w = y log2 |x| bounded in binary64 with every
// rounding covered: |x|^y = 2^w < B^(floor(w_hi / 64) + 1). |y| and |log2 |x|| as [lo, hi] 2^e (an int64 exponent: no
// overflow or underflow of either); log2 |x| from x - 1 read off the limbs where x is in [1/2, 2) (relative precision
// there, O(j) limbs read for j zero or all-ones limbs), from its exponent and top bits elsewhere. The bounds are within
// a relative 2^-40 of w: e_top at most one or two limbs above the exact one while |w| < 2^46, more beyond. pow_over
// (|x|^y beyond the format's B^(2^55)): the need is beyond every plan's (size_limit); |x|^y below B^(-2^55): -2^60.
inline constexpr int64_t pow_over = int64_t(1) << 61;
namespace pow_detail {
struct mag {   // [lo, hi] 2^e, 0 < lo <= hi (zero: lo = hi = 0)
    double lo, hi;
    int64_t e;
};
// v's magnitude from its top 64 bits (the next limb and whether any below is nonzero): T 2^s <= |v| < (T + 2) 2^s
inline mag of_top(const limb *d, int64_t n, int64_t e) noexcept {
    const limb t = d[n - 1], t2 = n >= 2 ? d[n - 2] : 0;
    const int b = 64 - __builtin_clzll(t);
    const limb T = b == 64 ? t : (t << (64 - b)) | (t2 >> b);
    const double tl = double(T >> 11) * 0x1p11, th = double((T >> 11) + 1) * 0x1p11 + 2;   // (T's double, below / above)
    return mag{tl * 0x1p-63, th * 0x1p-63 * (1 + 0x1p-52), 64 * (e - 1) + b - 64 + 63};
}
// |log(1 + d)| for |d| = [dl, dh] 2^de (d > 0: x above 1; d < 0: below), in [lo, hi] 2^e
inline mag log1p_mag(double dl, double dh, int64_t de, bool neg) noexcept {
    // |d| < 2^-20: f = |log(1 + d)| / |d| in [1 - |d| / 2, 1 - |d| / 2 + |d|^2 / 3] for d > 0 and in [1 + |d| / 2, 1 +
    // |d| / 2 + |d|^2] for d < 0 (the series' remainders, |d| <= 2^-20), at |d| in [ul, uh]; else log1p in binary64
    const int64_t dc = sbn4::algo::max<int64_t>(-1100, sbn4::algo::min<int64_t>(de, 10));
    const double uh = std::ldexp(dh, int(dc)), ul = std::ldexp(dl, int(dc));   // (0 where they underflow: f = 1 then)
    if (de < -20 || uh < 0x1p-20) {
        const double fl = neg ? 1 + ul / 2 : 1 - uh / 2, fh = neg ? 1 + uh / 2 + uh * uh : 1 - ul / 2 + uh * uh / 3;
        return mag{dl * fl * (1 - 0x1p-50), dh * fh * (1 + 0x1p-50), de};
    }
    const double vl = std::ldexp(dl, int(de)), vh = std::ldexp(dh, int(de));
    const double a = neg ? -std::log1p(-vl) : std::log1p(vl), b = neg ? -std::log1p(-vh) : std::log1p(vh);
    return mag{sbn4::algo::min(a, b) * (1 - 0x1p-48), sbn4::algo::max(a, b) * (1 + 0x1p-48), 0};
}
}  // namespace pow_detail
inline int64_t pow_top(const fx &x, const fx &y) noexcept {
    using namespace pow_detail;
    constexpr double inv_ln2 = 1.4426950408889634;
    const int64_t n = len(x.ns);
    const limb t = x.d[n - 1];
    mag a{};          // |log2 |x||
    bool aneg = false;
    if (x.e == 1 && t == 1) {   // x in [1, 2): d = x - 1 from the fraction limbs
        int64_t j = n - 2;
        while (j >= 0 && !x.d[j]) --j;
        if (j < 0) return 1;   // (x = 1: x^y = 1)
        const mag d = of_top(x.d, j + 1, j + 1 - (n - 1));
        const mag l = log1p_mag(d.lo, d.hi, d.e, false);
        a = mag{l.lo * inv_ln2 * (1 - 0x1p-52), l.hi * inv_ln2 * (1 + 0x1p-52), l.e};
    } else if (x.e == 0 && (t >> 63)) {   // x in [1/2, 1): g = 1 - x from the complement (its last unit added: + 2 above)
        int64_t j = n - 1;
        while (j >= 0 && x.d[j] == ~limb(0)) --j;
        mag g;
        if (j < 0) {   // (g = B^-n)
            g = mag{1, 1, -64 * n};
        } else {
            limb c[2] = {j >= 1 ? ~x.d[j - 1] : 0, ~x.d[j]};
            g = of_top(c, 2, j + 1 - n);   // (the complement's two limbs at x's limbs j, j - 1)
            g.hi += 0x1p-60;               // (the unit at B^-n and the limbs below the two)
        }
        const mag l = log1p_mag(g.lo, g.hi, g.e, true);
        a = mag{l.lo * inv_ln2 * (1 - 0x1p-52), l.hi * inv_ln2 * (1 + 0x1p-52), l.e};
        aneg = true;
    } else {   // |log2 |x|| >= 1: E + log2 m, m in [1, 2) from the top 64 bits
        const int b = 64 - __builtin_clzll(t);
        const int64_t E = 64 * (x.e - 1) + b - 1;
        const mag m = of_top(x.d, n, 0);   // (|x| / 2^E = m in [m.lo, m.hi]: the top bits from 2^0 down)
        const double l2lo = std::log2(m.lo) * (1 - 0x1p-48) - 0x1p-60, l2hi = std::log2(m.hi) * (1 + 0x1p-48) + 0x1p-60;
        const double El = double(E) * (E >= 0 ? 1 - 0x1p-52 : 1 + 0x1p-52), Eh = double(E) * (E >= 0 ? 1 + 0x1p-52 : 1 - 0x1p-52);
        const double lo = El + sbn4::algo::max(0.0, l2lo), hi = Eh + l2hi;   // log2 |x| in [lo, hi]
        aneg = hi < 0;
        a = aneg ? mag{-hi, -lo, 0} : mag{lo, hi, 0};
    }
    const mag ym = of_top(y.d, len(y.ns), y.e);
    const bool wneg = aneg != bool(y.ns & sign_bit);
    // |w| in [lo, hi] 2^ew
    const double wl = a.lo * ym.lo * (1 - 0x1p-52), wh = a.hi * ym.hi * (1 + 0x1p-52);
    const int64_t ew = a.e + ym.e;
    if (ew + std::ilogb(wh) < -60) return 1;   // (|w| < 2^-59: |x|^y in (1/2, 2))
    if (ew + std::ilogb(wl) > 62) return wneg ? -(int64_t(1) << 60) : pow_over;
    const double up = wneg ? -std::ldexp(wl, int(ew)) : std::ldexp(wh, int(ew));   // w <= up
    const double f = std::floor(up / 64);
    if (f >= double(max_exponent)) return pow_over;
    if (f < -double(max_exponent)) return -(int64_t(1) << 60);
    return int64_t(f) + 1;
}
inline int64_t pow_need(const fx &x, const fx &y, int64_t leps) noexcept {
    const int64_t top = pow_top(x, y);
    if (top >= pow_over) return pow_over;
    const int64_t k = top - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// y an integer (its grid at or above the units), and odd
constexpr bool pow_y_integer(const fx &y) noexcept { return y.e - len(y.ns) >= 0; }
constexpr bool pow_y_odd(const fx &y) noexcept { return y.e == len(y.ns) && (y.d[0] & 1); }
// sin's, atan's, tan's and asin's tiny arguments: |x| < 2^-z with 5 z >= -64 L2 + 8, where x -+ x^3 / 6 (resp. / 3) is within
// 2^(64 L2 - 8) (the kernels take them without the reduction; their working limbs stay within 5 k / 4 + 2 above them)
constexpr bool trig_tiny(const fx &x, int64_t leps) noexcept {
    if (x.e > 0) return false;
    const int64_t z = -64 * x.e + int64_t(__builtin_clzll(x.d[len(x.ns) - 1]));
    return 5 * z >= -64 * ((leps - 2) >> 6) + 8;
}

namespace detail {
// An input of every operation: normalized, nonzero, within contract 04's ranges.
constexpr bool valid(const fx &x) noexcept {
    const int64_t n = len(x.ns);
    return n >= 1 && n <= max_length && x.d[n - 1] != 0 && x.e <= max_exponent && x.e >= -max_exponent;
}
// z[0 .. need) and x's limbs do not overlap.
inline bool disjoint(const limb *z, int64_t need, const fx &x) noexcept {
    return z + need <= x.d || x.d + len(x.ns) <= z;
}
}  // namespace detail

}  // namespace sbn4::fp
