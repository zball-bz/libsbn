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
#include <cstddef>
#include <cstdint>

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
