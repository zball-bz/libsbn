// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp kernels (contract 04 "fp", contract 03's S tier; ported from libsbn v3-u52 src/fp/kernel.hpp,
// docs/design/fp-port.md): limb-aligned numbers with an absolute error bound.
//
// A number x = (d, e, ns): n = ns & ~sign_bit limbs d[0..n), sign s = ns >> 63, value (-1)^s * sum d[i] * 2^(64 (e - n + i)).
// n = 0 is zero; otherwise d[n-1] != 0. The grid of x is g = e - n (its lowest limb has unit 2^(64 g)).
//
// Every kernel promises |result - exact| < 2^leps for exact, normalized, nonzero inputs and nothing else (no rounding
// mode, no inexact flag); results may differ between paths, builds and versions within the bound. Output: z[0..n_z)
// normalized (n_z = 0: e = ns = 0); the kernel may write z[0..need) as workspace. z must not overlap the inputs. The
// caller's MXCSR is the default (round to nearest, exceptions masked): sqrt and rsqrt seed in double precision
// (docs/proofs/fp-rsqrt.md section 8, fp-sqrt.md). Ranges
// (contract 04): |e| <= 2^55, n <= 2^55, |leps| <= 2^61; the ball layer keeps them, checked builds assert them. The
// entries' bounds as data: spec/entries.json (fp_add, fp_sub, ...).
#pragma once
#include "common/check.hpp"
#include "core/u52.hpp"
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
// top; the S tier takes k <= mul_max_limbs (contract 03; the ball layer goes to the M / L tiers beyond).
//   m = min(na, nb) >= k: the top k limbs of each operand, their high product (core::mulhigh's bound): z = k limbs at
//     grid L2. Error < 2 units from the truncated operands (A' <= B^k - 1) + < 2 from the high product = < 4 units =
//     2^(64 L2 + 2) <= 2^leps.
//   m < k: the short operand exact, the long one truncated to its top min(M, k) limbs, their full product (m + min(M, k)
//     limbs); error < 1 unit of grid L2. Exact when M <= k.
//   The product's top limb may be zero (one limb at most): n - 1, e - 1, no shift.
inline constexpr int64_t mul_max_limbs = 512;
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
// The machine stack of mul / sqr at k (spec/entries.json fp_mul's const plus this): the u52 high product's
// reservation (40k + 256 bytes) or the full product's u52 scratch, whichever is larger.
constexpr size_t mul_stack_bytes(int64_t k) noexcept {
    if (k <= 0) return 0;
    const size_t high = size_t(40 * k + 256), full = core::u52_scratch_bytes(size_t(k), size_t(k));
    return high > full ? high : full;
}

// div / inv (docs/proofs/fp-div.md, docs/proofs/fp-inv.md). e_top = ea - eb + 1 (|a / b| < B^e_top), for inv e_top = 1 - eb
// (1 / |b| <= B^e_top); k = e_top - L2 quotient limbs at grid L2 (L2 = floor((leps - 2) / 64)); z = k limbs, the top one
// may be zero (stripped); inv's short route answers b = B^(eb-1) (1 + t), t < 2 B^-k, with z = 1 at e_top + 1. Error < 4
// units of grid L2 <= 2^leps. k <= 0: zero. The S tier takes k <= div_max_limbs (contract 03).
inline constexpr int64_t div_max_limbs = 512;
constexpr int64_t div_need(const fx &a, const fx &b, int64_t leps) noexcept {
    const int64_t k = a.e - b.e + 1 - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
constexpr int64_t inv_need(const fx &b, int64_t leps) noexcept {
    const int64_t k = 1 - b.e - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// The machine stack of div / inv at k (spec/entries.json fp_div / fp_inv: the entry's const plus this). Every frame is
// fixed (docs/proofs/fp-div.md, fp-inv.md: the deepest call chains); the gate measures 1,616 B (div k <= 21), 86,464 B
// (div k >= 22: div_km's frame and the reciprocal chain's), 1,232 B (inv k <= 16), 40,064 B (inv k >= 17 on the IFMA side).
constexpr size_t div_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : k <= 21 ? 1536 : 87040; }
constexpr size_t inv_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : k <= 16 ? 1280 : 40960; }

// sqrt / rsqrt (docs/proofs/fp-sqrt.md, fp-rsqrt.md), x > 0: e_top = ceil(e / 2) (sqrt x < B^e_top), resp. floor((2 - e) /
// 2) (1 / sqrt x <= B^e_top, equal only for x = B^(e-1) with e odd); k = e_top - L2 result limbs at grid L2, the top one
// nonzero; error < 4 units of grid L2 <= 2^leps. k <= 0: zero. The S tier takes k <= root_max_limbs (contract 03).
inline constexpr int64_t root_max_limbs = 512;
constexpr int64_t sqrt_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = ((x.e + 1) >> 1) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// The machine stack of sqrt at k (spec/entries.json fp_sqrt: the entry's const plus this; docs/proofs/fp-sqrt.md), measured
// with the schoolbook root's cold fix-up taken: 16 k + 953 B (k 3..54); k 55..62 Karp-Markstein's own 2,880 B plus its
// rsqrt(h), h <= 33, at that rsqrt's declared bound (23,552 B with its cold exact pass; the gate's inputs measure 25,408 B
// in all); 19,193 B (k 63..512: the block root's 86-block buffers and its k = 16 seed).
constexpr size_t sqrt_stack_bytes(int64_t k) noexcept {
    return k <= 0 ? 0 : k <= 54 ? 2048 : k <= 62 ? 26624 : 19456;
}
constexpr int64_t rsqrt_need(const fx &x, int64_t leps) noexcept {
    const int64_t k = ((2 - x.e) >> 1) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
// The machine stack of rsqrt at k (spec/entries.json fp_rsqrt: the entry's const plus this; docs/proofs/fp-rsqrt.md): 2,088 B
// (k <= 10), 23,264 B (k 11..90, with the engine's cold exact pass; 22,528 B without it, the gate's inputs), up to 67,656 B
// (k 91..512: the Karatsuba band's frame grows with k), measured with every cold path of the engine forced.
constexpr size_t rsqrt_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : k <= 10 ? 2048 : k <= 90 ? 23296 : 67840; }

}  // namespace sbn4::fp

extern "C" {
sbn4::fp::fxr sbn4_fp_add(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sub(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_mul(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sqr(sbn4::fp::limb *z, const sbn4::fp::fx *a, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_div(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_inv(sbn4::fp::limb *z, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_rsqrt(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sqrt(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
}

namespace sbn4::fp {

namespace detail {
// An input of every kernel: normalized, nonzero, within contract 04's ranges.
constexpr bool valid(const fx &x) noexcept {
    const int64_t n = len(x.ns);
    return n >= 1 && n <= max_length && x.d[n - 1] != 0 && x.e <= max_exponent && x.e >= -max_exponent;
}
// z[0 .. need) and x's limbs do not overlap.
inline bool disjoint(const limb *z, int64_t need, const fx &x) noexcept {
    return z + need <= x.d || x.d + len(x.ns) <= z;
}
}  // namespace detail

// z = a + b, z = a - b within 2^leps (x86_64/addsub.S); z has room for addsub_need(a, b, leps) limbs.
inline fxr add(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp add: inputs and leps");
    SBN4_REQUIRE(detail::disjoint(z, addsub_need(a, b, leps), a) && detail::disjoint(z, addsub_need(a, b, leps), b),
                 "fp add: z disjoint from the inputs");
    return sbn4_fp_add(z, &a, &b, leps);
}
inline fxr sub(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp sub: inputs and leps");
    SBN4_REQUIRE(detail::disjoint(z, addsub_need(a, b, leps), a) && detail::disjoint(z, addsub_need(a, b, leps), b),
                 "fp sub: z disjoint from the inputs");
    return sbn4_fp_sub(z, &a, &b, leps);
}

// z = a * b, z = a^2 within 2^leps (x86_64/mul.S); z has room for mul_need limbs; k <= mul_max_limbs.
inline fxr mul(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp mul: inputs and leps");
    SBN4_REQUIRE(mul_shape(a, b, leps).k <= mul_max_limbs, "fp mul: k <= 512 (the S tier)");
    SBN4_REQUIRE(detail::disjoint(z, mul_need(a, b, leps), a) && detail::disjoint(z, mul_need(a, b, leps), b),
                 "fp mul: z disjoint from the inputs");
    return sbn4_fp_mul(z, &a, &b, leps);
}
inline fxr sqr(limb *z, const fx &a, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && leps <= max_leps && leps >= -max_leps, "fp sqr: input and leps");
    SBN4_REQUIRE(mul_shape(a, a, leps).k <= mul_max_limbs, "fp sqr: k <= 512 (the S tier)");
    SBN4_REQUIRE(detail::disjoint(z, mul_need(a, a, leps), a), "fp sqr: z disjoint from the input");
    return sbn4_fp_sqr(z, &a, leps);
}

// z = a / b, z = 1 / b within 2^leps (x86_64/div.S, x86_64/inv.S); z has room for div_need / inv_need limbs; k <= 512.
inline fxr div(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp div: inputs and leps");
    SBN4_REQUIRE(div_need(a, b, leps) <= div_max_limbs, "fp div: k <= 512 (the S tier)");
    SBN4_REQUIRE(detail::disjoint(z, div_need(a, b, leps), a) && detail::disjoint(z, div_need(a, b, leps), b),
                 "fp div: z disjoint from the inputs");
    return sbn4_fp_div(z, &a, &b, leps);
}
inline fxr inv(limb *z, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp inv: input and leps");
    SBN4_REQUIRE(inv_need(b, leps) <= div_max_limbs, "fp inv: k <= 512 (the S tier)");
    SBN4_REQUIRE(detail::disjoint(z, inv_need(b, leps), b), "fp inv: z disjoint from the input");
    return sbn4_fp_inv(z, &b, leps);
}

// z = sqrt(x) within 2^leps, x > 0 (x86_64/sqrt.S); z has room for sqrt_need limbs; k <= 512.
inline fxr sqrt(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(x) && !(x.ns & sign_bit) && leps <= max_leps && leps >= -max_leps, "fp sqrt: x > 0 and leps");
    SBN4_REQUIRE(sqrt_need(x, leps) <= root_max_limbs, "fp sqrt: k <= 512 (the S tier)");
    SBN4_REQUIRE(detail::disjoint(z, sqrt_need(x, leps), x), "fp sqrt: z disjoint from the input");
    return sbn4_fp_sqrt(z, &x, leps);
}
// z = 1 / sqrt(x) within 2^leps, x > 0 (x86_64/rsqrt.S); z has room for rsqrt_need limbs; k <= 512.
inline fxr rsqrt(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(detail::valid(x) && !(x.ns & sign_bit) && leps <= max_leps && leps >= -max_leps, "fp rsqrt: x > 0 and leps");
    SBN4_REQUIRE(rsqrt_need(x, leps) <= root_max_limbs, "fp rsqrt: k <= 512 (the S tier)");
    SBN4_REQUIRE(detail::disjoint(z, rsqrt_need(x, leps), x), "fp rsqrt: z disjoint from the input");
    return sbn4_fp_rsqrt(z, &x, leps);
}

}  // namespace sbn4::fp
