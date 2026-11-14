// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp S kernels (contract 03's S tier, k <= 512; contract 04 "fp"; ported from libsbn v3-u52 src/fp/kernel.hpp,
// docs/design/fp-port.md), namespace sbn4::core::fp: no exec, the machine stack only, never fail. The format and the
// result sizes: core/fp/format.hpp. The entries at any size: api/fp.hpp (sbn4::fp::mul (exec, ...) and the rest); the
// library's methods above the S tier: plan/fp/.
//
// Each operation's paths by k (the result's limbs; docs/design/layout.md 4.2):
//   add / sub   avx512/addsub.S                                   every k
//   mul / sqr   x86_64/gen/mul.S (+ mul_glue.cpp)                 register columns and rows, then the u52 products
//   inv         avx512/gen/inv_entry.S                            k <= 17 (scalar Newton; k <= 3 the division's reciprocal)
//               avx512/inv_ifma.cpp + gen/inv_chain.S, gen/ifma_kit.S   k 18..512 (IFMA Newton levels)
//   div         avx512/gen/div_entry.S                            k <= 21 (scalar division)
//               avx512/div_km.cpp                                 k 22..512 (Karp-Markstein on inv's IFMA levels)
//   sqrt        avx512/gen/sqrt_entry.S (+ x86_64/sqrt_fix.cpp)   k <= 54 (schoolbook)
//               sqrt_km.cpp                                       k 55..62 (Karp-Markstein on rsqrt)
//               avx512/sqrt_block.cpp (+ x86_64/recip_u1024.s)    k 63..512 (the IFMA block root)
//   rsqrt       avx512/rsqrt_entry.S                              k <= 6 and the seeds
//               avx512/gen/rsqrt_mid.S                            k 7..10
//               avx512/rsqrt_ifma.S + gen/rsqrt_chain.S           k 11..512 (IFMA Newton levels)
// Open (layout.md 4.2): recip_u1024 is a second reciprocal at this tier (the block root's 16 limbs).
// The entries' bounds as data: spec/entries.json (fp_add, fp_sub, ...).
#pragma once
#include "common/check.hpp"
#include "core/fp/format.hpp"
#include "core/u52/u52.hpp"
#include <cstddef>
#include <cstdint>

extern "C" {
sbn4::fp::fxr sbn4_fp_add(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sub(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_mul(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sqr(sbn4::fp::limb *z, const sbn4::fp::fx *a, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_div(sbn4::fp::limb *z, const sbn4::fp::fx *a, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_inv(sbn4::fp::limb *z, const sbn4::fp::fx *b, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_rsqrt(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sqrt(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_cbrt(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_exp(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_expm1(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_log(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_log1p(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_sin(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_cos(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_atan(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_tan(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_asin(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_acos(sbn4::fp::limb *z, const sbn4::fp::fx *x, int64_t leps) noexcept;
sbn4::fp::fxr sbn4_fp_atan2(sbn4::fp::limb *z, const sbn4::fp::fx *y, const sbn4::fp::fx *x, int64_t leps) noexcept;
// tan's e_top (|tan x| < B^e_top, at most one above) and its reduced argument's zero limbs lz (x's distance to a pole
// below B^-lz: tan's working limbs k + 2 lz + 3); by a reduction at doubling precision (not constexpr)
int64_t sbn4_fp_tan_top(const sbn4::fp::fx *x, int64_t *lz) noexcept;
}


namespace sbn4::core::fp {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace sbn4::fp;   // the format, the sizes (sbn4::fp::mul_need ...), detail::valid / disjoint

inline constexpr int64_t cbrt_max_limbs = 512;   // cbrt (core/fp/cbrt.cpp)
inline constexpr int64_t exp_max_limbs = 512;    // exp, expm1 (core/fp/exp.cpp): exp_need
inline constexpr int64_t trig_max_limbs = 504;   // sin .. atan2 (core/fp/trig.cpp): the divisions' W + 2 <= 512
inline constexpr int64_t trig_max_exp = 512;     // sin, cos, tan: x.e (the reduction's pi within its table)
// The machine stack of exp / expm1 at k = exp_need (spec/entries.json fp_exp / fp_expm1: the entry's const plus this;
// docs/proofs/fp-exp.md section 7): measured at every k 1..512 (exp and expm1, x below one and above): 2,960 B to 12
// fraction limbs (the fixed kernels), then about 200 B per limb (the general path's alloca), 250 B per limb on the
// table-free path (k >= 72), 129,452 B at k 512; at most 0.96 of this bound.
constexpr size_t exp_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : size_t(4096 + 264 * k); }
// The machine stack of cbrt at k (spec/entries.json fp_cbrt: the entry's const plus this; docs/proofs/fp-cbrt.md section 5):
// the fixed paths 920 B (k <= 6); the general path's buffers grow with k (an alloca of 11 L + 5 NA + 15 limbs) under the
// products' u52 scratch: measured at every k 1..512 (all-ones and random x, every exponent residue) at most 0.95 of
// max(6144 + 104 k, 2048 + 168 k) (k 182), 81,556 B at k 512; the general path at k <= 6 (the seed refused) the same.
constexpr size_t cbrt_stack_bytes(int64_t k) noexcept {
    if (k <= 0) return 0;
    const size_t a = size_t(6144 + 112 * k), b = size_t(2048 + 176 * k);
    return a > b ? a : b;
}
// log, log1p (core/fp/log.cpp): log_need, log1p_need. 511: the division of t (the guard limb's grid) stays within 512
inline constexpr int64_t log_max_limbs = 511;
// The machine stack of log / log1p at k (spec/entries.json fp_log / fp_log1p: the entry's const plus this;
// docs/proofs/fp-log.md section 7): the reduction's buffers (about 22 W limbs, W <= k + 7) and the division's frame
constexpr size_t log_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : size_t(96 * 1024 + 192 * k); }
// sin .. atan2 (core/fp/trig.cpp): W <= k + 6 working limbs of fixed-point buffers, the series' blocks, the reduction's x
// (up to x.e + W limbs) and the S division's; measured by fp_trig_gate
constexpr size_t trig_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : size_t(160 * 1024 + 320 * k); }
inline constexpr int64_t mul_max_limbs = 512;
// The machine stack of mul / sqr at k (spec/entries.json fp_mul's const plus this): the u52 high product's
// reservation (40k + 256 bytes) or the full product's u52 scratch, whichever is larger.
constexpr size_t mul_stack_bytes(int64_t k) noexcept {
    if (k <= 0) return 0;
    const size_t high = size_t(40 * k + 256), full = core::u52_scratch_bytes(size_t(k), size_t(k));
    return high > full ? high : full;
}
inline constexpr int64_t div_max_limbs = 512;
// The machine stack of div / inv at k (spec/entries.json fp_div / fp_inv: the entry's const plus this). Every frame is
// fixed (docs/proofs/fp-div.md, fp-inv.md: the deepest call chains); the gate measures 1,616 B (div k <= 21), 86,464 B
// (div k >= 22: div_km's frame and the reciprocal chain's), 1,232 B (inv k <= 16), 40,064 B (inv k >= 17 on the IFMA side).
constexpr size_t div_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : k <= 21 ? 1536 : 87040; }
constexpr size_t inv_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : k <= 16 ? 1280 : 40960; }
inline constexpr int64_t root_max_limbs = 512;
// The machine stack of sqrt at k (spec/entries.json fp_sqrt: the entry's const plus this; docs/proofs/fp-sqrt.md), measured
// with the schoolbook root's cold fix-up taken: 16 k + 953 B (k 3..54); k 55..62 Karp-Markstein's own 2,880 B plus its
// rsqrt(h), h <= 33, at that rsqrt's declared bound (23,552 B with its cold exact pass; the gate's inputs measure 25,408 B
// in all); 19,193 B (k 63..512: the block root's 86-block buffers and its k = 16 seed).
constexpr size_t sqrt_stack_bytes(int64_t k) noexcept {
    return k <= 0 ? 0 : k <= 54 ? 2048 : k <= 62 ? 26624 : 19456;
}
// The machine stack of rsqrt at k (spec/entries.json fp_rsqrt: the entry's const plus this; docs/proofs/fp-rsqrt.md): 2,088 B
// (k <= 10), 23,264 B (k 11..90, with the engine's cold exact pass; 22,528 B without it, the gate's inputs), up to 67,656 B
// (k 91..512: the Karatsuba band's frame grows with k), measured with every cold path of the engine forced.
constexpr size_t rsqrt_stack_bytes(int64_t k) noexcept { return k <= 0 ? 0 : k <= 10 ? 2048 : k <= 90 ? 23296 : 67840; }



// z = a + b, z = a - b within 2^leps (avx512/addsub.S); z has room for addsub_need(a, b, leps) limbs.
inline fxr add(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(a) && sbn4::fp::detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp add: inputs and leps");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, addsub_need(a, b, leps), a) && sbn4::fp::detail::disjoint(z, addsub_need(a, b, leps), b),
                 "fp add: z disjoint from the inputs");
    return sbn4_fp_add(z, &a, &b, leps);
}
inline fxr sub(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(a) && sbn4::fp::detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp sub: inputs and leps");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, addsub_need(a, b, leps), a) && sbn4::fp::detail::disjoint(z, addsub_need(a, b, leps), b),
                 "fp sub: z disjoint from the inputs");
    return sbn4_fp_sub(z, &a, &b, leps);
}

// z = a * b, z = a^2 within 2^leps (x86_64/gen/mul.S); z has room for mul_need limbs; k <= mul_max_limbs.
inline fxr mul(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(a) && sbn4::fp::detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp mul: inputs and leps");
    SBN4_REQUIRE(mul_shape(a, b, leps).k <= mul_max_limbs, "fp mul: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, mul_need(a, b, leps), a) && sbn4::fp::detail::disjoint(z, mul_need(a, b, leps), b),
                 "fp mul: z disjoint from the inputs");
    return sbn4_fp_mul(z, &a, &b, leps);
}
inline fxr sqr(limb *z, const fx &a, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(a) && leps <= max_leps && leps >= -max_leps, "fp sqr: input and leps");
    SBN4_REQUIRE(mul_shape(a, a, leps).k <= mul_max_limbs, "fp sqr: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, mul_need(a, a, leps), a), "fp sqr: z disjoint from the input");
    return sbn4_fp_sqr(z, &a, leps);
}

// z = a / b, z = 1 / b within 2^leps (avx512/gen/div_entry.S, avx512/gen/inv_entry.S); z has room for div_need / inv_need limbs; k <= 512.
inline fxr div(limb *z, const fx &a, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(a) && sbn4::fp::detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp div: inputs and leps");
    SBN4_REQUIRE(div_need(a, b, leps) <= div_max_limbs, "fp div: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, div_need(a, b, leps), a) && sbn4::fp::detail::disjoint(z, div_need(a, b, leps), b),
                 "fp div: z disjoint from the inputs");
    return sbn4_fp_div(z, &a, &b, leps);
}
inline fxr inv(limb *z, const fx &b, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp inv: input and leps");
    SBN4_REQUIRE(inv_need(b, leps) <= div_max_limbs, "fp inv: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, inv_need(b, leps), b), "fp inv: z disjoint from the input");
    return sbn4_fp_inv(z, &b, leps);
}

// z = sqrt(x) within 2^leps, x > 0 (avx512/gen/sqrt_entry.S); z has room for sqrt_need limbs; k <= 512.
inline fxr sqrt(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && !(x.ns & sign_bit) && leps <= max_leps && leps >= -max_leps, "fp sqrt: x > 0 and leps");
    SBN4_REQUIRE(sqrt_need(x, leps) <= root_max_limbs, "fp sqrt: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, sqrt_need(x, leps), x), "fp sqrt: z disjoint from the input");
    return sbn4_fp_sqrt(z, &x, leps);
}
// z = cbrt(x) within 2^leps, x of either sign (core/fp/cbrt.cpp); z has room for cbrt_need limbs; k <= 512.
inline fxr cbrt(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp cbrt: input and leps");
    SBN4_REQUIRE(cbrt_need(x, leps) <= cbrt_max_limbs, "fp cbrt: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, cbrt_need(x, leps), x), "fp cbrt: z disjoint from the input");
    return sbn4_fp_cbrt(z, &x, leps);
}
// expm1's S tier for an argument: expm1_need <= exp_max_limbs, and exp_need <= exp_max_limbs (the kernel runs exp on
// its grid) or a tiny argument (expm1_tiny: no exp). expm1_s_every(k): every argument of expm1_need k is in it (|x| >= 1
// takes exp_need <= k, a non-tiny |x| < 1 exp_need <= floor(4 k / 3) + 2: docs/proofs/fp-exp.md 14), k <= 383, so the
// plan of that k is the S kernel's; above it (k 384 .. exp_max_limbs) the plan quotes its planned path and runs the S
// kernel where the argument's test holds (as trig_s_every).
constexpr bool expm1_s_tier(const fx &x, int64_t leps) noexcept {
    return expm1_need(x, leps) <= exp_max_limbs && (exp_need(x, leps) <= exp_max_limbs || expm1_tiny(x, leps));
}
constexpr bool expm1_s_every(int64_t k) noexcept { return k <= exp_max_limbs && (4 * k) / 3 + 2 <= exp_max_limbs; }
// z = exp(x), resp. exp(x) - 1, within 2^leps (core/fp/exp.cpp); z has room for exp_need, resp. expm1_need, limbs;
// exp_need(x, leps) <= exp_max_limbs, resp. expm1_s_tier(x, leps). The entries sbn4_fp_exp / sbn4_fp_expm1 check the
// tier themselves in checked builds (the plans call them directly).
inline fxr exp(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp exp: input and leps");
    SBN4_REQUIRE(exp_need(x, leps) <= exp_max_limbs, "fp exp: k <= exp_max_limbs (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, exp_need(x, leps), x), "fp exp: z disjoint from the input");
    return sbn4_fp_exp(z, &x, leps);
}
inline fxr expm1(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp expm1: input and leps");
    SBN4_REQUIRE(expm1_s_tier(x, leps), "fp expm1: expm1_need <= exp_max_limbs, and exp_need <= exp_max_limbs or tiny (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, expm1_need(x, leps), x), "fp expm1: z disjoint from the input");
    return sbn4_fp_expm1(z, &x, leps);
}
// z = log(x), x > 0, resp. log(1 + x), x > -1, within 2^leps (core/fp/log.cpp); z has room for log_need, resp.
// log1p_need, limbs; that need <= log_max_limbs.
inline fxr log(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && log_domain(x) && leps <= max_leps && leps >= -max_leps, "fp log: x > 0 and leps");
    SBN4_REQUIRE(log_need(x, leps) <= log_max_limbs, "fp log: k <= log_max_limbs (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, log_need(x, leps), x), "fp log: z disjoint from the input");
    return sbn4_fp_log(z, &x, leps);
}
inline fxr log1p(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && log1p_domain(x) && leps <= max_leps && leps >= -max_leps,
                 "fp log1p: x > -1 and leps");
    SBN4_REQUIRE(log1p_need(x, leps) <= log_max_limbs, "fp log1p: k <= log_max_limbs (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, log1p_need(x, leps), x), "fp log1p: z disjoint from the input");
    return sbn4_fp_log1p(z, &x, leps);
}
// tan's need (sbn4_fp_tan_top: a reduction at doubling precision, not constexpr) and its S-tier test: k <= trig_max_limbs,
// x.e <= trig_max_exp and, near a pole (lz zero limbs of the reduced argument), k + 2 lz + 3 <= 510
inline int64_t tan_need(const fx &x, int64_t leps, int64_t *lz = nullptr) noexcept {
    const int64_t k = sbn4_fp_tan_top(&x, lz) - ((leps - 2) >> 6);
    return k > 0 ? k : 0;
}
inline bool tan_s_tier(const fx &x, int64_t leps) noexcept {
    if (x.e > trig_max_exp) return false;
    int64_t lz = 0;
    const int64_t k = tan_need(x, leps, &lz);
    return k <= trig_max_limbs && k + 2 * lz + 3 <= 510;
}
// The S kernels' working limbs W = 1 - L2 (= k + 1 - top: past k + 1 where the result is below 1) within their
// sub-kernels' 512 limbs and the tables' 520 (asin's root at W + 3): trig_max_width. The tiny paths (x -+ x^3 / d; atan2's
// small angle of x > 0: y / x by one division) take k + 4 limbs whatever W. The S tier: need <= trig_max_limbs and W
// within trig_max_width or a tiny path. trig_s_every(k): every argument of need k is in it (a result below 1 off the
// tiny path has top >= -(64 k + 7) / 256, docs/proofs/fp-trig.md 1), so the plan of that k is the S kernel's; above it
// (to trig_max_limbs) the plan quotes its planned path and runs the S kernel where the argument's test holds (as tan's).
inline constexpr int64_t trig_max_width = 509;
constexpr bool trig_s_every(int64_t k) noexcept { return k <= trig_max_limbs && k + 1 + (64 * k + 7) / 256 <= trig_max_width; }
// atan2's small angle (x > 0, y nonzero): |y / x| < 2^-z by the top bits, 5 z >= -64 L2 + 8 (trig_tiny's bound)
inline bool atan2_tiny(const fx &y, const fx &x, int64_t leps) noexcept {
    const int64_t ny = len(y.ns), nx = len(x.ns);
    if (!ny || !nx || (x.ns & sign_bit)) return false;
    const int64_t py = 64 * (y.e - 1) + 63 - __builtin_clzll(y.d[ny - 1]), px = 64 * (x.e - 1) + 63 - __builtin_clzll(x.d[nx - 1]);
    return 5 * (px - py - 1) >= -64 * ((leps - 2) >> 6) + 8;
}
inline bool trig_s_tier_of(int64_t top, int64_t leps, bool tiny) noexcept {
    const int64_t L2 = (leps - 2) >> 6;
    return top - L2 <= trig_max_limbs && (1 - L2 <= trig_max_width || tiny);
}
inline bool sin_s_tier(const fx &x, int64_t leps) noexcept {
    return x.e <= trig_max_exp && trig_s_tier_of(sin_top(x), leps, trig_tiny(x, leps));
}
inline bool cos_s_tier(const fx &x, int64_t leps) noexcept { return x.e <= trig_max_exp && cos_need(x, leps) <= trig_max_limbs; }
inline bool atan_s_tier(const fx &x, int64_t leps) noexcept { return trig_s_tier_of(atan_top(x), leps, trig_tiny(x, leps)); }
inline bool asin_s_tier(const fx &x, int64_t leps) noexcept { return trig_s_tier_of(asin_top(x), leps, trig_tiny(x, leps)); }
inline bool acos_s_tier(const fx &x, int64_t leps) noexcept { return acos_need(x, leps) <= trig_max_limbs; }
inline bool atan2_s_tier(const fx &y, const fx &x, int64_t leps) noexcept {
    return trig_s_tier_of(atan2_top(y, x), leps, atan2_tiny(y, x, leps));
}
// z = sin x, cos x, tan x, atan x, asin x (|x| <= 1), acos x (|x| <= 1), atan2(y, x) (not both zero) within 2^leps
// (core/fp/trig.cpp); z has room for the need's limbs; the S tier: sin_s_tier .. atan2_s_tier, tan_s_tier.
inline fxr sin(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp sin: input and leps");
    SBN4_REQUIRE(sin_s_tier(x, leps), "fp sin: the S tier");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, sin_need(x, leps), x), "fp sin: z disjoint from the input");
    return sbn4_fp_sin(z, &x, leps);
}
inline fxr cos(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp cos: input and leps");
    SBN4_REQUIRE(cos_need(x, leps) <= trig_max_limbs && x.e <= trig_max_exp, "fp cos: the S tier");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, cos_need(x, leps), x), "fp cos: z disjoint from the input");
    return sbn4_fp_cos(z, &x, leps);
}
inline fxr tan(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp tan: input and leps");
    SBN4_REQUIRE(tan_s_tier(x, leps), "fp tan: the S tier");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, tan_need(x, leps), x), "fp tan: z disjoint from the input");
    return sbn4_fp_tan(z, &x, leps);
}
inline fxr atan(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && leps <= max_leps && leps >= -max_leps, "fp atan: input and leps");
    SBN4_REQUIRE(atan_s_tier(x, leps), "fp atan: the S tier");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, atan_need(x, leps), x), "fp atan: z disjoint from the input");
    return sbn4_fp_atan(z, &x, leps);
}
inline fxr asin(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && asin_domain(x) && leps <= max_leps && leps >= -max_leps, "fp asin: |x| <= 1 and leps");
    SBN4_REQUIRE(asin_s_tier(x, leps), "fp asin: the S tier");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, asin_need(x, leps), x), "fp asin: z disjoint from the input");
    return sbn4_fp_asin(z, &x, leps);
}
inline fxr acos(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && asin_domain(x) && leps <= max_leps && leps >= -max_leps, "fp acos: |x| <= 1 and leps");
    SBN4_REQUIRE(acos_need(x, leps) <= trig_max_limbs, "fp acos: the S tier");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, acos_need(x, leps), x), "fp acos: z disjoint from the input");
    return sbn4_fp_acos(z, &x, leps);
}
inline fxr atan2(limb *z, const fx &y, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE((!len(y.ns) || sbn4::fp::detail::valid(y)) && (!len(x.ns) || sbn4::fp::detail::valid(x)) &&
                 (len(y.ns) || len(x.ns)) && leps <= max_leps && leps >= -max_leps, "fp atan2: inputs (not both zero) and leps");
    SBN4_REQUIRE(atan2_s_tier(y, x, leps), "fp atan2: the S tier");
    SBN4_REQUIRE((!len(y.ns) || sbn4::fp::detail::disjoint(z, atan2_need(y, x, leps), y)) &&
                 (!len(x.ns) || sbn4::fp::detail::disjoint(z, atan2_need(y, x, leps), x)), "fp atan2: z disjoint from the inputs");
    return sbn4_fp_atan2(z, &y, &x, leps);
}
// z = 1 / sqrt(x) within 2^leps, x > 0 (avx512/rsqrt_entry.S); z has room for rsqrt_need limbs; k <= 512.
inline fxr rsqrt(limb *z, const fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(sbn4::fp::detail::valid(x) && !(x.ns & sign_bit) && leps <= max_leps && leps >= -max_leps, "fp rsqrt: x > 0 and leps");
    SBN4_REQUIRE(rsqrt_need(x, leps) <= root_max_limbs, "fp rsqrt: k <= 512 (the S tier)");
    SBN4_REQUIRE(sbn4::fp::detail::disjoint(z, rsqrt_need(x, leps), x), "fp rsqrt: z disjoint from the input");
    return sbn4_fp_rsqrt(z, &x, leps);
}

}  // namespace sbn4::core::fp
