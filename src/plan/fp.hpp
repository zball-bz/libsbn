// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations above the inline S range (docs/design/fp-large.md; owner 2026-10-26: "use the benchmark-based
// dispatcher for >200 limbs whenever possible (just like integral case)"). The S kernels (fp/kernel.hpp, k <= 512, the
// machine stack only) stay the fast path; above k = fp_inline_max each operation's measured route (plan/tuning.hpp
// fp_route) picks a method: the S kernel where it runs, or a method on the integer layer's products, its temporaries
// from the exec's value stack and its products on the exec's team. Contract 05: the query is pure and quotes exactly;
// a plan holds this level's decision only (the products are planned again at execution by the same rules); execution
// never fails. Callers use api/fp.hpp.
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "plan/mulmid.hpp"

namespace sbn4::plan {

// The S kernels run inline up to this k (api/fp.hpp); above it, the route.
inline constexpr int64_t fp_inline_max = 200;
static_assert(fp_inline_max + 1 == int64_t(fp_first_k_min));

// The methods (fp_entry.method), per operation:
//   mul, sqr: s_kernel, the S tier's kernel (k <= 512); full, the integer product of the operand windows
//     (sbn4::mul / sbn4::sqr), the high shape keeping its top k limbs (error < 2 units from the windows, < 1 from the
//     cut); middle (mul, the high shape), the window [k - 1, 2k) of the zero-extended long window by the other
//     (sbn4::mulmid; its c in [-1, 1] at the window's bottom limb, cut off: < 2 units, < 4 in all;
//     docs/proofs/fp-large.md).
//   inv: s_kernel (k <= 512); newton, the ladder of Newton levels n -> n' <= 2n - 2 from the S kernel's seed (the route
//     at each smaller size decides where it stops), each level the residual window by sbn4::mulmid (or the exact
//     residual by sbn4::mul for a short divisor) and its correction by the high product the fmul route takes at that
//     size (docs/proofs/fp-large.md §2).
//   rsqrt: s_kernel (k <= 512); newton, the same ladder shape (n' <= 2n - 3), each level the square Y^2 (sbn4::sqr), the
//     residual 1 - x Y^2 by sbn4::mulmid of the zero-extended square by x's window (or the exact residual by sbn4::mul
//     for a short x) and its half correction by the fmul route's high product (docs/proofs/fp-large.md §3).
//   div, sqrt: s_kernel (k <= 512); km, one Karp-Markstein level: the reciprocal (inv's route), resp. the inverse square
//     root (rsqrt's route), at about half the result's limbs, the first half of the result by a high product, the
//     residual a - b q0 by sbn4::mulmid (resp. x - s0^2 by sbn4::sqr), its correction by a high product (docs/proofs/
//     fp-large.md §4, §5).
//   rsqrt: halley, a third-order level n -> n' <= 3n - 4: y' = y (1 + e/2 + 3e^2/8), the residual by sbn4::mulmid of x's
//     zero-extended window by Y^2, e^2 from its top squared, the correction by the full product of Y and the window of
//     4e +- 3e^2 (docs/proofs/fp-large.md §6); the route at each level's size picks that level's method.
//   sqrt: km_root (512 < k <= fp_sqrt_root_max), the S kernel's root extended: s0 the block root at its 512 limbs, y its
//     reciprocal at k + 5 - 512 limbs (the S kernel), the residual x - s0^2 as a thin band of the middle product of s0 by
//     itself, the correction y r / 2: its cost grows with k - 512 (docs/proofs/fp-large.md §7).
//   inv: newton_spec, the Newton level with X's stored spectrum (plan/spectrum.hpp, docs/design/spectrum.md): X's
//     forward transform once, the residual on the transform's ring and the correction X F_w by it (one forward fewer);
//     where no PQ16 shape admits both, the residual is exact or a team runs the products, the level is newton's
//     (docs/proofs/fp-large.md §2.8); the route at each level's size picks that level's method.
//   div, sqrt: km_spec, km with y's stored spectrum: y's forward transform once for the first half (a y, resp. x y) and the
//     correction (y r), both linear products of y by the other's top limbs; where no PQ16 shape admits both or a team runs
//     the products, the level is km's (docs/proofs/fp-large.md §4.1, §5.1).
// Short operands (docs/design/unbalanced.md step 6, docs/proofs/fp-large.md §8): chosen by the operand's length, not by
// the route's table (every k from the bounds below, the inline range included for inv and div):
//   inv, div: short_div, a divisor of at most fp_short_limbs limbs: the exact quotient by core::div_short (linear; no
//     frame; error < 1 unit).
//   sqrt: short_root, x of at most fp_short_limbs limbs (k >= its limbs): y = 1 / sqrt(x) at k + 2 limbs (rsqrt's
//     route), z the exact product x y cut at grid L2 (linear; error < 1 + 2^-62 units).
enum class fp_method : uint8_t {
    s_kernel = 0, full = 1, middle = 2, newton = 3, km = 4, halley = 5, km_root = 6, newton_spec = 7, km_spec = 8,
    short_div = 9, short_root = 10
};
// short_div from k = fp_short_div_min (2026-10-27, one- and two-limb divisors against the S kernels: inv 0.54-0.80 at k
// 3..48, 0.12-0.23 at 200..384; div 0.34-0.60; k = 2 the S kernel's), short_root from k = fp_short_root_min (against
// the route: 0.96-1.06 at 520..544, 0.70-0.85 from 576 up to 2^20).
inline constexpr int64_t fp_short_limbs = 2, fp_short_div_min = 3, fp_short_root_min = 576;
// The short divisor's quotients (api/fp.hpp's inline range and the plans): z = 1 / b, resp. a / b, at k = inv_need,
// resp. div_need limbs (k >= 1), b of at most fp_short_limbs limbs; z has room for k limbs and overlaps neither.
fp::fxr fp_inv_short(fp::limb *z, const fp::fx &b, int64_t k) noexcept;
fp::fxr fp_div_short(fp::limb *z, const fp::fx &a, const fp::fx &b, int64_t k) noexcept;
inline constexpr int64_t fp_sqrt_root_seed = core::fp::root_max_limbs;            // s0's limbs
inline constexpr int64_t fp_sqrt_root_max = 2 * fp_sqrt_root_seed - 5;      // y at k + 5 - 512 <= 512 limbs (the S kernel)

// The plan value (contract 05: typed, fixed size, every byte defined; the products' plans are not kept).
struct fp_plan {
    int64_t k, ka, kb;       // the shape (mul, sqr: fp::mul_shape; inv: k, 0, the divisor's limbs read, min(nb, k + 2);
                             // rsqrt: k, 0, x's limbs read, min(nx, k + 3); div: k, 0, min(nb, k + 2); sqrt: k, 0,
                             // the rsqrt's limbs read, min(nx, h + 3), h = ceil((k + 5) / 2); k <= 0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound, alignment included
    uint32_t threads;        // the widest team the products may use (the query's limits.threads)
    uint8_t op;              // fp_route_op
    uint8_t method;          // fp_method
    uint8_t full;            // the full shape (a short operand: the exact product of the windows)
    uint8_t reserved;
};
static_assert(sizeof(fp_plan) == 40 && std::is_trivially_copyable_v<fp_plan> &&
              std::has_unique_object_representations_v<fp_plan>);
SBN4_PLAN_SHAPE(fp_plan, plan_bytes_composite);

// What a plan runs: the method and its integer product (mul_describe / mulmid_describe of the product's plan, queried
// again with the plan's limits).
struct fp_info {
    fp_method method;
    mul_info product;        // s_kernel: u52 (the S tier's product)
    int8_t c_min, c_max;     // middle: the window error of the middle product's plan
    uint8_t spectra;         // the stored spectrum's kind (plan/spectrum.hpp spectrum_kind; 0: none). newton_spec: the
                             // top level's products on X's (product: its transform); km_spec: q0 and the correction on
                             // y's (product: the residual's)
};

// The route's method for an operation at k > fp_inline_max (its table; without one the rule: mul the S kernel to 400,
// sqr to 512, inv to 400, rsqrt to 512, div and sqrt to 512, above them full, newton, resp. km).
fp_method fp_route_method(fp_route_op, int64_t k, const tuning &tu = default_tuning()) noexcept;

// mul / sqr. The shape s = fp::mul_shape(a, b, leps) (square: one operand, a = b).
// fp_mul_query: the plan of the route's method within the limits (memory_bytes 0: none; threads: the widest team the
// products may use); pure, no allocation. ok; insufficient (subject::memory_bytes, needed = the smallest quote);
// unsupported as the products. fp_mul_query_method: one method, forced (gates, the tuner, the bench; contract 05:
// offline), unsupported when it cannot run the shape.
status fp_mul_query(const fp::mulshape &s, bool square, const mul_limits &, fp_plan &,
                    const tuning &tu = default_tuning()) noexcept;
status fp_mul_query_method(const fp::mulshape &s, bool square, fp_method, const mul_limits &, fp_plan &,
                           const tuning &tu = default_tuning()) noexcept;
// z = a * b (a for both when the plan is a square's) within 2^leps, by the plan: a and b of the queried shape at any
// exponents (L2 = ea + eb - k); z has room for mul_need limbs and overlaps neither; e.stack has plan.frame_bytes of
// room (rewound before return), e.team at least plan.threads ranks when it is above 1. Never fails.
fp::fxr fp_mul_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &a, const fp::fx &b,
                       const tuning &tu = default_tuning()) noexcept;
// One call (api/fp.hpp above the inline range): the route's method run where its own buffers fit the frame (the
// products then decide on the rest as sbn4::mul and sbn4::mulmid do), else the query. Fails only as the query does;
// z and out are then untouched.
status fp_mul_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &a, const fp::fx &b, int64_t leps,
                    bool square, const tuning &tu = default_tuning()) noexcept;
// inv: 1 / b, k = fp::inv_need(b, leps) result limbs, nb = len(b). As mul: fp_inv_query (the route's method; ok,
// insufficient with needed = the smallest quote, unsupported as the products), fp_inv_query_method (one method, forced;
// unsupported when it cannot run k), fp_inv_execute (b of the queried k and limbs, min(len(b), k + 2) = plan.kb, at any
// exponent with inv_need(b, leps) = k for the plan's leps: L2 = 1 - eb - k; never fails), fp_inv_fresh (one call: the
// ladder run in the frame's room, its products deciding on what its buffers leave; on failure the query's status, z and
// out untouched).
status fp_inv_query(int64_t k, int64_t nb, const mul_limits &, fp_plan &, const tuning &tu = default_tuning()) noexcept;
status fp_inv_query_method(int64_t k, int64_t nb, fp_method, const mul_limits &, fp_plan &,
                           const tuning &tu = default_tuning()) noexcept;
fp::fxr fp_inv_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &b,
                       const tuning &tu = default_tuning()) noexcept;
status fp_inv_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &b, int64_t leps,
                    const tuning &tu = default_tuning()) noexcept;

// rsqrt: 1 / sqrt(x), x > 0, k = fp::rsqrt_need(x, leps), nx = len(x); as inv (plan.kb = min(nx, k + 3); x at any
// exponent with rsqrt_need(x, leps) = k for the plan's leps: L2 = floor((2 - ex) / 2) - k).
status fp_rsqrt_query(int64_t k, int64_t nx, const mul_limits &, fp_plan &, const tuning &tu = default_tuning()) noexcept;
status fp_rsqrt_query_method(int64_t k, int64_t nx, fp_method, const mul_limits &, fp_plan &,
                             const tuning &tu = default_tuning()) noexcept;
fp::fxr fp_rsqrt_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                         const tuning &tu = default_tuning()) noexcept;
status fp_rsqrt_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                      const tuning &tu = default_tuning()) noexcept;

// div: a / b, k = fp::div_need(a, b, leps), nb = len(b) (plan.kb = min(nb, k + 2)); a and b at any exponents with
// div_need = k for the plan's leps (L2 = ea - eb + 1 - k), a of any length. sqrt: sqrt(x), x > 0, k = fp::sqrt_need(x, leps)
// (plan.kb = min(nx, h + 3)). As inv otherwise.
status fp_div_query(int64_t k, int64_t nb, const mul_limits &, fp_plan &, const tuning &tu = default_tuning()) noexcept;
status fp_div_query_method(int64_t k, int64_t nb, fp_method, const mul_limits &, fp_plan &,
                           const tuning &tu = default_tuning()) noexcept;
fp::fxr fp_div_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &a, const fp::fx &b,
                       const tuning &tu = default_tuning()) noexcept;
status fp_div_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &a, const fp::fx &b, int64_t leps,
                    const tuning &tu = default_tuning()) noexcept;
status fp_sqrt_query(int64_t k, int64_t nx, const mul_limits &, fp_plan &, const tuning &tu = default_tuning()) noexcept;
status fp_sqrt_query_method(int64_t k, int64_t nx, fp_method, const mul_limits &, fp_plan &,
                            const tuning &tu = default_tuning()) noexcept;
fp::fxr fp_sqrt_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                        const tuning &tu = default_tuning()) noexcept;
status fp_sqrt_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                     const tuning &tu = default_tuning()) noexcept;

// cbrt: cbrt(x), x of either sign, k = fp::cbrt_need(x, leps), nx = len(x) (docs/proofs/fp-cbrt.md section 7): the S kernel
// to core::fp::cbrt_max_limbs, above it newton: the S kernel's root at about k / 2^L limbs, then L levels c' = c + (|x| -
// c^3) / (3 c^2), n -> n' <= 2n - 3, each c^2 exactly, the top n' + 3 limbs of c^2 c (fp mul) and the quotient at
// n' - n + 5 limbs (fp div), each on its route. The plan: method s_kernel or newton, kb = nx, op unused (no route table
// yet; fp_describe does not describe it). fp_cbrt_query (ok, insufficient with needed = the quote, unsupported as the
// products), fp_cbrt_execute (x of the queried k at any exponent with cbrt_need(x, leps) = k; never fails), fp_cbrt_fresh
// (one call; on failure the query's status, z and out untouched).
status fp_cbrt_query(int64_t k, int64_t nx, const mul_limits &, fp_plan &, const tuning &tu = default_tuning()) noexcept;
fp::fxr fp_cbrt_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                        const tuning &tu = default_tuning()) noexcept;
status fp_cbrt_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                     const tuning &tu = default_tuning()) noexcept;

// What a plan runs (newton, newton_spec: the top level's residual product; km: the residual's product).
fp_info fp_describe(const fp_plan &, const tuning &tu = default_tuning()) noexcept;

// The one call of any size (api/fp.hpp's sbn4::fp::{mul, ...} forward here; the plan layer's own users call these,
// docs/design/layout.md 2.1): the S kernel inline to fp_inline_max, else the route.
[[nodiscard]] inline status fp_mul_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &a, const fp::fx &b, int64_t leps,
                                const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(a) && fp::detail::valid(b) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp mul: inputs and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::mul_need(a, b, leps), a) && fp::detail::disjoint(z, fp::mul_need(a, b, leps), b),
                 "fp mul: z disjoint from the inputs");
    if (fp::mul_shape(a, b, leps).k <= fp_inline_max) {
        out = sbn4_fp_mul(z, &a, &b, leps);
        return ok_status();
    }
    return fp_mul_fresh(e, out, z, a, b, leps, false, tu);
}
[[nodiscard]] inline status fp_sqr_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &a, int64_t leps,
                                const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(a) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp sqr: input and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::mul_need(a, a, leps), a), "fp sqr: z disjoint from the input");
    if (fp::mul_shape(a, a, leps).k <= fp_inline_max) {
        out = sbn4_fp_sqr(z, &a, leps);
        return ok_status();
    }
    return fp_mul_fresh(e, out, z, a, a, leps, true, tu);
}
[[nodiscard]] inline status fp_inv_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &b, int64_t leps,
                                const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(b) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp inv: input and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::inv_need(b, leps), b), "fp inv: z disjoint from the input");
    if (const int64_t k = fp::inv_need(b, leps); k <= fp_inline_max) {
        out = fp::len(b.ns) <= fp_short_limbs && k >= fp_short_div_min ? fp_inv_short(z, b, k)
                                                                              : sbn4_fp_inv(z, &b, leps);
        return ok_status();
    }
    return fp_inv_fresh(e, out, z, b, leps, tu);
}
[[nodiscard]] inline status fp_rsqrt_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                  const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && !(x.ns & fp::sign_bit) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp rsqrt: x > 0 and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::rsqrt_need(x, leps), x), "fp rsqrt: z disjoint from the input");
    if (fp::rsqrt_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_rsqrt(z, &x, leps);
        return ok_status();
    }
    return fp_rsqrt_fresh(e, out, z, x, leps, tu);
}
[[nodiscard]] inline status fp_div_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &a, const fp::fx &b, int64_t leps,
                                const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(a) && fp::detail::valid(b) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp div: inputs and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::div_need(a, b, leps), a) && fp::detail::disjoint(z, fp::div_need(a, b, leps), b),
                 "fp div: z disjoint from the inputs");
    if (const int64_t k = fp::div_need(a, b, leps); k <= fp_inline_max) {
        out = fp::len(b.ns) <= fp_short_limbs && k >= fp_short_div_min ? fp_div_short(z, a, b, k)
                                                                              : sbn4_fp_div(z, &a, &b, leps);
        return ok_status();
    }
    return fp_div_fresh(e, out, z, a, b, leps, tu);
}
[[nodiscard]] inline status fp_sqrt_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                 const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && !(x.ns & fp::sign_bit) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp sqrt: x > 0 and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::sqrt_need(x, leps), x), "fp sqrt: z disjoint from the input");
    if (fp::sqrt_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_sqrt(z, &x, leps);
        return ok_status();
    }
    return fp_sqrt_fresh(e, out, z, x, leps, tu);
}

[[nodiscard]] inline status fp_cbrt_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                 const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp cbrt: input and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::cbrt_need(x, leps), x), "fp cbrt: z disjoint from the input");
    if (fp::cbrt_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_cbrt(z, &x, leps);
        return ok_status();
    }
    return fp_cbrt_fresh(e, out, z, x, leps, tu);
}

}  // namespace sbn4::plan
