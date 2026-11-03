// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations at any size (docs/design/fp-large.md; contract 04's fp: internal to the library, the ball layer's
// midpoints and the library's own algorithms): the one header for them, sbn4::fp::{mul, sqr, inv, rsqrt, div, sqrt}
// with an exec. The format and the result sizes: core/fp/format.hpp; the S kernels themselves (no exec, k <= 512, the
// machine stack only, never fail): core/fp/kernel.hpp, sbn4::core::fp.
//
// Which path a call takes (k = the result's limbs; docs/design/layout.md 4.2):
//   k <= plan::fp_inline_max (200)          the S kernel, inline: no frame, never fails
//   above                                   the operation's measured route (plan/tuning.hpp fp_route; owner 2026-10-26:
//                                           by measurement above 200 limbs, as the integer products): the S kernel
//                                           where it runs (k <= 512) and wins, else a method on the integer products
//                                           (plan/fp.hpp: newton, km, halley, ...), its temporaries from e.stack
//                                           (rewound before return), its products on e.team
//   inv, div with a divisor of at most      the linear short division (plan/fp.hpp short_div), by the operand's length
//   plan::fp_short_limbs limbs, from        and not by the route, the inline range included
//   k = plan::fp_short_div_min
//   sqrt of an x of at most fp_short_limbs  the short root (plan/fp.hpp short_root)
//   limbs, from k = fp_short_root_min
// Same contract as the S kernels: |z - exact| < 2^leps, z normalized within its need, z disjoint from the inputs.
// Failure (contract 02) only above the inline range: insufficient (subject::memory_bytes: e.stack's room is below the
// smallest plan, needed = its quote) or unsupported (beyond the products' limits); z and out are then untouched.
// Plan once, run many: plan::fp_mul_query / fp_mul_execute, fp_inv_query / fp_inv_execute, fp_rsqrt_query /
// fp_rsqrt_execute, fp_div_query / fp_div_execute, fp_sqrt_query / fp_sqrt_execute, fp_describe (plan/fp.hpp; one
// name each, in sbn4::plan).
#pragma once
#include "core/fp/kernel.hpp"
#include "plan/fp.hpp"

namespace sbn4::fp {


// out, z = a * b within 2^leps; z has room for mul_need(a, b, leps) limbs.
[[nodiscard]] inline status mul(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp mul: inputs and leps");
    SBN4_REQUIRE(detail::disjoint(z, mul_need(a, b, leps), a) && detail::disjoint(z, mul_need(a, b, leps), b),
                 "fp mul: z disjoint from the inputs");
    if (mul_shape(a, b, leps).k <= plan::fp_inline_max) {
        out = sbn4_fp_mul(z, &a, &b, leps);
        return ok_status();
    }
    return plan::fp_mul_fresh(e, out, z, a, b, leps, false, tu);
}

// out, z = a^2 within 2^leps; z has room for mul_need(a, a, leps) limbs.
[[nodiscard]] inline status sqr(const exec &e, fxr &out, limb *z, const fx &a, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(detail::valid(a) && leps <= max_leps && leps >= -max_leps, "fp sqr: input and leps");
    SBN4_REQUIRE(detail::disjoint(z, mul_need(a, a, leps), a), "fp sqr: z disjoint from the input");
    if (mul_shape(a, a, leps).k <= plan::fp_inline_max) {
        out = sbn4_fp_sqr(z, &a, leps);
        return ok_status();
    }
    return plan::fp_mul_fresh(e, out, z, a, a, leps, true, tu);
}

// out, z = 1 / b within 2^leps; z has room for inv_need(b, leps) limbs.
[[nodiscard]] inline status inv(const exec &e, fxr &out, limb *z, const fx &b, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp inv: input and leps");
    SBN4_REQUIRE(detail::disjoint(z, inv_need(b, leps), b), "fp inv: z disjoint from the input");
    if (const int64_t k = inv_need(b, leps); k <= plan::fp_inline_max) {
        out = len(b.ns) <= plan::fp_short_limbs && k >= plan::fp_short_div_min ? plan::fp_inv_short(z, b, k)
                                                                              : sbn4_fp_inv(z, &b, leps);
        return ok_status();
    }
    return plan::fp_inv_fresh(e, out, z, b, leps, tu);
}

// out, z = 1 / sqrt(x) within 2^leps, x > 0; z has room for rsqrt_need(x, leps) limbs.
[[nodiscard]] inline status rsqrt(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(detail::valid(x) && !(x.ns & sign_bit) && leps <= max_leps && leps >= -max_leps, "fp rsqrt: x > 0 and leps");
    SBN4_REQUIRE(detail::disjoint(z, rsqrt_need(x, leps), x), "fp rsqrt: z disjoint from the input");
    if (rsqrt_need(x, leps) <= plan::fp_inline_max) {
        out = sbn4_fp_rsqrt(z, &x, leps);
        return ok_status();
    }
    return plan::fp_rsqrt_fresh(e, out, z, x, leps, tu);
}

// out, z = a / b within 2^leps; z has room for div_need(a, b, leps) limbs.
[[nodiscard]] inline status div(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(detail::valid(a) && detail::valid(b) && leps <= max_leps && leps >= -max_leps, "fp div: inputs and leps");
    SBN4_REQUIRE(detail::disjoint(z, div_need(a, b, leps), a) && detail::disjoint(z, div_need(a, b, leps), b),
                 "fp div: z disjoint from the inputs");
    if (const int64_t k = div_need(a, b, leps); k <= plan::fp_inline_max) {
        out = len(b.ns) <= plan::fp_short_limbs && k >= plan::fp_short_div_min ? plan::fp_div_short(z, a, b, k)
                                                                              : sbn4_fp_div(z, &a, &b, leps);
        return ok_status();
    }
    return plan::fp_div_fresh(e, out, z, a, b, leps, tu);
}

// out, z = sqrt(x) within 2^leps, x > 0; z has room for sqrt_need(x, leps) limbs.
[[nodiscard]] inline status sqrt(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(detail::valid(x) && !(x.ns & sign_bit) && leps <= max_leps && leps >= -max_leps, "fp sqrt: x > 0 and leps");
    SBN4_REQUIRE(detail::disjoint(z, sqrt_need(x, leps), x), "fp sqrt: z disjoint from the input");
    if (sqrt_need(x, leps) <= plan::fp_inline_max) {
        out = sbn4_fp_sqrt(z, &x, leps);
        return ok_status();
    }
    return plan::fp_sqrt_fresh(e, out, z, x, leps, tu);
}

}  // namespace sbn4::fp
