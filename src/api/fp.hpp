// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations at any size (docs/design/fp-large.md; contract 04's fp: internal to the library, the ball layer's
// midpoints and the library's own algorithms): the one header for them. The S kernels (fp/kernel.hpp: sbn4::fp::mul,
// sqr, ... without an exec, k <= 512, the machine stack only) stay available as they are; these entries take an exec
// and reach every k:
// - k <= plan::fp_inline_max (200): the S kernel, inline (no frame, never fails);
// - above, the operation's measured route (plan/tuning.hpp fp_route; owner 2026-10-26: by measurement above 200
//   limbs, as the integer products): the S kernel where it runs and wins, else a method on the integer layer's
//   products, its temporaries from e.stack (rewound before return) and its products on e.team.
// Same contract as the S kernels: |z - exact| < 2^leps, z normalized within its need, z disjoint from the inputs.
// Failure (contract 02) only above the inline range: insufficient (subject::memory_bytes: e.stack's room is below the
// smallest plan, needed = its quote) or unsupported (beyond the products' limits); z and out are then untouched.
// Plan once, run many: plan::fp_mul_query / fp_mul_execute / fp_describe (plan/fp.hpp).
#pragma once
#include "fp/kernel.hpp"
#include "plan/fp.hpp"

namespace sbn4::fp {

using plan::fp_describe;
using plan::fp_info;
using plan::fp_method;
using plan::fp_mul_execute;
using plan::fp_mul_query;
using plan::fp_plan;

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

}  // namespace sbn4::fp
