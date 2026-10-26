// SPDX-License-Identifier: LGPL-3.0-or-later
// The product API: multiplication and squaring of limb vectors on caller storage (contract 01), the one header a
// caller includes for them (2026-10-24, owner: the final dispatch API, max efficiency and lowest overhead;
// docs/design/product-api.md).
//
// Two forms with the same decisions:
// - one call, any size: sbn4::mul, sbn4::sqr. The S tier runs inline (8 x 8 and below: one table jump) or as a tail
//   call (both sides within the u52 threshold: no frame, no query); above it the route is decided and run in one pass
//   on the exec's value stack and team (plan::mul_fresh), a plan value only for the L tier or when the frame cannot
//   hold the route's first choice (then mul_query's budget ladder).
// - plan once, run many: mul_query, then mul_execute any number of times (contract 05: pure query, exact quote,
//   execution never fails); mul_describe names what a plan runs.
//
// The exec (plan/exec.hpp): e.stack gives every temporary (rewound before return), e.team the ranks a product may
// use; the width rule decides how many (none below plan::team_min_total limbs, PQ16 products up to 8, NTT48 up to
// plan::ntt48_max_width). A region (region/region.hpp) owns both: region::exec().
#pragma once
#include "plan/mul.hpp"

namespace sbn4 {

using core::limb;
using plan::mul_algorithm;
using plan::mul_info;
using plan::mul_limits;
using plan::mul_plan;
using plan::tuning;
using plan::default_tuning;

// r[0 .. an+bn) = a * b for an, bn >= 1 in either order; r overlaps neither operand; b == a with bn == an is a
// square. ok; insufficient (subject::memory_bytes: e.stack's room is below the smallest plan, needed = its quote) or
// unsupported (beyond the L tier's limits): r is then untouched. Products that fit the S tier never fail.
[[nodiscard]] inline status mul(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn,
                                const tuning &tu = default_tuning()) noexcept {
    // The smallest shapes take one table jump (the route sends them to the basecase: static_assert in mul.cpp).
    if (an <= 8 && bn <= 8) {
        if (a == b && an == bn) {
            core::sqr_fixed[an - 1](r, a);
            return ok_status();
        }
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        core::mul_small[core::small_index(an, bn)](r, a, b, bn);
        return ok_status();
    }
    if (plan::mul_inline_s(an, bn, &tu == &plan::default_tuning() && (!e.team.t || e.team.width <= 1))) {
        plan::mul_s(r, a, an, b, bn);
        return ok_status();
    }
    return plan::mul_fresh(e, r, a, an, b, bn, a == b && an == bn, tu);
}

// r[0 .. 2n) = a^2 for n >= 1; r does not overlap a. Fails as mul does.
[[nodiscard]] inline status sqr(const exec &e, limb *r, const limb *a, size_t n, const tuning &tu = default_tuning()) noexcept {
    if (n <= 8) {
        core::sqr_fixed[n - 1](r, a);
        return ok_status();
    }
    if (n <= gen::route_sqr_u52_max) {
        plan::sqr_s(r, a, n);
        return ok_status();
    }
    return plan::mul_fresh(e, r, a, n, a, n, true, tu);
}

// Plan once, run many (the plan layer's own functions, so a call is the same entity whichever namespace finds it):
// - mul_query(an, bn, square, limits, plan[, tu]): the plan of an x bn (square: one operand, an == bn) within the
//   caller's limits (memory_bytes 0: none; threads: the widest team the call may use); pure, no allocation, no hidden
//   state. The plan holds the frame quote (frame_bytes), the team width (width) and the workers' stack
//   (worker_stack_bytes).
// - mul_execute(plan, e, r, a, b[, tu]): r = a * b by the plan (a and b as queried, b == a for a square); e.stack has
//   plan.frame_bytes of room, e.team at least plan.width ranks when plan.width > 1; tu is the query's. Never fails.
// - mul_describe(plan), mul_algorithm_name(algorithm): what the plan runs, its team width and parameters.
using plan::mul_algorithm_name;
using plan::mul_describe;
using plan::mul_execute;
using plan::mul_query;

}  // namespace sbn4
