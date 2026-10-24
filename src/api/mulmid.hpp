// SPDX-License-Identifier: LGPL-3.0-or-later
// The middle product (docs/design/mulmid.md; owner 2026-10-25: next after the product API, for fp's Newton steps, then
// integer division and roots built on them): the window of a product that a Newton step keeps, at the cost of a product
// of the window's length by the short operand.
//
// For an >= bn >= 1, with B = 2^64:
//   r[0 .. an-bn+1) = floor(a*b / B^(bn-1)) + c  mod B^(an-bn+1),   -1 <= c <= 1,
// the window's bits exact up to c at its bottom, the bits above it (from limb an of the product) not in r. Each plan
// names its own [c_min, c_max] (mulmid_describe): the basecase band and u52 -1 or 0, the PQ16 and NTT48 rings 0 or 1,
// the full product 0 (docs/proofs/mulmid-error.md). Contract 04: an approximate integer product, its error as data.
//
// Two forms, as for the product (api/mul.hpp): one call, sbn4::mulmid; plan once, run many, mulmid_query and
// mulmid_execute (contract 05: pure query, exact quote, execution never fails). Temporaries come from the exec's value
// stack, rewound before return; its team gives the ranks the width rule allows (none below about 1536 limbs).
#pragma once
#include "plan/mulmid.hpp"
#include <cstring>

namespace sbn4 {

using plan::mulmid_algorithm;
using plan::mulmid_info;
using plan::mulmid_plan;

// The middle product above: a the long operand. ok; insufficient (subject::memory_bytes: e.stack's room is below the
// smallest plan, needed = its quote) or unsupported (beyond the full product's limits): r is then untouched. r overlaps
// neither operand.
[[nodiscard]] inline status mulmid(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn,
                                   const tuning &tu = default_tuning()) noexcept {
    if (bn == 1) {   // the window is a * b0 mod B^an (exact)
        if (an == 1) r[0] = a[0] * b[0];
        else (void)core::mul_1(r, a, an, b[0]);
        return ok_status();
    }
    if (an <= 8 && bn == 2) {   // the whole product by one table jump, then its window (exact)
        limb t[16];
        core::mul_small[core::small_index(an, 2)](t, a, b, 2);
        std::memcpy(r, t + 1, (an - 1) * sizeof(limb));
        return ok_status();
    }
    if (an <= 16) {   // the route's S tier for every such shape (plan/mulmid.cpp small_tier): the basecase kernels
        core::mulmid_basecase(r, a, an, b, bn);
        return ok_status();
    }
    return plan::mulmid_fresh(e, r, a, an, b, bn, tu);
}

// Plan once, run many (the plan layer's own functions, as for the product):
// - mulmid_query(an, bn, limits, plan[, tu]): the plan within the caller's limits; pure, no allocation.
// - mulmid_execute(plan, e, r, a, b[, tu]): r by the plan; e.stack has plan.frame_bytes of room. Never fails.
// - mulmid_describe(plan), mulmid_algorithm_name(algorithm): what the plan runs and its window error.
using plan::mulmid_algorithm_name;
using plan::mulmid_describe;
using plan::mulmid_execute;
using plan::mulmid_query;

}  // namespace sbn4
