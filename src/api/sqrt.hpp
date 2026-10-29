// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer square root on caller storage (contract 04: the numeric parts, 0 <= r <= 2 s; docs/design/sqrt.md): the one
// header a caller includes for it. Every entry is plan::fsqrt_residue (plan/sqrt.hpp): the root by the fp square root
// at m + 1 limbs one guard limb below the integer grid, the residue a - s^2 only where it is wanted or the guard limb
// cannot decide (sqrt(a) within 16 / B of an integer), as a square mod B^(m + 1) or on a ring of at least m + 1 limbs.
// Three entries: sqrtrem, sqrt (the root), sqrtexact (a square promised).
//
// a of na >= 1 limbs (top zeros allowed), m = ceil(na / 2): s has m limbs, r has m + 1 (its top limb 0 or 1). s and r
// overlap neither each other nor a. The exec gives the temporaries (e.stack, rewound before return) and the team the
// products may use. ok; insufficient (subject::memory_bytes: e.stack's room is below the plan, needed = its quote) or
// unsupported (beyond the products' limits): s and r are then untouched. Up to plan::sqrt_small_max limbs (398: the word
// method to four limbs, then the S kernel's root with its residue on the machine stack) it takes no frame and never fails.
// Plan once, run many: plan::sqrt_query / sqrt_execute.
#pragma once
#include "plan/sqrt.hpp"

namespace sbn4 {

using core::limb;
using plan::default_tuning;
using plan::tuning;

// s = floor(sqrt(a)), r = a - s^2.
[[nodiscard]] inline status sqrtrem(const exec &e, limb *s, limb *r, const limb *a, size_t na,
                                    const tuning &tu = default_tuning()) noexcept {
    return plan::fsqrt_residue(e, s, r, a, na, plan::root_want::remainder, tu);
}

// s = floor(sqrt(a)) only: the residue is computed only where the guard limb cannot decide the floor (a near a square;
// then it costs what sqrtrem's does).
[[nodiscard]] inline status sqrt(const exec &e, limb *s, const limb *a, size_t na,
                                 const tuning &tu = default_tuning()) noexcept {
    return plan::fsqrt_residue(e, s, nullptr, a, na, plan::root_want::root, tu);
}

// s = sqrt(a) where the caller promises that a is a square (else s is unspecified): the nearest integer to the estimate,
// no residue.
[[nodiscard]] inline status sqrtexact(const exec &e, limb *s, const limb *a, size_t na,
                                      const tuning &tu = default_tuning()) noexcept {
    return plan::fsqrt_residue(e, s, nullptr, a, na, plan::root_want::exact, tu);
}

}  // namespace sbn4
