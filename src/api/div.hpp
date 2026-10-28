// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer division on caller storage (contract 04: the numeric parts, 0 <= r < b; docs/design/div.md): the one header a
// caller includes for it. Every entry is plan::fdiv_residue (plan/div.hpp): the quotient by blocks of the divisor's
// length class (one limb, about nb limbs, the whole quotient) one guard limb below the integer grid, the residue
// a - q b only where it is wanted or the guard limb cannot decide, on a ring of at least nb limbs.
//
// a (na limbs, top zeros allowed) by b (nb limbs, b[nb - 1] != 0), na >= nb; q has na - nb + 1 limbs, r has nb. q and r
// overlap neither each other nor a and b. The exec gives the temporaries (e.stack, rewound before return) and the team
// the products may use. ok; insufficient (subject::memory_bytes: e.stack's room is below the plan, needed = its quote)
// or unsupported (beyond the products' limits): q and r are then untouched. Divisors of at most two limbs and short
// quotients (the word and schoolbook methods: no frame; plan/div.hpp div_school_*) never fail.
// Plan once, run many: plan::div_query / div_execute.
#pragma once
#include "plan/div.hpp"

namespace sbn4 {

using core::limb;
using plan::default_tuning;
using plan::tuning;

// q = floor(a / b), r = a - q b.
[[nodiscard]] inline status divrem(const exec &e, limb *q, limb *r, const limb *a, size_t na, const limb *b, size_t nb,
                                   const tuning &tu = default_tuning()) noexcept {
    return plan::fdiv_residue(e, q, r, a, na, b, nb, plan::residue_want::remainder, 0, tu);
}

// q = floor(a / b) only: the residue is computed only where the guard limb cannot decide the floor (a near a multiple
// of b; then it costs what divrem's does).
[[nodiscard]] inline status div_q(const exec &e, limb *q, const limb *a, size_t na, const limb *b, size_t nb,
                                  const tuning &tu = default_tuning()) noexcept {
    return plan::fdiv_residue(e, q, nullptr, a, na, b, nb, plan::residue_want::quotient, 0, tu);
}

// q = a / b where the caller promises that b divides a (else q is unspecified): no residue on a single block.
[[nodiscard]] inline status divexact(const exec &e, limb *q, const limb *a, size_t na, const limb *b, size_t nb,
                                     const tuning &tu = default_tuning()) noexcept {
    return plan::fdiv_residue(e, q, nullptr, a, na, b, nb, plan::residue_want::exact, 0, tu);
}

// divrem where the caller promises |a - k b| < B^t for some integer k (a near a multiple of b; else q and r are
// unspecified): with t + 2 <= nb a single block's residue takes t + 1 limbs, not nb.
[[nodiscard]] inline status divrem_near(const exec &e, limb *q, limb *r, const limb *a, size_t na, const limb *b, size_t nb,
                                        size_t t, const tuning &tu = default_tuning()) noexcept {
    return plan::fdiv_residue(e, q, r, a, na, b, nb, plan::residue_want::remainder, t, tu);
}

}  // namespace sbn4
