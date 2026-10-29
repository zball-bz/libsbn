// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer division on caller storage (contract 04: the numeric parts, 0 <= r < b; docs/design/div.md): the one header a
// caller includes for it. Every entry is plan::fdiv_residue (plan/div.hpp): the quotient by blocks of the divisor's
// length class (one limb, about nb limbs, the whole quotient) one guard limb below the integer grid, the residue
// a - q b only where it is wanted or the guard limb cannot decide, on a ring of at least nb limbs. Three entries:
// divrem, div (the quotient), divexact (b | a promised).
//
// a (na limbs, top zeros allowed) by b (nb limbs, b[nb - 1] != 0), na >= nb; q has na - nb + 1 limbs, r has nb. q and r
// overlap neither each other nor a and b. The exec gives the temporaries (e.stack, rewound before return) and the team
// the products may use. ok; insufficient (subject::memory_bytes: e.stack's room is below the plan, needed = its quote)
// or unsupported (beyond the products' limits): q and r are then untouched. The methods without a frame never fail
// (plan/div.hpp): divisors of at most two limbs (word); short quotients by the schoolbook (divrem: qn nb <= 192; div: the
// same on divisors of at most 10 limbs, qn nb <= 48 on 11..16; both: qn <= 64 on at most 6) or, for divexact, by Hensel
// division (qn <= 32, qn nb <= 768, or 64 < qn <= 128 on divisors of at most 32 limbs).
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
    return plan::fdiv_residue(e, q, r, a, na, b, nb, plan::residue_want::remainder, tu);
}

// q = floor(a / b) only: the residue is computed only where the guard limb cannot decide the floor (a near a multiple
// of b; then it costs what divrem's does).
[[nodiscard]] inline status div(const exec &e, limb *q, const limb *a, size_t na, const limb *b, size_t nb,
                                const tuning &tu = default_tuning()) noexcept {
    return plan::fdiv_residue(e, q, nullptr, a, na, b, nb, plan::residue_want::quotient, tu);
}

// q = a / b where the caller promises that b divides a (else q is unspecified): short quotients by Hensel division from
// the bottom (no frame), mid lengths by two halves (the top by fdiv one guard limb below its grid, the low half by
// Hensel division, the guard limb rounding the top against the low half's top limb), else the blocks with no residue on
// the last one (plan/div.hpp div_method::hensel, halves).
[[nodiscard]] inline status divexact(const exec &e, limb *q, const limb *a, size_t na, const limb *b, size_t nb,
                                     const tuning &tu = default_tuning()) noexcept {
    return plan::fdiv_residue(e, q, nullptr, a, na, b, nb, plan::residue_want::exact, tu);
}

}  // namespace sbn4
