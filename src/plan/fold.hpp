// SPDX-License-Identifier: LGPL-3.0-or-later
// Folding (wrap-around; owner 2026-10-20): a product P = a*b of t = an + bn limbs from a ring
// product of c < t limbs and the low k = t - c limbs of P, a short product (mullo). The ring
// product is P mod (2^(64c) - 1) (a cyclic transform) or P mod (2^(64c) + 1) (a negacyclic one,
// right-angle); together with P mod 2^(64k) it fixes P by the Chinese remainder theorem: the
// moduli are coprime and their product exceeds P when k is below the longer operand (bnm1: then
// P < (2^(64c) - 1) 2^(64k); bnp1: always). The assembly is O(k), plus a borrow or carry that
// rarely runs further. This lets one transform shape serve totals above its linear capacity.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"

namespace sbn4::plan {

// R = P mod (2^(64c) - 1), c limbs, either representative of zero allowed (all ones too);
// lo = P mod 2^(64k), 1 <= k < c, k below the longer operand of P. Writes P to r[0 .. c + k).
// r may equal R; lo may be r + c (in place), else it must not overlap r. One pass over k limbs.
void fold_bnm1(core::limb *r, const core::limb *R, size_t c, const core::limb *lo, size_t k) noexcept;
// fold_bnm1 in place (r == R, lo at r + c) on ranks 0 .. width-1 of a team: each rank one segment of the k-limb borrow
// chain, borrow-in 0, then the borrows resolved after a barrier (a segment whose difference is all zero passes its
// borrow-in on); the borrow into r[k .. c) and the rare wrap stay on the caller. The same limbs as fold_bnm1.
void fold_bnm1_team(core::limb *r, size_t c, size_t k, team_use tm) noexcept;

// R + top 2^(64c) = P mod (2^(64c) + 1), R c limbs, top 0 or 1 (and R = 0 when top = 1);
// lo = P mod 2^(64k), 1 <= k < c. Writes P to r[0 .. c + k). r may equal R; lo must not overlap r.
void fold_bnp1(core::limb *r, const core::limb *R, core::limb top, size_t c, const core::limb *lo, size_t k) noexcept;

// r[0 .. an+bn) = a * b through the minus ring of `shape` (an >= bn): mullo of the low k = an +
// bn - ring limbs into r[ring ..) when the product is longer than the ring, then the cyclic
// product of a (reduced mod 2^(64 ring) - 1 when longer than the ring) and b into r[0 .. ring),
// folded in place. The shape's fold range
// (core::pq16_fold_range) must contain an + bn. Tables, scratch and the low part come from
// `stack` (rewound before return). Fails only as mullo does. With a team (plan/mul.hpp team_use) the ring and the
// mullo's PQ16 products run on it.
status mul_folded(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                  core::pq16_shape shape, const tuning &tu = default_tuning(), team_use tm = {}) noexcept;

// r[0 .. k) = (a * b) mod 2^(64k) for a of an limbs, b of bn limbs (only the low k limbs of each
// matter); a == b with an == bn squares. With both operands at least k limbs the short-product
// table of tu picks the method (tuning.hpp mullo_entry); a shorter operand takes the routed full
// product of the parts. r disjoint from a and b. Fails only as plan::mul does.
status mullo(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn, size_t k,
             const tuning &tu = default_tuning(), team_use tm = {}) noexcept;

// The k x k low product by the method e at the top (its cross terms, for Mulders, by the table of
// tu): what the tuner times. a and b have k limbs; b == a squares.
status mullo_by(frame &stack, core::limb *r, const core::limb *a, const core::limb *b, size_t k, mullo_entry e,
                const tuning &tu, team_use tm = {}) noexcept;

}  // namespace sbn4::plan
