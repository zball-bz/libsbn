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
#include "plan/exec.hpp"
#include "plan/tuning.hpp"

namespace sbn4::plan {

// R = P mod (2^(64c) - 1), c limbs, either representative of zero allowed (all ones too);
// lo = P mod 2^(64k), 1 <= k < c, k below the longer operand of P. Writes P to r[0 .. c + k).
// r may equal R; lo may be r + c (in place), else it must not overlap r. One pass over k limbs.
void fold_bnm1(core::limb *r, const core::limb *R, size_t c, const core::limb *lo, size_t k) noexcept;
// fold_bnm1 in place (r == R, lo at r + c) on the ranks of a team view (called by its leader): each rank one segment
// of the k-limb borrow chain, borrow-in 0, then the borrows resolved after a barrier (a segment whose difference is
// all zero passes its borrow-in on); the borrow into r[k .. c) and the rare wrap stay on the caller. The same limbs
// as fold_bnm1.
void fold_bnm1_team(core::limb *r, size_t c, size_t k, team_view) noexcept;
// A fold on a team assembles there from this k on (k 28248: 7.8 us serial at width 8, claude/plan/results.txt).
inline constexpr size_t fold_team_low = 4096;

// R + top 2^(64c) = P mod (2^(64c) + 1), R c limbs, top 0 or 1 (and R = 0 when top = 1);
// lo = P mod 2^(64k), 1 <= k < c. Writes P to r[0 .. c + k). r may equal R; lo must not overlap r.
void fold_bnp1(core::limb *r, const core::limb *R, core::limb top, size_t c, const core::limb *lo, size_t k) noexcept;

// r[0 .. an+bn) = a * b through the minus ring of `shape` (an >= bn; a square when b == a and bn == an): mullo of
// the low k = an + bn - ring limbs into r[ring ..) when the product is longer than the ring, then the cyclic product
// of a (reduced mod 2^(64 ring) - 1 when longer than the ring) and b into r[0 .. ring), folded in place. The shape's
// fold range (core::pq16_fold_range) must contain an + bn. Tables, scratch and the low part come from ex.stack
// (rewound before return; folded_need quotes them). Under the rule's width (team_width_for of the total) the ring
// (where its shape splits), the assembly (k >= 4096) and the mullo's products (by their own rule) run on the first
// ranks of ex.team.
void mul_folded(const exec &ex, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                core::pq16_shape shape, const mul_rule &) noexcept;
mul_need folded_need(size_t an, size_t bn, bool square, core::pq16_shape shape, const mul_rule &) noexcept;

// The k x k low product on the ranks of a team view of width 2, 4 or 8 (called by its leader; owner 2026-10-22: a
// fold's correction on a team): rank j multiplies the row block a[s_j .. s_{j+1}) by b[0 .. k - s_j) (a full u52
// product on its own stack, the blocks of equal rectangle work), and after a barrier sums one column slice of r; the
// caller carries between slices. a == b squares; 1 <= k <= mullo_rows_max; r disjoint from a and b. Scratch from
// ex.stack: mullo_rows_bytes(k, width). Each worker's stack: mullo_rows_stack_bytes(k).
size_t mullo_rows_bytes(size_t k, unsigned width) noexcept;
size_t mullo_rows_stack_bytes(size_t k) noexcept;
void mullo_rows(const exec &ex, core::limb *r, const core::limb *a, const core::limb *b, size_t k, team_view v) noexcept;

// r[0 .. k) = (a * b) mod 2^(64k) for a of an limbs, b of bn limbs (only the low k limbs of each matter); square:
// b == a (their low k limbs the same). With both operands at least k limbs the short-product table of the rule's
// tuning picks the method (tuning.hpp mullo_entry); a shorter operand takes the routed full product of the parts. r
// disjoint from a and b. mullo_need quotes it.
void mullo(const exec &ex, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn, size_t k,
           bool square, const mul_rule &) noexcept;
mul_need mullo_need(size_t an, size_t bn, size_t k, bool square, const mul_rule &) noexcept;
// The same on the caller alone, a square when b == a (gates, the bench driver).
inline void mullo(const exec &ex, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                  size_t k, const tuning &tu = default_tuning()) noexcept {
    mullo(ex, r, a, an, b, bn, k, a == b, mul_rule{&tu, 1, false});
}

// The k x k low product by the method e at the top (its cross terms, for Mulders, by the table of the rule's tuning):
// what the tuner times. a and b have k limbs; square: b == a. With a team (rule.threads > 1) a Mulders entry whose
// full p x p product would be on the team takes the full product instead.
void mullo_by(const exec &ex, core::limb *r, const core::limb *a, const core::limb *b, size_t k, mullo_entry e,
              bool square, const mul_rule &) noexcept;
mul_need mullo_by_need(size_t k, mullo_entry e, bool square, const mul_rule &) noexcept;
inline void mullo_by(const exec &ex, core::limb *r, const core::limb *a, const core::limb *b, size_t k, mullo_entry e,
                     const tuning &tu) noexcept {
    mullo_by(ex, r, a, b, k, e, a == b, mul_rule{&tu, 1, false});
}

}  // namespace sbn4::plan
