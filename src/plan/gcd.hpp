// SPDX-License-Identifier: LGPL-3.0-or-later
// The GCD on the products (docs/design/gcd.md sections 4 and 8). To core::gcd::small_max limbs (or an operand of at
// most two limbs) the small GCD (core/gcd/small.hpp) without a frame; above, GNU MP's structure through libsbn v3: an
// unbalanced pair's first remainder by the division (plan/div.hpp), then while the pair is above gcd_finish limbs the
// HGCD of its top half and that matrix's inverse on the whole pair (or one exact division step where the HGCD makes no
// progress), then the small GCD. The HGCD: Lehmer head matrices to gcd_leaf limbs, above two half-size recursions,
// the matrices adjusting the low parts and composed by products (mul_by_rule).
//
// Storage (contract 05: the query is pure and quotes exactly, execution never fails): the recursion's takes are quoted
// at each depth's size bound (a node at depth k has at most n_k limbs, n_{k+1} = ceil(n_k / 2)); every product site
// has a slot quoted at its shape bound, need included. A product whose own need exceeds its slot (the routes' needs
// are not monotone in the shape) runs at the slot's shape on zero-padded copies, which the slot holds. A long
// quotient's division takes plan::fdiv_residue where the frame's room holds its plan, else the schoolbook.
#pragma once
#include "core/gcd/small.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"

namespace sbn4::plan {

// The switches (v3's measured, experiments/results/gcd_hgcd: leaf 48 +0.6 %, 192 +5.1 %; finish 1024 within 1 %).
inline constexpr size_t gcd_leaf = 96, gcd_finish = 768;
// The one-call path without a frame: either operand at most two limbs, or both at most this.
inline constexpr size_t gcd_small_max = core::gcd::small_max;

enum class gcd_method : uint8_t {
    small = 0,   // core::gcd::gcd_small (no frame)
    hgcd = 1,    // the HGCD loop above
};

// The plan value (contract 05: typed, fixed size, every byte defined).
struct gcd_plan {
    uint64_t na, nb;               // as queried (top limbs nonzero)
    uint64_t frame_bytes;          // value-stack bytes execution takes: an exact upper bound, alignment included
    uint64_t worker_stack_bytes;   // the stack every team worker needs (0 without a team)
    uint32_t threads;              // the widest team the products may use
    uint16_t leaf, finish;         // the switches (gates force smaller ones)
    uint8_t method;                // gcd_method
    uint8_t reserved[7];
};
static_assert(std::is_trivially_copyable_v<gcd_plan>);

// The query (contracts 02, 05): pure, no allocation. a, b of na, nb >= 1 limbs, top limbs nonzero. ok; insufficient
// (subject::memory_bytes, needed = the quote) when limits.memory_bytes is below it; unsupported beyond the products.
// gcd_query_forced: the method and the switches forced (gates; hgcd at any size, leaf >= 4, finish >= 8).
status gcd_query(size_t na, size_t nb, const mul_limits &, gcd_plan &, const tuning &tu = default_tuning()) noexcept;
status gcd_query_forced(size_t na, size_t nb, gcd_method, size_t leaf, size_t finish, const mul_limits &, gcd_plan &,
                        const tuning &tu = default_tuning()) noexcept;

// g = gcd(a, b) by the plan, its limbs returned: a, b of the queried limbs; g has room for min(na, nb) limbs and
// overlaps neither. e.stack has plan.frame_bytes of room (rewound before return), e.team at least plan.threads ranks
// when it is above 1. Never fails.
size_t gcd_execute(const gcd_plan &, const exec &e, core::limb *g, const core::limb *a, const core::limb *b,
                   const tuning &tu = default_tuning()) noexcept;

// One call (api/gcd.hpp): a, b of any na, nb limbs (top zeros allowed; gcd(0, 0) = 0, gn = 0); g has room for
// min(na, nb) limbs when both are nonzero, else max(na, nb). The small GCD without a frame (machine stack), above by the
// query with e.stack's room and the team's width. Fails only as the query does (g untouched).
status gcd_one(const exec &e, core::limb *g, size_t &gn, const core::limb *a, size_t na, const core::limb *b,
               size_t nb, const tuning &tu = default_tuning()) noexcept;

}  // namespace sbn4::plan
