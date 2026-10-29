// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer square root by fsqrt_residue (docs/design/sqrt.md; owner 2026-10-29: the root on the division's pattern). a
// (na limbs, top limb nonzero), m = ceil(na / 2): s = floor(sqrt(a)) of m limbs from the fp square root at m + 1 limbs,
// one guard limb below the integer grid (plan/residue.hpp guard_settle); the residue a - s^2 only where the caller wants
// it or the guard limb cannot decide the floor (sqrt(a) within guard_margin / B of an integer), as a square mod B^(m + 1)
// (plan/fold.hpp mullo) or on a ring of at least m + 1 limbs. Contract 05: the query is pure and quotes exactly,
// execution never fails. Callers use api/sqrt.hpp.
#pragma once
#include "plan/fp.hpp"
#include "plan/residue.hpp"

namespace sbn4::plan {

// What the caller wants besides s = floor(sqrt(a)).
enum class root_want : uint8_t {
    root = 0,        // s only: the residue only where the guard limb cannot decide
    remainder = 1,   // s and r = a - s^2, 0 <= r <= 2 s
    exact = 2,       // a is a square (the caller's promise): s = sqrt(a), the nearest integer to the estimate, no residue
};

enum class sqrt_method : uint8_t {
    word = 0,     // na <= 2: the double root and one Newton step on the 128-bit value
    single = 1,   // the fp square root at m + 1 limbs (its route), one residue of m + 1 limbs
};

// The residue's rule: the square mod B^(m + 1) below sqrt_ring_min limbs, above it a PQ16 ring of at least m + 1 limbs
// where a shape runs it, else from sqrt_ntt48_ring_min an NTT48 Flat ring (the division's thresholds until probed).
inline constexpr size_t sqrt_ring_min = 384, sqrt_ntt48_ring_min = 16384;

// The plan value (contract 05: typed, fixed size, every byte defined).
struct sqrt_plan {
    uint64_t na;              // as queried
    uint64_t frame_bytes;     // value-stack bytes execution takes: an exact upper bound, alignment included
    uint32_t threads;         // the widest team the products may use
    uint8_t method;           // sqrt_method
    uint8_t want;             // root_want
    uint8_t reserved[2];
    residue_plan res;         // the residue's product (single; exact: none)
};
static_assert(std::is_trivially_copyable_v<sqrt_plan>);

// The method the dispatch gives (na >= 1).
sqrt_method sqrt_method_for(size_t na) noexcept;

// The query (contracts 02, 05): pure, no allocation. a of na >= 1 limbs, its top limb nonzero. ok; insufficient
// (subject::memory_bytes, needed = the quote) when limits.memory_bytes is below the quote; unsupported as the products.
// sqrt_query_method: one method, forced (gates, the bench; single at any na); residue -1 the rule's residue, 0 low, 1 a
// ring (low where neither a PQ16 shape nor, from sqrt_ntt48_ring_min limbs, an NTT48 ring runs it).
status sqrt_query(size_t na, root_want, const mul_limits &, sqrt_plan &, const tuning &tu = default_tuning()) noexcept;
status sqrt_query_method(size_t na, root_want, sqrt_method, const mul_limits &, sqrt_plan &,
                         const tuning &tu = default_tuning(), int residue = -1) noexcept;

// s[0 .. m) = floor(sqrt(a)) and, for root_want::remainder, r[0 .. m + 1) = a - s^2, by the plan: a of the queried limbs
// (its top limb nonzero); s, r overlap neither each other nor a; r may be null otherwise. e.stack has plan.frame_bytes of
// room (rewound before return), e.team at least plan.threads ranks when it is above 1. Never fails. exact: a is a square
// (else s is unspecified).
void sqrt_execute(const sqrt_plan &, const exec &e, core::limb *s, core::limb *r, const core::limb *a,
                  const tuning &tu = default_tuning()) noexcept;

// One call (api/sqrt.hpp): a of any na >= 1 limbs (top zeros allowed), s of ceil(na / 2) limbs, r of ceil(na / 2) + 1;
// the word method without a frame, the other by the query with the frame's room and the team's width. Fails only as the
// query does (s, r untouched).
status fsqrt_residue(const exec &e, core::limb *s, core::limb *r, const core::limb *a, size_t na, root_want,
                     const tuning &tu = default_tuning()) noexcept;

// What a plan runs.
struct sqrt_info {
    sqrt_method method;
    residue_kind residue;
    uint64_t ring;
};
sqrt_info sqrt_describe(const sqrt_plan &) noexcept;
const char *sqrt_method_name(sqrt_method) noexcept;   // "word", "single"

}  // namespace sbn4::plan
