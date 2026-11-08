// SPDX-License-Identifier: LGPL-3.0-or-later
// Bernoulli numbers (docs/design/special-gamma.md 4.1; docs/proofs/bernoulli.md).
//
// The table of B_n = N_n / D_n for the even n of [lo, hi], exactly: D_n by von Staudt–Clausen (the primes p with
// p - 1 | n), N_n = round(A_n D_n zeta(n)) with A_n = 2 n! / (2 pi)^n and zeta(n) = (1 - 2^-n)^-1 sum_{j odd} j^-n,
// the series run backwards over n (the zeta series' method, as FLINT's bernoulli_rev): the odd powers P_j = 2^F j^-n
// in fixed point on their own limbs, each step n -> n - 2 multiplied by j^2 and summed in one pass; the prefactor a
// mantissa, each step times (2 pi)^2 / (n (n - 1)); the limbs follow what N_n needs (every 16 steps). Every value's
// error is tracked (log2 ulps; a step's bound must stay below 1/4 of N_n's unit, else integrity), so N_n is certified.
// n <= 34 from a table. Blocks of n run on the team's ranks (each its own powers and prefactor from its top), so the
// table does not depend on the width.
//
// Contract 01: the caller holds the table (its storage, plan.table_bytes); 05: the query is pure and quotes exactly.
#pragma once
#include "common/plan_shape.hpp"
#include "common/status.hpp"
#include "gen/entries.hpp"
#include "team/exec.hpp"
#include <cstdint>

namespace sbn4::special {

using limb = uint64_t;

// status{unsupported, size_limit, bernoulli_limit_n}: hi beyond bernoulli_max_n (or lo > hi)
enum : uint32_t { bernoulli_limit_n = 525 };
static_assert(bernoulli_limit_n == spec::limit_bernoulli_n.id);
inline constexpr uint64_t bernoulli_max_n = uint64_t(1) << 20;

struct bernoulli_limits {
    uint64_t memory_bytes = 0;   // the value stack's bytes execution takes at most (0: no limit)
    unsigned threads = 1;        // the team's ranks execution uses at most
};

// One table entry: B_n = (-1)^(n/2 + 1) num / den (B_0 = 1: num = den = 1, its sign +), num and den magnitudes of
// num_len and den_len limbs at limbs + num_off and limbs + num_off + num_len.
struct bernoulli_entry {
    uint64_t num_off;
    uint32_t num_len, den_len;
};
// The table in the caller's storage: entry[(n - lo) / 2] for the even n of [lo, hi].
struct bernoulli_table {
    uint64_t lo = 0, hi = 0;
    const bernoulli_entry *entry = nullptr;
    const limb *limbs = nullptr;
};

// The plan value (a job plan, contract 05).
struct bernoulli_plan {
    uint64_t lo, hi;            // even, lo <= hi
    uint64_t table_bytes;       // the table's storage (entries, then limbs)
    uint64_t limbs;             // its limbs (num and den capacities)
    uint64_t pi_limbs;          // pi's limbs (the largest block's precision)
    uint64_t rank_frame;        // a rank's frame (the largest block's)
    uint64_t frame_bytes;       // the value stack execution takes (pi, its plan's frame, the ranks' frames)
    uint32_t threads;           // ranks
    uint32_t blocks;            // blocks of n (descending, equal estimated cost)
    int32_t guard;              // guard bits of the fixed point beyond N_n's bits
    uint32_t reserved;
};
SBN4_JOB_PLAN_SHAPE(bernoulli_plan, 72);

// The query: pure, no allocation. ok; insufficient (subject::memory_bytes, needed = the quote) below the limits'
// memory; unsupported (bernoulli_limit_n) for hi > bernoulli_max_n or lo > hi.
status bernoulli_query(uint64_t lo, uint64_t hi, const bernoulli_limits &, bernoulli_plan &) noexcept;
// The table into storage (plan.table_bytes, 8-byte aligned); e.stack plan.frame_bytes, e.team at least plan.threads
// ranks. ok, or integrity when a step's tracked error reaches 1/4 (the analysis would be wrong; contract 04).
status bernoulli_execute(const bernoulli_plan &, const exec &e, void *storage, bernoulli_table &out) noexcept;

}  // namespace sbn4::special
