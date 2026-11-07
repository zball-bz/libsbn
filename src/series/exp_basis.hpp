// SPDX-License-Identifier: LGPL-3.0-or-later
// exp's basis (plan/fexp.hpp; docs/proofs/fp-exp.md 21-23; owner 2026-11-05: "增加基对象的接口吧。最好可以生成存放、
// 使用任意n素数的基"): the logs of the first n primes and the lattice levels of the reduction by them, into one flat
// block the caller holds (plan::fp_exp_basis_open views it; any copy of its bytes is the same basis; the build is
// deterministic: the same n and k give the same bytes).
//   - the logs: n pairs u / v whose exponent vectors over the n primes are independent: to 25 primes (97) the
//     generated cheapest basis (series/gen/exp_basis_pairs.hpp), each prime above 97 by the cheapest relation taking it
//     out (series/logn.hpp log_prime_relations: its other primes smaller); each log(u / v) by the constant layer
//     (Zuniga's series or 2 acoth, the cost model's choice); the first min(n, 25) logs by the exact rational inverse
//     of the pairs' exponents, the others by substitution; guard limbs for the inverse's growth;
//   - the levels: LLL (delta 0.99; doubles for Gram-Schmidt, exact integer coefficients and exact residuals) on the
//     vectors (omega c, 2^sigma sum_j c_j log p_j), sigma = 8, 16, ..., each level from the last one's basis, to where
//     a nearest-plane vector's weight passes the weight the basis serves (min(64 (k + 2), plan::fp_exp_basis_wcap)).
// The build's cost: n series at the logs' precision (each about 1.3 e, bench/runs/2026-11-05_exp_burst README 8) and
// n min(n, 25) products of a limb vector by a word.
#pragma once
#include "common/plan_shape.hpp"
#include "plan/fexp.hpp"
#include "series/constant.hpp"

namespace sbn4::series {

struct exp_basis_plan {
    unsigned n;              // the first n primes
    uint32_t levels;         // the lattice levels
    int64_t k;               // exp's limbs it serves
    int64_t L;               // the logs' fraction limbs
    int64_t leps;            // the pairs' series bound (2^leps absolute)
    int64_t wmax;            // the weight the levels reach
    uint64_t bytes;          // the block's size
    uint64_t frame_bytes;    // value-stack bytes the build takes at most
    uint32_t threads;        // the team the series run on
    uint32_t reserved;
};
SBN4_PLAN_SHAPE(exp_basis_plan, plan_bytes_single);

// The query (pure, no allocation): ok; unsupported (subject::size_limit) for n outside [1,
// plan::fp_exp_basis_primes_max] or k outside [1, plan::fp_exp_basis_kmax()]; insufficient (subject::memory_bytes,
// needed = the quote) below the limits' memory.
status exp_basis_query(unsigned n, int64_t k, const series_limits &, exp_basis_plan &) noexcept;
// out (plan.bytes, 64-byte aligned) = the basis; e.stack plan.frame_bytes of room (rewound), e.team plan.threads ranks
// (none for 1). Never fails. Then plan::fp_exp_basis_open(out, plan.bytes, view).
void exp_basis_build(const exp_basis_plan &, const exec &e, void *out) noexcept;

}  // namespace sbn4::series
