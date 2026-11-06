// SPDX-License-Identifier: LGPL-3.0-or-later
// The trig basis (plan/ftrig.hpp; docs/proofs/fp-trig.md 17-19; owner 2026-11-06: "我觉得还是类似exp/log一样，可以做个带
// 显示存表的接口"): the angles theta_j = 2 arg(pi_j) of the first n Gaussian primes up to units and conjugates (pi_0 = 1 +
// i: theta_0 = pi / 2; then a_j + i b_j, a_j > b_j > 0, by the primes N_j = a_j^2 + b_j^2 = 1 mod 4: 5, 13, 17, 29, ...)
// and the lattice levels of the reduction by them, into one flat block the caller holds (plan::fp_trig_basis_open
// views it; the build is deterministic: the same n and k give the same bytes).
//   - the rows: 2 atan(b_j / a_j) by the planned atan at L + 1 limbs (plan::fp_trig_angle), L = k + 8 (within 2 units
//     of B^-L; pi / 2's row also serves the reduction's WR <= L - 1);
//   - the levels: exp's (series/basis_lattice.hpp: LLL on (omega c, 2^sigma sum_j c_j theta_j), sigma = 8, 16, ...)
//     to where a nearest-plane vector's weight sum_(j >= 1) |c_j| log2 N_j (the bits of N = |A|^2) passes
//     min(64 fp_trig_basis_wfac (k + 2), plan::fp_exp_basis_wcap).
// The build's cost: n atans at L + 1 limbs.
#pragma once
#include "common/plan_shape.hpp"
#include "plan/ftrig.hpp"
#include "series/plan.hpp"

namespace sbn4::series {

struct trig_basis_plan {
    unsigned n;              // the first n Gaussian primes
    uint32_t levels;         // the lattice levels
    int64_t k;               // the result limbs it serves (sin, cos, atan: working limbs to L - 3)
    int64_t L;               // the angles' fraction limbs (k + 8)
    int64_t wmax;            // the weight the levels reach
    uint64_t bytes;          // the block's size
    uint64_t frame_bytes;    // value-stack bytes the build takes at most
    uint32_t threads;        // the team the angles' products run on
    uint32_t reserved;
};
SBN4_PLAN_SHAPE(trig_basis_plan, plan_bytes_single);

// The query (pure, no allocation): ok; unsupported (subject::size_limit) for n outside [1,
// plan::fp_exp_basis_primes_max] or k outside [1, plan::fp_trig_kmax()]; insufficient (subject::memory_bytes,
// needed = the quote) below the limits' memory.
status trig_basis_query(unsigned n, int64_t k, const series_limits &, trig_basis_plan &) noexcept;
// out (plan.bytes, 64-byte aligned) = the basis; e.stack plan.frame_bytes of room (rewound), e.team plan.threads ranks
// (none for 1). Never fails. Then plan::fp_trig_basis_open(out, plan.bytes, view).
void trig_basis_build(const trig_basis_plan &, const exec &e, void *out) noexcept;

}  // namespace sbn4::series
