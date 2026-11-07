// SPDX-License-Identifier: LGPL-3.0-or-later
// The partition number p(n) (docs/design/partitions.md; a job of contract 05/07, the first one).
//
// p(n) = sum_{k <= N} t_k + R(n, N), t_k = 4 / (24 n - 1) sqrt(3 / k) A_k(n) U(C / k), U(x) = cosh x - sinh x / x,
// C = (pi / 6) sqrt(24 n - 1) (Hardy, Ramanujan, Rademacher; Johansson 2012). Each term is computed within a proven
// absolute error, rounded to the grid 2^-e and added as an exact integer: the sum's midpoint is exact and independent
// of the order and the team's width, its radius (the terms' bounds, the roundings and Rademacher's truncation bound,
// docs/proofs/partitions.md) is fixed at query time; p(n) is the nearest integer, and the run checks that the midpoint
// lies within the radius of it (owner 2026-11-07: the ball as midpoint plus proven radius).
//
// Phases: A the shared values in fixed point (pi by the constants engine, C, 1 / C, sqrt 3, sqrt 2, exp(C) for the
// roots, the small prefactors); B the terms of more than pn_small_limbs work limbs in fixed point on planned shapes: the
// large ones (more than pn_team_limbs) one after the other, their products on the team, the mid ones on the team's ranks
// (each rank its own frame, products through one slot, exp, root and trig at class limbs: a bound metered once); C the
// rest on the ranks with the fp kernels inline (no frame); the ranks take k in chunks in turn, the small terms' factored
// by the polynomial sieve (nt/poly_sieve.hpp) or by trial division, A_k(n) by nt/hrr.hpp, each rank its own accumulator. n <= pn_small_max: Euler's pentagonal recurrence in 128-bit
// integers. The quote is the run's own high-water mark, metered by the same code (partitions/fixed.hpp): exact; the
// budget ladder halves the team's width.
#pragma once
#include "common/f64.hpp"
#include "common/plan_shape.hpp"
#include "common/status.hpp"
#include "core/fp/format.hpp"
#include "team/exec.hpp"
#include <cstdint>

namespace sbn4::partitions {

using limb = uint64_t;
using u128 = unsigned __int128;

inline constexpr uint64_t pn_small_max = 1000;        // p(1000) < 2^105
inline constexpr uint64_t pn_sieve_min = 1u << 16;    // phase C factors k by the sieve above this many terms
inline constexpr int64_t pn_small_limbs = 160;        // phase C: terms of at most this many work limbs (inline fp)
inline constexpr uint64_t pn_root_max = 4096;         // phase B's terms k <= this take exp(C)^(1/k)
inline constexpr int64_t pn_team_limbs = int64_t(1) << 15;   // phase B's large terms: more work limbs than this (their
                                                             // products on the team); the mid terms run on the ranks

struct pn_limits {
    uint64_t memory_bytes = 0;   // the value stack's bytes the run takes at most (0: no limit)
    unsigned threads = 1;        // the team's ranks the run uses at most
    int64_t team_limbs = 0;      // phase B's large terms: more work limbs than this (0: pn_team_limbs; gates, probes)
};

// The plan value (a job plan: contract 05 "作业计划", its shape by contract 07; asserted at its size).
struct pn_plan {
    uint64_t n_lo, n_hi;     // n
    uint64_t N;              // terms k = 1 .. N
    uint64_t kb;             // phase B: k = 1 .. kb (fixed point)
    uint64_t kbt;            // its large terms k = 1 .. kbt one after the other (team products); kbt + 1 .. kb on the ranks
    uint64_t root_max;       // phase B's terms k <= root_max by roots of exp(C)
    uint64_t limbs;          // p(n)'s room
    uint64_t acc_limbs;      // the accumulator (the integer sum times 2^e)
    uint64_t rank_acc_limbs; // a rank's accumulator in phase C
    int64_t e;               // the sum's fraction bits
    int64_t T;               // a term's error: below 2^T (T = -e - 6)
    int64_t wc;              // phase C's work limbs at most
    // the shared values' fraction limbs: C (one integer limb), 1 / C, pi's kept part, sqrt 3 and sqrt 2, the small
    // prefactors; exp(C)'s leps
    uint64_t fc, fci, fpk, fr, fqs;
    int64_t leps_e1;
    uint64_t rank_frame;     // a rank's frame in phase C (a bound: the inline terms' takes and cospi's, the mid terms')
    uint64_t sieve_bytes, cursor_bytes;
    uint64_t frame_bytes;    // the value stack the run takes: its metered high-water mark
    f64 radius;              // the proven bound on |sum - p(n)| (Rademacher's R plus the terms' and roundings')
    f64 r_bound;             // Rademacher's bound alone
    uint32_t threads, small; // ranks; small: n <= pn_small_max (no series)
    uint32_t sieve, reserved;// phase C: k factored by the polynomial sieve (else by trial division)
};
SBN4_JOB_PLAN_SHAPE(pn_plan, 208);

// What a run reports.
struct pn_report {
    f64 distance;            // |midpoint - p(n)| (the check: at most the radius)
    f64 radius;
    uint64_t terms_nonzero;  // terms with A_k(n) != 0
    uint64_t limbs;          // p(n)'s limbs (normalized)
    uint64_t ns_shared, ns_big, ns_rest, ns_pi;   // the phases' wall time (phase A, its pi alone, B, C; CLOCK_MONOTONIC)
};

// The query: pure, no allocation. ok; insufficient (subject::memory_bytes, needed = the last ladder step's quote)
// below the limits' memory; unsupported for n beyond the exp's range for exp(C) (fp_exp_limbs, 2^30 limbs: n to about
// 3.4e20) or a sub-plan's range (101).
status pn_query(u128 n, const pn_limits &, pn_plan &) noexcept;
// The largest n pn_query takes (above: unsupported, fp_exp_limbs; about 3.4e20)
u128 pn_n_max() noexcept;
// out (plan.limbs) = p(n); e.stack plan.frame_bytes, e.team at least plan.threads ranks. ok, or integrity when the
// midpoint is not within the radius of an integer (the error analysis would be wrong; contract 04).
status pn_execute(const pn_plan &, const exec &e, limb *out, pn_report &) noexcept;

}  // namespace sbn4::partitions
