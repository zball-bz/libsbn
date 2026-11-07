// SPDX-License-Identifier: LGPL-3.0-or-later
// The partition number p(n) (docs/design/partitions.md; a job of contract 05/07, the first one).
//
// p(n) = sum_{k <= N} t_k + R(n, N), t_k = 4 / (24 n - 1) sqrt(3 / k) A_k(n) U(C / k), U(x) = cosh x - sinh x / x,
// C = (pi / 6) sqrt(24 n - 1) (Hardy, Ramanujan, Rademacher; Johansson 2012). Each term is computed in fp within a
// proven absolute error, rounded to the grid 2^-e and added as an exact integer: the sum's midpoint is exact and
// independent of the order and the team's width, its radius (the terms' bounds, the roundings and Rademacher's
// truncation bound, docs/proofs/partitions.md) is fixed at query time; p(n) is the nearest integer, and the run checks
// that the midpoint lies within the radius of it (owner 2026-11-07: the ball as midpoint plus proven radius).
//
// Phases: A the shared values (pi by the constants engine, sqrt(24 n - 1), C, 1 / C, the four prefactors); B the large
// terms one after the other, their products on the team; C the rest on the team's ranks, k in chunks taken in turn,
// k factored by the polynomial sieve (nt/poly_sieve.hpp), A_k(n) by nt/hrr.hpp, each rank its own accumulator.
// n <= pn_small_max: the recurrence of Euler's pentagonal numbers in 128-bit integers.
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

inline constexpr uint64_t pn_small_max = 1000;   // p(1000) < 2^105
inline constexpr uint64_t pn_sieve_min = 1u << 16;   // phase C factors k by the sieve above this many terms, else by trial

struct pn_limits {
    uint64_t memory_bytes = 0;   // the value stack's bytes the run takes at most (0: no limit)
    unsigned threads = 1;        // the team's ranks the run uses at most
};

// The plan value (a job plan: contract 05 "作业计划", its shape by contract 07; asserted at its size).
struct pn_plan {
    uint64_t n_lo, n_hi;     // n
    uint64_t N;              // terms k = 1 .. N
    uint64_t kb;             // phase B: k = 1 .. kb
    uint64_t limbs;          // p(n)'s room
    uint64_t acc_limbs;      // phase B's accumulator (the integer sum times 2^e)
    uint64_t rank_acc_limbs; // a rank's accumulator in phase C
    int64_t e;               // the sum's fraction bits
    int64_t T;               // a term's error pieces: 2^T each (T = -e - 6)
    int64_t l1;              // log2 of the first term's bound (M U at k = 1), rounded up
    int64_t leps_pi, leps_s, leps_c, leps_ci, leps_g;   // the shared values' errors
    uint64_t chunk_min;      // phase C chunks: max(chunk_min, k / 32) terms
    uint64_t root_max;       // terms k <= root_max (within phase B) take exp(C / k) = exp(C)^(1/k)
    int64_t leps_e1;         // exp(C)'s error then
    uint64_t frame_bytes;    // the value stack the run takes (an upper bound)
    uint64_t rank_frame;     // a rank's frame in phase C
    uint64_t sieve_bytes, cursor_bytes;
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

// The query: pure, no allocation. ok; insufficient (subject::memory_bytes, needed = the quote) below the limits'
// memory; unsupported for n beyond the methods' range (the exp's 2^22 limbs today: limit fp_exp_limbs).
status pn_query(u128 n, const pn_limits &, pn_plan &) noexcept;
// out (plan.limbs) = p(n); e.stack plan.frame_bytes, e.team plan.threads ranks. ok, or integrity when the midpoint is
// not within the radius of an integer (the error analysis would be wrong; contract 04).
status pn_execute(const pn_plan &, const exec &e, limb *out, pn_report &) noexcept;

}  // namespace sbn4::partitions
