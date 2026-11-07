// SPDX-License-Identifier: LGPL-3.0-or-later
// Common factors cancelled in the lower tree (docs/design/bsplit-gcd.md section 8, bsplit.md 3.8; y-cruncher's "GCD
// factorization" without a GCD). At a merge of L = [a, m) and R = [m, b), g = gcd(U_L, D_R) (the left numerator
// product prod R(j), the right denominator product prod Q(k)) divides both:
//     U = (U_L / g) U_R,  D = D_L (D_R / g),  T = T_L (D_R / g) + (U_L / g) T_R
// (the merge's three values each over g, so every ratio above stays). A leaf batch is a chain of one-term merges; its
// cancelled values are the uncancelled chain's over G = prod of its steps' g (each step divides its three values by its
// g, and a merge of values over G is the merge over G), so a chain runs uncancelled and divides by G once.
//
// The bookkeeping is by prime, not by term (2026-11-03; the term-major lists of the first version cost 50-300 ns a term):
//   - The tracked primes: the first odd primes (the constants' first), those that can cancel within a node of 2 span
//     terms only: p | R(j) = c j + e and p | Q(j + d) = a (j + d) + b need p | a c d + b c - a e, so primes past
//     max |a c d + b c - a e| over the factors' pairs and d < 2 span never cancel. Lanes of two widths (owner
//     2026-11-03): uint16 for the constants and the primes whose exponents a node may sum past a byte (about rows times
//     the factors' powers over p - 1 >= cancel_wide_sum), uint8 for the rest, groups of 32 and 64 lanes (a vector each),
//     at most series_tree::gcd_vectors vectors (default 4: 224 primes; measured 2026-11-03, bench/runs/2026-11-03_series
//     section 9: 8 vectors cut T 0.3-3.5 % more and cost more than that, on one rank and at 10^9 on 16).
//   - The exponent sieve: p^t | alpha k + beta exactly when k = -beta / alpha mod p^t (p not dividing alpha), so every
//     (prime power, factor) is an arithmetic progression of k; a hit adds the factor's power to that term's byte of the
//     prime, in Q's row or R's. No values, no divisions. Powers up to cancel_power_cap (an under-count above), a lane's
//     byte a term at most 255; the vectors add with saturation (a clamped U or D under-counts as well).
//   - The simulation: before a node of at most 2 span terms runs, the same tree is run on vectors (a lane a prime): U and
//     D of each leaf chain and merge, g = min(U_L, D_R) at each merge; the g's are recorded in the order the engine
//     meets them (post-order), which then divides by them: nothing per term but the rows' sieve.
//   - The divisions (cancel_div_many): one divisor's values together (a leaf's T, D, U; a merge's U_L, D_R), their
//     chains interleaved; a 64-bit kernel with the divisor in registers to cancel_small_bn limbs (IFMA's digit chain
//     is 2-4x slower there), core::bdiv_q_u52 to 32, longer g as factors of at most 32 limbs (cancel_expand).
// Powers of two are the values' exponents already (2 is never tracked); the constants' unfactored cofactors, the
// explicit first leaf and the primes past the lanes are left out: the vectors may under-count the values' exponents,
// never over-count, so g always divides.
#pragma once
#include "common/plan_shape.hpp"
#include "core/word.hpp"
#include "series/facts.hpp"

namespace sbn4::series {

inline constexpr uint32_t cancel_span = 256;           // the nodes merged with cancellation: at most 2 span terms
inline constexpr uint64_t cancel_min_terms = 16;       // a tree's factored terms from which it can cancel
inline constexpr unsigned cancel_max_vectors = 8;      // a vector's 64-byte groups at most (32 uint16 or 64 uint8 lanes)
inline constexpr unsigned cancel_lanes = 64 * cancel_max_vectors;   // tracked primes at most
inline constexpr unsigned cancel_vec_bytes = 64 * cancel_max_vectors;
inline constexpr uint32_t cancel_wide_sum = 100;      // a prime's expected exponent sum over a node from which it is wide
inline constexpr uint32_t cancel_power_cap = 4096;     // the sieve's prime powers up to this
// The rule (series_tree::gcd_rule; measured 2026-11-03 on this bookkeeping, bench/runs/2026-11-03_series): a tree
// cancels where its D can reach cancel_min_limbs (series_exact_room): the products' saving grows with the sizes, the
// bookkeeping is a fixed cost a term. One rank alone, cancelling against not on nodes of 2^14 .. 2^19 terms: pi (about
// 1.8 limbs of D a term) 1.08, 0.99, 0.96, 0.95, 0.93; log 2 (1.1) 1.06, 0.97, 0.94, 0.89, 0.85; Catalan (2.0) 1.00,
// 0.94, 0.91, 0.88, 0.86; zeta(3) (6) 0.93, 0.86, 0.85, 0.83, 0.82: even from 70-130K limbs; loaded (fork parts on 16
// ranks) from smaller trees still.
inline constexpr uint64_t cancel_min_limbs = uint64_t(1) << 17;

// Whether F can cancel at all (the common recipe, linear factors in Q and R).
inline bool series_cancels(const series_facts &F) noexcept {
    return F.kind == recipe::common && F.term.Q.nf && F.term.R.nf;
}

// One progression of the exponent sieve: k = root mod m adds `power` to the prime's byte of Q's row (side 0) or R's.
struct cancel_prog {
    uint32_t m, root;
    uint16_t lane;
    uint8_t power, side;
};

// A vector: its w16 uint16 lanes (2 w16 bytes), then its w8 uint8 lanes; a row of the sieve: a byte per lane, the
// wide lanes first (lanes = w16 + w8 bytes a term).
struct cancel_plan {
    uint32_t w16, w8;                        // the lanes of each width: multiples of 32 and 64
    uint32_t lanes;                          // w16 + w8: a row's bytes
    uint32_t vec_bytes;                      // 2 w16 + w8: a vector's
    uint32_t primes;                         // the tracked primes (unused lanes: prime 1, exponent 0)
    uint32_t prime[cancel_lanes];            // by lane (the wide ones first)
    uint16_t qconst[cancel_lanes], rconst[cancel_lanes];   // the constants' exponents a term (wide lanes only)
    uint32_t reserved0;
    uint64_t word_power[cancel_lanes];       // prime^word_exp: the largest power in a word (cancel_expand's)
    uint8_t word_exp[cancel_lanes];
    uint32_t nforms, reserved1;
    uint64_t alpha[2 * max_factors];
    int64_t beta[2 * max_factors];
    uint8_t pq[2 * max_factors], pr[2 * max_factors];      // each form's power in Q and in R
    uint64_t largest[2 * max_factors];
    uint32_t progressions, reserved2;
    uint64_t k0, k1;                         // the factored terms
    uint32_t span, reserved3;
    uint64_t bound;                          // max |a c d + b c - a e|: no prime past it cancels
    uint64_t table_bytes;                    // cancel_prepare's storage: the progressions
    uint64_t feed_bytes;                     // one feed: its next hits
    uint32_t rows;                           // a cancelling node's terms at most (2 span)
    uint32_t reserved4;
};
SBN4_JOB_PLAN_SHAPE(cancel_plan, 9632);   // a job plan (contract 05, 07)

// The plan for the factored terms [k0, k1) of F, nodes of at most 2 span terms merged with cancellation, vectors of at
// most `vectors` groups (1 .. cancel_max_vectors): false where
// nothing can cancel (series_cancels; fewer than cancel_min_terms terms; no tracked prime).
bool cancel_query(const series_facts &, uint64_t k0, uint64_t k1, uint32_t span, unsigned vectors, cancel_plan &) noexcept;

// The progressions into storage (plan.table_bytes, 8-byte aligned); immutable afterwards, read by every feed.
const cancel_prog *cancel_prepare(const cancel_plan &, void *storage) noexcept;

// A feed on the terms from `from` (storage: plan.feed_bytes, 8-byte aligned), read in increasing runs.
struct cancel_feed;
cancel_feed *cancel_open(const cancel_plan &, const cancel_prog *, uint64_t from, void *storage) noexcept;
// The rows of the next n terms (n <= plan.rows): eq, er of n x plan.lanes bytes each (term-major), every byte the
// term's exponent of the lane's prime in Q, in R (the constants not included).
void cancel_rows(cancel_feed *, uint32_t n, uint8_t *eq, uint8_t *er) noexcept;
// (cancel_chain, cancel_merge, cancel_any and cancel_expand are the target's: series/cancel/avx512/vectors.cpp;
// docs/design/layout.md 4.3.)

// Vectors (plan.vec_bytes each, 64-byte aligned; sums with saturation). A chain over n consecutive terms (rows eq, er;
// the first `skip` of them unfactored: zero, no constants): its U, D (R and Q summed less the steps' cancellation) and
// G (the steps' g summed).
void cancel_chain(const cancel_plan &, const uint8_t *eq, const uint8_t *er, uint32_t n, uint32_t skip, uint8_t *u,
                  uint8_t *d, uint8_t *g) noexcept;
// A merge: g = min(ul, dr), u = ul + ur - g, d = dl + dr - g (u, d may be ur's, dr's); whether g is nonzero.
bool cancel_merge(const cancel_plan &, const uint8_t *ul, const uint8_t *dl, const uint8_t *ur, const uint8_t *dr,
                  uint8_t *u, uint8_t *d, uint8_t *g) noexcept;
// Whether g is nonzero.
bool cancel_any(const cancel_plan &, const uint8_t *g) noexcept;
// prod prime[i]^g[i] as factors of at most cancel_chunk_limbs limbs (the exact division's longest fast divisor),
// one after another from out (room: the product's limbs plus 2): their count (at most cancel_max_chunks, the last
// one longer where more would be needed), each one's limbs in len; a zero g: one factor 1.
inline constexpr uint32_t cancel_chunk_limbs = 32;
inline constexpr unsigned cancel_max_chunks = 64;
unsigned cancel_expand(core::limb *out, const cancel_plan &, const uint8_t *g, uint32_t *len) noexcept;

// u[0 .. n) /= d in place, d odd and dividing it (Hensel's exact division a limb at a time); the top zero limbs trimmed:
// the new length.
inline uint64_t cancel_divexact(core::limb *u, uint64_t n, core::limb d) noexcept {
    core::limb inv = (3 * d) ^ 2;
    for (int i = 0; i < 4; ++i) inv *= 2 - d * inv;
    core::limb borrow = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const core::limb s = u[i], x = s - borrow, q = x * inv;
        u[i] = q;
        borrow = core::limb((unsigned __int128)q * d >> 64) + (s < borrow);
    }
    while (n && !u[n - 1]) --n;
    return n;
}

// u[0 .. n) /= g[0 .. m) in place (g odd, dividing u, m <= n): Hensel's exact division (core/bdiv.hpp); the new length.
uint64_t cancel_div(core::limb *u, uint64_t n, const core::limb *g, uint64_t m) noexcept;
// The same for k = 1 .. 3 values of one divisor (u[j][0 .. n[j]), distinct; n[j] = 0: a zero, left), their chains
// interleaved (each limb's or digit's step is latency-bound: two or three take about one's time); the new lengths in n.
// Divisors of 2 .. cancel_small_bn limbs: a 64-bit schoolbook with the divisor and the remainder's window in registers
// (about 9 cycles a limb a chain; core::bdiv_q_u52's digit chain takes about 20); longer ones up to 32 limbs: that.
inline constexpr uint64_t cancel_small_bn = 8;
void cancel_div_many(core::limb *const *u, uint64_t *n, unsigned k, const core::limb *g, uint64_t m) noexcept;

}  // namespace sbn4::series
