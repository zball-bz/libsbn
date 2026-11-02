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
//   - The tracked primes: the first odd primes (at most cancel_lanes, the constants' among them), those that can cancel
//     within a node of 2 span terms only: p | R(j) = c j + e and p | Q(j + d) = a (j + d) + b need p | a c d + b c - a e,
//     so primes past max |a c d + b c - a e| over the factors' pairs and d < 2 span never cancel (bench/runs/
//     2026-11-02_loaded: pi's primes to 1000 give 16.8 of its 17.4 % smaller nodes).
//   - The exponent sieve: p^t | alpha k + beta exactly when k = -beta / alpha mod p^t (p not dividing alpha), so every
//     (prime power, factor) is an arithmetic progression of k; a hit adds the factor's power to that term's byte of the
//     prime, in Q's row or R's. No values, no divisions. Powers up to cancel_power_cap (an under-count above), a lane's
//     byte a term at most 255; the vectors add with saturation (a clamped U or D under-counts as well).
//   - The simulation: before a node of at most 2 span terms runs, the same tree is run on vectors (uint16 lanes, one a
//     prime): U and D of each leaf chain and merge, g = min(U_L, D_R) at each merge; the g's are recorded in the order the
//     engine meets them (post-order), which then divides by them: nothing per term but the rows' sieve.
// Powers of two are the values' exponents already (2 is never tracked); the constants' unfactored cofactors, the
// explicit first leaf and the primes past the lanes are left out: the vectors may under-count the values' exponents,
// never over-count, so g always divides.
#pragma once
#include "core/word.hpp"
#include "series/facts.hpp"

namespace sbn4::series {

inline constexpr uint32_t cancel_span = 256;           // the nodes merged with cancellation: at most 2 span terms
inline constexpr uint64_t cancel_min_terms = 16;       // a tree's factored terms from which it can cancel
inline constexpr unsigned cancel_lanes = 128;          // tracked primes at most (four vectors of 32 uint16 lanes)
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

struct cancel_plan {
    uint32_t lanes;                          // a multiple of 32
    uint32_t primes;                         // the tracked primes (lanes past them: prime 1, exponent 0)
    uint32_t prime[cancel_lanes];
    uint16_t qconst[cancel_lanes], rconst[cancel_lanes];   // the constants' exponents a term
    uint32_t nforms;
    uint64_t alpha[2 * max_factors];
    int64_t beta[2 * max_factors];
    uint8_t pq[2 * max_factors], pr[2 * max_factors];      // each form's power in Q and in R
    uint64_t largest[2 * max_factors];
    uint32_t progressions;
    uint64_t k0, k1;                         // the factored terms
    uint32_t span;
    uint64_t bound;                          // max |a c d + b c - a e|: no prime past it cancels
    uint64_t table_bytes;                    // cancel_prepare's storage: the progressions
    uint64_t feed_bytes;                     // one feed: its next hits
    uint32_t rows;                           // a cancelling node's terms at most (2 span)
};

// The plan for the factored terms [k0, k1) of F, nodes of at most 2 span terms merged with cancellation: false where
// nothing can cancel (series_cancels; fewer than cancel_min_terms terms; no tracked prime).
bool cancel_query(const series_facts &, uint64_t k0, uint64_t k1, uint32_t span, cancel_plan &) noexcept;

// The progressions into storage (plan.table_bytes, 8-byte aligned); immutable afterwards, read by every feed.
const cancel_prog *cancel_prepare(const cancel_plan &, void *storage) noexcept;

// A feed on the terms from `from` (storage: plan.feed_bytes, 8-byte aligned), read in increasing runs.
struct cancel_feed;
cancel_feed *cancel_open(const cancel_plan &, const cancel_prog *, uint64_t from, void *storage) noexcept;
// The rows of the next n terms (n <= plan.rows): eq, er of n x plan.lanes bytes each (term-major), every byte the
// term's exponent of the lane's prime in Q, in R (the constants not included).
void cancel_rows(cancel_feed *, uint32_t n, uint8_t *eq, uint8_t *er) noexcept;

// Vectors (plan.lanes uint16 each). A chain over n consecutive terms (rows eq, er; the first `skip` of them unfactored:
// zero, no constants): its U, D (R and Q summed less the steps' cancellation) and G (the steps' g summed).
void cancel_chain(const cancel_plan &, const uint8_t *eq, const uint8_t *er, uint32_t n, uint32_t skip, uint16_t *u,
                  uint16_t *d, uint16_t *g) noexcept;
// A merge: g = min(ul, dr), u = ul + ur - g, d = dl + dr - g (u, d may be l's); whether g is nonzero.
bool cancel_merge(uint32_t lanes, const uint16_t *ul, const uint16_t *dl, const uint16_t *ur, const uint16_t *dr,
                  uint16_t *u, uint16_t *d, uint16_t *g) noexcept;
// out[0 .. ) = prod prime[i]^g[i]: its limbs (room: the product's, at least 1; 1 for a zero g).
uint64_t cancel_expand(core::limb *out, const cancel_plan &, const uint16_t *g) noexcept;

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

}  // namespace sbn4::series
