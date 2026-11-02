// SPDX-License-Identifier: LGPL-3.0-or-later
// Common factors cancelled in the lower tree (docs/design/bsplit-gcd.md section 8, bsplit.md 3.8; y-cruncher's "GCD
// factorization" without a GCD). At a merge of L = [a, m) and R = [m, b), g = gcd(U_L, D_R) (the left numerator
// product prod R(j), the right denominator product prod Q(k)) divides both:
//     U = (U_L / g) U_R,  D = D_L (D_R / g),  T = T_L (D_R / g) + (U_L / g) T_R
// (the merge's three values each over g, so every ratio above stays). g comes from factorizations, not from a GCD: the
// polynomial value sieve (sieve/poly_sieve.hpp) gives the linear factors' values at each k as primes and exponents, and
// every node of at most `span` terms carries the exponents of the tracked primes of its U and D (dense vectors);
// g's exponents are min(U_L, D_R). A leaf batch is a merge of one term at a time (a chain): there g = gcd(U_acc, Q(k)).
// The divisions are exact (Hensel's): by an odd word in a chain, by g's limbs at a node.
//
// Which primes can cancel: p | R(j) = c j + e and p | Q(k) = a k + b with k = j + d need p | a c d + b c - a e (from
// the two congruences; p dividing a or c divides no value, the forms being primitive), so within a node of at most 2
// span terms (d < 2 span) only the primes up to max |a c d + b c - a e| over the pairs of factors, and the constants'
// primes (a constant's prime meets every value it divides). Those are tracked; the sieve finds primes up to that bound
// only. A pair with a c d + b c - a e = 0 for some d (shifted copies of one factor) leaves every prime open: no
// cancellation then. Powers of two are the values' exponents already (2 is never tracked); the constants' unfactored
// cofactors and the explicit first leaf are left out (the vectors may under-count the values' exponents, never
// over-count: g always divides).
//
// Per tree (series_exact's [a, b)): one plan over its factored terms (the distinct linear factors of Q and R as sieve
// forms, in groups of at most sieve::poly_max_forms), its tables prepared once on the tree's team and read by every
// fork part; per serial subtree a feed (one sieve cursor per group) that walks the terms in order, as the leaves come.
#pragma once
#include "core/word.hpp"
#include "plan/exec.hpp"
#include "series/facts.hpp"
#include "sieve/poly_sieve.hpp"

namespace sbn4::series {

inline constexpr unsigned cancel_max_groups = 2;      // 2 x 16 forms: Q and R have at most 16 factors each
inline constexpr uint32_t cancel_span = 256;           // the nodes carrying exponent vectors: at most this many terms
inline constexpr uint64_t cancel_min_terms = 16;       // a tree's factored terms from which it can cancel
// The rule (series_tree::gcd_rule; measured 2026-11-02, bench/runs/2026-11-02_loaded): the bookkeeping costs a fixed
// 50-300 ns a term (the sieve and the lists of tracked primes: pi 53, zeta(3) 313 alone), the products save 15-25 % of
// their cost, which grows with the size and the load. pi, log 2, zeta(3), Catalan cancelling against not: 10^7 digits on
// one rank +10 .. +24 %, 3 10^7 +3 .. +9 %; 10^7 on 16 ranks 0 .. +5.5 % (trees to 190K terms); 10^8 on 8 and 16 ranks
// -1 .. -7 % (the largest trees 1.9M terms); 10^9 on 16 ranks -6 .. -13 %. So a tree cancels from cancel_min_tree terms
// on at least cancel_min_width ranks (its fork parts then run with the rest of the machine busy).
inline constexpr uint64_t cancel_min_tree = uint64_t(1) << 19;
inline constexpr unsigned cancel_min_width = 4;
inline constexpr uint64_t cancel_max_bound = 1 << 20;  // the tracked primes' bound at most (else no cancellation)
inline constexpr unsigned cancel_max_list = 256;       // a term's tracked primes in Q or R at most

// Whether F can cancel at all (the common recipe, linear factors in Q and R).
inline bool series_cancels(const series_facts &F) noexcept {
    return F.kind == recipe::common && F.term.Q.nf && F.term.R.nf;
}

struct cancel_plan {
    unsigned groups;
    sieve::poly_sieve_plan sp[cancel_max_groups];
    uint8_t q_group[max_factors], q_form[max_factors];   // Q's factor i: its group and form there
    uint8_t r_group[max_factors], r_form[max_factors];
    uint32_t q_power[max_factors], r_power[max_factors];
    uint32_t form_q[cancel_max_groups][16], form_r[cancel_max_groups][16];   // per form: its power in Q, in R (0: none)
    uint32_t q_nf, r_nf, q_nc, r_nc;
    prime_power q_c[max_constant_primes], r_c[max_constant_primes];   // the constants' odd prime powers
    uint64_t k0, k1;               // the sieved terms
    uint32_t span;                 // the nodes carrying vectors: at most this many terms
    uint64_t bound;                // the tracked primes: the odd primes up to it and the constants'
    uint64_t sieve_bound;          // the primes the sieve finds: up to the bound and the constants' largest
    uint32_t primes;               // their room (the vectors' length: a multiple of 32, unused slots of exponent 0)
    uint32_t list;                 // a term's list (cancel_q, cancel_r) at most this long
    uint64_t table_bytes;          // cancel_prepare's storage: the root tables, the primes, the index by prime
    uint64_t prepare_bytes;        // cancel_prepare's frame
    uint64_t feed_bytes;           // one feed's storage
};

// The plan for the terms [k0, k1) of F (k0 >= F.factored), nodes of at most `span` terms: false where nothing can
// cancel (series_cancels; fewer than cancel_min_terms terms; a pair of factors open to every prime; the bound past
// cancel_max_bound) or the sieve cannot take the factors (a form outside its limits).
bool cancel_query(const series_facts &, uint64_t k0, uint64_t k1, uint32_t span, cancel_plan &) noexcept;

struct cancel_tables {
    sieve::poly_roots r[cancel_max_groups];
    const uint32_t *prime;         // the tracked primes by index
    const uint16_t *index;         // by (p - 3) / 2 for odd p <= sieve_bound: its index, 0xffff: not tracked
    uint16_t qc_idx[max_constant_primes], qc_exp[max_constant_primes], rc_idx[max_constant_primes], rc_exp[max_constant_primes];
    uint32_t qc, rc;               // the constants' tracked primes (index, exponent): Q's, R's
};
// The tables into storage (plan.table_bytes, 64-byte aligned); e.stack holds plan.prepare_bytes.
cancel_tables cancel_prepare(const cancel_plan &, const exec &e, void *storage) noexcept;

// A feed on the terms [from, to) of the plan (storage: plan.feed_bytes, 64-byte aligned), read in increasing k.
struct cancel_feed;
cancel_feed *cancel_open(const cancel_plan &, const cancel_tables &, uint64_t from, uint64_t to, void *storage) noexcept;

// The tracked primes of Q(k) and R(k) as (index, exponent) pairs, the constants' included: Q's into qi, qe (*nq of
// them), R's into ri, re (*nr), each at most plan.list. An index may repeat (one prime in two factors).
void cancel_lists(cancel_feed *, uint64_t k, uint16_t *qi, uint16_t *qe, unsigned *nq, uint16_t *ri, uint16_t *re,
                  unsigned *nr) noexcept;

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

// g[0 .. ) = prod prime[i]^e[i] over the nonzero e[i] (i < n, a multiple of 32; blocks: bit b set where e[32 b ..
// 32 b + 32) has a nonzero exponent): its limbs (room: the product's, at least 1).
inline constexpr uint32_t cancel_max_blocks = 2048;   // the vectors' blocks of 32 lanes at most (65536 primes)
uint64_t cancel_expand(core::limb *g, const uint32_t *prime, const uint16_t *e, uint32_t n, const uint64_t *blocks) noexcept;

}  // namespace sbn4::series
