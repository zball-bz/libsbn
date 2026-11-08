// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n) for a word n by Machin-type formulas (docs/design/logn.md): log n = sum_i (a_i / d) log(u_i / v_i) with each
// u_i / v_i a relation between primes (u > v >= 1 coprime), its series Zuniga's log(u / v) (2025; series/catalog.hpp
// zuniga_log) or 2 acoth((u + v) / (u - v)) where u - v <= 2, the cheaper by the cost model. The generator factors n
// (nt::factor_word) and takes its primes above 11 out one at a time, the largest first, each by a relation whose
// other primes are smaller:
//   - a prime p to 97: a relation of the table (series/gen/log_relations.hpp: pairs with x^2 - 1 97-smooth and
//     near-smooth pairs p^e m / s, m and s 11-smooth);
//   - a larger prime q: x = k q +- 1 for k to 16 and 2 q^2 - 1 when the other side's primes are below q ((x + 1) /
//     (x - 1)), and q m against the nearest 11-smooth s for 11-smooth m below 2^10 (one relation takes q out);
// branch and bound over the choices, then the cheapest set of the table's 11-smooth pairs (sets of up to five,
// log 2 alone: Zuniga's 2 / 1) whose span holds what is left on 2, 3, 5, 7, 11, and the coefficients by exact
// rational elimination. A secondary formula with none of the primary's pairs checks it (the gates). y-cruncher
// (v0.6.1 on) does the same kind with acoth only: a table and a branch-and-bound search, n below 2^32.
// The cost model (bench/runs/2026-11-04_logn2: 113 points at 10^6 and 10^7 digits, one rank): a component costs
// kappa + (q + rho r) / b units of c1 D (D the bits), b the bits a term, q and r the odd bits a term of Q and R
// (constants and factors at k = N / 2), kappa 1.095, rho 1.906; the units here at 10^7 digits.
#pragma once
#include "series/constant.hpp"

namespace sbn4::series {

// every word n >= 2: u, v below 2^64 (u + v below 2^65: Zuniga's constant through nt::factor_word)
inline constexpr uint64_t log_n_max = ~uint64_t(0);

struct log_term {
    uint64_t u, v;   // log(u / v): u > v >= 1, coprime
    int64_t a;       // the numerator (nonzero)
    uint32_t kind;   // its series: 0 Zuniga's log(u / v), 1 2 acoth((u + v) / (u - v)) (u - v <= 2)
    uint32_t reserved;
};
struct log_formula {
    uint64_t n;
    unsigned count;
    log_term term[constant_max_components];
    int64_t d;     // the common denominator, >= 1
    double cost;   // the cost model's units
};

// The formulas for log n, 2 <= n <= log_n_max (pure, no allocation; a few milliseconds at most): the cheapest found
// (primary) and one sharing no pair with it (secondary; count 0 if none was found). unsupported for n < 2.
status log_formula_query(uint64_t n, log_formula &primary, log_formula &secondary) noexcept;

// The constant layer's formula of a log formula (constant_query, constant_digits_query)
constant_formula log_constant(const log_formula &) noexcept;

// The cost model (units at 10^7 digits) of log(u / v) and the cheaper series (kind as log_term's)
double log_pair_cost(uint64_t u, uint64_t v, uint32_t &kind) noexcept;

// The relations taking a prime q above 97 out, its other primes below q (the generator's candidates for q: x = k q +- 1
// for k to 16, 2 q^2 - 1, the near-smooth pairs), at most max, by the search's estimate (each a = 1); 0 for q <= 97.
// exp's basis (series/exp_basis.cpp) takes a prime above 97 by one of them.
unsigned log_prime_relations(uint64_t q, log_term *out, unsigned max) noexcept;

}  // namespace sbn4::series
