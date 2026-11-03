// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n) for a word n by Machin-type formulas (docs/design/logn.md): log n = sum_i (a_i / d) r_i with each r_i a
// relation between primes: 2 acoth(x) = log((x + 1) / (x - 1)), the exponents of (x + 1) / (x - 1), or log 2 by
// Zuniga's series (2024-ii; written x = 0). The generator factors n (nt::factor_word) and takes its primes above 7 out
// one at a time, the largest first, each by a relation whose other primes are smaller:
//   - a prime p to 97: a relation of the table (series/gen/log_relations.hpp: the 8 largest x below 2^32 with x^2 - 1
//     97-smooth and p its largest prime);
//   - a larger prime q: x = 2q - 1 (log q = log(q - 1) + 2 acoth(2q - 1)), 2q + 1, k q +- 1 for k to 16 when the
//     other side's primes are below q, 2q^2 - 1 (log q^2 = log(q^2 - 1) + 2 acoth(2q^2 - 1)), each below 2^32;
// branch and bound over the choices (the cost model: 1 + 18 / log2(x) units a series with its division, 5.6 for
// Zuniga's log 2; bench/runs/2026-11-03_logn_gen), then the cheapest set of the table's relations among 2, 3, 5, 7
// (log 2 alone: Zuniga's series) whose span holds what is left, and the coefficients by exact rational elimination.
// A secondary formula with none of the primary's series checks it (the gates). y-cruncher (v0.6.1 on) does the same
// kind: a table and a branch-and-bound search over argument reductions, n below 2^32.
#pragma once
#include "series/constant.hpp"

namespace sbn4::series {

// n below 2^31: every x below 2^32 (2q + 1 for a prime q < 2^31), the series' constants x^2 below 2^64
inline constexpr uint64_t log_n_max = (uint64_t(1) << 31) - 1;

struct log_term {
    uint64_t x;   // 2 acoth(x), x >= 2; 0: log 2 (Zuniga)
    int64_t a;    // the numerator (nonzero)
};
struct log_formula {
    uint64_t n;
    unsigned count;
    log_term term[constant_max_components];
    int64_t d;     // the common denominator, >= 1
    double cost;   // the cost model's units
};

// The formulas for log n, 2 <= n <= log_n_max (pure, no allocation; about a millisecond at most): the cheapest found
// (primary) and one sharing no series with it (secondary; count 0 if none was found). unsupported outside the range.
status log_formula_query(uint64_t n, log_formula &primary, log_formula &secondary) noexcept;

// The constant layer's formula of a log formula (constant_query, constant_digits_query): acoth(x) is S = acoth(x) /
// x in the catalog, Zuniga's S = 2 log 2
constant_formula log_constant(const log_formula &) noexcept;

// The cost model (units): a series 2 acoth(x) with its division, or Zuniga's log 2 (x = 0)
double log_relation_cost(uint64_t x) noexcept;

}  // namespace sbn4::series
