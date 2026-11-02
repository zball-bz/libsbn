// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's terms (docs/design/bsplit.md section 3.1).
//
// A series is S = sum_{k >= begin} term_k with
//     term_k = P(k) / Q(k) * prod_{begin <= j < k} R(j) / Q(j)          (hyper and common)
//     term_k = P(k) / Q(k) * 2^(shift - stride k)                       (binary: R = 1, no running product)
// and each of P, Q, R a product
//     (-1)^(sign0 + sign1 k) * c * prod_i (alpha_i k + beta_i)^power_i,   c = prod p^e * cofactor,
// P also times an unfactored integer polynomial a(k) (Chudnovsky's A + B k). A leaf is T = P(k), D = Q(k), U = R(k);
// nodes merge by the recipe (bsplit.md section 3.3). The recipe follows from the structure (series_analyze):
//   binary: stride > 0 (R must be 1);  hyper: R = 1 and Q has no sign;  common: everything else.
// An explicit first leaf (T, D, U words) stands for k = begin where the factored form does not apply (Chudnovsky's
// k = 0, where Q(0) = 0); the factored form then starts at begin + 1, and every linear factor is >= 1 from there.
// The constants are prime powers (2 among them: the value layer keeps powers of two as exponents) and an unfactored
// cofactor, so they carry no 2^128 limit and give the GCD factorization its factor lists.
#pragma once
#include <cstdint>

namespace sbn4::series {

// (16 factors and degree 11: Zuniga's zeta(3), 2023-vi, has 14 factors in Q and a(k) of degree 11.)
constexpr unsigned max_factors = 16, max_constant_primes = 12, max_a_degree = 11;

struct linear_factor {
    uint64_t alpha;    // >= 1 (constants belong to c)
    int64_t beta;
    uint32_t power;    // >= 1
    uint32_t reserved;
};

struct prime_power {
    uint64_t p;        // a prime
    uint32_t e;        // >= 1
    uint32_t reserved;
};

struct product {
    prime_power c[max_constant_primes];
    uint32_t nc;
    uint32_t sign0, sign1;   // (-1)^(sign0 + sign1 k), each 0 or 1
    uint32_t nf;
    uint64_t cofactor;       // the constant's unfactored part, >= 1
    linear_factor f[max_factors];
};

struct first_leaf {
    uint64_t t, d, u;        // |T|, D, U of the leaf at k = begin (d, u >= 1)
    uint32_t t_negative;
    uint32_t present;
};

struct series_term {
    uint64_t begin;
    product P, Q, R;
    int64_t a[max_a_degree + 1];   // a(k) = a[0] + a[1] k + ... + a[a_degree] k^a_degree (P's multiplier; {1}: none)
    uint32_t a_degree;
    uint32_t stride;               // binary series: term_k times 2^(shift - stride k); 0: not binary
    int64_t shift;
    first_leaf first;
};

enum class recipe : uint32_t { hyper = 1, common = 2, binary = 3 };

// Builders
constexpr linear_factor lin(uint64_t alpha, int64_t beta, uint32_t power = 1) noexcept { return {alpha, beta, power, 0}; }
constexpr prime_power pp(uint64_t p, uint32_t e) noexcept { return {p, e, 0}; }

}  // namespace sbn4::series
