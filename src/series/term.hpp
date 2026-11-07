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
// cofactor, so they carry no 2^128 limit and give the GCD factorization its factor lists; an entry may also be an odd
// unfactored word (prime_power::unfactored: the cancellation leaves it out), where a constant has more primes than
// entries (Zuniga's log(u / v) has those of 6, u, v and u + v).
// a(k)'s coefficients are int64 or, wide (a_words >= 2), a_words limbs each: Zuniga's log(u / v) has |A| ~ 288 u^5,
// beyond 2^63 from u ~ 1950 (series_analyze narrows a wide a(k) whose coefficients all fit int64).
#pragma once
#include <cstdint>

namespace sbn4::series {

// (16 factors and degree 11: Zuniga's zeta(3), 2023-vi, has 14 factors in Q and a(k) of degree 11; 16 primes: a word
// has at most 15, log(n)'s acoth(x) to 2^64; 24 wide limbs: 6 a coefficient to degree 3 (log(u / v) to u = 2^64: 329
// bits), 2 to degree 11.)
constexpr unsigned max_factors = 16, max_constant_primes = 16, max_a_degree = 11, max_a_limbs = 24;

struct linear_factor {
    uint64_t alpha;    // >= 1 (constants belong to c)
    int64_t beta;
    uint32_t power;    // >= 1
    uint32_t reserved;
};

struct prime_power {
    uint64_t p;           // a prime; unfactored: an odd number >= 3 (not necessarily prime)
    uint32_t e;           // >= 1
    uint32_t unfactored;  // 0 or 1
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
    uint32_t a_words;              // 0: a holds a(k); >= 2: a_wide does ((a_degree + 1) a_words <= max_a_limbs)
    uint64_t a_wide[max_a_limbs];  // wide: |a_i| = a_wide[i a_words .. (i + 1) a_words), limbs from the lowest
    uint32_t a_negative;           // wide: bit i set when a_i < 0
    uint32_t reserved;
    uint32_t stride;               // binary series: term_k times 2^(shift - stride k); 0: not binary
    uint32_t reserved2 = 0;        // (contract 05: a plan's bytes all defined)
    int64_t shift;
    first_leaf first;
    uint64_t end;                  // > the first factored index: the finite sum of the terms [begin, end), its terms
                                   // free to grow (Brent-McMillan's refinement, docs/design/gamma.md 5); 0: infinite
};

enum class recipe : uint32_t { hyper = 1, common = 2, binary = 3 };

// Builders
constexpr linear_factor lin(uint64_t alpha, int64_t beta, uint32_t power = 1) noexcept { return {alpha, beta, power, 0}; }
constexpr prime_power pp(uint64_t p, uint32_t e) noexcept { return {p, e, 0}; }

// a(k)'s coefficient i: wide or not, its magnitude's limbs (into w, at most max_a_limbs; returns their count, the top
// one nonzero, 0 for a zero coefficient) and sign
inline unsigned a_coefficient(const series_term &t, unsigned i, uint64_t *w, bool &negative) noexcept {
    if (t.a_words < 2) {
        const int64_t c = t.a[i];
        negative = c < 0, w[0] = c < 0 ? uint64_t(0) - uint64_t(c) : uint64_t(c);
        return w[0] ? 1 : 0;
    }
    unsigned n = t.a_words;
    for (unsigned j = 0; j < n; ++j) w[j] = t.a_wide[i * t.a_words + j];
    while (n && !w[n - 1]) --n;
    negative = n && (t.a_negative >> i & 1);
    return n;
}
// an upper bound of |a_i| as a long double (exact for int64 coefficients; wide: relative 2^-62 above)
inline long double a_magnitude(const series_term &t, unsigned i) noexcept {
    if (t.a_words < 2) return t.a[i] < 0 ? -(long double)t.a[i] : (long double)t.a[i];
    const uint64_t *w = t.a_wide + i * t.a_words;
    unsigned n = t.a_words;
    while (n && !w[n - 1]) --n;
    if (n <= 1) return n ? (long double)w[0] : 0.0L;
    const long double top = (long double)w[n - 1] * 18446744073709551616.0L + (long double)w[n - 2] + 1;
    long double m = top * (1 + 0x1p-62L);
    for (unsigned j = 2; j < n; ++j) m *= 18446744073709551616.0L;
    return m;
}

}  // namespace sbn4::series
