// SPDX-License-Identifier: LGPL-3.0-or-later
// The formula catalog's series (docs/design/bsplit.md section 3.7): each term as data. A formula's facts (its terms,
// its terminal) live here, not in callers. The sums S these terms define:
//   e_minus_one     S = sum_{k >= 1} 1 / k!                         = e - 1                        (hyper)
//   chudnovsky      S = sum_{k >= 0} (-1)^k (6k)! (A + B k) / ((3k)! k!^3 640320^3k)
//                   = 426880 sqrt(10005) / pi   (A = 13591409, B = 545140134; k = 0 explicit)     (common)
//   zeta3           S = sum_{k >= 0} (-1)^k (205 k^2 + 250 k + 77) k!^10 / (2k+1)!^5 = 64 zeta(3)
//                   (Amdeberhan and Zeilberger; k = 0 explicit)                                    (common)
//   acoth(m)        S = sum_{k >= 0} 1 / ((2k + 1) m^(2k + 2)) = acoth(m) / m, m >= 2              (common)
//   acot(m)         S = sum_{k >= 0} (-1)^k / ((2k + 1) m^(2k + 2)) = acot(m) / m, m >= 2          (common)
//   log2_binary     S = sum_{k >= 1} 1 / (k 2^k) = log 2                                           (binary)
//   log2_zuniga     S = sum_{k >= 1} P(k) / Q(k) prod_{j < k} R(j) / Q(j) = 2 log 2, P = 3 (598 k - 99),
//                   Q = 216 (6k - 1)(6k - 5), R = k (2k - 1): 11.9 bits a term (Zuniga 2024-ii; y-cruncher's Custom
//                   Formulas "Log(2) - Zuniga (2024-ii)")                                          (common)
//   catalan_pilehrood  S = sum_{k >= 1} P(k) / Q(k) prod_{j < k} R(j) / Q(j) = 2 G, P = 580 k^2 - 184 k + 15,
//                   Q = 9 (6k - 1)^2 (6k - 5)^2, R = 32 k^3 (2k - 1): 7.5 bits a term (Pilehrood, short; y-cruncher's
//                   "Catalan - Pilehrood (short)")                                                 (common)
//   zeta3_zuniga    S = sum_{k >= 1} P(k) / Q(k) prod_{j < k} R(j) / Q(j) = 48 zeta(3), P of degree 11 (unfactored),
//                   Q = 270 (9k-8)(9k-7)(9k-5)(9k-4)(9k-2)(9k-1)(10k-9)(10k-7)(10k-3)(10k-1)(12k-11)(12k-7)(12k-5)(12k-1),
//                   R = -k^5 (2k-1)^3 (3k-2)(3k-1)(4k-3)(4k-1)(6k-5)(6k-1): 39.4 bits a term (Zuniga 2023-vi;
//                   y-cruncher's default for zeta(3), "Zeta(3) - Zuniga (2023-vi)")                    (common)
//   zuniga_log(u, v)  S = sum_{k >= 1} P(k) / Q(k) prod_{j < k} R(j) / Q(j) = 2 log(u / v) / (u - v), u > v >= 1
//                   coprime, P = A k + B with A = -2u^5 + 18u^4v + 128u^3v^2 + 128u^2v^3 + 18uv^4 - 2v^5 and
//                   B = u^5 - 5u^4v - 20u^3v^2 - 20u^2v^3 - 5uv^4 + v^5, Q = 6 u^2 v^2 (u + v)^2 (6k - 1)(6k - 5),
//                   R = (u - v)^6 k (2k - 1): (u - v)^6 / (108 u^2 v^2 (u + v)^2) a term (Zuniga 2025: y-cruncher's
//                   Custom Formulas "Log(n) - Zuniga (2025)" are this series for u / v = 128 / 121, 16 / 13, 17 / 16,
//                   19 / 16, 23 / 16, 32 / 29, 32 / 31, 256 / 243, 8 / 7, up to a common factor of P, Q, R; A and B
//                   fitted to them exactly, bench/runs/2026-11-04_logn2); log2_zuniga is u / v = 2. u, v < 2^64: A
//                   and B wide (6 limbs) past u ~ 1950; the constant's primes past the entries in unfactored words;
//                   u + v a prime past 2^64 refused (by series_analyze)                            (common)
// (The formulas and their values checked against mpmath to 50 digits, 2026-11-02.)
#pragma once
#include "series/term.hpp"

namespace sbn4::series {

series_term e_minus_one() noexcept;
series_term chudnovsky() noexcept;
series_term zeta3() noexcept;
series_term acoth(uint64_t m) noexcept;   // m >= 2 (its prime factors into the constant)
series_term acot(uint64_t m) noexcept;    // m >= 2
series_term log2_binary() noexcept;
series_term log2_zuniga() noexcept;
series_term catalan_pilehrood() noexcept;
series_term zeta3_zuniga() noexcept;
series_term zuniga_log(uint64_t u, uint64_t v) noexcept;   // u > v >= 1 coprime
// Brent-McMillan's refinement (docs/design/gamma.md 1, 5): sum_{k < 2n} ((2k)!)^3 / ((k!)^4 (16 n)^2k) = 4 n C, a
// finite sum (series_term::end 2n; past 2n its ratio (2k - 1)^3 / (32 k n^2) exceeds 1)
series_term bm_refinement(uint64_t n) noexcept;   // n >= 1
// t with P's constant times m (S times m: log(n)'s coefficients past 2^62 move there; m's primes into the constant)
series_term times_constant(series_term t, uint64_t m) noexcept;

}  // namespace sbn4::series
