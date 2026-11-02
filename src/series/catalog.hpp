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

}  // namespace sbn4::series
