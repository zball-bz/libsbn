// SPDX-License-Identifier: LGPL-3.0-or-later
// The formula catalog's series (docs/design/bsplit.md section 3.7): each term as data. A formula's facts (its terms,
// its terminal) live here, not in callers. The sums S these terms define:
//   e_minus_one     S = sum_{k >= 1} 1 / k!                         = e - 1                        (hyper)
//   chudnovsky      S = sum_{k >= 0} (-1)^k (6k)! (A + B k) / ((3k)! k!^3 640320^3k)
//                   = 426880 sqrt(10005) / pi   (A = 13591409, B = 545140134; k = 0 explicit)     (common)
//   zeta3           S = sum_{k >= 0} (-1)^k (205 k^2 + 250 k + 77) k!^10 / (2k+1)!^5 = 64 zeta(3)
//                   (Amdeberhan and Zeilberger; k = 0 explicit)                                    (common)
//   acoth(m)        S = sum_{k >= 0} 1 / ((2k + 1) m^(2k + 2)) = acoth(m) / m, m >= 2              (common)
//   log2_binary     S = sum_{k >= 1} 1 / (k 2^k) = log 2                                           (binary)
#pragma once
#include "series/term.hpp"

namespace sbn4::series {

series_term e_minus_one() noexcept;
series_term chudnovsky() noexcept;
series_term zeta3() noexcept;
series_term acoth(uint64_t m) noexcept;   // m >= 2 (its prime factors into the constant)
series_term log2_binary() noexcept;

}  // namespace sbn4::series
