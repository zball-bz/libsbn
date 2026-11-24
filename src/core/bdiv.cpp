// SPDX-License-Identifier: LGPL-3.0-or-later
// Hensel division, schoolbook (core/bdiv.hpp). Own code.
#include "core/bdiv.hpp"
#include "common/algo.hpp"
namespace sbn4::core {

void bdiv_q_school(limb *q, limb *r, const limb *b, size_t bn, size_t h, limb dinv) noexcept {
    SBN4_REQUIRE(bn >= 1 && (b[0] & 1), "bdiv_q_school: odd divisor");
    for (size_t i = 0; i < h; ++i) {
        const limb qi = r[i] * dinv;   // r_i - qi b0 = 0 (mod B)
        const size_t n = sbn4::algo::min(bn, h - i);
        const limb c = submul_1(r + i, b, n, qi);
        if (i + n < h) (void)sub_1(r + i + n, h - i - n, c);
        q[i] = qi;
    }
}

}  // namespace sbn4::core
