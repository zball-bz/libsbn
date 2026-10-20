// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

using core::limb;

void fold_bnm1(limb *r, const limb *R, size_t c, const limb *lo, size_t k) noexcept {
    // All ones is the other representative of zero (almost always the first limb ends the scan).
    size_t j = 0;
    while (j < c && R[j] == ~limb(0)) ++j;
    if (j == c) {
        std::memset(r, 0, c * sizeof(limb));
        R = r;
    }
    // P = R - Q + Q 2^(64c) with Q = (R - lo) mod 2^(64k) (P = R + Q (2^(64c) - 1), Q < 2^(64k)).
    limb *q = r + c;
    core::sub_n(q, R, lo, k);
    limb borrow = core::sub_n(r, R, q, k);
    if (r != R) std::memcpy(r + k, R + k, (c - k) * sizeof(limb));
    borrow = core::sub_1(r + k, c - k, borrow);
    if (borrow) core::sub_1(q, k, 1);   // R < Q: the low part wrapped by 2^(64c), one fewer above
}

void fold_bnp1(limb *r, const limb *R, limb top, size_t c, const limb *lo, size_t k) noexcept {
    // P = R + top 2^(64c) + Q (2^(64c) + 1) with Q = (lo - R) mod 2^(64k).
    limb *q = r + c;
    core::sub_n(q, lo, R, k);
    limb carry = core::add_n(r, R, q, k);
    if (r != R) std::memcpy(r + k, R + k, (c - k) * sizeof(limb));
    carry = core::add_1(r + k, c - k, carry);
    core::add_1(q, k, carry + top);
}

status mullo(frame &stack, limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t k, const tuning &tu) noexcept {
    an = std::min(an, k);
    bn = std::min(bn, k);
    while (an && !a[an - 1]) --an;
    while (bn && !b[bn - 1]) --bn;
    if (!an || !bn) {
        std::memset(r, 0, k * sizeof(limb));
        return ok_status();
    }
    frame_scope scope(stack);
    limb *t = stack.take<limb>(an + bn);
    const status s = mul(stack, t, a, an, b, bn, tu);
    if (!s.ok()) return s;
    const size_t n = std::min(k, an + bn);
    std::memcpy(r, t, n * sizeof(limb));
    if (n < k) std::memset(r + n, 0, (k - n) * sizeof(limb));
    return ok_status();
}

}  // namespace sbn4::plan
