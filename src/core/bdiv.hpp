// SPDX-License-Identifier: LGPL-3.0-or-later
// Hensel (2-adic) division, schoolbook (docs/design/div.md, divexact's low half): q = a / b mod B^h for an odd divisor,
// the quotient from the bottom one limb at a time, q_i = r_i b0^-1 mod B and r -= q_i b B^i over the limbs below B^h
// (only the low h limbs of a and b take part). Own code.
#pragma once
#include "core/word.hpp"

namespace sbn4::core {

// b0^-1 mod B for an odd b0: 5 bits from 3 b0 xor 2, then four Newton steps x (2 - b0 x) to 80.
constexpr limb binvert_limb(limb b0) noexcept {
    limb x = (3 * b0) ^ 2;
    for (int i = 0; i < 4; ++i) x *= 2 - b0 * x;
    return x;
}

// q[0 .. h) = a b^-1 mod B^h: b[0 .. bn) odd (bn >= 1; limbs from h on ignored), r[0 .. h) = a mod B^h on entry
// (overwritten), dinv = binvert_limb(b[0]). q may equal r. Work h min(h, bn) - min(h, bn)^2 / 2 limb products.
void bdiv_q_school(limb *q, limb *r, const limb *b, size_t bn, size_t h, limb dinv) noexcept;

}  // namespace sbn4::core
