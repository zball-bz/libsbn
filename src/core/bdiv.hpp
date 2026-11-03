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

// The same by 52-bit digits (IFMA) for a divisor of at most bdiv_u52_bn limbs, in place: q[0 .. h) = a mod B^h on entry,
// a b^-1 mod B^h on return; b[0 .. bn) odd (limbs from h on ignored). Digit-serial like a Montgomery reduction: each
// digit m = v (-b^-1) mod 2^52 of the accumulator's lowest position v, then m b added (the lowest position becomes a
// multiple of 2^52); the result is -(sum m 2^(52 i)) mod B^h. The accumulator is a window of at most six vectors shifted
// one lane a digit, the two lowest positions kept in scalar registers (the carry and the next position's share of m b)
// and the vectors' row one digit behind, so the dependence chain is the scalar one (about 12 cycles a digit) whatever
// bn. No memory but the machine stack's digit copy of b.
inline constexpr size_t bdiv_u52_bn = 32;
void bdiv_q_u52(limb *q, size_t h, const limb *b, size_t bn) noexcept;
// The same for k = 1 .. 3 dividends of one divisor at once, q[j][0 .. h[j]) in place (h[j] >= 1; distinct): their chains
// interleaved (three: 0.80-0.87 of the time one after another; about 4.5-5 ns a limb a chain whatever bn, so a 64-bit
// schoolbook with the divisor in registers is 2-4x faster to 8 limbs: series/cancel.cpp).
void bdiv_q_u52_many(limb *const *q, const size_t *h, unsigned k, const limb *b, size_t bn) noexcept;

}  // namespace sbn4::core
