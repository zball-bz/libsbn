// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer parsing: digits -> limbs (docs/design/radix.md section 4). A product tree on fragments of 64 digits, MSD
// first: a node of f fragments keeps its low 2^k fragments (the largest power of two below f, a perfect subtree) and
// merges X = H * b^(64 2^k) + L = (H * P(2^k)) << (64 t 2^k) + L, P(m) = o^(64 m), b = 2^t o; leaves of at most 128
// digits are core::radix::parse_integer_blocks; the powers P(2^j) are o^64 and o^128 from a constant table, then
// squares. Only the leading fragment can be partial. Bases 3..63 that are not powers of two (those use the bit
// codecs). Temporaries from e.stack (rewound before return; radix_parse_int_bytes quotes them); products by the rule.
#pragma once
#include "core/radix/leaf.hpp"
#include "team/exec.hpp"
#include "plan/mul.hpp"

namespace sbn4::plan {

// Limbs of the result of `count` digits (an upper bound of the integer's length; high limbs may be zero).
size_t radix_int_limbs(unsigned base, uint64_t count) noexcept;

// Value-stack bytes radix_parse_int takes for `count` digits in `base`, alignment included.
uint64_t radix_parse_int_bytes(unsigned base, uint64_t count, const mul_rule &) noexcept;

// out[0 .. radix_int_limbs(base, count)) = the integer of digits[0 .. count) (MSD first, bytes of the digit plan, count
// >= 1). False when a byte is not a digit (out unspecified); radix_first_invalid finds it. out overlaps no input.
bool radix_parse_int(const exec &e, core::limb *out, const uint8_t *digits, uint64_t count, const core::radix::DigitPlan &,
                     const mul_rule &) noexcept;

// Fixed-point parsing (section 4): M = floor(value 2^bits), exactly, of int_digits digits before the point and
// frac_digits after it (digits[0 .. int_digits + frac_digits), MSD first, no point). The integer part I by
// radix_parse_int, shifted by `bits`; the fraction part F of f = frac_digits digits by one integer division (plan::div,
// the residue only where the guard limb cannot decide):
//     floor(F 2^bits / b^f) = floor((F + b^f) 2^(bits - t f) / o^f) - 2^bits,    b = 2^t o,
// a right shift when bits < t f (floors compose). The added b^f (a leading digit 1) fixes the dividend's length to two
// values, so the division's frame is quoted exactly. out has radix_parse_fraction_limbs limbs (M < b^int_digits 2^bits),
// all written; false when a byte is not a digit (out unspecified; radix_first_invalid over the whole string finds it).
// Bases 3..63 that are not powers of two; int_digits + frac_digits >= 1.
size_t radix_parse_fraction_limbs(unsigned base, uint64_t int_digits, uint64_t bits) noexcept;
uint64_t radix_parse_fraction_bytes(unsigned base, uint64_t int_digits, uint64_t frac_digits, uint64_t bits,
                                    const mul_rule &) noexcept;
bool radix_parse_fraction(const exec &e, core::limb *out, const uint8_t *digits, uint64_t int_digits, uint64_t frac_digits,
                          uint64_t bits, const core::radix::DigitPlan &, const mul_rule &) noexcept;

// The first byte of digits[0 .. count) that is not a digit of the plan; count when all are.
uint64_t radix_first_invalid(const uint8_t *digits, uint64_t count, const core::radix::DigitPlan &) noexcept;

}  // namespace sbn4::plan
