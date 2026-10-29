// SPDX-License-Identifier: LGPL-3.0-or-later
// Fraction formatting: binary fraction -> digits by the scaled remainder tree (docs/design/radix.md section 3). The
// tree is on fragments of 64 digits with v3's request-scaled ladder: a node of n fragments keeps its first n_l (2^k at
// or below the seed, else seed 2^j) as its left child, the top limbs of its value (no copy), and its right child is the
// window of y b^(64 n_l), one middle product of (L_r + p) x p by P(n_l) = o^(64 n_l). Leaves are groups of at most 16
// fragments of at most 64 limbs (core::radix::emit_fraction_block_tree, up to eight of one shape per call); one
// right-to-left pass over the groups' seams applies the two-sided rule (section 3.4) and the last group's guard word
// certifies the digits (section 3.6, EXACT: the rare undecided guard settled by the exact low product).
#pragma once
#include "core/radix/leaf.hpp"
#include "plan/exec.hpp"
#include "plan/mul.hpp"

namespace sbn4::plan {

// The tree's fragments for `digits` digits, and the output bytes the caller provides (64 per fragment).
inline uint64_t radix_fragments(uint64_t digits) noexcept { return (digits + 63) / 64; }

// Value-stack bytes radix_format_fraction takes, alignment included.
uint64_t radix_format_fraction_bytes(unsigned base, uint64_t digits, size_t fraction_limbs, const mul_rule &) noexcept;

// out[0 .. digits) = the first `digits` digits of the fraction f = y / B^yn (EXACT: floor(f b^digits)), as bytes of the
// digit plan; out has room for 64 radix_fragments(digits) bytes (those past `digits` are overwritten). Bases 3..63 that
// are not powers of two. y has yn >= 1 limbs; out overlaps nothing. Never fails.
void radix_format_fraction(const exec &e, uint8_t *out, const core::limb *y, size_t yn, uint64_t digits,
                           const core::radix::DigitPlan &, const mul_rule &) noexcept;

// Integer formatting (section 3.5): the root (4a + 3) / (4 b^(64F)) by one fp division, then the same tree; the 3/4
// offset makes the last guard word exactly floor(3 b^8 / 4). F = radix_int_fragments(base, an) fragments (the digit
// capacity of 64 an bits); out has room for 64 F bytes and receives all of them, leading zeros included; returns the
// first nonzero digit's index (64 F for zero). a of an >= 1 limbs, normalized (its top limb nonzero, or an = 1).
uint64_t radix_int_fragments(unsigned base, size_t an) noexcept;
uint64_t radix_format_int_bytes(unsigned base, size_t an, const mul_rule &) noexcept;
size_t radix_format_int(const exec &e, uint8_t *out, const core::limb *a, size_t an, const core::radix::DigitPlan &,
                        const mul_rule &) noexcept;

// The two-sided seam rule (section 3.4; exposed for the gate): the carry, -1, 0 or +1, that the left side's computed
// digits carry against their true value, from its overlap word and the right side's exact first word (|delta| <= 2 <
// b^8 / 2); and +1 / -1 on a digit string of the plan modulo base^count.
int radix_seam_carry(uint64_t overlap, uint64_t first, uint64_t b8) noexcept;
void radix_step_digits(uint8_t *digits, size_t count, const core::radix::DigitPlan &, int dir) noexcept;

}  // namespace sbn4::plan
