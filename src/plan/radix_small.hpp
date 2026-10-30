// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct methods for short conversions (docs/design/radix.md section 6): quadratic in the size, exact (no
// certification), no frame (their few hundred words live on the machine stack); the trees take over above the
// crossovers in plan/radix.cpp. Bases 3..63 that are not powers of two. K = core::radix::word_bases[b].digits, the most
// digits of a word: b^K < 2^64.
#pragma once
#include "core/radix/leaf.hpp"
#include "core/word.hpp"

namespace sbn4::plan {

// The machine-stack room: integers and fractions of at most 128 limbs, fractions of at most 2560 digits.
inline constexpr size_t radix_words_max_limbs = 128;
inline constexpr uint64_t radix_words_max_digits = 2560;

// out[0 .. area) = a MSD first, leading zeros included (area a multiple of 64, a < b^area; an <= radix_words_max_limbs,
// top zeros allowed); returns the first nonzero digit (area for 0). One limb in a 64-digit area: core::radix::format_limb;
// else repeated division by b^K (Moller-Granlund steps on the normalized power), K digits a word.
size_t radix_format_int_words(uint8_t *out, uint64_t area, const core::limb *a, size_t an,
                              const core::radix::DigitPlan &) noexcept;

// out[0 .. digits) = floor(y b^digits / B^yn), the first digits of the fraction y / B^yn, by repeated multiplication by
// b^K (the word above the limbs is the next K digits; the low zero limbs drop out). yn <= radix_words_max_limbs, digits
// <= radix_words_max_digits; out has room for 64 radix_fragments(digits) bytes (those past `digits` are overwritten).
void radix_format_fraction_words(uint8_t *out, uint64_t digits, const core::limb *y, size_t yn,
                                 const core::radix::DigitPlan &) noexcept;

}  // namespace sbn4::plan
