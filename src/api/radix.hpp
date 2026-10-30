// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion on caller storage (docs/design/radix.md): the one header a caller includes for it. Bases 2..64,
// dyadic numbers X = M 2^exponent (M of little-endian limbs, the sign the caller's), digits as bytes MSD first, the
// point not stored; the bytes are digit values or an alphabet's (64 bytes, the first `base` distinct; radix_alphabet
// gives the conventional one).
//   format: X -> the integer area (a multiple of 64 digits, leading zeros included) and the fraction area right after
//     it (64 bytes per started 64 digits), sized by format_layout_of. EXACT: the integer part exact, the fraction digits
//     floor(frac(X) b^D). ENCLOSED: X is the floor, at its last bit, of an unknown real v in [X, X + 2^exponent)
//     (exponent <= 0); only the fraction digits every such v shares are returned (result.fraction_digits; the integer
//     part always holds, as v < floor(X) + 1).
//   parse: integer_digits + fraction_digits bytes -> M = floor(value 2^bits), exactly, in parse_limbs_of limbs (all
//     written); first_invalid = the first byte that is not a digit (M unspecified), or the byte count.
// The exec gives the temporaries (e.stack, rewound before return) and the team the products may use. ok; insufficient
// (subject::memory_bytes: e.stack's room is below the plan, needed = its quote) or unsupported (plan/radix.hpp): the
// output is then untouched. Powers of two take no frame. Plan once, run many: plan::format_query / format_execute,
// plan::parse_query / parse_execute.
#pragma once
#include "plan/radix.hpp"

namespace sbn4 {

using core::limb;
using plan::default_tuning;
using plan::format_layout;
using plan::format_result;
using plan::format_shape;
using plan::parse_shape;
using plan::radix_mode;
using plan::tuning;

using plan::format_layout_of;   // the output's layout of a format shape
using plan::parse_limbs_of;     // M's limbs of a parse shape

// The conventional alphabet: 0-9 a-z up to base 36; 0-9 A-Z a-z + / beyond.
inline void radix_alphabet(unsigned base, uint8_t out[64]) noexcept {
    const char *digits = base <= 36 ? "0123456789abcdefghijklmnopqrstuvwxyz"
                                    : "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/";
    for (unsigned j = 0; j < 64; ++j) out[j] = j < base ? uint8_t(digits[j]) : 0;
}

[[nodiscard]] inline status format(const exec &e, uint8_t *out, format_result &r, const limb *m, const format_shape &s,
                                   const uint8_t *alphabet = nullptr, const tuning &tu = default_tuning()) noexcept {
    return plan::format_dyadic(e, out, r, m, s, alphabet, tu);
}

[[nodiscard]] inline status parse(const exec &e, limb *out, uint64_t &first_invalid, const uint8_t *digits,
                                  const parse_shape &s, const uint8_t *alphabet = nullptr,
                                  const tuning &tu = default_tuning()) noexcept {
    return plan::parse_dyadic(e, out, first_invalid, digits, s, alphabet, tu);
}

}  // namespace sbn4
