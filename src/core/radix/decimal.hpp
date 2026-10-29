// SPDX-License-Identifier: LGPL-3.0-or-later
// Small unsigned decimal conversions without a plan or caller scratch (from libsbn v3 include/sbn3/decimal.h and
// src/radix/decimal_small.hpp): u64, u128 and 1..decimal_small_limbs limbs, integers and pure fractions. Writing returns
// the end of the written characters (no NUL; zero is "0"); reading consumes the whole span, allows leading zeros and
// leaves the output unchanged on error (invalid text before overflow). Fractions: value / 2^(64 limbs), written as
// exactly `count` truncated digits, read as floor(0.digits * 2^(64 limbs)).
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace sbn4::core::radix {

struct u128pair {
    uint64_t lo, hi;
};
enum class decimal_status : uint8_t { ok = 0, invalid = 1, overflow = 2 };

inline constexpr size_t decimal_small_limbs = 8;

char *decimal_write_u64(char *out, uint64_t value) noexcept;
char *decimal_write_u128(char *out, u128pair value) noexcept;
decimal_status decimal_read_u64(uint64_t *out, const char *digits, size_t count) noexcept;
decimal_status decimal_read_u128(u128pair *out, const char *digits, size_t count) noexcept;
char *decimal_write_small(char *out, const uint64_t *value, size_t limbs) noexcept;
decimal_status decimal_read_small(uint64_t *out, size_t limbs, const char *digits, size_t count) noexcept;
char *decimal_write_fraction(char *out, const uint64_t *value, size_t limbs, size_t count) noexcept;
decimal_status decimal_read_fraction(uint64_t *out, size_t limbs, const char *digits, size_t count) noexcept;

// The radix layer's direct decimal paths (v3's measured fresh crossovers; the algorithms are quadratic):
// decimal_write_padded writes `width` digits, zero-padded on the left, and returns the first nonzero one (width for 0).
inline constexpr size_t decimal_write_limbs = 11;
inline constexpr size_t decimal_fraction_write_limbs = 26, decimal_fraction_read_limbs = 10;
// Shared constants of these paths, alignment included (no runtime storage).
inline constexpr size_t decimal_constant_bound_bytes = 8192;
size_t decimal_write_padded(uint8_t *out, size_t width, const uint64_t *value, size_t limbs) noexcept;
void decimal_fraction_write(uint8_t *out, size_t digits, const uint64_t *value, size_t limbs) noexcept;
bool decimal_fraction_read(uint64_t *out, size_t limbs, const uint8_t *digits, size_t count) noexcept;

}  // namespace sbn4::core::radix
