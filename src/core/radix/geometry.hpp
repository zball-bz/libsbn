// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion geometry and precision ledger (docs/design/radix.md section 2; libsbn v3 src/radix/geometry.hpp,
// log2_bounds.hpp, digit_bounds.hpp, bits.hpp): words of eight digits, fragments of 64, the logarithm bounds every size
// derives from, and bit windows of dyadic mantissas. Pure functions of the base and the counts.
#pragma once
#include "common/machine.hpp"
#include "common/check.hpp"
#include "core/radix/gen/log2_bounds.hpp"
#include <stddef.h>
#include <stdint.h>
#include "common/algo.hpp"
#include <array>

namespace sbn4::core::radix {

inline constexpr unsigned word_digits = 8, fragment_words = 8, fragment_digits = 64;
// Bits a node keeps beyond ceil(log2 b^d) for the d digits it delivers (docs/design/radix.md section 3.3: g = 16).
inline constexpr unsigned guard_bits = 16;
inline constexpr uint64_t max_fragments = uint64_t(1) << 34;   // 2^40 digits
// floor(log2(b) 2^56) for b = 0..64: log2_floor_q56 (gen/log2_bounds.hpp, tools/gen_radix_bounds.py; the values of libsbn
// v3 tools/generate_radix_bounds.py): log2(b) lies in [q, q + 1] / 2^56.
// 1 / log2(b) enclosed from both sides (b >= 3; shifts handle the powers of two).
struct inverse_log_bound {
    uint64_t down, up;
};
consteval auto make_inverse_logs() {
    std::array<inverse_log_bound, 65> out{};
    for (unsigned b = 3; b <= 64; ++b) {
        const __uint128_t numerator = __uint128_t(1) << 120;
        const auto lo = log2_floor_q56[b];
        out[b] = {uint64_t(numerator / (lo + 1)), uint64_t((numerator + lo - 1) / lo)};
    }
    return out;
}
inline constexpr auto inverse_logs = make_inverse_logs();
// Digits of a value of `bits` bits: an upper bound (integers) and a lower bound (fractions).
inline uint64_t integer_digit_capacity(uint64_t bits, unsigned base) noexcept {
    return uint64_t((__uint128_t(bits) * inverse_logs[base].up) >> 64) + 1;
}
inline uint64_t fraction_digit_capacity(uint64_t bits, unsigned base) noexcept {
    return uint64_t((__uint128_t(bits) * inverse_logs[base].down) >> 64);
}

struct binary_log_bound {
    uint64_t floor_q56 = 0;
};
struct base_info {
    unsigned base = 0, twos = 0, odd = 1;   // base = 2^twos * odd
    binary_log_bound base_bound{}, odd_bound{};
};
inline bool base_info_of(unsigned base, base_info &out) noexcept {
    out = {};
    if (base < 2 || base > 64) return false;
    out.base = base;
    out.odd = base;
    while (!(out.odd & 1)) {
        out.odd >>= 1;
        ++out.twos;
    }
    out.base_bound = {log2_floor_q56[base]};
    out.odd_bound = {log2_floor_q56[out.odd]};
    return true;
}
// An upper bound of ceil(log2 value^count), at most 2 above it (count < 2^56).
inline uint64_t power_bits(binary_log_bound log, uint64_t count) noexcept {
    SBN4_REQUIRE(count < (uint64_t(1) << 56), "radix logarithm bound range");
    return uint64_t((static_cast<unsigned __int128>(log.floor_q56 + 1) * count) >> 56) + 2;
}
inline size_t limbs_for_bits(uint64_t bits) noexcept { return size_t((bits + 63) / 64); }
// Fraction limbs of a node that delivers 64 * fragments digits and one overlap word: L(n) of the design.
inline size_t node_limbs(const base_info &b, uint64_t fragments) noexcept {
    return limbs_for_bits(power_bits(b.base_bound, fragments * fragment_digits + word_digits) + guard_bits);
}
// Limbs of an integer below base^(64 fragments).
inline size_t integer_limbs(const base_info &b, uint64_t fragments) noexcept {
    return limbs_for_bits(power_bits(b.base_bound, fragments * fragment_digits));
}
// Limbs of P(m) = odd^(64 m) (its top limb may be zero).
inline size_t power_limbs(const base_info &b, uint64_t fragments) noexcept {
    return sbn4::algo::max<size_t>(1, limbs_for_bits(power_bits(b.odd_bound, fragments * fragment_digits)));
}

// 64 bits of m[0..count) starting at the signed bit index `bit`; bits outside the limbs are zero.
inline uint64_t bits_at(const uint64_t *m, size_t count, int64_t bit) noexcept {
    if (bit <= -64)
        return 0;
    if (bit < 0)
        return count ? m[0] << unsigned(-bit) : 0;
    const uint64_t q = uint64_t(bit) >> 6;
    const unsigned r = unsigned(bit & 63);
    if (q >= count)
        return 0;
    uint64_t v = m[q] >> r;
    if (r && q + 1 < count)
        v |= m[q + 1] << (64 - r);
    return v;
}
// out[0..n) = bits [position, position + 64 n) of the number made of the bits [low, high) of
// m[0..count) (every other bit cleared). `position` may be negative: zeros enter from below.
inline void dyadic_window(uint64_t *out, size_t n, const uint64_t *m, size_t count, int64_t position,
                          uint64_t low, uint64_t high) noexcept {
    for (size_t j = 0; j < n; ++j) {
        const int64_t at = position + int64_t(64) * int64_t(j);
        uint64_t v = bits_at(m, count, at);
        if (at < int64_t(low)) { // clear the bits below `low`
            const uint64_t drop = uint64_t(int64_t(low) - at);
            v = drop >= 64 ? 0 : v & (~uint64_t(0) << drop);
        }
        if (at + 64 > int64_t(high)) { // clear the bits at and above `high`
            const int64_t keep = int64_t(high) - at;
            v = keep <= 0 ? 0 : v & (~uint64_t(0) >> (64 - keep));
        }
        out[j] = v;
    }
}
// Number of trailing zero bits of the bits [0, high) of m; `high` when they are all zero.
inline uint64_t trailing_zero_bits(const uint64_t *m, size_t count, uint64_t high) noexcept {
    for (size_t j = 0; j < count && uint64_t(64) * j < high; ++j)
        if (m[j]) {
            const uint64_t at = uint64_t(64) * j + uint64_t(__builtin_ctzll(m[j]));
            return at < high ? at : high;
        }
    return high;
}
// (hi:lo) / d with hi < d: quotient and remainder of one schoolbook step.
inline uint64_t divide_step(uint64_t hi, uint64_t lo, uint64_t d, uint64_t &remainder) noexcept {
    return machine::div_2by1(hi, lo, d, remainder);
}
}  // namespace sbn4::core::radix
