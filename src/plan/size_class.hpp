// SPDX-License-Identifier: LGPL-3.0-or-later
// Size classes of the rules (contract 05): 1/16 octave of a length, by integer arithmetic
// only. class(t) = 16*floor(log2 t) + j, where j counts the thresholds ceil(2^(15 + i/16)),
// i = 1..15, at or below t's top 16 bits. Below 2^16 this is exactly floor(16 log2 t); above,
// a t within 2^-15 of a boundary may fall one class lower. Generators and rules share it.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sbn4::plan {

// ceil(2^(15 + i/16)) for i = 0..15.
inline constexpr uint32_t sixteenth_threshold[16] = {32768, 34219, 35734, 37316, 38968, 40694, 42495, 44377,
                                                     46341, 48393, 50536, 52773, 55109, 57549, 60097, 62758};

constexpr unsigned size_class(uint64_t t) noexcept {
    if (!t) return 0;
    const unsigned e = 63 - unsigned(__builtin_clzll(t));
    const uint64_t top = e >= 15 ? t >> (e - 15) : t << (15 - e);   // in [2^15, 2^16)
    unsigned j = 0;
    while (j < 15 && top >= sixteenth_threshold[j + 1]) ++j;
    return 16 * e + j;
}

}  // namespace sbn4::plan
