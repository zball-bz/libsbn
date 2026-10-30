// SPDX-License-Identifier: LGPL-3.0-or-later
// The powers of the radix trees (docs/design/radix.md section 5): P(m) = o^(64 m) for the odd part o of the base, at
// the capacity core::radix::power_limbs(m) (the logarithm bound, so every size is deterministic; the top limbs may be
// zero). o^64 and o^128 come from a compile-time table (31 odd values, 18 limbs each); the rest are squares and
// products. Temporaries from e.stack (rewound before return; radix_power_bytes quotes them).
#pragma once
#include "core/radix/geometry.hpp"
#include "plan/exec.hpp"
#include "plan/mul.hpp"

namespace sbn4::plan {

// The seed powers o^64 (6 limbs) and o^128 (12 limbs), zero-padded; o odd in 3..63.
const core::limb *radix_seed_power(unsigned odd, unsigned k) noexcept;   // k = 0: o^64, 1: o^128

// r[0 .. power_limbs(m)) = P(m), m >= 1, by binary exponentiation from P(1) (P(2) from the table).
uint64_t radix_power_bytes(const core::radix::base_info &, uint64_t m, const mul_rule &) noexcept;
void radix_power(const exec &e, core::limb *r, const core::radix::base_info &, uint64_t m, const mul_rule &) noexcept;

// r[0 .. radix_odd_power_limbs(count)) = o^count, count >= 1: P(count / 64) times o^(count mod 64) (at most 6 limbs);
// the room is P's capacity plus the small factor's limbs (the top limbs may be zero).
size_t radix_odd_power_limbs(const core::radix::base_info &, uint64_t count) noexcept;
uint64_t radix_odd_power_bytes(const core::radix::base_info &, uint64_t count, const mul_rule &) noexcept;
void radix_odd_power(const exec &e, core::limb *r, const core::radix::base_info &, uint64_t count, const mul_rule &) noexcept;

// r[0 .. power_limbs(2m)) = P(m)^2 from p = P(m) at its capacity; r has room for 2 power_limbs(m) limbs.
uint64_t radix_power_square_bytes(const core::radix::base_info &, uint64_t m, const mul_rule &) noexcept;
void radix_power_square(const exec &e, core::limb *r, const core::limb *p, const core::radix::base_info &, uint64_t m,
                        const mul_rule &) noexcept;

}  // namespace sbn4::plan
