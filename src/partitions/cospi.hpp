// SPDX-License-Identifier: LGPL-3.0-or-later
// cos(pi a / b) for 0 < a / b < 1/2 at any precision (docs/design/partitions.md 4.3; docs/proofs/partitions.md 5):
// c = cos(pi a / b) is a simple root of U_{b-1} (U_{b-1}(cos t) = sin(b t) / sin t), and Newton's step
//   x <- x - (-1)^a U_{b-1}(x) (x^2 - 1) / b
// (exactly N(x) - c = cos phi (1 - cos d) + sin phi (sin(b d) / b - sin d) for x = cos(theta + d)) from the fp cosine
// at 3 limbs, the precision doubling; T_b and U_{b-1} by the ladder T_2n = 2 T_n^2 - 1, U_2n-1 = 2 T_n U_n-1,
// T_n+1 = x T_n - (1 - x^2) U_n-1, U_n = T_n + x U_n-1 in fixed point (one integer limb, F fraction limbs, signs
// apart): 2 log2 b + 3 popcount(b) products of n x n limbs a step, against the bit-burst cosine's ~190 (2026-11-07
// probe, 65536 limbs). A step from error 2^-P' to 2^-P takes P' = ceil((P + 2h) / 2), h = ceil(log2(1 / sin(pi a / b)))
// + 3 (Newton's constant 1 / (2 sin^2)); the ladder keeps g = 4 (hb + 1) + 12 guard bits (b < 2^(hb+1)).
#pragma once
#include "partitions/fixed.hpp"

namespace sbn4::partitions {

// The switch: cospi from these limbs on, by b (2026-11-07 probe on one CPU, cospi / fp cos: b = 18 0.49 at 64 limbs,
// 0.06 at 65536; b = 600 0.98 at 200, 0.17 at 65536; b = 30011 1.85 at 200, 0.82 at 512, 0.38 at 65536)
constexpr int64_t cospi_min_limbs(uint64_t b) noexcept {
    return b <= 32 ? 48 : b <= 1024 ? 200 : b <= (uint64_t(1) << 16) ? 400 : 1024;
}

namespace detail {
// z[0 .. Fz) = cos(pi a / b) B^Fz within 2 units (the value < 1); gcd(a, b) = 1, 0 < 2a < b < 2^40; pi within 2^-212
// (its top 5 limbs are read; in a metering pass not at all). Temporaries from c (rewound).
template <bool Meter> void cospi_run(ctx<Meter> &c, limb *z, size_t Fz, const fx &pi, uint64_t a, uint64_t b) noexcept;
// A bound on cospi_run's frame for any a, b < 2^40 and Fz <= fz_max on `threads` ranks
uint64_t cospi_frame_bound(size_t fz_max, unsigned threads) noexcept;
}  // namespace detail

}  // namespace sbn4::partitions
