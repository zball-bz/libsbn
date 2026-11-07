// SPDX-License-Identifier: LGPL-3.0-or-later
// cos(pi a / b) for 0 < a / b < 1/2 at any precision (docs/design/partitions.md 4.3; docs/proofs/partitions.md 5):
// c = cos(pi a / b) is a simple root of U_{b-1} (U_{b-1}(cos t) = sin(b t) / sin t), and Newton's step
//   x <- x - (-1)^a U_{b-1}(x) (x^2 - 1) / b
// (the derivative U'_{b-1}(c) = (-1)^a b / (c^2 - 1) taken at x: still quadratic) from a double's value, doubling the
// precision; T_b and U_{b-1} by the ladder T_2n = 2 T_n^2 - 1, U_2n-1 = 2 T_n U_n-1, T_n+1 = x T_n - (1 - x^2) U_n-1,
// U_n = T_n + x U_n-1: 2 log2 b + 3 popcount(b) products per step, against the bit-burst cosine's ~190 (2026-11-07
// probe, 65536 limbs). Below cospi_min_limbs the S kernel's cosine is the faster. The start is the fp cosine at 3
// limbs; a step from error 2^-P' to 2^-P takes P' = ceil((P + 2h) / 2), h = ceil(log2(1 / sin(pi a / b))) + 3
// (Newton's constant 1 / (2 sin^2), docs/proofs/partitions.md 5).
#pragma once
#include "core/fp/format.hpp"
#include "team/exec.hpp"

namespace sbn4::partitions {

// The switch: cospi from these limbs on, by b (2026-11-07 probe on one CPU, cospi / fp cos: b = 18 0.49 at 64 limbs,
// 0.06 at 65536; b = 600 0.98 at 200, 0.17 at 65536; b = 30011 1.85 at 200, 0.82 at 512, 0.38 at 65536)
constexpr int64_t cospi_min_limbs(uint64_t b) noexcept {
    return b <= 32 ? 48 : b <= 1024 ? 200 : b <= (uint64_t(1) << 16) ? 400 : 1024;
}

// z (fp::cos_need of a value in (0, 1) at leps: -((leps - 2) >> 6) limbs, plus one) = cos(pi a / b) within 2^leps,
// gcd(a, b) = 1, 0 < 2 a < b, b < 2^40; temporaries from e.stack (rewound), products on e.team.
// pi: within 2^-212 (its top 4 limbs are read).
fp::fxr cospi(const exec &e, fp::limb *z, const fp::fx &pi, uint64_t a, uint64_t b, int64_t leps) noexcept;
// e.stack's bytes cospi takes at most for that precision (an upper bound)
uint64_t cospi_frame_bytes(uint64_t b, int64_t leps, unsigned threads) noexcept;

}  // namespace sbn4::partitions
