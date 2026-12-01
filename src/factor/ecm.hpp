// SPDX-License-Identifier: LGPL-3.0-or-later
// General Elliptic Curve Method (EECM / ECM) over Z / N Z:
//   - Stage 1: Edwards (a = +1) BBLP Theorem 5.3 (Z/2Z x Z/8Z torsion, alpha ~ -2.87) in HWCD extended coordinates
//     with chunked signed w-NAF (mixed affine additions, ~7.0 M/bit, zero branch divergence across 8 SIMD lanes)
//     running 8 curves simultaneously on 0-spill AVX-512 IFMA core::mont::ring8_wide<D, true> (up to 1038 bits),
//     plus arbitrary-precision fallback above 1038 bits.
//   - Stage 1 -> 2: birational map to Montgomery x-only u = (Z + Y)/(Z - Y), a24 = (1 - d)^-1.
//   - Stage 2: dual-tier (8-lane SIMD affine BSGS for small/medium B2; src/poly/ Bostan-Lecerf-Schost multipoint
//     evaluation with resultant duality G_k(f_i) and exact zero-collision backtracking for large B2).
//   - Parallelism: sbn4::team runs independent 8-curve batches across workers with atomic early-stop.
// Zero heap allocation, zero TLS; all buffers live in caller-provided frames. Public callers include api/factor.hpp.
#pragma once
#include "factor/factor_common.hpp"

namespace sbn4::factor {

enum class ecm_family : uint8_t {
    edwards_t2x8 = 0,   // BBLP Thm 5.3: x^2 + y^2 = 1 + d*x^2*y^2, Z/2Z x Z/8Z torsion (16 | #E(Fp))
};

struct ecm_params {
    uint64_t B1 = 10000;
    uint64_t B2 = 0;                                    // 0 -> auto (default 100 * B1 when stage2 != none)
    uint32_t curves = 64;                               // curves to try (rounded up to 8-lane batch on AVX-512)
    uint64_t seed = 1;                                  // starting curve index >= 1 (deterministic stream)
    ecm_family family = ecm_family::edwards_t2x8;
    stage2_policy stage2 = stage2_policy::auto_select;
    uint8_t wnaf_w = 0;                                 // 0 -> auto (5 / 6 / 7)
};

// Single-source scratch frame quote for `ecm_run` on an `nm`-limb modulus and up to `threads` team workers.
status ecm_bytes(size_t nm, const ecm_params &p, size_t &scratch_bytes, unsigned threads = 1,
                 const plan::tuning &tu = plan::default_tuning()) noexcept;

// Run General EECM/ECM on integer n[0..nm) >= 2.
// If a non-trivial factor is found: res.found = true, res.stage in {1, 2}, factor_out[0..res.factor_limbs) holds
// a factor in [2, n - 1] (caller provides >= nm limbs in factor_out).
status ecm_run(const exec &e, const core::limb *n, size_t nm, const ecm_params &p, core::limb *factor_out,
               factor_result &res, const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor
