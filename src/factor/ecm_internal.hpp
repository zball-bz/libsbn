// SPDX-License-Identifier: LGPL-3.0-or-later
// Internal interfaces connecting ecm_curves.cpp, avx512/ecm_edwards8.cpp, ecm_stage2_poly.cpp, and ecm.cpp.
#pragma once
#include "factor/ecm.hpp"
#include <atomic>

namespace sbn4::factor::detail {

// Generate `count` (1..8) BBLP Theorem 5.3 Edwards (a = +1) curves + non-torsion starting points directly mod N.
// Writes standard residues in [0, N) into d_arr, x1_arr, y1_arr (each `count * nm` limbs).
// If any denominator shares a non-trivial factor with N, sets found = true and writes factor_out[0..factor_limbs).
status ecm_gen_curves_t2x8(const exec &e, const core::limb *n, size_t nm, uint64_t seed_start, size_t count,
                           core::limb *d_arr, core::limb *x1_arr, core::limb *y1_arr, core::limb *factor_out,
                           size_t &factor_limbs, bool &found,
                           const plan::tuning &tu = plan::default_tuning()) noexcept;

// I/O block for one 8-curve AVX-512 IFMA batch (105..1038 bits, D in 2..20 via ring8_wide<D, true>).
struct ecm_batch8_io {
    const core::limb *n = nullptr;
    size_t nm = 0;
    size_t bits = 0;
    // Inputs: 8 curves in standard [0, N) representation (8 * nm limbs each).
    const core::limb *d_arr = nullptr;
    const core::limb *x1_arr = nullptr;
    const core::limb *y1_arr = nullptr;
    // Stage 1 schedule (shared read-only across all threads).
    const stage1_wnaf_schedule *sched = nullptr;
    // Stage 2A (8-lane SIMD affine BSGS) parameters when run_bsgs == true.
    bool run_bsgs = false;
    bool need_mont_out = false;   // true when Stage 2B (poly) will follow Stage 1
    uint64_t B1 = 0;
    uint64_t B2 = 0;
    uint64_t D_wheel = 210;
    const uint32_t *babies = nullptr;
    size_t d_F = 0;
    uint64_t j_lo = 1;
    uint64_t j_hi = 0;
    // Optional cross-thread early-stop signal.
    const std::atomic<bool> *stop_flag = nullptr;
    // Outputs when need_mont_out == true (8 * nm limbs each, standard [0, N) residues).
    core::limb *mont_u_arr = nullptr;
    core::limb *mont_w_arr = nullptr;
    core::limb *mont_a24_arr = nullptr;
    // Factor result (when found == true).
    core::limb *factor_out = nullptr;
    size_t factor_limbs = 0;
    bool found = false;
    uint8_t stage = 0;
};

// AVX-512 8-lane Edwards Stage 1 (+ optional 8-lane Montgomery BSGS Stage 2A) entry point.
// Implemented in src/factor/avx512/ecm_edwards8.cpp (ISA-isolated).
status ecm_edwards8_batch_avx512(const exec &e, ecm_batch8_io &io,
                                 const plan::tuning &tu = plan::default_tuning()) noexcept;

// Single-curve Montgomery Stage 2B (src/poly/ multipoint evaluation) for a curve given as projective
// Montgomery point Q = (u : w) and affine a24 = (1 - d)^-1 mod N (standard [0, N) residues).
status ecm_stage2_poly_one(const exec &e, const core::limb *n, size_t nm, const core::limb *u_std,
                           const core::limb *w_std, const core::limb *a24_std, const stage2_wheel_spec &ws,
                           const uint32_t *babies, core::limb *factor_out, size_t &factor_limbs, bool &found,
                           const plan::tuning &tu = plan::default_tuning()) noexcept;

// Arbitrary-precision scalar fallback for single curve (handles > 1038 bits or non-AVX-512):
// Edwards a = +1 w-NAF Stage 1 + birational map -> Stage 2A/2B.
status ecm_scalar_one(const exec &e, const core::limb *n, size_t nm, const core::limb *d_std,
                      const core::limb *x1_std, const core::limb *y1_std, const stage1_wnaf_schedule &sched,
                      const stage2_wheel_spec &ws, const uint32_t *babies, uint64_t B1, uint64_t B2,
                      const std::atomic<bool> *stop_flag, core::limb *factor_out, size_t &factor_limbs, bool &found,
                      uint8_t &stage, const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor::detail
