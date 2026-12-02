// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS 2D special-q Gauss-reduced lattice, ideal projection into q-lattice,
// Franke-Kleinjung p-lattice reduction (`plattice`), and piecewise-linear norm log initialization.
// Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "factor/gnfs/poly.hpp"
#include <cstdint>

namespace sbn4::factor::gnfs {

// Reduced 2D basis for special-q ideal lattice L_q = {(a, b) : a == b * rq (mod q)}:
//   a = i * a0 + j * a1
//   b = i * b0 + j * b1
// with |a0 * b1 - a1 * b0| == q and skewed-Gauss short basis vectors.
struct qlattice {
    uint64_t q = 0;
    uint64_t rq = 0;
    int64_t a0 = 0, b0 = 0;
    int64_t a1 = 0, b1 = 0;
    double log2_q = 0.0;
};

// Skewed 2D Gauss reduction of L_q = Z*(q, 0) + Z*(rq, 1) minimizing a^2 / skew + b^2 * skew.
void qlattice_reduce(uint64_t q, uint64_t rq, double skew, qlattice &out) noexcept;

// Dynamic CADO-NFS-style sieve height truncation J_eff <= J for skewed basis L:
// avoids wasting upper rows where ||e1||_s * j >> ||e0||_s * (W/2).
// Always returns a multiple of `rows_in_reg` in [rows_in_reg, J].
uint32_t qlattice_effective_j(const qlattice &L, double skew, uint32_t W, uint32_t J, uint32_t rows_in_reg) noexcept;

// Transform factor base ideal (p, r) (affine r < p, or projective r == p) into (i, j) coordinates of L_q:
//   returns R_p in [0, p) such that i == j * R_p (mod p),
//   or returns p if projective in (i, j) (i.e. p | j),
//   or returns UINT32_MAX if (p, r) is the special-q ideal itself (divides every point of L_q).
uint32_t transform_ideal_to_qlat(const qlattice &L, uint32_t p, uint32_t r) noexcept;

// Franke-Kleinjung (2005) O(1)-per-hit reduced p-lattice step for p >= W (W = 2^I) and 0 < R_p < p.
// Starting at linear index k = W/2 (point (i, j) = (0, 0)), the next lattice point in [-W/2, W/2) x Z_{>0}
// in strictly increasing k = j * W + (i + W/2) order is:
//   x = k & (W - 1);
//   k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
struct plattice_step {
    uint32_t a0;
    uint32_t w_minus_a1;
    uint64_t inc0;
    uint64_t inc1;
    uint64_t inc2;
};

// Exact Franke-Kleinjung Euclidean reduction for p >= W and 0 < R_p < p.
void plattice_reduce(uint32_t p, uint32_t R_p, uint32_t W, plattice_step &out) noexcept;

// Initialize quantized log2-norm threshold arrays `rat_thresh[0..reg_len)` and `alg_thresh[0..reg_len)`
// for bucket region starting at row `j_beg` (covering `rows_in_reg = reg_len / W` consecutive rows).
// Each byte stores `clamp(round((log2(|norm|) - fudge) * scale), 0, 255)` so a point is a survivor iff
// `sieve_acc[pos] >= thresh[pos]`!
void init_region_thresholds(const gnfs_poly &P, const qlattice &L, uint32_t W, uint32_t j_beg, uint32_t rows_in_reg,
                            float log_scale0, float log_scale1, float fudge0, float fudge1, uint8_t *rat_thresh,
                            uint8_t *alg_thresh) noexcept;

}  // namespace sbn4::factor::gnfs
