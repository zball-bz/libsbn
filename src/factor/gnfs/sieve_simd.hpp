// SPDX-License-Identifier: LGPL-3.0-or-later
// ISA-dispatched SIMD helpers for GNFS lattice sieving (implementation in src/factor/avx512/gnfs_avx512.cpp).
// Pure C++ header with zero intrinsics (check_layout compliant).
#pragma once
#include <cstdint>

namespace sbn4::factor::gnfs {

// Scan `rows_in_reg` rows (each width `W`, multiple of 64) starting at row `j_beg` for two-sided survivors:
//   rat_acc[off] >= rat_thresh[off] && alg_acc[off] >= alg_thresh[off]
// Automatically skips even-x on even-j (since gcd(even, even) >= 2) and row j == 0 except (i=1, j=0).
// Writes surviving offsets into `surv_offs[0..max_surv)` and returns count found.
uint32_t gnfs_scan_survivors_avx512(const uint8_t *rat_acc, const uint8_t *rat_thresh, const uint8_t *alg_acc,
                                    const uint8_t *alg_thresh, uint32_t W, uint32_t j_beg, uint32_t rows_in_reg,
                                    uint16_t *surv_offs, uint32_t max_surv) noexcept;

// Fast AVX-512 row-fill add: adds constant `lp` to every byte of `row[0..W)` (W multiple of 64).
void gnfs_add_const_row_avx512(uint8_t *row, uint32_t W, uint8_t lp) noexcept;

// Fast AVX-512 small-prime pattern presieve for tiny primes p in {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31}:
// adds repeating 64-byte pattern (already rotated for current row) across `row[0..W)` using VPADDB!
void gnfs_add_pattern_row_avx512(uint8_t *row, uint32_t W, const uint8_t *pat, uint32_t p, uint32_t cur_x) noexcept;

}  // namespace sbn4::factor::gnfs
