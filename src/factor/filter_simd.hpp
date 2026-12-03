// SPDX-License-Identifier: LGPL-3.0-or-later
// ISA-dispatched SIMD helpers for relation filtering (implementation in src/factor/avx512/filter_avx512.cpp).
// Pure C++ header with zero intrinsics (check_layout compliant).
#pragma once
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

// Fused AVX-512 (VL+F) sorted symmetric difference for Step 5 Markowitz merge:
//   - Merges strictly increasing `rcols[0..wr)` and `pcols[0..wp)` (all values < UINT32_MAX) into `dst`.
//   - Caller MUST ensure `dst` has capacity >= `wr + wp + 16u` (for unmasked 32-byte register-compress stores).
//   - For each tracked pivot column `ip in [0, wp_trk)`:
//       * If `pcols[ip]` cancelled against an equal entry in `rcols`, sets bit `ip` in `cancel_bits[ip >> 6]`.
//       * Otherwise emits `pcols[ip]` into `dst` and leaves bit `ip` clear.
//   - Caller must provide zero-initialized `cancel_bits` of length `(wp_trk + 63u) / 64u`.
//   - Returns exact output count `nw`.
size_t filter_merge_row_u32_avx512(const uint32_t *rcols, size_t wr, const uint32_t *pcols, size_t wp,
                                   uint32_t wp_trk, uint32_t *dst, uint64_t *cancel_bits) noexcept;

}  // namespace sbn4::factor
