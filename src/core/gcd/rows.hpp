// SPDX-License-Identifier: LGPL-3.0-or-later
// A word matrix applied to two rows of limbs (docs/design/gcd.md section 3; libsbn v3's kernels,
// src/kernels/x86v4ifma/gcd_small_core.hpp and gcd_small.cpp). M = (u00 u01; u10 u11), entries below 2^63:
// - reduce: (a, b) <- M^-1 (a, b) = (u11 a - u01 b, u00 b - u10 a), exact and nonnegative (the caller's reduction
//   matrix of these values: a Lehmer head's). Signed carries.
// - compose: (x, y) <- (u00 x + u10 y, u01 x + u11 y), a row of a reduction matrix times M from the right (the matrix
//   accumulating Lehmer heads). Unsigned carries; the caller's rows have room for the result.
// In place, n >= 1 limbs. The vector paths (AVX-512 IFMA; private to rows.cpp) carry eight limbs at once and stitch
// the rare blocks whose carries chain (a limb 0 or all ones) exactly in scalar code. Two splits of a 64-bit limb by a
// 63-bit coefficient: 52-bit IFMA digits (seven partial products) and 32-bit halves (four vpmuludq); v3 measured the
// halves faster in the HGCD leaves (from 16 limbs), the 52-bit split in the small GCD (from 48).
#pragma once
#include "core/gcd/head.hpp"
#include <cstddef>

namespace sbn4::core::gcd {

enum class row_split : uint8_t { scalar = 0, ifma52 = 1, half32 = 2 };

// The limbs n of the result less one when both rows' top limbs became zero, else n.
size_t rows_reduce(limb *a, limb *b, size_t n, const word_matrix &m, row_split split) noexcept;
// Variant for disjoint stripe reduction in a parallel leaf: leaves (ca_out, cb_out) signed carries in [-2^63+1, 2^63-1].
void rows_reduce_stripe(limb *a, limb *b, size_t n, const word_matrix &m, int64_t &ca_out, int64_t &cb_out) noexcept;
void rows_compose(limb *x, limb *y, size_t n, const word_matrix &m, row_split split) noexcept;

// The splits by length: the small GCD's rows (52-bit digits from rows_vector_from limbs), the HGCD leaves' (halves
// from rows_half_from).
inline constexpr size_t rows_vector_from = 48, rows_half_from = 16;
inline row_split small_split(size_t n) noexcept { return n >= rows_vector_from ? row_split::half32 : row_split::scalar; }
inline row_split leaf_split(size_t n) noexcept { return n >= rows_half_from ? row_split::half32 : row_split::scalar; }

// The persistent radix-2^52 rows of the small GCD from rows_persistent_from limbs (digits in u64 words, values below
// 2^52): (a, b) <- M^-1 (a, b) as reduce, entries below 2^63 (above 2^52 an exact scalar pass). The digits n less
// the top zero digits of both.
inline constexpr size_t rows_persistent_from = 160;
size_t rows_reduce52(limb *a, limb *b, size_t n, const word_matrix &m) noexcept;

}  // namespace sbn4::core::gcd
