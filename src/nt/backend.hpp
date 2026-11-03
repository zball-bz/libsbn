// SPDX-License-Identifier: LGPL-3.0-or-later
// The number-theory kernels a target provides (docs/design/layout.md 2.2), in namespace sbn4::nt::kernel:
//   presieve_pass<K0, K1>(sieve, blocks, off): the 64-byte blocks sieve[0 .. 64 blocks) = (K0 = 0: all ones, else
//     themselves) AND the pattern tables K0 .. K1 - 1 (gen::presieve_table) read from their offsets off[K0 .. K1),
//     each offset advanced by 64 a block modulo its period (gen::presieve_period);
//   bit_offsets(offsets): offsets[0 .. 64) once, then put32(x, base, out) (base() the 32-bit base) / put64(x, base, out) = popcount(x) with
//     out[i] = base + offsets[b_i] for x's set bits b_0 < b_1 < ... (out has 64 entries of slack past the count);
//   popcount_bytes(p, n): the set bits of p[0 .. n).
#pragma once
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI2__) && defined(__AVX512VPOPCNTDQ__)
#include "nt/avx512/sieve.hpp"
#else
#error "nt: no kernel backend for this target (docs/design/layout.md 2.2)"
#endif
