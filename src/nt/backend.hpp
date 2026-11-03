// SPDX-License-Identifier: LGPL-3.0-or-later
// The number-theory kernels a target provides (docs/design/layout.md 2.2), in namespace sbn4::nt::kernel:
//   presieve_pass<K0, K1>(sieve, blocks, off): the 64-byte blocks sieve[0 .. 64 blocks) = (K0 = 0: all ones, else
//     themselves) AND the pattern tables K0 .. K1 - 1 (gen::presieve_table) read from their offsets off[K0 .. K1),
//     each offset advanced by 64 a block modulo its period (gen::presieve_period);
//   bit_offsets(offsets): offsets[0 .. 64) once, then put32(x, base, out) (base() the 32-bit base) / put64(x, base, out) = popcount(x) with
//     out[i] = base + offsets[b_i] for x's set bits b_0 < b_1 < ... (out has 64 entries of slack past the count);
//   popcount_bytes(p, n): the set bits of p[0 .. n);
//   ring8<D, Lazy> (optional; SBN4_NT_RING8_KERNEL says whether there is one): the 8-lane Montgomery ring of
//     nt/lanes.hpp (the contract there; without a kernel nt::ring8 is the portable reference);
//   trial_mask8(x, inv, lim) (optional, SBN4_NT_TRIAL_KERNEL): bit l set when prime l of a group of 8 divides x
//     (inv[l] = p^-1 mod 2^64, lim[l] = floor((2^64 - 1) / p), 64-byte aligned; x inv <= lim exactly when p | x);
//     trial_mask8_52 the same for x < 2^52 modulo 2^52 (IFMA), trial_mask16 for x < 2^32, 16 primes modulo 2^32.
#pragma once
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI2__) && defined(__AVX512VPOPCNTDQ__)
#include "nt/avx512/sieve.hpp"
#else
#error "nt: no kernel backend for this target (docs/design/layout.md 2.2)"
#endif
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512IFMA__)
#include "nt/avx512/lanes.hpp"
#define SBN4_NT_RING8_KERNEL 1
#else
#define SBN4_NT_RING8_KERNEL 0
#endif
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512IFMA__)
#include "nt/avx512/trial.hpp"
#define SBN4_NT_TRIAL_KERNEL 1
#else
#define SBN4_NT_TRIAL_KERNEL 0
#endif
