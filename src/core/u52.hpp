// SPDX-License-Identifier: LGPL-3.0-or-later
// S-tier u52 products (contract 03): radix-2^52 IFMA basecase, Karatsuba and Toom-3x
// ladder, ported from libsbn v3. The entry places its scratch on the machine stack;
// the declared stack bound is u52_scratch_bytes + a constant (spec/entries.json), and
// the range is set by the 512 KiB call-chain budget (contract 01).
#pragma once
#include "core/word.hpp"

namespace sbn4::core {

// The S-tier range of both operands. At 2048 x 2048 limbs the scratch is 283 KiB.
inline constexpr size_t u52_max_limbs = 2048;

// Scratch bytes of one product: the converted operands and product, 2*(va+vb)
// 64-byte vectors, plus the recursive envelope S(D) <= 5D+64 digits when the shorter
// side reaches the Karatsuba threshold (112 digits). Proof: docs/proofs/u52-scratch.md.
constexpr size_t u52_scratch_bytes(size_t an, size_t bn) noexcept {
    const size_t a = (an * 64 + 51) / 52, b = (bn * 64 + 51) / 52, d = a + b;
    const size_t va = (a + 7) / 8 + 1, vb = (b + 7) / 8 + 1;
    const bool leaf = (a < b ? a : b) < 112;
    const size_t recursive = leaf ? 0 : ((5 * d + 64 + 7) / 8) * 64;
    return 128 * (va + vb) + recursive;
}

// r[0 .. an+bn) = a * b; 1 <= an, bn <= u52_max_limbs; r disjoint from a and b.
// a == b with an == bn takes the square kernels.
void mul_u52(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept;

// r[0 .. n) = a * b mod 2^(64 n) (the low half; n limbs of each operand are read);
// 1 <= n <= u52_max_limbs; r disjoint from a and b; a == b squares. Scratch on the machine
// stack, at most u52_scratch_bytes(n, n). Above the basecase's square shapes (24 digits) the
// block-diagonal kernel stops at the last output vector the low half needs: about half the
// IFMA work of the product. Quadratic: the mullo route picks it only where it pays.
void mullo_u52(limb *r, const limb *a, const limb *b, size_t n) noexcept;

// r[0 .. 2n) = a^2; 1 <= n <= u52_max_limbs; r disjoint from a.
inline void sqr_u52(limb *r, const limb *a, size_t n) noexcept { mul_u52(r, a, n, a, n); }

}  // namespace sbn4::core
