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

// ---- The u52 middle product (docs/design/mulmid.md): v3's guarded middle (src/core/u52/mulmid.hpp, mulmid_kara.hpp:
// the IFMA band, the row stream for short sides over long bands, Harvey's Karatsuba middle product) ----

// The digits of n limbs, and the domain of v3's guarded middle: the long side up to 8192 limbs, the short side from 4
// limbs (5 digits, above the 3 guard digits) and, for the Karatsuba middle product, up to 1024 digits; a longer short
// side only under a thin band (the window and the guards at most 64 digits: 512-row strips).
constexpr size_t u52_digits(size_t n) noexcept { return (n * 64 + 51) / 52; }
inline constexpr size_t mulmid_u52_long_max = 8192;
inline constexpr size_t mulmid_u52_guards = 3;
inline constexpr size_t mulmid_u52_kara_threshold = 128;   // digits of the short side (MULMID_KARA_THRESHOLD)
constexpr bool mulmid_u52_supported(size_t an, size_t bn) noexcept {
    if (bn < 4 || bn > an || an > mulmid_u52_long_max) return false;
    const size_t na = u52_digits(bn), nb = u52_digits(an);
    return na <= 1024 || nb - na + 1 + mulmid_u52_guards <= 64;
}

// Scratch bytes of one middle product (v3 middle_guard_scratch_bytes plus the band's words): the converted operands
// with their pads, the raw band and its words, the thin strips' partial band, the Karatsuba levels on one halving
// path. mulmid_u52_band_bytes: the first four (all a short side below the Karatsuba threshold takes).
constexpr size_t mulmid_u52_band_bytes(size_t an, size_t bn) noexcept {
    const size_t a = u52_digits(bn), b = u52_digits(an), g = mulmid_u52_guards;
    auto padded = [](size_t words) { return (words * 8 + 63) & ~size_t(63); };
    return padded(a + 24) + padded(b + 64) + padded(b - a + 1 + g + 24) + padded((52 * (b - a + 3 + g) + 63) / 64 + 8) +
           64;
}
constexpr size_t mulmid_u52_scratch_bytes(size_t an, size_t bn) noexcept {
    const size_t a = u52_digits(bn), b = u52_digits(an);
    auto padded = [](size_t words) { return (words * 8 + 63) & ~size_t(63); };
    size_t bytes = mulmid_u52_band_bytes(an, bn) + 128;
    if (a > 1024) bytes += padded(b - a + 23);
    if (b - a + 7 < a) return bytes;
    for (size_t n = a; n >= mulmid_u52_kara_threshold;) {
        const size_t strip = n >= 4 * mulmid_u52_kara_threshold && (n & 7) >= 5 ? n & 7 : n & 1;
        if (strip) {
            n -= strip;
            continue;
        }
        const size_t m = n / 2;
        bytes += 8 * (((3 * m + 38) & ~size_t(7)) + ((m + 15) & ~size_t(7)) + 3 * ((m + 9) & ~size_t(7)));
        n = m;
    }
    return bytes;
}

// r[0 .. an-bn+1) = floor(a*b / B^(bn-1)) + c mod B^(an-bn+1), c = -1 or 0, for mulmid_u52_supported(an, bn) (a the
// long side): the band of the digit diagonals from 3 below the short side's top over the long side's, exact, then the
// window's bits (its bottom at least 96 bits above the band's; docs/proofs/mulmid-error.md). Scratch on the machine
// stack, mulmid_u52_scratch_bytes(an, bn). r disjoint from a and b.
void mulmid_u52(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept;

}  // namespace sbn4::core
