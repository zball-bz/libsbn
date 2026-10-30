// SPDX-License-Identifier: LGPL-3.0-or-later
// The GCD and Jacobi symbol of operands up to small_max limbs (docs/design/gcd.md section 3; libsbn v3's small GCD,
// src/kernels/x86v4ifma/gcd_small.cpp, jacobi_small.cpp): Lehmer steps by head matrices (core/gcd/head.hpp) applied
// to the operands' rows (core/gcd/rows.hpp: u64 rows, IFMA from 48 limbs; from 160 limbs the rows convert once to
// persistent radix-2^52 digits, after the first productive head), an exact remainder step where a head decides no
// quotient (a large quotient), the one- and two-word terminals, the odd-word residue for a long operand against one
// word. Inputs preserved; temporaries in the caller's work (small_work limbs); nothing allocates, nothing fails.
#pragma once
#include "core/gcd/head.hpp"
#include "core/gcd/jacobi.hpp"
#include <cstddef>

namespace sbn4::core::gcd {

inline constexpr size_t small_max = 1024;

// gcd(a, b) of words (binary); gcd(0, b) = b.
inline limb gcd_1(limb a, limb b) noexcept {
    if (!a || !b)
        return a | b;
    const unsigned s = unsigned(__builtin_ctzll(a | b));
    a >>= __builtin_ctzll(a);
    b >>= __builtin_ctzll(b);
    while (a != b) {
        const limb d = a - b;
        const unsigned z = unsigned(__builtin_ctzll(d));
        const bool less = a < b;
        const limb lo = less ? a : b;
        a = (less ? limb(0) - d : d) >> z;
        b = lo;
    }
    return a << s;
}

// gcd(a, b) of two-word values: one Lehmer head when both keep at least 97 significant bits and their high words
// differ by two or more, then binary.
u128 gcd_2(u128 a, u128 b) noexcept;

// The work limbs gcd_small and jacobi_small take for operands of an, bn limbs (top zeros counted): none when either has
// at most two limbs.
size_t small_work(size_t an, size_t bn) noexcept;

// g = gcd(a, b): an, bn <= small_max limbs, or either at most two (the other any length); top zeros allowed. The gcd's
// limbs returned (0 for gcd(0, 0)); g has room for min(an, bn) limbs when both are nonzero, else max(an, bn); only the
// returned limbs are written. work: small_work(an, bn) limbs. g, work and the inputs do not overlap (a and b may).
size_t gcd_small(limb *g, const limb *a, size_t an, const limb *b, size_t bn, limb *work) noexcept;

// The Jacobi symbol of the pair (a, b) in state s (jacobi_state::initial for (a/b) itself): the reduction's quotients
// feed s and the terminal is the symbol of the numerator over the odd denominator that s names. an, bn <= small_max,
// or either at most two (the other any length); the denominator odd; work: small_work(an, bn) limbs.
int jacobi_small(const limb *a, size_t an, const limb *b, size_t bn, limb *work, jacobi_state s) noexcept;

// (a/b), b odd and nonzero.
inline int jacobi(const limb *a, size_t an, const limb *b, size_t bn, limb *work) noexcept {
    return jacobi_small(a, an, b, bn, work, jacobi_state::initial(an ? a[0] : 0, b[0]));
}

}  // namespace sbn4::core::gcd
