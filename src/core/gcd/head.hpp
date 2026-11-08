/* hgcd2.c

   THE FUNCTIONS IN THIS FILE ARE INTERNAL WITH MUTABLE INTERFACES.  IT IS ONLY
   SAFE TO REACH THEM THROUGH DOCUMENTED INTERFACES.  IN FACT, IT IS ALMOST
   GUARANTEED THAT THEY'LL CHANGE OR DISAPPEAR IN A FUTURE GNU MP RELEASE.

Copyright 1996, 1998, 2000-2004, 2008, 2012, 2019 Free Software Foundation,
Inc.

This file is part of the GNU MP Library.

The GNU MP Library is free software; you can redistribute it and/or modify
it under the terms of either:

  * the GNU Lesser General Public License as published by the Free
    Software Foundation; either version 3 of the License, or (at your
    option) any later version.

or

  * the GNU General Public License as published by the Free Software
    Foundation; either version 2 of the License, or (at your option) any
    later version.

or both in parallel, as here.

The GNU MP Library is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received copies of the GNU General Public License and the
GNU Lesser General Public License along with the GNU MP Library.  If not,
see https://www.gnu.org/licenses/.  */

// The leading-word reduction of the Lehmer step (docs/design/gcd.md section 3), adapted from GNU MP hgcd2.c and
// hgcd2-div.h (method 2, the bit-wise division) through libsbn v3 (src/kernels/x86v4ifma/gcd_head.hpp): the two-word
// division by the hardware's 128/64 quotient with a one-step correction (bit-wise only for a quotient above the
// divisor's top word), and a quotient observer for the Jacobi symbol (core/gcd/jacobi.hpp).
#pragma once
#include <cstdint>

namespace sbn4::core::gcd {

using limb = uint64_t;
using u128 = unsigned __int128;

// A reduction matrix: original = M reduced, nonnegative entries, determinant 1 (docs/design/gcd.md section 2).
struct word_matrix {
    limb u[2][2];
};

// The quotient observer's no-op: observe(d, q) for every committed quotient q, d = 1 when a -= q b, 0 when b -= q a.
struct no_observer {
    void operator()(unsigned, limb) const noexcept {}
};

namespace detail {

inline void sub_dd(limb &h, limb &l, limb ah, limb al, limb bh, limb bl) noexcept {
    l = al - bl;
    h = ah - bh - (al < bl);
}

// GMP hgcd2-div.h, bit-wise two-word division (method 2).
inline limb div2_bits(limb *r, limb nh, limb nl, limb dh, limb dl) noexcept {
    unsigned s = unsigned(__builtin_clzll(dh) - __builtin_clzll(nh));
    u128 n = (u128(nh) << 64) | nl, d = ((u128(dh) << 64) | dl) << s;
    limb q = 0;
    do {
        q <<= 1;
        if (n >= d) {
            n -= d;
            ++q;
        }
        d >>= 1;
    } while (s--);
    r[0] = limb(n);
    r[1] = limb(n >> 64);
    return q;
}

// floor((nh, nl) / (dh, dl)) and the remainder, (nh, nl) >= (dh, dl): the top words' quotient q0 is at most one above
// the true quotient when q0 <= dh (the hardware division then fits), else the bit-wise division.
inline limb div2(limb *r, limb nh, limb nl, limb dh, limb dl) noexcept {
    const limb q0 = nh / dh;
    if (q0 <= dh) {
        limb q = q0;
        const u128 p = u128(q) * dl;
        u128 n = (u128(nh - q * dh) << 64) | nl;
        if (p > n) {
            --q;
            n += u128(dh) << 64;
            n += dl;
        }
        n -= p;
        r[0] = limb(n);
        r[1] = limb(n >> 64);
        return q;
    }
    return div2_bits(r, nh, nl, dh, dl);
}

}  // namespace detail

// The Lehmer matrix of two normalized two-word heads (a = ah B + al, b = bh B + bl, the top bit of ah or bh set): the
// quotients that the heads' values decide, until the reduced head drops below 2^Stop bits (GMP 6.3.0's hgcd2 stops at
// GMP_LIMB_BITS / 2 + 1 = 33, the default here; 44 for the persistent u52 rows; docs/proofs/exact-integer.md#hgcd).
// false (M untouched) when not even one quotient is certain (ah < 2 or bh < 2, or the first subtraction leaves below
// 2 B).
template <unsigned Stop = 33, class Observer = no_observer>
inline bool head_matrix(limb ah, limb al, limb bh, limb bl, word_matrix *M, Observer observe = {}) noexcept {
    using detail::div2;
    using detail::sub_dd;
    limb u00, u01, u10, u11;

    if (ah < 2 || bh < 2)
        return false;

    if (ah > bh || (ah == bh && al > bl)) {
        sub_dd(ah, al, ah, al, bh, bl);
        if (ah < 2)
            return false;
        u00 = u01 = u11 = 1;
        u10 = 0;
        observe(1, 1);
    } else {
        sub_dd(bh, bl, bh, bl, ah, al);
        if (bh < 2)
            return false;
        u00 = u10 = u11 = 1;
        u01 = 0;
        observe(0, 1);
    }

    if (ah < bh)
        goto subtract_a;

    for (;;) {
        if (ah == bh)
            goto done;
        if (ah < (limb(1) << 32)) {
            ah = (ah << 32) + (al >> 32);
            bh = (bh << 32) + (bl >> 32);
            break;
        }
        // a -= q b; M times (1 q; 0 1) from the right (its second column).
        sub_dd(ah, al, ah, al, bh, bl);
        if (ah < 2)
            goto done;
        if (ah <= bh) {
            u01 += u00;
            u11 += u10;
            observe(1, 1);
        } else {
            limb r[2];
            limb q = div2(r, ah, al, bh, bl);
            al = r[0];
            ah = r[1];
            if (ah < 2) {
                // a is too small, but q is correct.
                u01 += q * u00;
                u11 += q * u10;
                observe(1, q);
                goto done;
            }
            q++;
            u01 += q * u00;
            u11 += q * u10;
            observe(1, q);
        }
    subtract_a:
        if (ah == bh)
            goto done;
        if (bh < (limb(1) << 32)) {
            ah = (ah << 32) + (al >> 32);
            bh = (bh << 32) + (bl >> 32);
            goto subtract_a1;
        }
        // b -= q a; M times (1 0; q 1) from the right (its first column).
        sub_dd(bh, bl, bh, bl, ah, al);
        if (bh < 2)
            goto done;
        if (bh <= ah) {
            u00 += u01;
            u10 += u11;
            observe(0, 1);
        } else {
            limb r[2];
            limb q = div2(r, bh, bl, ah, al);
            bl = r[0];
            bh = r[1];
            if (bh < 2) {
                u00 += q * u01;
                u10 += q * u11;
                observe(0, q);
                goto done;
            }
            q++;
            u00 += q * u01;
            u10 += q * u11;
            observe(0, q);
        }
    }

    // Single precision loop. The least significant half limb is gone, so M is not truly maximal (GMP's note).
    for (;;) {
        ah -= bh;
        if (ah < (limb(1) << Stop))
            break;
        if (ah <= bh) {
            u01 += u00;
            u11 += u10;
            observe(1, 1);
        } else {
            limb q = ah / bh;
            ah -= q * bh;
            if (ah < (limb(1) << Stop)) {
                u01 += q * u00;
                u11 += q * u10;
                observe(1, q);
                break;
            }
            q++;
            u01 += q * u00;
            u11 += q * u10;
            observe(1, q);
        }
    subtract_a1:
        bh -= ah;
        if (bh < (limb(1) << Stop))
            break;
        if (bh <= ah) {
            u00 += u01;
            u10 += u11;
            observe(0, 1);
        } else {
            limb q = bh / ah;
            bh -= q * ah;
            if (bh < (limb(1) << Stop)) {
                u00 += q * u01;
                u10 += q * u11;
                observe(0, q);
                break;
            }
            q++;
            u00 += q * u01;
            u10 += q * u11;
            observe(0, q);
        }
    }

done:
    M->u[0][0] = u00;
    M->u[0][1] = u01;
    M->u[1][0] = u10;
    M->u[1][1] = u11;
    return true;
}

}  // namespace sbn4::core::gcd
