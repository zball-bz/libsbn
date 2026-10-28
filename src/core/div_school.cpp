// SPDX-License-Identifier: LGPL-3.0-or-later
// Schoolbook division (core/div_school.hpp).
#include "core/div_school.hpp"
#include "common/check.hpp"
#include "core/div_word.hpp"
#include "core/word.hpp"
#include <cstring>

namespace sbn4::core {

namespace {

using divword::u128;

// The chunk's quotient: X[0 .. c + dn), its top dn limbs below D (normalized: d its limbs, v the 3/2 reciprocal of its
// top two); q[0 .. c) the quotient limbs, the remainder left in X[0 .. dn). The window of quotient limb i is
// X[i .. i + dn], its top limb n1 in a register.
void chunk(limb *q, limb *X, size_t c, const limb *d, size_t dn, limb v) noexcept {
    const limb d1 = d[dn - 1], d0 = d[dn - 2];
    limb n1 = X[c + dn - 1];
    for (size_t i = c; i-- > 0;) {
        limb *w = X + i;
        limb qi;
        if (n1 == d1 && w[dn - 1] == d0) [[unlikely]] {
            // the window's top two limbs are D's: the 3/2 step's input would not be below D; the limb is B - 1
            qi = ~limb(0);
            (void)submul_1(w, d, dn, qi);
            n1 = w[dn - 1];
        } else {
            limb r1, r0;
            qi = divword::div_3by2(r1, r0, n1, w[dn - 1], w[dn - 2], d1, d0, v);
            // window - qi D = (r1, r0) B^(dn-2) + w[0 .. dn-2) - qi d[0 .. dn-2)
            const limb cy = submul_1(w, d, dn - 2, qi);
            const limb b0 = r0 < cy;
            r0 -= cy;
            const limb b1 = r1 < b0;
            r1 -= b0;
            if (b1) [[unlikely]] {   // one too large: add D back (the borrow out of (r1, r0) wraps away)
                --qi;
                const limb cl = add_n(w, w, d, dn - 2);
                const u128 t = ((u128(r1) << 64) | r0) + ((u128(d1) << 64) | d0) + cl;
                r1 = limb(t >> 64), r0 = limb(t);
            }
            w[dn - 1] = r1, w[dn - 2] = r0;
            n1 = r1;
        }
        q[i] = qi;
    }
}

}  // namespace

void div_school(limb *q, limb *r, const limb *n, size_t nn, const limb *d, size_t dn, limb *work) noexcept {
    SBN4_REQUIRE(dn >= 3 && d[dn - 1] != 0, "div_school: a divisor of at least three limbs");
    if (!nn) return;
    const unsigned c = unsigned(__builtin_clzll(d[dn - 1])), cc = 64 - c;   // shifts by cc only where c > 0
    limb *D = work, *X = work + dn;
    if (c) {
        for (size_t i = dn; i-- > 1;) D[i] = d[i] << c | d[i - 1] >> cc;
        D[0] = d[0] << c;
    } else {
        std::memcpy(D, d, dn * sizeof(limb));
    }
    const limb v = divword::reciprocal_3by2(D[dn - 1], D[dn - 2]);
    // The shifted value (R B^nn + N) 2^c: R 2^c < D fits dn limbs, N's top c bits join its low limb (zero there).
    size_t at = nn, cl = at < div_school_chunk ? at : div_school_chunk;
    limb *T = X + cl;
    if (c) {
        for (size_t i = dn; i-- > 1;) T[i] = r[i] << c | r[i - 1] >> cc;
        T[0] = r[0] << c | n[nn - 1] >> cc;
    } else {
        std::memcpy(T, r, dn * sizeof(limb));
    }
    for (;;) {
        // the chunk n[at - cl .. at) shifted, each limb taking the top bits of the one below it
        const limb *src = n + (at - cl);
        if (c) {
            for (size_t j = cl; j-- > 1;) X[j] = src[j] << c | src[j - 1] >> cc;
            X[0] = src[0] << c | (at > cl ? src[-1] >> cc : 0);
        } else {
            std::memcpy(X, src, cl * sizeof(limb));
        }
        chunk(q + (at - cl), X, cl, D, dn, v);
        at -= cl;
        if (!at) break;
        const size_t next = at < div_school_chunk ? at : div_school_chunk;
        std::memmove(X + next, X, dn * sizeof(limb));
        cl = next;
    }
    if (c) {
        for (size_t i = 0; i + 1 < dn; ++i) r[i] = X[i] >> c | X[i + 1] << cc;
        r[dn - 1] = X[dn - 1] >> c;
    } else {
        std::memcpy(r, X, dn * sizeof(limb));
    }
}

}  // namespace sbn4::core
