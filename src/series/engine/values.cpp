// SPDX-License-Identifier: LGPL-3.0-or-later
// Value operations of the engine: sums aligned by exponents (on the team for long ones), copies, the powers of two
// stripped into an exponent, windows.
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

// r = x + y aligned by the exponents (r's room: max(x, y shifted) + 2 limbs); r overlaps neither. With an exec the
// long passes (the shifted copy, the sum or difference) run on its team (plan/linear.hpp; the caller alone below
// exec_copy_min limbs), the same results.
void add(value &r, const value &x, const value &y, const exec *e) noexcept {
    if (!x.n || !y.n) {
        const value &s = x.n ? x : y;
        if (e) exec_copy(*e, r.p, s.p, s.n);
        else std::memcpy(r.p, s.p, s.n * 8);
        r.n = s.n, r.e2 = s.e2, r.neg = s.neg;
        return;
    }
    // A: the operand with the larger exponent, shifted left by the difference onto B's
    const bool x_hi = x.e2 >= y.e2;
    const value &A = x_hi ? x : y, &B = x_hi ? y : x;
    const uint64_t s = uint64_t(A.e2 - B.e2), sw = s / 64, sb = s % 64;
    if (e) exec_zero(*e, r.p, sw);
    else std::memset(r.p, 0, sw * 8);
    uint64_t n = sw + A.n;
    if (sb) {
        if (e) r.p[n++] = plan::exec_lshift_on(*e, r.p + sw, A.p, A.n, unsigned(sb));
        else {
            limb c = 0;
            for (uint64_t i = 0; i < A.n; ++i) {
                const limb v = A.p[i];
                r.p[sw + i] = v << sb | c;
                c = v >> (64 - sb);
            }
            r.p[n++] = c;
        }
    } else if (e)
        exec_copy(*e, r.p + sw, A.p, A.n);
    else
        std::memcpy(r.p + sw, A.p, A.n * 8);
    r.e2 = B.e2;
    while (n && !r.p[n - 1]) --n;
    // the sum of magnitudes, or the difference with the larger one's sign (|B| > |A 2^s| implies B.n >= n)
    const uint64_t m = sbn4::algo::max(n, B.n);
    for (uint64_t i = n; i < m; ++i) r.p[i] = 0;
    if (A.neg == B.neg) {
        if (e) r.p[m] = plan::exec_add_on(*e, r.p, m, B.p, B.n);
        else {
            const limb c = core::add_n(r.p, r.p, B.p, B.n);
            r.p[m] = B.n < m ? core::add_1(r.p + B.n, m - B.n, c) : c;
        }
        r.n = m + 1, r.neg = A.neg;
    } else {
        // compare |A 2^s| (r.p, m limbs) with |B| (B.n limbs, zero-extended)
        int cmp = 0;
        for (uint64_t i = m; i-- > 0 && !cmp;) {
            const limb bi = i < B.n ? B.p[i] : 0;
            if (r.p[i] != bi) cmp = r.p[i] < bi ? -1 : 1;
        }
        if (cmp >= 0) {
            if (e) plan::exec_sub_on(*e, r.p, m, B.p, B.n);
            else {
                const limb b = core::sub_n(r.p, r.p, B.p, B.n);
                if (B.n < m) core::sub_1(r.p + B.n, m - B.n, b);
            }
            r.neg = A.neg;
        } else {   // r = B - r over m = B.n limbs
            if (e) plan::exec_rsub_on(*e, r.p, B.p, m);
            else core::sub_n(r.p, B.p, r.p, m);
            r.neg = B.neg;
        }
        r.n = m;
    }
    trim(r);
}
void copy(value &r, const value &x) noexcept {
    std::memcpy(r.p, x.p, x.n * 8);
    r.n = x.n, r.e2 = x.e2, r.neg = x.neg;
}
// r[0 .. n) = x's magnitude shifted left by s bits, zero above (n >= x.n + ceil(s / 64) + 1)
void shifted_copy(limb *r, uint64_t n, const value &x, uint64_t s) noexcept {
    const uint64_t sw = s / 64, sb = s % 64;
    std::memset(r, 0, n * 8);
    if (!sb) {
        std::memcpy(r + sw, x.p, x.n * 8);
        return;
    }
    limb carry = 0;
    for (uint64_t i = 0; i < x.n; ++i) {
        r[sw + i] = x.p[i] << sb | carry;
        carry = x.p[i] >> (64 - sb);
    }
    r[sw + x.n] = carry;
}
void store_result(value &dst, const limb *r, uint64_t n, int64_t e2, uint32_t neg) noexcept {
    while (n && !r[n - 1]) --n;
    std::memcpy(dst.p, r, n * 8);
    dst.n = n, dst.e2 = n ? e2 : 0, dst.neg = n ? neg : 0;
}
int64_t top_bit(const value &v) noexcept {   // the position past the top bit (v nonzero)
    return v.e2 + int64_t(64 * (v.n - 1)) + int64_t(64 - __builtin_clzll(v.p[v.n - 1]));
}
// v without its limbs wholly below bit `cut` (a view: the window and the exponent)
void window_from(value &v, int64_t cut) noexcept {
    if (!v.n || cut <= v.e2) return;
    const uint64_t k = uint64_t(cut - v.e2) / 64;
    if (k >= v.n) {
        v.n = 0, v.e2 = 0, v.neg = 0;
        return;
    }
    v.p += k, v.n -= k, v.e2 += int64_t(64 * k);
}

}  // namespace sbn4::series::engine
