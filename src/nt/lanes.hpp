// SPDX-License-Identifier: LGPL-3.0-or-later
// 8-lane Montgomery rings (docs/design/factor.md 3.2): residues modulo a per-lane odd n < 2^(52 D) (lazy rings: below
// 2^(52 D - 2), values in [0, 2 n)) in D = 1 or 2 digits of 52 bits, Montgomery form with R = 2^(52 D); the same
// lanes hold 8 curves modulo one n or 8 different n. nt::ring8<D, Lazy> is the target's kernel (nt/backend.hpp), or
// this portable reference where there is none; the reference runs the kernel's algorithm digit for digit (the same
// m_i, carries and subtractions), so both give the same digits, and the gate (tests/gate/lanes_gate.cpp) compares
// them bit for bit.
//
// The contract (both): construct from lane_moduli<D> (lane_setup; r_squared false skips R^2 mod n, and to() with
// it); value (D digits per lane); load / store
// (p[j * 8 + l]), zero; mul, sqr, add, sub (inputs in [0, N): canonical for strict rings, below 2 n for lazy ones);
// canonical (into [0, n)); select(m, a, b) (a where bit l of m is set); is_zero, equal (masks, bit l for lane l);
// rotate<K> (lane l takes lane (l + K) mod 8);
// to (x R mod n for any digits x < R), from (canonical x / R mod n); one (1 in Montgomery form), r2 (R^2 mod n).
#pragma once
#include "nt/backend.hpp"
#include "nt/lane_moduli.hpp"
#include <cstdint>

namespace sbn4::nt {

namespace portable {

template <unsigned D, bool Lazy>
struct ring8 {
    static_assert(D == 1 || D == 2);
    static constexpr unsigned digits = D;
    static constexpr bool lazy = Lazy;
    using mask = uint8_t;
    struct value {
        uint64_t d[D][8];
    };

    lane_moduli<D> c;
    value one, r2;

    ring8() = default;
    explicit ring8(const lane_moduli<D> &m, bool r_squared = true) noexcept : c(m) {
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) one.d[j][l] = m.one[j][l];
        r2 = r_squared ? ring_r_squared(*this) : zero();
    }

    static value load(const uint64_t *p) noexcept {
        value x;
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) x.d[j][l] = p[8 * j + l];
        return x;
    }
    static void store(const value &x, uint64_t *p) noexcept {
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) p[8 * j + l] = x.d[j][l];
    }
    static value zero() noexcept { return value{}; }
    template <unsigned K>
    static value rotate(const value &x) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) r.d[j][l] = x.d[j][(l + K) & 7];
        return r;
    }

    value mul(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                finish1(l, lo(0, a.d[0][l], b.d[0][l]), hi(0, a.d[0][l], b.d[0][l]), r);
            } else {
                const uint64_t a0 = a.d[0][l], a1 = a.d[1][l], b0 = b.d[0][l], b1 = b.d[1][l];
                finish2(l, lo(0, a0, b0), hi(0, a0, b0) + lo(0, a1, b0), lo(0, a0, b1),
                        hi(0, a1, b0) + hi(0, a0, b1) + lo(0, a1, b1), hi(0, a1, b1), r);
            }
        }
        return r;
    }
    value sqr(const value &a) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                finish1(l, lo(0, a.d[0][l], a.d[0][l]), hi(0, a.d[0][l], a.d[0][l]), r);
            } else {
                const uint64_t a0 = a.d[0][l], a1 = a.d[1][l], p10l = lo(0, a1, a0), p10h = hi(0, a1, a0);
                finish2(l, lo(0, a0, a0), hi(0, a0, a0) + p10l, p10l, p10h + p10h + lo(0, a1, a1), hi(0, a1, a1), r);
            }
        }
        return r;
    }
    value add(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                const uint64_t s = a.d[0][l] + b.d[0][l];
                r.d[0][l] = min(s, s - c.N[0][l]);
            } else {
                uint64_t s0 = a.d[0][l] + b.d[0][l], s1 = a.d[1][l] + b.d[1][l];
                uint64_t d0 = s0 - c.N[0][l];
                const uint64_t d1 = s1 - c.N[1][l] + srai52(d0);
                d0 &= digit_mask;
                s1 += s0 >> 52;
                s0 &= digit_mask;
                const bool below = d1 >> 63;
                r.d[0][l] = below ? s0 : d0, r.d[1][l] = below ? s1 : d1;
            }
        }
        return r;
    }
    value sub(const value &a, const value &b) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) {
                const uint64_t d = a.d[0][l] - b.d[0][l];
                r.d[0][l] = min(d, d + c.N[0][l]);
            } else {
                uint64_t d0 = a.d[0][l] - b.d[0][l];
                const uint64_t d1 = a.d[1][l] - b.d[1][l] + srai52(d0);
                d0 &= digit_mask;
                const bool below = d1 >> 63;
                uint64_t e0 = d0 + c.N[0][l];
                const uint64_t e1 = d1 + c.N[1][l] + (e0 >> 52);
                e0 &= digit_mask;
                r.d[0][l] = below ? e0 : d0, r.d[1][l] = below ? e1 : d1;
            }
        }
        return r;
    }
    value canonical(const value &a) const noexcept {
        value r;
        for (unsigned l = 0; l < 8; ++l) {
            if constexpr (D == 1) r.d[0][l] = min(a.d[0][l], a.d[0][l] - c.n[0][l]);
            else subtract_n(l, a.d[0][l], a.d[1][l], r);
        }
        return r;
    }
    static value select(mask m, const value &a, const value &b) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j)
            for (unsigned l = 0; l < 8; ++l) r.d[j][l] = (m >> l & 1) ? a.d[j][l] : b.d[j][l];
        return r;
    }
    mask is_zero(const value &a) const noexcept {
        const value v = canonical(a);
        mask m = 0;
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t o = 0;
            for (unsigned j = 0; j < D; ++j) o |= v.d[j][l];
            m |= mask(o == 0) << l;
        }
        return m;
    }
    mask equal(const value &a, const value &b) const noexcept { return is_zero(sub(a, b)); }
    value to(const value &x) const noexcept { return mul(x, r2); }
    value from(const value &x) const noexcept {
        value u{};
        for (unsigned l = 0; l < 8; ++l) u.d[0][l] = 1;
        return canonical(mul(x, u));
    }

private:
    using u128 = unsigned __int128;
    // the IFMA instructions: acc plus the low or high 52 bits of the product of x's and y's low 52 bits
    static uint64_t lo(uint64_t acc, uint64_t x, uint64_t y) noexcept {
        return acc + (uint64_t(u128(x & digit_mask) * (y & digit_mask)) & digit_mask);
    }
    static uint64_t hi(uint64_t acc, uint64_t x, uint64_t y) noexcept {
        return acc + uint64_t((u128(x & digit_mask) * (y & digit_mask)) >> 52);
    }
    static uint64_t min(uint64_t x, uint64_t y) noexcept { return x < y ? x : y; }
    static uint64_t srai52(uint64_t x) noexcept { return uint64_t(int64_t(x) >> 52); }
    static uint64_t carry(uint64_t x) noexcept { return (x + digit_mask) >> 52; }

    void finish1(unsigned l, uint64_t plo, uint64_t phi, value &r) const noexcept {
        const uint64_t m = lo(0, plo, c.ninv[l]), cy = carry(plo);
        const uint64_t v = hi(phi + cy, m, c.n[0][l]);
        r.d[0][l] = Lazy ? v : min(v, v - c.n[0][l]);
    }
    void finish2(unsigned l, uint64_t p00l, uint64_t s0, uint64_t x, uint64_t s1, uint64_t t2, value &r) const noexcept {
        const uint64_t n0 = c.n[0][l], n1 = c.n[1][l], ni = c.ninv[l];
        const uint64_t m0 = lo(0, p00l, ni), c0 = carry(p00l);
        const uint64_t t0 = lo(s0 + c0, m0, n1) + hi(x, m0, n0);
        const uint64_t t1 = hi(s1, m0, n1);
        const uint64_t m1 = lo(0, t0, ni);
        const uint64_t c1 = carry(t0);
        uint64_t r0 = lo(t1 + c1, m1, n1) + hi(0, m1, n0);
        uint64_t r1 = hi(t2, m1, n1);
        if (!Lazy) {   // r - n from the unnormalized r0
            uint64_t d0 = r0 - n0;
            const uint64_t d1 = r1 - n1 + srai52(d0);
            d0 &= digit_mask;
            const bool below = d1 >> 63;
            r1 += r0 >> 52;
            r0 &= digit_mask;
            r.d[0][l] = below ? r0 : d0, r.d[1][l] = below ? r1 : d1;
            return;
        }
        r1 += r0 >> 52;
        r0 &= digit_mask;
        r.d[0][l] = r0, r.d[1][l] = r1;
    }
    void subtract_n(unsigned l, uint64_t r0, uint64_t r1, value &r) const noexcept {
        uint64_t d0 = r0 - c.n[0][l];
        const uint64_t d1 = r1 - c.n[1][l] + srai52(d0);
        d0 &= digit_mask;
        const bool below = d1 >> 63;
        r.d[0][l] = below ? r0 : d0, r.d[1][l] = below ? r1 : d1;
    }
};

}  // namespace portable

#if SBN4_NT_RING8_KERNEL
template <unsigned D, bool Lazy>
using ring8 = kernel::ring8<D, Lazy>;
#else
template <unsigned D, bool Lazy>
using ring8 = portable::ring8<D, Lazy>;
#endif

}  // namespace sbn4::nt
