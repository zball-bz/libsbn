// SPDX-License-Identifier: LGPL-3.0-or-later
// The 8-lane Montgomery ring on IFMA (nt/backend.hpp lists the contract; docs/design/factor.md 3.2): residues modulo
// a per-lane odd n < 2^(52 D) in D = 1 or 2 digits of 52 bits, Montgomery form with R = 2^(52 D).
//
// Product (CIOS, one digit of b at a time): m_i = t_0 n' mod 2^52 makes t + m_i n divisible by 2^52; the carry out of
// the low digit, (t_0 + lo(m_i n_0)) / 2^52, is t_0 >> 52 plus one when t_0's low 52 bits are nonzero (the two low
// parts sum to 0 or 2^52), that is (t_0 + 2^52 - 1) >> 52, so lo(m_i n_0) is never formed: D = 1 takes 4 IFMA,
// D = 2 takes 16 (squares 14). Latency (Zen 5): IFMA 4 cycles, one more each way between IFMA and integer vector
// operations; a sign test through a mask register (vpmovq2m, vptestmq) and a blend take 8, so selections use a sign
// mask in ternary logic, and the carry is an add and a shift (not min(x, 1), which clang turns into vptestmq).
// Bounds: inputs below 2 n (strict: n) and m < R give (a b + m n) / R < 2 n (n < R / 4 when the inputs reach 2 n), so
// strict rings subtract n once and lazy rings (n < 2^(52 D - 2)) keep values in [0, 2 n). Digits stay normalized
// (below 2^52) between operations; the top digit before the strict subtraction is below 2^53.
#pragma once
#include "nt/lane_moduli.hpp"
#include <cstdint>
#include <immintrin.h>

namespace sbn4::nt::kernel {

template <unsigned D, bool Lazy>
struct ring8 {
    static_assert(D == 1 || D == 2);
    static constexpr unsigned digits = D;
    static constexpr bool lazy = Lazy;
    using mask = uint8_t;
    struct value {
        __m512i d[D];
    };

    __m512i n[D], N[D], ninv;
    value one, r2;

    ring8() = default;
    // r_squared false: no R^2 mod n (to() unusable; small multiples of one by small_multiple instead)
    explicit ring8(const lane_moduli<D> &c, bool r_squared = true) noexcept {
        for (unsigned j = 0; j < D; ++j) {
            n[j] = _mm512_loadu_si512(c.n[j]);
            N[j] = _mm512_loadu_si512(c.N[j]);
            one.d[j] = _mm512_loadu_si512(c.one[j]);
        }
        ninv = _mm512_loadu_si512(c.ninv);
        r2 = r_squared ? ring_r_squared(*this) : zero();
    }

    [[gnu::always_inline]] static value load(const uint64_t *p) noexcept {   // p[j * 8 + l]
        value x;
        for (unsigned j = 0; j < D; ++j) x.d[j] = _mm512_loadu_si512(p + 8 * j);
        return x;
    }
    [[gnu::always_inline]] static void store(const value &x, uint64_t *p) noexcept {
        for (unsigned j = 0; j < D; ++j) _mm512_storeu_si512(p + 8 * j, x.d[j]);
    }
    [[gnu::always_inline]] static value zero() noexcept {
        value x;
        for (unsigned j = 0; j < D; ++j) x.d[j] = _mm512_setzero_si512();
        return x;
    }
    // lane l takes lane (l + K) mod 8 (valignq per digit)
    template <unsigned K>
    [[gnu::always_inline]] static value rotate(const value &x) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j) r.d[j] = _mm512_alignr_epi64(x.d[j], x.d[j], K);
        return r;
    }

    [[gnu::always_inline]] value mul(const value &a, const value &b) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        if constexpr (D == 1) {
            const __m512i lo = _mm512_madd52lo_epu64(z, a.d[0], b.d[0]), hi = _mm512_madd52hi_epu64(z, a.d[0], b.d[0]);
            return finish1(lo, hi);
        } else {
            const __m512i p00l = _mm512_madd52lo_epu64(z, a.d[0], b.d[0]), p00h = _mm512_madd52hi_epu64(z, a.d[0], b.d[0]);
            const __m512i p10l = _mm512_madd52lo_epu64(z, a.d[1], b.d[0]), p10h = _mm512_madd52hi_epu64(z, a.d[1], b.d[0]);
            const __m512i p01l = _mm512_madd52lo_epu64(z, a.d[0], b.d[1]), p01h = _mm512_madd52hi_epu64(z, a.d[0], b.d[1]);
            const __m512i p11l = _mm512_madd52lo_epu64(z, a.d[1], b.d[1]), p11h = _mm512_madd52hi_epu64(z, a.d[1], b.d[1]);
            return finish2(p00l, _mm512_add_epi64(p00h, p10l), p01l,
                           _mm512_add_epi64(_mm512_add_epi64(p10h, p01h), p11l), p11h);
        }
    }
    [[gnu::always_inline]] value sqr(const value &a) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        if constexpr (D == 1) {
            const __m512i lo = _mm512_madd52lo_epu64(z, a.d[0], a.d[0]), hi = _mm512_madd52hi_epu64(z, a.d[0], a.d[0]);
            return finish1(lo, hi);
        } else {
            const __m512i p00l = _mm512_madd52lo_epu64(z, a.d[0], a.d[0]), p00h = _mm512_madd52hi_epu64(z, a.d[0], a.d[0]);
            const __m512i p10l = _mm512_madd52lo_epu64(z, a.d[1], a.d[0]), p10h = _mm512_madd52hi_epu64(z, a.d[1], a.d[0]);
            const __m512i p11l = _mm512_madd52lo_epu64(z, a.d[1], a.d[1]), p11h = _mm512_madd52hi_epu64(z, a.d[1], a.d[1]);
            return finish2(p00l, _mm512_add_epi64(p00h, p10l), p10l,
                           _mm512_add_epi64(_mm512_add_epi64(p10h, p10h), p11l), p11h);
        }
    }
    // a + b, a - b (both in [0, N), N = n or 2 n): the sum less N, or the difference plus N, where it fits
    [[gnu::always_inline]] value add(const value &a, const value &b) const noexcept {
        if constexpr (D == 1) {
            const __m512i s = _mm512_add_epi64(a.d[0], b.d[0]);
            return {_mm512_min_epu64(s, _mm512_sub_epi64(s, N[0]))};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(digit_mask));
            __m512i s0 = _mm512_add_epi64(a.d[0], b.d[0]), s1 = _mm512_add_epi64(a.d[1], b.d[1]);
            __m512i d0 = _mm512_sub_epi64(s0, N[0]);
            const __m512i d1 = _mm512_add_epi64(_mm512_sub_epi64(s1, N[1]), _mm512_srai_epi64(d0, 52));
            d0 = _mm512_and_si512(d0, M);
            s1 = _mm512_add_epi64(s1, _mm512_srli_epi64(s0, 52));
            s0 = _mm512_and_si512(s0, M);
            const __m512i below = _mm512_srai_epi64(d1, 63);
            return {{pick(below, s0, d0), pick(below, s1, d1)}};
        }
    }
    [[gnu::always_inline]] value sub(const value &a, const value &b) const noexcept {
        if constexpr (D == 1) {
            const __m512i d = _mm512_sub_epi64(a.d[0], b.d[0]);
            return {_mm512_min_epu64(d, _mm512_add_epi64(d, N[0]))};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(digit_mask));
            __m512i d0 = _mm512_sub_epi64(a.d[0], b.d[0]);
            const __m512i d1 = _mm512_add_epi64(_mm512_sub_epi64(a.d[1], b.d[1]), _mm512_srai_epi64(d0, 52));
            d0 = _mm512_and_si512(d0, M);
            const __m512i below = _mm512_srai_epi64(d1, 63);
            __m512i e0 = _mm512_add_epi64(d0, N[0]);
            const __m512i e1 = _mm512_add_epi64(_mm512_add_epi64(d1, N[1]), _mm512_srli_epi64(e0, 52));
            e0 = _mm512_and_si512(e0, M);
            return {{pick(below, e0, d0), pick(below, e1, d1)}};
        }
    }
    // the value in [0, n)
    [[gnu::always_inline]] value canonical(const value &a) const noexcept {
        if constexpr (D == 1) return {_mm512_min_epu64(a.d[0], _mm512_sub_epi64(a.d[0], n[0]))};
        else return subtract_n(a.d[0], a.d[1]);
    }
    // lane l from a where bit l of m is set, else from b
    [[gnu::always_inline]] static value select(mask m, const value &a, const value &b) noexcept {
        value x;
        for (unsigned j = 0; j < D; ++j) x.d[j] = _mm512_mask_blend_epi64(m, b.d[j], a.d[j]);
        return x;
    }
    [[gnu::always_inline]] mask is_zero(const value &a) const noexcept {
        const value c = canonical(a);
        __m512i o = c.d[0];
        for (unsigned j = 1; j < D; ++j) o = _mm512_or_si512(o, c.d[j]);
        return _mm512_cmpeq_epi64_mask(o, _mm512_setzero_si512());
    }
    [[gnu::always_inline]] mask equal(const value &a, const value &b) const noexcept { return is_zero(sub(a, b)); }
    // x R mod n for digits x < R; back: x / R mod n, canonical
    [[gnu::always_inline]] value to(const value &x) const noexcept { return mul(x, r2); }
    [[gnu::always_inline]] value from(const value &x) const noexcept {
        value u = zero();
        u.d[0] = _mm512_set1_epi64(1);
        return canonical(mul(x, u));
    }

private:
    // (lo + hi 2^52 + m n) / 2^52 with m = lo n' mod 2^52
    [[gnu::always_inline]] value finish1(__m512i lo, __m512i hi) const noexcept {
        const __m512i z = _mm512_setzero_si512(), m = _mm512_madd52lo_epu64(z, lo, ninv);
        const __m512i c = carry(lo);
        const __m512i r = _mm512_madd52hi_epu64(_mm512_add_epi64(hi, c), m, n[0]);
        if constexpr (Lazy) return {r};
        else return {_mm512_min_epu64(r, _mm512_sub_epi64(r, n[0]))};
    }
    // t = p00l + B (s0 + x) + B^2 s1 + B^3 t2 with x = lo(a_0 b_1) (B = 2^52), reduced by two digits
    [[gnu::always_inline]] value finish2(__m512i p00l, __m512i s0, __m512i x, __m512i s1, __m512i t2) const noexcept {
        const __m512i z = _mm512_setzero_si512(), M = _mm512_set1_epi64(int64_t(digit_mask));
        const __m512i m0 = _mm512_madd52lo_epu64(z, p00l, ninv);
        const __m512i c0 = carry(p00l);
        const __m512i t0 = _mm512_add_epi64(_mm512_madd52lo_epu64(_mm512_add_epi64(s0, c0), m0, n[1]),
                                            _mm512_madd52hi_epu64(x, m0, n[0]));
        const __m512i t1 = _mm512_madd52hi_epu64(s1, m0, n[1]);
        const __m512i m1 = _mm512_madd52lo_epu64(z, t0, ninv);   // t0's low 52 bits
        const __m512i c1 = carry(t0);
        __m512i r0 = _mm512_add_epi64(_mm512_madd52lo_epu64(_mm512_add_epi64(t1, c1), m1, n[1]),
                                      _mm512_madd52hi_epu64(z, m1, n[0]));
        __m512i r1 = _mm512_madd52hi_epu64(t2, m1, n[1]);
        if constexpr (!Lazy) {   // r - n from the unnormalized r0: its shift carries r0's carry and the borrow at once
            __m512i d0 = _mm512_sub_epi64(r0, n[0]);
            const __m512i d1 = _mm512_add_epi64(_mm512_sub_epi64(r1, n[1]), _mm512_srai_epi64(d0, 52));
            d0 = _mm512_and_si512(d0, M);
            const __m512i below = _mm512_srai_epi64(d1, 63);
            r1 = _mm512_add_epi64(r1, _mm512_srli_epi64(r0, 52));
            r0 = _mm512_and_si512(r0, M);
            return {{pick(below, r0, d0), pick(below, r1, d1)}};
        }
        r1 = _mm512_add_epi64(r1, _mm512_srli_epi64(r0, 52));
        r0 = _mm512_and_si512(r0, M);
        return {{r0, r1}};
    }
    // (r0, r1) less n where that is not negative (r0 < 2^52, r1 < 2^53)
    [[gnu::always_inline]] value subtract_n(__m512i r0, __m512i r1) const noexcept {
        const __m512i M = _mm512_set1_epi64(int64_t(digit_mask));
        __m512i d0 = _mm512_sub_epi64(r0, n[0]);
        const __m512i d1 = _mm512_add_epi64(_mm512_sub_epi64(r1, n[1]), _mm512_srai_epi64(d0, 52));
        d0 = _mm512_and_si512(d0, M);
        const __m512i below = _mm512_srai_epi64(d1, 63);
        return {{pick(below, r0, d0), pick(below, r1, d1)}};
    }
    // (x + 2^52 - 1) >> 52 = (x >> 52) + (x's low 52 bits nonzero): the carry out of x plus the low part that cancels
    // x's low digit (two vector operations; a compare would go through a mask register)
    [[gnu::always_inline]] static __m512i carry(__m512i x) noexcept {
        return _mm512_srli_epi64(_mm512_add_epi64(x, _mm512_set1_epi64(int64_t(digit_mask))), 52);
    }
    // a where s is all ones, b where it is zero (a sign mask: ternary logic, not a mask register's 8-cycle trip)
    [[gnu::always_inline]] static __m512i pick(__m512i s, __m512i a, __m512i b) noexcept {
        return _mm512_ternarylogic_epi64(s, a, b, 0xca);
    }
};

}  // namespace sbn4::nt::kernel
