// SPDX-License-Identifier: LGPL-3.0-or-later
// Wide 8-lane AVX-512 IFMA Montgomery ring (core/mont/backend.hpp, core/mont/ring8_wide.hpp):
// radix 2^52 with D in [1, 20] digits (strict up to 1040 bits, lazy up to 1038 bits).
// Zero-lambda [[gnu::always_inline]] template expansion + circular register indexing (D + 1 ZMM accumulators)
// + per-pass read-only pointer barriers keep all accumulators in ZMMs with 0 stack spills through D = 20.
#pragma once
#include "core/mont/backend.hpp"
#include <cstdint>
#include <immintrin.h>
#include <utility>

namespace sbn4::core::mont::kernel {

template <unsigned D, bool Lazy>
struct ring8_wide {
    static_assert(D >= 1 && D <= wide_max_digits);
    static constexpr unsigned digits = D;
    static constexpr bool lazy = Lazy;
    using mask = uint8_t;
    struct value {
        __m512i d[D];
    };

    __m512i n[D], N[D], ninv;
    value one, r2;

    ring8_wide() = default;
    explicit ring8_wide(const wide_moduli<D> &c, bool r_squared = true) noexcept {
        for (unsigned j = 0; j < D; ++j) {
            n[j] = _mm512_loadu_si512(c.n[j]);
            N[j] = _mm512_loadu_si512(c.N[j]);
            one.d[j] = _mm512_loadu_si512(c.one[j]);
        }
        ninv = _mm512_loadu_si512(c.ninv);
        r2 = r_squared ? wide_r_squared(*this) : zero();
    }

    [[gnu::always_inline]] static value load(const uint64_t *p) noexcept {
        value x;
        for (unsigned j = 0; j < D; ++j) x.d[j] = _mm512_loadu_si512(p + 8 * j);
        return x;
    }
    [[gnu::always_inline]] static void store(const value &x, uint64_t *p) noexcept {
        for (unsigned j = 0; j < D; ++j) _mm512_storeu_si512(p + 8 * j, x.d[j]);
    }
    [[gnu::always_inline]] static value zero() noexcept {
        value x;
        const __m512i z = _mm512_setzero_si512();
        for (unsigned j = 0; j < D; ++j) x.d[j] = z;
        return x;
    }
    template <unsigned K>
    [[gnu::always_inline]] static value rotate(const value &x) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j) r.d[j] = _mm512_alignr_epi64(x.d[j], x.d[j], K);
        return r;
    }

    inline value mul(const value &a, const value &b) const noexcept {
        if constexpr (D <= 6) return mul_inline(a, b);
        else return mul_out_of_line(a, b);
    }

    inline value sqr(const value &a) const noexcept {
        if constexpr (D <= 6) return sqr_inline(a);
        else return sqr_out_of_line(a);
    }

    inline value add(const value &a, const value &b) const noexcept {
        if constexpr (D == 1) {
            const __m512i s = _mm512_add_epi64(a.d[0], b.d[0]);
            return {_mm512_min_epu64(s, _mm512_sub_epi64(s, N[0]))};
        } else if constexpr (D <= 10) {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            __m512i sc = _mm512_setzero_si512(), br = _mm512_setzero_si512();
            __m512i sa[D], da[D];
            add_dual_pass(sa, da, sc, br, a, b, M, std::make_integer_sequence<unsigned, D - 1>{});
            const __m512i ab = _mm512_add_epi64(a.d[D - 1], b.d[D - 1]);
            sa[D - 1] = _mm512_add_epi64(ab, sc);
            da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(ab, N[D - 1]), br);
            const __m512i below = _mm512_srai_epi64(da[D - 1], 63);
            value r;
            pick_array(r, below, sa, da, std::make_integer_sequence<unsigned, D>{});
            return r;
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            const __m512i *Np1 = N;
            __m512i br = _mm512_setzero_si512();
            __m512i da[D];
            add_subN_pass(da, br, a, b, Np1, M, std::make_integer_sequence<unsigned, D - 1>{});
            const __m512i ab = _mm512_add_epi64(a.d[D - 1], b.d[D - 1]);
            da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(ab, Np1[D - 1]), br);
            const __m512i below = _mm512_srai_epi64(da[D - 1], 63);
            const __m512i *Np2 = N;
            asm volatile("" : "+r"(Np2));
            __m512i ec = _mm512_setzero_si512();
            value r;
            addN_pick_pass(r, ec, da, Np2, below, M, std::make_integer_sequence<unsigned, D - 1>{});
            const __m512i elast = _mm512_add_epi64(_mm512_add_epi64(da[D - 1], Np2[D - 1]), ec);
            r.d[D - 1] = pick(below, elast, da[D - 1]);
            return r;
        }
    }

    inline value sub(const value &a, const value &b) const noexcept {
        if constexpr (D == 1) {
            const __m512i d = _mm512_sub_epi64(a.d[0], b.d[0]);
            return {_mm512_min_epu64(d, _mm512_add_epi64(d, N[0]))};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            __m512i br = _mm512_setzero_si512();
            __m512i da[D];
            sub_pass(da, br, a, b, M, std::make_integer_sequence<unsigned, D - 1>{});
            da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(a.d[D - 1], b.d[D - 1]), br);
            const __m512i below = _mm512_srai_epi64(da[D - 1], 63);
            const __m512i *Np = N;
            if constexpr (D >= 11) asm volatile("" : "+r"(Np));
            __m512i ec = _mm512_setzero_si512();
            value r;
            addN_pick_pass(r, ec, da, Np, below, M, std::make_integer_sequence<unsigned, D - 1>{});
            const __m512i elast = _mm512_add_epi64(_mm512_add_epi64(da[D - 1], Np[D - 1]), ec);
            r.d[D - 1] = pick(below, elast, da[D - 1]);
            return r;
        }
    }

    inline value neg(const value &a) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        if constexpr (D == 1) {
            const __mmask8 nz = _mm512_cmpneq_epi64_mask(a.d[0], z);
            return {_mm512_maskz_sub_epi64(nz, N[0], a.d[0])};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            const __m512i o = or_all(a, std::make_integer_sequence<unsigned, D>{});
            const __mmask8 nz = _mm512_cmpneq_epi64_mask(o, z);
            const __m512i *ap = a.d;
            if constexpr (D >= 11) asm volatile("" : "+r"(ap));
            __m512i br = z;
            value r;
            neg_pass(r, br, ap, nz, M, std::make_integer_sequence<unsigned, D - 1>{});
            const __m512i rlast = _mm512_add_epi64(_mm512_sub_epi64(N[D - 1], ap[D - 1]), br);
            r.d[D - 1] = _mm512_maskz_mov_epi64(nz, rlast);
            return r;
        }
    }

    inline value halve(const value &a) const noexcept {
        const __m512i one1 = _mm512_set1_epi64(1);
        const __mmask8 odd = _mm512_test_epi64_mask(a.d[0], one1);
        if constexpr (D == 1) {
            const __m512i s = _mm512_mask_add_epi64(a.d[0], odd, a.d[0], n[0]);
            return {_mm512_srli_epi64(s, 1)};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            __m512i c = _mm512_setzero_si512();
            __m512i s[D];
            halve_add_pass(s, c, a, odd, M, std::make_integer_sequence<unsigned, D - 1>{});
            s[D - 1] = _mm512_add_epi64(_mm512_mask_add_epi64(a.d[D - 1], odd, a.d[D - 1], n[D - 1]), c);
            value r;
            halve_shift_pass(r, s, one1, std::make_integer_sequence<unsigned, D - 1>{});
            r.d[D - 1] = _mm512_srli_epi64(s[D - 1], 1);
            return r;
        }
    }

    [[gnu::always_inline]] value canonical(const value &a) const noexcept {
        if constexpr (D == 1) return {_mm512_min_epu64(a.d[0], _mm512_sub_epi64(a.d[0], n[0]))};
        else return subtract_n(a);
    }
    [[gnu::always_inline]] static value select(mask m, const value &a, const value &b) noexcept {
        value x;
        for (unsigned j = 0; j < D; ++j) x.d[j] = _mm512_mask_blend_epi64(m, b.d[j], a.d[j]);
        return x;
    }
    [[gnu::always_inline]] mask is_zero(const value &a) const noexcept {
        const value c = canonical(a);
        const __m512i o = or_all(c, std::make_integer_sequence<unsigned, D>{});
        return _mm512_cmpeq_epi64_mask(o, _mm512_setzero_si512());
    }
    [[gnu::always_inline]] mask equal(const value &a, const value &b) const noexcept { return is_zero(sub(a, b)); }
    inline value to(const value &x) const noexcept { return mul(x, r2); }
    inline value from(const value &x) const noexcept {
        if constexpr (D <= 6) return from_inline(x);
        else return from_out_of_line(x);
    }

private:
    static constexpr unsigned W = D + 1;

    template <unsigned... Js>
    [[gnu::always_inline]] static inline __m512i or_all(const value &a,
                                                        std::integer_sequence<unsigned, Js...>) noexcept {
        __m512i o = a.d[0];
        ((Js > 0 ? (void)(o = _mm512_or_si512(o, a.d[Js])) : (void)0), ...);
        return o;
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void zero_t(__m512i (&t)[W], __m512i z,
                                                     std::integer_sequence<unsigned, Js...>) noexcept {
        ((t[Js] = z), ...);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void copy_x_to_t(__m512i (&t)[W], const value &x,
                                                          std::integer_sequence<unsigned, Js...>) noexcept {
        ((t[Js] = x.d[Js]), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] inline void add_dual_one(__m512i (&sa)[D], __m512i (&da)[D], __m512i &sc, __m512i &br,
                                                    const value &a, const value &b, __m512i M) const noexcept {
        const __m512i ab = _mm512_add_epi64(a.d[J], b.d[J]);
        const __m512i rs = _mm512_add_epi64(ab, sc);
        sa[J] = _mm512_and_si512(rs, M);
        sc = _mm512_srli_epi64(rs, 52);
        const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(ab, N[J]), br);
        da[J] = _mm512_and_si512(rd, M);
        br = _mm512_srai_epi64(rd, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] inline void add_dual_pass(__m512i (&sa)[D], __m512i (&da)[D], __m512i &sc, __m512i &br,
                                                     const value &a, const value &b, __m512i M,
                                                     std::integer_sequence<unsigned, Js...>) const noexcept {
        (add_dual_one<Js>(sa, da, sc, br, a, b, M), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] static inline void add_subN_one(__m512i (&da)[D], __m512i &br, const value &a,
                                                           const value &b, const __m512i *Np, __m512i M) noexcept {
        const __m512i ab = _mm512_add_epi64(a.d[J], b.d[J]);
        const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(ab, Np[J]), br);
        da[J] = _mm512_and_si512(rd, M);
        br = _mm512_srai_epi64(rd, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void add_subN_pass(__m512i (&da)[D], __m512i &br, const value &a,
                                                            const value &b, const __m512i *Np, __m512i M,
                                                            std::integer_sequence<unsigned, Js...>) noexcept {
        (add_subN_one<Js>(da, br, a, b, Np, M), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] static inline void sub_one(__m512i (&da)[D], __m512i &br, const value &a, const value &b,
                                                      __m512i M) noexcept {
        const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(a.d[J], b.d[J]), br);
        da[J] = _mm512_and_si512(rd, M);
        br = _mm512_srai_epi64(rd, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void sub_pass(__m512i (&da)[D], __m512i &br, const value &a, const value &b,
                                                       __m512i M, std::integer_sequence<unsigned, Js...>) noexcept {
        (sub_one<Js>(da, br, a, b, M), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] static inline void addN_pick_one(value &r, __m512i &ec, const __m512i (&da)[D],
                                                            const __m512i *Np, __m512i below, __m512i M) noexcept {
        const __m512i re = _mm512_add_epi64(_mm512_add_epi64(da[J], Np[J]), ec);
        const __m512i ej = _mm512_and_si512(re, M);
        ec = _mm512_srli_epi64(re, 52);
        r.d[J] = pick(below, ej, da[J]);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void addN_pick_pass(value &r, __m512i &ec, const __m512i (&da)[D],
                                                             const __m512i *Np, __m512i below, __m512i M,
                                                             std::integer_sequence<unsigned, Js...>) noexcept {
        (addN_pick_one<Js>(r, ec, da, Np, below, M), ...);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void pick_array(value &r, __m512i below, const __m512i (&a)[D],
                                                         const __m512i (&b)[D],
                                                         std::integer_sequence<unsigned, Js...>) noexcept {
        ((r.d[Js] = pick(below, a[Js], b[Js])), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] inline void neg_one(value &r, __m512i &br, const __m512i *ap, __mmask8 nz,
                                               __m512i M) const noexcept {
        const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(N[J], ap[J]), br);
        r.d[J] = _mm512_maskz_mov_epi64(nz, _mm512_and_si512(rd, M));
        br = _mm512_srai_epi64(rd, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] inline void neg_pass(value &r, __m512i &br, const __m512i *ap, __mmask8 nz, __m512i M,
                                                std::integer_sequence<unsigned, Js...>) const noexcept {
        (neg_one<Js>(r, br, ap, nz, M), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] inline void halve_add_one(__m512i (&s)[D], __m512i &c, const value &a, __mmask8 odd,
                                                     __m512i M) const noexcept {
        const __m512i sum = _mm512_add_epi64(_mm512_mask_add_epi64(a.d[J], odd, a.d[J], n[J]), c);
        s[J] = _mm512_and_si512(sum, M);
        c = _mm512_srli_epi64(sum, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] inline void halve_add_pass(__m512i (&s)[D], __m512i &c, const value &a, __mmask8 odd,
                                                      __m512i M,
                                                      std::integer_sequence<unsigned, Js...>) const noexcept {
        (halve_add_one<Js>(s, c, a, odd, M), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] static inline void halve_shift_one(value &r, const __m512i (&s)[D], __m512i one1) noexcept {
        const __m512i lo = _mm512_srli_epi64(s[J], 1);
        const __m512i hi = _mm512_slli_epi64(_mm512_and_si512(s[J + 1], one1), 51);
        r.d[J] = _mm512_or_si512(lo, hi);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void halve_shift_pass(value &r, const __m512i (&s)[D], __m512i one1,
                                                               std::integer_sequence<unsigned, Js...>) noexcept {
        (halve_shift_one<Js>(r, s, one1), ...);
    }

    template <unsigned I, unsigned J>
    [[gnu::always_inline]] static inline void mul_mac(__m512i (&t)[W], const __m512i *&ap, __m512i bi) noexcept {
        if constexpr (D >= 17 && J > 0 && (J & 3u) == 0u) asm volatile("" : "+r"(ap));
        constexpr unsigned P0 = (I + J) % W;
        constexpr unsigned P1 = (I + J + 1) % W;
        const __m512i aj = ap[J];
        t[P0] = _mm512_madd52lo_epu64(t[P0], aj, bi);
        t[P1] = _mm512_madd52hi_epu64(t[P1], aj, bi);
    }

    template <unsigned I, unsigned... Js>
    [[gnu::always_inline]] static inline void mul_row(__m512i (&t)[W], const __m512i *ap, __m512i bi,
                                                      std::integer_sequence<unsigned, Js...>) noexcept {
        (mul_mac<I, Js>(t, ap, bi), ...);
    }

    template <unsigned I, unsigned K>
    [[gnu::always_inline]] static inline void redc_mac(__m512i (&t)[W], const __m512i *&np, __m512i m) noexcept {
        if constexpr (D >= 17 && K > 0 && (K & 3u) == 0u) asm volatile("" : "+r"(np));
        constexpr unsigned J = K + 1;
        constexpr unsigned PJ = (I + J) % W;
        constexpr unsigned PJ1 = (I + J + 1) % W;
        const __m512i nj = np[J];
        t[PJ] = _mm512_madd52lo_epu64(t[PJ], m, nj);
        t[PJ1] = _mm512_madd52hi_epu64(t[PJ1], m, nj);
    }

    template <unsigned I, unsigned... Ks>
    [[gnu::always_inline]] static inline void redc_row(__m512i (&t)[W], const __m512i *np, __m512i m,
                                                       std::integer_sequence<unsigned, Ks...>) noexcept {
        (redc_mac<I, Ks>(t, np, m), ...);
    }

    template <unsigned I>
    [[gnu::always_inline]] inline void redc_step(__m512i (&t)[W], __m512i z) const noexcept {
        constexpr unsigned P0 = I % W;
        constexpr unsigned P1 = (I + 1) % W;
        const __m512i *np = n;
        // Prevent LLVM CSE from hoisting all D modulus vectors into ZMMs across passes (avoids spills for D >= 9).
        if constexpr (D >= 9) asm volatile("" : "+r"(np));
        const __m512i m = _mm512_madd52lo_epu64(z, t[P0], ninv);
        if constexpr (D > 1) {
            t[P1] = _mm512_add_epi64(t[P1], carry(t[P0]));
            t[P1] = _mm512_madd52hi_epu64(t[P1], m, np[0]);
            redc_row<I>(t, np, m, std::make_integer_sequence<unsigned, D - 1>{});
            t[P0] = z;
        } else {
            t[P1] = _mm512_madd52hi_epu64(_mm512_add_epi64(t[P1], carry(t[P0])), m, np[0]);
            t[P0] = z;
        }
    }

    template <unsigned I>
    [[gnu::always_inline]] inline void mul_iter(__m512i (&t)[W], const value &a, const value &b,
                                                __m512i z) const noexcept {
        const __m512i *ap = a.d;
        if constexpr (D >= 9) asm volatile("" : "+r"(ap));
        const __m512i bi = b.d[I];
        mul_row<I>(t, ap, bi, std::make_integer_sequence<unsigned, D>{});
        redc_step<I>(t, z);
    }

    template <unsigned... Is>
    [[gnu::always_inline]] inline void mul_all(__m512i (&t)[W], const value &a, const value &b, __m512i z,
                                               std::integer_sequence<unsigned, Is...>) const noexcept {
        (mul_iter<Is>(t, a, b, z), ...);
    }

    [[gnu::always_inline]] inline value mul_body(const value &a, const value &b) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        __m512i t[W];
        zero_t(t, z, std::make_integer_sequence<unsigned, W>{});
        mul_all(t, a, b, z, std::make_integer_sequence<unsigned, D>{});
        return finish_limbs_rot(t);
    }

    [[gnu::always_inline]] value mul_inline(const value &a, const value &b) const noexcept { return mul_body(a, b); }
    [[gnu::noinline]] value mul_out_of_line(const value &a, const value &b) const noexcept { return mul_body(a, b); }

    template <unsigned K, unsigned I_LO, unsigned U>
    [[gnu::always_inline]] static inline void sqr_pair(__m512i &clo, __m512i &chi, const __m512i *&ap) noexcept {
        if constexpr (D >= 13 && U > 0 && (U & 1u) == 0u) asm volatile("" : "+r"(ap));
        constexpr unsigned I = I_LO + U;
        const __m512i ai = ap[I];
        const __m512i aj = ap[K - I];
        clo = _mm512_madd52lo_epu64(clo, ai, aj);
        chi = _mm512_madd52hi_epu64(chi, ai, aj);
    }

    template <unsigned K, unsigned I_LO, unsigned... Us>
    [[gnu::always_inline]] static inline void sqr_pairs(__m512i &clo, __m512i &chi, const __m512i *ap,
                                                        std::integer_sequence<unsigned, Us...>) noexcept {
        (sqr_pair<K, I_LO, Us>(clo, chi, ap), ...);
    }

    template <unsigned K>
    [[gnu::always_inline]] inline void sqr_lower_iter(__m512i (&t)[W], const value &a, __m512i z) const noexcept {
        constexpr unsigned P0 = K % W;
        constexpr unsigned P1 = (K + 1) % W;
        constexpr unsigned OFF_CNT = (K + 1) / 2;
        const __m512i *ap = a.d;
        if constexpr (D >= 9) asm volatile("" : "+r"(ap));
        __m512i clo = z, chi = z;
        if constexpr (OFF_CNT > 0) {
            sqr_pairs<K, 0>(clo, chi, ap, std::make_integer_sequence<unsigned, OFF_CNT>{});
            clo = _mm512_add_epi64(clo, clo);
            chi = _mm512_add_epi64(chi, chi);
        }
        if constexpr ((K & 1u) == 0u) {
            constexpr unsigned H = K / 2;
            const __m512i ah = ap[H];
            clo = _mm512_madd52lo_epu64(clo, ah, ah);
            chi = _mm512_madd52hi_epu64(chi, ah, ah);
        }
        if constexpr (K == 0) {
            t[P0] = clo;
            t[P1] = chi;
        } else {
            t[P0] = _mm512_add_epi64(t[P0], clo);
            t[P1] = _mm512_add_epi64(t[P1], chi);
        }
        redc_step<K>(t, z);
    }

    template <unsigned... Ks>
    [[gnu::always_inline]] inline void sqr_lower_all(__m512i (&t)[W], const value &a, __m512i z,
                                                     std::integer_sequence<unsigned, Ks...>) const noexcept {
        (sqr_lower_iter<Ks>(t, a, z), ...);
    }

    template <unsigned S>
    [[gnu::always_inline]] static inline void sqr_upper_iter(__m512i (&t)[W], const __m512i *&ap,
                                                             __m512i z) noexcept {
        constexpr unsigned K = D + S;
        constexpr unsigned I_LO = S + 1;
        constexpr unsigned I_HI = (K + 1) / 2;
        constexpr unsigned OFF_CNT = I_HI > I_LO ? (I_HI - I_LO) : 0;
        constexpr unsigned PS0 = (D + S) % W;
        constexpr unsigned PS1 = (D + S + 1) % W;
        if constexpr (OFF_CNT > 0) {
            __m512i clo = z, chi = z;
            sqr_pairs<K, I_LO>(clo, chi, ap, std::make_integer_sequence<unsigned, OFF_CNT>{});
            clo = _mm512_add_epi64(clo, clo);
            chi = _mm512_add_epi64(chi, chi);
            if constexpr ((K & 1u) == 0u) {
                constexpr unsigned H = K / 2;
                const __m512i ah = ap[H];
                clo = _mm512_madd52lo_epu64(clo, ah, ah);
                chi = _mm512_madd52hi_epu64(chi, ah, ah);
            }
            t[PS0] = _mm512_add_epi64(t[PS0], clo);
            t[PS1] = _mm512_add_epi64(t[PS1], chi);
        } else {
            constexpr unsigned H = K / 2;
            const __m512i ah = ap[H];
            t[PS0] = _mm512_madd52lo_epu64(t[PS0], ah, ah);
            t[PS1] = _mm512_madd52hi_epu64(t[PS1], ah, ah);
        }
        // Tie completion of column S's accumulation into t[PS0..PS1] to the chained pointer ap so LLVM
        // finishes and frees (clo, chi) before starting column S + 1 (0 spills through D = 20).
        if constexpr (D >= 9) asm volatile("" : "+v"(t[PS0]), "+v"(t[PS1]), "+r"(ap));
    }

    template <unsigned... Ss>
    [[gnu::always_inline]] static inline void sqr_upper_all(__m512i (&t)[W], const __m512i *ap, __m512i z,
                                                            std::integer_sequence<unsigned, Ss...>) noexcept {
        (sqr_upper_iter<Ss>(t, ap, z), ...);
    }

    // Direct SOS squaring for D <= 5 (2*D <= 10 ZMMs, 0 spills, avoids extra clo/chi additions).
    [[gnu::always_inline]] inline value sqr_sos_small(const value &a) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        __m512i s[2 * D];
        for (unsigned k = 0; k < 2 * D; ++k) s[k] = z;
        for (unsigned i = 0; i < D; ++i) {
            for (unsigned j = i + 1; j < D; ++j) {
                s[i + j] = _mm512_madd52lo_epu64(s[i + j], a.d[i], a.d[j]);
                s[i + j + 1] = _mm512_madd52hi_epu64(s[i + j + 1], a.d[i], a.d[j]);
            }
        }
        for (unsigned k = 1; k + 1 < 2 * D; ++k) s[k] = _mm512_add_epi64(s[k], s[k]);
        for (unsigned i = 0; i < D; ++i) {
            s[2 * i] = _mm512_madd52lo_epu64(s[2 * i], a.d[i], a.d[i]);
            s[2 * i + 1] = _mm512_madd52hi_epu64(s[2 * i + 1], a.d[i], a.d[i]);
        }
        for (unsigned i = 0; i < D; ++i) {
            const __m512i m = _mm512_madd52lo_epu64(z, s[i], ninv);
            s[i + 1] = _mm512_add_epi64(s[i + 1], carry(s[i]));
            s[i + 1] = _mm512_madd52hi_epu64(s[i + 1], m, n[0]);
            for (unsigned j = 1; j < D; ++j) {
                s[i + j] = _mm512_madd52lo_epu64(s[i + j], m, n[j]);
                s[i + j + 1] = _mm512_madd52hi_epu64(s[i + j + 1], m, n[j]);
            }
        }
        __m512i t[W];
        for (unsigned j = 0; j < D; ++j) t[(D + j) % W] = s[D + j];
        t[D - 1] = z;
        return finish_limbs_rot(t);
    }

    [[gnu::always_inline]] inline value sqr_body(const value &a) const noexcept {
        if constexpr (D <= 5) return sqr_sos_small(a);
        const __m512i z = _mm512_setzero_si512();
        __m512i t[W];
        zero_t(t, z, std::make_integer_sequence<unsigned, W>{});
        sqr_lower_all(t, a, z, std::make_integer_sequence<unsigned, D>{});
        if constexpr (D > 1) {
            const __m512i *ap = a.d;
            if constexpr (D >= 9) asm volatile("" : "+r"(ap));
            sqr_upper_all(t, ap, z, std::make_integer_sequence<unsigned, D - 1>{});
        }
        return finish_limbs_rot(t);
    }

    [[gnu::always_inline]] value sqr_inline(const value &a) const noexcept { return sqr_body(a); }
    [[gnu::noinline]] value sqr_out_of_line(const value &a) const noexcept { return sqr_body(a); }

    template <unsigned... Is>
    [[gnu::always_inline]] inline void from_all(__m512i (&t)[W], __m512i z,
                                                std::integer_sequence<unsigned, Is...>) const noexcept {
        (redc_step<Is>(t, z), ...);
    }

    [[gnu::always_inline]] inline value from_body(const value &x) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        __m512i t[W];
        copy_x_to_t(t, x, std::make_integer_sequence<unsigned, D>{});
        t[D] = z;
        from_all(t, z, std::make_integer_sequence<unsigned, D>{});
        const value r = finish_limbs_rot(t);
        if constexpr (Lazy) return canonical(r);
        else return r;
    }

    [[gnu::always_inline]] value from_inline(const value &x) const noexcept { return from_body(x); }
    [[gnu::noinline]] value from_out_of_line(const value &x) const noexcept { return from_body(x); }

    template <unsigned J>
    [[gnu::always_inline]] static inline void finish_carry_one(__m512i (&r)[D], __m512i &c, const __m512i (&t)[W],
                                                               __m512i M) noexcept {
        const __m512i s = _mm512_add_epi64(t[(D + J) % W], c);
        r[J] = _mm512_and_si512(s, M);
        c = _mm512_srli_epi64(s, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void finish_carry_all(__m512i (&r)[D], __m512i &c, const __m512i (&t)[W],
                                                               __m512i M,
                                                               std::integer_sequence<unsigned, Js...>) noexcept {
        (finish_carry_one<Js>(r, c, t, M), ...);
    }

    template <unsigned J>
    [[gnu::always_inline]] static inline void sub_n_one(__m512i (&da)[D], __m512i &br, const __m512i (&a)[D],
                                                        const __m512i *np, __m512i M) noexcept {
        const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(a[J], np[J]), br);
        da[J] = _mm512_and_si512(rd, M);
        br = _mm512_srai_epi64(rd, 52);
    }

    template <unsigned... Js>
    [[gnu::always_inline]] static inline void sub_n_pass(__m512i (&da)[D], __m512i &br, const __m512i (&a)[D],
                                                         const __m512i *np, __m512i M,
                                                         std::integer_sequence<unsigned, Js...>) noexcept {
        (sub_n_one<Js>(da, br, a, np, M), ...);
    }

    [[gnu::always_inline]] value finish_limbs_rot(const __m512i (&t)[W]) const noexcept {
        const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
        __m512i c = _mm512_setzero_si512();
        value r;
        if constexpr (D > 1) finish_carry_all(r.d, c, t, M, std::make_integer_sequence<unsigned, D - 1>{});
        r.d[D - 1] = _mm512_add_epi64(t[(D + D - 1) % W], c);
        if constexpr (Lazy) return r;
        else if constexpr (D == 1) return {_mm512_min_epu64(r.d[0], _mm512_sub_epi64(r.d[0], n[0]))};
        else return subtract_n(r);
    }

    [[gnu::always_inline]] value subtract_n(const value &a) const noexcept {
        const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
        const __m512i *np = n;
        if constexpr (D >= 9) asm volatile("" : "+r"(np));
        __m512i br = _mm512_setzero_si512();
        __m512i da[D];
        sub_n_pass(da, br, a.d, np, M, std::make_integer_sequence<unsigned, D - 1>{});
        da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(a.d[D - 1], np[D - 1]), br);
        const __m512i below = _mm512_srai_epi64(da[D - 1], 63);
        if constexpr (D <= 10) {
            value r;
            pick_array(r, below, a.d, da, std::make_integer_sequence<unsigned, D>{});
            return r;
        } else {
            // Single-buffer recovery for D = 11..20 (a + da would need 2*D > 32 ZMMs):
            // if da < 0 then r = da + n (= a) else r = da.
            const __m512i *np2 = n;
            asm volatile("" : "+r"(np2));
            __m512i ec = _mm512_setzero_si512();
            value r;
            addN_pick_pass(r, ec, da, np2, below, M, std::make_integer_sequence<unsigned, D - 1>{});
            const __m512i elast = _mm512_add_epi64(_mm512_add_epi64(da[D - 1], np2[D - 1]), ec);
            r.d[D - 1] = pick(below, elast, da[D - 1]);
            return r;
        }
    }

    [[gnu::always_inline]] static __m512i carry(__m512i x) noexcept {
        return _mm512_srli_epi64(_mm512_add_epi64(x, _mm512_set1_epi64(int64_t(wide_digit_mask))), 52);
    }
    [[gnu::always_inline]] static __m512i pick(__m512i s, __m512i a, __m512i b) noexcept {
        return _mm512_ternarylogic_epi64(s, a, b, 0xca);
    }
};

}  // namespace sbn4::core::mont::kernel
