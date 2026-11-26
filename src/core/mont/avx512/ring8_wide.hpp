// SPDX-License-Identifier: LGPL-3.0-or-later
// Wide 8-lane AVX-512 IFMA Montgomery ring (core/mont/backend.hpp, core/mont/ring8_wide.hpp):
// radix 2^52 with D in [1, 20] digits (strict up to 1040 bits, lazy up to 1038 bits).
// Unnormalized D-step CIOS keeps intermediate accumulators below 82 * 2^52 < 2^59 and performs one carry pass.
#pragma once
#include "core/mont/backend.hpp"
#include <cstdint>
#include <immintrin.h>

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
        for (unsigned j = 0; j < D; ++j) x.d[j] = _mm512_setzero_si512();
        return x;
    }
    template <unsigned K>
    [[gnu::always_inline]] static value rotate(const value &x) noexcept {
        value r;
        for (unsigned j = 0; j < D; ++j) r.d[j] = _mm512_alignr_epi64(x.d[j], x.d[j], K);
        return r;
    }

    [[gnu::always_inline]] value mul(const value &a, const value &b) const noexcept {
        const __m512i z = _mm512_setzero_si512();
        __m512i t[D + 1];
        for (unsigned j = 0; j <= D; ++j) t[j] = z;

        for (unsigned i = 0; i < D; ++i) {
            const __m512i bi = b.d[i];
            for (unsigned j = 0; j < D; ++j) {
                t[j] = _mm512_madd52lo_epu64(t[j], a.d[j], bi);
                t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], a.d[j], bi);
            }
            const __m512i m = _mm512_madd52lo_epu64(z, t[0], ninv);
            if constexpr (D > 1) {
                t[1] = _mm512_add_epi64(t[1], carry(t[0]));
                t[1] = _mm512_madd52hi_epu64(t[1], m, n[0]);
                for (unsigned j = 1; j < D; ++j) {
                    t[j] = _mm512_madd52lo_epu64(t[j], m, n[j]);
                    t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], m, n[j]);
                }
                for (unsigned j = 0; j < D; ++j) t[j] = t[j + 1];
                t[D] = z;
            } else {
                t[0] = _mm512_madd52hi_epu64(_mm512_add_epi64(t[1], carry(t[0])), m, n[0]);
                t[1] = z;
            }
        }
        return finish_limbs(t);
    }

    [[gnu::always_inline]] value sqr(const value &a) const noexcept {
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
        return finish_limbs(s + D);
    }

    [[gnu::always_inline]] value add(const value &a, const value &b) const noexcept {
        if constexpr (D == 1) {
            const __m512i s = _mm512_add_epi64(a.d[0], b.d[0]);
            return {_mm512_min_epu64(s, _mm512_sub_epi64(s, N[0]))};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            __m512i sc = _mm512_setzero_si512(), br = _mm512_setzero_si512();
            __m512i sa[D], da[D];
            for (unsigned j = 0; j + 1 < D; ++j) {
                const __m512i ab = _mm512_add_epi64(a.d[j], b.d[j]);
                const __m512i rs = _mm512_add_epi64(ab, sc);
                sa[j] = _mm512_and_si512(rs, M);
                sc = _mm512_srli_epi64(rs, 52);

                const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(ab, N[j]), br);
                da[j] = _mm512_and_si512(rd, M);
                br = _mm512_srai_epi64(rd, 52);
            }
            const __m512i ab = _mm512_add_epi64(a.d[D - 1], b.d[D - 1]);
            sa[D - 1] = _mm512_add_epi64(ab, sc);
            da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(ab, N[D - 1]), br);
            const __m512i below = _mm512_srai_epi64(da[D - 1], 63);
            value r;
            for (unsigned j = 0; j < D; ++j) r.d[j] = pick(below, sa[j], da[j]);
            return r;
        }
    }

    [[gnu::always_inline]] value sub(const value &a, const value &b) const noexcept {
        if constexpr (D == 1) {
            const __m512i d = _mm512_sub_epi64(a.d[0], b.d[0]);
            return {_mm512_min_epu64(d, _mm512_add_epi64(d, N[0]))};
        } else {
            const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
            __m512i br = _mm512_setzero_si512();
            __m512i da[D];
            for (unsigned j = 0; j + 1 < D; ++j) {
                const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(a.d[j], b.d[j]), br);
                da[j] = _mm512_and_si512(rd, M);
                br = _mm512_srai_epi64(rd, 52);
            }
            da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(a.d[D - 1], b.d[D - 1]), br);
            const __m512i below = _mm512_srai_epi64(da[D - 1], 63);

            __m512i ec = _mm512_setzero_si512();
            value r;
            for (unsigned j = 0; j + 1 < D; ++j) {
                const __m512i re = _mm512_add_epi64(_mm512_add_epi64(da[j], N[j]), ec);
                const __m512i ej = _mm512_and_si512(re, M);
                ec = _mm512_srli_epi64(re, 52);
                r.d[j] = pick(below, ej, da[j]);
            }
            const __m512i elast = _mm512_add_epi64(_mm512_add_epi64(da[D - 1], N[D - 1]), ec);
            r.d[D - 1] = pick(below, elast, da[D - 1]);
            return r;
        }
    }

    [[gnu::always_inline]] value canonical(const value &a) const noexcept {
        if constexpr (D == 1) return {_mm512_min_epu64(a.d[0], _mm512_sub_epi64(a.d[0], n[0]))};
        else return subtract_n(a.d);
    }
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
    [[gnu::always_inline]] value to(const value &x) const noexcept { return mul(x, r2); }
    [[gnu::always_inline]] value from(const value &x) const noexcept {
        value u = zero();
        u.d[0] = _mm512_set1_epi64(1);
        return canonical(mul(x, u));
    }

private:
    [[gnu::always_inline]] value finish_limbs(const __m512i *acc) const noexcept {
        const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
        __m512i c = _mm512_setzero_si512();
        value r;
        for (unsigned j = 0; j + 1 < D; ++j) {
            const __m512i s = _mm512_add_epi64(acc[j], c);
            r.d[j] = _mm512_and_si512(s, M);
            c = _mm512_srli_epi64(s, 52);
        }
        r.d[D - 1] = _mm512_add_epi64(acc[D - 1], c);
        if constexpr (Lazy) return r;
        else if constexpr (D == 1) return {_mm512_min_epu64(r.d[0], _mm512_sub_epi64(r.d[0], n[0]))};
        else return subtract_n(r.d);
    }

    [[gnu::always_inline]] value subtract_n(const __m512i *a) const noexcept {
        const __m512i M = _mm512_set1_epi64(int64_t(wide_digit_mask));
        __m512i br = _mm512_setzero_si512();
        __m512i da[D];
        for (unsigned j = 0; j + 1 < D; ++j) {
            const __m512i rd = _mm512_add_epi64(_mm512_sub_epi64(a[j], n[j]), br);
            da[j] = _mm512_and_si512(rd, M);
            br = _mm512_srai_epi64(rd, 52);
        }
        da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(a[D - 1], n[D - 1]), br);
        const __m512i below = _mm512_srai_epi64(da[D - 1], 63);
        value r;
        for (unsigned j = 0; j < D; ++j) r.d[j] = pick(below, a[j], da[j]);
        return r;
    }

    [[gnu::always_inline]] static __m512i carry(__m512i x) noexcept {
        return _mm512_srli_epi64(_mm512_add_epi64(x, _mm512_set1_epi64(int64_t(wide_digit_mask))), 52);
    }
    [[gnu::always_inline]] static __m512i pick(__m512i s, __m512i a, __m512i b) noexcept {
        return _mm512_ternarylogic_epi64(s, a, b, 0xca);
    }
};

}  // namespace sbn4::core::mont::kernel
