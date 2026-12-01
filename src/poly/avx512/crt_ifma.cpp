// SPDX-License-Identifier: LGPL-3.0-or-later
// AVX-512 IFMA accelerated Multi-Mod, Explicit-CRT GEMM, Digit-Major u52 planar delayed-REDC
// Schoolbook/mulmid, and batch-8 ring8_wide subproduct-tree leaf builder for sbn4::poly.
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/mont/ring8_wide.hpp"
#include "core/mont/avx512/ring8_wide.hpp"
#include "poly/avx512/p48_internal.hpp"
#include "poly/gen/p48_primes.hpp"
#include <cstring>
#include <immintrin.h>
#include <utility>

namespace sbn4::poly::avx512_detail {

namespace {

using V = __m512i;
inline constexpr uint64_t M52 = (uint64_t(1) << 52) - 1;
inline constexpr uint64_t M48 = (uint64_t(1) << 48) - 1;

[[gnu::always_inline]] inline V vset(uint64_t x) noexcept { return _mm512_set1_epi64(static_cast<long long>(x)); }

[[gnu::always_inline]] inline V b52(V a, V c, V rec, V pn) noexcept {
    const V z = _mm512_setzero_si512();
    const V q = _mm512_madd52hi_epu64(z, a, rec);
    V s = _mm512_madd52lo_epu64(z, a, c);
    s = _mm512_madd52lo_epu64(s, q, pn);
    return _mm512_and_si512(s, vset(M52));
}

[[gnu::always_inline]] inline V foldz(V x, V r1, V pn) noexcept {
    const V q = _mm512_madd52hi_epu64(_mm512_setzero_si512(), x, r1);
    return _mm512_and_si512(_mm512_madd52lo_epu64(x, q, pn), vset(M52));
}

[[gnu::always_inline]] inline V shp(V x, V p) noexcept { return _mm512_min_epu64(x, _mm512_sub_epi64(x, p)); }

inline void limbs_to_u52_1(uint64_t *digits, size_t ndigits, const core::limb *src, size_t nlimbs) noexcept {
    for (size_t t = 0; t < ndigits; ++t) {
        const size_t bit = t * 52;
        const size_t w = bit >> 6;
        const unsigned sh = unsigned(bit & 63);
        uint64_t v = (w < nlimbs) ? (src[w] >> sh) : 0;
        if (sh > 12 && w + 1 < nlimbs) v |= src[w + 1] << (64 - sh);
        digits[t] = v & M52;
    }
}

inline void u52_to_limbs_1(core::limb *dst, size_t nlimbs, const uint64_t *digits, size_t ndigits) noexcept {
    std::memset(dst, 0, nlimbs * sizeof(core::limb));
    for (size_t t = 0; t < ndigits; ++t) {
        const size_t bit = t * 52;
        const size_t w = bit >> 6;
        const unsigned sh = unsigned(bit & 63);
        if (w < nlimbs) dst[w] |= digits[t] << sh;
        if (sh > 12 && w + 1 < nlimbs) dst[w + 1] |= digits[t] >> (64 - sh);
    }
}

// ---- Specialized p48 CRT-IFMA context ----

struct p48_crt_priv {
    const crt_common *common = nullptr;
    size_t D = 0;
    uint64_t *alpha_u52 = nullptr;    // [m * D] (pre-scaled by 2^52 mod N when use_mont_redc)
    uint64_t *mu_neg_u52 = nullptr;   // [D]     (pre-scaled by 2^52 mod N when use_mont_redc)
    double *inv_p_d = nullptr;        // [m]
    uint64_t *pow52_4 = nullptr;      // [((m + 3) / 4) * D * 4]: 4-prime-grouped 2^(52*t) mod p_r
    uint64_t n_u52[32]{};             // modulus N in radix 2^52
    uint64_t n2_u52[32]{};            // 2*N in radix 2^52 (top digit unmasked)
    uint64_t n4_u52[32]{};            // 4*N in radix 2^52 (top digit unmasked)
    uint64_t n0inv = 0;               // -N^(-1) mod 2^52
    bool use_mont_redc = false;       // true for odd N with nm >= 2
};

// ---- Compile-time bucketed u52x8 AoS-to-AoS convolution window ----
// Replaces runtime-D planar loops with zero-spill compile-time buckets:
//   - D in {3, 4, 5, 6, 8, 10}:  direct u52x8 Schoolbook (2D <= 20 ZMM accumulators, 0 spills)
//   - D in {12, 14, 16, 18, 20}: Linearly-Amortized Limb-Karatsuba (3 zero-spill K x K blocks, K <= 10)
// Unified window handles poly_mul (c_lo=0, out_len=na+nb-1), poly_mulmid (c_lo=nb-1, out_len=na-nb+1),
// and poly_mullow (c_lo=0, out_len=d). Natively alias-safe (reads all of a, b before writing r).

template <unsigned D>
[[gnu::always_inline]] inline void aos_to_plane_1_d(uint64_t *planes, size_t stride, size_t col, const core::limb *w,
                                                    size_t nm) noexcept {
    #pragma clang loop unroll(full)
    for (unsigned d = 0; d < D; ++d) {
        constexpr unsigned b0 = 0;
        (void)b0;
        const unsigned bit = d * 52;
        const unsigned wi = bit >> 6;
        const unsigned sh = bit & 63u;
        uint64_t v = (wi < nm) ? (w[wi] >> sh) : 0;
        if (sh > 12 && wi + 1 < nm) v |= w[wi + 1] << (64 - sh);
        planes[d * stride + col] = v & M52;
    }
}

template <unsigned D>
[[gnu::always_inline]] inline void plane_to_aos_1_d(core::limb *w, size_t nm, const uint64_t *planes, size_t stride,
                                                    size_t col) noexcept {
    for (size_t i = 0; i < nm; ++i) w[i] = 0;
    #pragma clang loop unroll(full)
    for (unsigned d = 0; d < D; ++d) {
        const uint64_t v = planes[d * stride + col];
        const unsigned bit = d * 52;
        const unsigned wi = bit >> 6;
        const unsigned sh = bit & 63u;
        if (wi < nm) w[wi] |= v << sh;
        if (sh > 12 && wi + 1 < nm) w[wi + 1] |= v >> (64 - sh);
    }
}

// Branchless conditional subtraction of (2^shift) * N in radix 2^52 (shift in {0, 1, 2, 3}).
// Runtime shift avoids 4x template code bloat; fast path (max_q == 1) inlines shift == 0 only.
template <unsigned D>
[[gnu::noinline]] void u52_csub_shiftN(V *out, const V *n, unsigned shift) noexcept {
    const V mask = vset(M52);
    const V z = _mm512_setzero_si512();
    V br = z, mcy = z;
    V da[D];
    const __m128i vsh = _mm_cvtsi32_si128(int(shift));
    #pragma clang loop unroll(full)
    for (unsigned j = 0; j + 1 < D; ++j) {
        const V mn_raw = _mm512_add_epi64(_mm512_sll_epi64(n[j], vsh), mcy);
        const V mn = _mm512_and_si512(mn_raw, mask);
        mcy = _mm512_srli_epi64(mn_raw, 52);
        const V d = _mm512_add_epi64(_mm512_sub_epi64(out[j], mn), br);
        da[j] = _mm512_and_si512(d, mask);
        br = _mm512_srai_epi64(d, 52);
    }
    const V mn_last = _mm512_add_epi64(_mm512_sll_epi64(n[D - 1], vsh), mcy);
    da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(out[D - 1], mn_last), br);
    const __mmask8 neg = _mm512_cmplt_epi64_mask(da[D - 1], z);
    #pragma clang loop unroll(full)
    for (unsigned j = 0; j < D; ++j) out[j] = _mm512_mask_blend_epi64(neg, da[j], out[j]);
}

// 8-lane delayed Montgomery reduction: reduces 2D-limb signed/unsigned sum -> D limbs in [0, N).
// Out-of-line per D to keep u52_mul_window_d small and prevent register-allocator bloat.
template <unsigned D>
[[gnu::noinline]] void u52_redc_vec_exact(V *__restrict out, V *__restrict acc_mem, const V *__restrict n,
                                          uint64_t n0inv_s, uint32_t max_q) noexcept {
    const V mask = vset(M52);
    const V z = _mm512_setzero_si512();
    const V ninv0 = vset(n0inv_s);

    V c = z;
    for (unsigned i = 0; i < 2 * D; ++i) {
        const V v = _mm512_add_epi64(acc_mem[i], c);
        acc_mem[i] = _mm512_and_si512(v, mask);
        c = _mm512_srai_epi64(v, 52);
    }
    V top = c;

    if constexpr (D <= 10) {
        V acc[2 * D];
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < 2 * D; ++i) acc[i] = acc_mem[i];
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < D; ++i) {
            const V *np = n;
            asm volatile("" : "+r"(np));
            const V qi = _mm512_and_si512(_mm512_madd52lo_epu64(z, acc[i], ninv0), mask);
            const V lo0 = _mm512_madd52lo_epu64(acc[i], qi, np[0]);
            V prev_hi = _mm512_madd52hi_epu64(_mm512_srli_epi64(lo0, 52), qi, np[0]);
            #pragma clang loop unroll(full)
            for (unsigned j = 1; j < D; ++j) {
                V s = _mm512_add_epi64(acc[i + j], prev_hi);
                s = _mm512_madd52lo_epu64(s, qi, np[j]);
                acc[i + j] = _mm512_and_si512(s, mask);
                prev_hi = _mm512_madd52hi_epu64(_mm512_srli_epi64(s, 52), qi, np[j]);
            }
            const V tail = _mm512_add_epi64(acc[i + D], prev_hi);
            acc[i + D] = _mm512_and_si512(tail, mask);
            const V tc = _mm512_srli_epi64(tail, 52);
            if (i + D + 1 < 2 * D) acc[i + D + 1] = _mm512_add_epi64(acc[i + D + 1], tc);
            else top = _mm512_add_epi64(top, tc);
        }
        V fc = z;
        #pragma clang loop unroll(full)
        for (unsigned j = 0; j + 1 < D; ++j) {
            const V v = _mm512_add_epi64(acc[D + j], fc);
            out[j] = _mm512_and_si512(v, mask);
            fc = _mm512_srli_epi64(v, 52);
        }
        out[D - 1] = _mm512_add_epi64(_mm512_add_epi64(acc[2 * D - 1], fc), _mm512_slli_epi64(top, 52));
    } else {
        // Circular D+1 register window for D in {12, 14, 16, 18, 20}: keeps working window in <= 21 ZMMs (0 spills!).
        constexpr unsigned W = D + 1;
        V win[W];
        #pragma clang loop unroll(full)
        for (unsigned j = 0; j < W; ++j) win[j] = acc_mem[j];
        for (unsigned i = 0; i < D; ++i) {
            const V *np = n;
            asm volatile("" : "+r"(np));
            const V qi = _mm512_and_si512(_mm512_madd52lo_epu64(z, win[0], ninv0), mask);
            const V lo0 = _mm512_madd52lo_epu64(win[0], qi, np[0]);
            V prev_hi = _mm512_madd52hi_epu64(_mm512_srli_epi64(lo0, 52), qi, np[0]);
            #pragma clang loop unroll(full)
            for (unsigned j = 1; j < D; ++j) {
                V s = _mm512_add_epi64(win[j], prev_hi);
                s = _mm512_madd52lo_epu64(s, qi, np[j]);
                win[j - 1] = _mm512_and_si512(s, mask);
                prev_hi = _mm512_madd52hi_epu64(_mm512_srli_epi64(s, 52), qi, np[j]);
            }
            const V tail = _mm512_add_epi64(win[D], prev_hi);
            win[D - 1] = _mm512_and_si512(tail, mask);
            const V tc = _mm512_srli_epi64(tail, 52);
            if (i + D + 1 < 2 * D) {
                win[D] = _mm512_add_epi64(acc_mem[i + D + 1], tc);
            } else {
                win[D] = z;
                top = _mm512_add_epi64(top, tc);
            }
        }
        V fc = z;
        #pragma clang loop unroll(full)
        for (unsigned j = 0; j + 1 < D; ++j) {
            const V v = _mm512_add_epi64(win[j], fc);
            out[j] = _mm512_and_si512(v, mask);
            fc = _mm512_srli_epi64(v, 52);
        }
        out[D - 1] = _mm512_add_epi64(_mm512_add_epi64(win[D - 1], fc), _mm512_slli_epi64(top, 52));
    }

    if (max_q >= 8) u52_csub_shiftN<D>(out, n, 3);
    if (max_q >= 4) u52_csub_shiftN<D>(out, n, 2);
    if (max_q >= 2) u52_csub_shiftN<D>(out, n, 1);
    // Inline fast-path single csub(N) (max_q == 1 for >= 99% of calls at D >= 10).
    V br = z;
    V da[D];
    #pragma clang loop unroll(full)
    for (unsigned j = 0; j + 1 < D; ++j) {
        const V d = _mm512_add_epi64(_mm512_sub_epi64(out[j], n[j]), br);
        da[j] = _mm512_and_si512(d, mask);
        br = _mm512_srai_epi64(d, 52);
    }
    da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(out[D - 1], n[D - 1]), br);
    const __mmask8 neg = _mm512_cmplt_epi64_mask(da[D - 1], z);
    #pragma clang loop unroll(full)
    for (unsigned j = 0; j < D; ++j) out[j] = _mm512_mask_blend_epi64(neg, da[j], out[j]);
}

// Zero-spill BK x BK inner convolution accumulator across 8 output coefficients [c_base .. c_base + 7] (BK <= 10).
// Out-of-line so all 2*BK <= 20 accumulators stay 100% in ZMMs with 0 spills and BK=3..10 are shared across buckets!
// Loads each B-limb vector once per i (10x fewer vector loads than reloading per r); for BK >= 9, tiles B into two
// <= 5-vector halves so peak ZMM live count stays <= 26 (zero ZMM spills on all BK <= 10).
template <unsigned BK>
[[gnu::noinline]] void u52_acc_block8(V *__restrict out, const uint64_t *a_pl, size_t a_stride,
                                      const uint64_t *b_base, size_t b_stride, size_t ilo, size_t ihi,
                                      size_t c_base) noexcept {
    static_assert(BK <= 10);
    const V z = _mm512_setzero_si512();
    V acc[2 * BK];
    #pragma clang loop unroll(full)
    for (unsigned m = 0; m < 2 * BK; ++m) acc[m] = z;

    const uint64_t *ap_i = a_pl + ilo;
    const uint64_t *bp_i = b_base + (ptrdiff_t(c_base) - ptrdiff_t(ilo));

    for (size_t i = ilo; i < ihi; ++i, ++ap_i, --bp_i) {
        if constexpr (BK <= 8) {
            V bv[BK];
            const uint64_t *bp = bp_i;
            #pragma clang loop unroll(full)
            for (unsigned c = 0; c < BK; ++c) {
                bv[c] = _mm512_loadu_si512(bp);
                bp += b_stride;
                asm volatile("" : "+r"(bp));
            }
            const uint64_t *ap = ap_i;
            #pragma clang loop unroll(full)
            for (unsigned r = 0; r < BK; ++r) {
                const V ar = vset(*ap);
                ap += a_stride;
                asm volatile("" : "+r"(ap));
                #pragma clang loop unroll(full)
                for (unsigned c = 0; c < BK; ++c) {
                    acc[r + c] = _mm512_madd52lo_epu64(acc[r + c], ar, bv[c]);
                    acc[r + c + 1] = _mm512_madd52hi_epu64(acc[r + c + 1], ar, bv[c]);
                }
            }
        } else {
            constexpr unsigned H0 = BK / 2;
            constexpr unsigned H1 = BK - H0;
            const uint64_t *bp = bp_i;
            {
                V bv[H0];
                #pragma clang loop unroll(full)
                for (unsigned c = 0; c < H0; ++c) {
                    bv[c] = _mm512_loadu_si512(bp);
                    bp += b_stride;
                    asm volatile("" : "+r"(bp));
                }
                const uint64_t *ap = ap_i;
                #pragma clang loop unroll(full)
                for (unsigned r = 0; r < BK; ++r) {
                    const V ar = vset(*ap);
                    ap += a_stride;
                    asm volatile("" : "+r"(ap));
                    #pragma clang loop unroll(full)
                    for (unsigned c = 0; c < H0; ++c) {
                        acc[r + c] = _mm512_madd52lo_epu64(acc[r + c], ar, bv[c]);
                        acc[r + c + 1] = _mm512_madd52hi_epu64(acc[r + c + 1], ar, bv[c]);
                    }
                }
            }
            {
                V bv[H1];
                #pragma clang loop unroll(full)
                for (unsigned c = 0; c < H1; ++c) {
                    bv[c] = _mm512_loadu_si512(bp);
                    bp += b_stride;
                    asm volatile("" : "+r"(bp));
                }
                const uint64_t *ap = ap_i;
                #pragma clang loop unroll(full)
                for (unsigned r = 0; r < BK; ++r) {
                    const V ar = vset(*ap);
                    ap += a_stride;
                    asm volatile("" : "+r"(ap));
                    #pragma clang loop unroll(full)
                    for (unsigned c = 0; c < H1; ++c) {
                        acc[r + H0 + c] = _mm512_madd52lo_epu64(acc[r + H0 + c], ar, bv[c]);
                        acc[r + H0 + c + 1] = _mm512_madd52hi_epu64(acc[r + H0 + c + 1], ar, bv[c]);
                    }
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (unsigned m = 0; m < 2 * BK; ++m) out[m] = acc[m];
}

template <unsigned D>
[[gnu::noinline]] void u52_mul_window_d(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb,
                                        size_t c_lo, size_t out_len, size_t nm, const u52_mod_precomp &u52,
                                        frame &scratch) noexcept {
    constexpr bool UseKara = (D >= 12);
    constexpr unsigned K = D / 2;
    static_assert(!UseKara || (D % 2 == 0 && K <= 10));

    // Always prescale the shorter polynomial (polynomial multiplication is commutative).
    if (na > nb) {
        const core::limb *tp = a;
        a = b;
        b = tp;
        const size_t tn = na;
        na = nb;
        nb = tn;
    }

    const V mask = vset(M52);
    const V z = _mm512_setzero_si512();

    // Lightweight ring8_wide<D, true> initialized directly from precomputed u52 (zero setup loops!).
    using Ring = core::mont::kernel::ring8_wide<D, true>;
    Ring R;
    V n[D];
    typename Ring::value vscale;
    uint64_t two_cy = 0;
    #pragma clang loop unroll(full)
    for (unsigned d = 0; d < D; ++d) {
        n[d] = vset(u52.n[d]);
        R.n[d] = n[d];
        const uint64_t two_s = (u52.n[d] << 1) + two_cy;
        R.N[d] = vset(two_s & M52);
        two_cy = two_s >> 52;
        vscale.d[d] = vset(u52.scale[d]);
    }
    R.ninv = vset(u52.n0inv);

    const size_t a_stride = (na + 7) & ~size_t(7);
    const size_t b_stride = (nb + 23) & ~size_t(7);   // 7 leading + nb + >=9 trailing zeros
    const size_t o_stride = (out_len + 7) & ~size_t(7);

    frame_scope sc(scratch);
    auto *a_pl = scratch.take<uint64_t>(D * a_stride);
    auto *b_pl = scratch.take<uint64_t>(D * b_stride);
    auto *out_pl = scratch.take<uint64_t>(D * o_stride);
    uint64_t *as_pl = nullptr, *bs_pl = nullptr, *ca_arr = nullptr, *cb_arr = nullptr;
    if constexpr (UseKara) {
        as_pl = scratch.take<uint64_t>(K * a_stride);
        bs_pl = scratch.take<uint64_t>(K * b_stride);
        ca_arr = scratch.take<uint64_t>(a_stride);
        cb_arr = scratch.take<uint64_t>(b_stride);
    }

    // 1. Convert shorter side A to planar, batch-scale 8 coeffs at a time by R_52 (or R_52 * R_64^-1),
    //    and (for UseKara) compute As = A_lo + A_hi + top carry while vectors are hot in ZMMs.
    for (size_t i = 0; i < na; ++i) aos_to_plane_1_d<D>(a_pl, a_stride, i, a + i * nm, nm);
    for (size_t i = na; i < a_stride; ++i) {
        #pragma clang loop unroll(full)
        for (unsigned d = 0; d < D; ++d) a_pl[d * a_stride + i] = 0;
    }
    for (size_t i = 0; i < a_stride; i += 8) {
        typename Ring::value va;
        #pragma clang loop unroll(full)
        for (unsigned d = 0; d < D; ++d) va.d[d] = _mm512_load_si512(a_pl + d * a_stride + i);
        va = R.mul(va, vscale);   // lazy output in [0, 2N)
        #pragma clang loop unroll(full)
        for (unsigned d = 0; d < D; ++d) _mm512_store_si512(a_pl + d * a_stride + i, va.d[d]);
        if constexpr (UseKara) {
            V ca = z;
            #pragma clang loop unroll(full)
            for (unsigned d = 0; d < K; ++d) {
                const V s = _mm512_add_epi64(_mm512_add_epi64(va.d[d], va.d[K + d]), ca);
                _mm512_store_si512(as_pl + d * a_stride + i, _mm512_and_si512(s, mask));
                ca = _mm512_srli_epi64(s, 52);
            }
            _mm512_store_si512(ca_arr + i, ca);
        }
    }

    // 2. Convert longer side B to zero-padded planar (7 leading zeros, >= 9 trailing zeros).
    uint64_t *b_base = b_pl + 7;
    const size_t b_tail = b_stride - 7 - nb;
    for (unsigned d = 0; d < D; ++d) {
        std::memset(b_pl + d * b_stride, 0, 7 * sizeof(uint64_t));
        std::memset(b_base + d * b_stride + nb, 0, b_tail * sizeof(uint64_t));
    }
    uint64_t *bs_base = nullptr, *cb_base = nullptr;
    if constexpr (UseKara) {
        bs_base = bs_pl + 7;
        cb_base = cb_arr + 7;
        for (unsigned d = 0; d < K; ++d) {
            std::memset(bs_pl + d * b_stride, 0, 7 * sizeof(uint64_t));
            std::memset(bs_base + d * b_stride + nb, 0, b_tail * sizeof(uint64_t));
        }
        std::memset(cb_arr, 0, 7 * sizeof(uint64_t));
        std::memset(cb_base + nb, 0, b_tail * sizeof(uint64_t));
    }
    for (size_t j = 0; j < nb; ++j) {
        aos_to_plane_1_d<D>(b_base, b_stride, j, b + j * nm, nm);
        if constexpr (UseKara) {
            uint64_t cb = 0;
            #pragma clang loop unroll(full)
            for (unsigned d = 0; d < K; ++d) {
                const uint64_t s = b_base[d * b_stride + j] + b_base[(K + d) * b_stride + j] + cb;
                bs_base[d * b_stride + j] = s & M52;
                cb = s >> 52;
            }
            cb_base[j] = cb;
        }
    }

    // 3. Convolve 8 output coeffs per block [c_lo + k .. c_lo + k + 7] + vectorized delayed REDC.
    // Lazy A' < 2N, B < N => sum of <= na terms < 2 * na * N^2 => after REDC < (2*na/headroom + 1) * N.
    const uint32_t max_q = uint32_t((2 * na) / u52.headroom) + 1u;
    for (size_t k = 0; k < out_len; k += 8) {
        const size_t c_base = c_lo + k;
        const size_t ilo = c_base >= nb ? (c_base - nb + 1) : 0;
        const size_t ihi = sbn4::algo::min(na, c_base + 8);
        V acc[2 * D];
        if constexpr (!UseKara) {
            u52_acc_block8<D>(acc, a_pl, a_stride, b_base, b_stride, ilo, ihi, c_base);
        } else {
            V sz0[2 * K], sz2[2 * K], sm[2 * K];
            u52_acc_block8<K>(sz0, a_pl, a_stride, b_base, b_stride, ilo, ihi, c_base);
            u52_acc_block8<K>(sz2, a_pl + K * a_stride, a_stride, b_base + K * b_stride, b_stride, ilo, ihi, c_base);
            u52_acc_block8<K>(sm, as_pl, a_stride, bs_base, b_stride, ilo, ihi, c_base);

            V sm_top = z;
            for (size_t i = ilo; i < ihi; ++i) {
                const ptrdiff_t boff = ptrdiff_t(c_base) - ptrdiff_t(i);
                const uint64_t cai = ca_arr[i];
                const V cbv = _mm512_loadu_si512(cb_base + boff);
                const __mmask8 mb = _mm512_cmpneq_epi64_mask(cbv, z);
                if (cai) {
                    #pragma clang loop unroll(full)
                    for (unsigned t = 0; t < K; ++t)
                        sm[K + t] = _mm512_add_epi64(sm[K + t], _mm512_loadu_si512(bs_base + t * b_stride + boff));
                    sm_top = _mm512_add_epi64(sm_top, cbv);
                }
                if (mb) {
                    #pragma clang loop unroll(full)
                    for (unsigned t = 0; t < K; ++t)
                        sm[K + t] =
                            _mm512_mask_add_epi64(sm[K + t], mb, sm[K + t], vset(as_pl[t * a_stride + i]));
                }
            }
            #pragma clang loop unroll(full)
            for (unsigned t = 0; t < K; ++t) {
                acc[t] = sz0[t];
                acc[K + t] = _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(sz0[K + t], sm[t]), sz0[t]), sz2[t]);
                acc[2 * K + t] =
                    _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(sz2[t], sm[K + t]), sz0[K + t]), sz2[K + t]);
                acc[3 * K + t] = sz2[K + t];
            }
            acc[3 * K] = _mm512_add_epi64(acc[3 * K], sm_top);
        }
        V res[D];
        u52_redc_vec_exact<D>(res, acc, n, u52.n0inv, max_q);
        #pragma clang loop unroll(full)
        for (unsigned d = 0; d < D; ++d) _mm512_store_si512(out_pl + d * o_stride + k, res[d]);
    }

    // 4. Write exact canonical [0, N) outputs back to AoS limbs (safe even if r aliases a or b).
    for (size_t c = 0; c < out_len; ++c) plane_to_aos_1_d<D>(r + c * nm, nm, out_pl, o_stride, c);
}

void u52_mul_window_aos_dispatch(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb,
                                 size_t c_lo, size_t out_len, size_t nm, const u52_mod_precomp &u52,
                                 frame &scratch) noexcept {
    switch (u52.bucket) {
        case 3:  u52_mul_window_d<3>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 4:  u52_mul_window_d<4>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 5:  u52_mul_window_d<5>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 6:  u52_mul_window_d<6>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 8:  u52_mul_window_d<8>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 10: u52_mul_window_d<10>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 12: u52_mul_window_d<12>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 14: u52_mul_window_d<14>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 16: u52_mul_window_d<16>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 18: u52_mul_window_d<18>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        case 20: u52_mul_window_d<20>(r, a, na, b, nb, c_lo, out_len, nm, u52, scratch); return;
        default: SBN4_INVARIANT(false, "u52_mul_window_aos_dispatch: unsupported bucket");
    }
}

// ---- Batch-8 Inter-Poly Subproduct-Tree Leaves via zero-spill kernel::ring8_wide<D, true> ----
// Builds 8 monic polynomials of degree `leaf_deg` (in {2, 4, 8, 16}) from 8 * leaf_deg roots in lockstep!
template <unsigned D>
[[gnu::noinline]] void batch8_product_roots_d(core::limb *out_8polys, const core::limb *roots, size_t leaf_deg,
                                              const mod_ring &ring, frame &scratch) noexcept {
    using Ring = core::mont::kernel::ring8_wide<D, false>;
    using Val = typename Ring::value;
    const size_t nm = ring.nm;

    // Initialize 8 identical lanes of modulus N (strict mode supports all bit-lengths <= 52*D).
    core::mont::wide_moduli<D> wm{};
    const bool ok = core::mont::wide_setup_same<D, false>(ring.m, nm, wm);
    SBN4_INVARIANT(ok, "batch8_product_roots: wide_setup_same");
    Ring R(wm, true);

    frame_scope sc(scratch);
    auto *cur = scratch.take<Val>(leaf_deg);
    auto *nxt = scratch.take<Val>(leaf_deg);

    // Level 0 (deg 1): low coeff of (x - r_j) is (-r_j mod N), packed to 8-lane u52 and converted to R_52-mont.
    alignas(64) uint64_t lane_buf[D * 8];
    uint64_t dig[D];
    for (size_t j = 0; j < leaf_deg; ++j) {
        for (size_t l = 0; l < 8; ++l) {
            const core::limb *rp = roots + (l * leaf_deg + j) * nm;
            core::limb neg_r[core::mont::max_limbs];
            if (ring.mont_domain) {
                core::limb std_r[core::mont::max_limbs];
                core::mont::from(ring.mfix, std_r, rp);
                ring.neg(neg_r, std_r);
            } else {
                ring.neg(neg_r, rp);
            }
            core::mont::limbs_to_digits52(dig, D, neg_r, nm);
            for (unsigned t = 0; t < D; ++t) lane_buf[t * 8 + l] = dig[t];
        }
        cur[j] = R.to(Ring::load(lane_buf));
    }

    // Bottom-up merge: deg = 1 -> 2 -> 4 -> 8 -> leaf_deg.
    // At step `deg`, we have `cnt = leaf_deg / deg` monic polynomials in `cur`, each storing its `deg` low coeffs.
    for (size_t deg = 1; deg < leaf_deg; deg <<= 1) {
        const size_t pairs = leaf_deg / (2 * deg);
        for (size_t p = 0; p < pairs; ++p) {
            const Val *A = cur + (2 * p) * deg;
            const Val *B = cur + (2 * p + 1) * deg;
            Val *C = nxt + p * (2 * deg);
            // Multiply monic (x^deg + A) * (x^deg + B) = x^(2*deg) + (A + B) x^deg + A*B.
            for (size_t k = 0; k < 2 * deg; ++k) {
                if (k < deg) {
                    Val acc = R.mul(A[0], B[k]);
                    for (size_t i = 1; i <= k; ++i) acc = R.add(acc, R.mul(A[i], B[k - i]));
                    C[k] = acc;
                } else {
                    const size_t t = k - deg;
                    Val acc = R.add(A[t], B[t]);
                    for (size_t i = t + 1; i < deg; ++i) acc = R.add(acc, R.mul(A[i], B[k - i]));
                    C[k] = acc;
                }
            }
        }
        std::memcpy(cur, nxt, leaf_deg * sizeof(Val));
    }

    // Convert low `leaf_deg` coefficients back to AoS limbs (standard or R_64-mont domain).
    for (size_t j = 0; j < leaf_deg; ++j) {
        Ring::store(R.from(cur[j]), lane_buf);
        for (size_t l = 0; l < 8; ++l) {
            for (unsigned t = 0; t < D; ++t) dig[t] = lane_buf[t * 8 + l];
            core::limb std_out[core::mont::max_limbs];
            core::mont::digits52_to_limbs(std_out, nm, dig, D);
            core::limb *dst = out_8polys + (l * leaf_deg + j) * nm;
            if (ring.mont_domain) core::mont::to(ring.mfix, dst, std_out);
            else std::memcpy(dst, std_out, nm * sizeof(core::limb));
        }
    }
}

void batch8_product_roots_dispatch(core::limb *out_8polys, const core::limb *roots, size_t leaf_deg,
                                   const mod_ring &ring, frame &scratch) noexcept {
    switch (ring.D) {
    case 2:  return batch8_product_roots_d<2>(out_8polys, roots, leaf_deg, ring, scratch);
    case 3:  return batch8_product_roots_d<3>(out_8polys, roots, leaf_deg, ring, scratch);
    case 4:  return batch8_product_roots_d<4>(out_8polys, roots, leaf_deg, ring, scratch);
    case 5:  return batch8_product_roots_d<5>(out_8polys, roots, leaf_deg, ring, scratch);
    case 6:  return batch8_product_roots_d<6>(out_8polys, roots, leaf_deg, ring, scratch);
    case 7:  return batch8_product_roots_d<7>(out_8polys, roots, leaf_deg, ring, scratch);
    case 8:  return batch8_product_roots_d<8>(out_8polys, roots, leaf_deg, ring, scratch);
    case 9:  return batch8_product_roots_d<9>(out_8polys, roots, leaf_deg, ring, scratch);
    case 10: return batch8_product_roots_d<10>(out_8polys, roots, leaf_deg, ring, scratch);
    case 11: return batch8_product_roots_d<11>(out_8polys, roots, leaf_deg, ring, scratch);
    case 12: return batch8_product_roots_d<12>(out_8polys, roots, leaf_deg, ring, scratch);
    case 13: return batch8_product_roots_d<13>(out_8polys, roots, leaf_deg, ring, scratch);
    case 14: return batch8_product_roots_d<14>(out_8polys, roots, leaf_deg, ring, scratch);
    case 15: return batch8_product_roots_d<15>(out_8polys, roots, leaf_deg, ring, scratch);
    case 16: return batch8_product_roots_d<16>(out_8polys, roots, leaf_deg, ring, scratch);
    case 17: return batch8_product_roots_d<17>(out_8polys, roots, leaf_deg, ring, scratch);
    case 18: return batch8_product_roots_d<18>(out_8polys, roots, leaf_deg, ring, scratch);
    case 19: return batch8_product_roots_d<19>(out_8polys, roots, leaf_deg, ring, scratch);
    case 20: return batch8_product_roots_d<20>(out_8polys, roots, leaf_deg, ring, scratch);
    default: SBN4_INVARIANT(false, "batch8_product_roots_dispatch: D in 2..20");
    }
}

// ---- Vectorized nm in {2, 3, 4} AoS <-> u52x8 helpers (zero stack roundtrip!) ----

[[gnu::always_inline]] inline void load_u52_vec8_nm2(V *dst, size_t D, const core::limb *src) noexcept {
    const V vM52 = vset(M52);
    const V v0 = _mm512_loadu_si512(src);
    const V v1 = _mm512_loadu_si512(src + 8);
    const V L0 = _mm512_permutex2var_epi64(v0, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), v1);
    const V L1 = _mm512_permutex2var_epi64(v0, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), v1);
    dst[0] = _mm512_and_si512(L0, vM52);
    dst[1] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L0, 52), _mm512_slli_epi64(L1, 12)), vM52);
    if (D > 2) dst[2] = _mm512_srli_epi64(L1, 40);
}

[[gnu::always_inline]] inline void load_u52_vec8_nm3(V *dst, size_t D, const core::limb *src) noexcept {
    const V vM52 = vset(M52);
    const V v0 = _mm512_loadu_si512(src);
    const V v1 = _mm512_loadu_si512(src + 8);
    const V v2 = _mm512_loadu_si512(src + 16);
    const V L0 = _mm512_mask_permutexvar_epi64(
        _mm512_permutex2var_epi64(v0, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), v1),
        0xC0, _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 2, 5), v2);
    const V L1 = _mm512_mask_permutexvar_epi64(
        _mm512_permutex2var_epi64(v0, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), v1),
        0xE0, _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 3, 6), v2);
    const V L2 = _mm512_mask_permutexvar_epi64(
        _mm512_permutex2var_epi64(v0, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), v1),
        0xE0, _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 4, 7), v2);
    dst[0] = _mm512_and_si512(L0, vM52);
    dst[1] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L0, 52), _mm512_slli_epi64(L1, 12)), vM52);
    dst[2] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L1, 40), _mm512_slli_epi64(L2, 24)), vM52);
    if (D > 3) dst[3] = _mm512_srli_epi64(L2, 28);
}

[[gnu::always_inline]] inline void load_u52_vec8_nm4(V *dst, size_t D, const core::limb *src) noexcept {
    const V vM52 = vset(M52);
    const V v0 = _mm512_loadu_si512(src);
    const V v1 = _mm512_loadu_si512(src + 8);
    const V v2 = _mm512_loadu_si512(src + 16);
    const V v3 = _mm512_loadu_si512(src + 24);
    const V b0 = _mm512_shuffle_i64x2(v0, v1, 0x44);
    const V b1 = _mm512_shuffle_i64x2(v0, v1, 0xee);
    const V b2 = _mm512_shuffle_i64x2(v2, v3, 0x44);
    const V b3 = _mm512_shuffle_i64x2(v2, v3, 0xee);
    const V t0 = _mm512_unpacklo_epi64(b0, b1);
    const V t1 = _mm512_unpackhi_epi64(b0, b1);
    const V t2 = _mm512_unpacklo_epi64(b2, b3);
    const V t3 = _mm512_unpackhi_epi64(b2, b3);
    const V idx_lo = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
    const V idx_hi = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    const V L0 = _mm512_permutex2var_epi64(t0, idx_lo, t2);
    const V L2 = _mm512_permutex2var_epi64(t0, idx_hi, t2);
    const V L1 = _mm512_permutex2var_epi64(t1, idx_lo, t3);
    const V L3 = _mm512_permutex2var_epi64(t1, idx_hi, t3);
    dst[0] = _mm512_and_si512(L0, vM52);
    dst[1] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L0, 52), _mm512_slli_epi64(L1, 12)), vM52);
    dst[2] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L1, 40), _mm512_slli_epi64(L2, 24)), vM52);
    dst[3] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L2, 28), _mm512_slli_epi64(L3, 36)), vM52);
    if (D > 4) dst[4] = _mm512_srli_epi64(L3, 16);
}

template <unsigned D>
[[gnu::always_inline]] inline void store_u52_vec8_nm2(core::limb *dst, const V *T) noexcept {
    const V L0 = _mm512_or_si512(T[0], _mm512_slli_epi64(T[1], 52));
    V L1 = _mm512_srli_epi64(T[1], 12);
    if constexpr (D > 2) L1 = _mm512_or_si512(L1, _mm512_slli_epi64(T[2], 40));
    _mm512_storeu_si512(dst,     _mm512_permutex2var_epi64(L0, _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11), L1));
    _mm512_storeu_si512(dst + 8, _mm512_permutex2var_epi64(L0, _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15), L1));
}

template <unsigned D>
[[gnu::always_inline]] inline void store_u52_vec8_nm3(core::limb *dst, const V *T) noexcept {
    const V L0 = _mm512_or_si512(T[0], _mm512_slli_epi64(T[1], 52));
    const V L1 = _mm512_or_si512(_mm512_srli_epi64(T[1], 12), _mm512_slli_epi64(T[2], 40));
    V L2 = _mm512_srli_epi64(T[2], 24);
    if constexpr (D > 3) L2 = _mm512_or_si512(L2, _mm512_slli_epi64(T[3], 28));
    const V p0 = _mm512_mask_permutexvar_epi64(
        _mm512_permutex2var_epi64(L0, _mm512_setr_epi64(0, 8, 0, 1, 9, 0, 2, 10), L1),
        0x24, _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 0, 0), L2);
    const V p1 = _mm512_mask_permutexvar_epi64(
        _mm512_permutex2var_epi64(L0, _mm512_setr_epi64(0, 3, 11, 0, 4, 12, 0, 5), L1),
        0x49, _mm512_setr_epi64(2, 0, 0, 3, 0, 0, 4, 0), L2);
    const V p2 = _mm512_mask_permutexvar_epi64(
        _mm512_permutex2var_epi64(L0, _mm512_setr_epi64(13, 0, 6, 14, 0, 7, 15, 0), L1),
        0x92, _mm512_setr_epi64(0, 5, 0, 0, 6, 0, 0, 7), L2);
    _mm512_storeu_si512(dst,      p0);
    _mm512_storeu_si512(dst + 8,  p1);
    _mm512_storeu_si512(dst + 16, p2);
}

template <unsigned D>
[[gnu::always_inline]] inline void store_u52_vec8_nm4(core::limb *dst, const V *T) noexcept {
    const V L0 = _mm512_or_si512(T[0], _mm512_slli_epi64(T[1], 52));
    const V L1 = _mm512_or_si512(_mm512_srli_epi64(T[1], 12), _mm512_slli_epi64(T[2], 40));
    const V L2 = _mm512_or_si512(_mm512_srli_epi64(T[2], 24), _mm512_slli_epi64(T[3], 28));
    V L3 = _mm512_srli_epi64(T[3], 36);
    if constexpr (D > 4) L3 = _mm512_or_si512(L3, _mm512_slli_epi64(T[4], 16));
    const V u0 = _mm512_unpacklo_epi64(L0, L1);
    const V u1 = _mm512_unpackhi_epi64(L0, L1);
    const V u2 = _mm512_unpacklo_epi64(L2, L3);
    const V u3 = _mm512_unpackhi_epi64(L2, L3);
    const V idx_02 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const V idx_46 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    const V b0 = _mm512_permutex2var_epi64(u0, idx_02, u2);
    const V b1 = _mm512_permutex2var_epi64(u1, idx_02, u3);
    const V b2 = _mm512_permutex2var_epi64(u0, idx_46, u2);
    const V b3 = _mm512_permutex2var_epi64(u1, idx_46, u3);
    _mm512_storeu_si512(dst,      _mm512_shuffle_i64x2(b0, b1, 0x44));
    _mm512_storeu_si512(dst + 8,  _mm512_shuffle_i64x2(b0, b1, 0xee));
    _mm512_storeu_si512(dst + 16, _mm512_shuffle_i64x2(b2, b3, 0x44));
    _mm512_storeu_si512(dst + 24, _mm512_shuffle_i64x2(b2, b3, 0xee));
}

// 24-instruction in-register AVX-512 8x8 uint64_t matrix transpose (self-inverse, zero permute tables!).
[[gnu::always_inline]] inline void transpose8x8_u64(V &r0, V &r1, V &r2, V &r3,
                                                    V &r4, V &r5, V &r6, V &r7) noexcept {
    const V a0 = _mm512_unpacklo_epi64(r0, r1), a1 = _mm512_unpackhi_epi64(r0, r1);
    const V a2 = _mm512_unpacklo_epi64(r2, r3), a3 = _mm512_unpackhi_epi64(r2, r3);
    const V a4 = _mm512_unpacklo_epi64(r4, r5), a5 = _mm512_unpackhi_epi64(r4, r5);
    const V a6 = _mm512_unpacklo_epi64(r6, r7), a7 = _mm512_unpackhi_epi64(r6, r7);
    const V b0 = _mm512_shuffle_i64x2(a0, a2, 0x88), b1 = _mm512_shuffle_i64x2(a0, a2, 0xdd);
    const V b2 = _mm512_shuffle_i64x2(a1, a3, 0x88), b3 = _mm512_shuffle_i64x2(a1, a3, 0xdd);
    const V b4 = _mm512_shuffle_i64x2(a4, a6, 0x88), b5 = _mm512_shuffle_i64x2(a4, a6, 0xdd);
    const V b6 = _mm512_shuffle_i64x2(a5, a7, 0x88), b7 = _mm512_shuffle_i64x2(a5, a7, 0xdd);
    r0 = _mm512_shuffle_i64x2(b0, b4, 0x88);
    r4 = _mm512_shuffle_i64x2(b0, b4, 0xdd);
    r2 = _mm512_shuffle_i64x2(b1, b5, 0x88);
    r6 = _mm512_shuffle_i64x2(b1, b5, 0xdd);
    r1 = _mm512_shuffle_i64x2(b2, b6, 0x88);
    r5 = _mm512_shuffle_i64x2(b2, b6, 0xdd);
    r3 = _mm512_shuffle_i64x2(b3, b7, 0x88);
    r7 = _mm512_shuffle_i64x2(b3, b7, 0xdd);
}

template <unsigned D>
[[gnu::always_inline]] inline void store_u52_vec8_nm8(core::limb *dst, const V *T) noexcept {
    static_assert(D == 9 || D == 10);
    V L0 = _mm512_or_si512(T[0], _mm512_slli_epi64(T[1], 52));
    V L1 = _mm512_or_si512(_mm512_srli_epi64(T[1], 12), _mm512_slli_epi64(T[2], 40));
    V L2 = _mm512_or_si512(_mm512_srli_epi64(T[2], 24), _mm512_slli_epi64(T[3], 28));
    V L3 = _mm512_or_si512(_mm512_srli_epi64(T[3], 36), _mm512_slli_epi64(T[4], 16));
    V L4 = _mm512_ternarylogic_epi64(_mm512_srli_epi64(T[4], 48), _mm512_slli_epi64(T[5], 4),
                                     _mm512_slli_epi64(T[6], 56), 0xFE);
    V L5 = _mm512_or_si512(_mm512_srli_epi64(T[6], 8), _mm512_slli_epi64(T[7], 44));
    V L6 = _mm512_or_si512(_mm512_srli_epi64(T[7], 20), _mm512_slli_epi64(T[8], 32));
    V L7 = _mm512_srli_epi64(T[8], 32);
    if constexpr (D > 9) L7 = _mm512_or_si512(L7, _mm512_slli_epi64(T[9], 20));
    transpose8x8_u64(L0, L1, L2, L3, L4, L5, L6, L7);
    _mm512_storeu_si512(dst,      L0);
    _mm512_storeu_si512(dst + 8,  L1);
    _mm512_storeu_si512(dst + 16, L2);
    _mm512_storeu_si512(dst + 24, L3);
    _mm512_storeu_si512(dst + 32, L4);
    _mm512_storeu_si512(dst + 40, L5);
    _mm512_storeu_si512(dst + 48, L6);
    _mm512_storeu_si512(dst + 56, L7);
}

// Vectorized 8x8-transposed AoS -> u52x8 loader for general nm >= 5 (zero scalar loop, ASan-safe on tails!).
[[gnu::noinline]] void load_u52_vec8_general(V (*A)[8], size_t v, size_t D, const core::limb *src, size_t nm,
                                             size_t lanes) noexcept {
    const V z = _mm512_setzero_si512();
    const V vM52 = vset(M52);
    if (nm == 8 && lanes == 8 && (D == 9 || D == 10)) {
        V L0 = _mm512_loadu_si512(src);
        V L1 = _mm512_loadu_si512(src + 8);
        V L2 = _mm512_loadu_si512(src + 16);
        V L3 = _mm512_loadu_si512(src + 24);
        V L4 = _mm512_loadu_si512(src + 32);
        V L5 = _mm512_loadu_si512(src + 40);
        V L6 = _mm512_loadu_si512(src + 48);
        V L7 = _mm512_loadu_si512(src + 56);
        transpose8x8_u64(L0, L1, L2, L3, L4, L5, L6, L7);
        A[0][v] = _mm512_and_si512(L0, vM52);
        A[1][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L0, 52), _mm512_slli_epi64(L1, 12)), vM52);
        A[2][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L1, 40), _mm512_slli_epi64(L2, 24)), vM52);
        A[3][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L2, 28), _mm512_slli_epi64(L3, 36)), vM52);
        A[4][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L3, 16), _mm512_slli_epi64(L4, 48)), vM52);
        A[5][v] = _mm512_and_si512(_mm512_srli_epi64(L4, 4), vM52);
        A[6][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L4, 56), _mm512_slli_epi64(L5, 8)), vM52);
        A[7][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L5, 44), _mm512_slli_epi64(L6, 20)), vM52);
        A[8][v] = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(L6, 32), _mm512_slli_epi64(L7, 32)), vM52);
        if (D == 10) A[9][v] = _mm512_srli_epi64(L7, 20);
        return;
    }
    alignas(64) V L[32];
    for (size_t k = 0; k < nm; k += 8) {
        const size_t cnt = sbn4::algo::min(size_t(8), nm - k);
        const __mmask8 km = (cnt == 8) ? __mmask8(0xFF) : __mmask8((1u << cnt) - 1u);
        V r[8];
        for (size_t l = 0; l < 8; ++l) {
            if (l < lanes) {
                r[l] = (cnt == 8) ? _mm512_loadu_si512(src + l * nm + k)
                                  : _mm512_maskz_loadu_epi64(km, src + l * nm + k);
            } else {
                r[l] = z;
            }
        }
        transpose8x8_u64(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        for (size_t j = 0; j < cnt; ++j) L[k + j] = r[j];
    }
    for (size_t t = 0; t < D; ++t) {
        const size_t bit = t * 52;
        const size_t w = bit >> 6;
        const unsigned sh = unsigned(bit & 63u);
        V val = (w < nm) ? _mm512_srl_epi64(L[w], _mm_cvtsi32_si128(int(sh))) : z;
        if (sh > 12 && w + 1 < nm) {
            val = _mm512_or_si512(val, _mm512_sll_epi64(L[w + 1], _mm_cvtsi32_si128(int(64u - sh))));
        }
        A[t][v] = _mm512_and_si512(val, vM52);
    }
}

// Vectorized 8x8-transposed u52x8 -> AoS storer for general D <= 32, nm <= 32 (zero scalar loop, ASan-safe!).
[[gnu::noinline]] void store_u52_vec8_general(core::limb *dst, size_t lanes, size_t nm,
                                              const uint64_t (*T_mem)[8], size_t D) noexcept {
    const V z = _mm512_setzero_si512();
    alignas(64) V L[32];
    for (size_t k = 0; k < nm; ++k) L[k] = z;
    for (size_t t = 0; t < D; ++t) {
        const V val = _mm512_load_si512(T_mem[t]);
        const size_t bit = t * 52;
        const size_t w = bit >> 6;
        const unsigned sh = unsigned(bit & 63u);
        if (w < nm) L[w] = _mm512_or_si512(L[w], _mm512_sll_epi64(val, _mm_cvtsi32_si128(int(sh))));
        if (sh > 12 && w + 1 < nm) {
            L[w + 1] = _mm512_or_si512(L[w + 1], _mm512_srl_epi64(val, _mm_cvtsi32_si128(int(64u - sh))));
        }
    }
    for (size_t k = 0; k < nm; k += 8) {
        const size_t cnt = sbn4::algo::min(size_t(8), nm - k);
        const __mmask8 km = (cnt == 8) ? __mmask8(0xFF) : __mmask8((1u << cnt) - 1u);
        V r[8];
        for (size_t j = 0; j < 8; ++j) r[j] = (j < cnt) ? L[k + j] : z;
        transpose8x8_u64(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        for (size_t l = 0; l < lanes; ++l) {
            if (cnt == 8) _mm512_storeu_si512(dst + l * nm + k, r[l]);
            else _mm512_mask_storeu_epi64(dst + l * nm + k, km, r[l]);
        }
    }
}

// ---- Delayed-reduction power-table 4-prime & 1-prime Multi-Mod tile kernels (0 ZMM spills!) ----
// Computes sum_{t=0}^{D-1} d_t * (2^(52*t) mod p_r) with a single final reduction per coefficient.
// Processes 2 vectors (16 coeffs) x 4 primes simultaneously -> 16 independent IFMA accumulators,
// 4x fewer L1 loads of planar digits A[t], and sequential 512-byte streaming stores per prime!

template <bool HiSplit>
[[gnu::always_inline]] inline V mmod_reduce_final(V lo, V hi, const gen::p48_prime_entry &ent) noexcept {
    const V vM52 = vset(M52);
    const V vp = vset(ent.p);
    const V vpn = vset((uint64_t(1) << 52) - ent.p);
    const V vr1 = vset(ent.r1);
    const V b1c = vset(ent.b52_c), b1r = vset(ent.b52_rec);
    const V lo52 = _mm512_and_si512(lo, vM52);
    const V hi_tot = _mm512_add_epi64(hi, _mm512_srli_epi64(lo, 52));
    const V f0 = foldz(lo52, vr1, vpn);   // < 2p
    if constexpr (HiSplit) {
        const V h_lo = _mm512_and_si512(hi_tot, vM52);
        const V h_top = _mm512_srli_epi64(hi_tot, 52);   // <= 1
        const V f1 = _mm512_madd52lo_epu64(b52(h_lo, b1c, b1r, vpn), h_top, vset(ent.b52_2_c));  // < 3p
        const V tot = _mm512_add_epi64(f0, f1);          // < 5p < 2^51 < 2^52
        return shp(foldz(tot, vr1, vpn), vp);
    } else {
        const V f1 = b52(hi_tot, b1c, b1r, vpn);         // < 2p
        const V tot = _mm512_add_epi64(f0, f1);          // < 4p
        const V vp2 = vset(ent.p * 2);
        const V r2 = _mm512_min_epu64(tot, _mm512_sub_epi64(tot, vp2));   // < 2p
        return shp(r2, vp);
    }
}

template <bool HiSplit>
[[gnu::noinline]] void crt_mmod_tile4(uint64_t *const *prime_bufs, uint32_t r0, size_t out_off, const V (*A)[8],
                                      size_t D, size_t n_vecs, __mmask8 last_mask, const uint64_t *w4) noexcept {
    const V z = _mm512_setzero_si512();
    uint64_t *dst0 = prime_bufs[r0 + 0] + out_off;
    uint64_t *dst1 = prime_bufs[r0 + 1] + out_off;
    uint64_t *dst2 = prime_bufs[r0 + 2] + out_off;
    uint64_t *dst3 = prime_bufs[r0 + 3] + out_off;
    const auto &e0 = gen::p48_bank[r0 + 0];
    const auto &e1 = gen::p48_bank[r0 + 1];
    const auto &e2 = gen::p48_bank[r0 + 2];
    const auto &e3 = gen::p48_bank[r0 + 3];

    size_t v = 0;
    for (; v + 2 <= n_vecs; v += 2) {
        const V a0_0 = A[0][v];
        const V a1_0 = A[0][v + 1];
        V lo0_0 = a0_0, lo0_1 = a0_0, lo0_2 = a0_0, lo0_3 = a0_0;
        V hi0_0 = z,    hi0_1 = z,    hi0_2 = z,    hi0_3 = z;
        V lo1_0 = a1_0, lo1_1 = a1_0, lo1_2 = a1_0, lo1_3 = a1_0;
        V hi1_0 = z,    hi1_1 = z,    hi1_2 = z,    hi1_3 = z;

        const uint64_t *wp = w4 + 4;   // skip t=0 (w[0] == 1)
        for (size_t t = 1; t < D; ++t, wp += 4) {
            const V a0 = A[t][v];
            const V a1 = A[t][v + 1];
            const V w0 = vset(wp[0]);
            lo0_0 = _mm512_madd52lo_epu64(lo0_0, a0, w0);
            hi0_0 = _mm512_madd52hi_epu64(hi0_0, a0, w0);
            lo1_0 = _mm512_madd52lo_epu64(lo1_0, a1, w0);
            hi1_0 = _mm512_madd52hi_epu64(hi1_0, a1, w0);

            const V w1 = vset(wp[1]);
            lo0_1 = _mm512_madd52lo_epu64(lo0_1, a0, w1);
            hi0_1 = _mm512_madd52hi_epu64(hi0_1, a0, w1);
            lo1_1 = _mm512_madd52lo_epu64(lo1_1, a1, w1);
            hi1_1 = _mm512_madd52hi_epu64(hi1_1, a1, w1);

            const V w2 = vset(wp[2]);
            lo0_2 = _mm512_madd52lo_epu64(lo0_2, a0, w2);
            hi0_2 = _mm512_madd52hi_epu64(hi0_2, a0, w2);
            lo1_2 = _mm512_madd52lo_epu64(lo1_2, a1, w2);
            hi1_2 = _mm512_madd52hi_epu64(hi1_2, a1, w2);

            const V w3 = vset(wp[3]);
            lo0_3 = _mm512_madd52lo_epu64(lo0_3, a0, w3);
            hi0_3 = _mm512_madd52hi_epu64(hi0_3, a0, w3);
            lo1_3 = _mm512_madd52lo_epu64(lo1_3, a1, w3);
            hi1_3 = _mm512_madd52hi_epu64(hi1_3, a1, w3);
        }

        const size_t off0 = v * 8;
        const size_t off1 = (v + 1) * 8;
        const bool full_v1 = (v + 2 < n_vecs || last_mask == 0xFF);
        auto reduce_pair = [&](V lo0, V hi0, V lo1, V hi1, uint64_t *dst, const gen::p48_prime_entry &ent) noexcept {
            const V vM52 = vset(M52);
            const V vp = vset(ent.p);
            const V vpn = vset((uint64_t(1) << 52) - ent.p);
            const V vr1 = vset(ent.r1);
            const V b1c = vset(ent.b52_c), b1r = vset(ent.b52_rec);
            auto red1 = [&](V lo, V hi) noexcept -> V {
                const V lo52 = _mm512_and_si512(lo, vM52);
                const V hi_tot = _mm512_add_epi64(hi, _mm512_srli_epi64(lo, 52));
                const V f0 = foldz(lo52, vr1, vpn);
                if constexpr (HiSplit) {
                    const V h_lo = _mm512_and_si512(hi_tot, vM52);
                    const V h_top = _mm512_srli_epi64(hi_tot, 52);
                    const V f1 = _mm512_madd52lo_epu64(b52(h_lo, b1c, b1r, vpn), h_top, vset(ent.b52_2_c));
                    return shp(foldz(_mm512_add_epi64(f0, f1), vr1, vpn), vp);
                } else {
                    const V tot = _mm512_add_epi64(f0, b52(hi_tot, b1c, b1r, vpn));
                    const V vp2 = vset(ent.p * 2);
                    return shp(_mm512_min_epu64(tot, _mm512_sub_epi64(tot, vp2)), vp);
                }
            };
            _mm512_storeu_si512(dst + off0, red1(lo0, hi0));
            const V r1 = red1(lo1, hi1);
            if (full_v1) _mm512_storeu_si512(dst + off1, r1);
            else _mm512_mask_storeu_epi64(dst + off1, last_mask, r1);
        };
        reduce_pair(lo0_0, hi0_0, lo1_0, hi1_0, dst0, e0);
        reduce_pair(lo0_1, hi0_1, lo1_1, hi1_1, dst1, e1);
        reduce_pair(lo0_2, hi0_2, lo1_2, hi1_2, dst2, e2);
        reduce_pair(lo0_3, hi0_3, lo1_3, hi1_3, dst3, e3);
    }
    if (v < n_vecs) {
        const V a0_0 = A[0][v];
        V lo0 = a0_0, lo1 = a0_0, lo2 = a0_0, lo3 = a0_0;
        V hi0 = z,    hi1 = z,    hi2 = z,    hi3 = z;
        const uint64_t *wp = w4 + 4;
        for (size_t t = 1; t < D; ++t, wp += 4) {
            const V a0 = A[t][v];
            const V w0 = vset(wp[0]); lo0 = _mm512_madd52lo_epu64(lo0, a0, w0); hi0 = _mm512_madd52hi_epu64(hi0, a0, w0);
            const V w1 = vset(wp[1]); lo1 = _mm512_madd52lo_epu64(lo1, a0, w1); hi1 = _mm512_madd52hi_epu64(hi1, a0, w1);
            const V w2 = vset(wp[2]); lo2 = _mm512_madd52lo_epu64(lo2, a0, w2); hi2 = _mm512_madd52hi_epu64(hi2, a0, w2);
            const V w3 = vset(wp[3]); lo3 = _mm512_madd52lo_epu64(lo3, a0, w3); hi3 = _mm512_madd52hi_epu64(hi3, a0, w3);
        }
        const size_t off = v * 8;
        const V r0v = mmod_reduce_final<HiSplit>(lo0, hi0, e0);
        const V r1v = mmod_reduce_final<HiSplit>(lo1, hi1, e1);
        const V r2v = mmod_reduce_final<HiSplit>(lo2, hi2, e2);
        const V r3v = mmod_reduce_final<HiSplit>(lo3, hi3, e3);
        if (last_mask == 0xFF) {
            _mm512_storeu_si512(dst0 + off, r0v);
            _mm512_storeu_si512(dst1 + off, r1v);
            _mm512_storeu_si512(dst2 + off, r2v);
            _mm512_storeu_si512(dst3 + off, r3v);
        } else {
            _mm512_mask_storeu_epi64(dst0 + off, last_mask, r0v);
            _mm512_mask_storeu_epi64(dst1 + off, last_mask, r1v);
            _mm512_mask_storeu_epi64(dst2 + off, last_mask, r2v);
            _mm512_mask_storeu_epi64(dst3 + off, last_mask, r3v);
        }
    }
}

template <bool HiSplit>
[[gnu::noinline]] void crt_mmod_tile1(uint64_t *dst, uint32_t r, const V (*A)[8], size_t D, size_t n_vecs,
                                      __mmask8 last_mask, const uint64_t *w4_col) noexcept {
    const V z = _mm512_setzero_si512();
    const auto &ent = gen::p48_bank[r];
    size_t v = 0;
    // 4-vector unroll (8 independent IFMA accumulators) completely hides Zen 5 4-cycle IFMA latency!
    for (; v + 4 <= n_vecs; v += 4) {
        V lo0 = A[0][v], lo1 = A[0][v + 1], lo2 = A[0][v + 2], lo3 = A[0][v + 3];
        V hi0 = z, hi1 = z, hi2 = z, hi3 = z;
        const uint64_t *wp = w4_col + 4;
        for (size_t t = 1; t < D; ++t, wp += 4) {
            const V w = vset(*wp);
            const V a0 = A[t][v], a1 = A[t][v + 1], a2 = A[t][v + 2], a3 = A[t][v + 3];
            lo0 = _mm512_madd52lo_epu64(lo0, a0, w); hi0 = _mm512_madd52hi_epu64(hi0, a0, w);
            lo1 = _mm512_madd52lo_epu64(lo1, a1, w); hi1 = _mm512_madd52hi_epu64(hi1, a1, w);
            lo2 = _mm512_madd52lo_epu64(lo2, a2, w); hi2 = _mm512_madd52hi_epu64(hi2, a2, w);
            lo3 = _mm512_madd52lo_epu64(lo3, a3, w); hi3 = _mm512_madd52hi_epu64(hi3, a3, w);
        }
        _mm512_storeu_si512(dst + (v + 0) * 8, mmod_reduce_final<HiSplit>(lo0, hi0, ent));
        _mm512_storeu_si512(dst + (v + 1) * 8, mmod_reduce_final<HiSplit>(lo1, hi1, ent));
        _mm512_storeu_si512(dst + (v + 2) * 8, mmod_reduce_final<HiSplit>(lo2, hi2, ent));
        const V r3 = mmod_reduce_final<HiSplit>(lo3, hi3, ent);
        if (v + 4 < n_vecs || last_mask == 0xFF) _mm512_storeu_si512(dst + (v + 3) * 8, r3);
        else _mm512_mask_storeu_epi64(dst + (v + 3) * 8, last_mask, r3);
    }
    for (; v + 2 <= n_vecs; v += 2) {
        V lo0 = A[0][v], lo1 = A[0][v + 1], hi0 = z, hi1 = z;
        const uint64_t *wp = w4_col + 4;
        for (size_t t = 1; t < D; ++t, wp += 4) {
            const V w = vset(*wp);
            const V a0 = A[t][v], a1 = A[t][v + 1];
            lo0 = _mm512_madd52lo_epu64(lo0, a0, w); hi0 = _mm512_madd52hi_epu64(hi0, a0, w);
            lo1 = _mm512_madd52lo_epu64(lo1, a1, w); hi1 = _mm512_madd52hi_epu64(hi1, a1, w);
        }
        _mm512_storeu_si512(dst + v * 8, mmod_reduce_final<HiSplit>(lo0, hi0, ent));
        const V r1 = mmod_reduce_final<HiSplit>(lo1, hi1, ent);
        if (v + 2 < n_vecs || last_mask == 0xFF) _mm512_storeu_si512(dst + (v + 1) * 8, r1);
        else _mm512_mask_storeu_epi64(dst + (v + 1) * 8, last_mask, r1);
    }
    if (v < n_vecs) {
        V lo = A[0][v], hi = z;
        const uint64_t *wp = w4_col + 4;
        for (size_t t = 1; t < D; ++t, wp += 4) {
            const V w = vset(*wp);
            const V a = A[t][v];
            lo = _mm512_madd52lo_epu64(lo, a, w);
            hi = _mm512_madd52hi_epu64(hi, a, w);
        }
        const V res = mmod_reduce_final<HiSplit>(lo, hi, ent);
        if (last_mask == 0xFF) _mm512_storeu_si512(dst + v * 8, res);
        else _mm512_mask_storeu_epi64(dst + v * 8, last_mask, res);
    }
}

// Zero-spill always-inline branchless conditional subtraction T -= M (if T >= M),
// reading M's 52-bit scalar digits directly via embedded AVX-512 {1to8} broadcast.
template <unsigned D>
[[gnu::always_inline]] inline void u52_csub_scalar(V (&T)[D], const uint64_t *m_u52, V vM52, V z) noexcept {
    V br = z;
    V da[D];
    #pragma clang loop unroll(full)
    for (unsigned j = 0; j + 1 < D; ++j) {
        const V d = _mm512_add_epi64(_mm512_sub_epi64(T[j], vset(m_u52[j])), br);
        da[j] = _mm512_and_si512(d, vM52);
        br = _mm512_srai_epi64(d, 52);
    }
    da[D - 1] = _mm512_add_epi64(_mm512_sub_epi64(T[D - 1], vset(m_u52[D - 1])), br);
    const __mmask8 neg = _mm512_cmplt_epi64_mask(da[D - 1], z);
    #pragma clang loop unroll(full)
    for (unsigned j = 0; j < D; ++j) T[j] = _mm512_mask_blend_epi64(neg, da[j], T[j]);
}

// ---- Single-digit 52-bit vectorized Montgomery Explicit-CRT (odd N, zero scalar divisions!) ----
// For D in 2..10: fuses m-prime GEMM + 1-digit REDC + branchless csub + vectorized nm=2..4 store
// inside a single outer i-loop (zero per-8-coeff call overhead, 0 ZMM spills!).
template <unsigned D>
[[gnu::noinline]] void crt_explicit_mont_small(core::limb *out_coeffs, size_t count, size_t nm,
                                               const uint64_t *const *prime_bufs, uint32_t m,
                                               const p48_crt_priv &priv) noexcept {
    static_assert(D >= 2 && D <= 10);
    const V z = _mm512_setzero_si512();
    const V vM52 = vset(M52);
    const V vn0inv = vset(priv.n0inv);
    const uint64_t *alpha = priv.alpha_u52;
    const uint64_t *mu_neg = priv.mu_neg_u52;
    const double *inv_p = priv.inv_p_d;
    const uint64_t *n_u52 = priv.n_u52;
    const uint64_t *n2_u52 = priv.n2_u52;
    const uint64_t *n4_u52 = priv.n4_u52;

    const bool need_csub4 = (m >= 48);
    const bool need_csub2 = (m >= 16);

    for (size_t i = 0; i < count; i += 8) {
        const size_t lanes = sbn4::algo::min(size_t(8), count - i);
        const bool full8 = (lanes == 8);
        const __mmask8 mask = __mmask8((1u << lanes) - 1u);

        V lo[D], hi[D];
        #pragma clang loop unroll(full)
        for (unsigned s = 0; s < D; ++s) {
            lo[s] = z;
            hi[s] = z;
        }
        __m512d q_pd = _mm512_set1_pd(0.25);

        for (uint32_t r = 0; r < m; ++r) {
            const V u = full8 ? _mm512_loadu_si512(prime_bufs[r] + i)
                              : _mm512_maskz_loadu_epi64(mask, prime_bufs[r] + i);
            q_pd = _mm512_fmadd_pd(_mm512_cvtepu64_pd(u), _mm512_set1_pd(inv_p[r]), q_pd);
            const uint64_t *ar = alpha + size_t(r) * D;
            #pragma clang loop unroll(full)
            for (unsigned s = 0; s < D; ++s) {
                const V a_rs = vset(ar[s]);
                lo[s] = _mm512_madd52lo_epu64(lo[s], u, a_rs);
                hi[s] = _mm512_madd52hi_epu64(hi[s], u, a_rs);
            }
        }

        const V vq = _mm512_cvttpd_epu64(q_pd);
        #pragma clang loop unroll(full)
        for (unsigned s = 0; s < D; ++s) {
            const V ms = vset(mu_neg[s]);
            lo[s] = _mm512_madd52lo_epu64(lo[s], vq, ms);
            hi[s] = _mm512_madd52hi_epu64(hi[s], vq, ms);
        }

        // Carry-propagate S' into D radix-2^52 digits S[0..D-1] + top carry (< 2^54).
        V S[D];
        V c = z;
        #pragma clang loop unroll(full)
        for (unsigned s = 0; s < D; ++s) {
            const V cur = _mm512_add_epi64(lo[s], c);
            S[s] = _mm512_and_si512(cur, vM52);
            c = _mm512_add_epi64(hi[s], _mm512_srli_epi64(cur, 52));
        }

        // 1-digit 52-bit Montgomery REDC: T = (S' + q0 * N) >> 52 < (1 + m/16) * N.
        const V q0 = _mm512_and_si512(_mm512_madd52lo_epu64(z, S[0], vn0inv), vM52);
        const V n0 = vset(n_u52[0]);
        const V t0 = _mm512_madd52lo_epu64(S[0], q0, n0);
        V rc = _mm512_madd52hi_epu64(_mm512_srli_epi64(t0, 52), q0, n0);
        V T[D];
        #pragma clang loop unroll(full)
        for (unsigned s = 1; s < D; ++s) {
            const V ns = vset(n_u52[s]);
            V v = _mm512_add_epi64(S[s], rc);
            v = _mm512_madd52lo_epu64(v, q0, ns);
            T[s - 1] = _mm512_and_si512(v, vM52);
            rc = _mm512_madd52hi_epu64(_mm512_srli_epi64(v, 52), q0, ns);
        }
        T[D - 1] = _mm512_add_epi64(c, rc);

        // Branchless conditional subtraction into exact [0, N) (0 ZMM spills, embedded {1to8} broadcasts!).
        if (need_csub4) u52_csub_scalar<D>(T, n4_u52, vM52, z);
        if (need_csub2) u52_csub_scalar<D>(T, n2_u52, vM52, z);
        u52_csub_scalar<D>(T, n_u52, vM52, z);

        // Vectorized direct store for nm in {2, 3, 4} (128b / 192b / 256b), unrolled unpack otherwise.
        if constexpr (D <= 3) {
            if (full8 && nm == 2) {
                store_u52_vec8_nm2<D>(out_coeffs + i * 2, T);
                continue;
            }
        }
        if constexpr (D == 3 || D == 4) {
            if (full8 && nm == 3) {
                store_u52_vec8_nm3<D>(out_coeffs + i * 3, T);
                continue;
            }
        }
        if constexpr (D == 4 || D == 5) {
            if (full8 && nm == 4) {
                store_u52_vec8_nm4<D>(out_coeffs + i * 4, T);
                continue;
            }
        }
        if constexpr (D == 9 || D == 10) {
            if (full8 && nm == 8) {
                store_u52_vec8_nm8<D>(out_coeffs + i * 8, T);
                continue;
            }
        }
        alignas(64) uint64_t tmp_d[D][8];
        #pragma clang loop unroll(full)
        for (unsigned j = 0; j < D; ++j) _mm512_store_si512(tmp_d[j], T[j]);
        store_u52_vec8_general(out_coeffs + i * nm, lanes, nm, tmp_d, D);
    }
}

// Vectorized 1-digit Montgomery REDC + branchless csub for general D in 11..32 (odd N, zero scalar divisions!).
[[gnu::noinline]] void crt_redc1_general(uint64_t (*out_d)[8], V top_carry, size_t D, uint32_t m,
                                         const p48_crt_priv &priv) noexcept {
    const V z = _mm512_setzero_si512();
    const V vM52 = vset(M52);
    const V vn0inv = vset(priv.n0inv);
    const uint64_t *n_u52 = priv.n_u52;

    const V s0 = _mm512_load_si512(out_d[0]);
    const V q0 = _mm512_and_si512(_mm512_madd52lo_epu64(z, s0, vn0inv), vM52);
    const V n0 = vset(n_u52[0]);
    const V t0 = _mm512_madd52lo_epu64(s0, q0, n0);
    V rc = _mm512_madd52hi_epu64(_mm512_srli_epi64(t0, 52), q0, n0);

    for (size_t j = 1; j < D; ++j) {
        const V nj = vset(n_u52[j]);
        V v = _mm512_add_epi64(_mm512_load_si512(out_d[j]), rc);
        v = _mm512_madd52lo_epu64(v, q0, nj);
        _mm512_store_si512(out_d[j - 1], _mm512_and_si512(v, vM52));
        rc = _mm512_madd52hi_epu64(_mm512_srli_epi64(v, 52), q0, nj);
    }
    _mm512_store_si512(out_d[D - 1], _mm512_add_epi64(top_carry, rc));

    auto csub_arr = [&](const uint64_t *m_u52) noexcept {
        alignas(64) uint64_t da_mem[32][8];
        V br = z;
        for (size_t j = 0; j + 1 < D; ++j) {
            const V d = _mm512_add_epi64(_mm512_sub_epi64(_mm512_load_si512(out_d[j]), vset(m_u52[j])), br);
            _mm512_store_si512(da_mem[j], _mm512_and_si512(d, vM52));
            br = _mm512_srai_epi64(d, 52);
        }
        const V d_hi = _mm512_add_epi64(_mm512_sub_epi64(_mm512_load_si512(out_d[D - 1]), vset(m_u52[D - 1])), br);
        const __mmask8 neg = _mm512_cmplt_epi64_mask(d_hi, z);
        for (size_t j = 0; j + 1 < D; ++j) {
            const V cur = _mm512_load_si512(out_d[j]);
            const V sub = _mm512_load_si512(da_mem[j]);
            _mm512_store_si512(out_d[j], _mm512_mask_blend_epi64(neg, sub, cur));
        }
        _mm512_store_si512(out_d[D - 1], _mm512_mask_blend_epi64(neg, d_hi, _mm512_load_si512(out_d[D - 1])));
    };

    if (m >= 48) csub_arr(priv.n4_u52);
    if (m >= 16) csub_arr(priv.n2_u52);
    csub_arr(priv.n_u52);
}

}  // namespace

size_t p48_crt_priv_bytes(uint32_t m, size_t max_D) noexcept {
    const size_t m4 = (size_t(m) + 3) & ~size_t(3);
    return take_bytes(sizeof(p48_crt_priv)) + take_bytes(size_t(m) * max_D * sizeof(uint64_t)) +
           take_bytes(max_D * sizeof(uint64_t)) + take_bytes(size_t(m) * sizeof(double)) +
           take_bytes(m4 * max_D * sizeof(uint64_t)) + 256;
}

void p48_crt_init(void *crt_priv_mem, const crt_common &common, frame &, frame &) noexcept {
    const size_t m = common.m;
    const mod_ring &ring = *common.ring;
    const size_t nm = ring.nm;
    const size_t D = ring.D;
    SBN4_REQUIRE(D <= 32, "p48_crt_init: D <= 32");
    const size_t cap = p48_crt_priv_bytes(common.m, 32);
    auto *priv = static_cast<p48_crt_priv *>(crt_priv_mem);
    frame cf(static_cast<uint8_t *>(crt_priv_mem) + sizeof(p48_crt_priv), cap - sizeof(p48_crt_priv));
    priv->common = &common;
    priv->D = D;
    priv->alpha_u52 = cf.take<uint64_t>(m * D);
    priv->mu_neg_u52 = cf.take<uint64_t>(D);
    priv->inv_p_d = cf.take<double>(m);
    const size_t m4 = (m + 3) & ~size_t(3);
    priv->pow52_4 = cf.take<uint64_t>(m4 * D);
    std::memset(priv->pow52_4, 0, m4 * D * sizeof(uint64_t));

    // Precompute 4-prime-grouped power table w[g][t][0..3] = 2^(52*t) mod p_r for delayed-reduction Multi-Mod.
    for (size_t r = 0; r < m; ++r) {
        const auto &ent = gen::p48_bank[r];
        priv->inv_p_d[r] = ent.inv_d;
        const size_t g = r >> 2, lane = r & 3;
        uint64_t w = 1;
        for (size_t t = 0; t < D; ++t) {
            priv->pow52_4[(g * D + t) * 4 + lane] = w;
            w = uint64_t((u128(w) * ent.b52_c) % ent.p);
        }
    }

    // Odd N with nm >= 2: pre-scale alpha & mu_neg by 2^52 mod N for 1-digit vectorized Montgomery Explicit-CRT!
    priv->use_mont_redc = (ring.odd && nm >= 2 && D <= 32);
    if (priv->use_mont_redc) {
        limbs_to_u52_1(priv->n_u52, D, ring.m, nm);
        uint64_t cy2 = 0, cy4 = 0;
        for (size_t j = 0; j + 1 < D; ++j) {
            const uint64_t v2 = (priv->n_u52[j] << 1) + cy2;
            priv->n2_u52[j] = v2 & M52;
            cy2 = v2 >> 52;
            const uint64_t v4 = (priv->n_u52[j] << 2) + cy4;
            priv->n4_u52[j] = v4 & M52;
            cy4 = v4 >> 52;
        }
        priv->n2_u52[D - 1] = (priv->n_u52[D - 1] << 1) + cy2;
        priv->n4_u52[D - 1] = (priv->n_u52[D - 1] << 2) + cy4;

        uint64_t inv = (3 * ring.m[0]) ^ 2;
        for (int it = 0; it < 4; ++it) inv *= 2 - ring.m[0] * inv;
        priv->n0inv = (0 - inv) & M52;

        auto mul_2p52_mod_n = [&](core::limb *dst, const core::limb *src) noexcept {
            core::limb tmp[33];
            tmp[0] = src[0] << 52;
            for (size_t k = 1; k < nm; ++k) tmp[k] = (src[k] << 52) | (src[k - 1] >> 12);
            tmp[nm] = src[nm - 1] >> 12;
            ring.reduce_n_plus_1(dst, tmp);
        };
        core::limb scaled[32];
        for (size_t r = 0; r < m; ++r) {
            mul_2p52_mod_n(scaled, common.alpha + r * nm);
            limbs_to_u52_1(priv->alpha_u52 + r * D, D, scaled, nm);
        }
        mul_2p52_mod_n(scaled, common.mu_neg);
        limbs_to_u52_1(priv->mu_neg_u52, D, scaled, nm);
    } else {
        for (size_t r = 0; r < m; ++r) limbs_to_u52_1(priv->alpha_u52 + r * D, D, common.alpha + r * nm, nm);
        limbs_to_u52_1(priv->mu_neg_u52, D, common.mu_neg, nm);
    }
}

void p48_multi_mod(const void *crt_priv_mem, const void *, uint64_t *const *prime_bufs, uint32_t m,
                   const core::limb *coeffs, size_t count, size_t nm, const exec &) noexcept {
    const auto &priv = *static_cast<const p48_crt_priv *>(crt_priv_mem);
    const size_t D = priv.D;
    const V vM48 = vset(M48);
    const V vM52 = vset(M52);

    // Fast streaming path for 64-bit moduli (nm == 1): zero scalar transpose, prime constants hoisted!
    if (nm == 1) {
        const size_t full8 = count & ~size_t(7);
        const __mmask8 tail_mask = __mmask8((1u << (count - full8)) - 1u);
        for (uint32_t r = 0; r < m; ++r) {
            const auto &ent = gen::p48_bank[r];
            const V vp = vset(ent.p);
            const V vpn = vset((uint64_t(1) << 52) - ent.p);
            const V vr1 = vset(ent.r1);
            const V vdelta = vset(ent.delta);
            const V b1c = vset(ent.b52_c), b1r = vset(ent.b52_rec);
            uint64_t *dst = prime_bufs[r];
            for (size_t i = 0; i < full8; i += 8) {
                const V v = _mm512_loadu_si512(coeffs + i);
                const V d0 = _mm512_and_si512(v, vM52);
                const V d1 = _mm512_srli_epi64(v, 52);
                const V f0 = _mm512_madd52lo_epu64(_mm512_and_si512(d0, vM48), _mm512_srli_epi64(d0, 48), vdelta);
                const V tot = _mm512_add_epi64(f0, b52(d1, b1c, b1r, vpn));
                _mm512_storeu_si512(dst + i, shp(foldz(tot, vr1, vpn), vp));
            }
            if (full8 < count) {
                const V v = _mm512_maskz_loadu_epi64(tail_mask, coeffs + full8);
                const V d0 = _mm512_and_si512(v, vM52);
                const V d1 = _mm512_srli_epi64(v, 52);
                const V f0 = _mm512_madd52lo_epu64(_mm512_and_si512(d0, vM48), _mm512_srli_epi64(d0, 48), vdelta);
                const V tot = _mm512_add_epi64(f0, b52(d1, b1c, b1r, vpn));
                _mm512_mask_storeu_epi64(dst + full8, tail_mask, shp(foldz(tot, vr1, vpn), vp));
            }
        }
        return;
    }

    // L1-resident 64-coefficient tiled power-table Multi-Mod:
    // Converts 64 coeffs -> planar A[D][8] once (vectorized for all nm >= 2!), then streams 4 primes at a time!
    alignas(64) V A[32][8];
    const bool hi_split = (D >= 16);

    for (size_t base = 0; base < count; base += 64) {
        const size_t tile_cnt = sbn4::algo::min(size_t(64), count - base);
        const size_t n_vecs = (tile_cnt + 7) >> 3;
        const size_t last_lanes = tile_cnt - (n_vecs - 1) * 8;
        const __mmask8 last_mask = __mmask8((1u << last_lanes) - 1u);

        for (size_t v = 0; v < n_vecs; ++v) {
            const size_t i = base + v * 8;
            const size_t lanes = (v + 1 < n_vecs) ? size_t(8) : last_lanes;
            if (lanes == 8 && nm == 2) {
                V dvec[3];
                load_u52_vec8_nm2(dvec, D, coeffs + i * 2);
                for (size_t t = 0; t < D; ++t) A[t][v] = dvec[t];
            } else if (lanes == 8 && nm == 3) {
                V dvec[4];
                load_u52_vec8_nm3(dvec, D, coeffs + i * 3);
                for (size_t t = 0; t < D; ++t) A[t][v] = dvec[t];
            } else if (lanes == 8 && nm == 4) {
                V dvec[5];
                load_u52_vec8_nm4(dvec, D, coeffs + i * 4);
                for (size_t t = 0; t < D; ++t) A[t][v] = dvec[t];
            } else {
                load_u52_vec8_general(A, v, D, coeffs + i * nm, nm, lanes);
            }
        }

        uint32_t r = 0;
        for (; r + 4 <= m; r += 4) {
            const uint64_t *w4 = priv.pow52_4 + (size_t(r >> 2) * D) * 4;
            if (hi_split) crt_mmod_tile4<true>(prime_bufs, r, base, A, D, n_vecs, last_mask, w4);
            else crt_mmod_tile4<false>(prime_bufs, r, base, A, D, n_vecs, last_mask, w4);
        }
        for (; r < m; ++r) {
            const uint64_t *w4_col = priv.pow52_4 + (size_t(r >> 2) * D) * 4 + (r & 3);
            if (hi_split) crt_mmod_tile1<true>(prime_bufs[r] + base, r, A, D, n_vecs, last_mask, w4_col);
            else crt_mmod_tile1<false>(prime_bufs[r] + base, r, A, D, n_vecs, last_mask, w4_col);
        }
    }
}

template <size_t T, bool DoQ, bool Full8>
[[gnu::noinline]] void crt_gemm_strip(uint64_t (*out_d)[8], V &carry, V &vq, const uint64_t *const *prime_bufs,
                                      uint32_t m, size_t i, __mmask8 mask, const uint64_t *alpha, size_t D, size_t t0,
                                      const uint64_t *mu_neg, const double *inv_p) noexcept {
    const V z = _mm512_setzero_si512();
    const V vM52 = vset(M52);
    V lo[T], hi[T];
    #pragma clang loop unroll(full)
    for (size_t s = 0; s < T; ++s) {
        lo[s] = z;
        hi[s] = z;
    }
    __m512d q_pd = _mm512_set1_pd(0.25);

    for (uint32_t r = 0; r < m; ++r) {
        const V u = Full8 ? _mm512_loadu_si512(prime_bufs[r] + i)
                          : _mm512_maskz_loadu_epi64(mask, prime_bufs[r] + i);
        if constexpr (DoQ) q_pd = _mm512_fmadd_pd(_mm512_cvtepu64_pd(u), _mm512_set1_pd(inv_p[r]), q_pd);
        const uint64_t *ar = alpha + size_t(r) * D + t0;
        #pragma clang loop unroll(full)
        for (size_t s = 0; s < T; ++s) {
            const V a_rs = vset(ar[s]);
            lo[s] = _mm512_madd52lo_epu64(lo[s], u, a_rs);
            hi[s] = _mm512_madd52hi_epu64(hi[s], u, a_rs);
        }
    }
    if constexpr (DoQ) vq = _mm512_cvttpd_epu64(q_pd);
    const V qv = vq;
    #pragma clang loop unroll(full)
    for (size_t s = 0; s < T; ++s) {
        const V ms = vset(mu_neg[t0 + s]);
        lo[s] = _mm512_madd52lo_epu64(lo[s], qv, ms);
        hi[s] = _mm512_madd52hi_epu64(hi[s], qv, ms);
    }

    V c = carry;
    #pragma clang loop unroll(full)
    for (size_t s = 0; s < T; ++s) {
        const V cur = _mm512_add_epi64(lo[s], c);
        _mm512_store_si512(out_d[t0 + s], _mm512_and_si512(cur, vM52));
        c = _mm512_add_epi64(hi[s], _mm512_srli_epi64(cur, 52));
    }
    carry = c;
}

template <bool DoQ, bool Full8>
inline void crt_gemm_dispatch_f(size_t cnt, uint64_t (*out_d)[8], V &carry, V &vq, const uint64_t *const *prime_bufs,
                                uint32_t m, size_t i, __mmask8 mask, const uint64_t *alpha, size_t D, size_t t0,
                                const uint64_t *mu_neg, const double *inv_p) noexcept {
    switch (cnt) {
    case 1:  crt_gemm_strip<1, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 2:  crt_gemm_strip<2, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 3:  crt_gemm_strip<3, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 4:  crt_gemm_strip<4, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 5:  crt_gemm_strip<5, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 6:  crt_gemm_strip<6, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 7:  crt_gemm_strip<7, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 8:  crt_gemm_strip<8, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 9:  crt_gemm_strip<9, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    case 10: crt_gemm_strip<10, DoQ, Full8>(out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p); break;
    default: SBN4_INVARIANT(false, "crt_gemm_dispatch: cnt in 1..10");
    }
}

template <bool DoQ>
inline void crt_gemm_dispatch(size_t cnt, uint64_t (*out_d)[8], V &carry, V &vq, const uint64_t *const *prime_bufs,
                              uint32_t m, size_t i, size_t lanes, __mmask8 mask, const uint64_t *alpha, size_t D,
                              size_t t0, const uint64_t *mu_neg, const double *inv_p) noexcept {
    if (lanes == 8)
        crt_gemm_dispatch_f<DoQ, true>(cnt, out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p);
    else
        crt_gemm_dispatch_f<DoQ, false>(cnt, out_d, carry, vq, prime_bufs, m, i, mask, alpha, D, t0, mu_neg, inv_p);
}

void p48_explicit_crt(const void *crt_priv_mem, const void *, core::limb *out_coeffs, size_t count, size_t nm,
                      const uint64_t *const *prime_bufs, uint32_t m, const exec &) noexcept {
    const auto &priv = *static_cast<const p48_crt_priv *>(crt_priv_mem);
    const mod_ring &ring = *priv.common->ring;
    const size_t D = priv.D;
    const uint64_t *alpha = priv.alpha_u52;
    const uint64_t *mu_neg = priv.mu_neg_u52;
    const double *inv_p = priv.inv_p_d;
    const V vM52 = vset(M52);
    const V z = _mm512_setzero_si512();

    // Fast register-resident inline path for 64-bit moduli (nm == 1, D <= 2): zero noinline call overhead!
    if (nm == 1) {
        alignas(64) uint64_t x0s[8], x1s[8];
        const V m0 = vset(mu_neg[0]);
        const V m1 = (D == 2) ? vset(mu_neg[1]) : z;
        for (size_t i = 0; i < count; i += 8) {
            const size_t lanes = sbn4::algo::min(size_t(8), count - i);
            const __mmask8 mask = __mmask8((1u << lanes) - 1u);
            V lo0 = z, hi0 = z, lo1 = z, hi1 = z;
            __m512d q_pd = _mm512_set1_pd(0.25);
            for (uint32_t r = 0; r < m; ++r) {
                const V u = (lanes == 8) ? _mm512_loadu_si512(prime_bufs[r] + i)
                                         : _mm512_maskz_loadu_epi64(mask, prime_bufs[r] + i);
                q_pd = _mm512_fmadd_pd(_mm512_cvtepu64_pd(u), _mm512_set1_pd(inv_p[r]), q_pd);
                const uint64_t *ar = alpha + size_t(r) * D;
                const V a0 = vset(ar[0]);
                lo0 = _mm512_madd52lo_epu64(lo0, u, a0);
                hi0 = _mm512_madd52hi_epu64(hi0, u, a0);
                if (D == 2) {
                    const V a1 = vset(ar[1]);
                    lo1 = _mm512_madd52lo_epu64(lo1, u, a1);
                    hi1 = _mm512_madd52hi_epu64(hi1, u, a1);
                }
            }
            const V vq = _mm512_cvttpd_epu64(q_pd);
            lo0 = _mm512_madd52lo_epu64(lo0, vq, m0);
            hi0 = _mm512_madd52hi_epu64(hi0, vq, m0);
            const V d0 = _mm512_and_si512(lo0, vM52);
            const V c1 = _mm512_add_epi64(hi0, _mm512_srli_epi64(lo0, 52));
            V vx0, vx1;
            if (D == 2) {
                lo1 = _mm512_madd52lo_epu64(lo1, vq, m1);
                hi1 = _mm512_madd52hi_epu64(hi1, vq, m1);
                const V t1 = _mm512_add_epi64(lo1, c1);
                const V d1 = _mm512_and_si512(t1, vM52);
                const V d2 = _mm512_add_epi64(hi1, _mm512_srli_epi64(t1, 52));
                vx0 = _mm512_or_si512(d0, _mm512_slli_epi64(d1, 52));
                vx1 = _mm512_or_si512(_mm512_srli_epi64(d1, 12), _mm512_slli_epi64(d2, 40));
            } else {
                vx0 = _mm512_or_si512(d0, _mm512_slli_epi64(c1, 52));
                vx1 = _mm512_srli_epi64(c1, 12);
            }
            _mm512_store_si512(x0s, vx0);
            _mm512_store_si512(x1s, vx1);
            for (size_t l = 0; l < lanes; ++l) {
                core::limb pair[2] = {x0s[l], x1s[l]};
                ring.reduce_n_plus_1(out_coeffs + i + l, pair);
            }
        }
        return;
    }

    // Fast path for ALL odd moduli with D in 2..10 (65..520 bits): fused GEMM + 1-digit REDC + vectorized store!
    if (priv.use_mont_redc && D <= 10) {
        switch (D) {
        case 2:  crt_explicit_mont_small<2>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 3:  crt_explicit_mont_small<3>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 4:  crt_explicit_mont_small<4>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 5:  crt_explicit_mont_small<5>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 6:  crt_explicit_mont_small<6>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 7:  crt_explicit_mont_small<7>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 8:  crt_explicit_mont_small<8>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 9:  crt_explicit_mont_small<9>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        case 10: crt_explicit_mont_small<10>(out_coeffs, count, nm, prime_bufs, m, priv); return;
        default: break;
        }
    }

    alignas(64) uint64_t out_d[34][8];   // D + 2 <= 34 digits
    uint64_t lane_d[34];
    core::limb lane_w[32];               // nm + 1 <= 32

    for (size_t i = 0; i < count; i += 8) {
        const size_t lanes = sbn4::algo::min(size_t(8), count - i);
        const __mmask8 mask = __mmask8((1u << lanes) - 1u);

        V carry = z;
        V vq = z;

        // 10-digit compile-time-unrolled GEMM strips (20 ZMM accumulators -> 0 ZMM spills in r-loop!).
        const size_t cnt0 = sbn4::algo::min(size_t(10), D);
        crt_gemm_dispatch<true>(cnt0, out_d, carry, vq, prime_bufs, m, i, lanes, mask, alpha, D, 0, mu_neg, inv_p);
        for (size_t t0 = 10; t0 < D; t0 += 10) {
            const size_t cnt = sbn4::algo::min(size_t(10), D - t0);
            crt_gemm_dispatch<false>(cnt, out_d, carry, vq, prime_bufs, m, i, lanes, mask, alpha, D, t0, mu_neg, inv_p);
        }

        if (priv.use_mont_redc) {
            // Vectorized 1-digit Montgomery REDC + branchless csub + 8x8 transpose store for D in 11..32!
            crt_redc1_general(out_d, carry, D, m, priv);
            store_u52_vec8_general(out_coeffs + i * nm, lanes, nm, out_d, D);
        } else {
            // Even-modulus fallback: unpack (nm + 1) limbs and run exact scalar reduce_n_plus_1.
            _mm512_store_si512(out_d[D], _mm512_and_si512(carry, vM52));
            _mm512_store_si512(out_d[D + 1], _mm512_srli_epi64(carry, 52));
            for (size_t l = 0; l < lanes; ++l) {
                for (size_t t = 0; t < D + 2; ++t) lane_d[t] = out_d[t][l];
                u52_to_limbs_1(lane_w, nm + 1, lane_d, D + 2);
                ring.reduce_n_plus_1(out_coeffs + (i + l) * nm, lane_w);
            }
        }
    }
}

const u52_planar_hooks k_p48_u52_hooks = {
    u52_mul_window_aos_dispatch,
    batch8_product_roots_dispatch,
};

}  // namespace sbn4::poly::avx512_detail
