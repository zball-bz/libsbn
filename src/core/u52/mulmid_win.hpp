// SPDX-License-Identifier: LGPL-3.0-or-later
// The middle product's band in registers (v4): the output window in accumulators across every row of the short side.
#pragma once
#include <cstdint>
#include <immintrin.h>
#include <utility>

namespace sbn4::core::u52 {

namespace win {

template <int N, class F> __attribute__((always_inline)) inline void unroll(F &&f) {
    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
        (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

// One column block of NV output vectors from vector c0: lo[v] lane l sums lo(a_i b[an-1-i+8(c0+v)+l]) over the rows
// i, hi[v] lane l the hi parts of the same products, which belong one output up. S row sets (S = 2: even and odd rows
// apart) keep at least 8 madd chains in flight for narrow blocks. hin: the hi vector below the block (zero at the
// band's bottom: the hi of the diagonal under it is not in the band); returns the block's top hi vector.
template <int NV, int S>
__attribute__((always_inline)) inline __m512i block(uint64_t *r, const uint64_t *a, int64_t an, const uint64_t *b,
                                                    int64_t c0, __m512i hin) {
    __m512i lo[S][NV], hi[S][NV];
    unroll<S>([&](auto s) { unroll<NV>([&](auto v) { lo[s][v] = hi[s][v] = _mm512_setzero_si512(); }); });
    const uint64_t *base = b + an - 1 + 8 * c0;   // row i reads base - i
    int64_t i = 0;
    for (; i + S <= an; i += S)
        unroll<S>([&](auto s) {
            const __m512i x = _mm512_set1_epi64(int64_t(a[i + s]));
            const uint64_t *p = base - (i + s);
            unroll<NV>([&](auto v) {
                const __m512i t = _mm512_loadu_si512(p + 8 * v);
                lo[s][v] = _mm512_madd52lo_epu64(lo[s][v], x, t);
                hi[s][v] = _mm512_madd52hi_epu64(hi[s][v], x, t);
            });
        });
    if constexpr (S == 2)
        if (i < an) {
            const __m512i x = _mm512_set1_epi64(int64_t(a[i]));
            const uint64_t *p = base - i;
            unroll<NV>([&](auto v) {
                const __m512i t = _mm512_loadu_si512(p + 8 * v);
                lo[0][v] = _mm512_madd52lo_epu64(lo[0][v], x, t);
                hi[0][v] = _mm512_madd52hi_epu64(hi[0][v], x, t);
            });
        }
    unroll<NV>([&](auto v) {
        if constexpr (S == 2) lo[0][v] = _mm512_add_epi64(lo[0][v], lo[1][v]), hi[0][v] = _mm512_add_epi64(hi[0][v], hi[1][v]);
        const __m512i below = v == 0 ? hin : hi[0][v - 1];
        _mm512_store_si512(r + 8 * (c0 + v), _mm512_add_epi64(lo[0][v], _mm512_alignr_epi64(hi[0][v], below, 7)));
    });
    return hi[0][NV - 1];
}

template <int NV>
__attribute__((always_inline)) inline __m512i block_any(uint64_t *r, const uint64_t *a, int64_t an, const uint64_t *b,
                                                        int64_t c0, __m512i hin) {
    return block<NV, (NV <= 3 ? 2 : 1)>(r, a, an, b, c0, hin);
}

}  // namespace win

// The band of mulmid_basecase(r, a, b, an, bn) (mulmid.hpp: rn = bn - an + 1 diagonals from an - 1, output digits
// r[0 .. rn], the last the top diagonal's hi) with the window in registers: every output vector, whole, in blocks of
// 8 vectors. Outputs above rn and the lo of diagonal bn in r[rn] are the caller's garbage: r has room to the next
// vector, b is read to b[bn + 7] (zero past bn) and must be readable from b[0]. a's digits are an <= 2^11 (the lanes
// stay below 2^64).
__attribute__((noinline)) static void mulmid_win(uint64_t *r, const uint64_t *a, int64_t an, const uint64_t *b,
                                                 int64_t bn) {
    const int64_t rn = bn - an + 1, nv = (rn + 1 + 7) / 8;
    __m512i h = _mm512_setzero_si512();
    int64_t c = 0;
    for (; c + 8 <= nv; c += 8) h = win::block_any<8>(r, a, an, b, c, h);
    switch (nv - c) {
    case 1: win::block_any<1>(r, a, an, b, c, h); break;
    case 2: win::block_any<2>(r, a, an, b, c, h); break;
    case 3: win::block_any<3>(r, a, an, b, c, h); break;
    case 4: win::block_any<4>(r, a, an, b, c, h); break;
    case 5: win::block_any<5>(r, a, an, b, c, h); break;
    case 6: win::block_any<6>(r, a, an, b, c, h); break;
    case 7: win::block_any<7>(r, a, an, b, c, h); break;
    default: break;
    }
}

}  // namespace sbn4::core::u52
