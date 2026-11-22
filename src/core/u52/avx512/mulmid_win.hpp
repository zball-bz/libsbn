// SPDX-License-Identifier: LGPL-3.0-or-later
// The middle product's band in registers (v4): the output window in accumulators across every row of the short side,
// the long side decoded straight into registers and the window's limbs taken from the band there (u52_emit_regs).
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

// Eight u52 digits from digit d0 (any integer: digits below 0 and above the number are zero) of the long side,
// straight into a register (dec_at): the 64 bytes from floor(6.5 d0) (long_side::window), each digit's 8-byte window
// by one of two byte permutes (d0 even or odd), the nibble shift and the 52-bit mask.
SB_ALIGN64 static const uint8_t dec_perm_odd[64] = {
     0,  1,  2,  3,  4,  5,  6,  7,
     7,  8,  9, 10, 11, 12, 13, 14,
    13, 14, 15, 16, 17, 18, 19, 20,
    20, 21, 22, 23, 24, 25, 26, 27,
    26, 27, 28, 29, 30, 31, 32, 33,
    33, 34, 35, 36, 37, 38, 39, 40,
    39, 40, 41, 42, 43, 44, 45, 46,
    46, 47, 48, 49, 50, 51, 52, 53,
};
// The long side's bytes {src, bytes} for windows of 64 from any byte bo (bytes outside zero) with no access outside the
// number (canon.hpp: a masked-off byte in a not-present page costs a ~500-cycle assist; the windows below the start and
// past the end; 2026-10-25 probe: one masked load per window took 109-208 ns a call against 25-74 with the long side at
// a page edge, and testing the pages per window cost 4 ns at n 12): windows inside by a whole load, the others by one
// byte permute of the first or the last 64 bytes, loaded once.
struct long_side {
    const uint8_t *src;
    int64_t bytes, t0;   // t0: the offset of `tail`
    __m512i head, tail;
    __attribute__((always_inline)) long_side(const uint64_t *p, int64_t b) : src(reinterpret_cast<const uint8_t *>(p)), bytes(b) {
        if (b >= 64) head = _mm512_loadu_si512(src), tail = _mm512_loadu_si512(src + b - 64), t0 = b - 64;
        else head = tail = u52_tail_loadu8(src, b), t0 = 0;
    }
    __attribute__((always_inline)) __m512i window(int64_t bo) const {
        if (bo >= 0 && bo + 64 <= bytes) return _mm512_loadu_si512(src + bo);
        if (bo >= bytes || bo + 64 <= 0) return _mm512_setzero_si512();
        const int64_t lo = bo < 0 ? -bo : 0, hi = bytes - bo < 64 ? bytes - bo : 64;   // live lanes [lo, hi)
        const __mmask64 m = (hi == 64 ? ~0ull : ~0ull >> (64 - hi)) & ~0ull << lo;
        const int64_t org = bo < 0 ? 0 : t0;
        const __m512i idx = _mm512_add_epi8(_mm512_load_si512(u52_byte_iota), _mm512_set1_epi8(char(bo - org)));
        return _mm512_maskz_permutexvar_epi8(m, idx, bo < 0 ? head : tail);
    }
};

__attribute__((always_inline)) inline __m512i dec_at(const long_side &ls, int64_t d0) {
    const __m512i w = ls.window((13 * d0) >> 1);
    const bool odd = d0 & 1;
    const __m512i perm = _mm512_load_si512(odd ? dec_perm_odd : u52_dec_perm);
    const __m512i sh = odd ? _mm512_setr_epi64(4, 0, 4, 0, 4, 0, 4, 0) : _mm512_setr_epi64(0, 4, 0, 4, 0, 4, 0, 4);
    return _mm512_and_si512(_mm512_srlv_epi64(_mm512_permutexvar_epi8(perm, w), sh), _mm512_set1_epi64((1ll << 52) - 1));
}

}  // namespace win

// The window path with the long side decoded straight into registers (v4 2026-10-25, bh session mulmid-s1119): its
// decode's stores reached the band's unaligned loads only through memory (about 10 ns at n 12: the kernel with both
// sides decoded beforehand 21.9 ns, decoding the short side as well 23.7, the long side 36.2). Rows in groups of 8:
// row i = 8u + t reads the long side's digits from base - i + 8v (base = na - 1 - G, output vector v) =
// valignq(W[v + 1], W[v], 7 - t) with W[k] the digits from base - 7 - 8u + 8k; each next group decodes one vector
// below and the others move up; the last group runs its rows only. a: the short side's na digits; the long side
// {lp, limbs}.
// The band of rn + 1 digits then goes to u52_emit_regs; n limbs from bit `bit` (in (92, 144]).
template <int NV>
__attribute__((noinline)) static void mulmid_win_dec(uint64_t *out, const uint64_t *a, int64_t na, const uint64_t *lp, uint64_t limbs,
                                                     int64_t rn, uint64_t n, uint64_t bit) {
    using win::unroll;
    const int64_t base = na - 1 - int64_t(mulmid_u52_guards);
    const win::long_side ls(lp, int64_t(8 * limbs));
    __m512i Wv[NV + 1];
    unroll<NV + 1>([&](auto k) { Wv[k] = win::dec_at(ls, base - 7 + 8 * k); });
    constexpr int S = NV <= 5 ? 2 : 1;   // row sets (accumulators 4 NV: 20 next to 6 window vectors at 5)
    __m512i lo[S][NV], hi[S][NV];
    unroll<S>([&](auto s) { unroll<NV>([&](auto v) { lo[s][v] = hi[s][v] = _mm512_setzero_si512(); }); });
    const uint64_t *ar = a;
    auto row = [&](auto t) __attribute__((always_inline)) {
        const __m512i x = _mm512_set1_epi64(int64_t(ar[t]));
        unroll<NV>([&](auto v) {
            const __m512i w = _mm512_alignr_epi64(Wv[v + 1], Wv[v], 7 - t);
            lo[t % S][v] = _mm512_madd52lo_epu64(lo[t % S][v], x, w);
            hi[t % S][v] = _mm512_madd52hi_epu64(hi[t % S][v], x, w);
        });
    };
    int64_t u = 0;
    for (; 8 * u + 8 <= na; ++u, ar += 8) {
        unroll<8>(row);
        unroll<NV>([&](auto k) { Wv[NV - k] = Wv[NV - 1 - k]; });
        Wv[0] = win::dec_at(ls, base - 15 - 8 * u);
    }
    switch (na - 8 * u) {   // the last group's rows only (from the top down)
    case 7: row(std::integral_constant<int, 6>{}); [[fallthrough]];
    case 6: row(std::integral_constant<int, 5>{}); [[fallthrough]];
    case 5: row(std::integral_constant<int, 4>{}); [[fallthrough]];
    case 4: row(std::integral_constant<int, 3>{}); [[fallthrough]];
    case 3: row(std::integral_constant<int, 2>{}); [[fallthrough]];
    case 2: row(std::integral_constant<int, 1>{}); [[fallthrough]];
    case 1: row(std::integral_constant<int, 0>{}); [[fallthrough]];
    default: break;
    }
    __m512i D[NV];
    unroll<NV>([&](auto v) {
        if constexpr (S == 2) lo[0][v] = _mm512_add_epi64(lo[0][v], lo[1][v]), hi[0][v] = _mm512_add_epi64(hi[0][v], hi[1][v]);
        __m512i below = _mm512_setzero_si512();
        if constexpr (v > 0) below = hi[0][v - 1];
        D[v] = _mm512_add_epi64(lo[0][v], _mm512_alignr_epi64(hi[0][v], below, 7));
    });
    u52_emit_regs<NV>(out, D, uint64_t(rn + 1), n, bit);
}

}  // namespace sbn4::core::u52
