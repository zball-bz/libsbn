// SPDX-License-Identifier: LGPL-3.0-or-later
// Hensel division, schoolbook (core/bdiv.hpp). Own code.
#include "core/bdiv.hpp"
#include <algorithm>
#include <immintrin.h>

namespace sbn4::core {

void bdiv_q_school(limb *q, limb *r, const limb *b, size_t bn, size_t h, limb dinv) noexcept {
    SBN4_REQUIRE(bn >= 1 && (b[0] & 1), "bdiv_q_school: odd divisor");
    for (size_t i = 0; i < h; ++i) {
        const limb qi = r[i] * dinv;   // r_i - qi b0 = 0 (mod B)
        const size_t n = std::min(bn, h - i);
        const limb c = submul_1(r + i, b, n, qi);
        if (i + n < h) (void)sub_1(r + i + n, h - i - n, c);
        q[i] = qi;
    }
}

namespace {

constexpr limb mask52 = (limb(1) << 52) - 1;

// Digit j (52 bits) of w[0 .. n), zero above.
inline limb digit52(const limb *w, size_t n, size_t j) noexcept {
    const size_t bit = 52 * j, k = bit >> 6, s = bit & 63;
    if (k >= n) return 0;
    limb d = w[k] >> s;
    if (s > 12 && k + 1 < n) d |= w[k + 1] << (64 - s);
    return d & mask52;
}

// 16 digits from 13 limbs (832 bits) and back: full chunks by constant shifts, a chunk at the end of the operand
// through a zero-padded copy (limbs from n on read as zero, written only below n).
inline void digits16_full(limb *d, const limb *t) noexcept {
#pragma clang loop unroll(full)
    for (size_t j = 0; j < 16; ++j) {
        const size_t bit = 52 * j, k = bit >> 6, s = bit & 63;
        limb x = t[k] >> s;
        if (s > 12) x |= t[k + 1] << (64 - s);
        d[j] = x & mask52;
    }
}
inline void digits16(limb *d, const limb *w, size_t n) noexcept {
    if (n >= 13) return digits16_full(d, w);
    limb t[13] = {};
    for (size_t k = 0; k < n; ++k) t[k] = w[k];
    digits16_full(d, t);
}
inline void limbs13_full(limb *w, const limb *d) noexcept {
    limb t[13] = {};
#pragma clang loop unroll(full)
    for (size_t j = 0; j < 16; ++j) {
        const size_t bit = 52 * j, k = bit >> 6, s = bit & 63;
        t[k] |= d[j] << s;
        if (s > 12) t[k + 1] |= d[j] >> (64 - s);
    }
#pragma clang loop unroll(full)
    for (size_t k = 0; k < 13; ++k) w[k] = t[k];
}
inline void limbs13(limb *w, size_t n, const limb *d) noexcept {
    if (n >= 13) return limbs13_full(w, d);
    limb t[13];
    limbs13_full(t, d);
    for (size_t k = 0; k < n; ++k) w[k] = t[k];
}

// The kernel at NV vectors (8 NV >= nd + 1: a row reaches positions i .. i + nd). a's digits enter in chunks of 16
// (13 limbs) ahead of the window, the quotient's digits leave in chunks of 16 behind it: a chunk is read before the
// output reaches it (the window is 8 NV digits ahead).
template <int NV>
void bdiv_u52_run(limb *q, size_t h, const limb *bd, size_t D, limb np) noexcept {
    // B_k lanes: b's digits (lanes 0, 1 of B_0: zero, their products are the scalar's); S_k lanes: b's digits one lane up
    // (the high halves land one position up; lanes 0, 1 of S_0 zero)
    __m512i B[NV], S[NV], A[NV];
    for (int k = 0; k < NV; ++k) {
        B[k] = _mm512_loadu_si512(bd + 8 * k);
        S[k] = _mm512_loadu_si512(bd + 8 * k - 1);
    }
    B[0] = _mm512_maskz_mov_epi64(0xfc, B[0]);
    S[0] = _mm512_maskz_mov_epi64(0xfc, S[0]);
    // the digits in: chunks of 16 (din holds the chunk of the next 8 to enter); the window's first 8 NV from chunks
    // 0 .. NV / 2
    alignas(64) limb din[16 * 4];
    const size_t chunks = (D + 15) / 16;
    for (size_t c = 0; c < size_t(NV + 2) / 2 && c < 4; ++c)
        digits16(din + 16 * c, q + 13 * c, c < chunks ? std::min<size_t>(13, h > 13 * c ? h - 13 * c : 0) : 0);
    for (int k = 0; k < NV; ++k) A[k] = _mm512_load_si512(din + 8 * k);
    const __m512i zero = _mm512_setzero_si512();
    size_t next = 8 * NV;   // the next digit to enter (a multiple of 8 when I is reloaded)
    __m512i I = _mm512_load_si512(din + (next & 63));
    const limb b0 = bd[0], b1 = bd[1];
    limb c = 0, sh = 0, m = 0;   // the carry into position i, row i - 1's share of position i, row i - 1's digit
    alignas(64) limb mout[16];
    for (size_t i = 0; i < D; ++i) {
        limb L;
        if (i == 0) {
            L = limb(_mm_cvtsi128_si64(_mm512_castsi512_si128(A[0])));
        } else {
            // frame i - 1: position i is lane 1 (rows up to i - 2); then row i - 1 and the shift to frame i
            L = limb(_mm_extract_epi64(_mm512_castsi512_si128(A[0]), 1));
            const __m512i mb = _mm512_set1_epi64(int64_t(m));
            for (int k = 0; k < NV; ++k) {
                A[k] = _mm512_madd52lo_epu64(A[k], mb, B[k]);
                A[k] = _mm512_madd52hi_epu64(A[k], mb, S[k]);
            }
            for (int k = 0; k + 1 < NV; ++k) A[k] = _mm512_alignr_epi64(A[k + 1], A[k], 1);
            A[NV - 1] = _mm512_alignr_epi64(I, A[NV - 1], 1);
            I = _mm512_alignr_epi64(zero, I, 1);
            if ((++next & 7) == 0) {
                if ((next & 15) == 0) {   // a new chunk: 16 digits from limbs 13 next / 16
                    const size_t c16 = next / 16, at = 13 * c16;
                    digits16(din + (next & 63), q + std::min(at, h), h > at ? std::min<size_t>(13, h - at) : 0);
                }
                I = _mm512_load_si512(din + (next & 63));
            }
        }
        const limb v = L + sh + c;
        m = (v * np) & mask52;
        c = (v >> 52) + ((v & mask52) != 0);   // v + lo(m b0) = 0 (mod 2^52)
        sh = ((m * b1) & mask52) + limb(((unsigned __int128)m * b0) >> 52);
        mout[i & 15] = ~m & mask52;   // q = -sum m 2^(52 i) = sum (2^52 - 1 - m) 2^(52 i) + 1 (mod 2^(52 D))
        if ((i & 15) == 15) {
            const size_t at = 13 * (i / 16);
            limbs13(q + at, h - at, mout);
        }
    }
    if (D & 15) {
        for (size_t j = D & 15; j < 16; ++j) mout[j] = 0;
        const size_t at = 13 * (D / 16);
        if (at < h) limbs13(q + at, h - at, mout);
    }
    (void)add_1(q, h, 1);
}

}  // namespace

void bdiv_q_u52(limb *q, size_t h, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(bn >= 1 && bn <= bdiv_u52_bn && (b[0] & 1) && h >= 1, "bdiv_q_u52: an odd divisor of at most 32 limbs");
    bn = std::min(bn, h);
    const size_t D = (64 * h + 51) / 52, nd = std::min((64 * bn + 51) / 52, D);
    alignas(64) limb buf[1 + 8 * 6 + 8] = {};   // buf[0] = 0 below digit 0 (S's lane shift), digits from buf[1]
    limb *bd = buf + 1;
    for (size_t j = 0; j < nd; ++j) bd[j] = digit52(b, bn, j);
    const limb np = (0 - binvert_limb(b[0])) & mask52;   // -b^-1 mod 2^52
    switch ((nd + 8) / 8) {
    case 1: return bdiv_u52_run<1>(q, h, bd, D, np);
    case 2: return bdiv_u52_run<2>(q, h, bd, D, np);
    case 3: return bdiv_u52_run<3>(q, h, bd, D, np);
    case 4: return bdiv_u52_run<4>(q, h, bd, D, np);
    case 5: return bdiv_u52_run<5>(q, h, bd, D, np);
    default: return bdiv_u52_run<6>(q, h, bd, D, np);
    }
}

}  // namespace sbn4::core
