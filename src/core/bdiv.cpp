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

// The kernel at NV vectors (8 NV >= nd + 1: a row reaches positions i .. i + nd), one chain per dividend. a's digits
// enter in chunks of 16 (13 limbs) ahead of the window, the quotient's digits leave in chunks of 16 behind it: a chunk is
// read before the output reaches it (the window is 8 NV digits ahead). Chains of one divisor run interleaved
// (u52_stretch; 2026-11-03 bench/runs/2026-11-03_series pdiv.cpp: three chains 0.80-0.87 of three one after another,
// so the scalar chain is not the only bound: about 16-20 cycles a limb a chain either way).
template <int NV>
struct u52_chain {
    __m512i A[NV], I;
    limb *q;
    size_t h, D, next;
    limb c, sh, m;   // the carry into position i, row i - 1's share of position i, row i - 1's digit
    alignas(64) limb din[16 * 4];
    alignas(64) limb mout[16];
};

template <int NV>
inline void u52_start(u52_chain<NV> &s, limb *q, size_t h) noexcept {
    s.q = q, s.h = h, s.D = (64 * h + 51) / 52;
    // the digits in: chunks of 16 (din holds the chunk of the next 8 to enter); the window's first 8 NV from chunks
    // 0 .. NV / 2
    const size_t chunks = (s.D + 15) / 16;
    for (size_t c = 0; c < size_t(NV + 2) / 2 && c < 4; ++c)
        digits16(s.din + 16 * c, q + 13 * c, c < chunks ? std::min<size_t>(13, h > 13 * c ? h - 13 * c : 0) : 0);
    for (int k = 0; k < NV; ++k) s.A[k] = _mm512_load_si512(s.din + 8 * k);
    s.next = 8 * NV;   // the next digit to enter (a multiple of 8 when I is reloaded)
    s.I = _mm512_load_si512(s.din + (s.next & 63));
    s.c = s.sh = s.m = 0;
}

// B_k lanes: b's digits (lanes 0, 1 of B_0: zero, their products are the scalar's); S_k lanes: b's digits one lane up
// (the high halves land one position up; lanes 0, 1 of S_0 zero)
template <int NV>
struct u52_divisor {
    __m512i B[NV], S[NV];
    limb b0, b1, np;
};

// One digit of a chain whose state (the window, the next 8 digits, the scalars) is the caller's registers.
template <int NV>
[[gnu::always_inline]] inline void u52_step(u52_chain<NV> &s, __m512i (&A)[NV], __m512i &I, size_t &next, limb &c,
                                            limb &sh, limb &m, size_t i, const u52_divisor<NV> &d) noexcept {
    limb L;
    if (i == 0) {
        L = limb(_mm_cvtsi128_si64(_mm512_castsi512_si128(A[0])));
    } else {
        // frame i - 1: position i is lane 1 (rows up to i - 2); then row i - 1 and the shift to frame i
        L = limb(_mm_extract_epi64(_mm512_castsi512_si128(A[0]), 1));
        const __m512i mb = _mm512_set1_epi64(int64_t(m));
        for (int k = 0; k < NV; ++k) {
            A[k] = _mm512_madd52lo_epu64(A[k], mb, d.B[k]);
            A[k] = _mm512_madd52hi_epu64(A[k], mb, d.S[k]);
        }
        for (int k = 0; k + 1 < NV; ++k) A[k] = _mm512_alignr_epi64(A[k + 1], A[k], 1);
        A[NV - 1] = _mm512_alignr_epi64(I, A[NV - 1], 1);
        I = _mm512_alignr_epi64(_mm512_setzero_si512(), I, 1);
        if ((++next & 7) == 0) {
            if ((next & 15) == 0) {   // a new chunk: 16 digits from limbs 13 next / 16
                const size_t c16 = next / 16, at = 13 * c16;
                digits16(s.din + (next & 63), s.q + std::min(at, s.h), s.h > at ? std::min<size_t>(13, s.h - at) : 0);
            }
            I = _mm512_load_si512(s.din + (next & 63));
        }
    }
    const limb v = L + sh + c;
    m = (v * d.np) & mask52;
    c = (v >> 52) + ((v & mask52) != 0);   // v + lo(m b0) = 0 (mod 2^52)
    sh = ((m * d.b1) & mask52) + limb(((unsigned __int128)m * d.b0) >> 52);
    s.mout[i & 15] = ~m & mask52;   // q = -sum m 2^(52 i) = sum (2^52 - 1 - m) 2^(52 i) + 1 (mod 2^(52 D))
    if ((i & 15) == 15) {
        const size_t at = 13 * (i / 16);
        limbs13(s.q + at, s.h - at, s.mout);
    }
}

template <int NV>
inline void u52_finish(u52_chain<NV> &s) noexcept {
    if (s.D & 15) {
        for (size_t j = s.D & 15; j < 16; ++j) s.mout[j] = 0;
        const size_t at = 13 * (s.D / 16);
        if (at < s.h) limbs13(s.q + at, s.h - at, s.mout);
    }
    (void)add_1(s.q, s.h, 1);
}

// Digits [i, e) of the K chains s[0 .. K), their states in locals (registers) for the stretch.
template <int NV, int K>
void u52_stretch(u52_chain<NV> *s, size_t i, size_t e, const u52_divisor<NV> &d) noexcept {
    __m512i A[K][NV], I[K];
    size_t next[K];
    limb c[K], sh[K], m[K];
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < NV; ++j) A[k][j] = s[k].A[j];
        I[k] = s[k].I, next[k] = s[k].next, c[k] = s[k].c, sh[k] = s[k].sh, m[k] = s[k].m;
    }
    for (; i < e; ++i)
#pragma clang loop unroll(full)
        for (int k = 0; k < K; ++k) u52_step(s[k], A[k], I[k], next[k], c[k], sh[k], m[k], i, d);
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < NV; ++j) s[k].A[j] = A[k][j];
        s[k].I = I[k], s[k].next = next[k], s[k].c = c[k], s[k].sh = sh[k], s[k].m = m[k];
    }
}

template <int NV>
void bdiv_u52_run(limb *const *q, const size_t *h, unsigned k, const limb *bd) noexcept {
    u52_divisor<NV> d;
    for (int j = 0; j < NV; ++j) {
        d.B[j] = _mm512_loadu_si512(bd + 8 * j);
        d.S[j] = _mm512_loadu_si512(bd + 8 * j - 1);
    }
    d.B[0] = _mm512_maskz_mov_epi64(0xfc, d.B[0]);
    d.S[0] = _mm512_maskz_mov_epi64(0xfc, d.S[0]);
    d.b0 = bd[0], d.b1 = bd[1], d.np = (0 - binvert_limb(bd[0])) & mask52;   // -b^-1 mod 2^52
    unsigned o[3] = {0, 1, 2};   // by increasing length
    std::sort(o, o + k, [&](unsigned x, unsigned y) { return h[x] < h[y]; });
    u52_chain<NV> s[3];
    for (unsigned j = 0; j < k; ++j) u52_start(s[j], q[o[j]], h[o[j]]);
    // all k to the shortest's end, then one fewer (three at most where the windows fit the registers: 3 NV + 2 NV
    // + 3 <= 32 vectors)
    size_t i = 0;
    unsigned j = 0;
    if (k == 3 && NV > 4) {   // the longest alone, then the other two
        u52_stretch<NV, 1>(s + 2, 0, s[2].D, d);
        u52_finish(s[2]);
        k = 2;
    }
    if (k == 3) {
        u52_stretch<NV, 3>(s, 0, s[0].D, d);
        u52_finish(s[0]);
        i = s[0].D, j = 1;
    }
    for (; k - j >= 2; ++j) {
        u52_stretch<NV, 2>(s + j, i, s[j].D, d);
        u52_finish(s[j]);
        i = s[j].D;
    }
    if (j < k) {
        u52_stretch<NV, 1>(s + j, i, s[j].D, d);
        u52_finish(s[j]);
    }
}

}  // namespace

void bdiv_q_u52_many(limb *const *q, const size_t *h, unsigned k, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(k >= 1 && k <= 3 && bn >= 1 && bn <= bdiv_u52_bn && (b[0] & 1), "bdiv_q_u52: an odd divisor of at most 32 "
                 "limbs, one to three dividends");
    size_t hm = 0;
    for (unsigned j = 0; j < k; ++j) {
        SBN4_REQUIRE(h[j] >= 1, "bdiv_q_u52: a dividend of a limb at least");
        hm = std::max(hm, h[j]);
    }
    bn = std::min(bn, hm);   // (limbs from a chain's h on reach only digits it drops)
    const size_t nd = std::min((64 * bn + 51) / 52, (64 * hm + 51) / 52);
    alignas(64) limb buf[1 + 8 * 6 + 8] = {};   // buf[0] = 0 below digit 0 (S's lane shift), digits from buf[1]
    limb *bd = buf + 1;
    for (size_t j = 0; j < nd; ++j) bd[j] = digit52(b, bn, j);
    switch ((nd + 8) / 8) {
    case 1: return bdiv_u52_run<1>(q, h, k, bd);
    case 2: return bdiv_u52_run<2>(q, h, k, bd);
    case 3: return bdiv_u52_run<3>(q, h, k, bd);
    case 4: return bdiv_u52_run<4>(q, h, k, bd);
    case 5: return bdiv_u52_run<5>(q, h, k, bd);
    default: return bdiv_u52_run<6>(q, h, k, bd);
    }
}

void bdiv_q_u52(limb *q, size_t h, const limb *b, size_t bn) noexcept {
    SBN4_REQUIRE(h >= 1, "bdiv_q_u52: a dividend of a limb at least");
    bdiv_q_u52_many(&q, &h, 1, b, bn);
}

}  // namespace sbn4::core
