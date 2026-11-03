// SPDX-License-Identifier: LGPL-3.0-or-later
// Trial division of a word by 16 primes at once in 32-bit lanes (nt/backend.hpp lists the contract;
// docs/design/factor.md 3.3). Only divisibility is asked, so x enters as its residue's stand-in
//   s = sum_j d_j w_j,  d_j the 16-bit chunks of x, w_j = 2^(16 j) mod p (w_0 = 1),
// s = x mod p; with K chunks the sum stays below 2^16 (1 + (K - 1) p) < 2^32 for p <= (2^16 - 1) / (K - 1). Then p | s
// exactly when s inv mod 2^32 <= lim (inv = p^-1 mod 2^32, lim = floor((2^32 - 1) / p); Granlund and Montgomery). A
// word below 2^32 enters as itself (K = 1). Per group of 16 primes: K - 1 products and sums, one product, one compare.
#pragma once
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace sbn4::nt::kernel {

// the trial tables of nt/factor_word.cpp: per group of 16 primes the inverses and limits (64-byte aligned) and the
// weights of chunks 1 .. 6 (uint16, 32-byte aligned rows: w + (j - 1) * w_stride + 16 g)
struct trial_tables {
    const uint32_t *inv, *lim;
    const uint16_t *w;
    size_t w_stride;
};

// the first group g in [g0, g1) with a prime dividing x (x = d[0] for K = 1, else sum d[j] 2^(16 j), j < K), its
// lanes in *mask; g1 if there is none. Two groups a step, one branch for both.
template <unsigned K>
inline unsigned trial_scan16(const uint32_t *d, unsigned g0, unsigned g1, const trial_tables &t,
                             uint32_t *mask) noexcept {
    static_assert(K >= 1 && K <= 7);
    __m512i c[K];
    for (unsigned j = 0; j < K; ++j) c[j] = _mm512_set1_epi32(int32_t(d[j]));
    auto group = [&](unsigned g) -> uint32_t {
        __m512i s = c[0];
        for (unsigned j = 1; j < K; ++j) {
            const __m512i w = _mm512_cvtepu16_epi32(
                _mm256_load_si256(reinterpret_cast<const __m256i *>(t.w + (j - 1) * t.w_stride + 16 * size_t(g))));
            s = _mm512_add_epi32(s, _mm512_mullo_epi32(c[j], w));
        }
        const __m512i q = _mm512_mullo_epi32(s, _mm512_load_si512(t.inv + 16 * size_t(g)));
        return _mm512_cmple_epu32_mask(q, _mm512_load_si512(t.lim + 16 * size_t(g)));
    };
    unsigned g = g0;
    for (; g + 2 <= g1; g += 2) {
        const uint32_t a = group(g), b = group(g + 1);
        if (a | b) {
            if (a) return *mask = a, g;
            return *mask = b, g + 1;
        }
    }
    if (g < g1)
        if (const uint32_t a = group(g)) return *mask = a, g;
    return g1;
}

// the hit lanes of groups g0 .. g0 + c - 1 (c <= 4) at once, group g0 + i's in bits 16 i .. 16 i + 15: no branch per
// group (a word with few groups to take pays one mispredicted exit per hit in trial_scan16)
template <unsigned K>
inline uint64_t trial_masks16(const uint32_t *d, unsigned g0, unsigned c, const trial_tables &t) noexcept {
    static_assert(K >= 1 && K <= 7);
    __m512i v[K];
    for (unsigned j = 0; j < K; ++j) v[j] = _mm512_set1_epi32(int32_t(d[j]));
    uint64_t m = 0;
    for (unsigned i = 0; i < c; ++i) {
        const size_t g = g0 + i;
        __m512i s = v[0];
        for (unsigned j = 1; j < K; ++j) {
            const __m512i w = _mm512_cvtepu16_epi32(
                _mm256_load_si256(reinterpret_cast<const __m256i *>(t.w + (j - 1) * t.w_stride + 16 * g)));
            s = _mm512_add_epi32(s, _mm512_mullo_epi32(v[j], w));
        }
        const __m512i q = _mm512_mullo_epi32(s, _mm512_load_si512(t.inv + 16 * g));
        m |= uint64_t(_mm512_cmple_epu32_mask(q, _mm512_load_si512(t.lim + 16 * g))) << (16 * i);
    }
    return m;
}

}  // namespace sbn4::nt::kernel
