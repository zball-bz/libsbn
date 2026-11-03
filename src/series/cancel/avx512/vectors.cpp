// SPDX-License-Identifier: LGPL-3.0-or-later
// The cancellation's vector kernels on AVX-512 (docs/design/layout.md 4.3): the tracked primes' exponent vectors
// (cancel_vec_bytes each) of a chain of leaves, of a merge (min(U_L, D_R), the sums), the test for a nonzero g, and g's
// factors expanded into limbs. A target provides these four entries of series/cancel/cancel.hpp: cancel_chain,
// cancel_merge, cancel_any, cancel_expand.
#include "series/cancel/cancel.hpp"
#include "common/check.hpp"
#include <cstring>
#include <immintrin.h>

namespace sbn4::series {

void cancel_chain(const cancel_plan &p, const uint8_t *eq, const uint8_t *er, uint32_t n, uint32_t skip, uint8_t *u,
                  uint8_t *d, uint8_t *g) noexcept {
    const size_t L = p.lanes;
    for (size_t b = 0; b < p.w16; b += 32) {   // the wide lanes: uint16
        const __m512i qc = _mm512_loadu_si512(p.qconst + b), rc = _mm512_loadu_si512(p.rconst + b);
        __m512i U = _mm512_setzero_si512(), D = U, G = U;
        for (uint32_t j = 0; j < n; ++j) {
            __m512i q = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(eq + j * L + b)));
            __m512i r = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(er + j * L + b)));
            if (j >= skip) q = _mm512_add_epi16(q, qc), r = _mm512_add_epi16(r, rc);   // (within 2 x 255)
            const __m512i c = _mm512_min_epu16(U, q);   // the first term: U = 0, no cancellation
            U = _mm512_adds_epu16(_mm512_sub_epi16(U, c), r);
            D = _mm512_sub_epi16(_mm512_adds_epu16(D, q), c);   // (D + q >= q >= c)
            G = _mm512_adds_epu16(G, c);
        }
        _mm512_store_si512(u + 2 * b, U), _mm512_store_si512(d + 2 * b, D), _mm512_store_si512(g + 2 * b, G);
    }
    const size_t o = 2 * size_t(p.w16);
    for (size_t b = 0; b < p.w8; b += 64) {   // the narrow lanes: uint8
        __m512i U = _mm512_setzero_si512(), D = U, G = U;
        for (uint32_t j = 0; j < n; ++j) {
            const __m512i q = _mm512_loadu_si512(eq + j * L + p.w16 + b), r = _mm512_loadu_si512(er + j * L + p.w16 + b);
            const __m512i c = _mm512_min_epu8(U, q);
            U = _mm512_adds_epu8(_mm512_sub_epi8(U, c), r);
            D = _mm512_sub_epi8(_mm512_adds_epu8(D, q), c);
            G = _mm512_adds_epu8(G, c);
        }
        _mm512_store_si512(u + o + b, U), _mm512_store_si512(d + o + b, D), _mm512_store_si512(g + o + b, G);
    }
}

bool cancel_merge(const cancel_plan &p, const uint8_t *ul, const uint8_t *dl, const uint8_t *ur, const uint8_t *dr,
                  uint8_t *u, uint8_t *d, uint8_t *g) noexcept {
    __mmask64 any = 0;
    const size_t o = 2 * size_t(p.w16);
    for (size_t b = 0; b < o; b += 64) {
        const __m512i UL = _mm512_load_si512(ul + b), DL = _mm512_load_si512(dl + b), UR = _mm512_load_si512(ur + b),
                      DR = _mm512_load_si512(dr + b);
        const __m512i c = _mm512_min_epu16(UL, DR);
        _mm512_store_si512(u + b, _mm512_adds_epu16(_mm512_sub_epi16(UL, c), UR));
        _mm512_store_si512(d + b, _mm512_sub_epi16(_mm512_adds_epu16(DL, DR), c));   // (DL + DR >= DR >= c)
        _mm512_store_si512(g + b, c);
        any |= _mm512_test_epi16_mask(c, c);
    }
    for (size_t b = o; b < p.vec_bytes; b += 64) {
        const __m512i UL = _mm512_load_si512(ul + b), DL = _mm512_load_si512(dl + b), UR = _mm512_load_si512(ur + b),
                      DR = _mm512_load_si512(dr + b);
        const __m512i c = _mm512_min_epu8(UL, DR);
        _mm512_store_si512(u + b, _mm512_adds_epu8(_mm512_sub_epi8(UL, c), UR));
        _mm512_store_si512(d + b, _mm512_sub_epi8(_mm512_adds_epu8(DL, DR), c));
        _mm512_store_si512(g + b, c);
        any |= _mm512_test_epi8_mask(c, c);
    }
    return any != 0;
}

bool cancel_any(const cancel_plan &p, const uint8_t *g) noexcept {
    __m512i o = _mm512_setzero_si512();
    for (size_t b = 0; b < p.vec_bytes; b += 64) o = _mm512_or_si512(o, _mm512_load_si512(g + b));
    return _mm512_test_epi8_mask(o, o) != 0;
}

namespace {
// cancel_expand's factors: full words in (the current factor's first one stored, the rest by mul_1), a new factor
// where it has cancel_chunk_limbs; out of line (a word in at most one a prime's powers, the scan's word in a register)
struct expansion {
    core::limb *f;   // the current factor
    uint64_t n;      // its limbs (0: none yet)
    unsigned k;      // the factors before it
    uint32_t *len;
    [[gnu::noinline]] void flush(core::limb w) noexcept {
        if (n >= cancel_chunk_limbs && k + 1 < cancel_max_chunks) len[k++] = uint32_t(n), f += n, n = 0;
        if (!n) {
            f[0] = w, n = 1;
        } else {
            const core::limb c = core::mul_1(f, f, n, w);
            if (c) f[n++] = c;
        }
    }
};
// w *= x, the full word out first where the product overflows
[[gnu::always_inline]] inline void expand_put(expansion &x, core::limb &w, core::limb v) noexcept {
    core::limb r;
    if (__builtin_mul_overflow(w, v, &r)) [[unlikely]] x.flush(w), r = v;
    w = r;
}
// prime^e as word_power^(e / word_exp) and a binary power of the rest (below word_power: no overflow)
[[gnu::always_inline]] inline void expand_power(expansion &x, core::limb &w, const cancel_plan &p, size_t l,
                                                uint32_t e) noexcept {
    if (e >= p.word_exp[l]) [[unlikely]]
        for (; e >= p.word_exp[l]; e -= p.word_exp[l]) expand_put(x, w, p.word_power[l]);
    if (!e) return;
    core::limb v = p.prime[l];
    if (e > 1) {
        core::limb y = v;
        v = 1;
        for (;;) {
            if (e & 1) v *= y;
            if (!(e >>= 1)) break;
            y *= y;
        }
    }
    expand_put(x, w, v);
}
}  // namespace

unsigned cancel_expand(core::limb *out, const cancel_plan &p, const uint8_t *g, uint32_t *len) noexcept {
    expansion x{out, 0, 0, len};
    core::limb w = 1;
    for (size_t b = 0; b < p.w16; b += 32) {
        const __m512i c = _mm512_load_si512(g + 2 * b);
        for (uint32_t m = _mm512_test_epi16_mask(c, c); m; m &= m - 1) {
            const size_t l = b + unsigned(__builtin_ctz(m));
            uint16_t e;
            std::memcpy(&e, g + 2 * l, 2);
            expand_power(x, w, p, l, e);
        }
    }
    const size_t o = 2 * size_t(p.w16);
    for (size_t b = 0; b < p.w8; b += 64) {
        const __m512i c = _mm512_load_si512(g + o + b);
        for (uint64_t m = _mm512_test_epi8_mask(c, c); m; m &= m - 1) {
            const size_t l = b + unsigned(__builtin_ctzll(m));
            expand_power(x, w, p, p.w16 + l, g[o + l]);
        }
    }
    if (w != 1 || !x.n) x.flush(w);
    len[x.k] = uint32_t(x.n);
    return x.k + 1;
}

}  // namespace sbn4::series
