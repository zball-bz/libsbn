// SPDX-License-Identifier: LGPL-3.0-or-later
// The prime sieve's AVX-512 kernels (nt/backend.hpp lists what a backend provides; docs/design/layout.md 2.2): the
// presieve's AND of the pattern tables, the set bits' offsets (VBMI2 compress, widened), the byte popcount
// (VPOPCNTDQ).
#pragma once
#include "nt/gen/sieve_wheel.hpp"
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace sbn4::nt::kernel {

// The pattern tables' AND, 64 bytes at a time from each table's offset (every table holds its period plus 64 bytes,
// every period is above 64: one wrap per step), the tables K0 .. K1 - 1 (their offsets stay in registers).
template <unsigned K0, unsigned K1>
[[gnu::always_inline]] inline void presieve_pass(uint8_t *sieve, size_t blocks, const uint32_t *off0) noexcept {
    uint32_t off[K1 - K0];
    for (unsigned k = 0; k < K1 - K0; ++k) off[k] = off0[K0 + k];
    for (size_t b = 0; b < blocks; ++b) {
        __m512i v = K0 == 0 ? _mm512_set1_epi8(-1) : _mm512_load_si512(sieve + 64 * b);
#pragma clang loop unroll(full)
        for (unsigned k = 0; k < K1 - K0; ++k) {
            v = _mm512_and_si512(v, _mm512_loadu_si512(gen::presieve_table[K0 + k] + off[k]));
            const uint32_t next = off[k] + 64, period = gen::presieve_period[K0 + k];
            off[k] = next >= period ? next - period : next;
        }
        _mm512_store_si512(sieve + 64 * b, v);
    }
}

// The set bits' offsets compressed to the front (VBMI2), widened 16 (32-bit) or 8 (64-bit) at a time and added to the
// base; stores past the count land in out's slack.
struct bit_offsets {
    __m512i v;
    explicit bit_offsets(const uint8_t *offsets) noexcept : v(_mm512_loadu_si512(offsets)) {}
    template <class Base>   // base(): the base, evaluated after the compress (the scheduling of the original loop)
    [[gnu::always_inline]] unsigned put32(uint64_t x, Base base, uint32_t *out) const noexcept {
        const __m512i picked = _mm512_maskz_compress_epi8(x, v);
        const __m512i vb = _mm512_set1_epi32(int32_t(base()));
        const unsigned c = unsigned(__builtin_popcountll(x));
        alignas(64) uint8_t lane[64];
        _mm512_store_si512(lane, picked);
        for (unsigned k = 0; k < c; k += 16)
            _mm512_storeu_si512(out + k, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm_load_si128(
                                             reinterpret_cast<const __m128i *>(lane + k))), vb));
        return c;
    }
    [[gnu::always_inline]] unsigned put64(uint64_t x, uint64_t base, uint64_t *out) const noexcept {
        const __m512i picked = _mm512_maskz_compress_epi8(x, v);
        const unsigned c = unsigned(__builtin_popcountll(x));
        const __m512i vb = _mm512_set1_epi64(int64_t(base));
        alignas(64) uint8_t lane[64];
        _mm512_store_si512(lane, picked);
        for (unsigned k = 0; k < c; k += 8) {
            const __m512i w = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(lane + k)));
            _mm512_storeu_si512(out + k, _mm512_add_epi64(w, vb));
        }
        return c;
    }
};

// 64 bytes at a time (VPOPCNTDQ), the tail's bytes masked in.
[[gnu::always_inline]] inline uint64_t popcount_bytes(const uint8_t *sieve, uint64_t n) noexcept {
    __m512i acc = _mm512_setzero_si512();
    uint64_t i = 0;
    for (; i + 64 <= n; i += 64) acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_loadu_si512(sieve + i)));
    if (i < n) acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_maskz_loadu_epi8(~0ull >> (64 - (n - i)), sieve + i)));
    return uint64_t(_mm512_reduce_add_epi64(acc));
}

}  // namespace sbn4::nt::kernel
