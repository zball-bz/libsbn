// SPDX-License-Identifier: LGPL-3.0-or-later
// The finite-difference tables' eight-lane step on AVX-512 (leaf/backend.hpp): the carry of s = a + b + c is bit 63
// of (a & b) | ((a | b) & ~s) (ternlog 0xD4), the limb loop unrolled at compile time.
#pragma once
#include "series/engine/internal.hpp"
#include <immintrin.h>

namespace sbn4::series::engine {

template <unsigned W>
void diff_step8(limb *tab, limb *, unsigned d) noexcept {
    for (unsigned i = 0; i < d; ++i) {
        limb *r = tab + uint64_t(i) * (8 * W);
        const limb *s = r + 8 * W;
        [[maybe_unused]] __m512i c = _mm512_setzero_si512();
        [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
            ((void)[&] {
                constexpr unsigned j = J;
                const __m512i x = _mm512_load_si512(r + 8 * j), y = _mm512_load_si512(s + 8 * j);
                __m512i z = _mm512_add_epi64(x, y);
                if constexpr (j > 0) z = _mm512_add_epi64(z, c);
                if constexpr (j + 1 < W) c = _mm512_srli_epi64(_mm512_ternarylogic_epi64(x, y, z, 0xD4), 63);
                _mm512_store_si512(r + 8 * j, z);
            }(), ...);
        }(std::make_integer_sequence<unsigned, W>{});
    }
}

}  // namespace sbn4::series::engine
