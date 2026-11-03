// SPDX-License-Identifier: LGPL-3.0-or-later
// The route tables' key search on AVX-512 (plan/backend.hpp): eight keys in one compare.
#pragma once
#include <cstdint>
#include <immintrin.h>

namespace sbn4::plan::kernel {

[[gnu::always_inline]] inline unsigned count_below8(const uint64_t *keys, uint64_t k) noexcept {
    const __m512i v = _mm512_loadu_si512(keys);
    return unsigned(__builtin_popcount(_mm512_cmplt_epu64_mask(v, _mm512_set1_epi64(int64_t(k)))));
}

}  // namespace sbn4::plan::kernel
