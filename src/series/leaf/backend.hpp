// SPDX-License-Identifier: LGPL-3.0-or-later
// The leaf layer's kernels a target provides (docs/design/layout.md 2.2): the finite-difference tables' fills,
//   diff_fill1<W>(tab, cur, d): one table (one lane), eight steps into cur (portable: machine::addc);
//   diff_step8<W>(tab, cur, d): eight lanes, one step (avx512/diff.hpp);
// each W = 1 .. diff_max_limbs.
#pragma once
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

template <unsigned W>
void diff_fill1(limb *tab, limb *cur, unsigned d) noexcept {
    for (unsigned l = 0; l < 8; ++l) {
        for (unsigned j = 0; j < W; ++j) cur[8 * j + l] = tab[j];
        for (unsigned i = 0; i < d; ++i) {
            limb *r = tab + uint64_t(i) * W;
            const limb *s = r + W;
            unsigned char c = 0;
            [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
                ((c = machine::addc(c, r[J], s[J], r[J])), ...);
            }(std::make_integer_sequence<unsigned, W>{});
        }
    }
}

}  // namespace sbn4::series::engine

#if defined(__AVX512F__)
#include "series/leaf/avx512/diff.hpp"
#else
#error "series: no leaf kernel backend for this target (docs/design/layout.md 2.2)"
#endif
