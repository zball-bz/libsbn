// SPDX-License-Identifier: LGPL-3.0-or-later
// Trial division of a word by 8 primes at once (nt/backend.hpp lists the contract; docs/design/factor.md 3.3): for
// odd p with inv = p^-1 mod 2^64 and lim = floor((2^64 - 1) / p), p | x exactly when x inv mod 2^64 <= lim (Granlund
// and Montgomery); one vpmullq and one unsigned compare for the 8 primes of a group.
#pragma once
#include <cstdint>
#include <immintrin.h>

namespace sbn4::nt::kernel {

// bit l set when prime l of the group (inv[l], lim[l]; 64-byte aligned) divides x
[[gnu::always_inline]] inline uint8_t trial_mask8(uint64_t x, const uint64_t *inv, const uint64_t *lim) noexcept {
    const __m512i q = _mm512_mullo_epi64(_mm512_set1_epi64(int64_t(x)), _mm512_load_si512(inv));
    return _mm512_cmple_epu64_mask(q, _mm512_load_si512(lim));
}

}  // namespace sbn4::nt::kernel
