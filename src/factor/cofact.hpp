// SPDX-License-Identifier: LGPL-3.0-or-later
// Fast zero-trial-division prime rejection & 8/16-lane AVX-512 IFMA batched 2LP/3LP cofactorization
// for SIQS and GNFS. Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "nt/word.hpp"
#include <cstdint>

namespace sbn4::factor {

inline constexpr uint32_t kCofactBatchMax = 64u;

// Fast single-base 64-bit Montgomery strong probable prime test (base 2) for odd n >= 3.
// Zero false negatives on composites; rejects primes in ~40 ns.
bool is_sprp2_u64(uint64_t n) noexcept;

// Fast single-base 128-bit Montgomery strong probable prime test (base 2) for odd n >= 3.
bool is_sprp2_u128(nt::u128 n) noexcept;

// Fast 8-lane AVX-512 IFMA ECM splitter (via nt::factor_word_with) for odd composite
// `n` in (lp1_bound, min(lp2_bound, 2^64 - 1)] having no prime factors <= fb_max.
// Returns true iff n = p1 * p2 with p1 <= p2 <= lp1_bound and both p1, p2 prime.
bool split_2lp_u64(uint64_t n, uint64_t fb_max, uint64_t lp1_bound, uint64_t &p1, uint64_t &p2) noexcept;

// Unified 2LP / 3LP cofactorizer for odd composite `n > lp1_bound` (up to 2^104 - 1).
// On success, writes `out_nlp` (2 or 3) sorted prime factors all <= lp1_bound into `out_lps[0..out_nlp)`.
bool cofact_composite(nt::u128 n, uint64_t fb_max, uint64_t lp1_bound, uint64_t lp2_bound, nt::u128 lp3_bound,
                      uint64_t out_lps[3], uint8_t &out_nlp) noexcept;

// Per-slot output from `cofact_batch`:
//   ok        : 1 iff all prime factors of cofs[i] are <= lp1_bound and at most `max_lps` exceed fb_max.
//   nlp       : count of large primes > fb_max (0..3), sorted ascending in `lps[0..nlp)`.
//   nfb       : count of rare missed FB-range primes <= fb_max (0..4) in `fb_primes[0..nfb)`.
struct cofact_slot_result {
    uint64_t lps[3];
    uint32_t fb_primes[4];
    uint8_t nlp;
    uint8_t nfb;
    uint8_t ok;
    uint8_t pad;
};

// High-throughput batched 2LP/3LP cofactorizer.
// Splits all `count` odd composite cofactors simultaneously via 8/16-lane AVX-512 IFMA ECM
// (`nt::factor_words_with` with minimal trial division, zero heap allocation).
void cofact_batch(const nt::u128 *cofs, uint32_t count, uint64_t fb_max, uint64_t lp1_bound, uint8_t max_lps,
                  cofact_slot_result *out) noexcept;

}  // namespace sbn4::factor
