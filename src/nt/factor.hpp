// SPDX-License-Identifier: LGPL-3.0-or-later
// Primality and factorization of words below 2^104 (docs/design/factor.md 2): S tier (stack only, no failure). The
// proof enum is shared with the general factorization library (factor/, later).
#pragma once
#include "nt/word.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::nt {

// how an answer is known
enum class proof : uint8_t {
    proven,                 // certain: every composite; primes below psi_13 by deterministic Miller-Rabin
    probable,               // prime by Baillie-PSW only (above psi_13)
    composite_unfactored,   // not decided: the general library's effort ran out, or n outside the word functions'
                            // domain (n >= 2^104)
};

inline constexpr u128 word_limit = u128(1) << 104;
// psi_13 = 3317044064679887385961981, the least strong pseudoprime to the first 13 prime bases (Sorenson and Webster)
inline constexpr u128 psi_13 = (u128(179817) << 64) | 5885577656943027709ull;

// n prime, for n < 2^104 (larger n: false, how composite_unfactored):
//   n < 2^64: nt::is_prime (likely_prime picks its order);
//   otherwise trial division to 53, Miller-Rabin to the first 16 primes in two interleaved 8-lane vectors (one
//   chain's latency; deterministic below psi_13), above psi_13 also the extra strong Lucas test (Baillie-PSW, how
//   probable).
bool is_prime_word(u128 n, proof *how = nullptr, bool likely_prime = false) noexcept;

// How is_prime_words finishes the words below 2^64 that pass base 2 (a switch for the probes): their other bases as
// (n, base) pairs in the lanes, or one scalar call each (the bases interleaved, nt::sprp_rest); automatic = pairs
// below 2^52 (one-digit lanes), scalar above (measured, bench/runs/2026-11-03_factor/prime_word.txt: pairs 0.39-0.58
// of is_prime_word on primes to 50 bits, scalar 0.73 at 64 bits where pairs are 1.00).
enum class words_rest : uint8_t { automatic, pairs, scalar };

// prime[i] = n[i] prime for i < count (how[i] as above, if how is not null), in blocks of 64: trial division, then
// base 2 for every candidate, eight lanes modulo different n to a vector, up to four vectors interleaved; then the
// words that pass: below 2^64 as rest says, above it one at a time as is_prime_word (16 bases in two vectors, the
// Lucas test above psi_13)
void is_prime_words(const u128 *n, size_t count, uint8_t *prime, proof *how = nullptr,
                    words_rest rest = words_rest::automatic) noexcept;

}  // namespace sbn4::nt
