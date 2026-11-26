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
//   2^35 <= n < 2^52 with likely_prime: trial division to 53, then Miller-Rabin to the whole deterministic base set
//     (at most 8 bases) in the lanes of one vector, one pass;
//   n < 2^64: nt::is_prime (likely_prime picks its order);
//   otherwise trial division to 53, below psi_13 Miller-Rabin to the first 16 primes in two interleaved 8-lane vectors
//   (deterministic below psi_13); at or above psi_13 with likely_prime = true, first check squares / Jacobi(P^2-4, n)
//   then run 8 bases {2..19} and the extra strong Lucas test interleaved in one pass (Baillie-PSW, how probable), or
//   with likely_prime = false run 8 bases first then Lucas on survivors.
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

// One prime of a factorization: p^e, how p is known to be prime
struct word_factor {
    u128 p;
    uint32_t e;
    proof how;
};
// distinct primes of n < 2^104: at most 22 (the first 23 primes multiply to more)
inline constexpr unsigned word_factor_max = 22;

// The factorization of n (1 <= n < 2^104) into out[0 .. returned), ascending primes with exponents; n = 1: none;
// n = 0: none; n >= 2^104: one entry {n, 1, composite_unfactored}. Trial division to 16381 (sqrt(n) below 2^32), then
// is_prime_word, perfect powers, and ECM (8 curves to a vector, Suyama's parametrization, stage 1 by PRAC chains,
// stage 2 BSGS with D = 60 projective or D = 210 batch-affine above B2 = 2500); a part ECM leaves after its effort
// enters as composite_unfactored (not expected below 2^104).
unsigned factor_word(u128 n, word_factor *out) noexcept;

// Batched factorization for n[0 .. count): word i's entries at out[word_factor_max i ..), count in counts[i], using
// batched trial division, batched is_prime_words, and multi-n 8/16-lane ECM with tail-folding and zero heap allocation.
void factor_words(const u128 *n, size_t count, word_factor *out, unsigned *counts) noexcept;

}  // namespace sbn4::nt
