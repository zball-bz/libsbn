// SPDX-License-Identifier: LGPL-3.0-or-later
// The factorization's switches (docs/design/factor.md 4: switches and probes): the plans factor_word runs by default
// and the entry that runs others, for the probes (bench/runs/2026-11-03_factor) and the gates.
#pragma once
#include "nt/factor.hpp"
#include <cstdint>

namespace sbn4::nt {

// ECM stage 1: Montgomery's PRAC chain per prime (nt/gen/ecm_tables.hpp), or a ladder per prime
enum class ecm_stage1 : uint8_t { prac, ladder };
// ECM stage 2's products:
//   branch: projective cross-product X_G Z_b - X_b Z_G with D = 60, branch per baby;
//   pairs: projective cross-product with D = 60, mask-driven running products;
//   pairs210: projective cross-product with D = 210 (24 babies, zero inversions);
//   affine60: batch-normalized baby and giant affine x-coordinates (x_G - x_b) with D = 60 and 4-way accumulators;
//   affine210: same with D = 210 (24 babies);
//   affine_auto: pairs (D = 60 projective) below stage2_d210_b2, affine210 (or pairs210 in multi-n batch) from
//     stage2_d210_b2 upward.
enum class ecm_stage2 : uint8_t { branch, pairs, pairs210, affine60, affine210, affine_auto };

// ECM's bounds by the bit length of the part being split (1 .. ecm_bits_max): stage 1 multiplies by the largest power
// of every prime up to b1[bits] (b1 <= 5000), stage 2 covers the primes in (b1, b2_ratio b1] (D = 60 up to 180000,
// D = 210 up to 252000)
inline constexpr unsigned ecm_bits_max = 104;

struct factor_plans {
    uint8_t rho_bits;                 // Pollard-Brent rho for parts of up to this many bits (if it finds nothing: ECM)
    uint8_t rho_lanes_bits;           // then rho on 8 lanes (8 sequences) for parts of up to this many bits (<= 50)
    uint8_t vectors;                  // ECM curves a round, in 8-lane vectors (1 .. 4)
    ecm_stage1 stage1;
    ecm_stage2 stage2;
    uint8_t ramp_min, ramp_start, ramp_step;   // round r takes the B1 of min(bits, ramp_start + step r) bits (B1
    uint8_t ramp_step_small;                   // rising from small factors' to balanced ones), step = ramp_step for
                                               // parts of at least ramp_min bits, ramp_step_small for parts of at
    uint8_t ramp_small_max;                    // most ramp_small_max bits (0: none), else none; the small ramp
    uint8_t ramp_start_small;                  // starts at ramp_start_small bits
    bool first_likely;                         // the first primality test after trial division in the order for
                                               // likely primes (nt::is_prime's likely_prime)
    uint16_t td_primes;                        // trial division by the first td_primes odd primes (171 .. 1899:
                                               // the primes to 1021 .. 16381; words of 6 and 7 chunks stop at
                                               // 13107 and 10922)
    bool td_sqrt;                              // words below 2^32: every odd prime up to their square root (to
                                               // 65521; what is left is prime)
    bool pp_filter;                            // perfect powers: exponents bounded by the size, residues modulo
                                               // the primes to 53 first (else squares filtered, every k rooted)
    bool mont_once;                            // a part below 2^64: its Montgomery constants once for its test,
                                               // rho and ECM (else each builds its own)
    uint8_t affine_a24_bits;                   // normalize curve parameter a24 = A24 / C24 via batch inversion from this
                                               // bit length upward (255 = always projective)
    uint8_t mont64_ecm_k;                      // scalar interleaved mont64 ECM for 52..63-bit parts (0: off, 2 or 4)
    uint8_t batch_rho_bits;                    // factor_words: try batched 8-lane SIMD rho on D=1 parts up to this bits
    uint16_t stage2_d210_b2;                   // affine_auto switches from D = 60 to D = 210 when B2 >= this
    uint8_t b2_ratio;                 // B2 / B1
    uint16_t max_ecm_curves;          // optional per-part ECM curve cap (0 => default ecm_max_rounds = 4096)
    uint16_t b1[ecm_bits_max + 1];    // B1 for parts of this many bits (round 7: per bit, it was by classes of 4 .. 8)
};

// is_prime_word's path below 2^64: nt::is_prime (the order likely_prime picks), or the base set in the lanes of one
// vector in one pass (word_mr::lanes); for probes and gates
enum class word_mr : uint8_t { scalar, lanes };
bool is_prime_word_path(u128 n, proof *how, bool likely_prime, word_mr path) noexcept;

// is_prime_word for odd n below 2^64 without a prime factor below 59 and above 59^2, from n's Montgomery constants
// (factor_word builds them once a part, for this test, rho and ECM; owner: Montgomery form throughout, n' once)
bool is_prime_word_mont(const mont64 &M, bool likely_prime) noexcept;

// perfect powers as factor_word's split finds them (n odd, every prime factor of n at least q0 > 2^7): n = m^k for a
// prime k, m and k set (filter: the residue filter and the size bound, pp_filter; else the old squares-only filter);
// for probes and gates
bool word_perfect_power(u128 n, uint32_t q0, u128 &m, unsigned &k, bool filter = true) noexcept;

// the defaults factor_word runs
const factor_plans &factor_defaults() noexcept;

// factor_word / factor_words with these plans
unsigned factor_word_with(u128 n, word_factor *out, const factor_plans &plans) noexcept;
void factor_words_with(const u128 *n, size_t count, word_factor *out, unsigned *counts,
                       const factor_plans &plans) noexcept;

}  // namespace sbn4::nt
