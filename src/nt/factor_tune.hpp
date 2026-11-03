// SPDX-License-Identifier: LGPL-3.0-or-later
// The factorization's switches (docs/design/factor.md 4: switches and probes): the plans factor_word runs by default
// and the entry that runs others, for the probes (bench/runs/2026-11-03_factor) and the gates.
#pragma once
#include "nt/factor.hpp"
#include <cstdint>

namespace sbn4::nt {

// ECM stage 1: Montgomery's PRAC chain per prime (nt/gen/ecm_tables.hpp), or a ladder per prime
enum class ecm_stage1 : uint8_t { prac, ladder };

// One ECM size class: stage 1 multiplies by the largest power of every prime up to b1 (b1 <= 5000), stage 2 covers
// the primes in (b1, b2] (b2 <= 125000) by baby steps and giant steps with D = 60.
struct ecm_plan {
    uint32_t b1, b2;
};

inline constexpr unsigned ecm_class_max = 16;

struct factor_plans {
    uint8_t rho_bits;                 // Pollard-Brent rho for parts of up to this many bits (if it finds nothing: ECM)
    uint8_t rho_lanes_bits;           // then rho on 8 lanes (8 sequences) for parts of up to this many bits (<= 50)
    uint8_t vectors;                  // ECM curves a round, in 8-lane vectors (1 .. 4)
    ecm_stage1 stage1;
    uint8_t ramp_min, ramp_start, ramp_step;   // round r takes the class of min(bits, ramp_start + step r) bits (B1
    uint8_t ramp_step_small;                   // rising from small factors' to balanced ones), step = ramp_step for
                                               // parts of at least ramp_min bits, ramp_step_small for parts of at
    uint8_t ramp_small_max;                    // most ramp_small_max bits (0: none), else none
    bool first_likely;                         // the first primality test after trial division in the order for
                                               // likely primes (nt::is_prime's likely_prime)
    uint16_t td_primes;                        // trial division by the first td_primes odd primes (171 .. 1899:
                                               // the primes to 1021 .. 16381; words of 6 and 7 chunks stop at
                                               // 13107 and 10922)
    uint8_t classes;                  // ECM classes in use
    uint8_t bits[ecm_class_max];      // class c for parts of up to bits[c] bits (the last class takes the rest)
    ecm_plan ecm[ecm_class_max];
};

// is_prime_word's path below 2^64: nt::is_prime (the order likely_prime picks), or the base set in the lanes of one
// vector in one pass (word_mr::lanes); for probes and gates
enum class word_mr : uint8_t { scalar, lanes };
bool is_prime_word_path(u128 n, proof *how, bool likely_prime, word_mr path) noexcept;

// the defaults factor_word runs
const factor_plans &factor_defaults() noexcept;

// factor_word with these plans
unsigned factor_word_with(u128 n, word_factor *out, const factor_plans &plans) noexcept;

}  // namespace sbn4::nt
