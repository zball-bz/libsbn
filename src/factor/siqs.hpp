// SPDX-License-Identifier: LGPL-3.0-or-later
// Self-Initializing Quadratic Sieve (SIQS) over zero-heap frames (contract 01/02).
// Built on the shared GNFS-ready backend (src/factor/relations.hpp, filter.hpp, gf2.hpp)
// and nt::is_prime_word / nt::factor_word for 1LP/2LP cofactorization.
#pragma once
#include "common/status.hpp"
#include "core/word.hpp"
#include "factor/factor_common.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

struct siqs_params {
    uint32_t fb_size = 0;         // 0 = auto-select from digit count of N
    uint32_t sieve_half = 0;      // half sieve interval M (multiple of 32768); 0 = auto
    uint32_t lp_mult = 0;         // 1LP bound = lp_mult * pmax; 0 = auto
    bool enable_dlp = true;       // enable 2LP (DLP) cofactorization when beneficial (digits >= 48)
    uint32_t target_excess = 96;  // desired ncols - nrows after purge
    uint64_t seed = 0x51a57001ull;
    uint32_t max_a_polys = 0;     // 0 = auto safety cap
};

struct siqs_stats {
    uint32_t multiplier = 1;
    uint32_t fb_size = 0;
    uint32_t sieve_half = 0;
    uint32_t a_polys = 0;
    uint32_t b_polys = 0;
    uint32_t full_rels = 0;
    uint32_t lp1_rels = 0;
    uint32_t lp2_rels = 0;
    uint32_t matrix_rows = 0;
    uint32_t matrix_cols = 0;
    uint32_t lanczos_iters = 0;
    uint32_t deps_found = 0;
    uint32_t deps_tried = 0;
    uint64_t fb_cycles = 0;
    uint64_t sieve_cycles = 0;
    uint64_t filter_cycles = 0;
    uint64_t la_cycles = 0;
    uint64_t sqrt_cycles = 0;
    // Aggregated worker CPU cycles across sieve sub-stages (parallel CPU-time breakdown, comparable to YAFU -v)
    uint64_t sieve_poly_cycles = 0;
    uint64_t sieve_med_cycles = 0;
    uint64_t sieve_large_cycles = 0;
    uint64_t sieve_tdiv_cycles = 0;
    bool used_q2 = false;
};

// Conservative total scratch frame bytes required by siqs_run for any `nm`-limb composite N.
size_t siqs_bytes(size_t nm, const siqs_params &params = {}, unsigned team_width = 1) noexcept;
// Tighter scratch frame quote using the exact bit-length of `n[0..nm)`.
size_t siqs_bytes(const core::limb *n, size_t nm, const siqs_params &params = {}, unsigned team_width = 1) noexcept;

// Factor odd composite N (nm limbs, 2 <= nm <= 16; small factors/powers handled cleanly before sieving).
// On success (out.found == true), writes a non-trivial factor in [2, N-1] to factor_out[0 .. out.factor_limbs).
// `stats` is optional (may be nullptr). Zero heap allocation, zero TLS.
status siqs_run(const exec &e, const core::limb *n, size_t nm, const siqs_params &params, core::limb *factor_out,
                factor_result &out, siqs_stats *stats = nullptr, const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor
