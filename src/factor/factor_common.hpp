// SPDX-License-Identifier: LGPL-3.0-or-later
// Shared internal building blocks for src/factor/ (P-1 and General ECM/EECM):
//   - Compact chunked prime-power product & signed w-NAF encoder (O(1) memory even for B1 = 10^8!)
//   - Smooth Stage 2 wheel selector & coprime baby-step enumerator S_D
//   - Exact zero-collision backtracking product accumulator (`factor fallback`)
//   - Unified Stage 2 polynomial multipoint evaluation engine over src/poly/
// Zero heap allocation, zero TLS; all buffers live in caller-owned frames.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "plan/tuning.hpp"
#include "poly/poly.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

enum class stage2_policy : uint8_t {
    auto_select = 0,   // BSGS for small/medium B2, src/poly/ multipoint eval for large B2
    none = 1,          // Stage 1 only
    bsgs = 2,          // Force affine BSGS Stage 2
    poly = 3,          // Force src/poly/ multipoint evaluation Stage 2
};

struct factor_result {
    bool found = false;
    size_t factor_limbs = 0;   // stripped limb count of non-trivial factor in [2, N - 1]
    uint8_t stage = 0;         // 0 = none, 1 = Stage 1 (or setup), 2 = Stage 2
    uint32_t curves_run = 0;   // curves completed (1 for P-1)
};

namespace detail {

// Compact signed w-NAF step: perform `skip` doublings (skip >= 1) then add `digit * P` (odd, |digit| < 2^(w-1)).
struct wnaf_step {
    uint16_t skip;
    int16_t digit;
};

// One compiled Stage 1 chunk of odd prime powers prod_{p in [lo, hi]} p^{e_p}.
struct wnaf_chunk {
    wnaf_step *steps = nullptr;
    size_t nsteps = 0;
    uint16_t top_digit = 1;    // positive odd leading digit to initialize accumulator
    uint32_t trailing_dbls = 0;
};

// Precomputed Stage 1 schedule: e2 = floor(log2(B1)) pure doublings + `nchunks` compact w-NAF chunks.
struct stage1_wnaf_schedule {
    uint32_t e2 = 0;
    uint8_t w = 6;
    wnaf_chunk *chunks = nullptr;
    size_t nchunks = 0;
    size_t total_steps = 0;
    size_t total_bits = 0;
};

// Choose optimal w-NAF window width for Stage 1 bound B1.
inline uint8_t choose_wnaf_w(uint64_t B1, uint8_t requested = 0) noexcept {
    if (requested >= 3 && requested <= 8) return requested;
    if (B1 <= 2500) return 5;
    if (B1 <= 100000) return 6;
    return 7;
}

// Conservative persistent & temporary byte quotes for building a Stage 1 w-NAF schedule up to B1.
void stage1_wnaf_bytes(uint64_t B1, uint8_t w, size_t &persist_bytes, size_t &scratch_bytes) noexcept;

// Build Stage 1 w-NAF schedule for all primes <= B1 into `persist` (using `e.stack` as temporary scratch).
// `chunk_bits`: target bits per chunk (e.g. 16384 or 32768) so curve precomp stays < 0.2% while chunks stay small.
status stage1_wnaf_build(stage1_wnaf_schedule &sched, frame &persist, const exec &e, uint64_t B1, uint8_t w,
                         size_t chunk_bits = 16384, const plan::tuning &tu = plan::default_tuning()) noexcept;

// Build binary-splitting product of odd prime powers p^{e_p} for p in [p_lo, p_hi] <= B1 into chunks for P-1 powmod.
// Calls `on_chunk(const core::limb *k, size_t kn)` for each chunk of ~chunk_bits bits.
status for_each_prime_power_chunk(const exec &e, uint64_t B1, size_t chunk_bits,
                                  status (*on_chunk)(void *user, const core::limb *k, size_t kn) noexcept, void *user,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept;

// Smooth Stage 2 wheel configuration: primes in (B1, B2] covered as j * D +/- i with i in S_D (gcd(i, D) == 1, i < D/2).
struct stage2_wheel_spec {
    uint64_t D = 210;
    size_t d_F = 24;        // |S_D| = phi(D) / 2
    uint64_t j_lo = 1;      // smallest giant index covering B1
    uint64_t j_hi = 1;      // largest giant index covering B2
    bool use_poly = false;  // true -> Tier 2B (src/poly/), false -> Tier 2A (BSGS)
};

stage2_wheel_spec choose_stage2_wheel(uint64_t B1, uint64_t B2, size_t nm, stage2_policy policy,
                                      bool has_simd8_bsgs) noexcept;

// Populate coprime baby offsets S_D = {1 <= i < D/2 : gcd(i, D) == 1} into `out[0..d_F)`. Returns count == d_F.
size_t fill_wheel_babies(uint64_t D, uint32_t *out, size_t cap) noexcept;

// Helper: check gcd(a[0..nm), n[0..nm)); if 1 < g < n, writes factor_out[0..factor_limbs) and sets found = true.
// Returns status; sets `all_n = true` iff g == n (i.e. a == 0 mod n).
status check_gcd_factor(const exec &e, const core::limb *a, size_t na, const core::limb *n, size_t nm,
                        core::limb *factor_out, size_t &factor_limbs, bool &found, bool &all_n,
                        const plan::tuning &tu = plan::default_tuning()) noexcept;

// Exact zero-collision backtracking product accumulator in `ctx`'s domain (standard or R_64-Montgomery).
// Multiplies `vals[0..count)` into `acc[0..nm)` in 64-element chunks; if `acc` ever drops to 0 mod N, replays the
// failing chunk one element at a time to immediately isolate a non-trivial factor (skipping degenerate vals[i] == 0).
// Invariant: upon return with found == false, `acc` is strictly non-zero in [1, N - 1].
status accum_vals_with_backtrack(const poly::poly_mod_ctx &ctx, const exec &e, core::limb *acc,
                                 const core::limb *vals, size_t count, core::limb *factor_out, size_t &factor_limbs,
                                 bool &found, const plan::tuning &tu = plan::default_tuning()) noexcept;

// Callback invoked per giant-step block in `stage2_poly_run` to produce `blk` giant-step roots in `ctx`'s domain
// into `g_roots[0 .. blk * nm)` for giant indices `[j_start .. j_start + blk)`.
// May set `found = true` and populate `factor_out`/`factor_limbs` if `batch_inv` hits a factor!
using giant_block_fn = status (*)(void *user, core::limb *g_roots, uint64_t j_start, size_t blk,
                                  core::limb *factor_out, size_t &factor_limbs, bool &found) noexcept;

// Byte quote for `stage2_poly_run` (including poly_mod_ctx persist + poly_product_tree persist + temporary scratch).
status stage2_poly_bytes(size_t nm, size_t d_F, size_t &total_bytes,
                         const plan::tuning &tu = plan::default_tuning()) noexcept;

// Shared Stage 2 polynomial multipoint evaluation driver (used by BOTH P-1 and ECM/EECM!).
// Given baby-step roots `baby_roots[0 .. d_F * nm)` in `ctx`'s domain and giant-step block generator `gen_fn`,
// builds `tree_F` once, evaluates monic G_k on `tree_F` for every giant block, and accumulates with exact
// zero-collision backtracking (`factor fallback`).
status stage2_poly_run(const poly::poly_mod_ctx &ctx, const exec &e, const core::limb *baby_roots, size_t d_F,
                       uint64_t j_lo, uint64_t j_hi, giant_block_fn gen_fn, void *gen_user, core::limb *factor_out,
                       size_t &factor_limbs, bool &found,
                       const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace detail
}  // namespace sbn4::factor
