// SPDX-License-Identifier: LGPL-3.0-or-later
// General Number Field Sieve (GNFS) over zero-heap frames (contract 01/02).
// Pure-CPU SoTA reference & parallel engine (Base-m + Kleinjung 2008 + ropt + Franke-Kleinjung
// bucket lattice sieve + 2LP/3LP AVX-512 IFMA cofactorization + parallel unified ideal filter +
// Block Lanczos [CPU or optional GPU callback] + NTT48 product-tree p-adic Hensel algebraic sqrt).
#pragma once
#include "common/status.hpp"
#include "core/word.hpp"
#include "factor/factor_common.hpp"
#include "factor/gf2.hpp"
#include "factor/gnfs/fb.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "factor/gnfs/sieve.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

// Optional special-q lattice siever callback (e.g. plugs in GPU lattice siever `gnfs_gpu_sieve_run`
// without creating any GPU dependency in pure-CPU libsbn4.a!).
using gnfs_sieve_fn = status (*)(void *ctx, const exec &e, const gnfs::gnfs_poly &P, const gnfs::gnfs_fb &fb,
                                 const gnfs::gnfs_sieve_params &params, gnfs::gnfs_rel_pool &pool, frame &scratch,
                                 gnfs::gnfs_sieve_stats *stats) noexcept;

// Optional linear-algebra solver callback (e.g. plugs in GPU 128-bit Block Lanczos `gf2_block_lanczos_gpu`
// without creating any GPU dependency in pure-CPU libsbn4.a!).
using gnfs_la_solve_fn = status (*)(void *ctx, const gf2_matrix &M, const exec &e, uint64_t *deps,
                                    gf2_solve_result &out, uint64_t seed) noexcept;

// Optional Stage-1/2 polynomial selection callback (e.g. plugs in GPU Stage-1 Kleinjung `gnfs_poly_select_gpu`
// without creating any GPU dependency in pure-CPU libsbn4.a!).
using gnfs_poly_select_fn = status (*)(void *ctx, const exec &e, const core::limb *N, size_t nm,
                                       const gnfs::poly_select_params &params, gnfs::gnfs_poly &best_out,
                                       gnfs::poly_select_stats *stats, bool *found_factor, core::limb *factor_out,
                                       size_t *factor_limbs) noexcept;

struct gnfs_params {
    uint32_t degree = 0;           // 0 = auto (3 for <65d, 4 for 65..107d, 5 for >=108d)
    uint32_t lim0 = 0;             // rational FB bound (0 = auto)
    uint32_t lim1 = 0;             // algebraic FB bound (0 = auto)
    uint32_t lpb0 = 0;             // rational large prime bits (0 = auto)
    uint32_t lpb1 = 0;             // algebraic large prime bits (0 = auto)
    uint32_t mfb0 = 0;             // rational max cofactor bits (0 = auto)
    uint32_t mfb1 = 0;             // algebraic max cofactor bits (0 = auto)
    uint32_t I = 0;                // lattice sieve half-width exponent W = 2^I (0 = auto)
    uint32_t J = 0;                // lattice sieve height (0 = auto W/2)
    float lambda0 = 0.0f;          // rational sieve threshold multiplier fudge0 = lambda0 * lpb0 (0 = auto)
    float lambda1 = 0.0f;          // algebraic sieve threshold multiplier fudge1 = lambda1 * lpb1 (0 = auto)
    uint64_t q_min = 0;            // starting special-q (0 = auto)
    uint64_t q_max = 0;            // hard cap on special-q (0 = auto; enables disjoint multi-machine slicing)
    uint32_t poly_ad_min = 0;      // optional Stage-1 polyselect ad_min override (0 = auto)
    uint32_t poly_ad_max = 0;      // optional Stage-1 polyselect ad_max override (0 = auto)
    uint32_t ropt_effort = 1;      // 0..4 (4 = extra-deep RSA-150+ polyselect/ropt)
    bool enable_kleinjung = true;
    bool use_batch_smooth = false; // M2: Bernstein product/remainder-tree batch smoothness
    uint32_t target_excess = 96;
    uint32_t max_merge_deg = 12;
    uint32_t target_avg_weight = 88;
    uint64_t seed = 0x6ef50001ull;
    const char *checkpoint_path = nullptr;  // optional binary relation checkpoint path (in-RAM mode)
    const char *work_dir = nullptr;         // optional NVMe work directory for streaming relation spool (low RSS!)
    const char *poly_file = nullptr;        // optional binary poly.bin path to load (or save when poly_only=true)
    bool resume_workdir = false;            // resume work_dir (poly.bin + spool_state.bin) without truncating spool
    bool keep_workdir = false;              // retain work_dir files even after factorization succeeds
    bool poly_only = false;                 // select & save polynomial (poly_file or work_dir/poly.bin), then return
    bool sieve_only = false;                // sieve into work_dir up to q_max/rel_cap & commit spool, skip filt/LA/sqrt
    bool skip_sieve = false;                // skip sieving and run filt/LA/sqrt directly from existing work_dir spool

    // Optional custom special-q siever (nullptr => built-in CPU sbn4::factor::gnfs::gnfs_sieve_run)
    gnfs_sieve_fn sieve_cb = nullptr;
    void *sieve_ctx = nullptr;

    // Optional custom GF(2) LA solver (nullptr => built-in CPU sbn4::factor::gf2_block_lanczos)
    gnfs_la_solve_fn la_solve_cb = nullptr;
    void *la_solve_ctx = nullptr;

    // Optional custom polynomial selector (nullptr => built-in CPU sbn4::factor::gnfs::gnfs_poly_select)
    gnfs_poly_select_fn poly_select_cb = nullptr;
    void *poly_select_ctx = nullptr;

    // Optional caller page-reclaim hook (e.g. madvise(MADV_DONTNEED) on caller-owned mmap arena between phases).
    // nullptr by default so libsbn4.a makes zero mapping/madvise calls (contract 01).
    void (*reclaim_cb)(void *ctx, void *ptr, size_t bytes) noexcept = nullptr;
    void *reclaim_ctx = nullptr;
};

struct gnfs_stats {
    uint32_t degree = 0;
    uint32_t lim0 = 0;
    uint32_t lim1 = 0;
    uint32_t lpb0 = 0;
    uint32_t lpb1 = 0;
    uint32_t I = 0;
    double poly_lognorm = 0.0;
    double poly_alpha = 0.0;
    double poly_murphy_e = 0.0;
    uint32_t rat_fb_size = 0;
    uint32_t alg_fb_size = 0;
    uint32_t free_rels = 0;
    uint64_t special_qs = 0;
    uint64_t survivors_raw = 0;
    uint64_t raw_rels = 0;
    uint32_t unique_rels = 0;
    uint32_t purged_rels = 0;
    uint32_t matrix_rows = 0;
    uint32_t matrix_cols = 0;
    size_t matrix_nnz = 0;
    uint32_t lanczos_iters = 0;
    uint32_t deps_found = 0;
    uint32_t deps_tried = 0;
    bool rat_square_ok = false;
    bool alg_square_ok = false;
    bool cong_ok = false;
    uint8_t sqrt_fail_stage = 0;
    double poly_s = 0.0;
    double fb_s = 0.0;
    double sieve_s = 0.0;
    double filter_s = 0.0;
    double la_s = 0.0;
    double sqrt_s = 0.0;
    double total_s = 0.0;
};

// Auto-select calibrated GNFS parameters for a number with `nbits` bits (fills any zero fields of `p`).
void gnfs_auto_params(uint32_t nbits, gnfs_params &p) noexcept;

// Conservative scratch bytes required by `gnfs_run` for an `nm`-limb number (tighter overload takes exact `n`).
size_t gnfs_bytes(const core::limb *n, size_t nm, const gnfs_params &params = {}, unsigned team_width = 1u) noexcept;

// End-to-end GNFS factorization of odd composite N[0..nm) (2 <= nm <= 16).
// On success (`out.found == true`), writes a non-trivial factor into `factor_out[0..out.factor_limbs)`.
// Zero heap allocation, zero TLS (contract 01/02).
status gnfs_run(const exec &e, const core::limb *n, size_t nm, const gnfs_params &params, core::limb *factor_out,
                factor_result &out, gnfs_stats *stats = nullptr, const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor
