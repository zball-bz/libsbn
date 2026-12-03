// SPDX-License-Identifier: LGPL-3.0-or-later
// End-to-end GNFS driver: auto parameter calibration (c35..c155), polyselect, FB, free relations,
// iterative parallel special-q lattice sieving, parallel unified ideal filtering, Block Lanczos (CPU/GPU),
// and NTT48 product-tree p-adic Hensel algebraic square root. Zero heap, zero TLS (contract 01/02).
#include "factor/gnfs.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "factor/filter.hpp"
#include "factor/gnfs/fb.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "factor/gnfs/sieve.hpp"
#include "factor/gnfs/sqrt.hpp"
#include "nt/word.hpp"
#include "plan/gcd.hpp"
#include "plan/mod.hpp"
#include <chrono>
#include <cmath>
#include <cstring>

namespace sbn4::factor {

namespace {

inline double now_sec() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

uint32_t limbs_bitlen(const core::limb *n, size_t nm) noexcept {
    while (nm > 0 && n[nm - 1] == 0) --nm;
    if (nm == 0) return 0;
    return uint32_t(nm - 1u) * 64u + uint32_t(64 - __builtin_clzll(n[nm - 1]));
}

// Calibrated parameter preset table covering c35 through RSA-155 (aligned with CADO-NFS params.c60..params.c155).
struct gnfs_preset {
    double digits;
    uint32_t deg;
    uint32_t lim0;
    uint32_t lim1;
    uint32_t lpb0;
    uint32_t lpb1;
    uint32_t mfb0;
    uint32_t mfb1;
    uint32_t I;
    uint32_t max_merge_deg;
    uint32_t target_avg_weight;
};

static constexpr gnfs_preset kPresets[] = {
    // digits, deg,   lim0,     lim1,    lpb0, lpb1, mfb0, mfb1,  I,  mdeg, avgw
    {40.0,  3,    12000,    12000, 16, 16, 32, 32,  8, 10, 64},
    {50.0,  3,    22000,    26000, 17, 17, 34, 34,  9, 10, 68},
    {60.0,  4,    45000,    55000, 18, 18, 36, 36,  9, 12, 80},
    {70.0,  4,    85000,   110000, 19, 19, 38, 38, 10, 14, 96},
    {80.0,  4,   160000,   220000, 21, 21, 42, 42, 11, 20, 130},
    {90.0,  4,   450000,   650000, 23, 23, 46, 46, 11, 20, 155},
    {100.0, 4,   919082,  1051872, 24, 25, 49, 50, 11, 22, 170},
    {110.0, 5,  1800000,  2400000, 26, 26, 52, 52, 12, 24, 174},
    {120.0, 5,  2600000,  4200000, 27, 27, 54, 81, 12, 26, 178},
    {130.0, 5,  3600000,  5600000, 28, 28, 56, 84, 12, 28, 184},
    {135.0, 5,  5000000,  7500000, 28, 28, 56, 84, 12, 28, 184},
    {140.0, 5,  8000000, 12500000, 28, 28, 56, 84, 13, 30, 184},
    {150.0, 5, 14000000, 22000000, 29, 29, 58, 87, 13, 32, 188},
    {155.0, 5, 18000000, 28000000, 29, 29, 58, 87, 13, 32, 192},
};

size_t estimate_fb_ideals(const gnfs_params &p) noexcept {
    const double l0 = double(p.lim0 > 100u ? p.lim0 : 100u);
    const double l1 = double(p.lim1 > 100u ? p.lim1 : 100u);
    const double d0 = std::log(l0) - 1.0;
    const double d1 = std::log(l1) - 1.0;
    return size_t(l0 / (d0 > 1.0 ? d0 : 1.0) + l1 / (d1 > 1.0 ? d1 : 1.0)) + 128u;
}

size_t estimate_rel_cap(const gnfs_params &p) noexcept {
    const double fb_tot = double(estimate_fb_ideals(p));
    const bool is_3lp = (p.mfb1 > 2u * p.lpb1);
    // With 2LP/3LP, raw relations needed before singleton pruning is roughly 7.5x..28x total FB ideals
    const double mult = is_3lp
                            ? ((p.lpb1 >= 28u) ? 38.0 : ((p.lpb1 >= 27u) ? 28.0 : ((p.lpb1 >= 26u) ? 26.0 : 24.0)))
                            : ((p.lpb1 >= 28u)
                                   ? 30.5
                                   : ((p.lpb1 >= 27u)
                                          ? 26.0
                                          : ((p.lpb1 >= 26u)
                                                 ? 24.0
                                                 : ((p.lpb1 >= 25u)
                                                        ? 22.0
                                                        : ((p.lpb1 >= 24u)
                                                               ? 20.0
                                                               : ((p.lpb1 >= 23u)
                                                                      ? 18.0
                                                                      : ((p.lpb1 >= 20u)
                                                                             ? 14.0
                                                                             : ((p.lpb1 >= 17u) ? 10.0 : 7.5))))))));
    size_t cap = size_t(fb_tot * mult) + 32768u;
    if (cap < 32768u) cap = 32768u;
    return cap;
}

inline void notify_reclaim_frame(const gnfs_params &p, const frame &f, bool unused_only) noexcept {
    if (!p.reclaim_cb || !f.base() || f.bytes() == 0u) return;
    const size_t off = unused_only ? f.used() : 0u;
    if (f.bytes() <= off || (f.bytes() - off) < (16u << 20)) return;
    p.reclaim_cb(p.reclaim_ctx, f.base() + off, f.bytes() - off);
}

}  // namespace

void gnfs_auto_params(uint32_t nbits, gnfs_params &p) noexcept {
    const double ndigits = double(nbits) * 0.3010299956639812;
    constexpr size_t kN = sizeof(kPresets) / sizeof(kPresets[0]);
    size_t idx = 0;
    while (idx + 1u < kN && ndigits > kPresets[idx].digits + 4.0) ++idx;
    const gnfs_preset &pr = kPresets[idx];
    if (p.degree == 0) p.degree = pr.deg;
    if (p.lim0 == 0) p.lim0 = pr.lim0;
    if (p.lim1 == 0) p.lim1 = pr.lim1;
    if (p.lpb0 == 0) p.lpb0 = pr.lpb0;
    if (p.lpb1 == 0) p.lpb1 = pr.lpb1;
    if (p.mfb0 == 0) p.mfb0 = pr.mfb0;
    if (p.mfb1 == 0) p.mfb1 = pr.mfb1;
    if (p.I == 0) p.I = pr.I;
    if (p.J == 0) p.J = 1u << (p.I - 1u);
    if (p.q_min == 0) p.q_min = uint64_t(p.lim1) + 1ull;
    if (p.max_merge_deg == 12u) p.max_merge_deg = pr.max_merge_deg;
    if (p.target_avg_weight == 88u) p.target_avg_weight = pr.target_avg_weight;
}

size_t gnfs_bytes(const core::limb *n, size_t nm, const gnfs_params &params_in, unsigned team_width) noexcept {
    gnfs_params p = params_in;
    gnfs_auto_params(limbs_bitlen(n, nm), p);

    size_t fb_persist = 0, fb_scratch = 0;
    gnfs::gnfs_fb_bytes(p.lim0, p.lim1, p.degree, fb_persist, fb_scratch);

    const bool use_spool = (p.work_dir != nullptr && p.work_dir[0] != '\0');
    const size_t rel_cap = estimate_rel_cap(p);
    const size_t avg_cols = 32u;
    const size_t spool_rel_cap = algo::min<size_t>(rel_cap, 524288u);
    const size_t spool_col_cap = spool_rel_cap * 40u;
    const size_t pool_bytes =
        use_spool ? (spool_rel_cap * sizeof(gnfs::gnfs_rel_rec) + spool_col_cap * sizeof(uint64_t) + 65536u)
                  : (rel_cap * sizeof(gnfs::gnfs_rel_rec) + rel_cap * avg_cols * sizeof(uint64_t) + 65536u);

    // Sieve scratch
    gnfs::gnfs_fb dummy_fb{};
    dummy_fb.lim0 = p.lim0;
    dummy_fb.lim1 = p.lim1;
    const uint32_t W = 1u << p.I;
    dummy_fb.rat_small_end = uint32_t(W / 4u + 64u);
    dummy_fb.alg_small_end = uint32_t(W / 3u + 64u);
    gnfs::gnfs_sieve_params sp{};
    sp.I = p.I;
    sp.J = p.J;
    const size_t sieve_scratch = gnfs::gnfs_sieve_bytes(dummy_fb, sp, team_width) + (use_spool ? (4u << 20) : 0u);

    // Filter persist + scratch (est_surv matches runtime ~5-6*fb_ideals post-purge peak; LA/sqrt on ~1.6*fb_ideals)
    const size_t fb_est = estimate_fb_ideals(p);
    const size_t surv_mult = (p.lpb1 >= 28u) ? 6u : 5u;
    const size_t est_surv = algo::min<size_t>(rel_cap, fb_est * surv_mult + 8192u);
    const size_t est_mat = algo::min<size_t>(est_surv, fb_est * 2u + 4096u);
    size_t filt_persist = 0, filt_scratch = 0;
    if (use_spool) {
        filter_ideals_stream_bytes(rel_cap, rel_cap * avg_cols, est_surv, filt_persist, filt_scratch);
    } else {
        filter_ideals_bytes(rel_cap, rel_cap * avg_cols, est_surv, filt_persist, filt_scratch);
        filt_scratch += rel_cap * 18u;
    }

    // LA + expand peak (live while filt_persist is resident) vs Sqrt peak (reuses filt_persist after rewind!)
    const size_t la_scratch = est_mat * sizeof(uint64_t) + gf2_lanczos_bytes(uint32_t(est_mat), uint32_t(est_mat + 256u));
    const size_t expand_scratch =
        est_mat * sizeof(uint64_t) + rel_cap * sizeof(uint64_t) + est_surv * sizeof(uint64_t) + 65536u;
    const size_t la_peak = algo::max(la_scratch, expand_scratch);
    const size_t sqrt_extra =
        rel_cap * sizeof(uint64_t) +
        (use_spool ? (est_surv * (sizeof(gnfs::gnfs_rel_rec) + sizeof(uint64_t)) + (4u << 20))
                   : (rel_cap * sizeof(uint32_t)));
    const size_t sqrt_scratch = gnfs::gnfs_sqrt_bytes(est_surv / 2u + 1024u, p.degree, nm) + sqrt_extra;

    const size_t pre_sqrt_peak = algo::max({
        fb_scratch,
        pool_bytes + sieve_scratch,
        pool_bytes + filt_persist + filt_scratch,
        pool_bytes + filt_persist + la_peak,
    });
    const size_t sqrt_peak = pool_bytes + sqrt_scratch;
    return fb_persist + algo::max(pre_sqrt_peak, sqrt_peak) + (8u << 20);
}

status gnfs_run(const exec &e, const core::limb *n, size_t nm, const gnfs_params &params_in, core::limb *factor_out,
                factor_result &out, gnfs_stats *stats, const plan::tuning &tu) noexcept {
    out = {};
    if (stats) *stats = {};
    const double t_total_start = now_sec();

    while (nm > 0 && n[nm - 1] == 0) --nm;
    if (nm < 2u || nm > 16u) return status{code::unsupported, subject::domain, 0, nm, 16u};

    // Quick trial division by tiny primes & perfect-power guard
    if ((n[0] & 1ull) == 0) {
        factor_out[0] = 2u;
        out.found = true;
        out.factor_limbs = 1u;
        return ok_status();
    }
    static constexpr uint64_t kTinyDiv[16] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};
    for (uint64_t p : kTinyDiv) {
        nt::u128 rem = 0;
        for (size_t i = nm; i-- > 0;) rem = ((rem << 64) | n[i]) % p;
        if (rem == 0) {
            factor_out[0] = p;
            out.found = true;
            out.factor_limbs = 1u;
            return ok_status();
        }
    }
    {
        bool is_pp = false;
        size_t bn = 0;
        const status pps = plan::is_perfect_power_one(e, is_pp, factor_out, &bn, nullptr, n, nm, tu);
        if (!pps.ok()) return pps;
        if (is_pp && bn > 0) {
            out.found = true;
            out.factor_limbs = bn;
            return ok_status();
        }
    }

    gnfs_params p = params_in;
    const uint32_t nbits = limbs_bitlen(n, nm);
    gnfs_auto_params(nbits, p);

    if (stats) {
        stats->degree = p.degree;
        stats->lim0 = p.lim0;
        stats->lim1 = p.lim1;
        stats->lpb0 = p.lpb0;
        stats->lpb1 = p.lpb1;
        stats->I = p.I;
    }

    frame_scope top_sc(e.stack);

    // ------------------------------------------------------------------------
    // Stage 1: Polynomial Selection (Load cached poly.bin OR Base-m + Kleinjung + size-opt + ropt)
    // ------------------------------------------------------------------------
    const bool use_spool = (p.work_dir != nullptr && p.work_dir[0] != '\0');
    char wd_poly_path[560]{};
    const bool has_wd_poly = use_spool && gnfs::gnfs_workdir_join(wd_poly_path, sizeof(wd_poly_path), p.work_dir, "poly.bin");

    const double t_poly0 = now_sec();
    gnfs::gnfs_poly poly{};
    gnfs::poly_select_stats ps_st{};
    status st = ok_status();

    const char *load_poly_path = nullptr;
    if (!p.poly_only) {
        if (p.poly_file && p.poly_file[0] != '\0') {
            if (!gnfs::gnfs_file_exists(p.poly_file)) return status{code::io, subject::none, 0, 0, 0};
            load_poly_path = p.poly_file;
        } else if (has_wd_poly && (p.resume_workdir || p.skip_sieve || p.sieve_only) &&
                   gnfs::gnfs_file_exists(wd_poly_path)) {
            load_poly_path = wd_poly_path;
        }
    }

    if (load_poly_path) {
        st = gnfs::gnfs_poly_load(load_poly_path, n, nm, e, poly);
        if (!st.ok()) return st;
        if (has_wd_poly && !gnfs::gnfs_file_exists(wd_poly_path)) {
            st = gnfs::gnfs_workdir_ensure(p.work_dir);
            if (!st.ok()) return st;
            st = gnfs::gnfs_poly_save(wd_poly_path, poly, n, nm);
            if (!st.ok()) return st;
        }
        if (stats) {
            stats->poly_s = now_sec() - t_poly0;
            stats->poly_lognorm = poly.lognorm;
            stats->poly_alpha = poly.alpha;
            stats->poly_murphy_e = poly.murphy_e;
        }
    } else {
        gnfs::poly_select_params ps_p{};
        ps_p.degree = p.degree;
        ps_p.ad_min = p.poly_ad_min;
        ps_p.ad_max = p.poly_ad_max;
        ps_p.ropt_effort = p.ropt_effort;
        ps_p.enable_kleinjung = p.enable_kleinjung;
        ps_p.B0 = double(p.lim0);
        ps_p.B1 = double(p.lim1);

        bool lucky = false;
        size_t lucky_n = 0;
        st = p.poly_select_cb
                 ? p.poly_select_cb(p.poly_select_ctx, e, n, nm, ps_p, poly, &ps_st, &lucky, factor_out, &lucky_n)
                 : gnfs::gnfs_poly_select(e, n, nm, ps_p, poly, &ps_st, &lucky, factor_out, &lucky_n);
        if (!st.ok()) return st;
        if (stats) {
            stats->poly_s = now_sec() - t_poly0;
            stats->poly_lognorm = poly.lognorm;
            stats->poly_alpha = poly.alpha;
            stats->poly_murphy_e = poly.murphy_e;
        }
        if (lucky && lucky_n > 0) {
            out.found = true;
            out.factor_limbs = lucky_n;
            if (stats) stats->total_s = now_sec() - t_total_start;
            return ok_status();
        }
        SBN4_INVARIANT(gnfs::gnfs_poly_verify(poly, n, nm, e), "gnfs: selected polynomial failed verification");

        if (p.poly_file && p.poly_file[0] != '\0') {
            st = gnfs::gnfs_poly_save(p.poly_file, poly, n, nm);
            if (!st.ok()) return st;
        }
        if (has_wd_poly) {
            st = gnfs::gnfs_workdir_ensure(p.work_dir);
            if (!st.ok()) return st;
            st = gnfs::gnfs_poly_save(wd_poly_path, poly, n, nm);
            if (!st.ok()) return st;
        }
    }
    if (p.poly_only) {
        if (stats) stats->total_s = now_sec() - t_total_start;
        return ok_status();
    }

    // ------------------------------------------------------------------------
    // Stage 2: Factor Base + Free Relations + 40 Quadratic Characters + Bad-Ideal Trees
    // ------------------------------------------------------------------------
    const double t_fb0 = now_sec();
    size_t fb_persist_b = 0, fb_scratch_b = 0;
    gnfs::gnfs_fb_bytes(p.lim0, p.lim1, poly.deg, fb_persist_b, fb_scratch_b);
    if (e.stack.room() < fb_persist_b + fb_scratch_b + 65536u)
        return status{code::insufficient, subject::memory_bytes, 0, fb_persist_b + fb_scratch_b + 65536u, e.stack.room()};

    frame fb_persist = e.stack.sub(fb_persist_b);
    const uint32_t W = 1u << p.I;
    // Keep log_scale = 1.0 when algebraic norm <= 220 bits (minimizes 4-level K1 slices & maximizes rels/s),
    // dropping to 0.75 for RSA-140..RSA-200 so packed 8-bit LDS accumulators never overflow 255.
    const float log_scale0 = 1.0f;
    const float log_scale1 = (nbits >= 420u) ? 0.75f : 1.0f;

    gnfs::gnfs_fb fb{};
    st = gnfs::gnfs_fb_build(e, poly, p.lim0, p.lim1, W, log_scale0, log_scale1, fb_persist, e.stack, fb);
    if (!st.ok()) return st;
    if (stats) {
        stats->fb_s = now_sec() - t_fb0;
        stats->rat_fb_size = fb.rat_count;
        stats->alg_fb_size = fb.alg_count;
    }

    // ------------------------------------------------------------------------
    // Stage 3: Allocate Relation Pool (or Streaming Spool), Emit Free Relations, and Run Sieve + Filter Waves
    // ------------------------------------------------------------------------
    if ((p.sieve_only || p.skip_sieve) && !use_spool) {
        return status{code::unsupported, subject::domain, 0, 0, 1};
    }

    const uint64_t nh = gnfs::gnfs_n_hash(n, nm);
    const uint64_t ph = gnfs::gnfs_poly_hash(poly);
    uint64_t q_cur = p.q_min;

    gnfs::gnfs_rel_spool spool{};
    if (use_spool) {
        // Never unlink spool files on error/early-exit so hours of sieving remain recoverable via --resume;
        // clean up only after factorization succeeds (unless keep_workdir is set).
        spool.auto_cleanup = false;
        if (p.resume_workdir || p.skip_sieve) {
            bool resumed = false;
            uint64_t q_resumed = 0;
            st = spool.open_or_resume(p.work_dir, nh, ph, resumed, q_resumed);
            if (!st.ok()) return st;
            if (resumed && q_resumed > q_cur) q_cur = q_resumed;
            if (p.skip_sieve && (!resumed || spool.total_rels == 0u)) {
                return status{code::io, subject::none, 0, 0, 0};
            }
        } else {
            st = spool.open_fresh(p.work_dir, nh, ph);
            if (!st.ok()) return st;
        }
    }

    const size_t rel_cap = estimate_rel_cap(p);
    const size_t pool_rel_cap = use_spool ? algo::min<size_t>(rel_cap, 524288u) : rel_cap;
    const size_t pool_col_cap = use_spool ? (pool_rel_cap * 40u) : (rel_cap * 32u);
    const size_t pool_need = pool_rel_cap * sizeof(gnfs::gnfs_rel_rec) + pool_col_cap * sizeof(uint64_t) + 65536u;
    if (e.stack.room() < pool_need + (4u << 20))
        return status{code::insufficient, subject::memory_bytes, 0, pool_need + (4u << 20), e.stack.room()};

    frame pool_frame = e.stack.sub(pool_need);
    gnfs::gnfs_rel_pool pool{};
    pool.init(pool_frame, pool_rel_cap, pool_col_cap);

    // Load checkpoint if present (in-RAM mode), otherwise emit free relations
    if (!use_spool && p.checkpoint_path) {
        uint64_t q_loaded = 0;
        if (gnfs::gnfs_rels_load_checkpoint(p.checkpoint_path, pool, q_loaded).ok() && q_loaded >= q_cur) {
            q_cur = q_loaded + 1ull;
        }
    }
    const bool skip_free_shard = p.sieve_only && (p.q_min > uint64_t(p.lim1) + 1ull);
    if (!p.skip_sieve && !skip_free_shard && ((!use_spool && pool.size() == 0) || (use_spool && spool.total_rels == 0))) {
        const size_t n_free = gnfs::gnfs_emit_free_relations(fb, poly.deg, pool);
        if (stats) stats->free_rels = uint32_t(n_free);
        if (use_spool && pool.size() > 0) {
            st = spool.flush_pool(pool, fb.qc_count, e.stack);
            if (!st.ok()) return st;
            st = spool.commit_state(q_cur, false);
            if (!st.ok()) return st;
        }
    }

    auto cur_rels = [&]() noexcept -> size_t { return use_spool ? spool.total_rels : pool.size(); };
    auto cur_cols = [&]() noexcept -> size_t { return use_spool ? spool.total_cols : pool.total_cols(); };
    if (stats) stats->raw_rels = cur_rels();

    if (p.sieve_only) {
        const size_t chunk_cap = algo::max<size_t>(1024u, (pool_rel_cap * 7u) / 8u);
        while (spool.total_rels < rel_cap && (p.q_max == 0u || q_cur <= p.q_max)) {
            const double ts0 = now_sec();
            const size_t rem = rel_cap - spool.total_rels;
            gnfs::gnfs_sieve_params sp{};
            sp.I = p.I;
            sp.J = p.J;
            sp.lpb0 = p.lpb0;
            sp.lpb1 = p.lpb1;
            sp.mfb0 = p.mfb0;
            sp.mfb1 = p.mfb1;
            sp.fudge0 = (p.lambda0 > 0.0f) ? (p.lambda0 * float(p.lpb0)) : 0.0f;
            sp.fudge1 = (p.lambda1 > 0.0f) ? (p.lambda1 * float(p.lpb1)) : 0.0f;
            sp.q_min = q_cur;
            sp.q_max = p.q_max;
            sp.target_rels = algo::min<size_t>(rem, chunk_cap);
            sp.use_batch_smooth = p.use_batch_smooth;

            gnfs::gnfs_sieve_stats ss{};
            st = p.sieve_cb ? p.sieve_cb(p.sieve_ctx, e, poly, fb, sp, pool, e.stack, &ss)
                            : gnfs::gnfs_sieve_run(e, poly, fb, sp, pool, e.stack, &ss);
            if (!st.ok()) return st;
            if (ss.q_last >= q_cur) q_cur = ss.q_last + 1ull;
            st = spool.flush_pool(pool, fb.qc_count, e.stack);
            if (!st.ok()) return st;
            st = spool.commit_state(q_cur, true);
            if (!st.ok()) return st;
            if (stats) {
                stats->sieve_s += now_sec() - ts0;
                stats->special_qs += ss.special_qs_done;
                stats->survivors_raw += ss.survivors_raw;
                stats->raw_rels = spool.total_rels;
            }
            if (ss.special_qs_done == 0 || (p.q_max > 0u && q_cur > p.q_max)) break;
        }
        if (stats) stats->total_s = now_sec() - t_total_start;
        return ok_status();
    }

    // Estimate initial target relation count near percolation + Cavallar excess budget so we avoid
    // running redundant filter passes and give Step 4 clique removal healthy excess to prune heavy 2LP rows!
    const size_t fb_total_ideals = size_t(fb.rat_count) + size_t(fb.alg_count) + gnfs::kNumQC;
    const bool is_3lp = (p.mfb1 > 2u * p.lpb1);
    const size_t init_mult =
        is_3lp ? ((p.lpb1 >= 28u) ? 29u : ((p.lpb1 >= 27u) ? 24u : ((p.lpb1 >= 26u) ? 19u : 17u)))
               : ((p.lpb1 >= 28u)
                      ? 24u
                      : ((p.lpb1 >= 27u)
                             ? 21u
                             : ((p.lpb1 >= 26u)
                                    ? 19u
                                    : ((p.lpb1 >= 25u)
                                           ? 16u
                                           : ((p.lpb1 >= 24u)
                                                  ? 13u
                                                  : ((p.lpb1 >= 23u)
                                                         ? 10u
                                                         : ((p.lpb1 >= 22u)
                                                                ? 8u
                                                                : ((p.lpb1 >= 21u)
                                                                       ? 7u
                                                                       : ((p.lpb1 >= 19u)
                                                                              ? 5u
                                                                              : ((p.lpb1 >= 17u) ? 4u : 3u))))))))));
    size_t wave_target = fb_total_ideals * init_mult + 1024u;
    if (wave_target > rel_cap) wave_target = rel_cap;

    const uint32_t target_min_excess =
        (fb_total_ideals >= 120000u)
            ? uint32_t(fb_total_ideals / 3u)
            : ((fb_total_ideals >= 60000u) ? uint32_t(fb_total_ideals / 8u)
                                           : ((fb_total_ideals >= 10000u && p.target_excess >= 64u) ? 64u : 8u));

    filter_params fp{};
    fp.target_excess = p.target_excess;
    fp.min_excess = target_min_excess;
    fp.max_merge_deg = p.max_merge_deg;
    fp.target_avg_weight = p.target_avg_weight;
    fp.max_dense_rows = 64u;

    filter_result filt{};
    frame filt_persist{};
    frame::mark m_before_filt = e.stack.save();
    bool got_matrix = false;
    bool sieve_exhausted = p.skip_sieve;
    if (p.skip_sieve) wave_target = cur_rels();

    for (int wave = 0; wave < 40 && !got_matrix; ++wave) {
        // Sieve until collected relations reach wave_target
        if (cur_rels() < wave_target && cur_rels() < rel_cap && !sieve_exhausted) {
            if (!use_spool) {
                const double ts0 = now_sec();
                gnfs::gnfs_sieve_params sp{};
                sp.I = p.I;
                sp.J = p.J;
                sp.lpb0 = p.lpb0;
                sp.lpb1 = p.lpb1;
                sp.mfb0 = p.mfb0;
                sp.mfb1 = p.mfb1;
                sp.fudge0 = (p.lambda0 > 0.0f) ? (p.lambda0 * float(p.lpb0)) : 0.0f;
                sp.fudge1 = (p.lambda1 > 0.0f) ? (p.lambda1 * float(p.lpb1)) : 0.0f;
                sp.q_min = q_cur;
                sp.q_max = p.q_max;
                sp.target_rels = wave_target;
                sp.use_batch_smooth = p.use_batch_smooth;

                gnfs::gnfs_sieve_stats ss{};
                if (p.sieve_cb) {
                    st = p.sieve_cb(p.sieve_ctx, e, poly, fb, sp, pool, e.stack, &ss);
                } else {
                    st = gnfs::gnfs_sieve_run(e, poly, fb, sp, pool, e.stack, &ss);
                }
                if (!st.ok()) return st;
                if (ss.q_last >= q_cur) q_cur = ss.q_last + 1ull;
                if (stats) {
                    stats->sieve_s += now_sec() - ts0;
                    stats->special_qs += ss.special_qs_done;
                    stats->survivors_raw += ss.survivors_raw;
                    stats->raw_rels = pool.size();
                }
                if (p.checkpoint_path) (void)gnfs::gnfs_rels_save_checkpoint(p.checkpoint_path, pool, q_cur);
                if (ss.special_qs_done == 0 || (p.q_max > 0u && q_cur > p.q_max)) {
                    sieve_exhausted = true;
                }
            } else {
                const size_t chunk_cap = algo::max<size_t>(1024u, (pool_rel_cap * 7u) / 8u);
                while (spool.total_rels < wave_target && spool.total_rels < rel_cap &&
                       (p.q_max == 0u || q_cur <= p.q_max)) {
                    const double ts0 = now_sec();
                    const size_t rem = algo::min<size_t>(wave_target, rel_cap) - spool.total_rels;
                    gnfs::gnfs_sieve_params sp{};
                    sp.I = p.I;
                    sp.J = p.J;
                    sp.lpb0 = p.lpb0;
                    sp.lpb1 = p.lpb1;
                    sp.mfb0 = p.mfb0;
                    sp.mfb1 = p.mfb1;
                    sp.fudge0 = (p.lambda0 > 0.0f) ? (p.lambda0 * float(p.lpb0)) : 0.0f;
                    sp.fudge1 = (p.lambda1 > 0.0f) ? (p.lambda1 * float(p.lpb1)) : 0.0f;
                    sp.q_min = q_cur;
                    sp.q_max = p.q_max;
                    sp.target_rels = algo::min<size_t>(rem, chunk_cap);
                    sp.use_batch_smooth = p.use_batch_smooth;

                    gnfs::gnfs_sieve_stats ss{};
                    if (p.sieve_cb) {
                        st = p.sieve_cb(p.sieve_ctx, e, poly, fb, sp, pool, e.stack, &ss);
                    } else {
                        st = gnfs::gnfs_sieve_run(e, poly, fb, sp, pool, e.stack, &ss);
                    }
                    if (!st.ok()) return st;
                    if (ss.q_last >= q_cur) q_cur = ss.q_last + 1ull;
                    st = spool.flush_pool(pool, fb.qc_count, e.stack);
                    if (!st.ok()) return st;
                    st = spool.commit_state(q_cur, true);
                    if (!st.ok()) return st;
                    if (stats) {
                        stats->sieve_s += now_sec() - ts0;
                        stats->special_qs += ss.special_qs_done;
                        stats->survivors_raw += ss.survivors_raw;
                        stats->raw_rels = spool.total_rels;
                    }
                    if (ss.special_qs_done == 0 || (p.q_max > 0u && q_cur > p.q_max)) {
                        sieve_exhausted = true;
                        break;
                    }
                }
            }
        }

        // Run parallel unified ideal filter (in-RAM or NVMe-streaming) to test if we have enough excess for LA!
        const double tf0 = now_sec();
        const size_t n_rels = cur_rels();
        const size_t n_cols = cur_cols();
        if (n_rels == 0u) break;
        const size_t est_surv = algo::min<size_t>(n_rels, fb_total_ideals * ((p.lpb1 >= 28u) ? 6u : 5u) + 4096u);
        size_t fp_bytes = 0, fs_bytes = 0;
        if (use_spool) {
            filter_ideals_stream_bytes(n_rels, n_cols, est_surv, fp_bytes, fs_bytes);
        } else {
            filter_ideals_bytes(n_rels, n_cols, est_surv, fp_bytes, fs_bytes);
        }

        const size_t view_bytes = use_spool ? 0u : (n_rels * (sizeof(uint64_t) * 2u + sizeof(uint16_t)) + 4096u);
        if (e.stack.room() < fp_bytes + fs_bytes + view_bytes + 65536u) {
            // Tighten fp_bytes to remaining available room if conservative quote overshot
            if (e.stack.room() > view_bytes + fs_bytes + 131072u) {
                fp_bytes = (e.stack.room() - view_bytes - fs_bytes - 65536u) & ~size_t(63u);
            } else {
                return status{code::insufficient, subject::memory_bytes, 0, fp_bytes + fs_bytes + view_bytes, e.stack.room()};
            }
        }

        m_before_filt = e.stack.save();
        filt_persist = e.stack.sub(fp_bytes);
        {
            frame_scope fsc(e.stack);
            fp.min_excess = (n_rels >= rel_cap || sieve_exhausted) ? 8u : target_min_excess;
            if (use_spool) {
                ideal_stream_source ssrc{};
                ssrc.fd_meta = spool.fd_meta;
                ssrc.fd_cols = spool.fd_cols;
                ssrc.num_rels = n_rels;
                ssrc.total_entries = n_cols;
                ssrc.num_fixed_dense = fb.qc_count;
                st = filter_run_ideals_stream(ssrc, fp, e.team, filt_persist, e.stack, filt);
            } else {
                uint64_t *rel_off = e.stack.take<uint64_t>(n_rels);
                uint16_t *rel_len = e.stack.take<uint16_t>(n_rels);
                uint64_t *rel_qc = e.stack.take<uint64_t>(n_rels);
                for (size_t r = 0; r < n_rels; ++r) {
                    rel_off[r] = pool.rels[r].col_offset;
                    rel_len[r] = pool.rels[r].col_count;
                    rel_qc[r] = pool.rels[r].qc_mask;
                }
                ideal_source_view view{};
                view.col_ids = pool.col_ids;
                view.rel_off = rel_off;
                view.rel_len = rel_len;
                view.rel_dense = rel_qc;
                view.num_rels = n_rels;
                view.total_entries = n_cols;
                view.num_fixed_dense = fb.qc_count;
                st = filter_run_ideals(view, fp, e.team, filt_persist, e.stack, filt);
            }
            if (!st.ok()) return st;
        }
        if (stats) {
            stats->filter_s += now_sec() - tf0;
            stats->unique_rels = filt.unique_rels;
            stats->purged_rels = filt.purged_rels;
        }

        if (filt.enough_relations && filt.merged_cols >= filt.merged_rows + 8u) {
            got_matrix = true;
            if (stats) {
                stats->matrix_rows = filt.merged_rows;
                stats->matrix_cols = filt.merged_cols;
                stats->matrix_nnz = filt.merged_nnz;
            }
            // Reclaim filter scratch + unused persist tail + spool pool/page-cache before LA/VRAM!
            notify_reclaim_frame(p, e.stack, true);
            notify_reclaim_frame(p, filt_persist, true);
            if (use_spool) {
                notify_reclaim_frame(p, pool_frame, false);
                spool.drop_page_cache();
            }
            break;
        }

        // Not enough excess yet: rewind filter persist and sieve another wave sized to exact shortfall!
        e.stack.rewind(m_before_filt);
        if (sieve_exhausted || cur_rels() >= rel_cap) break;
        size_t step = algo::max<size_t>(fb_total_ideals / 2u, 2048u);
        if (filt.purged_rels == 0u) {
            // Still below giant-component percolation: advance decisively!
            step = algo::max<size_t>(fb_total_ideals, cur_rels() / 4u);
        } else if (filt.purged_cols + fp.min_excess > filt.purged_rels) {
            const size_t deficit = size_t(filt.purged_cols + fp.min_excess - filt.purged_rels) + p.target_excess + 512u;
            const size_t min_step = (fb_total_ideals >= 10000u) ? algo::max<size_t>(fb_total_ideals / 2u, cur_rels() / 12u)
                                                                : (fb_total_ideals / 4u);
            step = algo::max<size_t>(deficit * 4u, min_step);
        }
        wave_target = algo::min<size_t>(rel_cap, cur_rels() + step);
    }

    if (!got_matrix) {
        if (stats) stats->total_s = now_sec() - t_total_start;
        return ok_status();
    }

    // ------------------------------------------------------------------------
    // Stage 4: Sparse GF(2) Linear Algebra (CPU Block Lanczos or GPU Callback!)
    // ------------------------------------------------------------------------
    const double t_la0 = now_sec();
    uint64_t *col_deps = e.stack.take<uint64_t>(filt.matrix.ncols);
    gf2_solve_result la_res{};
    if (p.la_solve_cb) {
        st = p.la_solve_cb(p.la_solve_ctx, filt.matrix, e, col_deps, la_res, p.seed);
    } else {
        st = gf2_block_lanczos(filt.matrix, e, col_deps, la_res, p.seed);
    }
    if (!st.ok()) return st;
    notify_reclaim_frame(p, e.stack, true);
    if (stats) {
        stats->la_s = now_sec() - t_la0;
        stats->lanczos_iters = la_res.iterations;
        stats->deps_found = la_res.num_deps;
    }
    if (la_res.num_deps == 0) {
        if (stats) stats->total_s = now_sec() - t_total_start;
        return ok_status();
    }

    // ------------------------------------------------------------------------
    // Stage 5: Expand Dependencies & Extract Algebraic Square Root
    // ------------------------------------------------------------------------
    const double t_sq0 = now_sec();
    const size_t n_rels = cur_rels();
    uint64_t *rel_parity = e.stack.take<uint64_t>(n_rels);
    filter_expand_deps(filt, col_deps, n_rels, rel_parity, e.stack);
    // `filt` and `col_deps` are dead after `filter_expand_deps`: copy `rel_parity` down to `m_before_filt`
    // BEFORE rewinding (100% ASAN-clean since both regions are live!) so `sqrt` reuses all of `filt_persist`!
    {
        const size_t parity_bytes = n_rels * sizeof(uint64_t);
        const size_t dst_off = frame::aligned(m_before_filt.offset, uintptr_t(e.stack.base()), 64u);
        uint64_t *dst_aligned = reinterpret_cast<uint64_t *>(e.stack.base() + dst_off);
        if (dst_aligned != rel_parity && parity_bytes > 0u) {
            SBN4_UNPOISON(dst_aligned, parity_bytes);
            std::memmove(dst_aligned, rel_parity, parity_bytes);
        }
        e.stack.rewind(m_before_filt);
        uint64_t *rel_parity_dst = e.stack.take<uint64_t>(n_rels);
        SBN4_INVARIANT(rel_parity_dst == dst_aligned, "gnfs: rel_parity rewind alignment mismatch");
        rel_parity = rel_parity_dst;
        notify_reclaim_frame(p, e.stack, true);
    }

    gnfs::gnfs_sqrt_stats sq_st{};
    bool found = false;
    size_t flimbs = 0;
    if (!use_spool) {
        st = gnfs::gnfs_sqrt_extract(e, n, nm, poly, pool.rels, n_rels, rel_parity, la_res.num_deps, factor_out, flimbs,
                                     found, &sq_st, tu);
    } else {
        size_t n_used = 0;
        for (size_t r = 0; r < n_rels; ++r) {
            if (rel_parity[r] != 0ull) ++n_used;
        }
        if (n_used > 0u) {
            const size_t cneed = n_used * (sizeof(gnfs::gnfs_rel_rec) + sizeof(uint64_t)) + 4096u;
            if (e.stack.room() < cneed)
                return status{code::insufficient, subject::memory_bytes, 0, cneed, e.stack.room()};
            gnfs::gnfs_rel_rec *compact_rels = e.stack.take<gnfs::gnfs_rel_rec>(n_used);
            uint64_t *compact_parity = e.stack.take<uint64_t>(n_used);
            size_t loaded_n = 0;
            st = spool.load_parity_rels(rel_parity, n_rels, compact_rels, compact_parity, n_used, loaded_n, e.stack);
            if (!st.ok()) return st;
            spool.drop_page_cache();
            st = gnfs::gnfs_sqrt_extract(e, n, nm, poly, compact_rels, loaded_n, compact_parity, la_res.num_deps,
                                         factor_out, flimbs, found, &sq_st, tu);
        }
    }
    if (!st.ok()) return st;
    if (use_spool && found && !p.keep_workdir) {
        spool.close_and_cleanup(true);
        if (has_wd_poly && !p.poly_file) gnfs::gnfs_unlink_file(wd_poly_path);
    }
    if (stats) {
        stats->sqrt_s = now_sec() - t_sq0;
        stats->deps_tried = sq_st.deps_tried;
        stats->rat_square_ok = sq_st.rat_square_ok;
        stats->alg_square_ok = sq_st.alg_square_ok;
        stats->cong_ok = sq_st.cong_ok;
        stats->sqrt_fail_stage = sq_st.fail_stage;
        stats->total_s = now_sec() - t_total_start;
    }
    if (found) {
        out.found = true;
        out.factor_limbs = flimbs;
    }
    return ok_status();
}

}  // namespace sbn4::factor
