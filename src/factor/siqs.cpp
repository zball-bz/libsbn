// SPDX-License-Identifier: LGPL-3.0-or-later
// Top-level SIQS driver (siqs_bytes, siqs_run) with sbn4::team parallel A-polynomial workers.
// Zero heap allocation, zero TLS (contract 01/02).
#include "factor/siqs.hpp"
#include "common/machine.hpp"
#include "factor/filter.hpp"
#include "factor/gf2.hpp"
#include "factor/siqs_internal.hpp"
#include "plan/mod.hpp"
#include <cstring>

namespace sbn4::factor {

namespace {

using namespace siqs_detail;

size_t siqs_extra_fb_cb(void *ctx, size_t rel_idx, uint32_t *out, size_t cap) noexcept {
    const auto *sh = static_cast<const siqs_shared *>(ctx);
    const relation_rec &rel = sh->pool.rels[rel_idx];
    const a_poly_rec &ap = sh->a_polys[rel.a_poly_id];
    const size_t n = ap.s < cap ? ap.s : cap;
    for (size_t i = 0; i < n; ++i) out[i] = ap.fb_idx[i];
    return n;
}

struct sieve_team_ctx {
    siqs_shared *sh = nullptr;
    frame *rank_frames = nullptr;
};

void sieve_worker_fn(void *p, unsigned rank, unsigned /*width*/) {
    auto &ctx = *static_cast<sieve_team_ctx *>(p);
    siqs_shared &sh = *ctx.sh;
    frame wf = ctx.rank_frames[rank];
    siqs_worker_buf wb{};
    init_worker_buf(sh, wf, wb);

    while (!sh.stop_flag.load(std::memory_order_acquire)) {
        const uint32_t seq = sh.next_a_seq.fetch_add(1u, std::memory_order_relaxed);
        if (seq >= sh.cfg.max_a_polys) {
            sh.stop_flag.store(1u, std::memory_order_release);
            break;
        }
        const size_t a_id = sh.a_poly_count.fetch_add(1u, std::memory_order_relaxed);
        if (a_id >= sh.a_poly_cap) {
            sh.stop_flag.store(1u, std::memory_order_release);
            break;
        }
        a_poly_rec &ap = sh.a_polys[a_id];
        const uint64_t t0 = sh.prof_enabled ? machine::cycles() : 0u;
        const bool ok_a = init_a_poly(sh, seq, ap, wb);
        if (sh.prof_enabled) sh.prof_poly_cycles.fetch_add(machine::cycles() - t0, std::memory_order_relaxed);
        if (!ok_a) continue;
        sieve_a_poly(sh, uint32_t(a_id), wb);
    }
}

size_t siqs_room_for_bits(uint32_t max_kn_bits, const siqs_params &params, unsigned team_width) noexcept {
    if (max_kn_bits == 0) return 4096u;
    if (team_width == 0) team_width = 1u;

    // Build a synthetic worst-case k*N of `max_kn_bits` bits to quote exact upper-bound bytes.
    core::limb mock_kn[kMaxLimbs]{};
    const uint32_t clamped_bits = max_kn_bits <= (kMaxLimbs * 64u) ? max_kn_bits : (kMaxLimbs * 64u);
    const size_t top_w = (clamped_bits - 1u) >> 6;
    mock_kn[top_w] = 1ull << ((clamped_bits - 1u) & 63u);
    mock_kn[0] |= 1ull;

    const resolved_config cfg = choose_siqs_config(mock_kn, top_w + 1u, params);
    const size_t fb_n = cfg.fb_size;
    const size_t fb_pad = (fb_n + 31u) & ~size_t(31u);
    const size_t med_pad = ((fb_n < 3552u ? fb_n : 3552u) + 31u) & ~size_t(31u);
    const size_t max_rels = cfg.max_rels;
    const size_t max_fb_ids = max_rels * 28u;
    const size_t max_a_polys = cfg.max_a_polys;

    // Persistent allocations kept across sieve + filter + LA + sqrt
    size_t persist_b = 0;
    persist_b += fb_pad * (sizeof(uint32_t) * 3u + sizeof(uint64_t) + sizeof(uint8_t)) +
                 med_pad * sizeof(uint16_t) * 2u + 4096u;  // FB SoA + 16-bit Hensel resieve tables
    persist_b += max_a_polys * sizeof(a_poly_rec) + 4096u;
    persist_b += max_rels * sizeof(relation_rec) + max_fb_ids * sizeof(uint32_t) + 4096u;
    persist_b += siqs_shared::kSeenWords * sizeof(std::atomic<uint64_t>) + 4096u;

    // Peak Phase A (Sieving): team_width * worker_buf_bytes
    siqs_shared mock_sh{};
    mock_sh.cfg = cfg;
    mock_sh.cfg.a_factors = kMaxAFactors;
    mock_sh.cfg.med_end = uint32_t(fb_n < 3552u ? fb_n : 3552u);
    mock_sh.fb.size = cfg.fb_size;
    mock_sh.fb.padded_size = uint32_t(fb_pad);
    mock_sh.fb.med_pad = uint32_t(med_pad);
    mock_sh.fb.num_slices = cfg.fb_size > 1000u ? ((cfg.fb_size - 1000u + kSlicePrimes - 1u) / kSlicePrimes + 4u) : 0u;
    if (mock_sh.fb.num_slices > kMaxSlices) mock_sh.fb.num_slices = kMaxSlices;
    const size_t sieve_phase_b = size_t(team_width) * worker_buf_bytes(mock_sh) + size_t(team_width) * sizeof(frame) + 65536u;

    // Peak Phase B (Filter + Lanczos + Sqrt): reuses sieve phase scratch!
    size_t filt_p = 0, filt_s = 0;
    filter_bytes(max_rels, cfg.fb_size, max_fb_ids, filt_p, filt_s);
    const uint32_t est_mat_n = cfg.fb_size + cfg.target_excess + 512u;
    const size_t la_b = gf2_lanczos_bytes(est_mat_n, est_mat_n) + size_t(est_mat_n) * sizeof(uint64_t) +
                        max_rels * sizeof(uint64_t) * 2u + 65536u;
    const size_t post_phase_b = filt_p + (filt_s > la_b ? filt_s : la_b) + 262144u;

    // Peak FB prime_sieve scratch (tiny compared to post_phase_b, include safety margin)
    const size_t fb_init_b = fb_n * 32u + 4194304u;

    size_t peak = sieve_phase_b;
    if (post_phase_b > peak) peak = post_phase_b;
    if (fb_init_b > peak) peak = fb_init_b;

    return persist_b + peak + 1048576u;
}

}  // namespace

size_t siqs_bytes(size_t nm, const siqs_params &params, unsigned team_width) noexcept {
    if (nm == 0) return 4096u;
    const size_t n_clamped = nm <= core::mont::max_limbs ? nm : core::mont::max_limbs;
    return siqs_room_for_bits(uint32_t(n_clamped * 64u + 8u), params, team_width) + 64u;
}

size_t siqs_bytes(const core::limb *n, size_t nm, const siqs_params &params, unsigned team_width) noexcept {
    while (nm > 0 && n[nm - 1] == 0) --nm;
    if (nm == 0) return 4096u;
    if (nm > core::mont::max_limbs) nm = core::mont::max_limbs;
    const uint32_t bits = uint32_t((nm - 1u) * 64u + (64u - unsigned(__builtin_clzll(n[nm - 1]))));
    return siqs_room_for_bits(bits + 8u, params, team_width) + 64u;
}

status siqs_run(const exec &e, const core::limb *n, size_t nm, const siqs_params &params, core::limb *factor_out,
                factor_result &out, siqs_stats *stats, const plan::tuning &tu) noexcept {
    out = {};
    if (stats) *stats = {};

    while (nm > 0 && n[nm - 1] == 0) --nm;
    if (nm == 0 || (nm == 1 && n[0] <= 3u)) return ok_status();

    // Even input: immediate factor 2
    if ((n[0] & 1u) == 0u) {
        factor_out[0] = 2u;
        out.found = true;
        out.factor_limbs = 1u;
        out.stage = 1;
        return ok_status();
    }

    if (nm > core::mont::max_limbs) return status{code::unsupported, subject::size_limit};

    // Quick perfect-power & primality guards (< 0.05 ms)
    {
        frame_scope psc(e.stack);
        bool is_pp = false;
        core::limb base[core::mont::max_limbs]{};
        size_t bn = 0;
        uint64_t exp_out = 0;
        status st = plan::is_perfect_power_one(e, is_pp, base, &bn, &exp_out, n, nm, tu);
        if (!st.ok()) return st;
        if (is_pp && bn > 0) {
            std::memcpy(factor_out, base, bn * sizeof(core::limb));
            out.found = true;
            out.factor_limbs = bn;
            out.stage = 1;
            return ok_status();
        }
        bool is_p = false;
        st = plan::is_prime_one(e, is_p, nullptr, n, nm, tu);
        if (!st.ok()) return st;
        if (is_p) return ok_status();
    }

    // Check multiplier & small prime trial division <= 283
    uint32_t direct_p = 0;
    const uint32_t mult = choose_multiplier(n, nm, direct_p);
    if (direct_p != 0u) {
        if (nm > 1u || direct_p < n[0]) {
            factor_out[0] = direct_p;
            out.found = true;
            out.factor_limbs = 1u;
            out.stage = 1;
        }
        return ok_status();
    }

    const unsigned W = (e.team.t && e.team.width > 1u) ? e.team.width : 1u;
    const uint32_t n_bits = uint32_t((nm - 1u) * 64u + (64u - unsigned(__builtin_clzll(n[nm - 1]))));
    const size_t need_bytes = siqs_room_for_bits(n_bits, params, W);
    if (e.stack.room() < need_bytes)
        return status{code::insufficient, subject::memory_bytes, 0, need_bytes, e.stack.room()};

    core::limb kn_limbs[kMaxLimbs]{};
    const size_t knn = umul_u64(kn_limbs, n, nm, mult);

    frame_scope top_scope(e.stack);
    siqs_shared sh{};
    sh.n = n;
    sh.nm = nm;
    sh.multiplier = mult;
    sh.seed = params.seed ? params.seed : 0x51a57001ull;
    sh.prof_enabled = (stats != nullptr);
    sh.kn.set_limbs(kn_limbs, knn, false);

    sh.cfg = choose_siqs_config(n, nm, params);
    sh.cfg.use_q2 = ((sh.kn.d[0] & 7u) == 1u);

    // Reserve persistent frame region for FB, A-polys, relation pool, and lp_seen
    // Carve FB + pools directly from e.stack; leave remaining room for sieve/filter/LA phases.
    const uint64_t t_fb0 = machine::cycles();
    status st = build_factor_base(sh, e.stack, e, direct_p);
    if (stats) stats->fb_cycles = machine::cycles() - t_fb0;
    if (!st.ok()) return st;
    if (direct_p != 0u) {
        if (nm > 1u || direct_p < n[0]) {
            factor_out[0] = direct_p;
            out.found = true;
            out.factor_limbs = 1u;
            out.stage = 1;
        }
        return ok_status();
    }

    sh.a_poly_cap = sh.cfg.max_a_polys;
    sh.a_polys = e.stack.take<a_poly_rec>(sh.a_poly_cap);
    sh.pool.init(e.stack, sh.cfg.max_rels, size_t(sh.cfg.max_rels) * 28u);
    sh.lp_seen = e.stack.take<std::atomic<uint64_t>>(siqs_shared::kSeenWords);
    for (uint32_t i = 0; i < siqs_shared::kSeenWords; ++i) sh.lp_seen[i].store(0, std::memory_order_relaxed);

    if (stats) {
        stats->multiplier = mult;
        stats->fb_size = sh.fb.size;
        stats->sieve_half = sh.cfg.sieve_half;
        stats->used_q2 = sh.cfg.use_q2;
    }

    // Initial estimated-relation stopping target calibrated to the split 1LP/2LP cycle estimator so
    // round 0 triggers right near percolation (~98-102%) with minimal overshoot and 1-2 filter rounds.
    uint32_t target_est = sh.cfg.use_dlp ? (sh.fb.size + sh.cfg.target_excess)
                                         : (sh.fb.size + sh.cfg.target_excess + sh.fb.size / 20u);
    sh.target_est_rels.store(target_est, std::memory_order_release);

    const size_t wbytes = worker_buf_bytes(sh);
    uint32_t total_deps_tried = 0;

    for (int round = 0; round < 64; ++round) {
        // Phase A: Parallel sieving on `e.team` (worker buffers reclaimed automatically at end of scope!)
        {
            const uint64_t t_s0 = machine::cycles();
            frame_scope sieve_sc(e.stack);
            frame *rframes = e.stack.take<frame>(W);
            for (unsigned r = 0; r < W; ++r) rframes[r] = e.stack.sub(wbytes);
            sh.stop_flag.store(0u, std::memory_order_release);
            sieve_team_ctx tctx{&sh, rframes};
            if (W > 1u) {
                team_run(e.team, sieve_worker_fn, &tctx);
            } else {
                sieve_worker_fn(&tctx, 0, 1);
            }
            if (stats) stats->sieve_cycles += machine::cycles() - t_s0;
        }

        // Check lucky direct factor from Q(x) == 0
        if (sh.direct_factor_found.load(std::memory_order_acquire)) {
            std::memcpy(factor_out, sh.direct_factor, sh.direct_factor_n * sizeof(core::limb));
            out.found = true;
            out.factor_limbs = sh.direct_factor_n;
            out.stage = 1;
            break;
        }

        const size_t nrels = sh.pool.size();
        if (nrels == 0) break;

        // Phase B: Unified Purge + Markowitz Merge -> GF(2) Block Lanczos -> Square Root
        {
            frame_scope post_sc(e.stack);
            relation_source_view src{};
            src.rels = sh.pool.rels;
            src.fb_ids = sh.pool.fb_ids;
            src.num_rels = nrels;
            src.fb_size = sh.fb.size;
            src.extra_fb_cb = siqs_extra_fb_cb;
            src.extra_fb_ctx = &sh;

            size_t filt_p = 0, filt_s = 0;
            filter_bytes(nrels, sh.fb.size, sh.pool.fb_id_count.load(std::memory_order_relaxed), filt_p, filt_s);
            const size_t avail = e.stack.room();
            const size_t p_room = (filt_p + 65536u < avail) ? (filt_p + 65536u) : (avail / 2u);
            frame persist_f = e.stack.sub(p_room);
            frame scratch_f = e.stack;

            filter_params fparams{};
            fparams.target_excess = sh.cfg.target_excess;
            fparams.max_merge_deg = 8u;
            fparams.target_avg_weight = 56u;
            fparams.max_dense_rows = 64u;

            filter_result fres{};
            const uint64_t t_f0 = machine::cycles();
            st = filter_run_mt(src, fparams, e.team, persist_f, scratch_f, fres);
            if (stats) stats->filter_cycles += machine::cycles() - t_f0;
            if (!st.ok()) return st;

            if (fres.enough_relations && fres.merged_cols >= fres.merged_rows + 8u) {
                // Reclaim filter scratch and run Block Lanczos + Sqrt!
                const size_t ncols = fres.merged_cols;
                uint64_t *col_deps = scratch_f.take<uint64_t>(ncols);
                uint64_t *orig_parity = scratch_f.take<uint64_t>(nrels);

                gf2_solve_result la_res{};
                exec la_exec{scratch_f, e.team};
                const uint64_t t_la0 = machine::cycles();
                st = gf2_block_lanczos(fres.matrix, la_exec, col_deps, la_res, sh.seed ^ uint64_t(round));
                if (stats) stats->la_cycles += machine::cycles() - t_la0;
                if (!st.ok()) return st;

                if (stats) {
                    stats->matrix_rows = fres.merged_rows;
                    stats->matrix_cols = fres.merged_cols;
                    stats->lanczos_iters = la_res.iterations;
                    stats->deps_found = la_res.num_deps;
                }

                if (la_res.num_deps > 0) {
                    const uint64_t t_sq0 = machine::cycles();
                    filter_expand_deps(fres, col_deps, nrels, orig_parity, scratch_f);
                    uint32_t dtried = 0;
                    exec sq_exec{scratch_f, e.team};
                    st = extract_factor_from_deps(sh, orig_parity, la_res.num_deps, sq_exec, factor_out, out, dtried, tu);
                    if (stats) stats->sqrt_cycles += machine::cycles() - t_sq0;
                    if (!st.ok()) return st;
                    total_deps_tried += dtried;
                    if (out.found) break;
                }
            }

            // Not enough purged relations yet (or rare all-trivial deps): compute exact shortfall and resume sieving!
            if (sh.next_a_seq.load(std::memory_order_relaxed) >= sh.cfg.max_a_polys || nrels + 64u >= sh.pool.rel_cap) {
                break;
            }
            uint32_t deficit = sh.cfg.target_excess + 64u;
            if (!fres.enough_relations) {
                if (fres.purged_rels == 0u) {
                    // Below giant-component percolation threshold: advance decisively instead of tiny increments.
                    deficit = sh.fb.size / 7u + sh.cfg.target_excess + 64u;
                } else if (fres.purged_cols >= fres.purged_rels) {
                    deficit = (fres.purged_cols - fres.purged_rels) + sh.cfg.target_excess + 64u;
                }
            }
            const uint32_t cur_est = sh.est_cycles.load(std::memory_order_relaxed);
            uint32_t add = sh.cfg.use_dlp ? ((deficit * 3u) / 4u + 64u) : (deficit + deficit / 4u);
            if (add < 64u) add = 64u;
            sh.target_est_rels.store(cur_est + add, std::memory_order_release);
        }
    }

    if (stats) {
        stats->a_polys = uint32_t(sh.a_poly_count.load(std::memory_order_relaxed));
        stats->b_polys = sh.total_b_polys.load(std::memory_order_relaxed);
        stats->full_rels = sh.full_rels.load(std::memory_order_relaxed);
        stats->lp1_rels = sh.lp1_rels.load(std::memory_order_relaxed);
        stats->lp2_rels = sh.lp2_rels.load(std::memory_order_relaxed);
        stats->deps_tried = total_deps_tried;
        stats->sieve_poly_cycles = sh.prof_poly_cycles.load(std::memory_order_relaxed);
        stats->sieve_med_cycles = sh.prof_med_cycles.load(std::memory_order_relaxed);
        stats->sieve_large_cycles = sh.prof_large_cycles.load(std::memory_order_relaxed);
        stats->sieve_tdiv_cycles = sh.prof_tdiv_cycles.load(std::memory_order_relaxed);
    }
    out.curves_run = uint32_t(sh.total_b_polys.load(std::memory_order_relaxed));
    return ok_status();
}

}  // namespace sbn4::factor
