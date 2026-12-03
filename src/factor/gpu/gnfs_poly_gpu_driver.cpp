// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host-side GPU Stage-1 Kleinjung (2008) polynomial selection driver.
// Overlaps 2-slot async GPU P0/P1/P2 collision batches with parallel CPU match reconstruction & Stage-2 BKVZ ropt.
// Never includes <hip/...> or <cuda...>; zero heap allocation, zero TLS (contract 01).
#include "factor/gpu/gnfs_poly_gpu.hpp"
#include "common/algo.hpp"
#include "factor/gpu/gnfs_poly_gpu_ops.hpp"
#include "nt/word.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>

namespace sbn4::factor {
namespace {

using namespace sbn4::factor::gnfs;

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline uint32_t mont_pinv32(uint32_t m) noexcept {
    uint32_t inv = m;
    for (int i = 0; i < 4; ++i) inv *= 2u - m * inv;
    return 0u - inv;
}

uint32_t build_odd_primes_range(uint32_t lo, uint32_t hi, uint32_t *out, uint32_t cap) noexcept {
    if (lo > hi || cap == 0u) return 0u;
    uint32_t p = (lo < 3u) ? 3u : (lo | 1u);
    uint32_t cnt = 0u;
    for (; p <= hi && cnt < cap; p += 2u) {
        if (nt::is_prime(p)) out[cnt++] = p;
    }
    return cnt;
}

uint32_t build_congruent_primes(uint32_t lo, uint32_t hi, uint32_t deg, uint32_t *out, uint32_t cap) noexcept {
    if (lo > hi || cap == 0u || deg < 2u) return 0u;
    const uint32_t step = (deg & 1u) ? (2u * deg) : deg;
    uint32_t p = lo;
    if (p < step + 1u) p = step + 1u;
    const uint32_t rem = (p - 1u) % step;
    if (rem != 0u) p += step - rem;
    uint32_t cnt = 0u;
    for (; p <= hi && cnt < cap; p += step) {
        if (nt::is_prime(p)) out[cnt++] = p;
    }
    return cnt;
}

void fill_prime_meta(uint32_t p, uint32_t deg, const sbig &sb_N, gnfs_poly_prime_meta &pm) noexcept {
    pm = {};
    const uint32_t p2 = p * p;
    pm.p = p;
    pm.p2 = p2;
    pm.p_pinv = mont_pinv32(p);
    pm.p_r1 = uint32_t((1ull << 32u) % p);
    pm.p_r2 = uint32_t((uint64_t(pm.p_r1) * uint64_t(pm.p_r1)) % p);
    pm.p2_pinv = mont_pinv32(p2);
    pm.p2_r1 = uint32_t((1ull << 32u) % p2);
    pm.p2_r2 = uint32_t((nt::u128(pm.p2_r1) * nt::u128(pm.p2_r1)) % p2);
    pm.n_mod_p = uint32_t(sbig_mod_u64(sb_N, p));
    pm.n_mod_p2 = uint32_t(sbig_mod_u64(sb_N, p2));
    pm.zeta = 1u;

    if (deg == 3u || deg == 5u) {
        if ((p - 1u) % deg != 0u) {
            pm.mode = 0u;
            pm.e_root = uint32_t(nt::invmod_u64(deg, p - 1u));
        } else {
            uint32_t t = p - 1u;
            uint16_t s = 0u;
            while (t % deg == 0u) {
                t /= deg;
                ++s;
            }
            uint64_t g = 2u;
            while (nt::powmod(g, (p - 1u) / deg, p) == 1u) ++g;
            const uint64_t c = nt::powmod(g, t, p);
            uint32_t d_sm1 = 1u;
            for (uint16_t i = 1u; i < s; ++i) d_sm1 *= deg;
            pm.zeta = uint32_t(nt::powmod(c, d_sm1, p));
            const uint32_t tinv = uint32_t(nt::invmod_u64(t % deg, deg));
            uint32_t k = (deg - tinv) % deg;
            if (k == 0u) k = deg;
            pm.e_root = (k * t + 1u) / deg;
            pm.kt_exp = k * t;
            pm.nrr_t_m = uint32_t((c * uint64_t(pm.p_r1)) % p);
            pm.s_exp = s;
            pm.mode = (s <= 1u) ? 1u : 2u;
        }
    } else {
        // deg == 4
        if ((p & 3u) == 3u) {
            pm.mode = 3u;
            pm.e_root = (p + 1u) >> 2u;
        } else {
            uint32_t t = p - 1u;
            uint16_t s = 0u;
            while ((t & 1u) == 0u) {
                t >>= 1u;
                ++s;
            }
            uint64_t g = 2u;
            while (nt::powmod(g, (p - 1u) >> 1u, p) == 1u) ++g;
            const uint64_t c = nt::powmod(g, t, p);
            pm.zeta = uint32_t(nt::powmod(c, 1ull << (s - 2u), p));
            pm.e_root = (t + 1u) >> 1u;
            pm.kt_exp = t;
            pm.nrr_t_m = uint32_t((c * uint64_t(pm.p_r1)) % p);
            pm.s_exp = s;
            pm.mode = 4u;
        }
    }
}

struct poly_gpu_slot {
    gnfs_poly_gpu_batch_dev bt{};
    gnfs_poly_ad_desc *h_ads = nullptr;
    uint32_t *h_match_hdr = nullptr;
    gnfs_poly_match_rec *h_matches = nullptr;
    uint32_t *h_n_jobs = nullptr;
    sbig *h_ntilde = nullptr;  // borrowed from e.stack
    sbig *h_m0 = nullptr;      // borrowed from e.stack
    gpu::event_t ev_t0 = nullptr;
    gpu::event_t ev_t1 = nullptr;
    gpu::event_t ev_done = nullptr;
    bool unified = false;
    bool in_flight = false;
    uint32_t ad_cnt = 0u;

    void release() noexcept {
        if (ev_t0) {
            gpu::event_destroy(ev_t0);
            ev_t0 = nullptr;
        }
        if (ev_t1) {
            gpu::event_destroy(ev_t1);
            ev_t1 = nullptr;
        }
        if (ev_done) {
            gpu::event_destroy(ev_done);
            ev_done = nullptr;
        }
        if (bt.d_jobs) gpu::free_device(bt.d_jobs);
        if (bt.d_job_nroots) gpu::free_device(bt.d_job_nroots);
        if (bt.d_roots) gpu::free_device(bt.d_roots);
        if (bt.d_crt32) gpu::free_device(bt.d_crt32);
        if (unified) {
            if (bt.d_ads) gpu::free_unified(bt.d_ads);
            if (bt.d_n_jobs) gpu::free_unified(bt.d_n_jobs);
            if (bt.d_match_hdr) gpu::free_unified(bt.d_match_hdr);
            if (bt.d_matches) gpu::free_unified(bt.d_matches);
        } else {
            if (bt.d_ads) gpu::free_device(bt.d_ads);
            if (bt.d_n_jobs) gpu::free_device(bt.d_n_jobs);
            if (bt.d_match_hdr) gpu::free_device(bt.d_match_hdr);
            if (bt.d_matches) gpu::free_device(bt.d_matches);
            if (h_ads) gpu::free_host_pinned(h_ads);
            if (h_n_jobs) gpu::free_host_pinned(h_n_jobs);
            if (h_match_hdr) gpu::free_host_pinned(h_match_hdr);
            if (h_matches) gpu::free_host_pinned(h_matches);
        }
        bt = {};
        h_ads = nullptr;
        h_n_jobs = nullptr;
        h_match_hdr = nullptr;
        h_matches = nullptr;
        in_flight = false;
    }

    status init(uint32_t ad_cap, uint32_t max_jobs, uint32_t max_prefs, uint32_t k_cap, uint32_t deg,
                uint32_t root_stride, uint32_t match_cap, bool is_unified, bool enable_timing) noexcept {
        release();
        unified = is_unified;
        bt.max_jobs = max_jobs;
        bt.max_prefs = max_prefs;
        bt.root_stride = root_stride;
        bt.match_cap = match_cap;

        status s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_jobs), size_t(max_jobs) * sizeof(gnfs_poly_job));
        if (!s.ok()) return s;
        s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_job_nroots), size_t(max_jobs) * sizeof(uint32_t));
        if (!s.ok()) return s;
        s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_roots),
                              size_t(max_jobs) * size_t(root_stride) * sizeof(gnfs_poly_root_entry));
        if (!s.ok()) return s;
        const size_t crt_elems = size_t(max_jobs) * size_t(k_cap * deg) * size_t(root_stride);
        s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_crt32), crt_elems * sizeof(uint32_t));
        if (!s.ok()) return s;

        if (unified) {
            s = gpu::alloc_unified(reinterpret_cast<void **>(&bt.d_ads), size_t(ad_cap) * sizeof(gnfs_poly_ad_desc));
            if (!s.ok()) return s;
            s = gpu::alloc_unified(reinterpret_cast<void **>(&bt.d_n_jobs), sizeof(uint32_t));
            if (!s.ok()) return s;
            s = gpu::alloc_unified(reinterpret_cast<void **>(&bt.d_match_hdr), 4u * sizeof(uint32_t));
            if (!s.ok()) return s;
            s = gpu::alloc_unified(reinterpret_cast<void **>(&bt.d_matches),
                                   size_t(match_cap) * sizeof(gnfs_poly_match_rec));
            if (!s.ok()) return s;
            h_ads = bt.d_ads;
            h_n_jobs = bt.d_n_jobs;
            h_match_hdr = bt.d_match_hdr;
            h_matches = bt.d_matches;
        } else {
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_ads), size_t(ad_cap) * sizeof(gnfs_poly_ad_desc));
            if (!s.ok()) return s;
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_n_jobs), sizeof(uint32_t));
            if (!s.ok()) return s;
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_match_hdr), 4u * sizeof(uint32_t));
            if (!s.ok()) return s;
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_matches),
                                  size_t(match_cap) * sizeof(gnfs_poly_match_rec));
            if (!s.ok()) return s;

            s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_ads), size_t(ad_cap) * sizeof(gnfs_poly_ad_desc));
            if (!s.ok()) return s;
            s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_n_jobs), sizeof(uint32_t));
            if (!s.ok()) return s;
            s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_match_hdr), 4u * sizeof(uint32_t));
            if (!s.ok()) return s;
            s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_matches),
                                       size_t(match_cap) * sizeof(gnfs_poly_match_rec));
            if (!s.ok()) return s;
        }

        s = gpu::event_create_fast(ev_done);
        if (!s.ok()) return s;
        if (enable_timing) {
            s = gpu::event_create(ev_t0);
            if (!s.ok()) return s;
            s = gpu::event_create(ev_t1);
            if (!s.ok()) return s;
        }
        return ok_status();
    }
};

}  // namespace

status gnfs_poly_select_gpu(const exec &e, const core::limb *N, size_t nm, const poly_select_params &params,
                            const gnfs_poly_gpu_params &gp, gnfs_poly &best_out, poly_select_stats *stats,
                            gnfs_poly_gpu_stats *gstats, bool *found_factor, core::limb *factor_out,
                            size_t *factor_limbs) noexcept {
    if (stats) *stats = {};
    if (gstats) *gstats = {};
    if (found_factor) *found_factor = false;

    const double t_total_0 = now_ms();

    sbig sb_N;
    sb_N.set_limbs(N, nm, false);
    const uint32_t nbits = sbig_bitlen(sb_N);
    const double ndigits = double(nbits) * 0.3010299956639812;

    uint32_t deg = params.degree;
    if (deg == 0u) {
        if (ndigits < 65.0)
            deg = 3u;
        else if (ndigits < 108.0)
            deg = 4u;
        else
            deg = 5u;
    }

    // Fallback cleanly to pure CPU for unsupported degrees or disabled Kleinjung.
    if (!params.enable_kleinjung || deg < 3u || deg > 5u) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }

    gpu::device_info dev{};
    status s = gpu::query_device(gp.device_id, dev);
    if (!s.ok()) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }
    s = gpu::set_device(gp.device_id);
    if (!s.ok()) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }

    // Determine Stage-1 prime range [P_lo, P_hi] (keep P_hi <= 46340 so p^2 < 2^31 for pure 32-bit Mont32!).
    // With GPU running 20x-50x faster than CPU, ad_step = 60 (CADO-NFS INCR = 60) searches 3.5x richer smooth ad;
    // for RSA-145..165 (ndigits >= 142), ad_step = 420 (2^2*3*5*7) gains a guaranteed p=7 projective root and
    // sweeps the optimal ad in [100M, 1.8B] band while P_lo = 23170 (P_hi = 46340) maximizes p1*p2 by +34%!
    const bool deep = (params.ropt_effort >= 2u);
    const uint32_t ad_step = params.ad_step ? params.ad_step : ((deep && ndigits >= 142.0) ? 420u : 60u);
    const uint32_t ad_lo = params.ad_min ? params.ad_min : ad_step;

    uint32_t P_lo = 1500u;
    if (params.kleinjung_p_max > 0u) {
        P_lo = params.kleinjung_p_max / 2u;
    } else if (!deep) {
        P_lo = (ndigits >= 90.0) ? 5000u : ((ndigits >= 75.0) ? 2500u : 1200u);
    } else if (ndigits >= 142.0) {
        P_lo = 23170u;
    } else if (ndigits >= 125.0) {
        P_lo = 20000u;
    } else if (ndigits >= 105.0) {
        P_lo = 16000u;
    } else if (ndigits >= 95.0) {
        P_lo = 10000u;
    } else if (ndigits >= 85.0) {
        P_lo = 8000u;
    } else if (ndigits >= 75.0) {
        P_lo = 5000u;
    } else if (ndigits >= 65.0) {
        P_lo = 3000u;
    } else {
        P_lo = 1500u;
    }
    if (P_lo < 250u) P_lo = 250u;
    if (P_lo > 23170u) P_lo = 23170u;
    const uint32_t P_hi = P_lo * 2u;
    if (P_hi > 46340u) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }

    // GPU-scaled Stage-1 search depth (honors explicit ad_max override verbatim!).
    const bool high_sm = (dev.multiprocessors >= 96u);
    uint32_t mult_ad = 64u;
    uint32_t q_per_ad = gp.q_per_ad;
    if (!deep) {
        mult_ad = (ndigits >= 90.0) ? 400u : ((ndigits >= 75.0) ? 160u : 64u);
        if (q_per_ad == 0u) q_per_ad = 1u;
    } else if (ndigits >= 142.0) {
        // Dedicated RSA-145..RSA-165 depth tier:
        //   ropt=2: fast sanity (~15s on 4090)
        //   ropt=3: production 150d search (ad_max=96M, q_per_ad=3, ~1.5 min on 4090)
        //   ropt=4: deep 150d+ search (ad_max=240M, q_per_ad=3, ~3.8 min on 4090 -> E >= 1.05e-10!)
        if (params.ropt_effort >= 4u) {
            mult_ad = high_sm ? 4000000u : 1500000u;
            if (q_per_ad == 0u) q_per_ad = high_sm ? 3u : 2u;
        } else if (params.ropt_effort >= 3u) {
            mult_ad = high_sm ? 1600000u : 600000u;
            if (q_per_ad == 0u) q_per_ad = high_sm ? 3u : 2u;
        } else {
            mult_ad = high_sm ? 400000u : 250000u;
            if (q_per_ad == 0u) q_per_ad = high_sm ? 2u : 1u;
        }
    } else if (ndigits >= 125.0) {
        mult_ad = (params.ropt_effort >= 3u) ? (high_sm ? 400000u : 250000u) : 120000u;
        if (q_per_ad == 0u) q_per_ad = (params.ropt_effort >= 3u) ? (high_sm ? 2u : 1u) : 1u;
    } else if (ndigits >= 115.0) {
        mult_ad = (params.ropt_effort >= 3u) ? 160000u : 80000u;
        if (q_per_ad == 0u) q_per_ad = 1u;
    } else if (ndigits >= 105.0) {
        mult_ad = (params.ropt_effort >= 3u) ? 80000u : 40000u;
        if (q_per_ad == 0u) q_per_ad = 1u;
    } else if (ndigits >= 95.0) {
        mult_ad = (params.ropt_effort >= 3u) ? 30000u : 15000u;
        if (q_per_ad == 0u) q_per_ad = 2u;
    } else if (ndigits >= 85.0) {
        mult_ad = (params.ropt_effort >= 3u) ? 12000u : 6000u;
        if (q_per_ad == 0u) q_per_ad = 2u;
    } else if (ndigits >= 75.0) {
        mult_ad = (params.ropt_effort >= 3u) ? 5000u : 2500u;
        if (q_per_ad == 0u) q_per_ad = 2u;
    } else {
        mult_ad = (params.ropt_effort >= 3u) ? 1200u : 600u;
        if (q_per_ad == 0u) q_per_ad = 1u;
    }
    if (q_per_ad < 1u) q_per_ad = 1u;
    if (q_per_ad > 4u) q_per_ad = 4u;

    const uint64_t ad_hi_auto = uint64_t(ad_lo) + uint64_t(ad_step) * uint64_t(mult_ad > 0u ? (mult_ad - 1u) : 0u);
    const uint64_t ad_hi_cap = (ad_hi_auto > 3600000000ull) ? 3600000000ull : ad_hi_auto;
    const uint32_t ad_hi = params.ad_max ? params.ad_max : uint32_t(ad_hi_cap);
    const uint32_t n_ad_total = (ad_hi >= ad_lo) ? ((ad_hi - ad_lo) / ad_step + 1u) : 0u;
    if (n_ad_total == 0u) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }

    // Allocate Stage-1 top-K candidate pool in e.stack (zero heap).
    constexpr uint32_t kStackKeep = 32u;
    gnfs_poly top_local[kStackKeep];
    double sc_local[kStackKeep];
    frame_scope top_sc(e.stack);
    uint32_t max_keep = kStackKeep;
    gnfs_poly *top = top_local;
    double *top_score = sc_local;
    const uint32_t want_keep =
        (params.ropt_effort >= 4u && ndigits >= 142.0)
            ? 1536u
            : ((params.ropt_effort >= 3u && ndigits >= 142.0)
                   ? 1024u
                   : ((params.ropt_effort >= 3u) ? 512u : ((params.ropt_effort >= 2u) ? 256u : 32u)));
    if (want_keep > kStackKeep && e.stack.room() >= size_t(want_keep) * (sizeof(gnfs_poly) + sizeof(double)) + (4u << 20)) {
        top = e.stack.take<gnfs_poly>(want_keep);
        top_score = e.stack.take<double>(want_keep);
        max_keep = want_keep;
    }
    uint32_t n_top = 0u;
    uint32_t candidates_tested = 0u;

    // Seed with fast smooth Base-m candidates first (same Phase 1A as CPU).
    gnfs_poly_add_base_m_seeds(sb_N, deg, params, top, top_score, max_keep, n_top, candidates_tested);

    // Precompute prime table P in [P_lo, P_hi] and special-q pool in [5, min(P_lo-1, 2000)].
    const double t_setup_0 = now_ms();
    constexpr uint32_t kMaxP = 3072u;
    const size_t min_pre_bytes = size_t(kMaxP) * (sizeof(uint32_t) + sizeof(gnfs_poly_prime_meta) +
                                                  size_t(kPolyGpuMaxSqPool) * sizeof(uint32_t)) +
                                 65536u;
    if (e.stack.room() < min_pre_bytes) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }
    frame_scope gpu_work_sc(e.stack);
    uint32_t *p_tab = e.stack.take<uint32_t>(kMaxP);
    const uint32_t n_P = build_odd_primes_range(P_lo, P_hi, p_tab, kMaxP);
    if (n_P < 2u) {
        return gnfs_poly_stage2_finalize(e, N, nm, params, top, n_top, candidates_tested, best_out, stats,
                                         found_factor, factor_out, factor_limbs);
    }

    uint32_t sq_tab[kPolyGpuMaxSqPool];
    const uint32_t sq_hi = algo::min<uint32_t>(P_lo > 20u ? (P_lo - 1u) : 20u, 2000u);
    const uint32_t n_sq_pool = build_congruent_primes(5u, sq_hi, deg, sq_tab, kPolyGpuMaxSqPool);

    gnfs_poly_prime_meta *h_primes = e.stack.take<gnfs_poly_prime_meta>(n_P);
    for (uint32_t i = 0u; i < n_P; ++i) fill_prime_meta(p_tab[i], deg, sb_N, h_primes[i]);

    gnfs_poly_prime_meta h_sq[kPolyGpuMaxSqPool]{};
    for (uint32_t i = 0u; i < n_sq_pool; ++i) fill_prime_meta(sq_tab[i], deg, sb_N, h_sq[i]);

    uint32_t *h_sq_inv = nullptr;
    const size_t inv_cnt = (n_sq_pool > 0u) ? (size_t(n_sq_pool) * size_t(n_P)) : 1u;
    h_sq_inv = e.stack.take<uint32_t>(inv_cnt);
    for (uint32_t si = 0u; si < n_sq_pool; ++si) {
        const uint64_t q2 = uint64_t(h_sq[si].p2);
        uint32_t *row = h_sq_inv + size_t(si) * size_t(n_P);
        for (uint32_t pi = 0u; pi < n_P; ++pi) {
            const uint64_t p2 = uint64_t(h_primes[pi].p2);
            const uint64_t inv = nt::invmod_u64(q2 % p2, p2);
            row[pi] = uint32_t((nt::u128(inv) * nt::u128(h_primes[pi].p2_r1)) % p2);
        }
    }

    // Configure GPU context
    gnfs_poly_gpu_ctx_dev ctx{};
    ctx.deg = deg;
    ctx.d_pow_d = 1u;
    for (uint32_t j = 0u; j < deg; ++j) ctx.d_pow_d *= deg;
    ctx.n_P = n_P;
    ctx.n_sq_pool = n_sq_pool;
    ctx.umax = p_tab[n_P - 1u] * p_tab[n_P - 1u];
    ctx.k_cap = (deg <= 4u) ? 3u : 4u;
    ctx.k_prod_lim = (deg <= 4u) ? 64u : ((ndigits >= 142.0) ? 280u : ((ndigits >= 125.0) ? 200u : 125u));
    ctx.pos_iv_only = (deg >= 4u);
    ctx.enable_q1 = (deg <= 4u && ndigits < 85.0);
    ctx.ht_bits = (ctx.pos_iv_only ? (n_P > 1100u ? 13u : 12u) : (n_P > 600u ? 13u : 12u));
    ctx.p12_est = double(P_lo) * double(P_lo) * 2.25;
    ctx.l_max_d = (deg >= 5u) ? ((ndigits >= 142.0) ? 6.0e17 : ((ndigits >= 125.0) ? 2.5e17 : 8.0e16))
                              : ((ndigits >= 95.0) ? 1.0e15 : 1.0e14);

    // Upload static prime tables once
    s = gpu::alloc_device(reinterpret_cast<void **>(&ctx.d_primes), size_t(n_P) * sizeof(gnfs_poly_prime_meta));
    if (!s.ok()) return s;
    auto cleanup_ctx = [&]() noexcept {
        if (ctx.d_primes) gpu::free_device(ctx.d_primes);
        if (ctx.d_sq_pool) gpu::free_device(ctx.d_sq_pool);
        if (ctx.d_sq_inv_q2_m32) gpu::free_device(ctx.d_sq_inv_q2_m32);
        ctx.d_primes = nullptr;
        ctx.d_sq_pool = nullptr;
        ctx.d_sq_inv_q2_m32 = nullptr;
    };
    s = gpu::alloc_device(reinterpret_cast<void **>(&ctx.d_sq_pool),
                          size_t(n_sq_pool > 0u ? n_sq_pool : 1u) * sizeof(gnfs_poly_prime_meta));
    if (!s.ok()) {
        cleanup_ctx();
        return s;
    }
    s = gpu::alloc_device(reinterpret_cast<void **>(&ctx.d_sq_inv_q2_m32), inv_cnt * sizeof(uint32_t));
    if (!s.ok()) {
        cleanup_ctx();
        return s;
    }
    s = gpu::memcpy_h2d(ctx.d_primes, h_primes, size_t(n_P) * sizeof(gnfs_poly_prime_meta));
    if (s.ok() && n_sq_pool > 0u) {
        s = gpu::memcpy_h2d(ctx.d_sq_pool, h_sq, size_t(n_sq_pool) * sizeof(gnfs_poly_prime_meta));
    }
    if (s.ok() && n_sq_pool > 0u) {
        s = gpu::memcpy_h2d(ctx.d_sq_inv_q2_m32, h_sq_inv, inv_cnt * sizeof(uint32_t));
    }
    if (!s.ok()) {
        cleanup_ctx();
        return s;
    }

    // Batch sizing & 2-slot async ring
    uint32_t ad_batch = gp.ad_batch ? gp.ad_batch : (high_sm ? 128u : 64u);
    if (ad_batch > n_ad_total) ad_batch = n_ad_total;
    if (ad_batch < 1u) ad_batch = 1u;
    const uint32_t max_jobs = ad_batch * (q_per_ad + (ctx.enable_q1 ? 1u : 0u));
    uint32_t max_prefs = 1u;
    for (uint32_t t = 1u; t < ctx.k_cap; ++t) max_prefs *= deg;
    uint32_t root_stride = ((n_P * 5u) / 4u + 256u + 31u) & ~31u;
    if (root_stride > 8190u) root_stride = 8190u;
    const uint32_t match_cap = 65536u;
    const bool is_unified = dev.integrated_unified;

    // Ensure caller stack frame has enough headroom for host staging & per-worker top-K buffers.
    const unsigned nw = (e.team.t != nullptr && e.team.width > 1u) ? e.team.width : 1u;
    const uint32_t w_keep = algo::min<uint32_t>(max_keep, (params.ropt_effort >= 3u && ndigits >= 142.0) ? 192u : 96u);
    const size_t host_stage_bytes =
        size_t(4u) * size_t(ad_batch) * sizeof(sbig) +
        size_t(nw) * (size_t(w_keep) * (sizeof(gnfs_poly) + sizeof(double)) + 32u) + 65536u;
    if (e.stack.room() < host_stage_bytes) {
        cleanup_ctx();
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }

    gpu::stream_t st_gpu = nullptr;
    gpu::stream_t st_d2h = nullptr;
    s = gpu::stream_create(st_gpu);
    if (!s.ok()) {
        cleanup_ctx();
        return s;
    }
    if (!is_unified) {
        s = gpu::stream_create(st_d2h);
        if (!s.ok()) {
            gpu::stream_destroy(st_gpu);
            cleanup_ctx();
            return s;
        }
    }

    poly_gpu_slot slots[2]{};
    auto cleanup_all = [&]() noexcept {
        slots[0].release();
        slots[1].release();
        if (st_d2h) gpu::stream_destroy(st_d2h);
        if (st_gpu) gpu::stream_destroy(st_gpu);
        cleanup_ctx();
    };

    for (int sl = 0; sl < 2; ++sl) {
        s = slots[sl].init(ad_batch, max_jobs, max_prefs, ctx.k_cap, deg, root_stride, match_cap, is_unified,
                           gp.enable_timing);
        if (!s.ok()) {
            cleanup_all();
            return s;
        }
        slots[sl].h_ntilde = e.stack.take<sbig>(ad_batch);
        slots[sl].h_m0 = e.stack.take<sbig>(ad_batch);
    }

    const double setup_ms = now_ms() - t_setup_0;
    const double t_s1_0 = now_ms();

    // Per-worker CPU top-K buffers for parallel match draining
    gnfs_poly *w_top = e.stack.take<gnfs_poly>(size_t(nw) * w_keep);
    double *w_sc = e.stack.take<double>(size_t(nw) * w_keep);
    uint32_t *w_ntop = e.stack.take<uint32_t>(nw);
    uint32_t *w_tested = e.stack.take<uint32_t>(nw);
    uint64_t *w_bad_div = e.stack.take<uint64_t>(nw);
    std::memset(w_ntop, 0, size_t(nw) * sizeof(uint32_t));
    std::memset(w_tested, 0, size_t(nw) * sizeof(uint32_t));
    std::memset(w_bad_div, 0, size_t(nw) * sizeof(uint64_t));

    const gnfs_poly_gpu_ops &ops = gnfs_poly_gpu_default_ops();
    uint64_t total_jobs = 0ull;
    uint64_t total_raw_matches = 0ull;
    uint64_t total_match_ovf = 0ull;
    double total_gpu_ms = 0.0;
    double total_cpu_drain_ms = 0.0;

    auto prep_and_launch = [&](poly_gpu_slot &sl, uint32_t ad_start_idx, uint32_t cnt) noexcept -> status {
        sl.ad_cnt = cnt;
        sl.bt.n_ad = cnt;
        sl.bt.q_per_ad = q_per_ad;
        sl.bt.max_jobs = cnt * (q_per_ad + (ctx.enable_q1 ? 1u : 0u));

        // Parallel exact m0 prep on CPU (~0.05 ms for 128 ad!)
        if (nw > 1u && cnt >= 4u) {
            struct m0_ctx {
                const sbig *sb_N;
                uint32_t deg, ad_lo, ad_step, ad_start_idx, cnt;
                sbig *h_ntilde;
                sbig *h_m0;
                gnfs_poly_ad_desc *h_ads;
                std::atomic<uint32_t> next_i{0};
            } mctx{&sb_N, deg, ad_lo, ad_step, ad_start_idx, cnt, sl.h_ntilde, sl.h_m0, sl.h_ads, {0}};
            team_run(
                e.team,
                [](void *vp, unsigned /*rank*/, unsigned /*width*/) {
                    auto *c = static_cast<m0_ctx *>(vp);
                    for (;;) {
                        const uint32_t i = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                        if (i >= c->cnt) break;
                        const uint32_t ad = c->ad_lo + (c->ad_start_idx + i) * c->ad_step;
                        gnfs_poly_compute_m0(*c->sb_N, c->deg, ad, c->h_ntilde[i], c->h_m0[i]);
                        gnfs_poly_ad_desc desc{};
                        desc.ad = ad;
                        desc.m0_d = c->h_m0[i].to_double();
                        for (uint32_t w = 0u; w < 4u; ++w) desc.m0_w[w] = (w < c->h_m0[i].n) ? c->h_m0[i].w[w] : 0ull;
                        c->h_ads[i] = desc;
                    }
                },
                &mctx);
        } else {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t ad = ad_lo + (ad_start_idx + i) * ad_step;
                gnfs_poly_compute_m0(sb_N, deg, ad, sl.h_ntilde[i], sl.h_m0[i]);
                gnfs_poly_ad_desc desc{};
                desc.ad = ad;
                desc.m0_d = sl.h_m0[i].to_double();
                for (uint32_t w = 0u; w < 4u; ++w) desc.m0_w[w] = (w < sl.h_m0[i].n) ? sl.h_m0[i].w[w] : 0ull;
                sl.h_ads[i] = desc;
            }
        }

        status st = ok_status();
        if (!sl.unified) {
            st = gpu::memcpy_h2d(sl.bt.d_ads, sl.h_ads, size_t(cnt) * sizeof(gnfs_poly_ad_desc), st_gpu);
            if (!st.ok()) return st;
        }
        if (gp.enable_timing) (void)gpu::event_record(sl.ev_t0, st_gpu);
        st = ops.select_sq_jobs(ctx, sl.bt, st_gpu);
        if (!st.ok()) return st;
        st = ops.lift_roots_crt(ctx, sl.bt, st_gpu);
        if (!st.ok()) return st;
        st = ops.collide_ht(ctx, sl.bt, st_gpu);
        if (!st.ok()) return st;
        if (gp.enable_timing) (void)gpu::event_record(sl.ev_t1, st_gpu);

        // Keep st_gpu strictly free of D2H transfers on discrete GPUs: queueing D2H on st_gpu
        // causes head-of-line blocking on the single D2H copy engine against the previous slot's
        // st_d2h match readout, serializing GPU and CPU!
        st = gpu::event_record(sl.ev_done, st_gpu);
        if (!st.ok()) return st;
        (void)gpu::event_flush(sl.ev_done);
        sl.in_flight = true;
        return ok_status();
    };

    auto drain_slot = [&](poly_gpu_slot &sl) noexcept -> status {
        if (!sl.in_flight) return ok_status();
        status st = gpu::event_sync(sl.ev_done);
        sl.in_flight = false;
        if (!st.ok()) return st;

        if (gp.enable_timing) {
            float ms = 0.0f;
            if (gpu::event_elapsed_ms(ms, sl.ev_t0, sl.ev_t1).ok()) total_gpu_ms += double(ms);
        }

        if (!sl.unified) {
            st = gpu::memcpy_d2h(sl.h_n_jobs, sl.bt.d_n_jobs, sizeof(uint32_t), st_d2h);
            if (!st.ok()) return st;
            st = gpu::memcpy_d2h(sl.h_match_hdr, sl.bt.d_match_hdr, 4u * sizeof(uint32_t), st_d2h);
            if (!st.ok()) return st;
            st = gpu::stream_sync(st_d2h);
            if (!st.ok()) return st;
        }

        total_jobs += uint64_t(sl.h_n_jobs[0]);
        const uint32_t raw_m = sl.h_match_hdr[0];
        const uint32_t n_m = (raw_m < match_cap) ? raw_m : match_cap;
        total_raw_matches += uint64_t(n_m);
        total_match_ovf += uint64_t(sl.h_match_hdr[1] + sl.h_match_hdr[2] + sl.h_match_hdr[3]);
        if (n_m == 0u) return ok_status();

        if (!sl.unified) {
            st = gpu::memcpy_d2h(sl.h_matches, sl.bt.d_matches, size_t(n_m) * sizeof(gnfs_poly_match_rec), st_d2h);
            if (!st.ok()) return st;
            st = gpu::stream_sync(st_d2h);
            if (!st.ok()) return st;
        }

        const double t_c0 = now_ms();
        const bool large_c2_filter = (deg >= 5u && ndigits >= 115.0);

        if (nw > 1u && n_m >= 4u) {
            struct drain_ctx {
                const sbig *sb_N;
                const gnfs_poly_ad_desc *h_ads;
                const sbig *h_ntilde;
                const sbig *h_m0;
                const gnfs_poly_match_rec *matches;
                uint32_t n_m, deg, ropt_effort, w_keep;
                double l_max_d, B0, B1;
                bool large_c2_filter;
                gnfs_poly *w_top;
                double *w_sc;
                uint32_t *w_ntop;
                uint32_t *w_tested;
                uint64_t *w_bad_div;
                std::atomic<uint32_t> next_i{0};
            } dctx{&sb_N,           sl.h_ads, sl.h_ntilde, sl.h_m0,   sl.h_matches, n_m,     deg,
                   params.ropt_effort, w_keep,   ctx.l_max_d, params.B0, params.B1,    large_c2_filter, w_top,
                   w_sc,            w_ntop,   w_tested,    w_bad_div, {0}};
            team_run(
                e.team,
                [](void *vp, unsigned rank, unsigned /*width*/) {
                    auto *c = static_cast<drain_ctx *>(vp);
                    gnfs_poly *my_top = c->w_top + size_t(rank) * c->w_keep;
                    double *my_sc = c->w_sc + size_t(rank) * c->w_keep;
                    uint32_t &my_ntop = c->w_ntop[rank];
                    uint32_t &my_tested = c->w_tested[rank];
                    uint64_t &my_bad = c->w_bad_div[rank];
                    for (;;) {
                        const uint32_t mi = c->next_i.fetch_add(1u, std::memory_order_relaxed);
                        if (mi >= c->n_m) break;
                        const gnfs_poly_match_rec rec = c->matches[mi];
                        const uint32_t aidx = rec.ad_idx;
                        gnfs_poly cand;
                        double sc = 1e30;
                        bool bad_div = false;
                        const bool skip_c2 = c->large_c2_filter && (my_ntop >= c->w_keep);
                        const bool ok = gnfs_poly_eval_stage1_match(
                            *c->sb_N, c->deg, c->h_ads[aidx].ad, c->h_ntilde[aidx], c->h_m0[aidx], rec.p1, rec.p2,
                            int64_t(rec.iv), rec.q, rec.rq, c->l_max_d, c->ropt_effort, c->B0, c->B1, skip_c2, cand, sc,
                            &bad_div);
                        ++my_tested;
                        if (bad_div) ++my_bad;
                        if (ok && (my_ntop < c->w_keep || sc < my_sc[my_ntop - 1u])) {
                            uint32_t ins = (my_ntop < c->w_keep) ? my_ntop++ : (c->w_keep - 1u);
                            my_top[ins] = cand;
                            my_sc[ins] = sc;
                            while (ins > 0u && my_sc[ins] < my_sc[ins - 1u]) {
                                algo::swap(my_top[ins], my_top[ins - 1u]);
                                algo::swap(my_sc[ins], my_sc[ins - 1u]);
                                --ins;
                            }
                        }
                    }
                },
                &dctx);
        } else {
            for (uint32_t mi = 0u; mi < n_m; ++mi) {
                const gnfs_poly_match_rec rec = sl.h_matches[mi];
                const uint32_t aidx = rec.ad_idx;
                gnfs_poly cand;
                double sc = 1e30;
                bool bad_div = false;
                const bool skip_c2 = large_c2_filter && (w_ntop[0] >= w_keep);
                const bool ok = gnfs_poly_eval_stage1_match(
                    sb_N, deg, sl.h_ads[aidx].ad, sl.h_ntilde[aidx], sl.h_m0[aidx], rec.p1, rec.p2, int64_t(rec.iv),
                    rec.q, rec.rq, ctx.l_max_d, params.ropt_effort, params.B0, params.B1, skip_c2, cand, sc, &bad_div);
                ++w_tested[0];
                if (bad_div) ++w_bad_div[0];
                if (ok && (w_ntop[0] < w_keep || sc < w_sc[w_ntop[0] - 1u])) {
                    uint32_t ins = (w_ntop[0] < w_keep) ? w_ntop[0]++ : (w_keep - 1u);
                    w_top[ins] = cand;
                    w_sc[ins] = sc;
                    while (ins > 0u && w_sc[ins] < w_sc[ins - 1u]) {
                        algo::swap(w_top[ins], w_top[ins - 1u]);
                        algo::swap(w_sc[ins], w_sc[ins - 1u]);
                        --ins;
                    }
                }
            }
        }
        total_cpu_drain_ms += now_ms() - t_c0;
        return ok_status();
    };

    // Stream all ad batches through the 2-slot async ring!
    uint32_t ad_pos = 0u;
    int cur = 0;
    while (ad_pos < n_ad_total) {
        const uint32_t cnt = algo::min<uint32_t>(ad_batch, n_ad_total - ad_pos);
        // Launch current slot BEFORE draining previous slot so GPU & CPU overlap 100%!
        if (slots[cur].in_flight) {
            s = drain_slot(slots[cur]);
            if (!s.ok()) {
                cleanup_all();
                return s;
            }
        }
        s = prep_and_launch(slots[cur], ad_pos, cnt);
        if (!s.ok()) {
            cleanup_all();
            return s;
        }
        ad_pos += cnt;
        cur ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        s = drain_slot(slots[(cur + i) & 1]);
        if (!s.ok()) {
            cleanup_all();
            return s;
        }
    }

    cleanup_all();

    // Merge all per-worker Stage-1 top-K pools into `top[0..n_top)`
    uint64_t total_bad_div = 0ull;
    for (unsigned r = 0u; r < nw; ++r) {
        candidates_tested += w_tested[r];
        total_bad_div += w_bad_div[r];
        for (uint32_t i = 0u; i < w_ntop[r]; ++i) {
            const double sc = w_sc[size_t(r) * w_keep + i];
            if (n_top < max_keep || sc < top_score[n_top - 1u]) {
                uint32_t ins = (n_top < max_keep) ? n_top++ : (max_keep - 1u);
                top[ins] = w_top[size_t(r) * w_keep + i];
                top_score[ins] = sc;
                while (ins > 0u && top_score[ins] < top_score[ins - 1u]) {
                    algo::swap(top[ins], top[ins - 1u]);
                    algo::swap(top_score[ins], top_score[ins - 1u]);
                    --ins;
                }
            }
        }
    }

    const double stage1_wall_ms = now_ms() - t_s1_0;
    const double t_s2_0 = now_ms();

    status fin_st = gnfs_poly_stage2_finalize(e, N, nm, params, top, n_top, candidates_tested, best_out, stats,
                                              found_factor, factor_out, factor_limbs);

    const double stage2_ropt_ms = now_ms() - t_s2_0;

    if (gstats) {
        gstats->device = dev;
        gstats->n_primes = n_P;
        gstats->n_sq_pool = n_sq_pool;
        gstats->q_per_ad_used = q_per_ad;
        gstats->ad_searched = n_ad_total;
        gstats->jobs_launched = total_jobs;
        gstats->raw_matches = total_raw_matches;
        gstats->bad_div_matches = total_bad_div;
        gstats->match_overflows = total_match_ovf;
        gstats->setup_ms = setup_ms;
        gstats->gpu_ms = total_gpu_ms;
        gstats->cpu_drain_ms = total_cpu_drain_ms;
        gstats->stage1_wall_ms = stage1_wall_ms;
        gstats->stage2_ropt_ms = stage2_ropt_ms;
        gstats->total_ms = now_ms() - t_total_0;
    }
    return fin_st;
}

}  // namespace sbn4::factor
