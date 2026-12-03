// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host heterogeneous GPU+CPU GNFS lattice siever & end-to-end driver.
// Never includes <hip/...> or <cuda...>; communicates solely via sbn4::gpu & gnfs_gpu_ops.
// Zero host heap allocation (all host scratch uses caller `frame`; GPU memory uses gpu::alloc_*).
#include "factor/gpu/gnfs_gpu.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "factor/cofact.hpp"
#include "factor/gnfs/lattice.hpp"
#include "factor/gpu/gf2_gpu.hpp"
#include "factor/gpu/gnfs_gpu_ops.hpp"
#include "factor/gpu/gnfs_poly_gpu.hpp"
#include "nt/word.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>

namespace sbn4::factor {

namespace {

using namespace gnfs;

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static constexpr uint32_t kTinyPrimes[18] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};
inline constexpr uint64_t kTinyProdA = 307444891294245705ull;  // 3 * 5 * ... * 53
inline constexpr uint64_t kTinyProdB = 59ull * 61ull;          // 3599
inline constexpr uint32_t kCofBufCap = 64u;
inline constexpr uint32_t kRingSlots = 3u;
inline constexpr uint32_t kMaxTimingSubs = 32u;

// Zero-division exact Hensel stripping of prime `p` from positive `sbig`.
uint32_t sbig_strip_prime(sbig &x, uint64_t p) noexcept {
    if (x.n == 0 || p < 2) return 0;
    if (p == 2) {
        uint32_t tz = 0;
        while (x.n > 0 && x.w[0] == 0) {
            tz += 64u;
            for (uint8_t i = 0; i + 1u < x.n; ++i) x.w[i] = x.w[i + 1u];
            --x.n;
        }
        if (x.n > 0) {
            const uint32_t b = uint32_t(__builtin_ctzll(x.w[0]));
            if (b > 0) {
                tz += b;
                for (uint8_t i = 0; i < x.n; ++i) {
                    x.w[i] >>= b;
                    if (i + 1u < x.n) x.w[i] |= x.w[i + 1u] << (64u - b);
                }
                x.normalize();
            }
        }
        return tz;
    }
    uint32_t exp = 0;
    const uint64_t inv = nt::binvert(p);
    core::limb q[kMaxCoeffLimbs];
    for (;;) {
        if (x.n == 1) {
            uint64_t q0 = 0;
            if (!nt::divides(x.w[0], p, inv, q0)) break;
            x.w[0] = q0;
            ++exp;
            continue;
        }
        uint64_t borrow = 0;
        const uint8_t n = x.n;
        for (uint8_t i = 0; i < n; ++i) {
            const uint64_t xi = x.w[i];
            const uint64_t diff = xi - borrow;
            const uint64_t b1 = (xi < borrow) ? 1ull : 0ull;
            const uint64_t qi = diff * inv;
            q[i] = qi;
            borrow = uint64_t((nt::u128(qi) * p) >> 64) + b1;
        }
        if (borrow != 0) break;
        for (uint8_t i = 0; i < n; ++i) x.w[i] = q[i];
        x.normalize();
        ++exp;
    }
    return exp;
}

inline uint64_t sbig_pos_mod_u64(const sbig &x, uint64_t m) noexcept {
    nt::u128 rem = 0;
    for (size_t i = x.n; i-- > 0;) rem = ((rem << 64) | x.w[i]) % m;
    return uint64_t(rem);
}

inline nt::u128 sbig_to_u128(const sbig &x) noexcept {
    if (x.n == 0) return 0;
    if (x.n == 1) return nt::u128(x.w[0]);
    return (nt::u128(x.w[1]) << 64) | nt::u128(x.w[0]);
}

inline bool is_sprp2_any(nt::u128 v) noexcept {
    return ((v >> 64) == 0u) ? is_sprp2_u64(uint64_t(v)) : is_sprp2_u128(v);
}

uint32_t compute_gpu_bkt_cap(uint32_t lim, uint32_t W, uint32_t B_reg) noexcept {
    if (lim <= W) return 128u;
    const double ratio = std::log(std::log(double(lim)) / std::log(double(W > 4u ? W : 4u)));
    // K1 skips even-even (i, j) pairs (MOD2 filter -> 0.75x bucket fill), saving 25% VRAM & DRAM traffic!
    const double expected = double(B_reg) * 0.75 * (ratio > 0.05 ? ratio : 0.05);
    uint32_t cap = uint32_t(expected * 1.60 + 512.0);
    if (cap < 1024u) cap = 1024u;
    cap = (cap + 63u) & ~63u;
    // Break power-of-two MALL/L2 set & memory-channel aliasing across buckets (never a multiple of 256 u32s = 1 KB!)
    if ((cap & 255u) == 0u) cap += 64u;
    return cap;
}

struct host_small_item {
    uint32_t p;
    uint32_t r;
    uint8_t lp;
    uint8_t is_pp;
};

// Collect small primes (p < small_cut) + Hensel-lifted small prime powers (p^k < W for p <= 29) ONCE per polynomial,
// partitioned into:
//   [0 .. rec_beg):      {p in {2,3,4,5,8,16}} first, then remaining real primes p < 64 & prime powers p^k < tier0_cut
//   [rec_beg .. tiny_end): real FB primes 64 <= p < tier0_cut (sieved in zero-atomic Tier 0 AND recovered in Phase 3!)
//   [tiny_end .. rec_end): remaining real FB primes 64 <= p < small_cut (sieved in Tier 1 AND recovered in Phase 3!)
//   [rec_end .. total):  remaining prime powers (sieved in Tier 1, never recovered as separate primes).
inline constexpr uint32_t kGnfsGpuTier0Cut = 384u;

void build_side_small_items(const gnfs_poly &P, const fb_entry *entries, uint32_t split_idx, bool is_alg, uint32_t W,
                            uint32_t tier0_cut, host_small_item *out, uint32_t cap, uint32_t &rec_beg,
                            uint32_t &tiny_end, uint32_t &rec_end, uint32_t &total) noexcept {
    // Temporary buffer for prime powers (max ~320 entries for deg <= 5, p <= 29, W <= 16384)
    host_small_item pps[512];
    uint8_t used_pp[512]{};
    uint32_t n_pp = 0u;

    for (uint32_t idx = 0u; idx < split_idx; ++idx) {
        const uint32_t p = entries[idx].p;
        if (p > 29u) break;
        const uint32_t r0 = entries[idx].r;
        if (r0 >= p) continue;  // skip projective roots
        const uint8_t lp = entries[idx].logp;

        if (!is_alg) {
            if (sbig_mod_u64(P.g1, p) == 0) continue;
            for (uint64_t pk = uint64_t(p) * p; pk < W && n_pp < 512u; pk *= p) {
                const uint64_t g1m = sbig_mod_u64(P.g1, pk);
                const uint64_t g0m = sbig_mod_u64(P.g0, pk);
                const uint64_t inv = nt::invmod_u64(g1m, pk);
                if (inv == 0) break;
                const uint32_t rk = uint32_t((nt::u128(g0m) * inv) % pk);
                pps[n_pp++] = {uint32_t(pk), rk, lp, 1u};
            }
        } else {
            uint64_t cm_p[kMaxDegree + 1];
            for (uint32_t i = 0; i <= P.deg; ++i) cm_p[i] = sbig_mod_u64(P.c[i], p);
            uint64_t deriv = 0;
            for (uint32_t i = P.deg; i >= 1u; --i) deriv = (deriv * r0 + (uint64_t(i) * cm_p[i]) % p) % p;
            if (deriv == 0) continue;
            const uint64_t dinv = nt::invmod(deriv, p);
            uint64_t rk = r0;
            uint64_t pk_prev = p;
            for (uint64_t pk = uint64_t(p) * p; pk < W && n_pp < 512u; pk *= p) {
                uint64_t fv = sbig_mod_u64(P.c[P.deg], pk);
                for (uint32_t i = P.deg; i-- > 0;) fv = (fv * rk + sbig_mod_u64(P.c[i], pk)) % pk;
                const uint64_t qv = (fv / pk_prev) % p;
                const uint64_t delta = (p - (qv * dinv) % p) % p;
                rk = (rk + delta * pk_prev) % pk;
                pk_prev = pk;
                pps[n_pp++] = {uint32_t(pk), uint32_t(rk), lp, 1u};
            }
        }
    }

    auto is_reg_fold_p = [](uint32_t p) noexcept -> bool { return p <= 16u && (((0x1013cu >> p) & 1u) != 0u); };

    total = 0u;
    // Slice 0a: register-folded primes {2, 3, 5} & prime powers {4, 8, 16} FIRST for Pass 1 early exit
    for (uint32_t i = 0u; i < split_idx && total < cap; ++i) {
        if (entries[i].p > 5u) break;
        out[total++] = {entries[i].p, entries[i].r, entries[i].logp, 0u};
    }
    for (uint32_t i = 0u; i < n_pp && total < cap && total < kGnfsGpuMaxTiny; ++i) {
        if (is_reg_fold_p(pps[i].p)) {
            out[total++] = pps[i];
            used_pp[i] = 1u;
        }
    }
    // Slice 0b: remaining real FB primes 7 <= p < 64 + remaining prime powers p^k < tier0_cut
    uint32_t next_rec_idx = 0u;
    for (uint32_t i = 0u; i < split_idx && total < cap; ++i) {
        if (entries[i].p <= 5u) {
            next_rec_idx = i + 1u;
            continue;
        }
        if (entries[i].p >= 64u) break;
        out[total++] = {entries[i].p, entries[i].r, entries[i].logp, 0u};
        next_rec_idx = i + 1u;
    }
    for (uint32_t i = 0u; i < n_pp && total < cap && total < kGnfsGpuMaxTiny; ++i) {
        if (!used_pp[i] && pps[i].p < 64u) {
            out[total++] = pps[i];
            used_pp[i] = 1u;
        }
    }
    for (uint32_t i = 0u; i < n_pp && total < cap && total < kGnfsGpuMaxTiny; ++i) {
        if (!used_pp[i] && pps[i].p < tier0_cut) {
            out[total++] = pps[i];
            used_pp[i] = 1u;
        }
    }
    rec_beg = total;

    // Slice 0c: real FB primes 64 <= p < tier0_cut (in zero-atomic Tier 0 AND recovered in Phase 3!)
    while (next_rec_idx < split_idx && entries[next_rec_idx].p < tier0_cut && total < cap && total < kGnfsGpuMaxTiny) {
        out[total++] = {entries[next_rec_idx].p, entries[next_rec_idx].r, entries[next_rec_idx].logp, 0u};
        ++next_rec_idx;
    }
    tiny_end = total;

    // Slice 1: remaining real FB primes 64 <= p < small_cut (sieved in Tier 1 AND recovered in Phase 3!)
    while (next_rec_idx < split_idx && total < cap) {
        out[total++] = {entries[next_rec_idx].p, entries[next_rec_idx].r, entries[next_rec_idx].logp, 0u};
        ++next_rec_idx;
    }
    rec_end = total;

    // Slice 2: remaining prime powers not placed in Tier 0
    for (uint32_t i = 0u; i < n_pp && total < cap; ++i) {
        if (!used_pp[i]) out[total++] = pps[i];
    }
}

struct gpu_slot_buf {
    // Device buffers (equal to host pointers when integrated_unified == true!)
    gnfs_gpu_sq_desc *d_sq = nullptr;
    uint32_t *d_hdr = nullptr;
    gnfs_gpu_surv_rec *d_recs = nullptr;
    uint32_t *d_rat_p = nullptr;
    uint32_t *d_alg_p = nullptr;

    // Compact GPU K3a/K3b output buffers (used when compact_k3 == true!)
    uint32_t *d_out_hdr = nullptr;
    gnfs_gpu_compact_rec *d_out_recs = nullptr;
    uint32_t *d_out_facs = nullptr;

    // Host-accessible buffers (pinned DMA for discrete GPUs; aliased to d_* for unified APU!)
    gnfs_gpu_sq_desc *h_sq = nullptr;
    uint32_t *h_hdr = nullptr;
    gnfs_gpu_surv_rec *h_recs = nullptr;
    uint32_t *h_rat_p = nullptr;
    uint32_t *h_alg_p = nullptr;

    uint32_t *h_out_hdr = nullptr;
    gnfs_gpu_compact_rec *h_out_recs = nullptr;
    uint32_t *h_out_facs = nullptr;

    uint32_t q_cnt = 0u;
    uint32_t sub_cnt = 0u;
    uint64_t q_last_in_slot = 0ull;
    bool in_flight = false;
    bool unified = false;
    bool compact_k3 = false;
    gpu::event_t ev_done = nullptr;
    gpu::event_t ev_t[kMaxTimingSubs * 5u]{};

    void release() noexcept {
        if (ev_done) {
            gpu::event_destroy(ev_done);
            ev_done = nullptr;
        }
        for (uint32_t i = 0u; i < kMaxTimingSubs * 5u; ++i) {
            if (ev_t[i]) {
                gpu::event_destroy(ev_t[i]);
                ev_t[i] = nullptr;
            }
        }
        if (unified) {
            if (d_sq) gpu::free_unified(d_sq);
            if (d_hdr) gpu::free_unified(d_hdr);
            if (d_recs) gpu::free_unified(d_recs);
            if (d_rat_p) gpu::free_unified(d_rat_p);
            if (d_alg_p) gpu::free_unified(d_alg_p);
            if (d_out_hdr) gpu::free_unified(d_out_hdr);
            if (d_out_recs) gpu::free_unified(d_out_recs);
            if (d_out_facs) gpu::free_unified(d_out_facs);
        } else {
            if (d_sq) gpu::free_device(d_sq);
            if (d_hdr) gpu::free_device(d_hdr);
            if (d_recs) gpu::free_device(d_recs);
            if (d_rat_p) gpu::free_device(d_rat_p);
            if (d_alg_p) gpu::free_device(d_alg_p);
            if (d_out_hdr) gpu::free_device(d_out_hdr);
            if (d_out_recs) gpu::free_device(d_out_recs);
            if (d_out_facs) gpu::free_device(d_out_facs);
            if (h_sq) gpu::free_host_pinned(h_sq);
            if (h_hdr) gpu::free_host_pinned(h_hdr);
            if (h_recs) gpu::free_host_pinned(h_recs);
            if (h_rat_p) gpu::free_host_pinned(h_rat_p);
            if (h_alg_p) gpu::free_host_pinned(h_alg_p);
            if (h_out_hdr) gpu::free_host_pinned(h_out_hdr);
            if (h_out_recs) gpu::free_host_pinned(h_out_recs);
            if (h_out_facs) gpu::free_host_pinned(h_out_facs);
        }
        d_sq = h_sq = nullptr;
        d_hdr = h_hdr = nullptr;
        d_recs = h_recs = nullptr;
        d_rat_p = h_rat_p = nullptr;
        d_alg_p = h_alg_p = nullptr;
        d_out_hdr = h_out_hdr = nullptr;
        d_out_recs = h_out_recs = nullptr;
        d_out_facs = h_out_facs = nullptr;
        q_cnt = 0u;
        q_last_in_slot = 0ull;
        in_flight = false;
        compact_k3 = false;
    }
};

struct pending_surv {
    int64_t a;
    uint64_t b;
    uint64_t sq_q;
    nt::u128 cof;
    uint64_t cols[160];
    uint32_t alg_p[kGnfsGpuMaxSurvFacs];
    uint16_t n_cols;
    uint8_t n_alg_p;
    uint8_t nlp0;
    uint8_t flags;
};

// Persistent GPU GNFS sieve session (uploads FB & allocates VRAM ONCE per polynomial; reused across all waves!).
struct gnfs_gpu_session {
    bool initialized = false;
    gpu::device_info dev{};
    gnfs_gpu_ops ops{};
    gnfs_gpu_fb_dev fb_dev{};
    gnfs_gpu_batch_dev bt{};

    gpu::stream_t st_gpu = nullptr;
    gpu::stream_t st_d2h = nullptr;
    bool enable_timing = false;
    bool use_gpu_k3 = false;

    gpu_slot_buf slots[kRingSlots]{};

    // Pending special-q roots when a prime splits mid-batch
    uint64_t pend_q[kMaxDegree]{};
    uint64_t pend_rq[kMaxDegree]{};
    uint32_t pend_n = 0u;
    uint32_t pend_pos = 0u;

    gnfs_gpu_sieve_stats cum_gstats{};

    ~gnfs_gpu_session() noexcept { release(); }

    void release_side_fb(gnfs_gpu_side_fb_dev &sf) noexcept {
        if (sf.d_small_p) gpu::free_device(sf.d_small_p);
        if (sf.d_small_r) gpu::free_device(sf.d_small_r);
        if (sf.d_small_m32) gpu::free_device(sf.d_small_m32);
        if (sf.d_small_bm64) gpu::free_device(sf.d_small_bm64);
        if (sf.d_small_flags) gpu::free_device(sf.d_small_flags);
        if (sf.d_small_pm) gpu::free_device(sf.d_small_pm);
        if (sf.d_large_p) gpu::free_device(sf.d_large_p);
        if (sf.d_large_k1) gpu::free_device(sf.d_large_k1);
        if (sf.d_large_bm64) gpu::free_device(sf.d_large_bm64);
        if (sf.d_large_lp) gpu::free_device(sf.d_large_lp);
        sf = {};
    }

    void release() noexcept {
        if (st_gpu) (void)gpu::stream_sync(st_gpu);
        if (st_d2h) (void)gpu::stream_sync(st_d2h);
        for (uint32_t i = 0u; i < kRingSlots; ++i) slots[i].release();
        if (bt.d_small0_rp) gpu::free_device(bt.d_small0_rp);
        if (bt.d_small1_rp) gpu::free_device(bt.d_small1_rp);
        if (bt.d_bkt0_data) gpu::free_device(bt.d_bkt0_data);
        if (bt.d_bkt0_p) gpu::free_device(bt.d_bkt0_p);
        if (bt.d_bkt0_slice_end) gpu::free_device(bt.d_bkt0_slice_end);
        if (bt.d_bkt0_len) gpu::free_device(bt.d_bkt0_len);
        if (bt.d_bkt1_data) gpu::free_device(bt.d_bkt1_data);
        if (bt.d_bkt1_p) gpu::free_device(bt.d_bkt1_p);
        if (bt.d_bkt1_slice_end) gpu::free_device(bt.d_bkt1_slice_end);
        if (bt.d_bkt1_len) gpu::free_device(bt.d_bkt1_len);
        if (bt.d_slice_rp) gpu::free_device(bt.d_slice_rp);
        if (use_gpu_k3) {
            if (bt.d_hdr) gpu::free_device(bt.d_hdr);
            if (bt.d_surv_recs) gpu::free_device(bt.d_surv_recs);
            if (bt.d_surv_rat_p) gpu::free_device(bt.d_surv_rat_p);
            if (bt.d_surv_alg_p) gpu::free_device(bt.d_surv_alg_p);
            if (bt.d_rat_pass_idx) gpu::free_device(bt.d_rat_pass_idx);
            if (bt.d_rat_pass_cnt) gpu::free_device(bt.d_rat_pass_cnt);
        }
        bt = {};
        use_gpu_k3 = false;
        release_side_fb(fb_dev.side[0]);
        release_side_fb(fb_dev.side[1]);
        if (st_d2h) {
            gpu::stream_destroy(st_d2h);
            st_d2h = nullptr;
        }
        if (st_gpu) {
            gpu::stream_destroy(st_gpu);
            st_gpu = nullptr;
        }
        initialized = false;
    }

    status upload_side(const gnfs_poly &P, const fb_entry *entries, uint32_t count, bool is_alg, uint32_t W,
                       uint32_t small_cut, frame &scratch, gnfs_gpu_side_fb_dev &out) noexcept {
        out = {};

        uint32_t split_idx = 0u;
        while (split_idx < count && entries[split_idx].p < small_cut) ++split_idx;

        auto alloc_and_copy = [&](void **dptr, const void *hsrc, size_t bytes) noexcept -> status {
            const size_t ab = bytes > 0 ? bytes : 64u;
            status s = gpu::alloc_device(dptr, ab);
            if (!s.ok()) return s;
            if (bytes > 0) return gpu::memcpy_h2d(*dptr, hsrc, bytes, st_gpu);
            return ok_status();
        };

        // 1. Upload small primes + Hensel-lifted prime powers (p < small_cut)
        {
            frame_scope sc(scratch);
            const uint32_t small_cap = split_idx + 512u;
            const size_t need_sm = size_t(small_cap) * (sizeof(host_small_item) + 32u) + 4096u;
            if (scratch.room() < need_sm)
                return status{code::insufficient, subject::memory_bytes, 0, need_sm, scratch.room()};

            auto *h_sm = scratch.take<host_small_item>(small_cap);
            uint32_t rec_beg = 0u, tiny_end = 0u, rec_end = 0u, sm_tot = 0u;
            // Ada sm_89 benefits hugely from zero-atomic non-atomic s_u8 Tier 0 up to 384;
            // RDNA 3.5 gfx1151 has stall-free fire-and-forget ds_add_u32, so keep Tier 0 at 64 on HIP.
            const uint32_t tier0_cut = (dev.backend == gpu::backend_kind::hip) ? 64u : kGnfsGpuTier0Cut;
            build_side_small_items(P, entries, split_idx, is_alg, W, tier0_cut, h_sm, small_cap, rec_beg,
                                   tiny_end, rec_end, sm_tot);
            out.rec_beg = rec_beg;
            out.tiny_end = tiny_end;
            out.rec_end = rec_end;
            out.small_total = sm_tot;
            out.small_stride = (sm_tot + 63u) & ~63u;
            if (out.small_stride == 0u) out.small_stride = 64u;

            if (sm_tot > 0u) {
                auto *sp = scratch.take<uint32_t>(sm_tot);
                auto *sr = scratch.take<uint32_t>(sm_tot);
                auto *sm32 = scratch.take<uint32_t>(sm_tot);
                auto *sbm = scratch.take<uint64_t>(sm_tot);
                auto *sfg = scratch.take<uint8_t>(sm_tot);
                auto *spm = scratch.take<gnfs_gpu_small_pm>(sm_tot);
                for (uint32_t i = 0u; i < sm_tot; ++i) {
                    const uint32_t p = h_sm[i].p;
                    const uint32_t m32 = UINT32_MAX / p;
                    sp[i] = p;
                    sr[i] = h_sm[i].r;
                    sm32[i] = m32;
                    sbm[i] = UINT64_MAX / uint64_t(p);
                    sfg[i] = h_sm[i].is_pp;
                    spm[i] = {p | (uint32_t(h_sm[i].lp) << 16u), m32};
                }
                status s = alloc_and_copy(reinterpret_cast<void **>(&out.d_small_p), sp, sm_tot * sizeof(uint32_t));
                if (s.ok()) s = alloc_and_copy(reinterpret_cast<void **>(&out.d_small_r), sr, sm_tot * sizeof(uint32_t));
                if (s.ok())
                    s = alloc_and_copy(reinterpret_cast<void **>(&out.d_small_m32), sm32, sm_tot * sizeof(uint32_t));
                if (s.ok())
                    s = alloc_and_copy(reinterpret_cast<void **>(&out.d_small_bm64), sbm, sm_tot * sizeof(uint64_t));
                if (s.ok()) s = alloc_and_copy(reinterpret_cast<void **>(&out.d_small_flags), sfg, sm_tot);
                if (s.ok())
                    s = alloc_and_copy(reinterpret_cast<void **>(&out.d_small_pm), spm,
                                       sm_tot * sizeof(gnfs_gpu_small_pm));
                if (!s.ok()) return s;
            } else {
                status s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_small_p), 64u);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_small_r), 64u);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_small_m32), 64u);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_small_bm64), 64u);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_small_flags), 64u);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_small_pm), 64u);
                if (!s.ok()) return s;
            }
            status ss = gpu::stream_sync(st_gpu);
            if (!ss.ok()) return ss;
        }

        // 2. Upload large primes (p >= small_cut) partitioned into <= kGnfsGpuMaxSlices slices (4 logp levels & <= 65535 primes/slice)
        const size_t n_large = count - split_idx;
        out.n_large = uint32_t(n_large);
        out.slices = {};
        if (n_large > 0u) {
            frame_scope sc(scratch);
            const size_t need_lg = n_large * 30u + 4096u;
            if (scratch.room() < need_lg)
                return status{code::insufficient, subject::memory_bytes, 0, need_lg, scratch.room()};

            uint32_t ns = 0u;
            uint32_t pos = 0u;
            bool ok_slices = true;
            while (pos < uint32_t(n_large)) {
                if (ns >= kGnfsGpuMaxSlices) {
                    ok_slices = false;
                    break;
                }
                const uint32_t base_lp = entries[split_idx + pos].logp;
                uint32_t end = pos;
                while (end < uint32_t(n_large) && (end - pos) < 65535u) {
                    const uint32_t lp = entries[split_idx + end].logp;
                    if (lp < base_lp || lp > base_lp + 3u) break;
                    ++end;
                }
                if (end == pos) {
                    ok_slices = false;
                    break;
                }
                const uint32_t p_mid = entries[split_idx + pos + ((end - pos) >> 1u)].p;
                out.slices.sl[ns++] = {pos, end, base_lp, p_mid};
                pos = end;
            }
            out.compact_4b = ok_slices;
            out.slices.n_slices = ok_slices ? ns : 0u;

            auto *lp_p = scratch.take<uint32_t>(n_large);
            auto *lp_k1 = scratch.take<gnfs_gpu_large_k1>(n_large);
            auto *lp_bm = scratch.take<uint64_t>(n_large);
            auto *lp_l = scratch.take<uint8_t>(n_large);
            for (size_t i = 0u; i < n_large; ++i) {
                const fb_entry &fe = entries[split_idx + i];
                const uint32_t p = fe.p;
                lp_p[i] = p;
                // Compute -p^{-1} mod 2^32 (all large primes p >= W >= 256 are odd)
                uint32_t inv = p;
                for (int k = 0; k < 4; ++k) inv *= 2u - p * inv;
                const uint32_t pinv = 0u - inv;
                const uint32_t r_mont = (fe.r < p) ? uint32_t((uint64_t(fe.r) << 32u) % uint64_t(p)) : p;
                lp_k1[i] = {p, r_mont, UINT32_MAX / p, pinv};
                lp_bm[i] = UINT64_MAX / uint64_t(p);
                lp_l[i] = fe.logp;
            }
            if (out.compact_4b) {
                for (uint32_t s = 0u; s < out.slices.n_slices; ++s) {
                    const uint32_t b = out.slices.sl[s].beg;
                    const uint32_t e = out.slices.sl[s].end;
                    const uint32_t blp = out.slices.sl[s].base_lp;
                    for (uint32_t i = b; i < e; ++i) {
                        const uint32_t dlp = uint32_t(lp_l[i] - blp) & 3u;
                        lp_k1[i].r_dlp |= (dlp << 30u);
                    }
                }
            }
            status s = alloc_and_copy(reinterpret_cast<void **>(&out.d_large_p), lp_p, n_large * sizeof(uint32_t));
            if (s.ok())
                s = alloc_and_copy(reinterpret_cast<void **>(&out.d_large_k1), lp_k1,
                                   n_large * sizeof(gnfs_gpu_large_k1));
            if (s.ok())
                s = alloc_and_copy(reinterpret_cast<void **>(&out.d_large_bm64), lp_bm, n_large * sizeof(uint64_t));
            if (s.ok()) s = alloc_and_copy(reinterpret_cast<void **>(&out.d_large_lp), lp_l, n_large);
            if (!s.ok()) return s;
            status ss = gpu::stream_sync(st_gpu);
            if (!ss.ok()) return ss;
        } else {
            out.compact_4b = true;
            out.slices.n_slices = 0u;
            status s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_large_p), 64u);
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_large_k1), 64u);
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_large_bm64), 64u);
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&out.d_large_lp), 64u);
            if (!s.ok()) return s;
        }
        return ok_status();
    }

    status init(const gnfs_poly &P, const gnfs_fb &fb, uint32_t I, uint32_t J, const gnfs_gpu_params &gp,
                frame &scratch) noexcept {
        if (initialized) return ok_status();
        const double t0 = now_ms();

        status s = gpu::set_device(gp.device_id);
        if (!s.ok()) return s;
        s = gpu::query_device(gp.device_id, dev);
        if (!s.ok()) return s;
        ops = gnfs_gpu_default_ops(dev);
        enable_timing = gp.enable_timing;

        s = gpu::stream_create(st_gpu);
        if (!s.ok()) return s;
        if (!dev.integrated_unified) {
            s = gpu::stream_create(st_d2h);
            if (!s.ok()) return s;
        }

        const uint32_t W = 1u << I;
        const uint64_t N_pts = uint64_t(W) * uint64_t(J);
        const uint32_t B_reg = (N_pts >= kGnfsGpuRegBytes) ? kGnfsGpuRegBytes : uint32_t(N_pts);
        const uint32_t num_regs = uint32_t(N_pts / B_reg);
        const uint32_t rows_in_reg = B_reg / W;
        uint32_t small_cut = gp.small_cut;
        if (small_cut == 0u) {
            if (dev.multiprocessors >= 96u && W >= 4096u) {
                // High-SM discrete GPUs (128-SM sm_89): shifting [8192, 16384) from K2 Tier-1/Phase-3 into
                // 2-CTA/SM K1 win32 cuts K2 by ~7% with zero K1 overhead!
                small_cut = W * 2u;
            } else {
                small_cut = (W <= 1024u) ? (W * 2u) : (W * 4u);
            }
        }
        if (small_cut < W) small_cut = W;
        if (small_cut > 65535u) small_cut = 65535u;

        // Skew-balanced FP32 polynomial descriptor (zero overflow/underflow to RSA-500!)
        fb_dev = {};
        fb_dev.poly.deg = P.deg;
        const double s_clamped = (P.skew > 1e-6 && P.skew < 1e12) ? P.skew : 1.0;
        const int32_t k_skew = int32_t(std::llround(std::log2(s_clamped)));
        fb_dev.poly.k_skew = k_skew;
        double c_tilde[8]{};
        double max_c = 0.0;
        for (uint32_t i = 0u; i <= P.deg && i < 8u; ++i) {
            c_tilde[i] = std::ldexp(P.cd[i], int(i) * k_skew);
            const double ac = std::fabs(c_tilde[i]);
            if (ac > max_c) max_c = ac;
        }
        int exp_c = 0;
        if (max_c > 0.0) (void)std::frexp(max_c, &exp_c);
        fb_dev.poly.alg_c_shift = float(exp_c);
        for (uint32_t i = 0u; i <= P.deg && i < 8u; ++i) {
            fb_dev.poly.cf[i] = float(std::ldexp(c_tilde[i], -exp_c));
        }
        const double g1_tilde = std::ldexp(P.g1_d, k_skew);
        const double g0_tilde = P.g0_d;
        const double max_g = std::fmax(std::fabs(g1_tilde), std::fabs(g0_tilde));
        int exp_g = 0;
        if (max_g > 0.0) (void)std::frexp(max_g, &exp_g);
        fb_dev.poly.rat_c_shift = float(exp_g);
        fb_dev.poly.g1_f = float(std::ldexp(g1_tilde, -exp_g));
        fb_dev.poly.g0_f = float(std::ldexp(g0_tilde, -exp_g));

        fb_dev.log_scale0 = fb.log_scale0;
        fb_dev.log_scale1 = fb.log_scale1;

        // Populate exact fixed-limb polynomial descriptor for GPU K3a/K3b pre-filter (covers up to RSA-200+!)
        {
            gnfs_gpu_exact_poly_desc &ep = fb_dev.exact_poly;
            ep = {};
            bool ok_ep = (P.deg >= 1u && P.deg <= 6u && P.g1.n <= 2u && P.g0.n <= 3u);
            for (uint32_t i = 0u; i <= P.deg && ok_ep; ++i) {
                if (P.c[i].n > 3u) ok_ep = false;
            }
            if (ok_ep) {
                ep.deg = uint8_t(P.deg);
                ep.lim0 = fb.lim0;
                ep.lim1 = fb.lim1;
                ep.g1_n = P.g1.n;
                ep.g1_neg = P.g1.neg ? 1u : 0u;
                for (uint8_t j = 0u; j < P.g1.n; ++j) ep.g1_w[j] = P.g1.w[j];
                ep.g0_n = P.g0.n;
                ep.g0_neg = P.g0.neg ? 1u : 0u;
                for (uint8_t j = 0u; j < P.g0.n; ++j) ep.g0_w[j] = P.g0.w[j];
                for (uint32_t i = 0u; i <= P.deg; ++i) {
                    ep.c_n[i] = P.c[i].n;
                    ep.c_neg[i] = P.c[i].neg ? 1u : 0u;
                    for (uint8_t j = 0u; j < P.c[i].n; ++j) ep.c_w[i][j] = P.c[i].w[j];
                }
                ep.valid = 1u;
            }
        }
        use_gpu_k3 = (fb_dev.exact_poly.valid != 0u && ops.filter_survivors != nullptr);

        s = upload_side(P, fb.rat, fb.rat_count, false, W, small_cut, scratch, fb_dev.side[0]);
        if (!s.ok()) return s;
        s = upload_side(P, fb.alg, fb.alg_count, true, W, small_cut, scratch, fb_dev.side[1]);
        if (!s.ok()) return s;

        bt = {};
        bt.I = I;
        bt.W = W;
        bt.J = J;
        bt.B_reg = B_reg;
        bt.rows_in_reg = rows_in_reg;
        bt.num_regs = num_regs;
        bt.multiprocessors = dev.multiprocessors;
        bt.k1_mode = gp.k1_mode;
        bt.bkt0_cap = compute_gpu_bkt_cap(fb.lim0, small_cut, B_reg);
        bt.bkt1_cap = compute_gpu_bkt_cap(fb.lim1, small_cut, B_reg);

        uint32_t qb = gp.q_batch;
        if (qb == 0u) {
            if (dev.multiprocessors >= 96u && dev.total_vram_bytes >= (20ull << 30)) {
                // 24 GiB+ high-SM GPUs (RTX 4090/5090/H100): Q=128 at I=12 and Q=64 at I>=13 halve fixed per-slice
                // K1 launch/flush overhead (~20-25% faster K1) while keeping d_slice_rp <= 32 MiB inside L2!
                qb = (num_regs <= 128u) ? 64u : ((num_regs <= 512u) ? 128u : 64u);
            } else if (dev.multiprocessors >= 96u && dev.total_vram_bytes >= (12ull << 30)) {
                // 12-16 GiB high-SM discrete GPUs: Q=64 at I=12 saturates all SMs.
                qb = (num_regs <= 512u) ? 64u : 32u;
            } else {
                // Keep outer batch sieve area ~130M points (64 sq @ I<=11, 32 sq @ I=12, 16 sq @ I>=13)
                qb = (num_regs <= 128u) ? 64u : ((num_regs <= 512u) ? 32u : 16u);
            }
        }

        const size_t b0_elem = fb_dev.side[0].compact_4b ? 4u : 8u;
        const size_t b1_elem = fb_dev.side[1].compact_4b ? 4u : 8u;
        const size_t vram_bytes_per_sq =
            size_t(num_regs) * (size_t(bt.bkt0_cap) * b0_elem + size_t(bt.bkt1_cap) * b1_elem);
        uint32_t qsub = gp.q_sub;
        if (qsub == 0u) {
            if (num_regs <= 512u) {
                qsub = qb;
            } else if (dev.multiprocessors >= 96u && dev.total_vram_bytes >= (16ull << 30)) {
                // High-SM >=16 GiB GPUs: single-sub-batch K1p + full SM saturation for lds2048.
                qsub = qb;
            } else {
                qsub = algo::min<uint32_t>(qb, 8u);
            }
        }
        const size_t vram_budget =
            (dev.total_vram_bytes >= (20ull << 30))
                ? algo::min<size_t>(size_t(15ull << 30), size_t((dev.total_vram_bytes * 5u) / 8u))
                : (dev.total_vram_bytes >= (16ull << 30))
                      ? algo::min<size_t>(size_t(8ull << 30), size_t(dev.total_vram_bytes / 2u))
                      : ((dev.total_vram_bytes > 0)
                             ? algo::min<size_t>(size_t(6ull << 30), size_t(dev.total_vram_bytes / 3u))
                             : size_t(1ull << 30));
        while (qsub > 1u && vram_bytes_per_sq * size_t(qsub) > vram_budget) qsub >>= 1u;
        if (qsub == 0u) qsub = 1u;
        if (qsub > qb) qsub = qb;
        bt.q_batch = qb;
        bt.q_sub = qsub;
        // Scale survivor capacity proportionally to sieve points (shared per-sub-batch scratch when K3 is active!)
        const uint64_t est_surv = uint64_t(use_gpu_k3 ? qsub : qb) * algo::max<uint64_t>(4096ull, N_pts / 256ull);
        const uint64_t max_surv_cap = (qsub >= 64u) ? 1048576ull : 786432ull;
        bt.surv_cap = uint32_t(algo::min<uint64_t>(max_surv_cap, algo::max<uint64_t>(131072ull, est_surv)));
        if (use_gpu_k3) {
            const uint64_t est_outer_surv = uint64_t(qb) * algo::max<uint64_t>(4096ull, N_pts / 256ull);
            const uint64_t max_out_cap = (qb >= 128u) ? 393216ull : 262144ull;
            bt.out_rec_cap =
                uint32_t(algo::min<uint64_t>(max_out_cap, algo::max<uint64_t>(65536ull, est_outer_surv / 4ull)));
            bt.out_fac_cap = bt.out_rec_cap * 32u;
        }

        const size_t bkt0_slots = size_t(qsub) * size_t(num_regs) * size_t(bt.bkt0_cap);
        const size_t bkt1_slots = size_t(qsub) * size_t(num_regs) * size_t(bt.bkt1_cap);
        const size_t blen_words = size_t(qsub) * size_t(num_regs);
        s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_small0_rp),
                              size_t(qsub) * fb_dev.side[0].small_stride * sizeof(uint16_t));
        if (s.ok())
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_small1_rp),
                                  size_t(qsub) * fb_dev.side[1].small_stride * sizeof(uint16_t));
        if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt0_data), bkt0_slots * sizeof(uint32_t));
        if (s.ok() && !fb_dev.side[0].compact_4b)
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt0_p), bkt0_slots * sizeof(uint32_t));
        if (s.ok() && fb_dev.side[0].compact_4b)
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt0_slice_end),
                                  blen_words * kGnfsGpuMaxSlices * sizeof(uint32_t));
        if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt0_len), blen_words * sizeof(uint32_t));
        if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt1_data), bkt1_slots * sizeof(uint32_t));
        if (s.ok() && !fb_dev.side[1].compact_4b)
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt1_p), bkt1_slots * sizeof(uint32_t));
        if (s.ok() && fb_dev.side[1].compact_4b)
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt1_slice_end),
                                  blen_words * kGnfsGpuMaxSlices * sizeof(uint32_t));
        if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_bkt1_len), blen_words * sizeof(uint32_t));
        if (s.ok())
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_slice_rp), size_t(qsub) * 65536u * sizeof(uint32_t));
        if (!s.ok()) return s;

        const size_t sq_bytes = size_t(qb) * sizeof(gnfs_gpu_sq_desc);
        const size_t rec_bytes = size_t(bt.surv_cap) * sizeof(gnfs_gpu_surv_rec);
        const size_t fac_bytes = size_t(bt.surv_cap) * kGnfsGpuMaxSurvFacs * sizeof(uint32_t);
        if (use_gpu_k3) {
            s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_hdr), 64u);
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_surv_recs), rec_bytes);
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_surv_rat_p), fac_bytes);
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_surv_alg_p), fac_bytes);
            if (s.ok())
                s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_rat_pass_idx),
                                      size_t(bt.surv_cap) * sizeof(uint32_t));
            if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&bt.d_rat_pass_cnt), 64u);
            if (!s.ok()) return s;
        }
        const size_t out_rec_bytes = size_t(bt.out_rec_cap) * sizeof(gnfs_gpu_compact_rec);
        const size_t out_fac_bytes = size_t(bt.out_fac_cap) * sizeof(uint32_t);
        const uint32_t ring_n = use_gpu_k3 ? kRingSlots : 2u;
        for (uint32_t si = 0u; si < ring_n; ++si) {
            gpu_slot_buf &sl = slots[si];
            sl.unified = dev.integrated_unified;
            sl.compact_k3 = use_gpu_k3;
            s = gpu::event_create_fast(sl.ev_done);
            if (!s.ok()) return s;
            if (enable_timing) {
                const uint32_t max_subs = algo::min<uint32_t>(kMaxTimingSubs, (qb + qsub - 1u) / qsub);
                for (uint32_t ti = 0u; ti < max_subs * 5u; ++ti) {
                    s = gpu::event_create(sl.ev_t[ti]);
                    if (!s.ok()) return s;
                }
            }
            if (use_gpu_k3) {
                if (sl.unified) {
                    s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_sq), sq_bytes);
                    if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_out_hdr), 64u);
                    if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_out_recs), out_rec_bytes);
                    if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_out_facs), out_fac_bytes);
                    if (!s.ok()) return s;
                    sl.h_sq = sl.d_sq;
                    sl.h_out_hdr = sl.d_out_hdr;
                    sl.h_out_recs = sl.d_out_recs;
                    sl.h_out_facs = sl.d_out_facs;
                } else {
                    s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_sq), sq_bytes);
                    if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_out_hdr), 64u);
                    if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_out_recs), out_rec_bytes);
                    if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_out_facs), out_fac_bytes);
                    if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_sq), sq_bytes);
                    if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_out_hdr), 64u);
                    if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_out_recs), out_rec_bytes);
                    if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_out_facs), out_fac_bytes);
                    if (!s.ok()) return s;
                }
            } else if (sl.unified) {
                s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_sq), sq_bytes);
                if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_hdr), 64u);
                if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_recs), rec_bytes);
                if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_rat_p), fac_bytes);
                if (s.ok()) s = gpu::alloc_unified(reinterpret_cast<void **>(&sl.d_alg_p), fac_bytes);
                if (!s.ok()) return s;
                sl.h_sq = sl.d_sq;
                sl.h_hdr = sl.d_hdr;
                sl.h_recs = sl.d_recs;
                sl.h_rat_p = sl.d_rat_p;
                sl.h_alg_p = sl.d_alg_p;
            } else {
                s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_sq), sq_bytes);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_hdr), 64u);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_recs), rec_bytes);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_rat_p), fac_bytes);
                if (s.ok()) s = gpu::alloc_device(reinterpret_cast<void **>(&sl.d_alg_p), fac_bytes);
                if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_sq), sq_bytes);
                if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_hdr), 64u);
                if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_recs), rec_bytes);
                if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_rat_p), fac_bytes);
                if (s.ok()) s = gpu::alloc_host_pinned(reinterpret_cast<void **>(&sl.h_alg_p), fac_bytes);
                if (!s.ok()) return s;
            }
        }

        s = gpu::stream_sync(st_gpu);
        if (!s.ok()) return s;

        cum_gstats.device = dev;
        cum_gstats.q_batch_used = qb;
        cum_gstats.q_sub_used = qsub;
        cum_gstats.bkt0_cap = bt.bkt0_cap;
        cum_gstats.bkt1_cap = bt.bkt1_cap;
        cum_gstats.compact0 = fb_dev.side[0].compact_4b;
        cum_gstats.compact1 = fb_dev.side[1].compact_4b;
        cum_gstats.upload_ms += now_ms() - t0;
        initialized = true;
        return ok_status();
    }

    // Fill next batch of up to `bt.q_batch` Gauss-reduced special-q descriptors into `sl.h_sq`.
    uint32_t fill_sq_batch(const gnfs_poly &P, uint64_t &q_cur, uint64_t q_max, gpu_slot_buf &sl) noexcept {
        uint32_t cnt = 0u;
        const uint32_t max_q = bt.q_batch;
        const int32_t k_skew = fb_dev.poly.k_skew;
        // Align j_eff identically to CPU 32 KB regions so CPU <-> GPU equivalence stays 100.00% bit-exact!
        const uint32_t j_align = (bt.W <= 32768u) ? algo::max<uint32_t>(bt.rows_in_reg, 32768u / bt.W) : bt.rows_in_reg;
        while (cnt < max_q) {
            if (pend_pos < pend_n) {
                const uint64_t q = pend_q[pend_pos];
                const uint64_t rq = pend_rq[pend_pos];
                ++pend_pos;
                qlattice L{};
                qlattice_reduce(q, rq, P.skew, L);
                const uint32_t j_eff = qlattice_effective_j(L, P.skew, bt.W, bt.J, j_align);
                const uint32_t nr_eff = j_eff / bt.rows_in_reg;
                const double a0_t = std::ldexp(double(L.a0), -k_skew);
                const double a1_t = std::ldexp(double(L.a1), -k_skew);
                const double b0_t = double(L.b0);
                const double b1_t = double(L.b1);
                const double max_ab =
                    std::fmax(std::fmax(std::fabs(a0_t), std::fabs(b0_t)), std::fmax(std::fabs(a1_t), std::fabs(b1_t)));
                int exp_ab = 0;
                if (max_ab > 0.0) (void)std::frexp(max_ab, &exp_ab);
                sl.h_sq[cnt++] = {L.q,
                                  L.rq,
                                  L.a0,
                                  L.b0,
                                  L.a1,
                                  L.b1,
                                  float(std::ldexp(a0_t, -exp_ab)),
                                  float(std::ldexp(b0_t, -exp_ab)),
                                  float(std::ldexp(a1_t, -exp_ab)),
                                  float(std::ldexp(b1_t, -exp_ab)),
                                  float(exp_ab),
                                  float(L.log2_q),
                                  j_eff,
                                  nr_eff};
                continue;
            }
            if (q_cur > q_max) break;
            if (nt::is_prime(q_cur)) {
                uint64_t cm[kMaxDegree + 1];
                for (uint32_t k = 0u; k <= P.deg; ++k) cm[k] = sbig_mod_u64(P.c[k], q_cur);
                if (cm[P.deg] != 0u) {
                    uint64_t roots[kMaxDegree];
                    const uint32_t nr = poly_roots_mod_u64(cm, P.deg, q_cur, roots);
                    pend_n = 0u;
                    pend_pos = 0u;
                    for (uint32_t j = 0u; j < nr; ++j) {
                        uint64_t deriv = 0u;
                        for (uint32_t i = P.deg; i >= 1u; --i)
                            deriv = uint64_t((nt::u128(deriv) * roots[j] + (uint64_t(i) * cm[i]) % q_cur) % q_cur);
                        if (deriv != 0u) {
                            pend_q[pend_n] = q_cur;
                            pend_rq[pend_n] = roots[j];
                            ++pend_n;
                        }
                    }
                }
            }
            q_cur += 2ull;
        }
        sl.q_cnt = cnt;
        sl.q_last_in_slot = cnt > 0u ? sl.h_sq[cnt - 1u].q : 0ull;
        return cnt;
    }

    status launch_slot(gpu_slot_buf &sl, const gnfs_sieve_params &params, float fudge0, float fudge1) noexcept {
        if (sl.q_cnt == 0u) return ok_status();
        status s = ok_status();
        if (!sl.unified) {
            s = gpu::memcpy_h2d(sl.d_sq, sl.h_sq, size_t(sl.q_cnt) * sizeof(gnfs_gpu_sq_desc), st_gpu);
            if (!s.ok()) return s;
        }
        gnfs_gpu_batch_dev b = bt;
        b.fudge0 = fudge0;
        b.fudge1 = fudge1;
        if (sl.compact_k3) {
            b.d_sq_slot = sl.d_sq;
            b.lp1_bound0 = (params.lpb0 >= 63u) ? (UINT64_MAX >> 1) : (1ull << params.lpb0);
            b.lp1_bound1 = (params.lpb1 >= 63u) ? (UINT64_MAX >> 1) : (1ull << params.lpb1);
            b.mfb0 = params.mfb0;
            b.mfb1 = params.mfb1;
            b.d_out_hdr = sl.d_out_hdr;
            b.d_out_recs = sl.d_out_recs;
            b.d_out_facs = sl.d_out_facs;
        } else {
            b.d_hdr = sl.d_hdr;
            b.d_surv_recs = sl.d_recs;
            b.d_surv_rat_p = sl.d_rat_p;
            b.d_surv_alg_p = sl.d_alg_p;
        }

        uint32_t sub_idx = 0u;
        for (uint32_t sq_base = 0u; sq_base < sl.q_cnt; sq_base += bt.q_sub) {
            const uint32_t sub_n = algo::min<uint32_t>(bt.q_sub, sl.q_cnt - sq_base);
            b.q_batch = sub_n;
            b.sq_base = sq_base;
            b.zero_hdr = sl.compact_k3 ? true : (sq_base == 0u);
            b.zero_out_hdr = sl.compact_k3 && (sq_base == 0u);
            b.d_sq = sl.d_sq + sq_base;

            const bool rec_t = enable_timing && (sub_idx < kMaxTimingSubs);
            const uint32_t eb = sub_idx * 5u;
            if (rec_t) (void)gpu::event_record(sl.ev_t[eb + 0u], st_gpu);
            s = ops.proj_small(fb_dev, b, st_gpu);
            if (!s.ok()) return s;
            if (rec_t) (void)gpu::event_record(sl.ev_t[eb + 1u], st_gpu);
            s = ops.scatter_large(fb_dev, b, 0u, st_gpu);
            if (!s.ok()) return s;
            s = ops.scatter_large(fb_dev, b, 1u, st_gpu);
            if (!s.ok()) return s;
            if (rec_t) (void)gpu::event_record(sl.ev_t[eb + 2u], st_gpu);
            s = ops.sieve_region(fb_dev, b, st_gpu);
            if (!s.ok()) return s;
            if (rec_t) (void)gpu::event_record(sl.ev_t[eb + 3u], st_gpu);
            if (sl.compact_k3) {
                s = ops.filter_survivors(fb_dev, b, st_gpu);
                if (!s.ok()) return s;
            }
            if (rec_t) (void)gpu::event_record(sl.ev_t[eb + 4u], st_gpu);
            ++sub_idx;
        }
        sl.sub_cnt = sub_idx;

        s = gpu::event_record(sl.ev_done, st_gpu);
        if (!s.ok()) return s;
        // Kick WDDM/CUDA user-mode command buffer immediately via cudaEventQuery so GPU overlaps with CPU drain!
        gpu::event_flush(sl.ev_done);
        sl.in_flight = true;
        ++cum_gstats.batches_launched;
        return ok_status();
    }

    // Parallel CPU drain of completed slot `sl` into `pool` using 1-shot super-mod + Hensel + 64-way IFMA ECM.
    status drain_slot(const exec &e, const gnfs_poly &P, const gnfs_fb &fb, const gnfs_sieve_params &params,
                      gpu_slot_buf &sl, gnfs_rel_pool &pool, frame &scratch, gnfs_sieve_stats &wave_stats,
                      uint64_t &bad_div_out) noexcept {
        if (!sl.in_flight) return ok_status();

        uint32_t raw_cnt = 0u;
        uint32_t bkt_ovf = 0u;
        uint32_t reg_ovf = 0u;
        uint32_t glob_ovf = 0u;
        uint32_t n_surv = 0u;

        if (sl.compact_k3) {
            uint32_t ohdr[8]{};
            if (sl.unified) {
                status s = gpu::event_sync(sl.ev_done);
                if (!s.ok()) return s;
                std::memcpy(ohdr, sl.h_out_hdr, sizeof(ohdr));
            } else {
                status s = gpu::event_sync(sl.ev_done);
                if (s.ok()) s = gpu::memcpy_d2h(sl.h_out_hdr, sl.d_out_hdr, sizeof(ohdr), st_d2h);
                if (s.ok()) s = gpu::stream_sync(st_d2h);
                if (!s.ok()) return s;
                std::memcpy(ohdr, sl.h_out_hdr, sizeof(ohdr));
                const uint32_t n_rec_cp = (ohdr[5] < bt.out_rec_cap) ? ohdr[5] : bt.out_rec_cap;
                const uint32_t n_fac_cp = (ohdr[6] < bt.out_fac_cap) ? ohdr[6] : bt.out_fac_cap;
                if (n_rec_cp > 0u) {
                    s = gpu::memcpy_d2h(sl.h_out_recs, sl.d_out_recs,
                                        size_t(n_rec_cp) * sizeof(gnfs_gpu_compact_rec), st_d2h);
                    if (s.ok() && n_fac_cp > 0u) {
                        s = gpu::memcpy_d2h(sl.h_out_facs, sl.d_out_facs, size_t(n_fac_cp) * sizeof(uint32_t), st_d2h);
                    }
                    if (s.ok()) s = gpu::stream_sync(st_d2h);
                    if (!s.ok()) return s;
                }
            }
            raw_cnt = ohdr[0];
            bkt_ovf = ohdr[1];
            reg_ovf = ohdr[2];
            glob_ovf = ohdr[3] + ohdr[7];
            bad_div_out += ohdr[4];
            n_surv = (ohdr[5] < bt.out_rec_cap) ? ohdr[5] : bt.out_rec_cap;
        } else {
            uint32_t hdr[4]{};
            if (sl.unified) {
                status s = gpu::event_sync(sl.ev_done);
                if (!s.ok()) return s;
                std::memcpy(hdr, sl.h_hdr, sizeof(hdr));
            } else {
                status s = gpu::stream_wait_event(st_d2h, sl.ev_done);
                if (s.ok()) s = gpu::memcpy_d2h(sl.h_hdr, sl.d_hdr, 16u, st_d2h);
                if (s.ok()) s = gpu::stream_sync(st_d2h);
                if (!s.ok()) return s;
                std::memcpy(hdr, sl.h_hdr, sizeof(hdr));
                const uint32_t n_copy = (hdr[0] < bt.surv_cap) ? hdr[0] : bt.surv_cap;
                if (n_copy > 0u) {
                    s = gpu::memcpy_d2h(sl.h_recs, sl.d_recs, size_t(n_copy) * sizeof(gnfs_gpu_surv_rec), st_d2h);
                    if (s.ok())
                        s = gpu::memcpy_d2h(sl.h_rat_p, sl.d_rat_p,
                                            size_t(n_copy) * kGnfsGpuMaxSurvFacs * sizeof(uint32_t), st_d2h);
                    if (s.ok())
                        s = gpu::memcpy_d2h(sl.h_alg_p, sl.d_alg_p,
                                            size_t(n_copy) * kGnfsGpuMaxSurvFacs * sizeof(uint32_t), st_d2h);
                    if (s.ok()) s = gpu::stream_sync(st_d2h);
                    if (!s.ok()) return s;
                }
            }
            raw_cnt = (hdr[0] < bt.surv_cap) ? hdr[0] : bt.surv_cap;
            bkt_ovf = hdr[1];
            reg_ovf = hdr[2];
            glob_ovf = hdr[3];
            n_surv = raw_cnt;
        }
        sl.in_flight = false;

        if (enable_timing) {
            const uint32_t ns = (sl.sub_cnt < kMaxTimingSubs) ? sl.sub_cnt : kMaxTimingSubs;
            for (uint32_t si = 0u; si < ns; ++si) {
                const uint32_t eb = si * 5u;
                float t01 = 0.0f, t12 = 0.0f, t23 = 0.0f, t34 = 0.0f;
                if (gpu::event_elapsed_ms(t01, sl.ev_t[eb + 0u], sl.ev_t[eb + 1u]).ok())
                    cum_gstats.gpu_k0_ms += double(t01);
                if (gpu::event_elapsed_ms(t12, sl.ev_t[eb + 1u], sl.ev_t[eb + 2u]).ok())
                    cum_gstats.gpu_k1_ms += double(t12);
                if (gpu::event_elapsed_ms(t23, sl.ev_t[eb + 2u], sl.ev_t[eb + 3u]).ok())
                    cum_gstats.gpu_k2_ms += double(t23);
                if (sl.compact_k3 && gpu::event_elapsed_ms(t34, sl.ev_t[eb + 3u], sl.ev_t[eb + 4u]).ok())
                    cum_gstats.gpu_k3_ms += double(t34);
            }
        }

        cum_gstats.bkt_overflows += bkt_ovf;
        cum_gstats.reg_surv_overflows += reg_ovf;
        cum_gstats.global_surv_overflows += glob_ovf;
        wave_stats.bucket_overflows += bkt_ovf;
        wave_stats.special_qs_done += sl.q_cnt;
        if (sl.q_last_in_slot > wave_stats.q_last) wave_stats.q_last = sl.q_last_in_slot;

        wave_stats.survivors_raw += raw_cnt;
        if (n_surv == 0u) return ok_status();

        const double td0 = now_ms();
        const unsigned nw = (e.team.t != nullptr && e.team.width > 1u) ? e.team.width : 1u;

        frame_scope sc(scratch);
        uint32_t buf_cap = kCofBufCap;
        while (buf_cap > 8u && scratch.room() < size_t(nw) * (size_t(buf_cap) * 2u * sizeof(pending_surv) + 1024u)) {
            buf_cap >>= 1u;
        }
        const size_t need_sc = size_t(nw) * (size_t(buf_cap) * 2u * sizeof(pending_surv) + sizeof(gnfs_sieve_stats) + 256u);
        if (scratch.room() < need_sc)
            return status{code::insufficient, subject::memory_bytes, 0, need_sc, scratch.room()};

        auto *rat_bufs = scratch.take<pending_surv>(size_t(nw) * buf_cap);
        auto *alg_bufs = scratch.take<pending_surv>(size_t(nw) * buf_cap);
        auto *wstats = scratch.take<gnfs_sieve_stats>(nw);
        auto *wbad = scratch.take<uint64_t>(nw);
        for (unsigned r = 0u; r < nw; ++r) {
            wstats[r] = {};
            wbad[r] = 0ull;
        }

        struct drain_ctx {
            const gnfs_poly *P;
            const gnfs_fb *fb;
            const gnfs_sieve_params *params;
            const gpu_slot_buf *sl;
            uint32_t n_surv;
            uint32_t I, W, rows_in_reg, buf_cap;
            pending_surv *rat_bufs;
            pending_surv *alg_bufs;
            gnfs_sieve_stats *wstats;
            uint64_t *wbad;
            gnfs_rel_pool *pool;
            std::atomic<uint32_t> next_idx{0u};
        } dctx{&P, &fb, &params, &sl, n_surv, bt.I, bt.W, bt.rows_in_reg, buf_cap, rat_bufs, alg_bufs, wstats, wbad,
               &pool, {0u}};

        auto worker_fn = [](void *vp, unsigned rank, unsigned /*width*/) noexcept {
            auto *c = static_cast<drain_ctx *>(vp);
            const gnfs_poly &P = *c->P;
            const gnfs_fb &fb = *c->fb;
            const gnfs_sieve_params &params = *c->params;
            const gpu_slot_buf &sl = *c->sl;
            gnfs_rel_pool &pool = *c->pool;
            gnfs_sieve_stats &ls = c->wstats[rank];
            uint64_t bad_div = 0ull;

            pending_surv *rat_buf = c->rat_bufs + size_t(rank) * c->buf_cap;
            pending_surv *alg_buf = c->alg_bufs + size_t(rank) * c->buf_cap;
            uint32_t rat_buf_n = 0u;
            uint32_t alg_buf_n = 0u;

            const uint32_t w_mask = c->W - 1u;
            const int64_t i_half = int64_t(c->W >> 1u);
            const uint64_t lp1_bound0 = (params.lpb0 >= 63u) ? (UINT64_MAX >> 1) : (1ull << params.lpb0);
            const uint64_t lp1_bound1 = (params.lpb1 >= 63u) ? (UINT64_MAX >> 1) : (1ull << params.lpb1);
            const uint8_t max_lps0 = (params.mfb0 > 2u * params.lpb0) ? 3u : 2u;
            const uint8_t max_lps1 = (params.mfb1 > 2u * params.lpb1) ? 3u : 2u;

            auto commit_relation = [&](pending_surv &ps, uint8_t nlp1) noexcept {
                uint64_t qc_mask = 0;
                if (!gnfs_compute_qc_normal(fb, ps.a, ps.b, qc_mask)) return;

                algo::sort(ps.cols, ps.cols + ps.n_cols);
                uint32_t odd_cnt = 0u;
                for (uint32_t k = 0u; k < ps.n_cols;) {
                    uint32_t k2 = k + 1u;
                    while (k2 < ps.n_cols && ps.cols[k2] == ps.cols[k]) ++k2;
                    if ((k2 - k) & 1u) ps.cols[odd_cnt++] = ps.cols[k];
                    k = k2;
                }

                size_t rbase = 0u, cbase = 0u;
                if (!pool.reserve(1u, odd_cnt, rbase, cbase)) return;
                std::memcpy(pool.col_ids + cbase, ps.cols, size_t(odd_cnt) * sizeof(uint64_t));
                gnfs_rel_rec &rec = pool.rels[rbase];
                rec.a = ps.a;
                rec.b = ps.b;
                rec.qc_mask = qc_mask;
                rec.col_offset = cbase;
                rec.col_count = uint16_t(odd_cnt);
                rec.nlp0 = ps.nlp0;
                rec.nlp1 = nlp1;
                rec.flags = ps.flags;

                ++ls.rels_found;
                const uint32_t tot_lp = uint32_t(ps.nlp0) + uint32_t(nlp1);
                if (tot_lp == 0u)
                    ++ls.rels_0lp;
                else if (tot_lp == 1u)
                    ++ls.rels_1lp;
                else if (tot_lp == 2u)
                    ++ls.rels_2lp;
                else
                    ++ls.rels_3lp;
            };

            auto finish_alg_primes = [&](pending_surv &ps, uint64_t *primes, uint32_t cnt) noexcept {
                algo::sort(primes, primes + cnt);
                uint8_t nlp1 = 0u;
                for (uint32_t k = 0u; k < cnt;) {
                    uint32_t k2 = k + 1u;
                    while (k2 < cnt && primes[k2] == primes[k]) ++k2;
                    const uint32_t mult = k2 - k;
                    if (primes[k] > fb.lim1) nlp1 = uint8_t(nlp1 + mult);
                    uint64_t ac[2];
                    const int nc = gnfs_classify_alg_prime(fb, P, primes[k], mult, ps.a, ps.b, ac);
                    if (nc < 0 || ps.n_cols + uint16_t(nc) >= 158u) return;
                    for (int t = 0; t < nc; ++t) ps.cols[ps.n_cols++] = ac[t];
                    k = k2;
                }
                commit_relation(ps, nlp1);
            };

            auto flush_alg_buf = [&]() noexcept {
                if (alg_buf_n == 0u) return;
                nt::u128 cofs[kCofBufCap];
                cofact_slot_result res[kCofBufCap];
                for (uint32_t k = 0u; k < alg_buf_n; ++k) cofs[k] = alg_buf[k].cof;
                cofact_batch(cofs, alg_buf_n, fb.lim1, lp1_bound1, max_lps1, res);
                for (uint32_t k = 0u; k < alg_buf_n; ++k) {
                    if (!res[k].ok) continue;
                    uint64_t prs[8];
                    uint32_t np = 0u;
                    for (uint8_t t = 0u; t < res[k].nfb; ++t) prs[np++] = res[k].fb_primes[t];
                    for (uint8_t t = 0u; t < res[k].nlp; ++t) prs[np++] = res[k].lps[t];
                    finish_alg_primes(alg_buf[k], prs, np);
                }
                alg_buf_n = 0u;
            };

            auto process_alg_side = [&](pending_surv &ps) noexcept {
                sbig F;
                poly_eval_homog_exact(F, P.c, P.deg, ps.a, ps.b);
                if (F.is_zero()) return;
                const bool alg_neg = F.neg;
                F.neg = false;
                if (alg_neg) {
                    ps.flags |= kRelFlagAlgNeg;
                    if (ps.n_cols >= 158u) return;
                    ps.cols[ps.n_cols++] = kColAlgSign;
                }

                bool alg_ok = true;
                auto emit_alg = [&](uint64_t p, uint32_t ex) noexcept {
                    if (ex == 0u || !alg_ok) return;
                    uint64_t ac[2];
                    const int nc = gnfs_classify_alg_prime(fb, P, p, ex, ps.a, ps.b, ac);
                    if (nc < 0 || ps.n_cols + uint16_t(nc) >= 158u) {
                        alg_ok = false;
                        return;
                    }
                    for (int t = 0; t < nc; ++t) ps.cols[ps.n_cols++] = ac[t];
                };

                // Strip special-q first (invariant: must divide F(a, b)!)
                const uint32_t eq = sbig_strip_prime(F, ps.sq_q);
                if (eq == 0u) {
                    ++bad_div;
                    return;
                }
                emit_alg(ps.sq_q, eq);

                // Strip tiny primes <= 61 via 1-shot super-modulus + zero-div Hensel
                if (fb.lim1 >= 2u) {
                    const uint32_t e2 = sbig_strip_prime(F, 2u);
                    if (e2 > 0u) emit_alg(2u, e2);
                }
                if (F.n > 0 && fb.lim1 >= 3u) {
                    const uint64_t rA = sbig_pos_mod_u64(F, kTinyProdA);
                    for (uint32_t idx = 1u; idx < 16u && alg_ok; ++idx) {
                        const uint32_t tp = kTinyPrimes[idx];
                        if (tp > fb.lim1) break;
                        if (rA % tp == 0u) {
                            const uint32_t ex = sbig_strip_prime(F, tp);
                            if (ex > 0u) emit_alg(tp, ex);
                        }
                    }
                    if (alg_ok && fb.lim1 >= 59u && F.n > 0) {
                        const uint64_t rB = sbig_pos_mod_u64(F, kTinyProdB);
                        if (rB % 59u == 0u) {
                            const uint32_t ex = sbig_strip_prime(F, 59u);
                            if (ex > 0u) emit_alg(59u, ex);
                        }
                        if (alg_ok && fb.lim1 >= 61u && rB % 61u == 0u) {
                            const uint32_t ex = sbig_strip_prime(F, 61u);
                            if (ex > 0u) emit_alg(61u, ex);
                        }
                    }
                }

                // Strip GPU-recovered algebraic primes (> 61) — ZERO trial division!
                for (uint8_t k = 0u; k < ps.n_alg_p && alg_ok; ++k) {
                    const uint32_t p = ps.alg_p[k];
                    const uint32_t ex = sbig_strip_prime(F, p);
                    if (ex > 0u) {
                        emit_alg(p, ex);
                    } else if (uint64_t(p) != ps.sq_q) {
                        bool dup = false;
                        for (uint8_t t = 0u; t < k; ++t) {
                            if (ps.alg_p[t] == p) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) ++bad_div;
                    }
                }
                if (!alg_ok || F.n == 0) return;

                if (F.n == 1 && F.w[0] == 1) {
                    commit_relation(ps, 0u);
                    return;
                }
                const uint32_t bits = sbig_bitlen(F);
                if (bits > params.mfb1 || bits > 104u) return;
                const nt::u128 v = sbig_to_u128(F);

                if (v <= nt::u128(lp1_bound1)) {
                    const uint64_t v64 = uint64_t(v);
                    if (nt::is_prime(v64)) {
                        emit_alg(v64, 1u);
                        if (alg_ok) commit_relation(ps, v64 > fb.lim1 ? 1u : 0u);
                        return;
                    }
                } else {
                    if (is_sprp2_any(v)) return;
                }

                ps.cof = v;
                alg_buf[alg_buf_n++] = ps;
                if (alg_buf_n == c->buf_cap) flush_alg_buf();
            };

            auto flush_rat_buf = [&]() noexcept {
                if (rat_buf_n == 0u) return;
                nt::u128 cofs[kCofBufCap];
                cofact_slot_result res[kCofBufCap];
                for (uint32_t k = 0u; k < rat_buf_n; ++k) cofs[k] = rat_buf[k].cof;
                cofact_batch(cofs, rat_buf_n, fb.lim0, lp1_bound0, max_lps0, res);
                for (uint32_t k = 0u; k < rat_buf_n; ++k) {
                    if (!res[k].ok) continue;
                    pending_surv &ps = rat_buf[k];
                    if (ps.n_cols + uint16_t(res[k].nfb) + uint16_t(res[k].nlp) >= 158u) continue;
                    for (uint8_t t = 0u; t < res[k].nfb; ++t) ps.cols[ps.n_cols++] = make_rat_ideal(res[k].fb_primes[t]);
                    for (uint8_t t = 0u; t < res[k].nlp; ++t) ps.cols[ps.n_cols++] = make_rat_ideal(res[k].lps[t]);
                    ps.nlp0 = res[k].nlp;
                    ++ls.survivors_rat_ok;
                    process_alg_side(ps);
                }
                rat_buf_n = 0u;
            };

            const uint32_t chunk_sz = (c->n_surv < 2048u) ? 16u : 64u;
            for (;;) {
                if (params.target_rels && pool.size() >= params.target_rels) break;
                if (pool.size() >= pool.rel_cap) break;
                const uint32_t beg = c->next_idx.fetch_add(chunk_sz, std::memory_order_relaxed);
                if (beg >= c->n_surv) break;
                const uint32_t end = algo::min<uint32_t>(beg + chunk_sz, c->n_surv);

                for (uint32_t idx = beg; idx < end; ++idx) {
                    gnfs_gpu_surv_rec rec{};
                    const uint32_t *rp_arr = nullptr;
                    const uint32_t *ap_arr = nullptr;
                    if (sl.compact_k3) {
                        const gnfs_gpu_compact_rec crec = sl.h_out_recs[idx];
                        rec.sq_idx = crec.sq_idx;
                        rec.reg_idx = crec.reg_idx;
                        rec.off = crec.off;
                        rec.rat_cnt = crec.rat_cnt;
                        rec.alg_cnt = crec.alg_cnt;
                        rp_arr = sl.h_out_facs + crec.fac_offset;
                        ap_arr = rp_arr + crec.rat_cnt;
                    } else {
                        rec = sl.h_recs[idx];
                        rp_arr = sl.h_rat_p + size_t(idx) * kGnfsGpuMaxSurvFacs;
                        ap_arr = sl.h_alg_p + size_t(idx) * kGnfsGpuMaxSurvFacs;
                    }
                    const gnfs_gpu_sq_desc &sq = sl.h_sq[rec.sq_idx];
                    const uint32_t j = uint32_t(rec.reg_idx) * c->rows_in_reg + (uint32_t(rec.off) >> c->I);
                    const int64_t i = int64_t(uint32_t(rec.off) & w_mask) - i_half;

                    int64_t a = i * sq.a0 + int64_t(j) * sq.a1;
                    int64_t b_s = i * sq.b0 + int64_t(j) * sq.b1;
                    if (b_s == 0) continue;
                    if (b_s < 0) {
                        a = -a;
                        b_s = -b_s;
                    }
                    const uint64_t b = uint64_t(b_s);
                    const uint64_t abs_a = (a < 0) ? uint64_t(-a) : uint64_t(a);
                    if (abs_a == 0u) continue;
                    if (!sl.compact_k3) {
                        uint64_t g0 = abs_a, g1 = b;
                        while (g1 != 0ull) {
                            const uint64_t t = g0 % g1;
                            g0 = g1;
                            g1 = t;
                        }
                        if (g0 != 1ull) continue;
                    }

                    // ---- Rational norm G(a, b) = g1 * a - g0 * b ----
                    sbig G;
                    poly_eval_rat_exact(G, P.g1, P.g0, a, b);
                    if (G.is_zero()) continue;
                    const bool rat_neg = G.neg;
                    G.neg = false;

                    pending_surv ps{};
                    ps.a = a;
                    ps.b = b;
                    ps.sq_q = sq.q;
                    ps.flags = rat_neg ? kRelFlagRatNeg : 0u;
                    ps.cols[ps.n_cols++] = kColNormParity;
                    if (rat_neg) ps.cols[ps.n_cols++] = kColRatSign;

                    // Strip tiny primes <= 61
                    if (fb.lim0 >= 2u) {
                        const uint32_t e2 = sbig_strip_prime(G, 2u);
                        if (e2 & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(2u);
                    }
                    if (G.n > 0 && fb.lim0 >= 3u) {
                        const uint64_t rA = sbig_pos_mod_u64(G, kTinyProdA);
                        for (uint32_t ti = 1u; ti < 16u; ++ti) {
                            const uint32_t tp = kTinyPrimes[ti];
                            if (tp > fb.lim0) break;
                            if (rA % tp == 0u) {
                                const uint32_t ex = sbig_strip_prime(G, tp);
                                if (ex & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(tp);
                            }
                        }
                        if (fb.lim0 >= 59u && G.n > 0) {
                            const uint64_t rB = sbig_pos_mod_u64(G, kTinyProdB);
                            if (rB % 59u == 0u) {
                                const uint32_t ex = sbig_strip_prime(G, 59u);
                                if (ex & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(59u);
                            }
                            if (fb.lim0 >= 61u && rB % 61u == 0u) {
                                const uint32_t ex = sbig_strip_prime(G, 61u);
                                if (ex & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(61u);
                            }
                        }
                    }

                    // Strip GPU-recovered rational primes (> 61)
                    for (uint8_t k = 0u; k < rec.rat_cnt; ++k) {
                        const uint32_t p = rp_arr[k];
                        const uint32_t ex = sbig_strip_prime(G, p);
                        if (ex > 0u) {
                            if (ex & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(p);
                        } else {
                            bool dup = false;
                            for (uint8_t t = 0u; t < k; ++t) {
                                if (rp_arr[t] == p) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) ++bad_div;
                        }
                    }

                    ps.n_alg_p = rec.alg_cnt;
                    if (rec.alg_cnt > 0u) {
                        std::memcpy(ps.alg_p, ap_arr, size_t(rec.alg_cnt) * sizeof(uint32_t));
                    }

                    if (G.n == 0) continue;
                    if (G.n == 1 && G.w[0] == 1) {
                        ++ls.survivors_rat_ok;
                        process_alg_side(ps);
                        continue;
                    }
                    const uint32_t bits = sbig_bitlen(G);
                    if (bits > params.mfb0 || bits > 104u) continue;
                    const nt::u128 v = sbig_to_u128(G);

                    if (v <= nt::u128(lp1_bound0)) {
                        const uint64_t v64 = uint64_t(v);
                        if (nt::is_prime(v64)) {
                            ps.cols[ps.n_cols++] = make_rat_ideal(v64);
                            ps.nlp0 = (v64 > fb.lim0) ? 1u : 0u;
                            ++ls.survivors_rat_ok;
                            process_alg_side(ps);
                            continue;
                        }
                    } else {
                        if (is_sprp2_any(v)) continue;
                    }

                    ps.cof = v;
                    rat_buf[rat_buf_n++] = ps;
                    if (rat_buf_n == c->buf_cap) flush_rat_buf();
                }
            }

            flush_rat_buf();
            flush_alg_buf();
            c->wbad[rank] = bad_div;
        };

        if (nw == 1u) {
            worker_fn(&dctx, 0u, 1u);
        } else {
            team_run(e.team, worker_fn, &dctx);
        }

        for (unsigned r = 0u; r < nw; ++r) {
            wave_stats.survivors_rat_ok += wstats[r].survivors_rat_ok;
            wave_stats.rels_found += wstats[r].rels_found;
            wave_stats.rels_0lp += wstats[r].rels_0lp;
            wave_stats.rels_1lp += wstats[r].rels_1lp;
            wave_stats.rels_2lp += wstats[r].rels_2lp;
            wave_stats.rels_3lp += wstats[r].rels_3lp;
            bad_div_out += wbad[r];
        }
        cum_gstats.cpu_drain_ms += now_ms() - td0;
        return ok_status();
    }

    status run_wave(const exec &e, const gnfs_poly &P, const gnfs_fb &fb, const gnfs_sieve_params &params,
                    const gnfs_gpu_params &gp, gnfs_rel_pool &pool, frame &scratch,
                    gnfs_sieve_stats *stats_out) noexcept {
        if (stats_out) *stats_out = {};
        if (params.I < 8u || params.I > 14u) return status{code::unsupported, subject::domain, 0, params.I, 14u};

        const uint32_t W = 1u << params.I;
        const uint32_t J = (params.J > 0u && params.J <= (W >> 1u)) ? params.J : (W >> 1u);
        const double tw0 = now_ms();

        status s = init(P, fb, params.I, J, gp, scratch);
        if (!s.ok()) return s;

        const float fudge0 = gnfs_auto_fudge(params.lpb0, params.mfb0, params.fudge0);
        const float fudge1 = gnfs_auto_fudge(params.lpb1, params.mfb1, params.fudge1);

        uint64_t q_cur = params.q_min ? params.q_min : (uint64_t(fb.lim1) + 1ull);
        if ((q_cur & 1ull) == 0u) ++q_cur;
        if (q_cur < 3ull) q_cur = 3ull;
        const uint64_t q_max = params.q_max ? params.q_max : (q_cur + 200000000ull);
        pend_n = 0u;
        pend_pos = 0u;

        gnfs_sieve_stats ws{};
        uint64_t bad_div = 0ull;

        auto need_more = [&]() noexcept -> bool {
            if (params.target_rels && pool.size() >= params.target_rels) return false;
            if (pool.size() >= pool.rel_cap) return false;
            return true;
        };

        // Triple-buffered async FIFO ring (2 slots when legacy): keeps >= 2 batches queued on st_gpu
        // so GPU stays 100% saturated even across WDDM command-buffer submission boundaries!
        const uint32_t ring_n = use_gpu_k3 ? kRingSlots : 2u;
        uint32_t head = 0u, tail = 0u, in_flight_cnt = 0u;
        while (in_flight_cnt + 1u < ring_n && need_more()) {
            if (fill_sq_batch(P, q_cur, q_max, slots[tail]) == 0u) break;
            s = launch_slot(slots[tail], params, fudge0, fudge1);
            if (!s.ok()) return s;
            tail = (tail + 1u) % ring_n;
            ++in_flight_cnt;
        }

        while (in_flight_cnt > 0u) {
            if (in_flight_cnt < ring_n && need_more()) {
                if (fill_sq_batch(P, q_cur, q_max, slots[tail]) > 0u) {
                    s = launch_slot(slots[tail], params, fudge0, fudge1);
                    if (!s.ok()) return s;
                    tail = (tail + 1u) % ring_n;
                    ++in_flight_cnt;
                }
            }

            s = drain_slot(e, P, fb, params, slots[head], pool, scratch, ws, bad_div);
            if (!s.ok()) return s;
            head = (head + 1u) % ring_n;
            --in_flight_cnt;

            // If target_rels is satisfied after draining `head`, sync remaining pre-launched slots cleanly
            // without advancing `ws.q_last` past `head`, so the next wave resumes seamlessly!
            if (!need_more() && params.target_rels > 0u && in_flight_cnt > 0u) {
                while (in_flight_cnt > 0u) {
                    if (slots[head].in_flight) {
                        s = gpu::event_sync(slots[head].ev_done);
                        slots[head].in_flight = false;
                        if (!s.ok()) return s;
                    }
                    head = (head + 1u) % ring_n;
                    --in_flight_cnt;
                }
                break;
            }
        }

        cum_gstats.bad_div_checks += bad_div;
        cum_gstats.wall_ms += now_ms() - tw0;
        if (stats_out) *stats_out = ws;
        return ok_status();
    }
};

struct gpu_run_bridge {
    gnfs_gpu_session sess;
    gnfs_gpu_params gp{};
};

status gnfs_gpu_sieve_bridge_cb(void *ctx, const exec &e, const gnfs_poly &P, const gnfs_fb &fb,
                                const gnfs_sieve_params &params, gnfs_rel_pool &pool, frame &scratch,
                                gnfs_sieve_stats *stats) noexcept {
    auto *br = static_cast<gpu_run_bridge *>(ctx);
    return br->sess.run_wave(e, P, fb, params, br->gp, pool, scratch, stats);
}

status gnfs_gpu_poly_bridge_cb(void *ctx, const exec &e, const core::limb *N, size_t nm,
                               const gnfs::poly_select_params &params, gnfs::gnfs_poly &best_out,
                               gnfs::poly_select_stats *stats, bool *found_factor, core::limb *factor_out,
                               size_t *factor_limbs) noexcept {
    auto *br = static_cast<gpu_run_bridge *>(ctx);
    // Keep small c35..c70 on pure CPU (already <0.3s); use GPU Stage-1 for >=75 digits (deg 4/5)!
    size_t n_eff = nm;
    while (n_eff > 0 && N[n_eff - 1] == 0) --n_eff;
    const uint32_t nbits = n_eff ? (uint32_t(n_eff - 1u) * 64u + uint32_t(64 - __builtin_clzll(N[n_eff - 1]))) : 0u;
    if (double(nbits) * 0.3010299956639812 < 75.0) {
        return gnfs_poly_select(e, N, nm, params, best_out, stats, found_factor, factor_out, factor_limbs);
    }
    gnfs_poly_gpu_params pgp{};
    pgp.device_id = br->gp.device_id;
    pgp.enable_timing = br->gp.enable_timing;
    return gnfs_poly_select_gpu(e, N, nm, params, pgp, best_out, stats, nullptr, found_factor, factor_out,
                                factor_limbs);
}

status gnfs_gpu_la_bridge_cb(void *ctx, const gf2_matrix &M, const exec &e, uint64_t *deps, gf2_solve_result &out,
                             uint64_t seed) noexcept {
    auto *br = static_cast<gpu_run_bridge *>(ctx);
    // Release sieve bucket VRAM before launching GPU 128-bit Block Lanczos to minimize peak VRAM!
    br->sess.release();
    gf2_gpu_params blp{};
    blp.device_id = br->gp.device_id;
    return gf2_block_lanczos_gpu(M, e, deps, out, blp, seed);
}

}  // namespace

status gnfs_gpu_sieve_run(const exec &e, const gnfs_poly &P, const gnfs_fb &fb, const gnfs_sieve_params &params,
                          const gnfs_gpu_params &gp, gnfs_rel_pool &pool, frame &scratch, gnfs_sieve_stats *stats,
                          gnfs_gpu_sieve_stats *gstats) noexcept {
    gnfs_gpu_session sess;
    const status s = sess.run_wave(e, P, fb, params, gp, pool, scratch, stats);
    if (gstats) *gstats = sess.cum_gstats;
    sess.release();
    return s;
}

status gnfs_gpu_run(const exec &e, const core::limb *n, size_t nm, const gnfs_params &params_in,
                    const gnfs_gpu_params &gp, core::limb *factor_out, factor_result &out, gnfs_stats *stats,
                    gnfs_gpu_sieve_stats *gstats, const plan::tuning &tu) noexcept {
    gpu_run_bridge bridge;
    bridge.gp = gp;

    gnfs_params p = params_in;
    p.sieve_cb = gnfs_gpu_sieve_bridge_cb;
    p.sieve_ctx = &bridge;
    if (gp.use_gpu_poly && p.poly_select_cb == nullptr) {
        p.poly_select_cb = gnfs_gpu_poly_bridge_cb;
        p.poly_select_ctx = &bridge;
    }
    if (gp.use_gpu_la && p.la_solve_cb == nullptr) {
        p.la_solve_cb = gnfs_gpu_la_bridge_cb;
        p.la_solve_ctx = &bridge;
    }

    const status s = gnfs_run(e, n, nm, p, factor_out, out, stats, tu);
    if (gstats) *gstats = bridge.sess.cum_gstats;
    bridge.sess.release();
    return s;
}

}  // namespace sbn4::factor
