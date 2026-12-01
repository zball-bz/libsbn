// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host heterogeneous GPU+CPU SIQS driver & GF(2) SpMV wrapper.
// Never includes <hip/...> or <cuda...>; calls sbn4::gpu and sbn4::factor::siqs_gpu_ops exclusively.
// Whole-A-polynomial GPU-resident pipeline:
//   GPU runs entire A-polynomials (K0 -> K12 fused bucket -> K3 32KB LDS sieve -> K4 exact resieve ->
//   K6 multi-limb trial division & SPRP-2 cofactor filter), accumulating ONLY the ~4% valid relations
//   into a single ~544-816 KB whole-A-poly D2H buffer (~100x less PCIe traffic, 32-128x fewer syncs!).
//   Background CPU workers emit full/1LP relations and run 64-way AVX-512 IFMA `cofact_batch` on 2LP.
#include "factor/gpu/siqs_gpu.hpp"
#include "factor/gpu/gf2_gpu.hpp"
#include "common/algo.hpp"
#include "common/machine.hpp"
#include "factor/cofact.hpp"
#include "factor/filter.hpp"
#include "factor/gf2.hpp"
#include "factor/siqs_internal.hpp"
#include "plan/mod.hpp"
#include <atomic>
#include <chrono>
#include <cstring>

namespace sbn4::factor {

namespace {

using namespace siqs_detail;

inline constexpr uint32_t kLocalBatchRels = 512u;
inline constexpr uint32_t kLocalBatchFb = 24576u;
inline constexpr uint32_t kPendingFbCap = 8192u;
inline constexpr uint32_t kSeenHalfWords = siqs_shared::kSeenWords / 2u;
inline constexpr int kRingSlots = 3;

inline uint32_t hash_lp_bit(uint64_t lp) noexcept {
    uint64_t h = lp * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    return uint32_t((h >> 32) & (kSeenHalfWords * 64u - 1u));
}

size_t siqs_extra_fb_cb(void *ctx, size_t rel_idx, uint32_t *out, size_t cap) noexcept {
    const auto *sh = static_cast<const siqs_shared *>(ctx);
    const relation_rec &rel = sh->pool.rels[rel_idx];
    const a_poly_rec &ap = sh->a_polys[rel.a_poly_id];
    const size_t n = ap.s < cap ? ap.s : cap;
    for (size_t i = 0; i < n; ++i) out[i] = ap.fb_idx[i];
    return n;
}

bool try_record_direct_factor_gpu(siqs_shared &sh, const core::limb *u, size_t un) noexcept {
    if (un == 0) return false;
    core::limb a[kMaxLimbs], b[kMaxLimbs];
    size_t an = un, bn = sh.nm;
    std::memcpy(a, u, an * sizeof(core::limb));
    std::memcpy(b, sh.n, bn * sizeof(core::limb));
    while (an > 0 && a[an - 1] == 0) --an;
    while (bn > 0 && b[bn - 1] == 0) --bn;
    if (an == 0 || bn == 0) return false;

    auto rshift_bits = [](core::limb *v, size_t &vn, unsigned shift) noexcept {
        if (!shift || !vn) return;
        const size_t ws = shift >> 6;
        const unsigned bs = shift & 63u;
        if (ws >= vn) {
            vn = 0;
            return;
        }
        if (bs == 0) {
            for (size_t i = 0; i + ws < vn; ++i) v[i] = v[i + ws];
        } else {
            for (size_t i = 0; i + ws < vn; ++i) {
                uint64_t lo = v[i + ws] >> bs;
                uint64_t hi = (i + ws + 1u < vn) ? (v[i + ws + 1u] << (64u - bs)) : 0ull;
                v[i] = lo | hi;
            }
        }
        vn -= ws;
        while (vn > 0 && v[vn - 1] == 0) --vn;
    };
    auto ctz_limbs = [](const core::limb *v, size_t vn) noexcept -> unsigned {
        for (size_t i = 0; i < vn; ++i) {
            if (v[i]) return unsigned(i * 64u + unsigned(__builtin_ctzll(v[i])));
        }
        return 0u;
    };

    rshift_bits(a, an, ctz_limbs(a, an));
    rshift_bits(b, bn, ctz_limbs(b, bn));
    while (an > 0 && bn > 0) {
        int c = ucmp(a, an, b, bn);
        if (c == 0) break;
        if (c > 0) {
            an = usub(a, a, an, b, bn);
            rshift_bits(a, an, ctz_limbs(a, an));
        } else {
            bn = usub(b, b, bn, a, an);
            rshift_bits(b, bn, ctz_limbs(b, bn));
        }
    }
    if (an == 0 || (an == 1 && a[0] == 1)) return false;
    if (ucmp(a, an, sh.n, sh.nm) == 0) return false;

    uint32_t expected = 0;
    if (sh.direct_factor_found.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
        std::memcpy(sh.direct_factor, a, an * sizeof(core::limb));
        sh.direct_factor_n = an;
        sh.stop_flag.store(1u, std::memory_order_release);
    }
    return true;
}

struct gpu_pending_cofact {
    nt::u128 cof;
    uint32_t a_id;
    int32_t x;
    uint16_t b_idx;
    uint16_t fac_off;
    uint16_t fac_cnt;
    uint8_t q_neg;
    uint8_t is_q2;
};

// Persistent per-CPU-worker relation emitter & 64-way AVX-512 IFMA 2LP cofactorization buffer.
// Persists across A-polynomials so cofact_batch ALWAYS executes full 64-slot batches!
struct gpu_tdiv_worker {
    relation_rec *local_rels = nullptr;
    uint32_t *local_fb = nullptr;
    gpu_pending_cofact *pend_cof = nullptr;
    uint32_t *pend_fb = nullptr;
    uint32_t loc_r = 0;
    uint32_t loc_f = 0;
    uint32_t loc_full = 0;
    uint32_t loc_lp1 = 0;
    uint32_t loc_lp2 = 0;
    uint32_t loc_est_cyc = 0;
    uint32_t pend_cnt = 0;
    uint32_t pend_fb_used = 0;

    static size_t bytes_needed() noexcept {
        return kLocalBatchRels * sizeof(relation_rec) + kLocalBatchFb * sizeof(uint32_t) +
               kCofactBatchMax * sizeof(gpu_pending_cofact) + kPendingFbCap * sizeof(uint32_t) + 1024u;
    }

    void init(frame &f) noexcept {
        local_rels = f.take<relation_rec>(kLocalBatchRels);
        local_fb = f.take<uint32_t>(kLocalBatchFb);
        pend_cof = f.take<gpu_pending_cofact>(kCofactBatchMax);
        pend_fb = f.take<uint32_t>(kPendingFbCap);
        loc_r = loc_f = loc_full = loc_lp1 = loc_lp2 = loc_est_cyc = 0u;
        pend_cnt = pend_fb_used = 0u;
    }

    void flush_local(siqs_shared &sh) noexcept {
        if (loc_r == 0u) return;
        size_t rbase = 0, fbase = 0;
        if (sh.pool.reserve(loc_r, loc_f, rbase, fbase)) {
            for (uint32_t i = 0; i < loc_r; ++i) local_rels[i].fb_offset += uint32_t(fbase);
            std::memcpy(sh.pool.rels + rbase, local_rels, loc_r * sizeof(relation_rec));
            if (loc_f) std::memcpy(sh.pool.fb_ids + fbase, local_fb, loc_f * sizeof(uint32_t));
            sh.full_rels.fetch_add(loc_full, std::memory_order_relaxed);
            sh.lp1_rels.fetch_add(loc_lp1, std::memory_order_relaxed);
            sh.lp2_rels.fetch_add(loc_lp2, std::memory_order_relaxed);
            uint32_t tot_est = sh.est_cycles.fetch_add(loc_est_cyc, std::memory_order_acq_rel) + loc_est_cyc;
            if (tot_est >= sh.target_est_rels.load(std::memory_order_acquire))
                sh.stop_flag.store(1u, std::memory_order_release);
        } else {
            sh.stop_flag.store(1u, std::memory_order_release);
        }
        loc_r = loc_f = loc_full = loc_lp1 = loc_lp2 = loc_est_cyc = 0u;
    }

    void emit_relation(siqs_shared &sh, uint32_t a_id, int32_t x, uint16_t rel_b_idx, bool q_neg, uint8_t is_q2,
                       const uint32_t *fbuf, uint16_t fcnt, const uint64_t rel_lps[max_relation_lps],
                       uint8_t rel_nlp) noexcept {
        if (rel_nlp == 0u) {
            ++loc_full;
            ++loc_est_cyc;
        } else if (rel_nlp == 1u) {
            ++loc_lp1;
            const uint32_t bpos = hash_lp_bit(rel_lps[0]);
            const uint64_t bmask = 1ull << (bpos & 63u);
            const uint64_t prev = sh.lp_seen[bpos >> 6].fetch_or(bmask, std::memory_order_relaxed);
            if (prev & bmask) ++loc_est_cyc;
        } else {
            ++loc_lp2;
            if (rel_lps[0] == rel_lps[1]) {
                ++loc_est_cyc;
            } else {
                const uint32_t b0 = hash_lp_bit(rel_lps[0]);
                const uint32_t b1 = hash_lp_bit(rel_lps[1]);
                const uint64_t m0 = 1ull << (b0 & 63u);
                const uint64_t m1 = 1ull << (b1 & 63u);
                const bool s1_0 = (sh.lp_seen[b0 >> 6].load(std::memory_order_relaxed) & m0) != 0u;
                const bool s1_1 = (sh.lp_seen[b1 >> 6].load(std::memory_order_relaxed) & m1) != 0u;
                const uint64_t p2_0 = sh.lp_seen[kSeenHalfWords + (b0 >> 6)].fetch_or(m0, std::memory_order_relaxed);
                const uint64_t p2_1 = sh.lp_seen[kSeenHalfWords + (b1 >> 6)].fetch_or(m1, std::memory_order_relaxed);
                if (s1_0 && s1_1) {
                    ++loc_est_cyc;
                } else if ((s1_0 || (p2_0 & m0)) && (s1_1 || (p2_1 & m1)) && ((loc_lp2 & 3u) == 0u)) {
                    ++loc_est_cyc;
                }
            }
        }

        if (loc_r >= kLocalBatchRels || loc_f + fcnt > kLocalBatchFb) flush_local(sh);

        relation_rec &rec = local_rels[loc_r++];
        for (unsigned j = 0; j < max_relation_lps; ++j) rec.lp[j] = rel_lps[j];
        rec.fb_offset = loc_f;
        rec.a_poly_id = a_id;
        rec.x = x;
        rec.b_idx = rel_b_idx;
        rec.fb_count = fcnt;
        rec.num_lp = rel_nlp;
        rec.neg = q_neg ? 1u : 0u;
        rec.flags = is_q2;
        if (fcnt) std::memcpy(local_fb + loc_f, fbuf, fcnt * sizeof(uint32_t));
        loc_f += fcnt;
        if (loc_est_cyc >= 32u) flush_local(sh);
    }

    void flush_pending(siqs_shared &sh) noexcept {
        if (pend_cnt == 0u) return;
        const factor_base &fb = sh.fb;
        nt::u128 cofs[kCofactBatchMax];
        cofact_slot_result res[kCofactBatchMax];
        for (uint32_t i = 0u; i < pend_cnt; ++i) cofs[i] = pend_cof[i].cof;
        cofact_batch(cofs, pend_cnt, fb.max_prime, sh.cfg.lp1_bound, 2u, res);
        for (uint32_t i = 0u; i < pend_cnt; ++i) {
            if (!res[i].ok) continue;
            const gpu_pending_cofact &pc = pend_cof[i];
            uint32_t fbuf[256];
            uint16_t fcnt = pc.fac_cnt;
            if (fcnt) std::memcpy(fbuf, pend_fb + pc.fac_off, fcnt * sizeof(uint32_t));
            bool good = true;
            for (uint8_t j = 0u; j < res[i].nfb; ++j) {
                const uint32_t fp = res[i].fb_primes[j];
                const uint32_t *it = algo::lower_bound(fb.prime, fb.prime + fb.size, fp);
                if (it != fb.prime + fb.size && *it == fp) {
                    if (fcnt < 256u) fbuf[fcnt++] = uint32_t(it - fb.prime);
                } else {
                    good = false;
                    break;
                }
            }
            if (!good) continue;
            uint64_t rlps[max_relation_lps] = {0, 0, 0};
            for (uint8_t j = 0u; j < res[i].nlp; ++j) rlps[j] = res[i].lps[j];
            emit_relation(sh, pc.a_id, pc.x, pc.b_idx, pc.q_neg != 0u, pc.is_q2, fbuf, fcnt, rlps, res[i].nlp);
        }
        pend_cnt = 0u;
        pend_fb_used = 0u;
    }
};

// Whole-A-polynomial GPU accumulation slot:
//   [0 .. 32B)                       header (uint32_t[4]: rel_cnt, fac_cnt, ovf_cnt, surv_cnt)
//   [32B .. 32B + rel_cap*32B)       siqs_gpu_rel_rec rels[rel_cap]
//   [+fac_cap*4B)                    uint32_t facs[fac_cap]
struct gpu_apoly_slot {
    siqs_gpu_a_poly_desc *d_ap_desc = nullptr;
    siqs_gpu_a_poly_desc *h_ap_desc = nullptr;
    uint8_t *d_buf = nullptr;
    uint8_t *h_buf = nullptr;
    uint32_t rel_cap = 0;
    uint32_t fac_cap = 0;
    size_t rel_off_bytes = 32u;
    size_t fac_off_bytes = 0;
    size_t buf_bytes = 0;

    gpu::event_t ev_done = nullptr;  // DisableTiming fast sync event
    // Optional low-overhead diagnostic timing events (9 events per ENTIRE A-poly, only when timing=true)
    gpu::event_t ev_ap0 = nullptr;
    gpu::event_t ev_ap1 = nullptr;
    gpu::event_t ev_k0a = nullptr;
    gpu::event_t ev_s[6]{};
    gpu::event_t ev_k6[2]{};

    bool in_flight = false;
    uint32_t a_id = 0;
    uint32_t num_chunks = 0;
    uint32_t num_k6_groups = 0;
    uint32_t b_count = 0;

    uint32_t *d_hdr() const noexcept { return reinterpret_cast<uint32_t *>(d_buf); }
    siqs_gpu_rel_rec *d_rels() const noexcept { return reinterpret_cast<siqs_gpu_rel_rec *>(d_buf + rel_off_bytes); }
    uint32_t *d_facs() const noexcept { return reinterpret_cast<uint32_t *>(d_buf + fac_off_bytes); }

    const uint32_t *h_hdr() const noexcept { return reinterpret_cast<const uint32_t *>(h_buf); }
    const siqs_gpu_rel_rec *h_rels() const noexcept {
        return reinterpret_cast<const siqs_gpu_rel_rec *>(h_buf + rel_off_bytes);
    }
    const uint32_t *h_facs() const noexcept { return reinterpret_cast<const uint32_t *>(h_buf + fac_off_bytes); }

    void release() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (ev_k6[i]) {
                gpu::event_destroy(ev_k6[i]);
                ev_k6[i] = nullptr;
            }
        }
        for (int i = 0; i < 6; ++i) {
            if (ev_s[i]) {
                gpu::event_destroy(ev_s[i]);
                ev_s[i] = nullptr;
            }
        }
        if (ev_k0a) {
            gpu::event_destroy(ev_k0a);
            ev_k0a = nullptr;
        }
        if (ev_ap1) {
            gpu::event_destroy(ev_ap1);
            ev_ap1 = nullptr;
        }
        if (ev_ap0) {
            gpu::event_destroy(ev_ap0);
            ev_ap0 = nullptr;
        }
        if (ev_done) {
            gpu::event_destroy(ev_done);
            ev_done = nullptr;
        }
        gpu::free_device(d_buf);
        gpu::free_host_pinned(h_buf);
        gpu::free_device(d_ap_desc);
        gpu::free_host_pinned(h_ap_desc);
        d_buf = h_buf = nullptr;
        d_ap_desc = h_ap_desc = nullptr;
        rel_cap = fac_cap = 0;
        buf_bytes = 0;
        in_flight = false;
    }

    status allocate(uint32_t r_cap, uint32_t f_cap, bool enable_timing) noexcept {
        rel_cap = r_cap;
        fac_cap = f_cap;
        rel_off_bytes = 32u;
        fac_off_bytes = rel_off_bytes + size_t(r_cap) * sizeof(siqs_gpu_rel_rec);
        buf_bytes = fac_off_bytes + size_t(f_cap) * sizeof(uint32_t);
        status st = gpu::event_create_fast(ev_done);
        if (st.ok() && enable_timing) {
            st = gpu::event_create(ev_ap0);
            if (st.ok()) st = gpu::event_create(ev_ap1);
            if (st.ok()) st = gpu::event_create(ev_k0a);
            for (int i = 0; st.ok() && i < 6; ++i) st = gpu::event_create(ev_s[i]);
            for (int i = 0; st.ok() && i < 2; ++i) st = gpu::event_create(ev_k6[i]);
        }
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_ap_desc), sizeof(siqs_gpu_a_poly_desc));
        if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_ap_desc), sizeof(siqs_gpu_a_poly_desc));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_buf), buf_bytes);
        if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_buf), buf_bytes);
        if (!st.ok()) release();
        return st;
    }
};

struct gpu_siqs_ctx {
    siqs_gpu_ops ops{};
    gpu::stream_t st_gpu = nullptr;
    siqs_gpu_fb_dev fb{};
    siqs_gpu_n_desc *d_n_desc = nullptr;
    uint32_t *d_soln1 = nullptr;
    uint32_t *d_soln2 = nullptr;
    uint32_t *d_b_ainv = nullptr;
    uint32_t *d_bkt_data = nullptr;
    uint16_t *d_bkt_data16 = nullptr;
    uint32_t *d_bkt_len = nullptr;
    uint32_t *d_soln_p16 = nullptr;
    uint32_t *d_soln_p32 = nullptr;
    // Shared per-chunk survivor scratch in VRAM (reused sequentially across chunks on st_gpu)
    uint32_t *d_rep_cnt = nullptr;
    uint32_t *d_rep_upos = nullptr;
    uint32_t *d_rep_hit_cnt = nullptr;
    uint32_t *d_rep_hits = nullptr;
    gpu_apoly_slot slots[kRingSlots]{};
    uint32_t multiprocessors = 20u;
    uint32_t eff_bkt_cap = 0;
    uint32_t k6_b_cap = 0;
    uint32_t kn_n = 0;
    bool timing = false;

    ~gpu_siqs_ctx() {
        for (int i = 0; i < kRingSlots; ++i) slots[i].release();
        gpu::free_device(d_rep_cnt);
        gpu::free_device(d_rep_upos);
        gpu::free_device(d_rep_hit_cnt);
        gpu::free_device(d_rep_hits);
        gpu::free_device(d_soln_p32);
        gpu::free_device(d_soln_p16);
        gpu::free_device(d_bkt_data16);
        gpu::free_device(d_bkt_data);
        gpu::free_device(d_bkt_len);
        gpu::free_device(d_soln1);
        gpu::free_device(d_soln2);
        gpu::free_device(d_b_ainv);
        gpu::free_device(d_n_desc);
        gpu::free_device(fb.d_blk_rem32);
        gpu::free_device(fb.d_blk_rem16);
        gpu::free_device(fb.d_plog16);
        gpu::free_device(fb.d_prime);
        gpu::free_device(fb.d_sqrt_kn);
        gpu::free_device(fb.d_pinv32);
        gpu::free_device(fb.d_qmax32);
        gpu::free_device(fb.d_barrett32);
        gpu::free_device(fb.d_barrett_m);
        gpu::free_device(fb.d_logp);
        gpu::free_device(fb.d_block_thresh);
        if (st_gpu) gpu::stream_destroy(st_gpu);
        siqs_gpu_release_ops(ops);
    }
};

struct apoly_finish_job {
    siqs_shared *sh = nullptr;
    gpu_tdiv_worker *workers = nullptr;
    const gpu_apoly_slot *slot = nullptr;
    uint32_t rel_cnt = 0;
    std::atomic<uint32_t> next_r{0};
};

void apoly_finish_worker_fn(void *p, unsigned rank, unsigned /*width*/) {
    auto &job = *static_cast<apoly_finish_job *>(p);
    siqs_shared &sh = *job.sh;
    const gpu_apoly_slot &slot = *job.slot;
    const siqs_gpu_rel_rec *rels = slot.h_rels();
    const uint32_t *facs = slot.h_facs();
    const uint32_t rel_cnt = job.rel_cnt;
    const uint32_t fac_cap = slot.fac_cap;
    gpu_tdiv_worker &wk = job.workers[rank];

    while (true) {
        const uint32_t lo = job.next_r.fetch_add(32u, std::memory_order_relaxed);
        if (lo >= rel_cnt) break;
        const uint32_t hi = (lo + 32u < rel_cnt) ? (lo + 32u) : rel_cnt;
        for (uint32_t r = lo; r < hi; ++r) {
            const siqs_gpu_rel_rec &rec = rels[r];
            if (rec.kind == 3u) {
                // Rare direct factor u^2 == kN found on GPU
                const a_poly_rec &ap = sh.a_polys[rec.a_id];
                sint cur_b, u_val;
                reconstruct_b(ap, rec.b_idx, cur_b);
                smul_i64(u_val, ap.a, ap.is_q2 ? (int64_t(rec.x) * 2) : int64_t(rec.x));
                sadd(u_val, u_val, cur_b);
                try_record_direct_factor_gpu(sh, u_val.d, u_val.n);
                continue;
            }
            if (rec.fac_off + rec.fac_cnt > fac_cap) continue;
            const uint32_t *fbuf = facs + rec.fac_off;

            if (rec.kind == 0u) {
                const uint64_t rlps[max_relation_lps] = {0, 0, 0};
                wk.emit_relation(sh, rec.a_id, rec.x, rec.b_idx, rec.q_neg != 0u, rec.is_q2, fbuf, rec.fac_cnt, rlps,
                                 0u);
            } else if (rec.kind == 1u) {
                const uint64_t rlps[max_relation_lps] = {rec.cof, 0, 0};
                wk.emit_relation(sh, rec.a_id, rec.x, rec.b_idx, rec.q_neg != 0u, rec.is_q2, fbuf, rec.fac_cnt, rlps,
                                 1u);
            } else if (rec.kind == 2u) {
                if (wk.pend_cnt >= kCofactBatchMax || wk.pend_fb_used + rec.fac_cnt > kPendingFbCap) {
                    wk.flush_pending(sh);
                }
                gpu_pending_cofact &pc = wk.pend_cof[wk.pend_cnt++];
                pc.cof = nt::u128(rec.cof);
                pc.a_id = rec.a_id;
                pc.x = rec.x;
                pc.b_idx = rec.b_idx;
                pc.fac_off = uint16_t(wk.pend_fb_used);
                pc.fac_cnt = rec.fac_cnt;
                pc.q_neg = rec.q_neg;
                pc.is_q2 = rec.is_q2;
                if (rec.fac_cnt) std::memcpy(wk.pend_fb + wk.pend_fb_used, fbuf, rec.fac_cnt * sizeof(uint32_t));
                wk.pend_fb_used += rec.fac_cnt;
            }
        }
    }
}

struct flush_workers_job {
    siqs_shared *sh = nullptr;
    gpu_tdiv_worker *workers = nullptr;
};

void flush_workers_fn(void *p, unsigned rank, unsigned /*width*/) {
    auto &j = *static_cast<flush_workers_job *>(p);
    j.workers[rank].flush_pending(*j.sh);
    j.workers[rank].flush_local(*j.sh);
}

void fill_a_poly_desc(const a_poly_rec &ap, const sint &b0, siqs_gpu_a_poly_desc &desc) noexcept {
    std::memset(&desc, 0, sizeof(desc));
    desc.s = ap.s;
    desc.is_q2 = ap.is_q2;
    desc.a_n = uint32_t(ap.a.n);
    desc.b0_n = uint32_t(b0.n);
    desc.b0_plus_a = ap.b0_plus_a;
    for (size_t i = 0; i < ap.a.n; ++i) desc.a_limbs[i] = ap.a.d[i];
    for (size_t i = 0; i < b0.n; ++i) desc.b0_limbs[i] = b0.d[i];
    for (uint32_t v = 0; v < ap.s; ++v) {
        desc.fb_idx[v] = ap.fb_idx[v];
        desc.b_n[v] = uint32_t(ap.B[v].n);
        for (size_t j = 0; j < ap.B[v].n; ++j) desc.B_limbs[v][j] = ap.B[v].d[j];
    }
}

// Enqueue an ENTIRE A-polynomial (all 2^(s-1) B-polys = `num_chunks` chunks) on `st_gpu`
// followed by ONE single ~544-816 KB D2H copy of ONLY the GPU-filtered ~4% valid relations!
status enqueue_apoly_gpu(gpu_siqs_ctx &gctx, const gpu::arch_profile &prof, uint32_t max_reps_per_b,
                         uint32_t max_hits_per_rep, uint32_t a_id, const a_poly_rec &ap, const sint &b0,
                         uint32_t eff_b_log, gpu_apoly_slot &slot) noexcept {
    const uint32_t b_batch = 1u << eff_b_log;
    const uint32_t b_count = 1u << (ap.s - 1u);
    const uint32_t num_chunks = b_count >> eff_b_log;
    const uint32_t max_grp = (gctx.k6_b_cap >= b_batch) ? (gctx.k6_b_cap / b_batch) : 1u;
    const uint32_t eff_group = (max_grp < num_chunks) ? max_grp : num_chunks;
    const uint32_t num_k6_groups = num_chunks / eff_group;
    const uint32_t slice_mult = (gctx.fb.slices.num_slices > 0u) ? gctx.fb.slices.num_slices : 1u;
    const uint32_t bkt_len_cnt =
        (gctx.fb.med_end_gpu < gctx.fb.fb_size) ? (slice_mult * b_batch * gctx.fb.num_blocks) : 0u;
    uint32_t *d_bkt_len_zero = bkt_len_cnt ? gctx.d_bkt_len : nullptr;

    siqs_gpu_chunk_dev ck{};
    ck.b_batch_log = eff_b_log;
    ck.b_batch = b_batch;
    ck.multiprocessors = gctx.multiprocessors;
    ck.bkt_cap = gctx.eff_bkt_cap;
    ck.radix_wgs = prof.radix_wgs_per_b;
    ck.max_reps_per_b = max_reps_per_b;
    ck.max_hits_per_rep = max_hits_per_rep;
    ck.d_bkt_data = gctx.d_bkt_data;
    ck.d_bkt_data16 = gctx.d_bkt_data16;
    ck.d_bkt_len = gctx.d_bkt_len;
    ck.d_soln_p16 = gctx.d_soln_p16;
    ck.d_soln_p32 = gctx.d_soln_p32;

    siqs_gpu_apoly_out aout{};
    aout.d_hdr = slot.d_hdr();
    aout.d_rels = slot.d_rels();
    aout.d_facs = slot.d_facs();
    aout.rel_cap = slot.rel_cap;
    aout.fac_cap = slot.fac_cap;
    aout.a_id = a_id;
    aout.chunk_b_batch = b_batch;

    fill_a_poly_desc(ap, b0, *slot.h_ap_desc);
    status st = gpu::memcpy_h2d(slot.d_ap_desc, slot.h_ap_desc, sizeof(siqs_gpu_a_poly_desc), gctx.st_gpu);
    if (!st.ok()) return st;

    const uint32_t sample_chunk = (num_chunks > 1u) ? 1u : 0u;
    if (gctx.timing) (void)gpu::event_record(slot.ev_ap0, gctx.st_gpu);

    for (uint32_t chunk_idx = 0u; chunk_idx < num_chunks; ++chunk_idx) {
        const uint32_t sub = chunk_idx & (eff_group - 1u);
        const uint32_t sub_b_off = sub * b_batch;
        ck.d_rep_cnt = gctx.d_rep_cnt + sub_b_off;
        ck.d_rep_upos = gctx.d_rep_upos + size_t(sub_b_off) * max_reps_per_b;
        ck.d_rep_hit_cnt = gctx.d_rep_hit_cnt + size_t(sub_b_off) * max_reps_per_b;
        ck.d_rep_hits = gctx.d_rep_hits + size_t(sub_b_off) * max_reps_per_b * max_hits_per_rep;
        uint32_t *d_rep_zero = (sub == 0u) ? gctx.d_rep_cnt : nullptr;
        const uint32_t rep_zero_n = (sub == 0u) ? (eff_group * b_batch) : 0u;

        const bool rec_sample = gctx.timing && (chunk_idx == sample_chunk);
        if (rec_sample) (void)gpu::event_record(slot.ev_s[0], gctx.st_gpu);

        if (chunk_idx == 0u) {
            st = gctx.ops.init_a_poly(gctx.fb, slot.d_ap_desc, ap.s, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv,
                                      d_bkt_len_zero, bkt_len_cnt, d_rep_zero, rep_zero_n, aout.d_hdr, gctx.st_gpu);
            if (st.ok() && gctx.timing) (void)gpu::event_record(slot.ev_k0a, gctx.st_gpu);
        } else {
            const uint32_t g_prev = (chunk_idx - 1u) ^ ((chunk_idx - 1u) >> 1u);
            const uint32_t g_curr = chunk_idx ^ (chunk_idx >> 1u);
            const uint32_t hi_bit = unsigned(__builtin_ctz(g_prev ^ g_curr));
            const uint32_t v = eff_b_log + hi_bit + 1u;
            const bool add_delta = ((g_curr >> hi_bit) & 1u) != 0u;
            const uint32_t *d_delta = gctx.d_b_ainv + size_t(v) * gctx.fb.fb_stride;
            st = gctx.ops.step_chunk(gctx.fb, d_delta, add_delta, gctx.d_soln1, gctx.d_soln2, d_bkt_len_zero,
                                     bkt_len_cnt, d_rep_zero, rep_zero_n, gctx.st_gpu);
        }
        if (!st.ok()) return st;
        if (rec_sample) (void)gpu::event_record(slot.ev_s[1], gctx.st_gpu);

        // K12: Single-pass fused large-prime scatter + LDS radix bucketing (no d_flat_buf, no K2!)
        {
            gpu::func_t fn12 = (eff_b_log == 4u) ? gctx.ops.fn_fused_bucket_b4
                               : (eff_b_log == 5u ? gctx.ops.fn_fused_bucket_b5
                                                  : (eff_b_log == 6u ? gctx.ops.fn_fused_bucket_b6 : nullptr));
            if (fn12 && gctx.fb.med_end_gpu < gctx.fb.fb_size) {
                uint32_t med_end = gctx.fb.med_end_gpu;
                uint32_t fb_size = gctx.fb.fb_size;
                uint32_t fb_stride = gctx.fb.fb_stride;
                uint32_t total_len = gctx.fb.total_len;
                uint32_t num_blocks = gctx.fb.num_blocks;
                uint32_t bkt_cap = ck.bkt_cap;
                void *params[] = {&gctx.fb.d_prime, &gctx.fb.d_logp, &gctx.d_soln1,  &gctx.d_soln2,
                                  &gctx.d_b_ainv,   &med_end,        &fb_size,       &fb_stride,
                                  &total_len,       &num_blocks,     &bkt_cap,       &ck.d_bkt_data,
                                  &ck.d_bkt_len};
                const uint32_t gx = (fb_size - med_end + 255u) / 256u;
                st = gpu::launch_func(fn12, gx, 1u, 1u, 256u, 1u, 1u, 0u, gctx.st_gpu, params);
            } else {
                st = gctx.ops.fused_bucket(gctx.fb, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv, ck, gctx.st_gpu);
            }
        }
        if (!st.ok()) return st;
        if (rec_sample) (void)gpu::event_record(slot.ev_s[2], gctx.st_gpu);

        // K3: 32 KB LDS block sieve (load-balanced Tier A0/A1/B0/B1/C + uint4 bucket drain + SWAR scan)
        {
            gpu::func_t fn3 = (eff_b_log == 4u) ? gctx.ops.fn_sieve_block_b4
                              : (eff_b_log == 5u ? gctx.ops.fn_sieve_block_b5
                                                 : (eff_b_log == 6u ? gctx.ops.fn_sieve_block_b6 : nullptr));
            if (fn3) {
                uint32_t spv_end = gctx.fb.spv_end;
                uint32_t ta1 = gctx.fb.tier_a1_start;
                uint32_t tb = gctx.fb.tier_b_start;
                uint32_t tb1 = gctx.fb.tier_b1_start;
                uint32_t tc = gctx.fb.tier_c_start;
                uint32_t med_end = gctx.fb.med_end_gpu;
                uint32_t fb_size = gctx.fb.fb_size;
                uint32_t fb_stride = gctx.fb.fb_stride;
                uint32_t num_blocks = gctx.fb.num_blocks;
                uint32_t bkt_cap = ck.bkt_cap;
                uint32_t mrep = ck.max_reps_per_b;
                void *params[] = {&gctx.fb.d_prime, &gctx.fb.d_barrett32, &gctx.fb.d_logp,   &gctx.fb.d_block_thresh,
                                  &gctx.d_soln1,    &gctx.d_soln2,        &gctx.d_b_ainv,    &spv_end,
                                  &ta1,             &tb,                  &tb1,              &tc,
                                  &med_end,         &fb_size,             &fb_stride,        &num_blocks,
                                  &ck.d_bkt_data,   &ck.d_bkt_len,        &bkt_cap,          &mrep,
                                  &ck.d_rep_cnt,    &ck.d_rep_upos,       &ck.d_rep_hit_cnt};
                st = gpu::launch_func(fn3, num_blocks, b_batch, 1u, 256u, 1u, 1u, 0u, gctx.st_gpu, params);
            } else {
                st = gctx.ops.sieve_block_32k(gctx.fb, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv, ck, gctx.st_gpu);
            }
        }
        if (!st.ok()) return st;
        if (rec_sample) (void)gpu::event_record(slot.ev_s[3], gctx.st_gpu);

        // K4: Exact zero-division GPU resieve over ALL odd FB primes
        {
            gpu::func_t fn4 = (eff_b_log == 4u) ? gctx.ops.fn_resieve_b4
                              : (eff_b_log == 5u ? gctx.ops.fn_resieve_b5
                                                 : (eff_b_log == 6u ? gctx.ops.fn_resieve_b6 : nullptr));
            if (fn4 && gctx.fb.fb_size > 1u) {
                uint32_t fb_size = gctx.fb.fb_size;
                uint32_t fb_stride = gctx.fb.fb_stride;
                uint32_t total_len = gctx.fb.total_len;
                uint32_t mrep = ck.max_reps_per_b;
                uint32_t mhits = ck.max_hits_per_rep;
                void *params[] = {&gctx.fb.d_prime, &gctx.fb.d_pinv32, &gctx.fb.d_qmax32, &gctx.d_soln1,
                                  &gctx.d_soln2,    &gctx.d_b_ainv,    &fb_size,          &fb_stride,
                                  &total_len,       &mrep,             &mhits,            &ck.d_rep_cnt,
                                  &ck.d_rep_upos,   &ck.d_rep_hit_cnt, &ck.d_rep_hits};
                const uint32_t gx = (fb_size - 1u + 255u) / 256u;
                uint32_t gy = (gx < 64u) ? 4u : ((gx < 160u) ? 2u : 1u);
                if (gy > b_batch) gy = b_batch;
                st = gpu::launch_func(fn4, gx, gy, 1u, 256u, 1u, 1u, 0u, gctx.st_gpu, params);
            } else {
                st = gctx.ops.resieve_survivors(gctx.fb, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv, ck, gctx.st_gpu);
            }
        }
        if (!st.ok()) return st;
        if (rec_sample) (void)gpu::event_record(slot.ev_s[4], gctx.st_gpu);

        // K6: Super-batched GPU exact trial division + SPRP-2 filter (flushed once per `eff_group` chunks, up to 512 B-polys!)
        if (sub + 1u == eff_group) {
            const bool rec_k6 = gctx.timing && (chunk_idx + 1u == eff_group);
            if (rec_k6) (void)gpu::event_record(slot.ev_k6[0], gctx.st_gpu);
            siqs_gpu_chunk_dev ck_k6 = ck;
            ck_k6.b_batch = eff_group * b_batch;
            ck_k6.d_rep_cnt = gctx.d_rep_cnt;
            ck_k6.d_rep_upos = gctx.d_rep_upos;
            ck_k6.d_rep_hit_cnt = gctx.d_rep_hit_cnt;
            ck_k6.d_rep_hits = gctx.d_rep_hits;
            aout.chunk_idx = chunk_idx - sub;
            st = gctx.ops.tdiv_filter(gctx.fb, slot.d_ap_desc, ck_k6, aout, gctx.kn_n, gctx.st_gpu);
            if (!st.ok()) return st;
            if (rec_k6) (void)gpu::event_record(slot.ev_k6[1], gctx.st_gpu);
        }
    }

    if (gctx.timing) (void)gpu::event_record(slot.ev_ap1, gctx.st_gpu);

    // Single DMA transfer per ENTIRE A-polynomial directly on `st_gpu` (zero cross-stream WDDM fence!)
    st = gpu::memcpy_d2h(slot.h_buf, slot.d_buf, slot.buf_bytes, gctx.st_gpu);
    if (st.ok()) st = gpu::event_record(slot.ev_done, gctx.st_gpu);
    if (!st.ok()) return st;

    slot.in_flight = true;
    slot.a_id = a_id;
    slot.num_chunks = num_chunks;
    slot.num_k6_groups = num_k6_groups;
    slot.b_count = b_count;
    return ok_status();
}

}  // namespace

status siqs_gpu_run(const exec &e, const core::limb *n, size_t nm, const siqs_params &sp, const siqs_gpu_params &gp,
                    core::limb *factor_out, factor_result &out, siqs_stats *stats, siqs_gpu_stats *gstats,
                    const plan::tuning &tu) noexcept {
    out = {};
    if (stats) *stats = {};
    if (gstats) *gstats = {};

    while (nm > 0 && n[nm - 1] == 0) --nm;
    if (nm == 0 || (nm == 1 && n[0] <= 3u)) return ok_status();

    if ((n[0] & 1u) == 0u) {
        factor_out[0] = 2u;
        out.found = true;
        out.factor_limbs = 1u;
        out.stage = 1;
        return ok_status();
    }
    if (nm > core::mont::max_limbs) return status{code::unsupported, subject::size_limit};

    // Query and select GPU device
    status st = gpu::set_device(gp.device_id);
    if (!st.ok()) return st;
    gpu::device_info dev_info{};
    st = gpu::query_device(gp.device_id, dev_info);
    if (!st.ok()) return st;
    gpu::arch_profile prof = gp.use_custom_profile ? gp.profile : gpu::default_profile(dev_info);
    if (prof.b_batch_log < 2u) prof.b_batch_log = 2u;
    if (prof.b_batch_log > 7u) prof.b_batch_log = 7u;
    if (gstats) {
        gstats->device = dev_info;
        gstats->active_profile = prof;
    }

    // Quick perfect-power & primality guards
    {
        frame_scope psc(e.stack);
        bool is_pp = false;
        core::limb base[core::mont::max_limbs]{};
        size_t bn = 0;
        uint64_t exp_out = 0;
        st = plan::is_perfect_power_one(e, is_pp, base, &bn, &exp_out, n, nm, tu);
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
    const size_t need_bytes = siqs_bytes(n, nm, sp, W);
    if (e.stack.room() < need_bytes) {
        return status{code::insufficient, subject::memory_bytes, 0, need_bytes, e.stack.room()};
    }

    core::limb kn_limbs[kMaxLimbs]{};
    const size_t knn = umul_u64(kn_limbs, n, nm, mult);

    frame_scope top_scope(e.stack);
    siqs_shared sh{};
    sh.n = n;
    sh.nm = nm;
    sh.multiplier = mult;
    sh.seed = sp.seed ? sp.seed : 0x51a57001ull;
    sh.prof_enabled = (stats != nullptr);
    sh.kn.set_limbs(kn_limbs, knn, false);

    sh.cfg = choose_siqs_config(n, nm, sp);
    sh.cfg.use_q2 = ((sh.kn.d[0] & 7u) == 1u);

    const uint64_t t_fb0 = machine::cycles();
    st = build_factor_base(sh, e.stack, e, direct_p);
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

    // Initialize GPU context, ops dispatch table, and upload read-only Factor Base + N descriptor once!
    gpu_siqs_ctx gctx{};
    gctx.ops = siqs_gpu_default_ops(dev_info);
    gctx.multiprocessors = dev_info.multiprocessors ? dev_info.multiprocessors : 20u;
    gctx.kn_n = uint32_t(sh.kn.n);
    gctx.timing = gp.enable_kernel_timing;
    if (gp.arch_module_path && gp.arch_module_path[0]) {
        st = siqs_gpu_bind_arch_module(gctx.ops, gp.arch_module_path);
        if (!st.ok()) return st;
        if (gstats) gstats->arch_module_loaded = true;
    }
    st = gpu::stream_create(gctx.st_gpu);
    if (!st.ok()) return st;

    const uint32_t fb_n = sh.fb.size;
    const uint32_t fb_stride = sh.fb.padded_size;
    const uint32_t num_blocks = sh.cfg.num_blocks;
    uint32_t b_log_cap = prof.b_batch_log;
    if (!gp.use_custom_profile) {
        if (fb_n < 20000u && b_log_cap > 6u) b_log_cap = 6u;
    }
    const uint32_t eff_b_log_max = (sh.cfg.a_factors > 1u && (sh.cfg.a_factors - 1u) < b_log_cap)
                                       ? (sh.cfg.a_factors - 1u)
                                       : b_log_cap;
    const uint32_t max_b_batch = 1u << eff_b_log_max;
    const uint32_t max_reps_per_b = gp.max_reps_per_b ? gp.max_reps_per_b : 512u;
    const uint32_t max_hits_per_rep = gp.max_hits_per_rep ? gp.max_hits_per_rep : 64u;

    // Partition FB tiers cleanly on host (Tier A0 <256, A1 <1024, B0 <4096, B1 <32768, C <med_cut, Large >=med_cut)
    uint32_t tier_a1 = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 256u) - sh.fb.prime);
    if (tier_a1 < sh.cfg.spv_end) tier_a1 = sh.cfg.spv_end;
    uint32_t tier_b = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 1024u) - sh.fb.prime);
    if (tier_b < tier_a1) tier_b = tier_a1;
    uint32_t tier_b1 = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 4096u) - sh.fb.prime);
    if (tier_b1 < tier_b) tier_b1 = tier_b;
    uint32_t tier_c = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, kBlockSize) - sh.fb.prime);
    if (tier_c < tier_b1) tier_c = tier_b1;
    uint32_t med_end_gpu = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, prof.med_cut) - sh.fb.prime);
    if (med_end_gpu < tier_c) med_end_gpu = tier_c;
    uint32_t med64k_end = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 65536u) - sh.fb.prime);
    if (med64k_end < tier_c) med64k_end = tier_c;
    if (med64k_end > med_end_gpu) med64k_end = med_end_gpu;
    const uint32_t med_stride = (med_end_gpu + 255u) & ~255u;
    const uint32_t k4_split_p = (fb_n >= 90000u) ? 393216u : 262144u;
    uint32_t k4_split_idx = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, k4_split_p) - sh.fb.prime);
    if (k4_split_idx < tier_c) k4_split_idx = tier_c;

    gctx.fb.fb_size = fb_n;
    gctx.fb.fb_stride = fb_stride;
    gctx.fb.spv_end = sh.cfg.spv_end;
    gctx.fb.tier_a1_start = tier_a1;
    gctx.fb.tier_b_start = tier_b;
    gctx.fb.tier_b1_start = tier_b1;
    gctx.fb.tier_c_start = tier_c;
    gctx.fb.med64k_end = med64k_end;
    gctx.fb.med_end_gpu = med_end_gpu;
    gctx.fb.med_stride = med_stride;
    gctx.fb.k4_split_idx = k4_split_idx;
    gctx.fb.sieve_half = sh.cfg.sieve_half;
    gctx.fb.total_len = 2u * sh.cfg.sieve_half;
    gctx.fb.num_blocks = num_blocks;

    // Build 1-bit-logp slices over [med_end_gpu .. fb_n) for L2-resident bucket pipeline:
    //   mode 2 (CUDA, when L2-resident): 32-bit fb_idx-embedded buckets + in-K3 rescan (eliminates K4b!)
    //   mode 1 (HIP or >L2):             16-bit buckets (halves bucket bandwidth)
    const bool has_ext_k12 =
        (gctx.ops.fn_fused_bucket_b4 || gctx.ops.fn_fused_bucket_b5 || gctx.ops.fn_fused_bucket_b6);
    size_t total_slice_bkt_elems = 0u;
    if (med_end_gpu < fb_n && !has_ext_k12) {
        siqs_gpu_slice_desc sd{};
        uint32_t cur = med_end_gpu;
        uint32_t cta_acc = 0u;
        size_t off_acc = 0u;
        bool ok_slices = true;
        while (cur < fb_n) {
            if (sd.num_slices >= kMaxGpuSlices) {
                ok_slices = false;
                break;
            }
            const uint8_t bl = sh.fb.logp[cur];
            uint32_t ed = cur;
            while (ed < fb_n && (ed - cur) < 65536u && sh.fb.logp[ed] <= bl + 1u) ++ed;
            const uint32_t s = sd.num_slices++;
            sd.start[s] = cur;
            sd.end[s] = ed;
            sd.base_log[s] = bl;
            sd.cta_off[s] = cta_acc;
            cta_acc += (ed - cur + 255u) / 256u;
            double sum_inv_p = 0.0;
            for (uint32_t j = cur; j < ed; ++j) sum_inv_p += 2.0 / double(sh.fb.prime[j]);
            const double per_blk = double(gctx.fb.total_len) * sum_inv_p / double(num_blocks);
            uint32_t bc = uint32_t(per_blk * 1.25 + 96.0);
            bc = (bc + 63u) & ~63u;
            if (bc < 128u) bc = 128u;
            if (off_acc > 0xffffffffull) {
                ok_slices = false;
                break;
            }
            sd.bkt_cap[s] = bc;
            sd.bkt_off[s] = uint32_t(off_acc);
            off_acc += size_t(max_b_batch) * num_blocks * bc;
            cur = ed;
        }
        sd.cta_off[sd.num_slices] = cta_acc;
        sd.total_ctas = cta_acc;
        if (ok_slices && sd.num_slices > 0u) {
            const size_t l2_bytes = dev_info.l2_cache_bytes ? size_t(dev_info.l2_cache_bytes) : (32ull << 20);
            const bool use_u32_idx =
                (dev_info.backend == gpu::backend_kind::cuda) && (off_acc * sizeof(uint32_t) <= l2_bytes);
            sd.mode = use_u32_idx ? 2u : 1u;
            gctx.fb.slices = sd;
            total_slice_bkt_elems = off_acc;
        }
    }

    // Dynamically tighten legacy bkt_cap via exact Mertens sum (used only if slices inactive)
    {
        double sum_inv_p = 0.0;
        for (uint32_t i = med_end_gpu; i < fb_n; ++i) sum_inv_p += 2.0 / double(sh.fb.prime[i]);
        const double exp_hits = double(gctx.fb.total_len) * sum_inv_p;
        uint32_t bc = uint32_t((exp_hits / double(num_blocks)) * 1.65 + 1024.0);
        bc = (bc + 1023u) & ~1023u;
        if (bc < 2048u) bc = 2048u;
        if (bc > prof.bucket_cap) bc = prof.bucket_cap;
        gctx.eff_bkt_cap = bc;
    }

    // Allocate device FB + per-N descriptor + work buffers (NO d_flat_buf / d_flat_len!)
    st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_prime), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_sqrt_kn), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_pinv32), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_qmax32), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_barrett32), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_barrett_m), size_t(fb_stride) * sizeof(uint64_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_logp), size_t(fb_stride) * sizeof(uint8_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_block_thresh), size_t(num_blocks) * sizeof(uint8_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_n_desc), sizeof(siqs_gpu_n_desc));
    gctx.fb.d_n = gctx.d_n_desc;
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_soln1), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_soln2), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_b_ainv), size_t(kMaxAFactors) * fb_stride * sizeof(uint32_t));
    if (med_end_gpu < fb_n) {
        if (gctx.fb.slices.num_slices > 0u) {
            if (gctx.fb.slices.mode == 2u) {
                if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_data), total_slice_bkt_elems * sizeof(uint32_t));
            } else {
                if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_data16), total_slice_bkt_elems * sizeof(uint16_t));
            }
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_len), size_t(gctx.fb.slices.num_slices) * max_b_batch * num_blocks * sizeof(uint32_t));
        } else {
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_data), size_t(max_b_batch) * num_blocks * gctx.eff_bkt_cap * sizeof(uint32_t));
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_len), size_t(max_b_batch) * num_blocks * sizeof(uint32_t));
        }
    }
    if (med_stride > 0u) {
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_plog16), size_t(med_stride) * sizeof(uint32_t));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_blk_rem16), size_t(num_blocks) * med_stride * sizeof(uint16_t));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_soln_p16), size_t(max_b_batch) * med_stride * sizeof(uint32_t));
        if (med_end_gpu > med64k_end) {
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_blk_rem32), size_t(num_blocks) * med_stride * sizeof(uint32_t));
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_soln_p32), size_t(max_b_batch) * med_stride * 2u * sizeof(uint32_t));
        }
    }
    {
        const uint32_t max_a_b =
            (sh.cfg.a_factors > 1u && sh.cfg.a_factors <= 11u) ? (1u << (sh.cfg.a_factors - 1u)) : 512u;
        uint32_t k6_b_cap = (dev_info.total_vram_bytes >= (2ull << 30)) ? 512u : max_b_batch;
        if (k6_b_cap > max_a_b) k6_b_cap = max_a_b;
        if (k6_b_cap < max_b_batch) k6_b_cap = max_b_batch;
        gctx.k6_b_cap = k6_b_cap;
        const size_t cnt_b = size_t(k6_b_cap) * sizeof(uint32_t);
        const size_t upos_b = size_t(k6_b_cap) * max_reps_per_b * sizeof(uint32_t);
        const size_t hits_b = size_t(k6_b_cap) * max_reps_per_b * max_hits_per_rep * sizeof(uint32_t);
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_rep_cnt), cnt_b);
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_rep_upos), upos_b);
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_rep_hit_cnt), upos_b);
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_rep_hits), hits_b);
    }

    // Whole-A-poly GPU relation buffer sizing (~544-816 KB per slot -> ~30 us DMA per ENTIRE A-poly!)
    const uint32_t ap_rel_cap = (sh.cfg.digits >= 95u) ? 6144u : 4096u;
    const uint32_t ap_fac_cap = ap_rel_cap * 28u;
    for (int sl = 0; st.ok() && sl < kRingSlots; ++sl) {
        st = gctx.slots[sl].allocate(ap_rel_cap, ap_fac_cap, gctx.timing);
    }
    if (!st.ok()) return st;

    // Upload FB tables & per-N descriptor once
    {
        frame_scope up_sc(e.stack);
        uint32_t *h_qmax32 = e.stack.take<uint32_t>(fb_stride);
        uint32_t *h_barrett32 = e.stack.take<uint32_t>(fb_stride);
        h_qmax32[0] = 0u;
        h_barrett32[0] = 0u;
        for (uint32_t i = 1u; i < fb_n; ++i) {
            const uint32_t p = sh.fb.prime[i];
            h_qmax32[i] = 0xffffffffu / p;
            h_barrett32[i] = uint32_t(sh.fb.barrett_m[i] >> 32);
        }
        for (uint32_t i = fb_n; i < fb_stride; ++i) {
            h_qmax32[i] = 0u;
            h_barrett32[i] = 0u;
        }

        siqs_gpu_n_desc h_nd{};
        h_nd.kn_n = uint32_t(sh.kn.n);
        h_nd.num_k_facs = sh.fb.num_k_facs;
        h_nd.use_dlp = sh.cfg.use_dlp ? 1u : 0u;
        for (uint32_t kf = 0u; kf < sh.fb.num_k_facs && kf < 8u; ++kf) h_nd.k_fac_idx[kf] = sh.fb.k_fac_idx[kf];
        for (size_t i = 0; i < sh.kn.n && i < 18u; ++i) h_nd.kn_limbs[i] = sh.kn.d[i];
        h_nd.lp1_bound = sh.cfg.lp1_bound;
        h_nd.lp2_bound = sh.cfg.lp2_bound;
        const nt::u128 pmax2 = nt::u128(sh.fb.max_prime) * nt::u128(sh.fb.max_prime);
        h_nd.pmax2_lo = uint64_t(pmax2);
        h_nd.pmax2_hi = uint64_t(pmax2 >> 64);

        st = gpu::memcpy_h2d(gctx.fb.d_prime, sh.fb.prime, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_sqrt_kn, sh.fb.sqrt_kn, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_pinv32, sh.fb.pinv32, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_qmax32, h_qmax32, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_barrett32, h_barrett32, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_barrett_m, sh.fb.barrett_m, size_t(fb_stride) * sizeof(uint64_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_logp, sh.fb.logp, size_t(fb_stride) * sizeof(uint8_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_block_thresh, sh.cfg.block_thresh, size_t(num_blocks) * sizeof(uint8_t), gctx.st_gpu);
        if (st.ok() && med_stride > 0u) {
            uint32_t *h_plog16 = e.stack.take<uint32_t>(med_stride);
            uint16_t *h_rem16 = e.stack.take<uint16_t>(size_t(num_blocks) * med_stride);
            std::memset(h_plog16, 0, size_t(med_stride) * sizeof(uint32_t));
            std::memset(h_rem16, 0, size_t(num_blocks) * med_stride * sizeof(uint16_t));
            for (uint32_t i = 0u; i < med64k_end; ++i) {
                h_plog16[i] = (uint32_t(sh.fb.logp[i]) << 24u) | sh.fb.prime[i];
            }
            for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
                const uint32_t blk_base = blk << 15u;
                uint16_t *row16 = h_rem16 + size_t(blk) * med_stride;
                for (uint32_t i = 1u; i < med64k_end; ++i) {
                    row16[i] = uint16_t(blk_base % sh.fb.prime[i]);
                }
            }
            st = gpu::memcpy_h2d(gctx.fb.d_plog16, h_plog16, size_t(med_stride) * sizeof(uint32_t), gctx.st_gpu);
            if (st.ok()) {
                st = gpu::memcpy_h2d(gctx.fb.d_blk_rem16, h_rem16, size_t(num_blocks) * med_stride * sizeof(uint16_t),
                                     gctx.st_gpu);
            }
            if (st.ok() && med_end_gpu > med64k_end) {
                uint32_t *h_rem32 = e.stack.take<uint32_t>(size_t(num_blocks) * med_stride);
                std::memset(h_rem32, 0, size_t(num_blocks) * med_stride * sizeof(uint32_t));
                for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
                    const uint32_t blk_base = blk << 15u;
                    uint32_t *row32 = h_rem32 + size_t(blk) * med_stride;
                    for (uint32_t i = med64k_end; i < med_end_gpu; ++i) {
                        row32[i - med64k_end] = blk_base % sh.fb.prime[i];
                    }
                }
                st = gpu::memcpy_h2d(gctx.fb.d_blk_rem32, h_rem32, size_t(num_blocks) * med_stride * sizeof(uint32_t),
                                     gctx.st_gpu);
            }
        }
        if (st.ok()) st = gpu::memcpy_h2d(gctx.d_n_desc, &h_nd, sizeof(h_nd), gctx.st_gpu);
        if (st.ok()) st = gpu::stream_sync(gctx.st_gpu);
        if (!st.ok()) return st;
    }

    uint32_t target_est = sh.cfg.use_dlp ? (sh.fb.size + sh.cfg.target_excess)
                                         : (sh.fb.size + sh.cfg.target_excess + sh.fb.size / 20u);
    sh.target_est_rels.store(target_est, std::memory_order_release);

    const unsigned bg_w = (W < prof.bg_cpu_threads) ? W : (prof.bg_cpu_threads ? prof.bg_cpu_threads : 1u);
    const team_view bg_team = (e.team.t && bg_w > 1u) ? team_part(e.team, 0, bg_w) : team_view{};
    uint32_t total_deps_tried = 0;

    auto next_apoly = [&](uint32_t &a_id_out, sint &b0_out, uint32_t &eff_b_log_out) noexcept -> bool {
        while (true) {
            const uint32_t seq = sh.next_a_seq.fetch_add(1u, std::memory_order_relaxed);
            if (seq >= sh.cfg.max_a_polys) {
                sh.stop_flag.store(1u, std::memory_order_release);
                return false;
            }
            const size_t a_id = sh.a_poly_count.fetch_add(1u, std::memory_order_relaxed);
            if (a_id >= sh.a_poly_cap) {
                sh.stop_flag.store(1u, std::memory_order_release);
                return false;
            }
            a_poly_rec &ap = sh.a_polys[a_id];
            if (!init_a_poly_params(sh, seq, ap, b0_out)) continue;
            a_id_out = uint32_t(a_id);
            eff_b_log_out = (ap.s > 1u && uint32_t(ap.s - 1u) < eff_b_log_max) ? uint32_t(ap.s - 1u) : eff_b_log_max;
            return true;
        }
    };

    for (int round = 0; round < 64; ++round) {
        // Phase A: Whole-A-Poly Double-Buffered GPU Sieve+TrialDiv+Filter + Background CPU 2LP IFMA Cofact
        {
            const uint64_t t_s0 = machine::cycles();
            const auto wall_s0 = std::chrono::steady_clock::now();
            frame_scope sieve_sc(e.stack);
            gpu_tdiv_worker *workers = e.stack.take<gpu_tdiv_worker>(bg_w);
            for (unsigned r = 0; r < bg_w; ++r) {
                frame wf = e.stack.sub(gpu_tdiv_worker::bytes_needed());
                workers[r].init(wf);
            }
            sh.stop_flag.store(0u, std::memory_order_release);
            for (int sl = 0; sl < kRingSlots; ++sl) gctx.slots[sl].in_flight = false;

            int head = 0;
            int tail = 0;
            int in_flight = 0;
            // Prime 2 whole A-polynomials in-flight on GPU!
            while (in_flight < 2) {
                uint32_t a_id = 0, eff_b_log = eff_b_log_max;
                sint b0{};
                if (!next_apoly(a_id, b0, eff_b_log)) break;
                st = enqueue_apoly_gpu(gctx, prof, max_reps_per_b, max_hits_per_rep, a_id, sh.a_polys[a_id], b0,
                                       eff_b_log, gctx.slots[tail]);
                if (!st.ok()) return st;
                if (gstats) gstats->gpu_chunks += gctx.slots[tail].num_chunks;
                tail = (tail + 1) % kRingSlots;
                ++in_flight;
            }

            while (in_flight > 0) {
                gpu_apoly_slot &cur_slot = gctx.slots[head];
                st = gpu::event_sync(cur_slot.ev_done);
                if (!st.ok()) return st;
                if (gctx.timing && gstats) {
                    float dt = 0.0f;
                    const double nc = double(cur_slot.num_chunks);
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_ap0, cur_slot.ev_ap1).ok())
                        gstats->gpu_kernel_total_ms += dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_ap0, cur_slot.ev_k0a).ok()) gstats->k0_ms += dt;
                    if (cur_slot.num_chunks > 1u && gpu::event_elapsed_ms(dt, cur_slot.ev_s[0], cur_slot.ev_s[1]).ok())
                        gstats->k0_ms += (nc - 1.0) * dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_s[1], cur_slot.ev_s[2]).ok()) gstats->k1_ms += nc * dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_s[2], cur_slot.ev_s[3]).ok()) gstats->k3_ms += nc * dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_s[3], cur_slot.ev_s[4]).ok()) gstats->k4_ms += nc * dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_k6[0], cur_slot.ev_k6[1]).ok())
                        gstats->k6_ms += double(cur_slot.num_k6_groups) * dt;
                }
                head = (head + 1) % kRingSlots;
                --in_flight;

                // Keep GPU queue fed with 2 whole A-polys BEFORE CPU processes the ~4% GPU-filtered rels!
                if (!sh.stop_flag.load(std::memory_order_acquire)) {
                    uint32_t a_id = 0, eff_b_log = eff_b_log_max;
                    sint b0{};
                    if (next_apoly(a_id, b0, eff_b_log)) {
                        st = enqueue_apoly_gpu(gctx, prof, max_reps_per_b, max_hits_per_rep, a_id, sh.a_polys[a_id], b0,
                                               eff_b_log, gctx.slots[tail]);
                        if (!st.ok()) return st;
                        if (gstats) gstats->gpu_chunks += gctx.slots[tail].num_chunks;
                        tail = (tail + 1) % kRingSlots;
                        ++in_flight;
                    }
                }

                // Parallel CPU emit (full/1LP) + 64-way AVX-512 IFMA 2LP cofactorization on ONLY the ~4% valid rels!
                const auto tc0 = std::chrono::steady_clock::now();
                const uint64_t t_td0 = sh.prof_enabled ? machine::cycles() : 0u;
                const uint32_t *hdr = cur_slot.h_hdr();
                uint32_t rel_cnt = hdr[0];
                if (rel_cnt > cur_slot.rel_cap) rel_cnt = cur_slot.rel_cap;

                if (rel_cnt > 0u) {
                    apoly_finish_job job{};
                    job.sh = &sh;
                    job.workers = workers;
                    job.slot = &cur_slot;
                    job.rel_cnt = rel_cnt;
                    if (bg_w > 1u && bg_team.t && rel_cnt >= 64u) {
                        team_run(bg_team, apoly_finish_worker_fn, &job);
                    } else {
                        apoly_finish_worker_fn(&job, 0, 1);
                    }
                }
                if (sh.prof_enabled) sh.prof_tdiv_cycles.fetch_add(machine::cycles() - t_td0, std::memory_order_relaxed);
                if (gstats) {
                    gstats->cpu_tdiv_wall_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    gstats->gpu_survivors += hdr[3];
                    gstats->gpu_rep_overflows += hdr[2];
                    gstats->gpu_filtered_rels += rel_cnt;
                }
                sh.total_b_polys.fetch_add(cur_slot.b_count, std::memory_order_relaxed);
                cur_slot.in_flight = false;
            }

            // Flush any remaining pending 2LP cofactors & local relation buffers
            flush_workers_job fjob{&sh, workers};
            if (bg_w > 1u && bg_team.t) {
                team_run(bg_team, flush_workers_fn, &fjob);
            } else {
                flush_workers_fn(&fjob, 0, 1);
            }

            if (stats) stats->sieve_cycles += machine::cycles() - t_s0;
            if (gstats) {
                gstats->gpu_sieve_wall_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_s0).count();
            }
        }

        if (sh.direct_factor_found.load(std::memory_order_acquire)) {
            std::memcpy(factor_out, sh.direct_factor, sh.direct_factor_n * sizeof(core::limb));
            out.found = true;
            out.factor_limbs = sh.direct_factor_n;
            out.stage = 1;
            break;
        }

        const size_t nrels = sh.pool.size();
        if (nrels == 0) break;

        // Phase B: Unified Filter -> GF(2) Block Lanczos -> Square Root (reuses full CPU team W!)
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
            st = filter_run(src, fparams, persist_f, scratch_f, fres);
            if (stats) stats->filter_cycles += machine::cycles() - t_f0;
            if (!st.ok()) return st;

            if (fres.enough_relations && fres.merged_cols >= fres.merged_rows + 8u) {
                const size_t ncols = fres.merged_cols;
                uint64_t *col_deps = scratch_f.take<uint64_t>(ncols);
                uint64_t *orig_parity = scratch_f.take<uint64_t>(nrels);

                gf2_solve_result la_res{};
                exec la_exec{scratch_f, e.team};
                const uint64_t t_la0 = machine::cycles();
                const bool run_gpu_la =
                    (gp.use_gpu_la > 0) || (gp.use_gpu_la < 0 && fres.merged_cols >= 49152u);
                if (run_gpu_la) {
                    gf2_gpu_params blp{};
                    blp.device_id = gp.device_id;
                    st = gf2_block_lanczos_gpu(fres.matrix, la_exec, col_deps, la_res, blp,
                                               sh.seed ^ uint64_t(round));
                } else {
                    st = gf2_block_lanczos(fres.matrix, la_exec, col_deps, la_res, sh.seed ^ uint64_t(round));
                }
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
                    st = extract_factor_from_deps(sh, orig_parity, la_res.num_deps, sq_exec, factor_out, out, dtried,
                                                  tu);
                    if (stats) stats->sqrt_cycles += machine::cycles() - t_sq0;
                    if (!st.ok()) return st;
                    total_deps_tried += dtried;
                    if (out.found) break;
                }
            }

            if (sh.next_a_seq.load(std::memory_order_relaxed) >= sh.cfg.max_a_polys || nrels + 64u >= sh.pool.rel_cap) {
                break;
            }
            uint32_t deficit = sh.cfg.target_excess + 64u;
            if (!fres.enough_relations) {
                if (fres.purged_rels == 0u) {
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
        stats->sieve_tdiv_cycles = sh.prof_tdiv_cycles.load(std::memory_order_relaxed);
    }
    out.curves_run = uint32_t(sh.total_b_polys.load(std::memory_order_relaxed));
    return ok_status();
}

status gf2_spmv_gpu(const uint32_t *row_ptr, const uint32_t *col_idx, uint32_t nrows, uint32_t ncols,
                    const uint64_t *x_in, uint64_t *y_out, int iters, int device_id, double *ms_per_iter) noexcept {
    if (nrows == 0u || iters <= 0) return ok_status();
    status st = gpu::set_device(device_id);
    if (!st.ok()) return st;
    gpu::device_info info{};
    st = gpu::query_device(device_id, info);
    if (!st.ok()) return st;
    siqs_gpu_ops ops = siqs_gpu_default_ops(info);

    const uint32_t nnz = row_ptr[nrows];
    uint32_t *d_rp = nullptr, *d_ci = nullptr;
    uint64_t *d_x = nullptr, *d_y = nullptr;
    gpu::stream_t stream = nullptr;
    gpu::event_t ev0 = nullptr, ev1 = nullptr;

    auto cleanup = [&]() noexcept {
        if (ev0) gpu::event_destroy(ev0);
        if (ev1) gpu::event_destroy(ev1);
        if (stream) gpu::stream_destroy(stream);
        gpu::free_device(d_rp);
        gpu::free_device(d_ci);
        gpu::free_device(d_x);
        gpu::free_device(d_y);
        siqs_gpu_release_ops(ops);
    };

    st = gpu::stream_create(stream);
    if (st.ok()) st = gpu::event_create(ev0);
    if (st.ok()) st = gpu::event_create(ev1);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_rp), size_t(nrows + 1u) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_ci), size_t(nnz ? nnz : 1u) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_x), size_t(ncols ? ncols : 1u) * sizeof(uint64_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_y), size_t(nrows) * sizeof(uint64_t));
    if (st.ok()) st = gpu::memcpy_h2d(d_rp, row_ptr, size_t(nrows + 1u) * sizeof(uint32_t), stream);
    if (st.ok() && nnz) st = gpu::memcpy_h2d(d_ci, col_idx, size_t(nnz) * sizeof(uint32_t), stream);
    if (st.ok() && ncols) st = gpu::memcpy_h2d(d_x, x_in, size_t(ncols) * sizeof(uint64_t), stream);
    if (st.ok() && ms_per_iter != nullptr && iters >= 10) {
        // Sustain ~400 ms of back-to-back GPU work before timing so discrete GPUs ramp P8 -> P5 -> P0/P2 boost
        const int batch_w = (nrows < 200000u) ? 64 : 16;
        const auto w0 = std::chrono::steady_clock::now();
        int w_iters = 0;
        do {
            for (int w = 0; st.ok() && w < batch_w; ++w) {
                st = ops.gf2_spmv(d_rp, d_ci, nrows, d_x, d_y, stream);
            }
            if (st.ok()) st = gpu::stream_sync(stream);
            w_iters += batch_w;
        } while (st.ok() && w_iters < 8192 &&
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < 400.0);
    } else if (st.ok()) {
        st = ops.gf2_spmv(d_rp, d_ci, nrows, d_x, d_y, stream);
        if (st.ok()) st = gpu::stream_sync(stream);
    }
    if (st.ok()) st = gpu::event_record(ev0, stream);
    for (int it = 0; st.ok() && it < iters; ++it) {
        st = ops.gf2_spmv(d_rp, d_ci, nrows, d_x, d_y, stream);
    }
    if (st.ok()) st = gpu::event_record(ev1, stream);
    if (st.ok()) st = gpu::memcpy_d2h(y_out, d_y, size_t(nrows) * sizeof(uint64_t), stream);
    if (st.ok()) st = gpu::stream_sync(stream);
    if (st.ok() && ms_per_iter) {
        float total_ms = 0.0f;
        if (gpu::event_elapsed_ms(total_ms, ev0, ev1).ok()) *ms_per_iter = double(total_ms) / double(iters);
    }
    cleanup();
    return st;
}

}  // namespace sbn4::factor
