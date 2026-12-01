// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host heterogeneous GPU+CPU SIQS driver & GF(2) SpMV wrapper.
// Never includes <hip/...> or <cuda...>; calls sbn4::gpu and sbn4::factor::siqs_gpu_ops exclusively.
// Double-buffers GPU sieving (K0..K4) against background CPU trial division + 64-way AVX-512 IFMA cofact_batch.
#include "factor/gpu/siqs_gpu.hpp"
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

inline void divide_out_prime_gpu(core::limb *q, size_t &qn, uint32_t p, uint32_t pinv32, uint32_t fb_idx,
                                 uint32_t *out_fb, uint16_t &out_cnt, uint16_t max_cnt) noexcept {
    const uint64_t inv64 = uint64_t(pinv32) * (2ull - uint64_t(p) * pinv32);
    while (qn > 0) {
        if (qn == 1) {
            const uint64_t c0 = q[0] * inv64;
            if (uint64_t((nt::u128(c0) * p) >> 64) != 0ull) break;
            q[0] = c0;
            if (out_cnt < max_cnt) out_fb[out_cnt++] = fb_idx;
            if (c0 == 0) qn = 0;
        } else {
            core::limb tmp[kMaxLimbs];
            uint64_t borrow = 0;
            for (size_t j = 0; j < qn; ++j) {
                const uint64_t qj = q[j];
                const uint64_t diff = qj - borrow;
                const uint64_t b1 = qj < borrow ? 1u : 0u;
                const uint64_t cj = diff * inv64;
                tmp[j] = cj;
                borrow = uint64_t((nt::u128(cj) * p) >> 64) + b1;
            }
            if (borrow != 0ull) break;
            while (qn > 0 && tmp[qn - 1] == 0) --qn;
            if (qn) std::memcpy(q, tmp, qn * sizeof(core::limb));
            if (out_cnt < max_cnt) out_fb[out_cnt++] = fb_idx;
        }
    }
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

// Persistent per-CPU-worker trial-division & 64-way AVX-512 IFMA cofactorization buffer.
// Persists across chunks so cofact_batch ALWAYS executes full 64-slot batches!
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

struct gpu_rep_slot {
    bool unified = false;
    uint32_t *d_rep_cnt = nullptr;
    uint32_t *d_rep_upos = nullptr;
    uint32_t *d_rep_hit_cnt = nullptr;
    uint32_t *d_rep_hits = nullptr;
    // Host-readable view (aliases d_rep_* when unified == true, else pinned host buffer)
    uint32_t *h_rep_cnt = nullptr;
    uint32_t *h_rep_upos = nullptr;
    uint32_t *h_rep_hit_cnt = nullptr;
    uint32_t *h_rep_hits = nullptr;
    gpu::event_t ev_k4 = nullptr;
    gpu::event_t ev_done = nullptr;
    gpu::event_t ev_t[6]{};

    // Metadata for the chunk currently residing in this slot
    bool in_flight = false;
    uint32_t a_id = 0;
    uint32_t chunk_idx = 0;
    uint32_t b_batch = 0;
    uint32_t b_batch_log = 0;

    void release() noexcept {
        for (int i = 0; i < 6; ++i) {
            if (ev_t[i]) {
                gpu::event_destroy(ev_t[i]);
                ev_t[i] = nullptr;
            }
        }
        if (ev_k4) {
            gpu::event_destroy(ev_k4);
            ev_k4 = nullptr;
        }
        if (ev_done) {
            gpu::event_destroy(ev_done);
            ev_done = nullptr;
        }
        if (unified) {
            gpu::free_unified(d_rep_cnt);
            gpu::free_unified(d_rep_upos);
            gpu::free_unified(d_rep_hit_cnt);
            gpu::free_unified(d_rep_hits);
        } else {
            gpu::free_device(d_rep_cnt);
            gpu::free_device(d_rep_upos);
            gpu::free_device(d_rep_hit_cnt);
            gpu::free_device(d_rep_hits);
            gpu::free_host_pinned(h_rep_cnt);
            gpu::free_host_pinned(h_rep_upos);
            gpu::free_host_pinned(h_rep_hit_cnt);
            gpu::free_host_pinned(h_rep_hits);
        }
        d_rep_cnt = d_rep_upos = d_rep_hit_cnt = d_rep_hits = nullptr;
        h_rep_cnt = h_rep_upos = h_rep_hit_cnt = h_rep_hits = nullptr;
        in_flight = false;
    }

    status allocate(uint32_t max_b_batch, uint32_t max_reps_per_b, uint32_t max_hits_per_rep, bool use_unified,
                    bool enable_timing) noexcept {
        unified = use_unified;
        const size_t cnt_b = size_t(max_b_batch) * sizeof(uint32_t);
        const size_t upos_b = size_t(max_b_batch) * max_reps_per_b * sizeof(uint32_t);
        const size_t hits_b = size_t(max_b_batch) * max_reps_per_b * max_hits_per_rep * sizeof(uint32_t);
        status st = gpu::event_create(ev_k4);
        if (st.ok()) st = gpu::event_create(ev_done);
        if (!st.ok()) {
            release();
            return st;
        }
        if (enable_timing) {
            for (int i = 0; i < 6; ++i) {
                st = gpu::event_create(ev_t[i]);
                if (!st.ok()) {
                    release();
                    return st;
                }
            }
        }
        if (unified) {
            st = gpu::alloc_unified(reinterpret_cast<void **>(&d_rep_cnt), cnt_b);
            if (st.ok()) st = gpu::alloc_unified(reinterpret_cast<void **>(&d_rep_upos), upos_b);
            if (st.ok()) st = gpu::alloc_unified(reinterpret_cast<void **>(&d_rep_hit_cnt), upos_b);
            if (st.ok()) st = gpu::alloc_unified(reinterpret_cast<void **>(&d_rep_hits), hits_b);
            h_rep_cnt = d_rep_cnt;
            h_rep_upos = d_rep_upos;
            h_rep_hit_cnt = d_rep_hit_cnt;
            h_rep_hits = d_rep_hits;
        } else {
            st = gpu::alloc_device(reinterpret_cast<void **>(&d_rep_cnt), cnt_b);
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_rep_upos), upos_b);
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_rep_hit_cnt), upos_b);
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_rep_hits), hits_b);
            if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_rep_cnt), cnt_b);
            if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_rep_upos), upos_b);
            if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_rep_hit_cnt), upos_b);
            if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_rep_hits), hits_b);
        }
        if (!st.ok()) release();
        return st;
    }
};

struct gpu_siqs_ctx {
    siqs_gpu_ops ops{};
    gpu::stream_t st_gpu = nullptr;
    gpu::stream_t st_copy = nullptr;
    siqs_gpu_fb_dev fb{};
    siqs_gpu_a_poly_desc *d_ap_desc = nullptr;
    siqs_gpu_a_poly_desc *h_ap_desc = nullptr;
    uint32_t *d_soln1 = nullptr;
    uint32_t *d_soln2 = nullptr;
    uint32_t *d_b_ainv = nullptr;
    uint32_t *d_flat_buf = nullptr;
    uint32_t *d_flat_len = nullptr;
    uint32_t *d_bkt_data = nullptr;
    uint32_t *d_bkt_len = nullptr;
    gpu_rep_slot slots[3]{};
    uint32_t eff_flat_cap = 0;
    uint32_t eff_bkt_cap = 0;
    bool timing = false;

    ~gpu_siqs_ctx() {
        for (int i = 0; i < 3; ++i) slots[i].release();
        gpu::free_device(d_flat_buf);
        gpu::free_device(d_flat_len);
        gpu::free_device(d_bkt_data);
        gpu::free_device(d_bkt_len);
        gpu::free_device(d_soln1);
        gpu::free_device(d_soln2);
        gpu::free_device(d_b_ainv);
        gpu::free_device(d_ap_desc);
        gpu::free_host_pinned(h_ap_desc);
        gpu::free_device(fb.d_prime);
        gpu::free_device(fb.d_sqrt_kn);
        gpu::free_device(fb.d_pinv32);
        gpu::free_device(fb.d_qmax32);
        gpu::free_device(fb.d_barrett32);
        gpu::free_device(fb.d_barrett_m);
        gpu::free_device(fb.d_logp);
        gpu::free_device(fb.d_block_thresh);
        if (st_copy) gpu::stream_destroy(st_copy);
        if (st_gpu) gpu::stream_destroy(st_gpu);
        siqs_gpu_release_ops(ops);
    }
};

struct chunk_tdiv_job {
    siqs_shared *sh = nullptr;
    gpu_tdiv_worker *workers = nullptr;
    const gpu_rep_slot *slot = nullptr;
    uint32_t max_reps_per_b = 0;
    uint32_t max_hits_per_rep = 0;
    std::atomic<uint32_t> next_t{0};
    std::atomic<uint64_t> surv_count{0};
    std::atomic<uint64_t> rep_overflow{0};
};

void chunk_tdiv_worker_fn(void *p, unsigned rank, unsigned /*width*/) {
    auto &job = *static_cast<chunk_tdiv_job *>(p);
    siqs_shared &sh = *job.sh;
    const gpu_rep_slot &slot = *job.slot;
    const a_poly_rec &ap = sh.a_polys[slot.a_id];
    const factor_base &fb = sh.fb;
    const uint32_t M = sh.cfg.sieve_half;
    const uint32_t B_batch = slot.b_batch;
    const uint32_t max_reps = job.max_reps_per_b;
    const uint32_t max_hits = job.max_hits_per_rep;
    gpu_tdiv_worker &wk = job.workers[rank];

    uint64_t loc_surv = 0, loc_ovf = 0;
    while (true) {
        const uint32_t t = job.next_t.fetch_add(1u, std::memory_order_relaxed);
        if (t >= B_batch) break;

        uint32_t cnt = slot.h_rep_cnt[t];
        if (cnt > max_reps) {
            loc_ovf += uint64_t(cnt - max_reps);
            cnt = max_reps;
        }
        if (cnt == 0u) continue;
        loc_surv += cnt;

        // Exact inverse Gray-code mapping for chunked batch (even: +t, odd: B_batch - 1 - t)
        const uint32_t b_idx = (slot.chunk_idx & 1u) ? (slot.chunk_idx * B_batch + (B_batch - 1u - t))
                                                     : (slot.chunk_idx * B_batch + t);
        sint cur_b;
        reconstruct_b(ap, b_idx, cur_b);

        const uint32_t *upos_row = slot.h_rep_upos + size_t(t) * max_reps;
        const uint32_t *hcnt_row = slot.h_rep_hit_cnt + size_t(t) * max_reps;
        const uint32_t *hits_base = slot.h_rep_hits + size_t(t) * max_reps * max_hits;

        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t u_pos = upos_row[k];
            const int32_t x = int32_t(u_pos) - int32_t(M);

            sint u_val;
            smul_i64(u_val, ap.a, ap.is_q2 ? (int64_t(x) * 2) : int64_t(x));
            sadd(u_val, u_val, cur_b);

            core::limb u2[2u * kMaxLimbs];
            const size_t u2n = umul(u2, u_val.d, u_val.n, u_val.d, u_val.n);

            const int cmp = ucmp(u2, u2n, sh.kn.d, sh.kn.n);
            if (cmp == 0) {
                try_record_direct_factor_gpu(sh, u_val.d, u_val.n);
                continue;
            }
            const bool q_neg = cmp < 0;
            core::limb diff[2u * kMaxLimbs];
            size_t dn = q_neg ? usub(diff, sh.kn.d, sh.kn.n, u2, u2n) : usub(diff, u2, u2n, sh.kn.d, sh.kn.n);

            if (ap.is_q2) {
                for (size_t j = 0; j < dn; ++j) {
                    const uint64_t lo = diff[j] >> 2;
                    const uint64_t hi = (j + 1u < dn) ? (diff[j + 1u] << 62) : 0ull;
                    diff[j] = lo | hi;
                }
                while (dn > 0 && diff[dn - 1] == 0) --dn;
            }

            core::limb q[kMaxLimbs];
            size_t qn = udivexact(q, diff, dn, ap.a.d, ap.a.n);
            if (qn == 0) continue;

            uint32_t fac_buf[256];
            uint16_t fac_cnt = 0;

            // 1. Strip powers of 2
            if (q[0] == 0 || (q[0] & 1u) == 0u) {
                unsigned tz = 0;
                size_t wz = 0;
                while (wz < qn && q[wz] == 0) ++wz;
                if (wz < qn) tz = unsigned(wz * 64u + unsigned(__builtin_ctzll(q[wz])));
                if (tz > 0) {
                    const size_t ws = tz >> 6;
                    const unsigned bs = tz & 63u;
                    if (bs == 0) {
                        for (size_t j = 0; j + ws < qn; ++j) q[j] = q[j + ws];
                    } else {
                        for (size_t j = 0; j + ws < qn; ++j) {
                            uint64_t lo = q[j + ws] >> bs;
                            uint64_t hi = (j + ws + 1u < qn) ? (q[j + ws + 1u] << (64u - bs)) : 0ull;
                            q[j] = lo | hi;
                        }
                    }
                    qn -= ws;
                    while (qn > 0 && q[qn - 1] == 0) --qn;
                    for (unsigned tz_i = 0; tz_i < tz && fac_cnt < 256u; ++tz_i) fac_buf[fac_cnt++] = 0u;
                }
            }

            // 2. Strip A-factors & multiplier k-factors (disabled in GPU soln1/soln2)
            for (uint8_t v = 0; v < ap.s; ++v) {
                const uint32_t idx = ap.fb_idx[v];
                divide_out_prime_gpu(q, qn, fb.prime[idx], fb.pinv32[idx], idx, fac_buf, fac_cnt, 256u);
            }
            for (uint32_t kf = 0; kf < fb.num_k_facs; ++kf) {
                const uint32_t idx = fb.k_fac_idx[kf];
                divide_out_prime_gpu(q, qn, fb.prime[idx], fb.pinv32[idx], idx, fac_buf, fac_cnt, 256u);
            }

            // 3. Strip ALL odd FB primes found by GPU K4 exact Hensel resieve
            uint32_t hcnt = hcnt_row[k];
            if (hcnt > max_hits) hcnt = max_hits;
            const uint32_t *hptr = hits_base + size_t(k) * max_hits;
            for (uint32_t h = 0u; h < hcnt; ++h) {
                const uint32_t idx = hptr[h];
                divide_out_prime_gpu(q, qn, fb.prime[idx], fb.pinv32[idx], idx, fac_buf, fac_cnt, 256u);
            }

            // 4. Classify cofactor: full / 1LP / 64-way AVX-512 IFMA batched 2LP
            if (qn > 1u) continue;
            const uint64_t cof = (qn == 0) ? 1ull : q[0];
            uint64_t rel_lps[max_relation_lps] = {0, 0, 0};
            if (cof == 1ull) {
                wk.emit_relation(sh, slot.a_id, x, uint16_t(b_idx), q_neg, ap.is_q2 ? 1u : 0u, fac_buf, fac_cnt,
                                 rel_lps, 0u);
            } else if (cof <= sh.cfg.lp1_bound) {
                const nt::u128 pmax2 = nt::u128(fb.max_prime) * nt::u128(fb.max_prime);
                if (nt::u128(cof) >= pmax2 && !is_sprp2_u64(cof)) continue;
                rel_lps[0] = cof;
                wk.emit_relation(sh, slot.a_id, x, uint16_t(b_idx), q_neg, ap.is_q2 ? 1u : 0u, fac_buf, fac_cnt,
                                 rel_lps, 1u);
            } else if (sh.cfg.use_dlp && cof <= sh.cfg.lp2_bound) {
                if (is_sprp2_u64(cof)) continue;
                if (wk.pend_cnt >= kCofactBatchMax || wk.pend_fb_used + fac_cnt > kPendingFbCap) {
                    wk.flush_pending(sh);
                }
                gpu_pending_cofact &pc = wk.pend_cof[wk.pend_cnt++];
                pc.cof = nt::u128(cof);
                pc.a_id = slot.a_id;
                pc.x = x;
                pc.b_idx = uint16_t(b_idx);
                pc.fac_off = uint16_t(wk.pend_fb_used);
                pc.fac_cnt = fac_cnt;
                pc.q_neg = q_neg ? 1u : 0u;
                pc.is_q2 = ap.is_q2 ? 1u : 0u;
                if (fac_cnt) std::memcpy(wk.pend_fb + wk.pend_fb_used, fac_buf, fac_cnt * sizeof(uint32_t));
                wk.pend_fb_used += fac_cnt;
            }
        }
    }
    job.surv_count.fetch_add(loc_surv, std::memory_order_relaxed);
    job.rep_overflow.fetch_add(loc_ovf, std::memory_order_relaxed);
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
    for (size_t i = 0; i < ap.a.n; ++i) desc.a_limbs[i] = ap.a.d[i];
    for (size_t i = 0; i < b0.n; ++i) desc.b0_limbs[i] = b0.d[i];
    for (uint32_t v = 0; v < ap.s; ++v) {
        desc.fb_idx[v] = ap.fb_idx[v];
        desc.b_n[v] = uint32_t(ap.B[v].n);
        for (size_t j = 0; j < ap.B[v].n; ++j) desc.B_limbs[v][j] = ap.B[v].d[j];
    }
}

status enqueue_chunk_gpu(gpu_siqs_ctx &gctx, const gpu::arch_profile &prof, uint32_t max_reps_per_b,
                         uint32_t max_hits_per_rep, uint32_t a_id, const a_poly_rec &ap, const sint *b0_if_init,
                         uint32_t chunk_idx, uint32_t eff_b_log, gpu_rep_slot &slot) noexcept {
    const uint32_t b_batch = 1u << eff_b_log;
    siqs_gpu_chunk_dev ck{};
    ck.b_batch_log = eff_b_log;
    ck.b_batch = b_batch;
    ck.flat_cap = gctx.eff_flat_cap;
    ck.bkt_cap = gctx.eff_bkt_cap;
    ck.radix_wgs = prof.radix_wgs_per_b;
    ck.max_reps_per_b = max_reps_per_b;
    ck.max_hits_per_rep = max_hits_per_rep;
    ck.d_flat_buf = gctx.d_flat_buf;
    ck.d_flat_len = gctx.d_flat_len;
    ck.d_bkt_data = gctx.d_bkt_data;
    ck.d_bkt_len = gctx.d_bkt_len;
    ck.d_rep_cnt = slot.d_rep_cnt;
    ck.d_rep_upos = slot.d_rep_upos;
    ck.d_rep_hit_cnt = slot.d_rep_hit_cnt;
    ck.d_rep_hits = slot.d_rep_hits;

    status st = ok_status();
    if (gctx.timing) (void)gpu::event_record(slot.ev_t[0], gctx.st_gpu);

    if (chunk_idx == 0u) {
        fill_a_poly_desc(ap, *b0_if_init, *gctx.h_ap_desc);
        st = gpu::memcpy_h2d(gctx.d_ap_desc, gctx.h_ap_desc, sizeof(siqs_gpu_a_poly_desc), gctx.st_gpu);
        if (!st.ok()) return st;
        st = gctx.ops.init_a_poly(gctx.fb, gctx.d_ap_desc, ap.s, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv,
                                  gctx.st_gpu);
    } else {
        // Single-bit Gray step from gray_hi(chunk_idx - 1) to gray_hi(chunk_idx)
        const uint32_t g_prev = (chunk_idx - 1u) ^ ((chunk_idx - 1u) >> 1u);
        const uint32_t g_curr = chunk_idx ^ (chunk_idx >> 1u);
        const uint32_t hi_bit = unsigned(__builtin_ctz(g_prev ^ g_curr));
        const uint32_t v = eff_b_log + hi_bit + 1u;
        const bool add_delta = ((g_curr >> hi_bit) & 1u) != 0u;
        const uint32_t *d_delta = gctx.d_b_ainv + size_t(v) * gctx.fb.fb_stride;
        st = gctx.ops.step_chunk(gctx.fb, d_delta, add_delta, gctx.d_soln1, gctx.d_soln2, gctx.st_gpu);
    }
    if (!st.ok()) return st;
    if (gctx.timing) (void)gpu::event_record(slot.ev_t[1], gctx.st_gpu);

    // Zero tiny chunk counters
    if (gctx.fb.med_end_gpu < gctx.fb.fb_size) {
        st = gpu::memset_async(gctx.d_flat_len, 0, size_t(b_batch) * sizeof(uint32_t), gctx.st_gpu);
        if (!st.ok()) return st;
        st = gpu::memset_async(gctx.d_bkt_len, 0, size_t(b_batch) * gctx.fb.num_blocks * sizeof(uint32_t), gctx.st_gpu);
        if (!st.ok()) return st;
    }
    st = gpu::memset_async(slot.d_rep_cnt, 0, size_t(b_batch) * sizeof(uint32_t), gctx.st_gpu);
    if (!st.ok()) return st;

    // K1: Wave32-ballot flat scatter (`p >= med_cut`) — Level-2 arch override if bound, else Level-0/1
    {
        gpu::func_t fn1 = (eff_b_log == 4u) ? gctx.ops.fn_flat_scatter_b4
                          : (eff_b_log == 5u ? gctx.ops.fn_flat_scatter_b5 : nullptr);
        if (fn1 && gctx.fb.med_end_gpu < gctx.fb.fb_size) {
            uint32_t med_end = gctx.fb.med_end_gpu;
            uint32_t fb_size = gctx.fb.fb_size;
            uint32_t fb_stride = gctx.fb.fb_stride;
            uint32_t total_len = gctx.fb.total_len;
            uint32_t flat_cap = ck.flat_cap;
            void *params[] = {&gctx.fb.d_prime, &gctx.fb.d_logp, &gctx.d_soln1, &gctx.d_soln2, &gctx.d_b_ainv,
                              &med_end,         &fb_size,        &fb_stride,    &total_len,    &flat_cap,
                              &ck.d_flat_buf,   &ck.d_flat_len};
            const uint32_t gx = (fb_size - med_end + 255u) / 256u;
            st = gpu::launch_func(fn1, gx, 1u, 1u, 256u, 1u, 1u, 0u, gctx.st_gpu, params);
        } else {
            st = gctx.ops.flat_scatter(gctx.fb, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv, ck, gctx.st_gpu);
        }
    }
    if (!st.ok()) return st;
    if (gctx.timing) (void)gpu::event_record(slot.ev_t[2], gctx.st_gpu);

    // K2: Coalesced LDS radix bucketing
    st = gctx.ops.radix_bucket(gctx.fb, ck, gctx.st_gpu);
    if (!st.ok()) return st;
    if (gctx.timing) (void)gpu::event_record(slot.ev_t[3], gctx.st_gpu);

    // K3: 32 KB LDS block sieve + SWAR survivor scan — Level-2 arch override if bound, else Level-0/1
    {
        gpu::func_t fn3 = (eff_b_log == 4u) ? gctx.ops.fn_sieve_block_b4
                          : (eff_b_log == 5u ? gctx.ops.fn_sieve_block_b5 : nullptr);
        if (fn3) {
            uint32_t spv_end = gctx.fb.spv_end;
            uint32_t tb = gctx.fb.tier_b_start;
            uint32_t tc = gctx.fb.tier_c_start;
            uint32_t med_end = gctx.fb.med_end_gpu;
            uint32_t fb_size = gctx.fb.fb_size;
            uint32_t fb_stride = gctx.fb.fb_stride;
            uint32_t num_blocks = gctx.fb.num_blocks;
            uint32_t bkt_cap = ck.bkt_cap;
            uint32_t mrep = ck.max_reps_per_b;
            void *params[] = {&gctx.fb.d_prime, &gctx.fb.d_barrett32, &gctx.fb.d_logp,   &gctx.fb.d_block_thresh,
                              &gctx.d_soln1,    &gctx.d_soln2,        &gctx.d_b_ainv,    &spv_end,
                              &tb,              &tc,                  &med_end,          &fb_size,
                              &fb_stride,       &num_blocks,          &ck.d_bkt_data,    &ck.d_bkt_len,
                              &bkt_cap,         &mrep,                &ck.d_rep_cnt,     &ck.d_rep_upos,
                              &ck.d_rep_hit_cnt};
            st = gpu::launch_func(fn3, num_blocks, b_batch, 1u, 256u, 1u, 1u, 0u, gctx.st_gpu, params);
        } else {
            st = gctx.ops.sieve_block_32k(gctx.fb, gctx.d_soln1, gctx.d_soln2, gctx.d_b_ainv, ck, gctx.st_gpu);
        }
    }
    if (!st.ok()) return st;
    if (gctx.timing) (void)gpu::event_record(slot.ev_t[4], gctx.st_gpu);

    // K4: Exact zero-division GPU resieve over ALL odd FB primes — Level-2 arch override if bound
    {
        gpu::func_t fn4 = (eff_b_log == 4u) ? gctx.ops.fn_resieve_b4
                          : (eff_b_log == 5u ? gctx.ops.fn_resieve_b5 : nullptr);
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
    if (gctx.timing) (void)gpu::event_record(slot.ev_t[5], gctx.st_gpu);

    // Signal K4 completion, then DMA compact survivor outputs on dedicated `st_copy` (100% overlapped with next GPU chunk!)
    if (!slot.unified) {
        st = gpu::event_record(slot.ev_k4, gctx.st_gpu);
        if (st.ok()) st = gpu::stream_wait_event(gctx.st_copy, slot.ev_k4);
        const size_t cnt_b = size_t(b_batch) * sizeof(uint32_t);
        const size_t upos_b = size_t(b_batch) * max_reps_per_b * sizeof(uint32_t);
        const size_t hits_b = size_t(b_batch) * max_reps_per_b * max_hits_per_rep * sizeof(uint32_t);
        if (st.ok()) st = gpu::memcpy_d2h(slot.h_rep_cnt, slot.d_rep_cnt, cnt_b, gctx.st_copy);
        if (st.ok()) st = gpu::memcpy_d2h(slot.h_rep_upos, slot.d_rep_upos, upos_b, gctx.st_copy);
        if (st.ok()) st = gpu::memcpy_d2h(slot.h_rep_hit_cnt, slot.d_rep_hit_cnt, upos_b, gctx.st_copy);
        if (st.ok()) st = gpu::memcpy_d2h(slot.h_rep_hits, slot.d_rep_hits, hits_b, gctx.st_copy);
        if (st.ok()) st = gpu::event_record(slot.ev_done, gctx.st_copy);
        if (!st.ok()) return st;
    } else {
        st = gpu::event_record(slot.ev_done, gctx.st_gpu);
        if (!st.ok()) return st;
    }

    slot.in_flight = true;
    slot.a_id = a_id;
    slot.chunk_idx = chunk_idx;
    slot.b_batch = b_batch;
    slot.b_batch_log = eff_b_log;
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
    if (prof.b_batch_log > 6u) prof.b_batch_log = 6u;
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

    // Initialize GPU context, ops dispatch table, and upload read-only Factor Base once!
    gpu_siqs_ctx gctx{};
    gctx.ops = siqs_gpu_default_ops(dev_info);
    gctx.timing = gp.enable_kernel_timing;
    if (gp.arch_module_path && gp.arch_module_path[0]) {
        st = siqs_gpu_bind_arch_module(gctx.ops, gp.arch_module_path);
        if (!st.ok()) return st;
        if (gstats) gstats->arch_module_loaded = true;
    }
    st = gpu::stream_create(gctx.st_gpu);
    if (st.ok()) st = gpu::stream_create(gctx.st_copy);
    if (!st.ok()) return st;

    const uint32_t fb_n = sh.fb.size;
    const uint32_t fb_stride = sh.fb.padded_size;
    const uint32_t num_blocks = sh.cfg.num_blocks;
    const uint32_t eff_b_log_max = (sh.cfg.a_factors > 1u && (sh.cfg.a_factors - 1u) < prof.b_batch_log)
                                       ? (sh.cfg.a_factors - 1u)
                                       : prof.b_batch_log;
    const uint32_t max_b_batch = 1u << eff_b_log_max;
    const uint32_t max_reps_per_b = gp.max_reps_per_b ? gp.max_reps_per_b : 512u;
    const uint32_t max_hits_per_rep = gp.max_hits_per_rep ? gp.max_hits_per_rep : 64u;

    // Partition FB tiers cleanly on host
    uint32_t tier_b = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, 1024u) - sh.fb.prime);
    if (tier_b < sh.cfg.spv_end) tier_b = sh.cfg.spv_end;
    uint32_t tier_c = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, kBlockSize) - sh.fb.prime);
    if (tier_c < tier_b) tier_c = tier_b;
    uint32_t med_end_gpu = uint32_t(algo::lower_bound(sh.fb.prime, sh.fb.prime + fb_n, prof.med_cut) - sh.fb.prime);
    if (med_end_gpu < tier_c) med_end_gpu = tier_c;

    gctx.fb.fb_size = fb_n;
    gctx.fb.fb_stride = fb_stride;
    gctx.fb.spv_end = sh.cfg.spv_end;
    gctx.fb.tier_b_start = tier_b;
    gctx.fb.tier_c_start = tier_c;
    gctx.fb.med_end_gpu = med_end_gpu;
    gctx.fb.sieve_half = sh.cfg.sieve_half;
    gctx.fb.total_len = 2u * sh.cfg.sieve_half;
    gctx.fb.num_blocks = num_blocks;

    // Dynamically tighten flat_cap & bkt_cap via exact Mertens sum so flat+bkt stay 100% resident in L2/MALL!
    {
        double sum_inv_p = 0.0;
        for (uint32_t i = med_end_gpu; i < fb_n; ++i) sum_inv_p += 2.0 / double(sh.fb.prime[i]);
        const double exp_hits = double(gctx.fb.total_len) * sum_inv_p;
        uint32_t fc = uint32_t(exp_hits * 1.45 + 8192.0);
        fc = (fc + 4095u) & ~4095u;
        if (fc < 16384u) fc = 16384u;
        if (fc > prof.flat_cap) fc = prof.flat_cap;
        uint32_t bc = uint32_t((exp_hits / double(num_blocks)) * 1.65 + 1024.0);
        bc = (bc + 1023u) & ~1023u;
        if (bc < 2048u) bc = 2048u;
        if (bc > prof.bucket_cap) bc = prof.bucket_cap;
        gctx.eff_flat_cap = fc;
        gctx.eff_bkt_cap = bc;
    }

    // Allocate device FB + work buffers
    st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_prime), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_sqrt_kn), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_pinv32), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_qmax32), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_barrett32), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_barrett_m), size_t(fb_stride) * sizeof(uint64_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_logp), size_t(fb_stride) * sizeof(uint8_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.fb.d_block_thresh), size_t(num_blocks) * sizeof(uint8_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_ap_desc), sizeof(siqs_gpu_a_poly_desc));
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&gctx.h_ap_desc), sizeof(siqs_gpu_a_poly_desc));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_soln1), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_soln2), size_t(fb_stride) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_b_ainv), size_t(kMaxAFactors) * fb_stride * sizeof(uint32_t));
    if (med_end_gpu < fb_n) {
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_flat_buf), size_t(max_b_batch) * gctx.eff_flat_cap * sizeof(uint32_t));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_flat_len), size_t(max_b_batch) * sizeof(uint32_t));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_data), size_t(max_b_batch) * num_blocks * gctx.eff_bkt_cap * sizeof(uint32_t));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&gctx.d_bkt_len), size_t(max_b_batch) * num_blocks * sizeof(uint32_t));
    }
    for (int sl = 0; st.ok() && sl < 3; ++sl) {
        st = gctx.slots[sl].allocate(max_b_batch, max_reps_per_b, max_hits_per_rep, prof.prefer_zero_copy, gctx.timing);
    }
    if (!st.ok()) return st;

    // Build transient qmax32 & barrett32 arrays on e.stack and upload FB tables H2D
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
        st = gpu::memcpy_h2d(gctx.fb.d_prime, sh.fb.prime, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_sqrt_kn, sh.fb.sqrt_kn, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_pinv32, sh.fb.pinv32, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_qmax32, h_qmax32, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_barrett32, h_barrett32, size_t(fb_stride) * sizeof(uint32_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_barrett_m, sh.fb.barrett_m, size_t(fb_stride) * sizeof(uint64_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_logp, sh.fb.logp, size_t(fb_stride) * sizeof(uint8_t), gctx.st_gpu);
        if (st.ok()) st = gpu::memcpy_h2d(gctx.fb.d_block_thresh, sh.cfg.block_thresh, size_t(num_blocks) * sizeof(uint8_t), gctx.st_gpu);
        if (st.ok()) st = gpu::stream_sync(gctx.st_gpu);
        if (!st.ok()) return st;
    }

    uint32_t target_est = sh.cfg.use_dlp ? (sh.fb.size + sh.cfg.target_excess)
                                         : (sh.fb.size + sh.cfg.target_excess + sh.fb.size / 20u);
    sh.target_est_rels.store(target_est, std::memory_order_release);

    const unsigned bg_w = (W < prof.bg_cpu_threads) ? W : (prof.bg_cpu_threads ? prof.bg_cpu_threads : 1u);
    const team_view bg_team = (e.team.t && bg_w > 1u) ? team_part(e.team, 0, bg_w) : team_view{};
    uint32_t total_deps_tried = 0;

    // Maintain A-poly cursor across rounds so we never waste partial A-polys
    bool have_active_a = false;
    uint32_t cur_a_id = 0;
    uint32_t cur_chunk_idx = 0;
    uint32_t cur_num_chunks = 0;
    uint32_t cur_eff_b_log = eff_b_log_max;
    sint cur_b0{};

    auto advance_next_chunk = [&]() noexcept -> bool {
        while (true) {
            if (have_active_a && cur_chunk_idx < cur_num_chunks) return true;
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
            if (!init_a_poly_params(sh, seq, ap, cur_b0)) continue;
            cur_a_id = uint32_t(a_id);
            cur_eff_b_log = (ap.s > 1u && uint32_t(ap.s - 1u) < eff_b_log_max) ? uint32_t(ap.s - 1u) : eff_b_log_max;
            const uint32_t b_count = 1u << (ap.s - 1u);
            cur_num_chunks = b_count >> cur_eff_b_log;
            cur_chunk_idx = 0u;
            have_active_a = true;
            return true;
        }
    };

    for (int round = 0; round < 64; ++round) {
        // Phase A: Double-Buffered Heterogeneous GPU Sieving + Background CPU Trial-Div/IFMA Cofact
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
            for (int sl = 0; sl < 3; ++sl) gctx.slots[sl].in_flight = false;

            // 3-slot ring buffer: 2 chunks in-flight on GPU (compute + async D2H copy overlapped 100%)
            // while CPU background workers trial-divide the completed 3rd slot!
            int head = 0;
            int tail = 0;
            int in_flight = 0;
            while (in_flight < 2 && advance_next_chunk()) {
                st = enqueue_chunk_gpu(gctx, prof, max_reps_per_b, max_hits_per_rep, cur_a_id, sh.a_polys[cur_a_id],
                                       (cur_chunk_idx == 0u) ? &cur_b0 : nullptr, cur_chunk_idx, cur_eff_b_log,
                                       gctx.slots[tail]);
                if (!st.ok()) return st;
                ++cur_chunk_idx;
                if (gstats) ++gstats->gpu_chunks;
                tail = (tail + 1) % 3;
                ++in_flight;
            }

            while (in_flight > 0) {
                gpu_rep_slot &cur_slot = gctx.slots[head];
                st = gpu::event_sync(cur_slot.ev_done);
                if (!st.ok()) return st;
                if (gctx.timing && gstats) {
                    float dt = 0.0f;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_t[0], cur_slot.ev_t[1]).ok()) gstats->k0_ms += dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_t[1], cur_slot.ev_t[2]).ok()) gstats->k1_ms += dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_t[2], cur_slot.ev_t[3]).ok()) gstats->k2_ms += dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_t[3], cur_slot.ev_t[4]).ok()) gstats->k3_ms += dt;
                    if (gpu::event_elapsed_ms(dt, cur_slot.ev_t[4], cur_slot.ev_t[5]).ok()) gstats->k4_ms += dt;
                }
                head = (head + 1) % 3;
                --in_flight;

                // Keep GPU queue fed with 2 in-flight chunks BEFORE CPU starts trial division of `cur_slot`!
                if (!sh.stop_flag.load(std::memory_order_acquire) && advance_next_chunk()) {
                    st = enqueue_chunk_gpu(gctx, prof, max_reps_per_b, max_hits_per_rep, cur_a_id, sh.a_polys[cur_a_id],
                                           (cur_chunk_idx == 0u) ? &cur_b0 : nullptr, cur_chunk_idx, cur_eff_b_log,
                                           gctx.slots[tail]);
                    if (!st.ok()) return st;
                    ++cur_chunk_idx;
                    if (gstats) ++gstats->gpu_chunks;
                    tail = (tail + 1) % 3;
                    ++in_flight;
                }

                // Parallel CPU trial division + 64-way AVX-512 IFMA cofactorization of `cur_slot`
                const auto tc0 = std::chrono::steady_clock::now();
                const uint64_t t_td0 = sh.prof_enabled ? machine::cycles() : 0u;
                chunk_tdiv_job job{};
                job.sh = &sh;
                job.workers = workers;
                job.slot = &cur_slot;
                job.max_reps_per_b = max_reps_per_b;
                job.max_hits_per_rep = max_hits_per_rep;
                if (bg_w > 1u && bg_team.t) {
                    team_run(bg_team, chunk_tdiv_worker_fn, &job);
                } else {
                    chunk_tdiv_worker_fn(&job, 0, 1);
                }
                if (sh.prof_enabled) sh.prof_tdiv_cycles.fetch_add(machine::cycles() - t_td0, std::memory_order_relaxed);
                if (gstats) {
                    gstats->cpu_tdiv_wall_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    gstats->gpu_survivors += job.surv_count.load(std::memory_order_relaxed);
                    gstats->gpu_rep_overflows += job.rep_overflow.load(std::memory_order_relaxed);
                }
                sh.total_b_polys.fetch_add(cur_slot.b_batch, std::memory_order_relaxed);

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
    if (st.ok()) st = ops.gf2_spmv(d_rp, d_ci, nrows, d_x, d_y, stream);  // warmup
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
