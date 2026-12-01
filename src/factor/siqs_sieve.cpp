// SPDX-License-Identifier: LGPL-3.0-or-later
// SIQS L1 32 KB segmented block sieving, 32-bit packed large-prime buckets,
// 4 KB block-bitmap zero-division resieve, trial division, and 1LP/2LP cofactorization.
// Zero heap allocation, zero TLS (contract 01).
#include "factor/siqs_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "common/machine.hpp"
#include "factor/avx512/siqs_avx512.hpp"
#include "factor/cofact.hpp"
#include <cstring>

namespace sbn4::factor::siqs_detail {

namespace {

inline constexpr uint32_t kMaxReportsPerBlock = 2048u;
inline constexpr uint32_t kMaxHitsPerReport = 96u;
inline constexpr uint32_t kLocalBatchRels = 512u;
inline constexpr uint32_t kLocalBatchFb = 24576u;
inline constexpr uint32_t kPendingFbCap = 8192u;

// Compute exact multi-limb gcd(a, b) for checking direct factor when Q(x) == 0.
bool try_record_direct_factor(siqs_shared &sh, const core::limb *u, size_t un) noexcept {
    if (un == 0) return false;
    // Check if 1 < gcd(u, N) < N via simple Euclidean/binary gcd on small stack buffers (<= 16 limbs)
    // Only ever triggered on the extremely rare event Q(x) == 0.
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

// Divide `q[0..qn)` by odd prime `p` as many times as it goes, appending `fb_idx` to `out_fb` each time.
// Uses 1-limb 64-bit Hensel exact division (Jebelean divexact_1): simultaneously tests `p | q` and computes `q / p`
// with ZERO hardware divisions (`divq`) and ZERO Barrett reductions!
inline void divide_out_prime(core::limb *q, size_t &qn, uint32_t p, uint32_t pinv32, uint32_t fb_idx, uint32_t *out_fb,
                             uint16_t &out_cnt, uint16_t max_cnt) noexcept {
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

inline constexpr uint32_t kSeenHalfWords = siqs_shared::kSeenWords / 2u;

inline uint32_t hash_lp_bit(uint64_t lp) noexcept {
    uint64_t h = lp * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    return uint32_t((h >> 32) & (kSeenHalfWords * 64u - 1u));
}

}  // namespace

size_t worker_buf_bytes(const siqs_shared &sh) noexcept {
    const uint32_t fb_pad = sh.fb.padded_size;
    const uint32_t med_pad = sh.fb.med_pad;
    const uint32_t ns = sh.fb.num_slices;
    const uint32_t nb = sh.cfg.num_blocks;
    // Per-(slice, block) capacity: Mertens bound <= 3800 avg hits/block per 1-bit slice, 5120 is >22 sigma safe
    // and keeps 3 slices * 12 blocks = 720 KB resident inside Zen 5's 1 MB private L2 cache!
    const uint32_t cap_per_blk = 5120u;
    size_t b = 0;
    b += kBlockSize + 128u;                                               // sieve (+64B dummy sink for branchless cmov)
    b += size_t(fb_pad) * sizeof(uint32_t) * 2u + 128u;                   // soln1, soln2
    b += size_t(med_pad) * sizeof(uint16_t) * 3u + 192u;                  // run1_16, run2_16, qmax16_eff
    b += size_t(sh.cfg.a_factors) * fb_pad * sizeof(uint32_t) + 64u;      // b_ainv
    b += size_t(fb_pad) + 64u;                                            // is_a_fac
    if (ns > 0) {
        b += size_t(ns) * nb * cap_per_blk * sizeof(uint32_t) + 64u;      // bucket_data
        b += size_t(ns) * nb * sizeof(uint32_t) + 64u;                    // bucket_len
    }
    b += kMaxReportsPerBlock * sizeof(uint16_t) + 64u;                    // reports
    b += (kBlockSize / 64u) * sizeof(uint64_t) + 64u;                     // report_bits
    b += 64u * kMaxHitsPerReport * sizeof(uint32_t) + 64u;                // hit_fb
    b += kLocalBatchRels * sizeof(relation_rec) + 64u;                    // local_rels
    b += kLocalBatchFb * sizeof(uint32_t) + 64u;                          // local_fb
    b += kCofactBatchMax * sizeof(pending_cofact) + 64u;                  // pend_cof
    b += kPendingFbCap * sizeof(uint32_t) + 64u;                          // pend_fb
    b += 4096u;
    return b;
}

void init_worker_buf(const siqs_shared &sh, frame &f, siqs_worker_buf &wb) noexcept {
    const uint32_t fb_pad = sh.fb.padded_size;
    const uint32_t med_pad = sh.fb.med_pad;
    const uint32_t ns = sh.fb.num_slices;
    const uint32_t nb = sh.cfg.num_blocks;
    wb.sieve = f.take<uint8_t>(kBlockSize + 64u);
    wb.soln1 = f.take<uint32_t>(fb_pad);
    wb.soln2 = f.take<uint32_t>(fb_pad);
    wb.run1_16 = f.take<uint16_t>(med_pad);
    wb.run2_16 = f.take<uint16_t>(med_pad);
    wb.qmax16_eff = f.take<uint16_t>(med_pad);
    wb.b_ainv = f.take<uint32_t>(size_t(sh.cfg.a_factors) * fb_pad);
    wb.is_a_fac = f.take<uint8_t>(fb_pad);
    wb.bucket_cap_per_blk = 5120u;
    if (ns > 0) {
        wb.bucket_data = f.take<uint32_t>(size_t(ns) * nb * wb.bucket_cap_per_blk);
        wb.bucket_len = f.take<uint32_t>(size_t(ns) * nb);
    } else {
        wb.bucket_data = nullptr;
        wb.bucket_len = nullptr;
    }
    wb.reports = f.take<uint16_t>(kMaxReportsPerBlock);
    wb.report_bits = f.take<uint64_t>(kBlockSize / 64u);
    wb.hit_fb = f.take<uint32_t>(64u * kMaxHitsPerReport);
    wb.local_rels = f.take<relation_rec>(kLocalBatchRels);
    wb.local_fb = f.take<uint32_t>(kLocalBatchFb);
    wb.pend_cof = f.take<pending_cofact>(kCofactBatchMax);
    wb.pend_fb = f.take<uint32_t>(kPendingFbCap);
    std::memset(wb.report_bits, 0, (kBlockSize / 64u) * sizeof(uint64_t));
}

void sieve_a_poly(siqs_shared &sh, uint32_t a_id, siqs_worker_buf &wb) noexcept {
    const a_poly_rec &ap = sh.a_polys[a_id];
    const factor_base &fb = sh.fb;
    const uint32_t fb_n = fb.size;
    const uint32_t spv_end = sh.cfg.spv_end;
    const uint32_t med_end = sh.cfg.med_end;
    const uint32_t M = sh.cfg.sieve_half;
    const uint32_t total_len = 2u * M;
    const uint32_t num_blocks = sh.cfg.num_blocks;
    const uint32_t num_slices = fb.num_slices;
    const uint32_t b_count = 1u << (ap.s - 1u);

    // Local batch buffer in worker frame (keeps worker thread stack < 4 KB)
    relation_rec *local_rels = wb.local_rels;
    uint32_t *local_fb = wb.local_fb;
    uint32_t loc_r = 0;
    uint32_t loc_f = 0;
    uint32_t loc_full = 0, loc_lp1 = 0, loc_lp2 = 0, loc_est_cyc = 0;

    auto flush_local = [&]() noexcept {
        if (loc_r == 0) return;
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
        loc_r = 0;
        loc_f = 0;
        loc_full = 0;
        loc_lp1 = 0;
        loc_lp2 = 0;
        loc_est_cyc = 0;
    };

    auto emit_relation = [&](int32_t x, uint16_t rel_b_idx, bool q_neg, uint8_t is_q2, const uint32_t *fbuf,
                             uint16_t fcnt, const uint64_t rel_lps[max_relation_lps], uint8_t rel_nlp) noexcept {
        if (rel_nlp == 0u) {
            ++loc_full;
            ++loc_est_cyc;
        } else if (rel_nlp == 1u) {
            ++loc_lp1;
            const uint32_t bpos = hash_lp_bit(rel_lps[0]);
            const uint64_t bmask = 1ull << (bpos & 63u);
            // Half 0 (lp_seen[0..kSeenHalfWords)) tracks 1LP primes only (unpolluted by singleton 2LPs).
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
                // Half 1 (lp_seen[kSeenHalfWords..kSeenWords)) tracks 2LP primes.
                const uint64_t p2_0 = sh.lp_seen[kSeenHalfWords + (b0 >> 6)].fetch_or(m0, std::memory_order_relaxed);
                const uint64_t p2_1 = sh.lp_seen[kSeenHalfWords + (b1 >> 6)].fetch_or(m1, std::memory_order_relaxed);
                if (s1_0 && s1_1) {
                    ++loc_est_cyc;
                } else if ((s1_0 || (p2_0 & m0)) && (s1_1 || (p2_1 & m1)) && ((loc_lp2 & 3u) == 0u)) {
                    ++loc_est_cyc;
                }
            }
        }

        if (loc_r >= kLocalBatchRels || loc_f + fcnt > kLocalBatchFb) flush_local();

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
    };

    // 64-slot pending composite 2LP cofactor batch -> 8/16-lane AVX-512 IFMA ECM
    pending_cofact *pend_cof = wb.pend_cof;
    uint32_t *pend_fb = wb.pend_fb;
    uint32_t pend_cnt = 0u;
    uint32_t pend_fb_used = 0u;

    auto flush_pending = [&]() noexcept {
        if (pend_cnt == 0u) return;
        nt::u128 cofs[kCofactBatchMax];
        cofact_slot_result res[kCofactBatchMax];
        for (uint32_t i = 0u; i < pend_cnt; ++i) cofs[i] = pend_cof[i].cof;
        cofact_batch(cofs, pend_cnt, fb.max_prime, sh.cfg.lp1_bound, 2u, res);
        for (uint32_t i = 0u; i < pend_cnt; ++i) {
            if (!res[i].ok) continue;
            const pending_cofact &pc = pend_cof[i];
            uint32_t fbuf[256];
            uint16_t fcnt = pc.fac_cnt;
            if (fcnt) std::memcpy(fbuf, pend_fb + pc.fac_off, fcnt * sizeof(uint32_t));
            bool good = true;
            for (uint8_t j = 0u; j < res[i].nfb; ++j) {
                const uint32_t fp = res[i].fb_primes[j];
                const uint32_t *it = algo::lower_bound(fb.prime, fb.prime + fb_n, fp);
                if (it != fb.prime + fb_n && *it == fp) {
                    if (fcnt < 256u) fbuf[fcnt++] = uint32_t(it - fb.prime);
                } else {
                    good = false;
                    break;
                }
            }
            if (!good) continue;
            uint64_t rlps[max_relation_lps] = {0, 0, 0};
            for (uint8_t j = 0u; j < res[i].nlp; ++j) rlps[j] = res[i].lps[j];
            emit_relation(pc.x, pc.b_idx, pc.q_neg != 0u, pc.is_q2, fbuf, fcnt, rlps, res[i].nlp);
        }
        pend_cnt = 0u;
        pend_fb_used = 0u;
    };

    // Per-block report hit lists in worker frame (populated by large-prime bucket scan + medium-prime resieve)
    uint32_t *hit_fb = wb.hit_fb;
    uint16_t hit_cnt[64];

    // Maintain current b_i across Gray-code walk
    sint cur_b = ap.B[0];
    if (ap.b0_plus_a) sadd(cur_b, cur_b, ap.a);
    for (uint8_t v = 1; v < ap.s; ++v) sadd(cur_b, cur_b, ap.B[v]);

    uint32_t prev_gray = 0;
    const bool prof = sh.prof_enabled;
    uint64_t cyc_poly = 0, cyc_med = 0, cyc_large = 0, cyc_tdiv = 0;

    for (uint32_t b_idx = 0; b_idx < b_count; ++b_idx) {
        if (sh.stop_flag.load(std::memory_order_relaxed)) break;

        const uint64_t tp0 = prof ? machine::cycles() : 0u;
        bool do_update = false;
        bool add_delta = false;
        const uint32_t *delta = wb.b_ainv;
        if (b_idx > 0) {
            // Gray-code step from b_idx - 1 to b_idx
            const uint32_t gray = b_idx ^ (b_idx >> 1);
            const uint32_t diff = gray ^ prev_gray;
            const uint32_t bit = unsigned(__builtin_ctz(diff));
            const uint32_t v = bit + 1u;
            const bool flipped_to_neg = ((gray >> bit) & 1u) != 0u;
            prev_gray = gray;

            // Update b_i = b_{i-1} +/- 2*B_v
            sint two_bv;
            smul_i64(two_bv, ap.B[v], 2);
            if (flipped_to_neg) {
                ssub(cur_b, cur_b, two_bv);
            } else {
                sadd(cur_b, cur_b, two_bv);
            }
            do_update = true;
            add_delta = flipped_to_neg;
            delta = wb.b_ainv + size_t(v) * fb.padded_size;
        }

        // 1. AVX-512 small-prime root update [1 .. spv_end) + medium-prime root update & 16-bit pack [spv_end .. med_end)
        if (do_update) {
            siqs_avx512::update_small_roots(wb.soln1, wb.soln2, fb.prime, delta, 1u, spv_end, add_delta);
        }
        siqs_avx512::update_and_pack_med_roots(wb.soln1, wb.soln2, fb.prime, delta, wb.run1_16, wb.run2_16, spv_end,
                                               med_end, do_update, add_delta);

        // 2. Fused AVX-512 large-prime root update + 32-bit packed bucket scatter
        if (num_slices > 0) {
            std::memset(wb.bucket_len, 0, size_t(num_slices) * num_blocks * sizeof(uint32_t));
            const uint32_t cap = wb.bucket_cap_per_blk;
            for (uint32_t sl = 0; sl < num_slices; ++sl) {
                uint32_t *slen = wb.bucket_len + size_t(sl) * num_blocks;
                uint32_t *sdata = wb.bucket_data + size_t(sl) * num_blocks * cap;
                siqs_avx512::update_and_scatter_slice(wb.soln1, wb.soln2, fb.prime, delta, fb.slice_log_split[sl],
                                                      fb.slice_start[sl], fb.slice_start[sl + 1u], total_len, cap, slen,
                                                      sdata, do_update, add_delta);
            }
        }
        if (prof) cyc_poly += machine::cycles() - tp0;

        // 3. Process each 32 KB L1 block
        for (uint32_t blk = 0; blk < num_blocks; ++blk) {
            const uint64_t tm0 = prof ? machine::cycles() : 0u;
            uint8_t *sieve = wb.sieve;

            // 3a. AVX-512 block zero + tiered L1 medium-prime sieve
            siqs_avx512::sieve_med_block_32k(sieve, fb.prime, fb.logp, wb.run1_16, wb.run2_16, spv_end, med_end);
            const uint64_t tl0 = prof ? machine::cycles() : 0u;
            if (prof) cyc_med += tl0 - tm0;

            // 3b. Large primes: 4x-unrolled sequential stream from block's buckets into L1
            if (num_slices > 0) {
                const uint32_t cap = wb.bucket_cap_per_blk;
                for (uint32_t sl = 0; sl < num_slices; ++sl) {
                    const uint32_t len = wb.bucket_len[size_t(sl) * num_blocks + blk];
                    const uint32_t *bptr = wb.bucket_data + (size_t(sl) * num_blocks + blk) * cap;
                    siqs_avx512::sieve_large_bucket_32k(sieve, bptr, len, fb.slice_log_base[sl]);
                }
            }
            const uint64_t tt0 = prof ? machine::cycles() : 0u;
            if (prof) cyc_large += tt0 - tl0;

            // 3c. AVX-512BW 256-byte-stride hierarchical threshold scan over 32 KB block (per-block parabola threshold)
            const uint8_t blk_thresh = blk < 128u ? sh.cfg.block_thresh[blk] : sh.cfg.sieve_thresh;
            const uint32_t nrep = siqs_avx512::scan_block_32k(sieve, blk_thresh, wb.reports, kMaxReportsPerBlock);
            if (nrep == 0) {
                if (prof) cyc_tdiv += machine::cycles() - tt0;
                continue;
            }

            // Process survivors in chunks of up to 64 (typically all fit in 1 chunk!)
            const uint32_t blk_base = blk * kBlockSize;
            for (uint32_t r0 = 0; r0 < nrep; r0 += 64u) {
                const uint32_t chunk = (nrep - r0 < 64u) ? (nrep - r0) : 64u;
                const uint16_t *reps = wb.reports + r0;
                uint64_t *rbits = wb.report_bits;

                for (uint32_t k = 0; k < chunk; ++k) hit_cnt[k] = 0;
                if (chunk >= 5u) {
                    for (uint32_t k = 0; k < chunk; ++k) {
                        const uint32_t off = reps[k];
                        rbits[off >> 6] |= 1ull << (off & 63u);
                    }
                }

                // AVX-512 16-lane cmpeq (chunk <= 4) or 4x-unrolled 4 KB bitmap large-prime resieve
                if (num_slices > 0) {
                    const uint32_t cap = wb.bucket_cap_per_blk;
                    for (uint32_t sl = 0; sl < num_slices; ++sl) {
                        const uint32_t len = wb.bucket_len[size_t(sl) * num_blocks + blk];
                        const uint32_t *bptr = wb.bucket_data + (size_t(sl) * num_blocks + blk) * cap;
                        siqs_avx512::resieve_large_bucket_32k(bptr, len, fb.slice_start[sl], reps, chunk, rbits,
                                                              hit_fb, hit_cnt, kMaxHitsPerReport);
                    }
                }

                if (chunk >= 5u) {
                    for (uint32_t k = 0; k < chunk; ++k) {
                        const uint32_t off = reps[k];
                        rbits[off >> 6] &= ~(1ull << (off & 63u));
                    }
                }

                // 3d. Evaluate Q(x) and complete exact trial division & 1LP/2LP cofactorization for each survivor
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t u_pos = blk_base + reps[k];
                    const int32_t x = int32_t(u_pos) - int32_t(M);

                    // AVX-512 16-lane 32-bit Hensel resieve over skipped small primes [1 .. spv_end)
                    // + 32-lane 16-bit Hensel resieve over ALL medium primes [spv_end .. med_end)
                    siqs_avx512::resieve_small_u32(u_pos, 1u, spv_end, wb.soln1, wb.soln2, fb.prime, fb.pinv32,
                                                   fb.qmax32, hit_fb + k * kMaxHitsPerReport, hit_cnt[k],
                                                   kMaxHitsPerReport);
                    siqs_avx512::resieve_med_32k(reps[k], spv_end, med_end, wb.run1_16, wb.run2_16, fb.pinv16,
                                                 wb.qmax16_eff, hit_fb + k * kMaxHitsPerReport, hit_cnt[k],
                                                 kMaxHitsPerReport);

                    // u = (is_q2 ? 2*a*x + b : a*x + b)
                    sint u_val;
                    smul_i64(u_val, ap.a, ap.is_q2 ? (int64_t(x) * 2) : int64_t(x));
                    sadd(u_val, u_val, cur_b);

                    // u^2
                    core::limb u2[2u * kMaxLimbs];
                    const size_t u2n = umul(u2, u_val.d, u_val.n, u_val.d, u_val.n);

                    // diff = |u^2 - kN|
                    const int cmp = ucmp(u2, u2n, sh.kn.d, sh.kn.n);
                    if (cmp == 0) {
                        try_record_direct_factor(sh, u_val.d, u_val.n);
                        continue;
                    }
                    const bool q_neg = cmp < 0;
                    core::limb diff[2u * kMaxLimbs];
                    size_t dn = q_neg ? usub(diff, sh.kn.d, sh.kn.n, u2, u2n) : usub(diff, u2, u2n, sh.kn.d, sh.kn.n);

                    // For Q2(x), divide diff by 4 before exact division by odd a
                    if (ap.is_q2) {
                        for (size_t j = 0; j < dn; ++j) {
                            const uint64_t lo = diff[j] >> 2;
                            const uint64_t hi = (j + 1u < dn) ? (diff[j + 1u] << 62) : 0ull;
                            diff[j] = lo | hi;
                        }
                        while (dn > 0 && diff[dn - 1] == 0) --dn;
                    }

                    // Exact Hensel division: q = diff / a
                    core::limb q[kMaxLimbs];
                    size_t qn = udivexact(q, diff, dn, ap.a.d, ap.a.n);
                    if (qn == 0) continue;

                    uint32_t fac_buf[256];
                    uint16_t fac_cnt = 0;

                    // Strip powers of 2 (fb_idx = 0)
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
                            for (unsigned t = 0; t < tz && fac_cnt < 256u; ++t) fac_buf[fac_cnt++] = 0u;
                        }
                    }

                    // Divide out A-factors (in case q_j | Q(x))
                    for (uint8_t v = 0; v < ap.s; ++v) {
                        const uint32_t idx = ap.fb_idx[v];
                        divide_out_prime(q, qn, fb.prime[idx], fb.pinv32[idx], idx, fac_buf, fac_cnt, 256u);
                    }

                    // Divide out ALL multiplier k-factors (disabled in qmax32 & qmax16_eff)
                    for (uint32_t kf = 0; kf < fb.num_k_facs; ++kf) {
                        const uint32_t idx = fb.k_fac_idx[kf];
                        divide_out_prime(q, qn, fb.prime[idx], fb.pinv32[idx], idx, fac_buf, fac_cnt, 256u);
                    }

                    // Divide out all exact hits collected from large-prime buckets, AVX-512 small & medium Hensel resieves
                    for (uint16_t h = 0; h < hit_cnt[k]; ++h) {
                        const uint32_t idx = hit_fb[k * kMaxHitsPerReport + h];
                        divide_out_prime(q, qn, fb.prime[idx], fb.pinv32[idx], idx, fac_buf, fac_cnt, 256u);
                    }

                    // Classify remaining cofactor q (zero-TD SPRP-2 prime reject + 64-way AVX-512 IFMA 2LP batch)
                    if (qn > 1u) continue;
                    const uint64_t cof = (qn == 0) ? 1ull : q[0];

                    uint64_t rel_lps[max_relation_lps] = {0, 0, 0};
                    if (cof == 1ull) {
                        emit_relation(x, uint16_t(b_idx), q_neg, ap.is_q2 ? 1u : 0u, fac_buf, fac_cnt, rel_lps, 0u);
                    } else if (cof <= sh.cfg.lp1_bound) {
                        const nt::u128 pmax2 = nt::u128(fb.max_prime) * nt::u128(fb.max_prime);
                        if (nt::u128(cof) >= pmax2 && !is_sprp2_u64(cof)) continue;
                        rel_lps[0] = cof;
                        emit_relation(x, uint16_t(b_idx), q_neg, ap.is_q2 ? 1u : 0u, fac_buf, fac_cnt, rel_lps, 1u);
                    } else if (sh.cfg.use_dlp && cof <= sh.cfg.lp2_bound) {
                        // Fast Montgomery SPRP-2 prime reject (~40 ns), then enqueue composite into 64-slot IFMA batch
                        if (is_sprp2_u64(cof)) continue;
                        if (pend_cnt >= kCofactBatchMax || pend_fb_used + fac_cnt > kPendingFbCap) flush_pending();
                        pending_cofact &pc = pend_cof[pend_cnt++];
                        pc.cof = nt::u128(cof);
                        pc.x = x;
                        pc.b_idx = uint16_t(b_idx);
                        pc.fac_off = uint16_t(pend_fb_used);
                        pc.fac_cnt = fac_cnt;
                        pc.q_neg = q_neg ? 1u : 0u;
                        pc.is_q2 = ap.is_q2 ? 1u : 0u;
                        if (fac_cnt) std::memcpy(pend_fb + pend_fb_used, fac_buf, fac_cnt * sizeof(uint32_t));
                        pend_fb_used += fac_cnt;
                    }
                }
            }
            if (prof) cyc_tdiv += machine::cycles() - tt0;
        }
    }

    if (pend_cnt > 0u) {
        const uint64_t tc0 = prof ? machine::cycles() : 0u;
        flush_pending();
        if (prof) cyc_tdiv += machine::cycles() - tc0;
    }
    flush_local();
    if (prof) {
        sh.prof_poly_cycles.fetch_add(cyc_poly, std::memory_order_relaxed);
        sh.prof_med_cycles.fetch_add(cyc_med, std::memory_order_relaxed);
        sh.prof_large_cycles.fetch_add(cyc_large, std::memory_order_relaxed);
        sh.prof_tdiv_cycles.fetch_add(cyc_tdiv, std::memory_order_relaxed);
    }
    sh.total_b_polys.fetch_add(b_count, std::memory_order_relaxed);
}

}  // namespace sbn4::factor::siqs_detail
