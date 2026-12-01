// SPDX-License-Identifier: LGPL-3.0-or-later
// SIQS L1 32 KB segmented block sieving, 32-bit packed large-prime buckets,
// 4 KB block-bitmap zero-division resieve, trial division, and 1LP/2LP cofactorization.
// Zero heap allocation, zero TLS (contract 01).
#include "factor/siqs_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "nt/factor.hpp"
#include <cstring>

namespace sbn4::factor::siqs_detail {

namespace {

inline constexpr uint32_t kMaxReportsPerBlock = 2048u;
inline constexpr uint32_t kResieveMinPrime = 1024u;
inline constexpr uint32_t kMaxHitsPerReport = 96u;
inline constexpr uint32_t kLocalBatchRels = 512u;
inline constexpr uint32_t kLocalBatchFb = 24576u;

[[gnu::always_inline]] inline uint32_t barrett_red64(uint64_t x, uint32_t p, uint64_t m) noexcept {
    const uint64_t q = uint64_t((nt::u128(x) * m) >> 64);
    uint64_t r = x - q * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return uint32_t(r);
}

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
// Uses Barrett remainder test first (fast rejection on non-divisors) and exact udivmod_u64 on hits.
inline void divide_out_prime(core::limb *q, size_t &qn, uint32_t p, uint64_t bm, uint32_t fb_idx, uint32_t *out_fb,
                             uint16_t &out_cnt, uint16_t max_cnt) noexcept {
    while (qn > 0) {
        if (qn == 1) {
            if (q[0] < p) break;
            const uint32_t rem = barrett_red64(q[0], p, bm);
            if (rem != 0u) break;
            q[0] /= p;
            if (out_cnt < max_cnt) out_fb[out_cnt++] = fb_idx;
            if (q[0] == 0) qn = 0;
        } else {
            if (umod_barrett32(q, qn, p, bm) != 0u) break;
            udivmod_u64(q, qn, q, qn, p);
            if (out_cnt < max_cnt) out_fb[out_cnt++] = fb_idx;
        }
    }
}

inline uint32_t hash_lp_bit(uint64_t lp) noexcept {
    uint64_t h = lp * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    return uint32_t((h >> 32) & (siqs_shared::kSeenWords * 64u - 1u));
}

}  // namespace

size_t worker_buf_bytes(const siqs_shared &sh) noexcept {
    const uint32_t fb_n = sh.fb.size;
    const uint32_t ns = sh.fb.num_slices;
    const uint32_t nb = sh.cfg.num_blocks;
    // Conservative bucket entries per (slice, block): sum_{p >= 32K} 2 * 32K / p <= 2 * 32K * ln(2M/32K) / ns ~ 8K..32K
    const uint32_t cap_per_blk = 16384u;
    size_t b = 0;
    b += kBlockSize + 64u;                                                // sieve
    b += size_t(fb_n) * sizeof(uint32_t) * 2u;                            // soln1, soln2
    b += size_t(sh.cfg.med_end + 16u) * sizeof(uint32_t) * 2u;            // run1, run2
    b += size_t(sh.cfg.a_factors) * fb_n * sizeof(uint32_t);              // b_ainv
    b += size_t(fb_n) + 64u;                                              // is_a_fac
    if (ns > 0) {
        b += size_t(ns) * nb * cap_per_blk * sizeof(uint32_t);            // bucket_data
        b += size_t(ns) * nb * sizeof(uint32_t);                          // bucket_len
    }
    b += kMaxReportsPerBlock * sizeof(uint16_t);                          // reports
    b += (kBlockSize / 64u) * sizeof(uint64_t);                           // report_bits
    b += 64u * kMaxHitsPerReport * sizeof(uint32_t);                      // hit_fb
    b += kLocalBatchRels * sizeof(relation_rec);                          // local_rels
    b += kLocalBatchFb * sizeof(uint32_t);                                // local_fb
    b += 4096u;
    return b;
}

void init_worker_buf(const siqs_shared &sh, frame &f, siqs_worker_buf &wb) noexcept {
    const uint32_t fb_n = sh.fb.size;
    const uint32_t ns = sh.fb.num_slices;
    const uint32_t nb = sh.cfg.num_blocks;
    wb.sieve = f.take<uint8_t>(kBlockSize);
    wb.soln1 = f.take<uint32_t>(fb_n);
    wb.soln2 = f.take<uint32_t>(fb_n);
    wb.run1 = f.take<uint32_t>(sh.cfg.med_end + 16u);
    wb.run2 = f.take<uint32_t>(sh.cfg.med_end + 16u);
    wb.b_ainv = f.take<uint32_t>(size_t(sh.cfg.a_factors) * fb_n);
    wb.is_a_fac = f.take<uint8_t>(fb_n);
    wb.bucket_cap_per_blk = 16384u;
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
    const uint8_t thresh = sh.cfg.sieve_thresh;
    const uint32_t b_count = 1u << (ap.s - 1u);

    // First medium prime index eligible for bitmap resieving (prime >= kResieveMinPrime)
    uint32_t resieve_start = spv_end;
    while (resieve_start < med_end && fb.prime[resieve_start] < kResieveMinPrime) ++resieve_start;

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

    // Per-block report hit lists in worker frame (populated by large-prime bucket scan + medium-prime resieve)
    uint32_t *hit_fb = wb.hit_fb;
    uint16_t hit_cnt[64];

    // Maintain current b_i across Gray-code walk
    sint cur_b = ap.B[0];
    if (ap.b0_plus_a) sadd(cur_b, cur_b, ap.a);
    for (uint8_t v = 1; v < ap.s; ++v) sadd(cur_b, cur_b, ap.B[v]);

    uint32_t prev_gray = 0;

    for (uint32_t b_idx = 0; b_idx < b_count; ++b_idx) {
        if (sh.stop_flag.load(std::memory_order_relaxed)) break;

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

            // O(1) branchless root update for every FB prime in [spv_end .. fb_n)
            const uint32_t *delta = wb.b_ainv + size_t(v) * fb_n;
            const uint32_t *primes = fb.prime;
            uint32_t *s1 = wb.soln1;
            uint32_t *s2 = wb.soln2;
            if (flipped_to_neg) {
                // b decreased by 2*B_v => roots increase by +delta (mod p)
                for (uint32_t i = spv_end; i < fb_n; ++i) {
                    const uint32_t p = primes[i];
                    const uint32_t d = delta[i];
                    uint32_t r1 = s1[i] + d;
                    uint32_t r2 = s2[i] + d;
                    s1[i] = r1 >= p ? r1 - p : r1;
                    s2[i] = r2 >= p ? r2 - p : r2;
                }
            } else {
                // b increased by 2*B_v => roots decrease by -delta (mod p)
                for (uint32_t i = spv_end; i < fb_n; ++i) {
                    const uint32_t p = primes[i];
                    const uint32_t d = delta[i];
                    const uint32_t r1 = s1[i];
                    const uint32_t r2 = s2[i];
                    s1[i] = r1 >= d ? r1 - d : r1 + p - d;
                    s2[i] = r2 >= d ? r2 - d : r2 + p - d;
                }
            }
        }

        // 1. Scatter large primes (p >= kBlockSize) into 32-bit packed per-block buckets
        if (num_slices > 0) {
            std::memset(wb.bucket_len, 0, size_t(num_slices) * num_blocks * sizeof(uint32_t));
            const uint32_t cap = wb.bucket_cap_per_blk;
            for (uint32_t sl = 0; sl < num_slices; ++sl) {
                const uint32_t i_lo = fb.slice_start[sl];
                const uint32_t i_hi = fb.slice_start[sl + 1u];
                const uint8_t base_log = fb.slice_log_base[sl];
                uint32_t *slen = wb.bucket_len + size_t(sl) * num_blocks;
                uint32_t *sdata = wb.bucket_data + size_t(sl) * num_blocks * cap;

                for (uint32_t i = i_lo; i < i_hi; ++i) {
                    if (wb.is_a_fac[i] || fb.sqrt_kn[i] == 0u) continue;
                    const uint32_t p = fb.prime[i];
                    const uint32_t lhi = uint32_t(fb.logp[i] - base_log);
                    const uint32_t idx_in = i - i_lo;
                    uint32_t pos = wb.soln1[i];
                    while (pos < total_len) {
                        const uint32_t blk = pos >> kBlockShift;
                        const uint32_t cnt = slen[blk];
                        if (cnt < cap) {
                            sdata[size_t(blk) * cap + cnt] = pack_bucket(pos, lhi, idx_in);
                            slen[blk] = cnt + 1u;
                        }
                        pos += p;
                    }
                    pos = wb.soln2[i];
                    while (pos < total_len) {
                        const uint32_t blk = pos >> kBlockShift;
                        const uint32_t cnt = slen[blk];
                        if (cnt < cap) {
                            sdata[size_t(blk) * cap + cnt] = pack_bucket(pos, lhi, idx_in);
                            slen[blk] = cnt + 1u;
                        }
                        pos += p;
                    }
                }
            }
        }

        // 2. Initialize running offsets for medium primes [spv_end .. med_end)
        if (med_end > spv_end) {
            std::memcpy(wb.run1 + spv_end, wb.soln1 + spv_end, (med_end - spv_end) * sizeof(uint32_t));
            std::memcpy(wb.run2 + spv_end, wb.soln2 + spv_end, (med_end - spv_end) * sizeof(uint32_t));
        }

        // 3. Process each 32 KB L1 block
        for (uint32_t blk = 0; blk < num_blocks; ++blk) {
            uint8_t *sieve = wb.sieve;
            std::memset(sieve, 0, kBlockSize);

            // 3a. Medium primes sieve directly into L1 32 KB block
            for (uint32_t i = spv_end; i < med_end; ++i) {
                if (wb.is_a_fac[i] || fb.sqrt_kn[i] == 0u) continue;
                const uint32_t p = fb.prime[i];
                const uint8_t lp = fb.logp[i];
                uint32_t r1 = wb.run1[i];
                uint32_t r2 = wb.run2[i];
                while (r1 < kBlockSize) {
                    sieve[r1] += lp;
                    r1 += p;
                }
                while (r2 < kBlockSize) {
                    sieve[r2] += lp;
                    r2 += p;
                }
                wb.run1[i] = r1 - kBlockSize;
                wb.run2[i] = r2 - kBlockSize;
            }

            // 3b. Large primes: sequential stream from block's buckets into L1
            if (num_slices > 0) {
                const uint32_t cap = wb.bucket_cap_per_blk;
                for (uint32_t sl = 0; sl < num_slices; ++sl) {
                    const uint32_t len = wb.bucket_len[size_t(sl) * num_blocks + blk];
                    const uint32_t *bptr = wb.bucket_data + (size_t(sl) * num_blocks + blk) * cap;
                    const uint8_t base_log = fb.slice_log_base[sl];
                    for (uint32_t k = 0; k < len; ++k) {
                        const uint32_t e = bptr[k];
                        sieve[bucket_off(e)] += uint8_t(base_log + bucket_log_hi(e));
                    }
                }
            }

            // 3c. Threshold scan over 32 KB block
            uint32_t nrep = 0;
            for (uint32_t off = 0; off < kBlockSize; ++off) {
                if (sieve[off] >= thresh) {
                    if (nrep < kMaxReportsPerBlock) wb.reports[nrep++] = uint16_t(off);
                }
            }
            if (nrep == 0) continue;

            // Process survivors in chunks of up to 64 (typically all fit in 1 chunk!)
            const uint32_t blk_base = blk * kBlockSize;
            for (uint32_t r0 = 0; r0 < nrep; r0 += 64u) {
                const uint32_t chunk = (nrep - r0 < 64u) ? (nrep - r0) : 64u;
                const uint16_t *reps = wb.reports + r0;
                uint64_t *rbits = wb.report_bits;

                for (uint32_t k = 0; k < chunk; ++k) {
                    hit_cnt[k] = 0;
                    const uint32_t off = reps[k];
                    rbits[off >> 6] |= 1ull << (off & 63u);
                }

                auto record_hit = [&](uint32_t off, uint32_t fb_idx) noexcept {
                    const uint16_t *it = algo::lower_bound(reps, reps + chunk, uint16_t(off));
                    if (it != reps + chunk && *it == uint16_t(off)) {
                        const uint32_t k = uint32_t(it - reps);
                        if (hit_cnt[k] < kMaxHitsPerReport) hit_fb[k * kMaxHitsPerReport + hit_cnt[k]++] = fb_idx;
                    }
                };

                // Zero-division large-prime resieve: re-scan block's buckets against 4 KB report_bits
                if (num_slices > 0) {
                    const uint32_t cap = wb.bucket_cap_per_blk;
                    for (uint32_t sl = 0; sl < num_slices; ++sl) {
                        const uint32_t len = wb.bucket_len[size_t(sl) * num_blocks + blk];
                        const uint32_t *bptr = wb.bucket_data + (size_t(sl) * num_blocks + blk) * cap;
                        const uint32_t s_base = fb.slice_start[sl];
                        for (uint32_t k = 0; k < len; ++k) {
                            const uint32_t e = bptr[k];
                            const uint32_t off = bucket_off(e);
                            if (rbits[off >> 6] & (1ull << (off & 63u))) record_hit(off, s_base + bucket_idx(e));
                        }
                    }
                }

                // Zero-division medium-prime resieve (p in [kResieveMinPrime, kBlockSize))
                for (uint32_t i = resieve_start; i < med_end; ++i) {
                    if (wb.is_a_fac[i] || fb.sqrt_kn[i] == 0u) continue;
                    const int32_t p = int32_t(fb.prime[i]);
                    int32_t pos = int32_t(wb.run1[i]) + int32_t(kBlockSize) - p;
                    while (pos >= 0) {
                        if (rbits[uint32_t(pos) >> 6] & (1ull << (uint32_t(pos) & 63u)))
                            record_hit(uint32_t(pos), i);
                        pos -= p;
                    }
                    pos = int32_t(wb.run2[i]) + int32_t(kBlockSize) - p;
                    while (pos >= 0) {
                        if (rbits[uint32_t(pos) >> 6] & (1ull << (uint32_t(pos) & 63u)))
                            record_hit(uint32_t(pos), i);
                        pos -= p;
                    }
                }

                // Clear the `chunk` bits in report_bits
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t off = reps[k];
                    rbits[off >> 6] &= ~(1ull << (off & 63u));
                }

                // 3d. Evaluate Q(x) and complete exact trial division & 1LP/2LP cofactorization for each survivor
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t u_pos = blk_base + reps[k];
                    const int32_t x = int32_t(u_pos) - int32_t(M);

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

                    // Divide out skipped small primes [1 .. spv_end) directly
                    for (uint32_t i = 1u; i < spv_end; ++i) {
                        divide_out_prime(q, qn, fb.prime[i], fb.barrett_m[i], i, fac_buf, fac_cnt, 256u);
                    }

                    // Divide out A-factors (in case q_j | Q(x))
                    for (uint8_t v = 0; v < ap.s; ++v) {
                        const uint32_t idx = ap.fb_idx[v];
                        divide_out_prime(q, qn, fb.prime[idx], fb.barrett_m[idx], idx, fac_buf, fac_cnt, 256u);
                    }

                    // Divide out small-medium primes [spv_end .. resieve_start) using root-match test
                    for (uint32_t i = spv_end; i < resieve_start; ++i) {
                        if (wb.is_a_fac[i]) continue;
                        const uint32_t p = fb.prime[i];
                        const uint64_t bm = fb.barrett_m[i];
                        if (fb.sqrt_kn[i] == 0u) {
                            divide_out_prime(q, qn, p, bm, i, fac_buf, fac_cnt, 256u);
                        } else {
                            const uint32_t rem = barrett_red64(u_pos, p, bm);
                            if (rem == wb.soln1[i] || rem == wb.soln2[i]) {
                                divide_out_prime(q, qn, p, bm, i, fac_buf, fac_cnt, 256u);
                            }
                        }
                    }

                    // Divide out all hits collected from medium resieve & large-prime buckets
                    for (uint16_t h = 0; h < hit_cnt[k]; ++h) {
                        const uint32_t idx = hit_fb[k * kMaxHitsPerReport + h];
                        divide_out_prime(q, qn, fb.prime[idx], fb.barrett_m[idx], idx, fac_buf, fac_cnt, 256u);
                    }

                    // Classify remaining cofactor q
                    if (qn > 1u) continue;
                    const uint64_t cof = (qn == 0) ? 1ull : q[0];

                    uint64_t rel_lps[max_relation_lps] = {0, 0, 0};
                    uint8_t rel_nlp = 0;

                    if (cof == 1ull) {
                        // Full smooth relation!
                        rel_nlp = 0;
                        ++loc_full;
                        ++loc_est_cyc;
                    } else if (cof <= sh.cfg.lp1_bound) {
                        // Single large prime (guaranteed prime if cof < pmax^2)
                        const uint64_t pmax2 = uint64_t(fb.max_prime) * uint64_t(fb.max_prime);
                        if (cof >= pmax2 && !nt::is_prime(cof)) continue;
                        rel_lps[0] = cof;
                        rel_nlp = 1;
                        ++loc_lp1;
                        const uint32_t bpos = hash_lp_bit(cof);
                        const uint64_t bmask = 1ull << (bpos & 63u);
                        uint64_t prev = sh.lp_seen[bpos >> 6].fetch_or(bmask, std::memory_order_relaxed);
                        if (prev & bmask) ++loc_est_cyc;
                    } else if (sh.cfg.use_dlp && cof <= sh.cfg.lp2_bound) {
                        // Double large prime candidate: reject primes quickly, split composite via nt::factor_word
                        if (nt::is_prime(cof)) continue;
                        nt::word_factor wf[nt::word_factor_max];
                        const unsigned nwf = nt::factor_word(nt::u128(cof), wf);
                        uint8_t nl = 0;
                        bool good = true;
                        for (unsigned f = 0; f < nwf; ++f) {
                            const uint64_t fp = uint64_t(wf[f].p);
                            if (fp > sh.cfg.lp1_bound) {
                                good = false;
                                break;
                            }
                            if (fp <= fb.max_prime) {
                                // Rare case: prime dividing multiplier k or missed FB prime
                                const uint32_t *it = algo::lower_bound(fb.prime, fb.prime + fb_n, uint32_t(fp));
                                if (it != fb.prime + fb_n && *it == uint32_t(fp)) {
                                    const uint32_t fidx = uint32_t(it - fb.prime);
                                    for (uint32_t e = 0; e < wf[f].e && fac_cnt < 256u; ++e) fac_buf[fac_cnt++] = fidx;
                                    continue;
                                }
                                good = false;
                                break;
                            }
                            for (uint32_t e = 0; e < wf[f].e; ++e) {
                                if (nl >= max_relation_lps) {
                                    good = false;
                                    break;
                                }
                                rel_lps[nl++] = fp;
                            }
                            if (!good) break;
                        }
                        if (!good) continue;
                        rel_nlp = nl;
                        if (nl == 0) {
                            ++loc_full;
                            ++loc_est_cyc;
                        } else if (nl == 1) {
                            ++loc_lp1;
                            const uint32_t bpos = hash_lp_bit(rel_lps[0]);
                            const uint64_t bmask = 1ull << (bpos & 63u);
                            uint64_t prev = sh.lp_seen[bpos >> 6].fetch_or(bmask, std::memory_order_relaxed);
                            if (prev & bmask) ++loc_est_cyc;
                        } else {
                            ++loc_lp2;
                            // Probe both LPs in seen table for rough online cycle estimate
                            const uint32_t b0 = hash_lp_bit(rel_lps[0]);
                            const uint32_t b1 = hash_lp_bit(rel_lps[1]);
                            uint64_t p0 = sh.lp_seen[b0 >> 6].fetch_or(1ull << (b0 & 63u), std::memory_order_relaxed);
                            uint64_t p1 = sh.lp_seen[b1 >> 6].fetch_or(1ull << (b1 & 63u), std::memory_order_relaxed);
                            if ((p0 & (1ull << (b0 & 63u))) && (p1 & (1ull << (b1 & 63u))) && (loc_lp2 & 1u))
                                ++loc_est_cyc;
                        }
                    } else {
                        continue;
                    }

                    // Flush local batch if full
                    if (loc_r >= kLocalBatchRels || loc_f + fac_cnt > kLocalBatchFb) flush_local();

                    relation_rec &rec = local_rels[loc_r++];
                    for (unsigned j = 0; j < max_relation_lps; ++j) rec.lp[j] = rel_lps[j];
                    rec.fb_offset = loc_f;
                    rec.a_poly_id = a_id;
                    rec.x = x;
                    rec.b_idx = uint16_t(b_idx);
                    rec.fb_count = fac_cnt;
                    rec.num_lp = rel_nlp;
                    rec.neg = q_neg ? 1u : 0u;
                    rec.flags = ap.is_q2 ? 1u : 0u;
                    if (fac_cnt) std::memcpy(local_fb + loc_f, fac_buf, fac_cnt * sizeof(uint32_t));
                    loc_f += fac_cnt;
                }
            }
        }
    }

    flush_local();
    sh.total_b_polys.fetch_add(b_count, std::memory_order_relaxed);
}

}  // namespace sbn4::factor::siqs_detail
