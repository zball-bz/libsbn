// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS 2D special-q Franke-Kleinjung sliced-bucket lattice siever (M2 SoTA):
//   - AVX-512 BW/VL 64B/cycle survivor scan, projective row-add, & tiny-prime pattern presieve
//   - Small-prime power sieving (p^k < W for p <= 29) on both sides
//   - Zero-division resieve on surv_slot_map for all small primes (61 < p < W)
//   - Batched 8/16-lane AVX-512 IFMA Edwards ECM (`cofact_batch`)
//   - Optional Bernstein (2004) product/remainder-tree batch smoothness pre-filter
// Zero heap allocation, zero TLS (contract 01).
#include "factor/gnfs/sieve.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "factor/cofact.hpp"
#include "factor/gnfs/batch_smooth.hpp"
#include "factor/gnfs/sieve_simd.hpp"
#include "nt/word.hpp"
#include <atomic>
#include <cmath>
#include <cstring>

namespace sbn4::factor::gnfs {

namespace {

inline constexpr uint32_t kMaxSlices = 256u;
inline constexpr uint32_t kMaxSurvPerReg = 4096u;
inline constexpr uint32_t kMaxSurvFactors = 48u;
inline constexpr uint32_t kCofBufDefault = 64u;
inline constexpr uint32_t kCofBufBatch = 256u;
inline constexpr uint32_t kBatchSmoothPrimeCap = 1u << 20;  // 1M (~190 KB prime product)

static constexpr uint32_t kTinyPrimes[18] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};
// Product of odd tiny primes 3..53 = 307444891294245705 < 2^59 (single pre-check filters 90% of non-divisors!)
inline constexpr uint64_t kTinyProdA = 307444891294245705ull;  // 3 * 5 * 7 * ... * 53
inline constexpr uint64_t kTinyProdB = 59ull * 61ull;          // 3599

// Fast unsigned 32-bit modular inverse via 2x-unrolled alternating Euclidean algorithm (inlined for bucket scatter).
[[gnu::always_inline]] inline uint32_t invmod32_inline(uint32_t a, uint32_t m) noexcept {
    if (a <= 1u) return a;
    uint32_t r0 = m, r1 = a;
    uint32_t t0 = 0u, t1 = 1u;
    while (r1 > 1u) {
        uint32_t q = r0 / r1;
        r0 -= q * r1;
        t0 += q * t1;
        if (r0 <= 1u) return r0 == 1u ? (m - t0) : 0u;
        q = r1 / r0;
        r1 -= q * r0;
        t1 += q * t0;
    }
    return r1 == 1u ? t1 : 0u;
}

[[gnu::always_inline]] inline uint32_t smod32_inline(int64_t x, uint32_t p) noexcept {
    if (x >= 0 && x <= int64_t(UINT32_MAX)) return uint32_t(x) % p;
    if (x < 0 && x >= -int64_t(UINT32_MAX)) {
        const uint32_t r = uint32_t(-x) % p;
        return r ? (p - r) : 0u;
    }
    return uint32_t(nt::smod(x, p));
}

struct slice_meta {
    uint32_t beg[kMaxSlices];
    uint32_t end[kMaxSlices];
    uint8_t logp[kMaxSlices];
    uint32_t count = 0;
};

// Partition `fb[small_end .. fb_count)` into slices of <= 65536 entries with uniform `logp`.
void build_slices(const fb_entry *entries, uint32_t small_end, uint32_t fb_count, slice_meta &out) noexcept {
    out.count = 0;
    uint32_t i = small_end;
    while (i < fb_count && out.count < kMaxSlices) {
        const uint8_t lp = entries[i].logp;
        uint32_t j = i + 1u;
        while (j < fb_count && entries[j].logp == lp && (j - i) < 65536u) ++j;
        out.beg[out.count] = i;
        out.end[out.count] = j;
        out.logp[out.count] = lp;
        ++out.count;
        i = j;
    }
}

struct small_qlat_entry {
    uint32_t p;       // prime p < W, or prime power p^k < W (with fb_idx == UINT32_MAX)
    uint32_t rp;      // R_p in [0, p), or p if projective in (i, j)
    uint32_t fb_idx;  // index in fb.rat/fb.alg, or UINT32_MAX for prime-power entry
    uint8_t logp;
    uint8_t pad[3];
};

// Pending survivor queued for batched cofactorization on rational or algebraic side.
struct pending_surv {
    int64_t a;
    uint64_t b;
    nt::u128 cof;
    uint64_t cols[160];
    uint32_t alg_p[kMaxSurvFactors];
    uint16_t n_cols;
    uint8_t n_alg_p;
    uint8_t nlp0;
    uint8_t flags;
};

// Zero-division exact Hensel stripping of prime `p` from positive `sbig`:
// Computes q = x * p^-1 (mod 2^(64*n)); exact iff final borrow == 0 (zero hardware divisions!).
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

// Fast modular reduction of positive `sbig` modulo 64-bit `m` (used for 1-shot tiny-prime super-modulus check).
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

uint32_t compute_bkt_cap(uint32_t lim, uint32_t W, uint32_t B_reg) noexcept {
    if (lim <= W) return 64u;
    const double ratio = std::log(std::log(double(lim)) / std::log(double(W > 4u ? W : 4u)));
    const double expected = double(B_reg) * (ratio > 0.05 ? ratio : 0.05);
    uint32_t cap = uint32_t(expected * 1.45 + 320.0);
    if (cap < 768u) cap = 768u;
    cap = (cap + 63u) & ~63u;
    return cap;
}

struct special_q_item {
    uint64_t q;
    uint64_t rq;
};

struct worker_mem {
    uint32_t *bkt0;
    uint32_t *bkt1;
    uint32_t **bkt_ptr;
    uint32_t **bkt_end;
    uint32_t *slice0_end;
    uint32_t *slice1_end;
    small_qlat_entry *small0;
    small_qlat_entry *small1;
    uint8_t *rat_acc;
    uint8_t *alg_acc;
    uint8_t *rat_thresh;
    uint8_t *alg_thresh;
    uint16_t *surv_offs;
    uint64_t *surv_bm;  // [B_reg / 64] = 4 KB L1-resident survivor bitmap!
    uint16_t *surv_slot_map;
    uint32_t *surv_rat_p;  // [kMaxSurvPerReg * kMaxSurvFactors]: recovered rat primes > 61
    uint8_t *surv_rat_cnt;
    uint32_t *surv_alg_p;  // [kMaxSurvPerReg * kMaxSurvFactors]: recovered alg primes > 61
    uint8_t *surv_alg_cnt;
    pending_surv *rat_buf;  // [cof_buf_cap]
    pending_surv *alg_buf;  // [cof_buf_cap]
    uint32_t cof_buf_cap;
    frame bs_scratch;  // non-empty only when use_batch_smooth is enabled
};

size_t one_worker_bytes(const gnfs_fb &fb, uint32_t W, uint32_t J, bool use_bs, size_t bs_ext_bytes, uint32_t &B_reg_out,
                        uint32_t &num_regs_out, uint32_t &bkt0_cap_out, uint32_t &bkt1_cap_out) noexcept {
    const uint64_t N_pts = uint64_t(W) * uint64_t(J);
    const uint32_t B_reg = N_pts >= 32768ull ? 32768u : uint32_t(N_pts);
    const uint32_t num_regs = uint32_t(N_pts / B_reg);
    const uint32_t bkt0_cap = compute_bkt_cap(fb.lim0, W, B_reg);
    const uint32_t bkt1_cap = compute_bkt_cap(fb.lim1, W, B_reg);
    B_reg_out = B_reg;
    num_regs_out = num_regs;
    bkt0_cap_out = bkt0_cap;
    bkt1_cap_out = bkt1_cap;

    const uint32_t cof_cap = use_bs ? kCofBufBatch : kCofBufDefault;
    size_t bytes = 0;
    bytes += size_t(num_regs) * size_t(bkt0_cap) * sizeof(uint32_t) + 64u;
    bytes += size_t(num_regs) * size_t(bkt1_cap) * sizeof(uint32_t) + 64u;
    bytes += size_t(num_regs) * sizeof(uint32_t *) * 2u + 128u;
    bytes += size_t(num_regs) * size_t(kMaxSlices) * sizeof(uint32_t) * 2u + 128u;
    bytes += size_t(fb.rat_small_end + 192u) * sizeof(small_qlat_entry) + 64u;
    bytes += size_t(fb.alg_small_end + 320u) * sizeof(small_qlat_entry) + 64u;
    bytes += size_t(B_reg) * 4u + 256u;
    bytes += size_t(kMaxSurvPerReg) * sizeof(uint16_t) + 64u;
    bytes += size_t(B_reg / 64u + 1u) * sizeof(uint64_t) + 64u;
    bytes += size_t(B_reg) * sizeof(uint16_t) + 64u;
    bytes += size_t(kMaxSurvPerReg) * kMaxSurvFactors * sizeof(uint32_t) * 2u + 128u;
    bytes += size_t(kMaxSurvPerReg) * 2u + 128u;
    bytes += size_t(cof_cap) * sizeof(pending_surv) * 2u + 256u;
    if (use_bs) bytes += bs_ext_bytes + 4096u;
    return bytes + 8192u;
}

worker_mem alloc_worker_mem(frame &f, const gnfs_fb &fb, uint32_t B_reg, uint32_t num_regs, uint32_t bkt0_cap,
                            uint32_t bkt1_cap, uint32_t ns0, uint32_t ns1, bool use_bs, size_t bs_ext_bytes) noexcept {
    worker_mem m{};
    m.cof_buf_cap = use_bs ? kCofBufBatch : kCofBufDefault;
    m.bkt0 = f.take<uint32_t>(size_t(num_regs) * size_t(bkt0_cap));
    m.bkt1 = f.take<uint32_t>(size_t(num_regs) * size_t(bkt1_cap));
    m.bkt_ptr = f.take<uint32_t *>(num_regs);
    m.bkt_end = f.take<uint32_t *>(num_regs);
    m.slice0_end = f.take<uint32_t>(size_t(num_regs) * size_t(ns0 > 0 ? ns0 : 1u));
    m.slice1_end = f.take<uint32_t>(size_t(num_regs) * size_t(ns1 > 0 ? ns1 : 1u));
    m.small0 = f.take<small_qlat_entry>(fb.rat_small_end + 192u);
    m.small1 = f.take<small_qlat_entry>(fb.alg_small_end + 320u);
    m.rat_acc = f.take<uint8_t>(B_reg);
    m.alg_acc = f.take<uint8_t>(B_reg);
    m.rat_thresh = f.take<uint8_t>(B_reg);
    m.alg_thresh = f.take<uint8_t>(B_reg);
    m.surv_offs = f.take<uint16_t>(kMaxSurvPerReg);
    m.surv_bm = f.take<uint64_t>(B_reg / 64u + 1u);
    m.surv_slot_map = f.take<uint16_t>(B_reg);
    m.surv_rat_p = f.take<uint32_t>(size_t(kMaxSurvPerReg) * kMaxSurvFactors);
    m.surv_rat_cnt = f.take<uint8_t>(kMaxSurvPerReg);
    m.surv_alg_p = f.take<uint32_t>(size_t(kMaxSurvPerReg) * kMaxSurvFactors);
    m.surv_alg_cnt = f.take<uint8_t>(kMaxSurvPerReg);
    m.rat_buf = f.take<pending_surv>(m.cof_buf_cap);
    m.alg_buf = f.take<pending_surv>(m.cof_buf_cap);
    if (use_bs && bs_ext_bytes > 0) m.bs_scratch = f.sub(bs_ext_bytes);
    return m;
}

// Scatter large primes (p >= W) on one side into per-region sliced buckets using pointer-stream writes
// and last_p-cached inline qlattice projection + Franke-Kleinjung plattice!
void scatter_side_buckets(const qlattice &L, const fb_entry *fb_arr, const slice_meta &slices, uint32_t W, uint32_t J,
                          uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap, uint32_t *bkt, uint32_t **bkt_ptr,
                          uint32_t **bkt_end, uint32_t *slice_end, uint64_t &overflows) noexcept {
    for (uint32_t reg = 0; reg < num_regs; ++reg) {
        uint32_t *base = bkt + size_t(reg) * bkt_cap;
        bkt_ptr[reg] = base;
        bkt_end[reg] = base + bkt_cap;
    }
    if (slices.count == 0) return;

    const uint64_t N_pts = uint64_t(W) * uint64_t(J);
    const uint32_t w_mask = W - 1u;
    const uint32_t w_shift = uint32_t(__builtin_ctz(W));
    const uint32_t reg_mask = B_reg - 1u;
    const uint32_t reg_shift = uint32_t(__builtin_ctz(B_reg));
    const uint64_t k_start = uint64_t(W >> 1);

    uint32_t last_p = 0u;
    uint32_t a0m = 0u, b0m = 0u, a1m = 0u, b1m = 0u;

    for (uint32_t s = 0; s < slices.count; ++s) {
        const uint32_t sbeg = slices.beg[s];
        const uint32_t send = slices.end[s];
        for (uint32_t idx = sbeg; idx < send; ++idx) {
            const uint32_t p = fb_arr[idx].p;
            const uint32_t r = fb_arr[idx].r;
            if (uint64_t(p) == L.q && uint64_t(r) == L.rq) continue;

            // Cache (a0, b0, a1, b1) mod p across multi-root algebraic primes!
            if (p != last_p) {
                last_p = p;
                a0m = smod32_inline(L.a0, p);
                b0m = smod32_inline(L.b0, p);
                a1m = smod32_inline(L.a1, p);
                b1m = smod32_inline(L.b1, p);
            }

            uint32_t u0 = 0u, u1 = 0u;
            if (r < p) {
                const uint32_t b0r = uint32_t((uint64_t(b0m) * r) % p);
                const uint32_t b1r = uint32_t((uint64_t(b1m) * r) % p);
                u0 = a0m >= b0r ? (a0m - b0r) : (a0m + p - b0r);
                u1 = a1m >= b1r ? (a1m - b1r) : (a1m + p - b1r);
            } else {
                u0 = b0m;
                u1 = b1m;
            }
            if (u0 == 0u) continue;  // projective or special-q
            const uint32_t hi_tag = uint32_t(idx - sbeg) << 16u;
            if (u1 == 0u) {
                const uint64_t k = uint64_t(W) + k_start;
                if (k < N_pts) {
                    const uint32_t reg = uint32_t(k >> reg_shift);
                    uint32_t *ptr = bkt_ptr[reg];
                    if (__builtin_expect(ptr < bkt_end[reg], 1)) {
                        *ptr = hi_tag | uint32_t(k & reg_mask);
                        bkt_ptr[reg] = ptr + 1;
                    } else {
                        ++overflows;
                    }
                }
                continue;
            }

            const uint32_t u0_inv = invmod32_inline(u0, p);
            const uint32_t t = uint32_t((uint64_t(u1) * u0_inv) % p);
            const uint32_t rp = t ? (p - t) : 0u;
            if (rp == 0u) continue;

            plattice_step st{};
            plattice_reduce(p, rp, W, st);
            uint64_t k = k_start;
            for (;;) {
                const uint32_t x = uint32_t(k) & w_mask;
                k += (x >= st.a0) ? st.inc0 : ((x < st.w_minus_a1) ? st.inc1 : st.inc2);
                if (k >= N_pts) break;
                if (((uint32_t(k) | uint32_t(k >> w_shift)) & 1u) == 0u) continue;
                const uint32_t reg = uint32_t(k >> reg_shift);
                uint32_t *ptr = bkt_ptr[reg];
                if (__builtin_expect(ptr < bkt_end[reg], 1)) {
                    *ptr = hi_tag | uint32_t(k & reg_mask);
                    bkt_ptr[reg] = ptr + 1;
                } else {
                    ++overflows;
                }
            }
        }
        for (uint32_t reg = 0; reg < num_regs; ++reg) {
            const uint32_t *base = bkt + size_t(reg) * bkt_cap;
            slice_end[size_t(reg) * slices.count + s] = uint32_t(bkt_ptr[reg] - base);
        }
    }
}

// Line-sieve small primes + prime powers (p < W) over `rows_in_reg` rows into `acc[0..B_reg)` using AVX-512 presieve!
void sieve_small_primes_region(const small_qlat_entry *small, uint32_t n_small, uint32_t W, uint32_t j_beg,
                               uint32_t rows_in_reg, uint8_t *acc) noexcept {
    const uint32_t i_half = W >> 1;
    uint8_t pat[128];

    for (uint32_t idx = 0; idx < n_small; ++idx) {
        const uint32_t p = small[idx].p;
        const uint32_t rp = small[idx].rp;
        const uint8_t lp = small[idx].logp;
        if (rp == p) {
            uint32_t r0 = (j_beg % p == 0) ? 0u : (p - (j_beg % p));
            for (uint32_t r = r0; r < rows_in_reg; r += p) {
                if (j_beg + r == 0) continue;
                gnfs_add_const_row_avx512(acc + size_t(r) * W, W, lp);
            }
            continue;
        }
        uint32_t cur_x = uint32_t((uint64_t(j_beg) * uint64_t(rp) + uint64_t(i_half)) % p);
        if (p <= 23u) {
            std::memset(pat, 0, p + 64u);
            for (uint32_t k = 0; k < p + 64u; k += p) pat[k] = lp;
            for (uint32_t r = 0; r < rows_in_reg; ++r) {
                gnfs_add_pattern_row_avx512(acc + size_t(r) * W, W, pat, p, cur_x);
                cur_x += rp;
                if (cur_x >= p) cur_x -= p;
            }
        } else {
            const uint32_t p2 = p + p, p3 = p2 + p, p4 = p2 + p2;
            for (uint32_t r = 0; r < rows_in_reg; ++r) {
                uint8_t *row = acc + size_t(r) * W;
                uint32_t x = cur_x;
                while (x + p3 < W) {
                    row[x] = uint8_t(row[x] + lp);
                    row[x + p] = uint8_t(row[x + p] + lp);
                    row[x + p2] = uint8_t(row[x + p2] + lp);
                    row[x + p3] = uint8_t(row[x + p3] + lp);
                    x += p4;
                }
                for (; x < W; x += p) row[x] = uint8_t(row[x] + lp);
                cur_x += rp;
                if (cur_x >= p) cur_x -= p;
            }
        }
    }
}

void drain_region_buckets(const slice_meta &slices, const uint32_t *bkt_reg, const uint32_t *slice_end_reg,
                          uint8_t *acc) noexcept {
    uint32_t pos = 0;
    for (uint32_t s = 0; s < slices.count; ++s) {
        const uint32_t end = slice_end_reg[s];
        const uint8_t lp = slices.logp[s];
        for (; pos + 4u <= end; pos += 4u) {
            const uint32_t o0 = bkt_reg[pos] & 0xFFFFu;
            const uint32_t o1 = bkt_reg[pos + 1u] & 0xFFFFu;
            const uint32_t o2 = bkt_reg[pos + 2u] & 0xFFFFu;
            const uint32_t o3 = bkt_reg[pos + 3u] & 0xFFFFu;
            acc[o0] = uint8_t(acc[o0] + lp);
            acc[o1] = uint8_t(acc[o1] + lp);
            acc[o2] = uint8_t(acc[o2] + lp);
            acc[o3] = uint8_t(acc[o3] + lp);
        }
        for (; pos < end; ++pos) {
            const uint32_t off = bkt_reg[pos] & 0xFFFFu;
            acc[off] = uint8_t(acc[off] + lp);
        }
    }
}

// Recover exact large FB primes (`p >= W`) using 4 KB L1-resident bitmap `surv_bm` (zero L1 misses!).
void recover_bucket_factors(const fb_entry *fb_arr, const slice_meta &slices, const uint32_t *bkt_reg,
                            const uint32_t *slice_end_reg, const uint64_t *surv_bm, const uint16_t *surv_slot_map,
                            uint32_t *surv_p, uint8_t *surv_cnt) noexcept {
    uint32_t pos = 0;
    for (uint32_t s = 0; s < slices.count; ++s) {
        const uint32_t sbeg = slices.beg[s];
        const uint32_t end = slice_end_reg[s];
        for (; pos < end; ++pos) {
            const uint32_t e = bkt_reg[pos];
            const uint32_t off = e & 0xFFFFu;
            if (__builtin_expect((surv_bm[off >> 6] >> (off & 63u)) & 1ull, 0)) {
                const uint16_t slot = surv_slot_map[off];
                const uint8_t cnt = surv_cnt[slot];
                if (cnt < kMaxSurvFactors) {
                    surv_p[size_t(slot) * kMaxSurvFactors + cnt] = fb_arr[sbeg + (e >> 16u)].p;
                    surv_cnt[slot] = uint8_t(cnt + 1u);
                }
            }
        }
    }
}

// Zero-division resieve on 4 KB L1-resident `surv_bm` for all small FB primes (`61 < p < W`)!
void recover_small_factors(const small_qlat_entry *small, uint32_t n_small, uint32_t W, uint32_t j_beg,
                           uint32_t rows_in_reg, const uint64_t *surv_bm, const uint16_t *surv_slot_map,
                           uint32_t *surv_p, uint8_t *surv_cnt) noexcept {
    const uint32_t i_half = W >> 1;
    const uint32_t w_words = W >> 6;
    for (uint32_t idx = 0; idx < n_small; ++idx) {
        if (small[idx].fb_idx == UINT32_MAX) continue;
        const uint32_t p = small[idx].p;
        if (p <= 61u) continue;
        const uint32_t rp = small[idx].rp;
        if (rp == p) {
            uint32_t r0 = (j_beg % p == 0) ? 0u : (p - (j_beg % p));
            for (uint32_t r = r0; r < rows_in_reg; r += p) {
                if (j_beg + r == 0) continue;
                const uint32_t row_off = r * W;
                const uint64_t *bm_row = surv_bm + size_t(r) * w_words;
                for (uint32_t w = 0; w < w_words; ++w) {
                    uint64_t m = bm_row[w];
                    while (m) {
                        const uint32_t bit = uint32_t(__builtin_ctzll(m));
                        const uint16_t slot = surv_slot_map[row_off + (w << 6) + bit];
                        const uint8_t cnt = surv_cnt[slot];
                        if (cnt < kMaxSurvFactors) {
                            surv_p[size_t(slot) * kMaxSurvFactors + cnt] = p;
                            surv_cnt[slot] = uint8_t(cnt + 1u);
                        }
                        m &= m - 1ull;
                    }
                }
            }
            continue;
        }
        uint32_t cur_x = uint32_t((uint64_t(j_beg) * uint64_t(rp) + uint64_t(i_half)) % p);
        for (uint32_t r = 0; r < rows_in_reg; ++r) {
            const uint32_t row_off = r * W;
            const uint64_t *bm_row = surv_bm + size_t(r) * w_words;
            for (uint32_t x = cur_x; x < W; x += p) {
                if (__builtin_expect((bm_row[x >> 6] >> (x & 63u)) & 1ull, 0)) {
                    const uint16_t slot = surv_slot_map[row_off + x];
                    const uint8_t cnt = surv_cnt[slot];
                    if (cnt < kMaxSurvFactors) {
                        surv_p[size_t(slot) * kMaxSurvFactors + cnt] = p;
                        surv_cnt[slot] = uint8_t(cnt + 1u);
                    }
                }
            }
            cur_x += rp;
            if (cur_x >= p) cur_x -= p;
        }
    }
}

// Append exact small-prime power entries (p^2, p^3, ... < W for p <= 29) into small0 / small1.
void append_prime_powers(const gnfs_poly &P, const gnfs_fb &fb, const qlattice &L, uint32_t W,
                         small_qlat_entry *small0, uint32_t &n_small0, uint32_t cap0, small_qlat_entry *small1,
                         uint32_t &n_small1, uint32_t cap1) noexcept {
    // 1. Rational side prime powers: G(L(i, j)) = A*i + B*j == 0 (mod p^k)
    for (uint32_t idx = 0; idx < fb.rat_small_end; ++idx) {
        const uint32_t p = fb.rat[idx].p;
        if (p > 29u) break;
        const uint8_t lp = fb.rat[idx].logp;
        for (uint64_t pk = uint64_t(p) * p; pk < W && n_small0 < cap0; pk *= p) {
            const uint64_t g1m = sbig_mod_u64(P.g1, pk);
            const uint64_t g0m = sbig_mod_u64(P.g0, pk);
            const uint64_t a0m = nt::smod(L.a0, pk);
            const uint64_t b0m = nt::smod(L.b0, pk);
            const uint64_t a1m = nt::smod(L.a1, pk);
            const uint64_t b1m = nt::smod(L.b1, pk);
            const uint64_t A = ((g1m * a0m) % pk + pk - (g0m * b0m) % pk) % pk;
            const uint64_t B = ((g1m * a1m) % pk + pk - (g0m * b1m) % pk) % pk;
            if (A % p == 0) break;
            const uint64_t invA = nt::invmod_u64(A, pk);
            if (invA == 0) break;
            const uint32_t rp = uint32_t((pk - (B * invA) % pk) % pk);
            small0[n_small0++] = {uint32_t(pk), rp, UINT32_MAX, lp, {}};
        }
    }

    // 2. Algebraic side prime powers: Hensel-lift each simple affine root r of f(x) == 0 (mod p)
    for (uint32_t idx = 0; idx < fb.alg_small_end; ++idx) {
        const uint32_t p = fb.alg[idx].p;
        if (p > 29u) break;
        const uint32_t r0 = fb.alg[idx].r;
        if (r0 >= p) continue;  // projective
        const uint8_t lp = fb.alg[idx].logp;

        // Check f'(r0) != 0 (mod p) (simple root)
        uint64_t cm_p[kMaxDegree + 1];
        for (uint32_t i = 0; i <= P.deg; ++i) cm_p[i] = sbig_mod_u64(P.c[i], p);
        uint64_t deriv = 0;
        for (uint32_t i = P.deg; i >= 1u; --i) deriv = (deriv * r0 + (uint64_t(i) * cm_p[i]) % p) % p;
        if (deriv == 0) continue;
        const uint64_t dinv = nt::invmod(deriv, p);

        uint64_t rk = r0;
        uint64_t pk_prev = p;
        for (uint64_t pk = uint64_t(p) * p; pk < W && n_small1 < cap1; pk *= p) {
            // Hensel lift rk (mod pk_prev) -> mod pk
            uint64_t fv = sbig_mod_u64(P.c[P.deg], pk);
            for (uint32_t i = P.deg; i-- > 0;) fv = (fv * rk + sbig_mod_u64(P.c[i], pk)) % pk;
            const uint64_t qv = (fv / pk_prev) % p;
            const uint64_t delta = (p - (qv * dinv) % p) % p;
            rk = (rk + delta * pk_prev) % pk;
            pk_prev = pk;

            // Project (pk, rk) into L_q: i*(a0 - b0*rk) + j*(a1 - b1*rk) == 0 (mod pk)
            const uint64_t a0m = nt::smod(L.a0, pk);
            const uint64_t b0m = nt::smod(L.b0, pk);
            const uint64_t a1m = nt::smod(L.a1, pk);
            const uint64_t b1m = nt::smod(L.b1, pk);
            const uint64_t u0 = (a0m + pk - (b0m * rk) % pk) % pk;
            const uint64_t u1 = (a1m + pk - (b1m * rk) % pk) % pk;
            if (u0 % p == 0) continue;
            const uint64_t u0_inv = nt::invmod_u64(u0, pk);
            if (u0_inv == 0) continue;
            const uint32_t rp = uint32_t((pk - (u1 * u0_inv) % pk) % pk);
            small1[n_small1++] = {uint32_t(pk), rp, UINT32_MAX, lp, {}};
        }
    }
}

// Sieve one special-q ideal `(q, rq)` using worker's private scratch `wm`.
void sieve_one_special_q(const gnfs_poly &P, const gnfs_fb &fb, const gnfs_sieve_params &params,
                         const slice_meta &slices0, const slice_meta &slices1, const batch_smooth_ctx *bs0,
                         const batch_smooth_ctx *bs1, uint32_t W, uint32_t J, uint32_t B_reg, uint32_t num_regs,
                         uint32_t bkt0_cap, uint32_t bkt1_cap, float fudge0, float fudge1, const special_q_item &sq,
                         worker_mem &wm, gnfs_rel_pool &pool, gnfs_sieve_stats &local_stats) noexcept {
    qlattice L{};
    qlattice_reduce(sq.q, sq.rq, P.skew, L);

    const uint32_t rows_in_reg = B_reg / W;
    const uint32_t j_align = (W <= 32768u) ? (32768u / W) : 1u;
    const uint32_t j_eff = qlattice_effective_j(L, P.skew, W, J, j_align > rows_in_reg ? j_align : rows_in_reg);
    const uint32_t num_regs_eff = j_eff / rows_in_reg;

    // 1. Transform small primes (p < W) + prime powers (p^k < W, p <= 29) into L_q on both sides
    uint32_t n_small0 = 0;
    for (uint32_t idx = 0; idx < fb.rat_small_end; ++idx) {
        const uint32_t rp = transform_ideal_to_qlat(L, fb.rat[idx].p, fb.rat[idx].r);
        if (rp != UINT32_MAX) wm.small0[n_small0++] = {fb.rat[idx].p, rp, idx, fb.rat[idx].logp, {}};
    }
    uint32_t n_small1 = 0;
    for (uint32_t idx = 0; idx < fb.alg_small_end; ++idx) {
        const uint32_t rp = transform_ideal_to_qlat(L, fb.alg[idx].p, fb.alg[idx].r);
        if (rp != UINT32_MAX) wm.small1[n_small1++] = {fb.alg[idx].p, rp, idx, fb.alg[idx].logp, {}};
    }
    append_prime_powers(P, fb, L, W, wm.small0, n_small0, fb.rat_small_end + 192u, wm.small1, n_small1,
                        fb.alg_small_end + 320u);

    // 2. Scatter large primes (p >= W) into per-region sliced buckets on both sides (only up to j_eff!)
    scatter_side_buckets(L, fb.rat, slices0, W, j_eff, B_reg, num_regs_eff, bkt0_cap, wm.bkt0, wm.bkt_ptr, wm.bkt_end,
                         wm.slice0_end, local_stats.bucket_overflows);
    scatter_side_buckets(L, fb.alg, slices1, W, j_eff, B_reg, num_regs_eff, bkt1_cap, wm.bkt1, wm.bkt_ptr, wm.bkt_end,
                         wm.slice1_end, local_stats.bucket_overflows);
    (void)num_regs;
    const int64_t i_half = int64_t(W >> 1);
    const uint32_t w_mask = W - 1u;
    const uint32_t w_shift = uint32_t(__builtin_ctz(W));

    const uint64_t lp1_bound0 = (params.lpb0 >= 63u) ? (UINT64_MAX >> 1) : (1ull << params.lpb0);
    const uint64_t lp1_bound1 = (params.lpb1 >= 63u) ? (UINT64_MAX >> 1) : (1ull << params.lpb1);
    const uint8_t max_lps0 = (params.mfb0 > 2u * params.lpb0) ? 3u : 2u;
    const uint8_t max_lps1 = (params.mfb1 > 2u * params.lpb1) ? 3u : 2u;
    const nt::u128 lp2_bound0 = nt::u128(lp1_bound0) * nt::u128(lp1_bound0);
    const nt::u128 lp2_bound1 = nt::u128(lp1_bound1) * nt::u128(lp1_bound1);

    uint32_t rat_buf_n = 0;
    uint32_t alg_buf_n = 0;

    // Helper: canonicalize and commit one fully verified relation to `pool`.
    auto commit_relation = [&](pending_surv &ps, uint8_t nlp1) noexcept {
        uint64_t qc_mask = 0;
        if (!gnfs_compute_qc_normal(fb, ps.a, ps.b, qc_mask)) return;

        algo::sort(ps.cols, ps.cols + ps.n_cols);
        uint32_t odd_cnt = 0;
        for (uint32_t k = 0; k < ps.n_cols;) {
            uint32_t k2 = k + 1u;
            while (k2 < ps.n_cols && ps.cols[k2] == ps.cols[k]) ++k2;
            if ((k2 - k) & 1u) ps.cols[odd_cnt++] = ps.cols[k];
            k = k2;
        }

        size_t rbase = 0, cbase = 0;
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

        ++local_stats.rels_found;
        const uint32_t tot_lp = uint32_t(ps.nlp0) + uint32_t(nlp1);
        if (tot_lp == 0u)
            ++local_stats.rels_0lp;
        else if (tot_lp == 1u)
            ++local_stats.rels_1lp;
        else if (tot_lp == 2u)
            ++local_stats.rels_2lp;
        else
            ++local_stats.rels_3lp;
    };

    // Helper: emit algebraic prime list `primes[0..cnt)` (grouping duplicates for exact multiplicity) & commit!
    auto finish_alg_primes = [&](pending_surv &ps, uint64_t *primes, uint32_t cnt) noexcept {
        algo::sort(primes, primes + cnt);
        uint8_t nlp1 = 0;
        for (uint32_t k = 0; k < cnt;) {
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

    // Helper: flush `wm.alg_buf[0..alg_buf_n)` via optional Bernstein batch_smooth + 8/16-lane AVX-512 `cofact_batch`.
    auto flush_alg_buf = [&]() noexcept {
        if (alg_buf_n == 0) return;
        nt::u128 ecm_cofs[kCofBufBatch];
        uint32_t ecm_idx[kCofBufBatch];
        uint32_t n_ecm = 0;

        if (bs1 && bs1->P_n > 0 && alg_buf_n >= 32u) {
            nt::u128 in_cofs[kCofBufBatch], sm[kCofBufBatch], rg[kCofBufBatch];
            for (uint32_t k = 0; k < alg_buf_n; ++k) in_cofs[k] = wm.alg_buf[k].cof;
            exec e_loc{wm.bs_scratch, {}};
            const bool bs_ok = batch_smooth_extract(e_loc, *bs1, in_cofs, alg_buf_n, sm, rg, wm.bs_scratch).ok();
            if (bs_ok) {
                const nt::u128 bs_hi3 = nt::u128(bs1->p_hi) * nt::u128(bs1->p_hi) * nt::u128(bs1->p_hi);
                for (uint32_t k = 0; k < alg_buf_n; ++k) {
                    const nt::u128 g = sm[k], r = rg[k], x = in_cofs[k];
                    if (bs1->p_hi >= lp1_bound1) {
                        if (r != 1u) continue;  // exact reject
                        ecm_cofs[n_ecm] = x;
                        ecm_idx[n_ecm++] = k;
                    } else if (g > 1u && r > 1u) {
                        if (g <= nt::u128(lp1_bound1) && r <= nt::u128(lp1_bound1) && nt::is_prime(uint64_t(g)) &&
                            nt::is_prime(uint64_t(r))) {
                            uint64_t prs[2] = {uint64_t(g), uint64_t(r)};
                            finish_alg_primes(wm.alg_buf[k], prs, 2u);
                        } else if (r > nt::u128(lp1_bound1) && is_sprp2_any(r)) {
                            continue;  // rough prime > lp1_bound1
                        } else {
                            ecm_cofs[n_ecm] = x;
                            ecm_idx[n_ecm++] = k;
                        }
                    } else if (g == 1u && max_lps1 >= 3u && x > lp2_bound1 && x <= bs_hi3) {
                        continue;  // impossible 3LP since smallest factor <= x^(1/3) <= p_hi
                    } else {
                        ecm_cofs[n_ecm] = x;
                        ecm_idx[n_ecm++] = k;
                    }
                }
            } else {
                for (uint32_t k = 0; k < alg_buf_n; ++k) {
                    ecm_cofs[n_ecm] = wm.alg_buf[k].cof;
                    ecm_idx[n_ecm++] = k;
                }
            }
        } else {
            for (uint32_t k = 0; k < alg_buf_n; ++k) {
                ecm_cofs[n_ecm] = wm.alg_buf[k].cof;
                ecm_idx[n_ecm++] = k;
            }
        }

        if (n_ecm > 0) {
            cofact_slot_result res[kCofBufBatch];
            cofact_batch(ecm_cofs, n_ecm, fb.lim1, lp1_bound1, max_lps1, res);
            for (uint32_t j = 0; j < n_ecm; ++j) {
                if (!res[j].ok) continue;
                pending_surv &ps = wm.alg_buf[ecm_idx[j]];
                uint64_t prs[8];
                uint32_t np = 0;
                for (uint8_t t = 0; t < res[j].nfb; ++t) prs[np++] = res[j].fb_primes[t];
                for (uint8_t t = 0; t < res[j].nlp; ++t) prs[np++] = res[j].lps[t];
                finish_alg_primes(ps, prs, np);
            }
        }
        alg_buf_n = 0;
    };

    // Helper: process algebraic side for one rational-smooth survivor `ps`.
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
        auto emit_alg = [&](uint64_t p, uint32_t e) noexcept {
            if (e == 0 || !alg_ok) return;
            uint64_t ac[2];
            const int nc = gnfs_classify_alg_prime(fb, P, p, e, ps.a, ps.b, ac);
            if (nc < 0 || ps.n_cols + uint16_t(nc) >= 158u) {
                alg_ok = false;
                return;
            }
            for (int t = 0; t < nc; ++t) ps.cols[ps.n_cols++] = ac[t];
        };

        // Strip special-q FIRST!
        const uint32_t eq = sbig_strip_prime(F, sq.q);
        SBN4_INVARIANT(eq >= 1u, "gnfs_sieve: special-q must divide F(a, b)");
        emit_alg(sq.q, eq);

        // Strip tiny primes <= 61 using 1-shot super-modulus filter + zero-division Hensel stripping!
        if (fb.lim1 >= 2u) {
            const uint32_t e2 = sbig_strip_prime(F, 2u);
            if (e2 > 0) emit_alg(2u, e2);
        }
        if (F.n > 0 && fb.lim1 >= 3u) {
            const uint64_t rA = sbig_pos_mod_u64(F, kTinyProdA);
            for (uint32_t idx = 1u; idx < 16u && alg_ok; ++idx) {
                const uint32_t tp = kTinyPrimes[idx];
                if (tp > fb.lim1) break;
                if (rA % tp == 0u) {
                    const uint32_t e = sbig_strip_prime(F, tp);
                    if (e > 0) emit_alg(tp, e);
                }
            }
            if (alg_ok && fb.lim1 >= 59u && F.n > 0) {
                const uint64_t rB = sbig_pos_mod_u64(F, kTinyProdB);
                if (rB % 59u == 0u) {
                    const uint32_t e = sbig_strip_prime(F, 59u);
                    if (e > 0) emit_alg(59u, e);
                }
                if (alg_ok && fb.lim1 >= 61u && rB % 61u == 0u) {
                    const uint32_t e = sbig_strip_prime(F, 61u);
                    if (e > 0) emit_alg(61u, e);
                }
            }
        }

        // Strip recovered small + large algebraic primes (> 61) — ZERO trial division!
        for (uint8_t k = 0; k < ps.n_alg_p && alg_ok; ++k) {
            const uint32_t p = ps.alg_p[k];
            const uint32_t e = sbig_strip_prime(F, p);
            if (e > 0) emit_alg(p, e);
        }
        if (!alg_ok) return;

        // Classify algebraic cofactor F
        if (F.n == 0) return;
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
            // Rare composite <= lp1_bound1 -> queue for batched split
        } else {
            if (is_sprp2_any(v)) return;  // fast ~40 ns prime reject!
        }

        ps.cof = v;
        wm.alg_buf[alg_buf_n++] = ps;
        if (alg_buf_n == wm.cof_buf_cap) flush_alg_buf();
    };

    // Helper: flush `wm.rat_buf[0..rat_buf_n)` via optional Bernstein batch_smooth + 8/16-lane AVX-512 `cofact_batch`.
    auto flush_rat_buf = [&]() noexcept {
        if (rat_buf_n == 0) return;
        nt::u128 ecm_cofs[kCofBufBatch];
        uint32_t ecm_idx[kCofBufBatch];
        uint32_t n_ecm = 0;

        if (bs0 && bs0->P_n > 0 && rat_buf_n >= 32u) {
            nt::u128 in_cofs[kCofBufBatch], sm[kCofBufBatch], rg[kCofBufBatch];
            for (uint32_t k = 0; k < rat_buf_n; ++k) in_cofs[k] = wm.rat_buf[k].cof;
            exec e_loc{wm.bs_scratch, {}};
            const bool bs_ok = batch_smooth_extract(e_loc, *bs0, in_cofs, rat_buf_n, sm, rg, wm.bs_scratch).ok();
            if (bs_ok) {
                const nt::u128 bs_hi3 = nt::u128(bs0->p_hi) * nt::u128(bs0->p_hi) * nt::u128(bs0->p_hi);
                for (uint32_t k = 0; k < rat_buf_n; ++k) {
                    const nt::u128 g = sm[k], r = rg[k], x = in_cofs[k];
                    if (bs0->p_hi >= lp1_bound0) {
                        if (r != 1u) continue;
                        ecm_cofs[n_ecm] = x;
                        ecm_idx[n_ecm++] = k;
                    } else if (g > 1u && r > 1u) {
                        if (g <= nt::u128(lp1_bound0) && r <= nt::u128(lp1_bound0) && nt::is_prime(uint64_t(g)) &&
                            nt::is_prime(uint64_t(r))) {
                            pending_surv &ps = wm.rat_buf[k];
                            if (ps.n_cols + 2u < 158u) {
                                const uint64_t p1 = uint64_t(g), p2 = uint64_t(r);
                                ps.cols[ps.n_cols++] = make_rat_ideal(p1);
                                ps.cols[ps.n_cols++] = make_rat_ideal(p2);
                                ps.nlp0 = uint8_t((p1 > fb.lim0 ? 1u : 0u) + (p2 > fb.lim0 ? 1u : 0u));
                                ++local_stats.survivors_rat_ok;
                                process_alg_side(ps);
                            }
                        } else if (r > nt::u128(lp1_bound0) && is_sprp2_any(r)) {
                            continue;
                        } else {
                            ecm_cofs[n_ecm] = x;
                            ecm_idx[n_ecm++] = k;
                        }
                    } else if (g == 1u && max_lps0 >= 3u && x > lp2_bound0 && x <= bs_hi3) {
                        continue;
                    } else {
                        ecm_cofs[n_ecm] = x;
                        ecm_idx[n_ecm++] = k;
                    }
                }
            } else {
                for (uint32_t k = 0; k < rat_buf_n; ++k) {
                    ecm_cofs[n_ecm] = wm.rat_buf[k].cof;
                    ecm_idx[n_ecm++] = k;
                }
            }
        } else {
            for (uint32_t k = 0; k < rat_buf_n; ++k) {
                ecm_cofs[n_ecm] = wm.rat_buf[k].cof;
                ecm_idx[n_ecm++] = k;
            }
        }

        if (n_ecm > 0) {
            cofact_slot_result res[kCofBufBatch];
            cofact_batch(ecm_cofs, n_ecm, fb.lim0, lp1_bound0, max_lps0, res);
            for (uint32_t j = 0; j < n_ecm; ++j) {
                if (!res[j].ok) continue;
                pending_surv &ps = wm.rat_buf[ecm_idx[j]];
                if (ps.n_cols + uint16_t(res[j].nfb) + uint16_t(res[j].nlp) >= 158u) continue;
                for (uint8_t t = 0; t < res[j].nfb; ++t) ps.cols[ps.n_cols++] = make_rat_ideal(res[j].fb_primes[t]);
                for (uint8_t t = 0; t < res[j].nlp; ++t) ps.cols[ps.n_cols++] = make_rat_ideal(res[j].lps[t]);
                ps.nlp0 = res[j].nlp;
                ++local_stats.survivors_rat_ok;
                process_alg_side(ps);
            }
        }
        rat_buf_n = 0;
    };

    // 3. Process each active 32 KB bucket region in L1 cache (up to num_regs_eff!)
    for (uint32_t reg = 0; reg < num_regs_eff; ++reg) {
        if (params.target_rels && pool.size() >= params.target_rels) break;
        const uint32_t j_beg = reg * rows_in_reg;

        init_region_thresholds(P, L, W, j_beg, rows_in_reg, fb.log_scale0, fb.log_scale1, fudge0, fudge1, wm.rat_thresh,
                               wm.alg_thresh);

        // Sieve rational side (AVX-512 small+power presieve + bucket drain)
        std::memset(wm.rat_acc, 0, B_reg);
        sieve_small_primes_region(wm.small0, n_small0, W, j_beg, rows_in_reg, wm.rat_acc);
        drain_region_buckets(slices0, wm.bkt0 + size_t(reg) * bkt0_cap, wm.slice0_end + size_t(reg) * slices0.count,
                             wm.rat_acc);

        // Sieve algebraic side (AVX-512 small+power presieve + bucket drain)
        std::memset(wm.alg_acc, 0, B_reg);
        sieve_small_primes_region(wm.small1, n_small1, W, j_beg, rows_in_reg, wm.alg_acc);
        drain_region_buckets(slices1, wm.bkt1 + size_t(reg) * bkt1_cap, wm.slice1_end + size_t(reg) * slices1.count,
                             wm.alg_acc);

        // 64B/cycle AVX-512 two-sided survivor scan (skips even-i on even-j automatically!)
        const uint32_t n_raw = gnfs_scan_survivors_avx512(wm.rat_acc, wm.rat_thresh, wm.alg_acc, wm.alg_thresh, W,
                                                          j_beg, rows_in_reg, wm.surv_offs, kMaxSurvPerReg);
        if (n_raw == 0) continue;

        // Pre-filter non-coprime (i, j) before building 4 KB L1-resident bitmap `surv_bm`!
        const uint32_t bm_words = B_reg >> 6;
        std::memset(wm.surv_bm, 0, size_t(bm_words) * sizeof(uint64_t));
        uint32_t n_surv = 0;
        for (uint32_t s = 0; s < n_raw; ++s) {
            const uint32_t off = wm.surv_offs[s];
            const uint32_t j = j_beg + (off >> w_shift);
            const int64_t i = int64_t(off & w_mask) - i_half;
            uint32_t ai = uint32_t(i < 0 ? -i : i);
            if (j > 0u) {
                uint32_t bj = j;
                while (bj != 0u) {
                    const uint32_t t = ai % bj;
                    ai = bj;
                    bj = t;
                }
                if (ai != 1u) continue;
            }
            wm.surv_offs[n_surv] = uint16_t(off);
            wm.surv_bm[off >> 6] |= (1ull << (off & 63u));
            wm.surv_slot_map[off] = uint16_t(n_surv);
            wm.surv_rat_cnt[n_surv] = 0;
            wm.surv_alg_cnt[n_surv] = 0;
            ++n_surv;
        }
        if (n_surv == 0) continue;
        local_stats.survivors_raw += n_surv;

        // Recover ALL exact small (> 61) + large (>= W) FB primes via 4 KB L1 bitmap (zero L1 misses!)
        recover_bucket_factors(fb.rat, slices0, wm.bkt0 + size_t(reg) * bkt0_cap,
                               wm.slice0_end + size_t(reg) * slices0.count, wm.surv_bm, wm.surv_slot_map,
                               wm.surv_rat_p, wm.surv_rat_cnt);
        recover_small_factors(wm.small0, n_small0, W, j_beg, rows_in_reg, wm.surv_bm, wm.surv_slot_map, wm.surv_rat_p,
                              wm.surv_rat_cnt);
        recover_bucket_factors(fb.alg, slices1, wm.bkt1 + size_t(reg) * bkt1_cap,
                               wm.slice1_end + size_t(reg) * slices1.count, wm.surv_bm, wm.surv_slot_map,
                               wm.surv_alg_p, wm.surv_alg_cnt);
        recover_small_factors(wm.small1, n_small1, W, j_beg, rows_in_reg, wm.surv_bm, wm.surv_slot_map, wm.surv_alg_p,
                              wm.surv_alg_cnt);

        // Verify rational side & route composites into 8/16-lane batched ECM queues!
        for (uint32_t s = 0; s < n_surv; ++s) {
            const uint32_t off = wm.surv_offs[s];
            const uint32_t j = j_beg + (off >> w_shift);
            const int64_t i = int64_t(off & w_mask) - i_half;

            int64_t a = i * L.a0 + int64_t(j) * L.a1;
            int64_t b_s = i * L.b0 + int64_t(j) * L.b1;
            if (b_s == 0) continue;
            if (b_s < 0) {
                a = -a;
                b_s = -b_s;
            }
            const uint64_t b = uint64_t(b_s);
            const uint64_t abs_a = a < 0 ? uint64_t(-a) : uint64_t(a);
            if (abs_a == 0) continue;
            {
                uint64_t g0 = abs_a, g1 = b;
                while (g1 != 0ull) {
                    const uint64_t t = g0 % g1;
                    g0 = g1;
                    g1 = t;
                }
                if (g0 != 1ull) continue;
            }

            // ---- Side 0: Rational norm G(a, b) = g1 * a - g0 * b ----
            sbig G;
            poly_eval_rat_exact(G, P.g1, P.g0, a, b);
            if (G.is_zero()) continue;
            const bool rat_neg = G.neg;
            G.neg = false;

            pending_surv ps{};
            ps.a = a;
            ps.b = b;
            ps.flags = rat_neg ? kRelFlagRatNeg : 0u;
            ps.cols[ps.n_cols++] = kColNormParity;
            if (rat_neg) ps.cols[ps.n_cols++] = kColRatSign;

            // Strip tiny primes <= 61 using 1-shot super-modulus filter + zero-division Hensel stripping!
            if (fb.lim0 >= 2u) {
                const uint32_t e2 = sbig_strip_prime(G, 2u);
                if (e2 & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(2u);
            }
            if (G.n > 0 && fb.lim0 >= 3u) {
                const uint64_t rA = sbig_pos_mod_u64(G, kTinyProdA);
                for (uint32_t idx = 1u; idx < 16u; ++idx) {
                    const uint32_t tp = kTinyPrimes[idx];
                    if (tp > fb.lim0) break;
                    if (rA % tp == 0u) {
                        const uint32_t e = sbig_strip_prime(G, tp);
                        if (e & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(tp);
                    }
                }
                if (fb.lim0 >= 59u && G.n > 0) {
                    const uint64_t rB = sbig_pos_mod_u64(G, kTinyProdB);
                    if (rB % 59u == 0u) {
                        const uint32_t e = sbig_strip_prime(G, 59u);
                        if (e & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(59u);
                    }
                    if (fb.lim0 >= 61u && rB % 61u == 0u) {
                        const uint32_t e = sbig_strip_prime(G, 61u);
                        if (e & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(61u);
                    }
                }
            }
            // Strip recovered small + large rational primes (> 61) — ZERO trial division!
            const uint8_t rc = wm.surv_rat_cnt[s];
            const uint32_t *rp_arr = wm.surv_rat_p + size_t(s) * kMaxSurvFactors;
            for (uint8_t k = 0; k < rc; ++k) {
                const uint32_t p = rp_arr[k];
                const uint32_t e = sbig_strip_prime(G, p);
                if (e & 1u) ps.cols[ps.n_cols++] = make_rat_ideal(p);
            }

            // Copy recovered algebraic primes (> 61) so ps is self-contained across batch flush!
            const uint8_t ac_cnt = wm.surv_alg_cnt[s];
            ps.n_alg_p = ac_cnt;
            if (ac_cnt > 0)
                std::memcpy(ps.alg_p, wm.surv_alg_p + size_t(s) * kMaxSurvFactors, size_t(ac_cnt) * sizeof(uint32_t));

            // Classify rational cofactor G
            if (G.n == 0) continue;
            if (G.n == 1 && G.w[0] == 1) {
                ++local_stats.survivors_rat_ok;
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
                    ++local_stats.survivors_rat_ok;
                    process_alg_side(ps);
                    continue;
                }
            } else {
                if (is_sprp2_any(v)) continue;  // ~40 ns prime reject!
            }

            ps.cof = v;
            wm.rat_buf[rat_buf_n++] = ps;
            if (rat_buf_n == wm.cof_buf_cap) flush_rat_buf();
        }
    }

    // Drain any remaining batched cofactors for this special-q (rational first -> feeds algebraic!)
    flush_rat_buf();
    flush_alg_buf();
}

}  // namespace

size_t gnfs_sieve_bytes(const gnfs_fb &fb, const gnfs_sieve_params &params, unsigned team_width) noexcept {
    const uint32_t I = (params.I >= 8u && params.I <= 14u) ? params.I : 10u;
    const uint32_t W = 1u << I;
    const uint32_t J = (params.J > 0u && params.J <= (W >> 1)) ? params.J : (W >> 1);
    const unsigned nw = team_width > 0 ? team_width : 1u;

    size_t bs_persist = 0, bs_ext = 0;
    if (params.use_batch_smooth) {
        const uint64_t lp0 = (params.lpb0 < 31u) ? (1ull << params.lpb0) : kBatchSmoothPrimeCap;
        const uint64_t lp1 = (params.lpb1 < 31u) ? (1ull << params.lpb1) : kBatchSmoothPrimeCap;
        const uint32_t hi0 = uint32_t(algo::min<uint64_t>(lp0, kBatchSmoothPrimeCap));
        const uint32_t hi1 = uint32_t(algo::min<uint64_t>(lp1, kBatchSmoothPrimeCap));
        size_t p0 = 0, s0 = 0, p1 = 0, s1 = 0;
        if (hi0 > fb.lim0 + 2u) batch_smooth_build_bytes(fb.lim0 + 1u, hi0, p0, s0);
        if (hi1 > fb.lim1 + 2u) batch_smooth_build_bytes(fb.lim1 + 1u, hi1, p1, s1);
        bs_persist = p0 + p1 + algo::max(s0, s1);
        batch_smooth_ctx dummy{};
        dummy.P_n = (algo::max(p0, p1) / sizeof(core::limb)) + 16u;
        bs_ext = batch_smooth_extract_bytes(dummy, kCofBufBatch);
    }

    uint32_t B_reg = 0, num_regs = 0, bkt0_cap = 0, bkt1_cap = 0;
    const size_t per_w =
        one_worker_bytes(fb, W, J, params.use_batch_smooth, bs_ext, B_reg, num_regs, bkt0_cap, bkt1_cap);
    return per_w * size_t(nw) + bs_persist + 262144u;
}

status gnfs_sieve_run(const exec &e, const gnfs_poly &P, const gnfs_fb &fb, const gnfs_sieve_params &params,
                      gnfs_rel_pool &pool, frame &scratch, gnfs_sieve_stats *stats) noexcept {
    if (stats) *stats = {};
    if (params.I < 8u || params.I > 14u) return status{code::unsupported, subject::domain, 0, params.I, 14u};

    const uint32_t W = 1u << params.I;
    const uint32_t J = (params.J > 0u && params.J <= (W >> 1)) ? params.J : (W >> 1);
    const unsigned nw = (e.team.t != nullptr && e.team.width > 1u) ? e.team.width : 1u;

    frame_scope sc(scratch);

    // Optional M2 Bernstein batch smoothness prime-product precomputation (built once per sieve wave!)
    batch_smooth_ctx bs0{}, bs1{};
    bool use_bs = params.use_batch_smooth;
    size_t bs_ext_bytes = 0;
    if (use_bs) {
        const uint64_t lp0 = (params.lpb0 < 31u) ? (1ull << params.lpb0) : kBatchSmoothPrimeCap;
        const uint64_t lp1 = (params.lpb1 < 31u) ? (1ull << params.lpb1) : kBatchSmoothPrimeCap;
        const uint32_t hi0 = uint32_t(algo::min<uint64_t>(lp0, kBatchSmoothPrimeCap));
        const uint32_t hi1 = uint32_t(algo::min<uint64_t>(lp1, kBatchSmoothPrimeCap));
        size_t p0 = 0, s0 = 0, p1 = 0, s1 = 0;
        if (hi0 > fb.lim0 + 2u) batch_smooth_build_bytes(fb.lim0 + 1u, hi0, p0, s0);
        if (hi1 > fb.lim1 + 2u) batch_smooth_build_bytes(fb.lim1 + 1u, hi1, p1, s1);
        if (scratch.room() >= p0 + p1 + algo::max(s0, s1) + (4u << 20)) {
            if (p0 > 0) {
                frame pf0 = scratch.sub(p0);
                if (!batch_smooth_build(e, fb.lim0 + 1u, hi0, pf0, scratch, bs0).ok()) bs0 = {};
            }
            if (p1 > 0) {
                frame pf1 = scratch.sub(p1);
                if (!batch_smooth_build(e, fb.lim1 + 1u, hi1, pf1, scratch, bs1).ok()) bs1 = {};
            }
            if (bs0.P_n > 0 || bs1.P_n > 0) {
                const size_t e0 = bs0.P_n ? batch_smooth_extract_bytes(bs0, kCofBufBatch) : 0u;
                const size_t e1 = bs1.P_n ? batch_smooth_extract_bytes(bs1, kCofBufBatch) : 0u;
                bs_ext_bytes = algo::max(e0, e1);
            } else {
                use_bs = false;
            }
        } else {
            use_bs = false;
        }
    }

    uint32_t B_reg = 0, num_regs = 0, bkt0_cap = 0, bkt1_cap = 0;
    size_t per_w = one_worker_bytes(fb, W, J, use_bs, bs_ext_bytes, B_reg, num_regs, bkt0_cap, bkt1_cap);
    if (use_bs && scratch.room() < per_w * size_t(nw) + 131072u) {
        // Gracefully fall back to pure batched ECM if scratch is tight
        use_bs = false;
        bs0 = {};
        bs1 = {};
        bs_ext_bytes = 0;
        per_w = one_worker_bytes(fb, W, J, false, 0u, B_reg, num_regs, bkt0_cap, bkt1_cap);
    }
    const size_t need = per_w * size_t(nw) + 131072u;
    if (scratch.room() < need) return status{code::insufficient, subject::memory_bytes, 0, need, scratch.room()};

    // Precompute uniform-logp bucket slices once
    slice_meta slices0{}, slices1{};
    build_slices(fb.rat, fb.rat_small_end, fb.rat_count, slices0);
    build_slices(fb.alg, fb.alg_small_end, fb.alg_count, slices1);

    const float fudge0 = gnfs_auto_fudge(params.lpb0, params.mfb0, params.fudge0);
    const float fudge1 = gnfs_auto_fudge(params.lpb1, params.mfb1, params.fudge1);

    // Allocate per-worker memory slices
    worker_mem *wmem = scratch.take<worker_mem>(nw);
    gnfs_sieve_stats *wstats = scratch.take<gnfs_sieve_stats>(nw);
    for (unsigned r = 0; r < nw; ++r) {
        wmem[r] = alloc_worker_mem(scratch, fb, B_reg, num_regs, bkt0_cap, bkt1_cap, slices0.count, slices1.count,
                                   use_bs, bs_ext_bytes);
        wstats[r] = {};
    }

    constexpr uint32_t kQBatchCap = 1024u;
    special_q_item *qbatch = scratch.take<special_q_item>(kQBatchCap);

    uint64_t q_cur = params.q_min ? params.q_min : (uint64_t(fb.lim1) + 1ull);
    if ((q_cur & 1ull) == 0) ++q_cur;
    if (q_cur < 3ull) q_cur = 3ull;
    const uint64_t q_max = params.q_max ? params.q_max : (q_cur + 200000000ull);

    const batch_smooth_ctx *bs0_ptr = (use_bs && bs0.P_n > 0) ? &bs0 : nullptr;
    const batch_smooth_ctx *bs1_ptr = (use_bs && bs1.P_n > 0) ? &bs1 : nullptr;

    while (q_cur <= q_max) {
        if (params.target_rels && pool.size() >= params.target_rels) break;
        if (pool.size() >= pool.rel_cap) break;

        uint32_t q_cnt = 0;
        const uint32_t batch_target = algo::min<uint32_t>(kQBatchCap, nw * 16u);
        while (q_cnt < batch_target && q_cur <= q_max) {
            if (nt::is_prime(q_cur)) {
                uint64_t cm[kMaxDegree + 1];
                for (uint32_t k = 0; k <= P.deg; ++k) cm[k] = sbig_mod_u64(P.c[k], q_cur);
                if (cm[P.deg] != 0) {
                    uint64_t roots[kMaxDegree];
                    const uint32_t nr = poly_roots_mod_u64(cm, P.deg, q_cur, roots);
                    for (uint32_t j = 0; j < nr && q_cnt < kQBatchCap; ++j) {
                        uint64_t deriv = 0;
                        for (uint32_t i = P.deg; i >= 1u; --i)
                            deriv = uint64_t((nt::u128(deriv) * roots[j] + (uint64_t(i) * cm[i]) % q_cur) % q_cur);
                        if (deriv != 0) qbatch[q_cnt++] = {q_cur, roots[j]};
                    }
                }
            }
            q_cur += 2ull;
        }
        if (q_cnt == 0) break;

        if (nw == 1u) {
            for (uint32_t qi = 0; qi < q_cnt; ++qi) {
                if (params.target_rels && pool.size() >= params.target_rels) break;
                if (pool.size() >= pool.rel_cap) break;
                sieve_one_special_q(P, fb, params, slices0, slices1, bs0_ptr, bs1_ptr, W, J, B_reg, num_regs, bkt0_cap,
                                    bkt1_cap, fudge0, fudge1, qbatch[qi], wmem[0], pool, wstats[0]);
                ++wstats[0].special_qs_done;
                wstats[0].q_last = qbatch[qi].q;
            }
        } else {
            struct par_ctx {
                const gnfs_poly *P;
                const gnfs_fb *fb;
                const gnfs_sieve_params *params;
                const slice_meta *slices0;
                const slice_meta *slices1;
                const batch_smooth_ctx *bs0;
                const batch_smooth_ctx *bs1;
                uint32_t W, J, B_reg, num_regs, bkt0_cap, bkt1_cap;
                float fudge0, fudge1;
                const special_q_item *qbatch;
                uint32_t q_cnt;
                worker_mem *wmem;
                gnfs_sieve_stats *wstats;
                gnfs_rel_pool *pool;
                std::atomic<uint32_t> next_q{0};
            } ctx{&P,    &fb,    &params, &slices0, &slices1, bs0_ptr, bs1_ptr, W,      J,      B_reg, num_regs,
                  bkt0_cap, bkt1_cap, fudge0,   fudge1,   qbatch,   q_cnt,   wmem, wstats, &pool, {0}};

            team_run(
                e.team,
                [](void *vp, unsigned rank, unsigned /*width*/) {
                    auto *c = static_cast<par_ctx *>(vp);
                    for (;;) {
                        if (c->params->target_rels && c->pool->size() >= c->params->target_rels) break;
                        if (c->pool->size() >= c->pool->rel_cap) break;
                        const uint32_t qi = c->next_q.fetch_add(1u, std::memory_order_relaxed);
                        if (qi >= c->q_cnt) break;
                        sieve_one_special_q(*c->P, *c->fb, *c->params, *c->slices0, *c->slices1, c->bs0, c->bs1, c->W,
                                            c->J, c->B_reg, c->num_regs, c->bkt0_cap, c->bkt1_cap, c->fudge0, c->fudge1,
                                            c->qbatch[qi], c->wmem[rank], *c->pool, c->wstats[rank]);
                        ++c->wstats[rank].special_qs_done;
                        c->wstats[rank].q_last = c->qbatch[qi].q;
                    }
                },
                &ctx);
        }
    }

    if (stats) {
        gnfs_sieve_stats tot{};
        for (unsigned r = 0; r < nw; ++r) {
            tot.special_qs_done += wstats[r].special_qs_done;
            tot.survivors_raw += wstats[r].survivors_raw;
            tot.survivors_rat_ok += wstats[r].survivors_rat_ok;
            tot.rels_found += wstats[r].rels_found;
            tot.rels_0lp += wstats[r].rels_0lp;
            tot.rels_1lp += wstats[r].rels_1lp;
            tot.rels_2lp += wstats[r].rels_2lp;
            tot.rels_3lp += wstats[r].rels_3lp;
            tot.bucket_overflows += wstats[r].bucket_overflows;
            if (wstats[r].q_last > tot.q_last) tot.q_last = wstats[r].q_last;
        }
        *stats = tot;
    }
    return ok_status();
}

}  // namespace sbn4::factor::gnfs
