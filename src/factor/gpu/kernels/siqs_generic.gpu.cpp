// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source ROCm HIP (AMD RDNA/CDNA) & CUDA (NVIDIA Ada/Hopper/Blackwell) SIQS + GF(2) SpMV kernels.
// Architecture:
//   K0  : GPU-side A-polynomial init & Gray-code chunk step (with fused zero-memset of chunk counters)
//   K12 : Single-pass fused large-prime scatter + LDS radix bucket + 8-warp parallel flush (no d_flat_buf, no K2!)
//   K3  : 32 KB LDS block sieve (load-balanced Tier A0/A1/B0/B1/C + uint4 128-bit bucket drain + exact SWAR scan)
//   K4  : Zero-division exact Hensel (p < 32768) + O(1) sparse-clear 8 KB LDS hash-table (p >= 32768) resieve
//   K6  : GPU multi-limb exact trial division + Hurchalla-REDC 64-bit Montgomery SPRP-2 filter (whole-A-poly buffer!)
//   SpMV: 8-thread sub-warp coalesced GF(2)^64 CSR SpMV with warp-shuffle XOR reduction
// Uses Level-1 per-GPU primitives from src/gpu/prim/ and exposes Level-2 external Code Object dispatch hooks.
#include "factor/gpu/siqs_gpu_ops.hpp"
#include "gpu/compat.hpp"
#include "gpu/prim/prim.hpp"
#include <cstdint>

namespace sbn4::factor {

namespace {

inline constexpr uint32_t kDisabledRoot = 0xffffffffu;
inline constexpr uint32_t kBlockSize = 32768u;
inline constexpr uint32_t kBlockWords = 8192u;  // 32 KB / 4

using gpu::dev::any32;
using gpu::dev::ballot32;
using gpu::dev::barrett_red64;
using gpu::dev::clz64;
using gpu::dev::ctz32;
using gpu::dev::ctz64;
using gpu::dev::fast_mod32;
using gpu::dev::popc32;
using gpu::dev::shfl32;
using gpu::dev::shfl_xor64;
using gpu::dev::umulhi64;

SBN4_GPU_DEV uint32_t gpu_umod_barrett32(const uint64_t *limbs, uint32_t n, uint32_t p, uint64_t bm) noexcept {
    uint64_t r = 0;
    for (uint32_t idx = n; idx-- > 0u;) {
        const uint64_t w = limbs[idx];
        r = barrett_red64((r << 32) | (w >> 32), p, bm);
        r = barrett_red64((r << 32) | (w & 0xffffffffull), p, bm);
    }
    return static_cast<uint32_t>(r);
}

SBN4_GPU_DEV uint32_t gpu_invmod_u32(uint32_t a, uint32_t p) noexcept {
    int32_t t = 0;
    int32_t newt = 1;
    uint32_t r = p;
    uint32_t newr = a;
    while (newr != 0u) {
        const uint32_t q = r / newr;
        const int32_t tmp_t = t - static_cast<int32_t>(q) * newt;
        t = newt;
        newt = tmp_t;
        const uint32_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    return t < 0 ? static_cast<uint32_t>(t + static_cast<int32_t>(p)) : static_cast<uint32_t>(t);
}

// ============================================================================
// K0a: GPU-side A-polynomial initialization (soln1, soln2, b_ainv[1..s-1])
// Also zeroes chunk counters (`bkt_len`, `rep_cnt`, `hdr4`) in-kernel (zero memset_async!).
// ============================================================================
SBN4_GPU_GLOBAL void k0_init_a_poly_kernel(const uint32_t *__restrict__ fb_prime,
                                           const uint32_t *__restrict__ fb_sqrt_kn,
                                           const uint64_t *__restrict__ fb_barrett_m, uint32_t fb_size,
                                           uint32_t fb_stride, uint32_t sieve_half,
                                           const siqs_gpu_a_poly_desc *__restrict__ ap,
                                           uint32_t *__restrict__ soln1, uint32_t *__restrict__ soln2,
                                           uint32_t *__restrict__ b_ainv, uint32_t *__restrict__ bkt_len,
                                           uint32_t bkt_len_cnt, uint32_t *__restrict__ rep_cnt, uint32_t rep_cnt_n,
                                           uint32_t *__restrict__ hdr4) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (bkt_len && i < bkt_len_cnt) bkt_len[i] = 0u;
    if (rep_cnt && i < rep_cnt_n) rep_cnt[i] = 0u;
    if (hdr4 && i < 4u) hdr4[i] = 0u;
    if (i >= fb_size) return;

    const uint32_t s = ap->s;
    if (i == 0u) {
        soln1[0] = kDisabledRoot;
        soln2[0] = kDisabledRoot;
        for (uint32_t v = 1u; v < s; ++v) b_ainv[static_cast<size_t>(v) * fb_stride] = 0u;
        return;
    }

    const uint32_t tp = fb_sqrt_kn[i];
    bool disabled = (tp == 0u);
    for (uint32_t v = 0u; v < s; ++v) {
        if (ap->fb_idx[v] == i) disabled = true;
    }
    if (disabled) {
        soln1[i] = kDisabledRoot;
        soln2[i] = kDisabledRoot;
        for (uint32_t v = 1u; v < s; ++v) b_ainv[static_cast<size_t>(v) * fb_stride + i] = 0u;
        return;
    }

    const uint32_t p = fb_prime[i];
    const uint64_t bm = fb_barrett_m[i];
    const uint32_t a_mod = gpu_umod_barrett32(ap->a_limbs, ap->a_n, p, bm);
    const uint32_t ainv = gpu_invmod_u32(a_mod, p);
    const bool is_q2 = (ap->is_q2 != 0u);
    const uint32_t alpha = is_q2 ? ((ainv & 1u) ? ((ainv + p) >> 1) : (ainv >> 1)) : ainv;

    const uint32_t b0_mod = gpu_umod_barrett32(ap->b0_limbs, ap->b0_n, p, bm);
    const uint32_t d1 = tp >= b0_mod ? (tp - b0_mod) : (tp + p - b0_mod);
    const uint32_t neg_tp = p - tp;
    const uint32_t d2 = neg_tp >= b0_mod ? (neg_tp - b0_mod) : (neg_tp + p - b0_mod);
    const uint32_t r1 = barrett_red64(static_cast<uint64_t>(alpha) * d1, p, bm);
    const uint32_t r2 = barrett_red64(static_cast<uint64_t>(alpha) * d2, p, bm);
    const uint32_t m_mod = barrett_red64(sieve_half, p, bm);

    uint32_t s1 = r1 + m_mod;
    if (s1 >= p) s1 -= p;
    uint32_t s2 = r2 + m_mod;
    if (s2 >= p) s2 -= p;
    soln1[i] = s1;
    soln2[i] = s2;

    const uint32_t mult = is_q2 ? ainv : ((ainv << 1) >= p ? ((ainv << 1) - p) : (ainv << 1));
    for (uint32_t v = 1u; v < s; ++v) {
        const uint32_t bv_mod = gpu_umod_barrett32(ap->B_limbs[v], ap->b_n[v], p, bm);
        b_ainv[static_cast<size_t>(v) * fb_stride + i] = barrett_red64(static_cast<uint64_t>(mult) * bv_mod, p, bm);
    }
}

// ============================================================================
// K0b: Single-bit Gray-code chunk advance on `soln1`/`soln2` + fused counter zeroing
// ============================================================================
SBN4_GPU_GLOBAL void k0_step_chunk_kernel(const uint32_t *__restrict__ fb_prime,
                                          const uint32_t *__restrict__ delta, uint32_t fb_size, uint32_t add_delta,
                                          uint32_t *__restrict__ soln1, uint32_t *__restrict__ soln2,
                                          uint32_t *__restrict__ bkt_len, uint32_t bkt_len_cnt,
                                          uint32_t *__restrict__ rep_cnt, uint32_t rep_cnt_n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (bkt_len && i < bkt_len_cnt) bkt_len[i] = 0u;
    if (rep_cnt && i < rep_cnt_n) rep_cnt[i] = 0u;
    if (i >= fb_size) return;
    uint32_t r1 = soln1[i];
    if (r1 == kDisabledRoot) return;
    uint32_t r2 = soln2[i];
    const uint32_t p = fb_prime[i];
    const uint32_t d = delta[i];
    if (add_delta != 0u) {
        r1 += d;
        if (r1 >= p) r1 -= p;
        r2 += d;
        if (r2 >= p) r2 -= p;
    } else {
        r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
        r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
    }
    soln1[i] = r1;
    soln2[i] = r2;
}

// Compile-time unrolled register selector for dv[0..B_LOG-1]: eliminates ALL ptxas LDL/STL local-memory spills!
template <uint32_t B_LOG>
SBN4_GPU_DEV uint32_t select_dv(const uint32_t (&dv)[B_LOG], uint32_t bit) noexcept {
    uint32_t out = dv[0];
#pragma unroll
    for (uint32_t k = 1u; k < B_LOG; ++k) {
        if (bit == k) out = dv[k];
    }
    return out;
}

// ============================================================================
// K0c: Pre-expand medium-prime roots [1 .. med_end_gpu) for all B_BATCH Gray-code steps ONCE per chunk!
// Writes L2-resident compact `med_roots16[t * med_stride + i] = (r2 << 16) | r1` (p < 65536) and
// `med_roots_hi[t * hi_stride + (i - tier_64k_end)] = {r1, r2}` (65536 <= p < med_cut).
// Eliminates 20x repeated Gray-code stepping in K3 AND all Gray-code stepping in K4a!
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k0c_expand_med_roots_kernel(const uint32_t *__restrict__ fb_prime,
                                                 const uint32_t *__restrict__ soln1,
                                                 const uint32_t *__restrict__ soln2,
                                                 const uint32_t *__restrict__ b_ainv, uint32_t tier_64k_end,
                                                 uint32_t med_end_gpu, uint32_t fb_stride, uint32_t med_stride,
                                                 uint32_t hi_stride, uint32_t *__restrict__ med_roots16,
                                                 uint32_t *__restrict__ med_roots_hi) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t i = 1u + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= med_end_gpu) return;

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t t_hi = t_lo + t_per_wg;
    const bool is_lo = (i < tier_64k_end);
    const uint32_t hi_i = is_lo ? 0u : (i - tier_64k_end);
    uint2 *__restrict__ hi_out = reinterpret_cast<uint2 *>(med_roots_hi);

    uint32_t r1 = soln1[i];
    if (r1 == kDisabledRoot) {
        for (uint32_t t = t_lo; t < t_hi; ++t) {
            if (is_lo) {
                med_roots16[static_cast<size_t>(t) * med_stride + i] = kDisabledRoot;
            } else {
                hi_out[static_cast<size_t>(t) * hi_stride + hi_i] = make_uint2(kDisabledRoot, kDisabledRoot);
            }
        }
        return;
    }

    const uint32_t p = fb_prime[i];
    uint32_t r2 = soln2[i];
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
        dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
    }
    if (t_lo != 0u) {
        const uint32_t g0 = t_lo ^ (t_lo >> 1u);
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            if ((g0 & (1u << bit)) != 0u) {
                r1 += dv[bit];
                if (r1 >= p) r1 -= p;
                r2 += dv[bit];
                if (r2 >= p) r2 -= p;
            }
        }
    }

    for (uint32_t t = t_lo; t < t_hi; ++t) {
        if (is_lo) {
            med_roots16[static_cast<size_t>(t) * med_stride + i] = (r2 << 16u) | r1;
        } else {
            hi_out[static_cast<size_t>(t) * hi_stride + hi_i] = make_uint2(r1, r2);
        }
        if (t + 1u < t_hi) {
            const uint32_t g_cur = t ^ (t >> 1u);
            const uint32_t g_nxt = (t + 1u) ^ ((t + 1u) >> 1u);
            const uint32_t bit = ctz32(g_cur ^ g_nxt);
            const uint32_t d = select_dv<B_LOG>(dv, bit);
            if (((g_nxt >> bit) & 1u) != 0u) {
                r1 += d;
                if (r1 >= p) r1 -= p;
                r2 += d;
                if (r2 >= p) r2 -= p;
            } else {
                r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
                r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
            }
        }
    }
}

// ============================================================================
// K12 (Fused): Single-pass large-prime scatter (`p >= med_cut`) directly into per-block buckets
// Uses contiguous primes per WG (zero intra-WG barrier stall + uniform single_hit across 75% of WGs),
// grid(gy, gx) launch order (heaviest x_cta=0 WGs launch FIRST across all gy at t=0 -> zero tail straggler!),
// 3-CTA/SM LDS radix buffer (48 waves/WGP on gfx1151, 3 CTAs/SM on sm_89), and 3-barrier shfl32 flush.
// Packed bucket format:
//   kStoreFbIdx == true  : ((i - med_end) << 15) | (pos & 0x7fffu)  (enables inline K3 resieve & eliminates K4b!)
//   kStoreFbIdx == false : (logp << 24)          | (pos & 0x7fffu)  (fallback for fb_size - med_end > 131071)
// ============================================================================
template <uint32_t B_LOG, uint32_t kMaxBlks, uint32_t kLCap, bool kStoreFbIdx>
SBN4_GPU_GLOBAL void k12_fused_bucket_kernel(const uint32_t *__restrict__ fb_prime,
                                             const uint8_t *__restrict__ fb_logp,
                                             const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                             const uint32_t *__restrict__ b_ainv, uint32_t med_end, uint32_t fb_size,
                                             uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                             uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
                                             uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    SBN4_GPU_SHARED uint32_t s_bkt[kMaxBlks][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[kMaxBlks];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxBlks];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5u;
    // Grid launched as (gy, gx) so all gy copies of the heaviest low-prime WGs (x_cta=0..mix_n-1) launch FIRST!
    // Head-band warp-interleaving over [0..mix_n) flattens CTA-0 hits/blk (472 -> 240 on sm_89 c100_0, eliminating
    // SMEM bucket overflow & tail skew!) while keeping all tail CTAs [mix_n..gx) contiguous for uniform single_hit.
    const uint32_t y_idx = blockIdx.x;
    const uint32_t gy = gridDim.x;
    const uint32_t x_cta = blockIdx.y;
    const uint32_t gx = gridDim.y;
    const uint32_t kMix = (num_blocks > 24u) ? 32u : 16u;
    const uint32_t mix_n = (gx < kMix) ? gx : kMix;
    const uint32_t i = (x_cta < mix_n) ? (med_end + ((warp * mix_n + x_cta) << 5u) + lane)
                                       : (med_end + x_cta * blockDim.x + tid);
    const bool active = (i < fb_size) && (soln1[i] != kDisabledRoot);

    const uint32_t t_per_wg = B_BATCH / gy;
    const uint32_t t_lo = y_idx * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    // Small-L2/MALL (large t_per_wg): cap stagger to 4 B-polys so dirty writes stay L2-hot.
    // Large-L2 (small t_per_wg): spread across sub_mask to minimize bkt_len atomic contention.
    const uint32_t stagger = (t_per_wg > 8u) ? 3u : sub_mask;
    const uint32_t b0 = t_lo + (x_cta & stagger);

    uint32_t p = total_len;
    uint32_t entry_hi = 0u;
    uint32_t r1 = total_len;
    uint32_t r2 = total_len;
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = 0u;

    if (active) {
        p = fb_prime[i];
        if constexpr (kStoreFbIdx) {
            entry_hi = (i - med_end) << 15u;
        } else {
            entry_hi = static_cast<uint32_t>(fb_logp[i]) << 24u;
        }
        r1 = soln1[i];
        r2 = soln2[i];
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
        }
        const uint32_t g0 = b0 ^ (b0 >> 1u);
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            if ((g0 & (1u << bit)) != 0u) {
                r1 += dv[bit];
                if (r1 >= p) r1 -= p;
                r2 += dv[bit];
                if (r2 >= p) r2 -= p;
            }
        }
    }
    const bool single_hit = (p >= total_len);

    if (tid < num_blocks) s_cnt[tid] = 0u;
    SBN4_GPU_SYNC();

    for (uint32_t step = 0u; step < t_per_wg; ++step) {
        const uint32_t t = t_lo + ((b0 - t_lo + step) & sub_mask);
        uint32_t *__restrict__ blen_row = bkt_len + static_cast<size_t>(t) * num_blocks;
        uint32_t *__restrict__ bdata_row = bkt_data + static_cast<size_t>(t) * num_blocks * bkt_cap;

        auto push_pos = [&](uint32_t pos) noexcept {
            const uint32_t blk = pos >> 15u;
            const uint32_t packed = entry_hi | (pos & 0x7fffu);
            const uint32_t slot = atomicAdd(&s_cnt[blk], 1u);
            if (slot < kLCap) {
                s_bkt[blk][slot] = packed;
            } else {
                const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
                if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = packed;
            }
        };

        if (active) {
            if (single_hit) {
                if (r1 < total_len) push_pos(r1);
                if (r2 < total_len) push_pos(r2);
            } else {
                for (uint32_t pos = r1; pos < total_len; pos += p) push_pos(pos);
                for (uint32_t pos = r2; pos < total_len; pos += p) push_pos(pos);
            }
        }
        SBN4_GPU_SYNC();

        if (tid < num_blocks) {
            uint32_t cnt = s_cnt[tid];
            if (cnt > kLCap) cnt = kLCap;
            s_cnt[tid] = cnt;
            s_gbase[tid] = (cnt > 0u) ? atomicAdd(&blen_row[tid], cnt) : 0u;
        }
        SBN4_GPU_SYNC();

        // Warp-per-bucket parallel coalesced flush + race-free lane-0 reset of s_cnt (3 barriers/step!)
        for (uint32_t blk = warp; blk < num_blocks; blk += nwarps) {
            uint32_t cnt = (lane == 0u) ? s_cnt[blk] : 0u;
            cnt = shfl32(cnt, 0);
            if (cnt == 0u) continue;
            if (lane == 0u) s_cnt[blk] = 0u;
            uint32_t gbase = (lane == 0u) ? s_gbase[blk] : 0u;
            gbase = shfl32(gbase, 0);
            uint32_t *__restrict__ dst = bdata_row + static_cast<size_t>(blk) * bkt_cap;
            for (uint32_t j = lane; j < cnt; j += 32u) {
                if (gbase + j < bkt_cap) dst[gbase + j] = s_bkt[blk][j];
            }
        }

        if (step + 1u < t_per_wg) {
            SBN4_GPU_SYNC();
            if (active) {
                const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
                const uint32_t g_cur = t ^ (t >> 1u);
                const uint32_t g_nxt = next_t ^ (next_t >> 1u);
                const uint32_t bit = ctz32(g_cur ^ g_nxt);
                const uint32_t d = select_dv<B_LOG>(dv, bit);
                if (((g_nxt >> bit) & 1u) != 0u) {
                    r1 += d;
                    if (r1 >= p) r1 -= p;
                    r2 += d;
                    if (r2 >= p) r2 -= p;
                } else {
                    r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
                    r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
                }
            }
        }
    }
}

// Fallback direct scatter for huge >48-block sieves
template <uint32_t B_LOG, bool kStoreFbIdx>
SBN4_GPU_GLOBAL void k12_direct_bucket_kernel(const uint32_t *__restrict__ fb_prime,
                                              const uint8_t *__restrict__ fb_logp,
                                              const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                              const uint32_t *__restrict__ b_ainv, uint32_t med_end, uint32_t fb_size,
                                              uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                              uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
                                              uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t y_idx = blockIdx.x;
    const uint32_t gy = gridDim.x;
    const uint32_t x_cta = blockIdx.y;
    const uint32_t i = med_end + x_cta * blockDim.x + threadIdx.x;
    if (i >= fb_size || soln1[i] == kDisabledRoot) return;

    const uint32_t t_per_wg = B_BATCH / gy;
    const uint32_t t_lo = y_idx * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (x_cta & sub_mask);

    const uint32_t p = fb_prime[i];
    uint32_t entry_hi = 0u;
    if constexpr (kStoreFbIdx) {
        entry_hi = (i - med_end) << 15u;
    } else {
        entry_hi = static_cast<uint32_t>(fb_logp[i]) << 24u;
    }
    uint32_t r1 = soln1[i];
    uint32_t r2 = soln2[i];
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
        dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
    }
    const uint32_t g0 = b0 ^ (b0 >> 1u);
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
        if ((g0 & (1u << bit)) != 0u) {
            r1 += dv[bit];
            if (r1 >= p) r1 -= p;
            r2 += dv[bit];
            if (r2 >= p) r2 -= p;
        }
    }

    for (uint32_t step = 0u; step < t_per_wg; ++step) {
        const uint32_t t = t_lo + ((b0 - t_lo + step) & sub_mask);
        uint32_t *__restrict__ blen_row = bkt_len + static_cast<size_t>(t) * num_blocks;
        uint32_t *__restrict__ bdata_row = bkt_data + static_cast<size_t>(t) * num_blocks * bkt_cap;

        for (uint32_t pos = r1; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = entry_hi | (pos & 0x7fffu);
        }
        for (uint32_t pos = r2; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = entry_hi | (pos & 0x7fffu);
        }
        if (step + 1u < t_per_wg) {
            const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
            const uint32_t g_cur = t ^ (t >> 1u);
            const uint32_t g_nxt = next_t ^ (next_t >> 1u);
            const uint32_t bit = ctz32(g_cur ^ g_nxt);
            const uint32_t d = select_dv<B_LOG>(dv, bit);
            if (((g_nxt >> bit) & 1u) != 0u) {
                r1 += d;
                if (r1 >= p) r1 -= p;
                r2 += d;
                if (r2 >= p) r2 -= p;
            } else {
                r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
                r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
            }
        }
    }
}

// Legacy 2-pass K1 + K2 retained for backwards-compatible Level-2 ABI / unit tests
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k1_wave32_flat_kernel(const uint32_t *__restrict__ fb_prime,
                                           const uint8_t *__restrict__ fb_logp,
                                           const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                           const uint32_t *__restrict__ b_ainv, uint32_t med_end, uint32_t fb_size,
                                           uint32_t fb_stride, uint32_t total_len, uint32_t flat_cap,
                                           uint32_t *__restrict__ flat_buf, uint32_t *__restrict__ flat_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t i = med_end + blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const bool active = (i < fb_size) && (soln1[i] != kDisabledRoot);

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (blockIdx.x & sub_mask);

    uint32_t p = 1u;
    uint32_t lp_shift = 0u;
    uint32_t r1 = total_len;
    uint32_t r2 = total_len;
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = 0u;

    if (active) {
        p = fb_prime[i];
        lp_shift = static_cast<uint32_t>(fb_logp[i]) << 24u;
        r1 = soln1[i];
        r2 = soln2[i];
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
        }
        const uint32_t g0 = b0 ^ (b0 >> 1u);
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            if ((g0 & (1u << bit)) != 0u) {
                r1 += dv[bit];
                if (r1 >= p) r1 -= p;
                r2 += dv[bit];
                if (r2 >= p) r2 -= p;
            }
        }
    }

    for (uint32_t step = 0u; step < t_per_wg; ++step) {
        const uint32_t t = t_lo + ((b0 - t_lo + step) & sub_mask);
        uint32_t *__restrict__ fbuf = flat_buf + static_cast<size_t>(t) * flat_cap;
        uint32_t *__restrict__ flen = flat_len + t;

        uint32_t pos = r1;
        while (any32(active && pos < total_len)) {
            const bool hit = active && (pos < total_len);
            const uint32_t mask = ballot32(hit);
            const uint32_t cnt = popc32(mask);
            const uint32_t leader = ctz32(mask);
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(flen, cnt);
            base = shfl32(base, static_cast<int>(leader));
            if (hit) {
                const uint32_t idx = base + gpu::prim::lane_rank32(mask, lane);
                if (idx < flat_cap) fbuf[idx] = lp_shift | pos;
                pos += p;
            }
        }

        pos = r2;
        while (any32(active && pos < total_len)) {
            const bool hit = active && (pos < total_len);
            const uint32_t mask = ballot32(hit);
            const uint32_t cnt = popc32(mask);
            const uint32_t leader = ctz32(mask);
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(flen, cnt);
            base = shfl32(base, static_cast<int>(leader));
            if (hit) {
                const uint32_t idx = base + gpu::prim::lane_rank32(mask, lane);
                if (idx < flat_cap) fbuf[idx] = lp_shift | pos;
                pos += p;
            }
        }

        if (step + 1u < t_per_wg && active) {
            const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
            const uint32_t g_cur = t ^ (t >> 1u);
            const uint32_t g_nxt = next_t ^ (next_t >> 1u);
            const uint32_t bit = ctz32(g_cur ^ g_nxt);
            const uint32_t d = select_dv<B_LOG>(dv, bit);
            if (((g_nxt >> bit) & 1u) != 0u) {
                r1 += d;
                if (r1 >= p) r1 -= p;
                r2 += d;
                if (r2 >= p) r2 -= p;
            } else {
                r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
                r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
            }
        }
    }
}

template <uint32_t kMaxBlks, uint32_t kLCap>
SBN4_GPU_GLOBAL void k2_flat_to_buckets_kernel(const uint32_t *__restrict__ flat_buf,
                                               const uint32_t *__restrict__ flat_len, uint32_t flat_cap,
                                               uint32_t num_blocks, uint32_t bkt_cap,
                                               uint32_t *__restrict__ bkt_data, uint32_t *__restrict__ bkt_len) {
    SBN4_GPU_SHARED uint32_t s_bkt[kMaxBlks][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[kMaxBlks];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxBlks];

    const uint32_t t = blockIdx.y;
    const uint32_t wg = blockIdx.x;
    const uint32_t nwgs = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5u;

    uint32_t len = flat_len[t];
    if (len > flat_cap) len = flat_cap;

    const uint32_t per_wg = (len + nwgs - 1u) / nwgs;
    const uint32_t lo = wg * per_wg;
    uint32_t hi = lo + per_wg;
    if (hi > len) hi = len;

    const uint32_t *__restrict__ fbuf = flat_buf + static_cast<size_t>(t) * flat_cap;
    uint32_t *__restrict__ blen_row = bkt_len + static_cast<size_t>(t) * num_blocks;
    uint32_t *__restrict__ bdata_row = bkt_data + static_cast<size_t>(t) * num_blocks * bkt_cap;

    constexpr uint32_t kStrip = kLCap * 4u;
    for (uint32_t base = lo; base < hi; base += kStrip) {
        if (tid < num_blocks) s_cnt[tid] = 0u;
        SBN4_GPU_SYNC();

        const uint32_t end = (base + kStrip < hi) ? (base + kStrip) : hi;
        for (uint32_t idx = base + tid; idx < end; idx += blockDim.x) {
            const uint32_t e = fbuf[idx];
            const uint32_t pos = e & 0x00ffffffu;
            const uint32_t blk = pos >> 15u;
            if (blk < num_blocks) {
                const uint32_t packed = (e & 0xff000000u) | (pos & 0x7fffu);
                const uint32_t slot = atomicAdd(&s_cnt[blk], 1u);
                if (slot < kLCap) {
                    s_bkt[blk][slot] = packed;
                } else {
                    const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
                    if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = packed;
                }
            }
        }
        SBN4_GPU_SYNC();

        if (tid < num_blocks) {
            uint32_t cnt = s_cnt[tid];
            if (cnt > kLCap) cnt = kLCap;
            s_cnt[tid] = cnt;
            s_gbase[tid] = (cnt > 0u) ? atomicAdd(&blen_row[tid], cnt) : 0u;
        }
        SBN4_GPU_SYNC();

        for (uint32_t blk = warp; blk < num_blocks; blk += nwarps) {
            const uint32_t cnt = s_cnt[blk];
            if (cnt == 0u) continue;
            const uint32_t gbase = s_gbase[blk];
            uint32_t *__restrict__ dst = bdata_row + static_cast<size_t>(blk) * bkt_cap;
            for (uint32_t j = lane; j < cnt; j += 32u) {
                if (gbase + j < bkt_cap) dst[gbase + j] = s_bkt[blk][j];
            }
        }
        SBN4_GPU_SYNC();
    }
}

SBN4_GPU_GLOBAL void k2_flat_to_buckets_direct_kernel(const uint32_t *__restrict__ flat_buf,
                                                      const uint32_t *__restrict__ flat_len, uint32_t flat_cap,
                                                      uint32_t num_blocks, uint32_t bkt_cap,
                                                      uint32_t *__restrict__ bkt_data,
                                                      uint32_t *__restrict__ bkt_len) {
    const uint32_t t = blockIdx.y;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint32_t len = flat_len[t];
    if (len > flat_cap) len = flat_cap;
    const uint32_t *__restrict__ fbuf = flat_buf + static_cast<size_t>(t) * flat_cap;
    uint32_t *__restrict__ blen_row = bkt_len + static_cast<size_t>(t) * num_blocks;
    uint32_t *__restrict__ bdata_row = bkt_data + static_cast<size_t>(t) * num_blocks * bkt_cap;
    for (uint32_t idx = gid; idx < len; idx += stride) {
        const uint32_t e = fbuf[idx];
        const uint32_t pos = e & 0x00ffffffu;
        const uint32_t blk = pos >> 15u;
        if (blk < num_blocks) {
            const uint32_t packed = (e & 0xff000000u) | (pos & 0x7fffu);
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = packed;
        }
    }
}

// ============================================================================
// K3: 32 KB LDS Block Sieve (Load-Balanced Tier A0/A1/B0/B1/C + uint4 Bucket Drain + SWAR Scan)
// Uses Level-1 `prim::lds_add_u32_noret` -> `ds_add_u32` (gfx1151) / `red.shared.add.u32` (sm_89)
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_DEV bool k3_block_roots(uint32_t i, uint32_t p, uint32_t blk, uint32_t blk_base, uint32_t g_lo,
                                 uint32_t fb_stride, const uint32_t *__restrict__ soln1,
                                 const uint32_t *__restrict__ soln2, const uint32_t *__restrict__ b_ainv,
                                 const uint32_t *__restrict__ fb_barrett32, uint32_t &off1, uint32_t &off2) noexcept {
    uint32_t r1 = soln1[i];
    if (r1 == kDisabledRoot) return false;
    uint32_t r2 = soln2[i];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
        if ((g_lo & (1u << bit)) != 0u) {
            const uint32_t d = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
            r1 += d;
            if (r1 >= p) r1 -= p;
            r2 += d;
            if (r2 >= p) r2 -= p;
        }
    }
    if (blk == 0u) {
        off1 = r1;
        off2 = r2;
    } else {
        const uint32_t rem = fast_mod32(blk_base, p, fb_barrett32[i]);
        off1 = (r1 >= rem) ? (r1 - rem) : (r1 + p - rem);
        off2 = (r2 >= rem) ? (r2 - rem) : (r2 + p - rem);
    }
    return true;
}

SBN4_GPU_DEV void k3_lds_add_byte(uint32_t *sieve_u32, uint32_t pos, uint32_t lp) noexcept {
    gpu::prim::lds_add_u32_noret(&sieve_u32[pos >> 2u], lp << ((pos & 3u) << 3u));
}

template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k3_sieve_block_kernel(const uint32_t *__restrict__ fb_prime,
                                           const uint32_t *__restrict__ fb_barrett32,
                                           const uint8_t *__restrict__ fb_logp,
                                           const uint8_t *__restrict__ fb_block_thresh,
                                           const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                           const uint32_t *__restrict__ b_ainv, uint32_t spv_end,
                                           uint32_t tier_a1_start, uint32_t tier_b_start, uint32_t tier_b1_start,
                                           uint32_t tier_c_start, uint32_t med_end_gpu, uint32_t fb_size,
                                           uint32_t fb_stride, uint32_t num_blocks,
                                           const uint32_t *__restrict__ bkt_data,
                                           const uint32_t *__restrict__ bkt_len, uint32_t bkt_cap,
                                           uint32_t max_reps_per_b, uint32_t *__restrict__ rep_cnt,
                                           uint32_t *__restrict__ rep_upos, uint32_t *__restrict__ rep_hit_cnt) {
    SBN4_GPU_SHARED alignas(16) uint32_t sieve_u32[kBlockWords];

    const uint32_t blk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t blk_base = blk << 15u;
    const uint32_t g_lo = t ^ (t >> 1u);

    // 1. Vectorized 128-bit zero of 32 KB LDS block (STS.128 / ds_store_b128)
    {
        uint4 *s4 = reinterpret_cast<uint4 *>(sieve_u32);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t k = tid; k < kBlockWords / 4u; k += blockDim.x) s4[k] = z;
    }
    SBN4_GPU_SYNC();

    // 2a. Tier A0: tiny primes [spv_end .. tier_a1_start) (p < 256), 16 threads/prime (eliminates Warp-0 straggler!)
    if (spv_end < tier_a1_start) {
        const uint32_t lane16 = tid & 15u;
        const uint32_t p_grp = tid >> 4u;
        const uint32_t stride_p = blockDim.x >> 4u;
        for (uint32_t i = spv_end + p_grp; i < tier_a1_start; i += stride_p) {
            const uint32_t p = fb_prime[i];
            uint32_t off1 = 0u, off2 = 0u;
            if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                       off2)) {
                continue;
            }
            const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
            const uint32_t step16 = p << 4u;
            for (uint32_t pos = off1 + lane16 * p; pos < kBlockSize; pos += step16) k3_lds_add_byte(sieve_u32, pos, lp);
            for (uint32_t pos = off2 + lane16 * p; pos < kBlockSize; pos += step16) k3_lds_add_byte(sieve_u32, pos, lp);
        }
    }

    // 2b. Tier A1: small primes [tier_a1_start .. tier_b_start) (256 <= p < 1024), 4 threads/prime
    {
        const uint32_t lane4 = tid & 3u;
        const uint32_t p_grp = tid >> 2u;
        const uint32_t stride_p = blockDim.x >> 2u;
        for (uint32_t i = tier_a1_start + p_grp; i < tier_b_start; i += stride_p) {
            const uint32_t p = fb_prime[i];
            uint32_t off1 = 0u, off2 = 0u;
            if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                       off2)) {
                continue;
            }
            const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
            const uint32_t step4 = p << 2u;
            for (uint32_t pos = off1 + lane4 * p; pos < kBlockSize; pos += step4) k3_lds_add_byte(sieve_u32, pos, lp);
            for (uint32_t pos = off2 + lane4 * p; pos < kBlockSize; pos += step4) k3_lds_add_byte(sieve_u32, pos, lp);
        }
    }

    // 3a. Tier B0: [tier_b_start .. tier_b1_start) (1024 <= p < 4096), 2 threads/prime
    {
        const uint32_t lane2 = tid & 1u;
        const uint32_t p_grp = tid >> 1u;
        const uint32_t stride_p = blockDim.x >> 1u;
        for (uint32_t i = tier_b_start + p_grp; i < tier_b1_start; i += stride_p) {
            const uint32_t p = fb_prime[i];
            uint32_t off1 = 0u, off2 = 0u;
            if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                       off2)) {
                continue;
            }
            const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
            const uint32_t step2 = p << 1u;
            for (uint32_t pos = off1 + lane2 * p; pos < kBlockSize; pos += step2) k3_lds_add_byte(sieve_u32, pos, lp);
            for (uint32_t pos = off2 + lane2 * p; pos < kBlockSize; pos += step2) k3_lds_add_byte(sieve_u32, pos, lp);
        }
    }

    // 3b. Tier B1: [tier_b1_start .. tier_c_start) (4096 <= p < 32768), 1 thread/prime
    for (uint32_t i = tier_b1_start + tid; i < tier_c_start; i += blockDim.x) {
        const uint32_t p = fb_prime[i];
        uint32_t off1 = 0u, off2 = 0u;
        if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                   off2)) {
            continue;
        }
        const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
        for (uint32_t pos = off1; pos < kBlockSize; pos += p) k3_lds_add_byte(sieve_u32, pos, lp);
        for (uint32_t pos = off2; pos < kBlockSize; pos += p) k3_lds_add_byte(sieve_u32, pos, lp);
    }

    // 4. Tier C: [tier_c_start .. med_end_gpu) (32768 <= p < med_cut), zero-loop <= 1 hit/root
    for (uint32_t i = tier_c_start + tid; i < med_end_gpu; i += blockDim.x) {
        const uint32_t p = fb_prime[i];
        uint32_t off1 = 0u, off2 = 0u;
        if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                   off2)) {
            continue;
        }
        const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
        if (off1 < kBlockSize) k3_lds_add_byte(sieve_u32, off1, lp);
        if (off2 < kBlockSize) k3_lds_add_byte(sieve_u32, off2, lp);
    }

    // 5. Large-prime bucket drain [med_end_gpu .. fb_size) via 128-bit `uint4` vectorized loads (4x ILP!)
    if (med_end_gpu < fb_size) {
        uint32_t blen = bkt_len[static_cast<size_t>(t) * num_blocks + blk];
        if (blen > bkt_cap) blen = bkt_cap;
        const uint32_t *__restrict__ bptr = bkt_data + (static_cast<size_t>(t) * num_blocks + blk) * bkt_cap;
        if ((bkt_cap & 3u) == 0u) {
            const uint32_t blen4 = blen >> 2u;
            const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
            for (uint32_t k = tid; k < blen4; k += blockDim.x) {
                const uint4 v = bptr4[k];
                k3_lds_add_byte(sieve_u32, v.x & 0x7fffu, v.x >> 24u);
                k3_lds_add_byte(sieve_u32, v.y & 0x7fffu, v.y >> 24u);
                k3_lds_add_byte(sieve_u32, v.z & 0x7fffu, v.z >> 24u);
                k3_lds_add_byte(sieve_u32, v.w & 0x7fffu, v.w >> 24u);
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += blockDim.x) {
                const uint32_t e = bptr[k];
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, e >> 24u);
            }
        } else {
            for (uint32_t k = tid; k < blen; k += blockDim.x) {
                const uint32_t e = bptr[k];
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, e >> 24u);
            }
        }
    }
    SBN4_GPU_SYNC();

    // 6. Exact 4-byte SWAR threshold scan over 32 KB block (supports any thresh in [1..255], zero byte-carry!)
    const uint8_t thresh = fb_block_thresh[blk];
    auto emit_word = [&](uint32_t wi, uint32_t w) {
        const uint32_t word_base = blk_base + (wi << 2u);
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint8_t val = static_cast<uint8_t>((w >> (b << 3u)) & 0xffu);
            if (val >= thresh) {
                const uint32_t slot = atomicAdd(&rep_cnt[t], 1u);
                if (slot < max_reps_per_b) {
                    const uint32_t out_idx = t * max_reps_per_b + slot;
                    rep_upos[out_idx] = word_base + b;
                    rep_hit_cnt[out_idx] = 0u;
                }
            }
        }
    };

    if (thresh <= 128u) {
        const uint32_t add_mask = static_cast<uint32_t>(128u - thresh) * 0x01010101u;
        for (uint32_t wi = tid; wi < kBlockWords; wi += blockDim.x) {
            const uint32_t w = sieve_u32[wi];
            if (((w | ((w & 0x7f7f7f7fu) + add_mask)) & 0x80808080u) != 0u) emit_word(wi, w);
        }
    } else {
        const uint32_t add_mask = static_cast<uint32_t>(256u - thresh) * 0x01010101u;
        for (uint32_t wi = tid; wi < kBlockWords; wi += blockDim.x) {
            const uint32_t w = sieve_u32[wi];
            const uint32_t hi = w & 0x80808080u;
            if (hi != 0u && ((((w & 0x7f7f7f7fu) + add_mask) & hi) != 0u)) emit_word(wi, w);
        }
    }
}

// ============================================================================
// K3 Fast (RDNA3.5 + Ada): 32 KB EXACT LDS Block Sieve at blockDim.x = 512
//   - 32 waves/WGP on gfx1151 (EXACT 32,768 B LDS) & 3 CTAs/SM (100% occupancy) on Ada sm_89!
//   - Reads K0c L2-resident `d_med_roots16/hi` + `d_plog16` + `d_blk_rem16/32`: ZERO Gray-code, ZERO Barrett!
//   - Interleaved dual-root Tier A0/A1/B0/B1 + double-buffered `uint4` bucket drain (`vmcnt(1)`)
//   - Single-register `uint64_t my_mask` (2 VGPRs, lossless 64 B/thread) + `blk_n == 1/2` pure-register rescan
//     fast path (~95% of survivor blocks skip 4 KB LDS bitmap completely!) -> eliminates K4b!
// ============================================================================
SBN4_GPU_DEV uint32_t decode_bkt_logp(uint32_t rel_idx, const siqs_gpu_lp_lut &lut) noexcept {
    uint32_t lp = lut.base_lp;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        lp += (rel_idx >= lut.cut[k]) ? 1u : 0u;
    }
    return lp;
}

template <bool kBktHasFbIdx>
#if SBN4_GPU_CUDA
__launch_bounds__(512, 3)
#endif
SBN4_GPU_GLOBAL void k3_sieve_block_fast_kernel(
    const uint32_t *__restrict__ d_plog16, const uint16_t *__restrict__ d_blk_rem16,
    const uint32_t *__restrict__ d_med_roots16, const uint32_t *__restrict__ fb_prime,
    const uint8_t *__restrict__ fb_logp, const uint32_t *__restrict__ d_blk_rem32,
    const uint32_t *__restrict__ d_med_roots_hi, const uint8_t *__restrict__ fb_block_thresh, uint32_t spv_end,
    uint32_t tier_a1_start, uint32_t tier_b_start, uint32_t tier_b1_start, uint32_t tier_c_start,
    uint32_t tier_64k_end, uint32_t med_end_gpu, uint32_t fb_size, uint32_t med_stride, uint32_t hi_stride,
    uint32_t num_blocks, siqs_gpu_lp_lut lp_lut, const uint32_t *__restrict__ bkt_data,
    const uint32_t *__restrict__ bkt_len, uint32_t bkt_cap, uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
    uint32_t *__restrict__ rep_cnt, uint32_t *__restrict__ rep_upos, uint32_t *__restrict__ rep_hit_cnt,
    uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t kThreads = 512u;
    SBN4_GPU_SHARED alignas(16) uint32_t sieve_u32[kBlockWords];

    const uint32_t blk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t blk_base = blk << 15u;

    // 1. Vectorized 128-bit zero of 32 KB LDS block (4 STS.128 / ds_store_b128 per thread at kThreads=512)
    {
        uint4 *s4 = reinterpret_cast<uint4 *>(sieve_u32);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t k = tid; k < kBlockWords / 4u; k += kThreads) s4[k] = z;
    }
    SBN4_GPU_SYNC();

    const uint32_t *__restrict__ mroots = d_med_roots16 + static_cast<size_t>(t) * med_stride;
    const uint16_t *__restrict__ brem = d_blk_rem16 + static_cast<size_t>(blk) * med_stride;

    auto get_off16 = [&](uint32_t i, uint32_t &p, uint32_t &lp, uint32_t &o1, uint32_t &o2) noexcept -> bool {
        const uint32_t rr = mroots[i];
        if (rr == kDisabledRoot) return false;
        const uint32_t pl = d_plog16[i];
        p = pl & 0xffffu;
        lp = pl >> 16u;
        o1 = rr & 0xffffu;
        o2 = rr >> 16u;
        if (blk != 0u) {
            const uint32_t rem = static_cast<uint32_t>(brem[i]);
            o1 = (o1 >= rem) ? (o1 - rem) : (o1 + p - rem);
            o2 = (o2 >= rem) ? (o2 - rem) : (o2 + p - rem);
        }
        return true;
    };

    // 2a. Tier A0: tiny primes [spv_end .. tier_a1_start) (p < 256)
    // HIP Wave32: 32 thr/prime (uniform SGPR loads); CUDA Ada: 16 thr/prime (32 primes/iter = 1 iter!)
    if (spv_end < tier_a1_start) {
#if SBN4_GPU_CUDA
        constexpr uint32_t kShift = 4u;
#else
        constexpr uint32_t kShift = 5u;
#endif
        constexpr uint32_t stride_p = kThreads >> kShift;
        const uint32_t lane_g = tid & ((1u << kShift) - 1u);
        const uint32_t p_grp = tid >> kShift;
        for (uint32_t i = spv_end + p_grp; i < tier_a1_start; i += stride_p) {
            uint32_t p, lp, o1, o2;
            if (!get_off16(i, p, lp, o1, o2)) continue;
            const uint32_t step = p << kShift;
            uint32_t p1 = o1 + lane_g * p;
            uint32_t p2 = o2 + lane_g * p;
            while (p1 < kBlockSize && p2 < kBlockSize) {
                k3_lds_add_byte(sieve_u32, p1, lp);
                k3_lds_add_byte(sieve_u32, p2, lp);
                p1 += step;
                p2 += step;
            }
            if (p1 < kBlockSize) k3_lds_add_byte(sieve_u32, p1, lp);
            if (p2 < kBlockSize) k3_lds_add_byte(sieve_u32, p2, lp);
        }
    }

    // 2b. Tier A1: small primes [tier_a1_start .. tier_b_start) (256 <= p < 1024), 8 threads/prime (64 primes/iter)
    {
        constexpr uint32_t kShift = 3u;
        constexpr uint32_t stride_p = kThreads >> kShift;
        const uint32_t lane_g = tid & 7u;
        const uint32_t p_grp = tid >> kShift;
        for (uint32_t i = tier_a1_start + p_grp; i < tier_b_start; i += stride_p) {
            uint32_t p, lp, o1, o2;
            if (!get_off16(i, p, lp, o1, o2)) continue;
            const uint32_t step = p << kShift;
            uint32_t p1 = o1 + lane_g * p;
            uint32_t p2 = o2 + lane_g * p;
            while (p1 < kBlockSize && p2 < kBlockSize) {
                k3_lds_add_byte(sieve_u32, p1, lp);
                k3_lds_add_byte(sieve_u32, p2, lp);
                p1 += step;
                p2 += step;
            }
            if (p1 < kBlockSize) k3_lds_add_byte(sieve_u32, p1, lp);
            if (p2 < kBlockSize) k3_lds_add_byte(sieve_u32, p2, lp);
        }
    }

    // 3a. Tier B0: [tier_b_start .. tier_b1_start) (1024 <= p < 4096), 4 threads/prime (128 primes/iter -> balanced wave!)
    {
        constexpr uint32_t kShift = 2u;
        constexpr uint32_t stride_p = kThreads >> kShift;
        const uint32_t lane_g = tid & 3u;
        const uint32_t p_grp = tid >> kShift;
        for (uint32_t i = tier_b_start + p_grp; i < tier_b1_start; i += stride_p) {
            uint32_t p, lp, o1, o2;
            if (!get_off16(i, p, lp, o1, o2)) continue;
            const uint32_t step = p << kShift;
            uint32_t p1 = o1 + lane_g * p;
            uint32_t p2 = o2 + lane_g * p;
            while (p1 < kBlockSize && p2 < kBlockSize) {
                k3_lds_add_byte(sieve_u32, p1, lp);
                k3_lds_add_byte(sieve_u32, p2, lp);
                p1 += step;
                p2 += step;
            }
            if (p1 < kBlockSize) k3_lds_add_byte(sieve_u32, p1, lp);
            if (p2 < kBlockSize) k3_lds_add_byte(sieve_u32, p2, lp);
        }
    }

    // 3b. Tier B1: [tier_b1_start .. tier_c_start) (4096 <= p < 32768), 1 thread/prime
    for (uint32_t i = tier_b1_start + tid; i < tier_c_start; i += kThreads) {
        uint32_t p, lp, o1, o2;
        if (!get_off16(i, p, lp, o1, o2)) continue;
        uint32_t p1 = o1;
        uint32_t p2 = o2;
        while (p1 < kBlockSize && p2 < kBlockSize) {
            k3_lds_add_byte(sieve_u32, p1, lp);
            k3_lds_add_byte(sieve_u32, p2, lp);
            p1 += p;
            p2 += p;
        }
        if (p1 < kBlockSize) k3_lds_add_byte(sieve_u32, p1, lp);
        if (p2 < kBlockSize) k3_lds_add_byte(sieve_u32, p2, lp);
    }

    // 4a. Tier C0: [tier_c_start .. tier_64k_end) (32768 <= p < 65536), zero-loop <= 1 hit/root
    for (uint32_t i = tier_c_start + tid; i < tier_64k_end; i += kThreads) {
        uint32_t p, lp, o1, o2;
        if (!get_off16(i, p, lp, o1, o2)) continue;
        if (o1 < kBlockSize) k3_lds_add_byte(sieve_u32, o1, lp);
        if (o2 < kBlockSize) k3_lds_add_byte(sieve_u32, o2, lp);
    }

    // 4b. Tier C1: [tier_64k_end .. med_end_gpu) (65536 <= p < med_cut), zero-loop <= 1 hit/root
    if (tier_64k_end < med_end_gpu) {
        const uint2 *__restrict__ mroots_hi =
            reinterpret_cast<const uint2 *>(d_med_roots_hi) + static_cast<size_t>(t) * hi_stride;
        const uint32_t *__restrict__ brem32 = d_blk_rem32 + static_cast<size_t>(blk) * hi_stride;
        for (uint32_t i = tier_64k_end + tid; i < med_end_gpu; i += kThreads) {
            const uint32_t hi_i = i - tier_64k_end;
            const uint2 rr = mroots_hi[hi_i];
            if (rr.x == kDisabledRoot) continue;
            uint32_t r1 = rr.x;
            uint32_t r2 = rr.y;
            const uint32_t p = fb_prime[i];
            if (blk != 0u) {
                const uint32_t rem = brem32[hi_i];
                r1 = (r1 >= rem) ? (r1 - rem) : (r1 + p - rem);
                r2 = (r2 >= rem) ? (r2 - rem) : (r2 + p - rem);
            }
            const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
            if (r1 < kBlockSize) k3_lds_add_byte(sieve_u32, r1, lp);
            if (r2 < kBlockSize) k3_lds_add_byte(sieve_u32, r2, lp);
        }
    }

    // 5. Large-prime bucket drain [med_end_gpu .. fb_size) via double-buffered `uint4` loads (`vmcnt(1)`)
    uint32_t blen = 0u;
    const uint32_t *__restrict__ bptr = nullptr;
    if (med_end_gpu < fb_size) {
        blen = bkt_len[static_cast<size_t>(t) * num_blocks + blk];
        if (blen > bkt_cap) blen = bkt_cap;
        bptr = bkt_data + (static_cast<size_t>(t) * num_blocks + blk) * bkt_cap;

        auto drain1 = [&](uint32_t e) {
            if constexpr (kBktHasFbIdx) {
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, decode_bkt_logp(e >> 15u, lp_lut));
            } else {
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, e >> 24u);
            }
        };
        auto drain4 = [&](uint4 v) {
            drain1(v.x);
            drain1(v.y);
            drain1(v.z);
            drain1(v.w);
        };

        if ((bkt_cap & 3u) == 0u) {
            const uint32_t blen4 = blen >> 2u;
            const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
            if (tid < blen4) {
                uint4 cur = bptr4[tid];
                for (uint32_t kn = tid + kThreads; kn < blen4; kn += kThreads) {
                    const uint4 nxt = bptr4[kn];
                    drain4(cur);
                    cur = nxt;
                }
                drain4(cur);
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                drain1(bptr[k]);
            }
        } else {
            for (uint32_t k = tid; k < blen; k += kThreads) {
                drain1(bptr[k]);
            }
        }
    }
    SBN4_GPU_SYNC();

    // 6. Compact 128-bit `uint4` (`ds_load_b128` / `LDS.128`) exact SWAR threshold scan (4 iters/thread at kThreads=512!)
    const uint32_t thresh = static_cast<uint32_t>(fb_block_thresh[blk]);
    const bool le128 = (thresh <= 128u);
    const uint32_t add_mask = (le128 ? (128u - thresh) : (256u - thresh)) * 0x01010101u;
    auto swar_mask = [le128, add_mask](uint32_t w) noexcept -> uint32_t {
        if (le128) return (w | ((w & 0x7f7f7f7fu) + add_mask)) & 0x80808080u;
        const uint32_t hi = w & 0x80808080u;
        return ((w & 0x7f7f7f7fu) + add_mask) & hi;
    };

    const uint4 *s4 = reinterpret_cast<const uint4 *>(sieve_u32);
    if constexpr (!kBktHasFbIdx) {
        auto emit_mask = [&](uint32_t wi, uint32_t mask) {
            const uint32_t word_off = wi << 2u;
            while (mask != 0u) {
                const uint32_t bit = ctz32(mask);
                mask &= mask - 1u;
                const uint32_t off = word_off + (bit >> 3u);
                const uint32_t slot = atomicAdd(&rep_cnt[t], 1u);
                if (slot < max_reps_per_b) {
                    const uint32_t out_idx = t * max_reps_per_b + slot;
                    rep_upos[out_idx] = blk_base + off;
                    rep_hit_cnt[out_idx] = 0u;
                }
            }
        };
        for (uint32_t k = tid; k < kBlockWords / 4u; k += kThreads) {
            const uint4 v = s4[k];
            const uint32_t m0 = swar_mask(v.x);
            const uint32_t m1 = swar_mask(v.y);
            const uint32_t m2 = swar_mask(v.z);
            const uint32_t m3 = swar_mask(v.w);
            if ((m0 | m1 | m2 | m3) != 0u) {
                const uint32_t wi0 = k << 2u;
                if (m0 != 0u) emit_mask(wi0, m0);
                if (m1 != 0u) emit_mask(wi0 + 1u, m1);
                if (m2 != 0u) emit_mask(wi0 + 2u, m2);
                if (m3 != 0u) emit_mask(wi0 + 3u, m3);
            }
        }
    } else {
        // 6b+7. Zero-extra-LDS survivor capture (`uint64_t my_mask` = 2 VGPRs, lossless 64 B/thread) +
        //       L2-hot inline large-prime bucket rescan (`blk_n == 1/2` pure-register fast path skips 4 KB
        //       bitmap on ~95% of survivor blocks; 4 KB LDS bitmap used ONLY when `blk_n >= 3`!).
        uint64_t my_mask = 0ull;
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint4 v = s4[tid + it * kThreads];
            const uint32_t m0 = swar_mask(v.x);
            const uint32_t m1 = swar_mask(v.y);
            const uint32_t m2 = swar_mask(v.z);
            const uint32_t m3 = swar_mask(v.w);
            if ((m0 | m1 | m2 | m3) != 0u) {
                // Pack 4 high-bit flags {7,15,23,31} into low 4 bits {0,1,2,3} via exact carry-free multiply!
                const uint32_t b16 = ((m0 * 0x00204081u) >> 28u) |
                                     (((m1 * 0x00204081u) >> 28u) << 4u) |
                                     (((m2 * 0x00204081u) >> 28u) << 8u) |
                                     (((m3 * 0x00204081u) >> 28u) << 12u);
                my_mask |= (static_cast<uint64_t>(b16) << (it << 4u));
            }
        }

        if (blen == 0u) {
            // No large-prime bucket for this block: emit survivors directly with ZERO extra barriers!
            uint64_t bits = my_mask;
            while (bits != 0ull) {
                const uint32_t bpos = ctz64(bits);
                bits &= bits - 1ull;
                const uint32_t it = bpos >> 4u;
                const uint32_t off = ((tid + it * kThreads) << 4u) | (bpos & 15u);
                const uint32_t slot = atomicAdd(&rep_cnt[t], 1u);
                if (slot < max_reps_per_b) {
                    const uint32_t out_idx = t * max_reps_per_b + slot;
                    rep_upos[out_idx] = blk_base + off;
                    rep_hit_cnt[out_idx] = 0u;
                }
            }
            return;
        }

#if SBN4_GPU_CUDA
        // Hardware BAR.RED.POPC (0 bytes SMEM on Ada!): exits ~60% empty blocks in 1 barrier!
        if (__syncthreads_count(my_mask != 0ull ? 1 : 0) == 0) return;
        if (tid == 0u) sieve_u32[1024u] = 0u;
        SBN4_GPU_SYNC();
#else
        // Zero-extra-LDS barrier on ROCm (avoids 256 B hidden LDS from __syncthreads_count -> exact 32,768 B!)
        SBN4_GPU_SYNC();
        if (tid == 0u) sieve_u32[1024u] = 0u;
        SBN4_GPU_SYNC();
#endif

        if (my_mask != 0ull) {
            uint64_t bits = my_mask;
            while (bits != 0ull) {
                const uint32_t bpos = ctz64(bits);
                bits &= bits - 1ull;
                const uint32_t it = bpos >> 4u;
                const uint32_t off = ((tid + it * kThreads) << 4u) | (bpos & 15u);
                const uint32_t slot = atomicAdd(&rep_cnt[t], 1u);
                if (slot < max_reps_per_b) {
                    const uint32_t out_idx = t * max_reps_per_b + slot;
                    rep_upos[out_idx] = blk_base + off;
                    rep_hit_cnt[out_idx] = 0u;
                    const uint32_t bs = atomicAdd(&sieve_u32[1024u], 1u);
                    if (bs < 7167u) sieve_u32[1025u + bs] = (slot << 15u) | off;
                }
            }
        }
        SBN4_GPU_SYNC();

        const uint32_t blk_n = sieve_u32[1024u];
        if (blk_n == 0u) return;

        auto emit_hit = [&](uint32_t ridx, uint32_t fb_idx) noexcept {
            const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
            if (hslot < max_hits_per_rep) {
                rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = fb_idx;
            }
        };

        const uint32_t blen4 = ((bkt_cap & 3u) == 0u) ? (blen >> 2u) : 0u;
        const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);

        if (blk_n == 1u) {
            // Fast path (~75% of survivor blocks on c100_0): pure 1-register compare, ZERO LDS bitmap work!
            const uint32_t pk0 = sieve_u32[1025u];
            const uint32_t off0 = pk0 & 0x7fffu;
            const uint32_t ridx0 = t * max_reps_per_b + (pk0 >> 15u);
            auto chk1_4 = [&](uint4 v) {
                const bool hx = ((v.x & 0x7fffu) == off0);
                const bool hy = ((v.y & 0x7fffu) == off0);
                const bool hz = ((v.z & 0x7fffu) == off0);
                const bool hw = ((v.w & 0x7fffu) == off0);
                if (hx | hy | hz | hw) {
                    if (hx) emit_hit(ridx0, med_end_gpu + (v.x >> 15u));
                    if (hy) emit_hit(ridx0, med_end_gpu + (v.y >> 15u));
                    if (hz) emit_hit(ridx0, med_end_gpu + (v.z >> 15u));
                    if (hw) emit_hit(ridx0, med_end_gpu + (v.w >> 15u));
                }
            };
            if (tid < blen4) {
                uint4 cur = bptr4[tid];
                for (uint32_t kn = tid + kThreads; kn < blen4; kn += kThreads) {
                    const uint4 nxt = bptr4[kn];
                    chk1_4(cur);
                    cur = nxt;
                }
                chk1_4(cur);
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                const uint32_t e = bptr[k];
                if ((e & 0x7fffu) == off0) emit_hit(ridx0, med_end_gpu + (e >> 15u));
            }
        } else if (blk_n == 2u) {
            // Fast path (~20% of survivor blocks on c100_0): pure 2-register compare, ZERO LDS bitmap work!
            const uint32_t pk0 = sieve_u32[1025u];
            const uint32_t pk1 = sieve_u32[1026u];
            const uint32_t off0 = pk0 & 0x7fffu;
            const uint32_t off1 = pk1 & 0x7fffu;
            const uint32_t ridx0 = t * max_reps_per_b + (pk0 >> 15u);
            const uint32_t ridx1 = t * max_reps_per_b + (pk1 >> 15u);
            auto chk2_1 = [&](uint32_t e) {
                const uint32_t pos = e & 0x7fffu;
                if (pos == off0) emit_hit(ridx0, med_end_gpu + (e >> 15u));
                else if (pos == off1) emit_hit(ridx1, med_end_gpu + (e >> 15u));
            };
            auto chk2_4 = [&](uint4 v) {
                const uint32_t px = v.x & 0x7fffu, py = v.y & 0x7fffu, pz = v.z & 0x7fffu, pw = v.w & 0x7fffu;
                if ((px == off0) | (px == off1) | (py == off0) | (py == off1) |
                    (pz == off0) | (pz == off1) | (pw == off0) | (pw == off1)) {
                    chk2_1(v.x);
                    chk2_1(v.y);
                    chk2_1(v.z);
                    chk2_1(v.w);
                }
            };
            if (tid < blen4) {
                uint4 cur = bptr4[tid];
                for (uint32_t kn = tid + kThreads; kn < blen4; kn += kThreads) {
                    const uint4 nxt = bptr4[kn];
                    chk2_4(cur);
                    cur = nxt;
                }
                chk2_4(cur);
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) chk2_1(bptr[k]);
        } else {
            // General path (blk_n >= 3, ~5% of survivor blocks): 4 KB exact 32768-bit bitmap in `sieve_u32[0..1023]`
            if (tid < 256u) {
                reinterpret_cast<uint4 *>(sieve_u32)[tid] = make_uint4(0u, 0u, 0u, 0u);
            }
            SBN4_GPU_SYNC();
            const uint32_t capped_n = (blk_n < 7167u) ? blk_n : 7167u;
            for (uint32_t j = tid; j < capped_n; j += kThreads) {
                const uint32_t off = sieve_u32[1025u + j] & 0x7fffu;
                atomicOr(&sieve_u32[off >> 5u], 1u << (off & 31u));
            }
            SBN4_GPU_SYNC();

            auto chk_bm = [&](uint32_t e) {
                const uint32_t pos = e & 0x7fffu;
                if ((sieve_u32[pos >> 5u] & (1u << (pos & 31u))) != 0u) {
                    const uint32_t fb_idx = med_end_gpu + (e >> 15u);
                    for (uint32_t j = 0u; j < capped_n; ++j) {
                        const uint32_t pk = sieve_u32[1025u + j];
                        if ((pk & 0x7fffu) == pos) {
                            emit_hit(t * max_reps_per_b + (pk >> 15u), fb_idx);
                            break;
                        }
                    }
                }
            };
            auto chk_bm4 = [&](uint4 v) {
                chk_bm(v.x);
                chk_bm(v.y);
                chk_bm(v.z);
                chk_bm(v.w);
            };
            if (tid < blen4) {
                uint4 cur = bptr4[tid];
                for (uint32_t kn = tid + kThreads; kn < blen4; kn += kThreads) {
                    const uint4 nxt = bptr4[kn];
                    chk_bm4(cur);
                    cur = nxt;
                }
                chk_bm4(cur);
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) chk_bm(bptr[k]);
        }
    }
}

// ============================================================================
// K4a Fast: Zero-Division Hensel Resieve for ALL medium primes [1 .. med_end_gpu)
// Reads K0c L2-resident `d_med_roots16/hi` directly -> ZERO Gray-code, ZERO b_ainv loads!
// When `bkt_has_fb_idx == true`, K3 inline resieve covers `[med_end_gpu .. fb_size)` so K4b is 100% SKIPPED!
// ============================================================================
SBN4_GPU_GLOBAL void k4a_resieve_med_fast_kernel(
    const uint32_t *__restrict__ fb_prime, const uint32_t *__restrict__ fb_pinv32,
    const uint32_t *__restrict__ fb_qmax32, const uint32_t *__restrict__ d_med_roots16,
    const uint32_t *__restrict__ d_med_roots_hi, uint32_t tier_64k_end, uint32_t med_end_gpu, uint32_t med_stride,
    uint32_t hi_stride, uint32_t max_reps_per_b, uint32_t max_hits_per_rep, const uint32_t *__restrict__ rep_cnt,
    const uint32_t *__restrict__ rep_upos, uint32_t *__restrict__ rep_hit_cnt, uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t kTile = 512u;
    SBN4_GPU_SHARED alignas(16) uint32_t s_upos[kTile];

    const uint32_t t = blockIdx.y;
    uint32_t cnt = rep_cnt[t];
    if (cnt == 0u) return;
    if (cnt > max_reps_per_b) cnt = max_reps_per_b;

    const uint32_t tid = threadIdx.x;
    const uint32_t i = 1u + blockIdx.x * blockDim.x + tid;
    bool active = (i < med_end_gpu);

    uint32_t pr1 = 0u, pr2 = 0u, pinv32 = 1u, qmax32 = 0u;
    if (active) {
        uint32_t r1 = kDisabledRoot, r2 = kDisabledRoot;
        if (i < tier_64k_end) {
            const uint32_t rr = d_med_roots16[static_cast<size_t>(t) * med_stride + i];
            if (rr != kDisabledRoot) {
                r1 = rr & 0xffffu;
                r2 = rr >> 16u;
            }
        } else {
            const uint2 rr =
                reinterpret_cast<const uint2 *>(d_med_roots_hi)[static_cast<size_t>(t) * hi_stride + (i - tier_64k_end)];
            r1 = rr.x;
            r2 = rr.y;
        }
        if (r1 == kDisabledRoot) {
            active = false;
        } else {
            const uint32_t p = fb_prime[i];
            pinv32 = fb_pinv32[i];
            qmax32 = fb_qmax32[i];
            pr1 = p - r1;
            pr2 = p - r2;
        }
    }

    auto hit1 = [pr1, pr2, pinv32, qmax32](uint32_t u) noexcept -> uint32_t {
        return static_cast<uint32_t>(((u + pr1) * pinv32) <= qmax32) |
               static_cast<uint32_t>(((u + pr2) * pinv32) <= qmax32);
    };
    auto emit_hit = [&](uint32_t ridx) {
        const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
        if (hslot < max_hits_per_rep) {
            rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = i;
        }
    };

    for (uint32_t base = 0u; base < cnt; base += kTile) {
        const uint32_t tile_n = (cnt - base < kTile) ? (cnt - base) : kTile;
        const uint32_t rep_row = t * max_reps_per_b + base;
        for (uint32_t k = tid; k < tile_n; k += blockDim.x) s_upos[k] = rep_upos[rep_row + k];
        SBN4_GPU_SYNC();

        if (active) {
            const uint32_t tile_n4 = tile_n >> 2u;
            const uint4 *s_upos4 = reinterpret_cast<const uint4 *>(s_upos);
            for (uint32_t k4 = 0u; k4 < tile_n4; ++k4) {
                const uint4 uv = s_upos4[k4];
                const uint32_t h0 = hit1(uv.x);
                const uint32_t h1 = hit1(uv.y);
                const uint32_t h2 = hit1(uv.z);
                const uint32_t h3 = hit1(uv.w);
                if ((h0 | h1 | h2 | h3) != 0u) {
                    const uint32_t r0 = rep_row + (k4 << 2u);
                    if (h0) emit_hit(r0);
                    if (h1) emit_hit(r0 + 1u);
                    if (h2) emit_hit(r0 + 2u);
                    if (h3) emit_hit(r0 + 3u);
                }
            }
            for (uint32_t k = tile_n4 << 2u; k < tile_n; ++k) {
                if (hit1(s_upos[k])) emit_hit(rep_row + k);
            }
        }
        SBN4_GPU_SYNC();
    }
}

// ============================================================================
// K4a: Exact Zero-Division Hensel Resieve for small/medium primes [1 .. tier_c_start) (p < 32768)
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k4a_resieve_small_kernel(const uint32_t *__restrict__ fb_prime,
                                              const uint32_t *__restrict__ fb_pinv32,
                                              const uint32_t *__restrict__ fb_qmax32,
                                              const uint32_t *__restrict__ soln1,
                                              const uint32_t *__restrict__ soln2,
                                              const uint32_t *__restrict__ b_ainv, uint32_t tier_c_start,
                                              uint32_t fb_stride, uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
                                              const uint32_t *__restrict__ rep_cnt,
                                              const uint32_t *__restrict__ rep_upos,
                                              uint32_t *__restrict__ rep_hit_cnt,
                                              uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t kTile = 512u;
    SBN4_GPU_SHARED uint32_t s_upos[kTile];

    const uint32_t t = blockIdx.y;
    uint32_t cnt = rep_cnt[t];
    if (cnt == 0u) return;
    if (cnt > max_reps_per_b) cnt = max_reps_per_b;

    const uint32_t tid = threadIdx.x;
    const uint32_t i = 1u + blockIdx.x * blockDim.x + tid;
    const bool active = (i < tier_c_start) && (soln1[i] != kDisabledRoot);

    uint32_t pr1 = 0u, pr2 = 0u, pinv32 = 1u, qmax32 = 0u;
    if (active) {
        const uint32_t p = fb_prime[i];
        pinv32 = fb_pinv32[i];
        qmax32 = fb_qmax32[i];
        uint32_t r1 = soln1[i];
        uint32_t r2 = soln2[i];
        const uint32_t g_lo = t ^ (t >> 1u);
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            if ((g_lo & (1u << bit)) != 0u) {
                const uint32_t d = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
                r1 += d;
                if (r1 >= p) r1 -= p;
                r2 += d;
                if (r2 >= p) r2 -= p;
            }
        }
        pr1 = p - r1;
        pr2 = p - r2;
    }

    for (uint32_t base = 0u; base < cnt; base += kTile) {
        const uint32_t tile_n = (cnt - base < kTile) ? (cnt - base) : kTile;
        const uint32_t rep_row = t * max_reps_per_b + base;
        for (uint32_t k = tid; k < tile_n; k += blockDim.x) s_upos[k] = rep_upos[rep_row + k];
        SBN4_GPU_SYNC();

        if (active) {
            for (uint32_t k = 0u; k < tile_n; ++k) {
                const uint32_t u = s_upos[k];
                if (((u + pr1) * pinv32) <= qmax32 || ((u + pr2) * pinv32) <= qmax32) {
                    const uint32_t ridx = rep_row + k;
                    const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
                    if (hslot < max_hits_per_rep) {
                        rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = i;
                    }
                }
            }
        }
        SBN4_GPU_SYNC();
    }
}

// ============================================================================
// K4b: O(1) Direct-Packed 8 KB Sparse-Clear LDS Hash-Table Resieve for ALL primes >= 32768
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k4b_resieve_large_bloom_kernel(const uint32_t *__restrict__ fb_prime,
                                                    const uint32_t *__restrict__ soln1,
                                                    const uint32_t *__restrict__ soln2,
                                                    const uint32_t *__restrict__ b_ainv, uint32_t tier_c_start,
                                                    uint32_t fb_size, uint32_t fb_stride, uint32_t total_len,
                                                    uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
                                                    const uint32_t *__restrict__ rep_cnt,
                                                    const uint32_t *__restrict__ rep_upos,
                                                    uint32_t *__restrict__ rep_hit_cnt,
                                                    uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    constexpr uint32_t kTile = 254u;
    constexpr uint32_t kHtSize = 2048u;
    constexpr uint32_t kHtMask = kHtSize - 1u;
    SBN4_GPU_SHARED uint32_t s_ht[kHtSize];
    SBN4_GPU_SHARED uint16_t s_used[kTile];

    const uint32_t tid = threadIdx.x;
    const uint32_t i = tier_c_start + blockIdx.x * blockDim.x + tid;
    const bool active = (i < fb_size) && (soln1[i] != kDisabledRoot);

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t t_hi = t_lo + t_per_wg;

    for (uint32_t s = tid; s < kHtSize; s += blockDim.x) s_ht[s] = 0xffffffffu;

    uint32_t p = total_len;
    uint32_t r1 = total_len;
    uint32_t r2 = total_len;
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = 0u;

    if (active) {
        p = fb_prime[i];
        r1 = soln1[i];
        r2 = soln2[i];
#pragma unroll
        for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
            dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
        }
        if (t_lo != 0u) {
            const uint32_t g0 = t_lo ^ (t_lo >> 1u);
#pragma unroll
            for (uint32_t bit = 0u; bit < B_LOG; ++bit) {
                if ((g0 & (1u << bit)) != 0u) {
                    r1 += dv[bit];
                    if (r1 >= p) r1 -= p;
                    r2 += dv[bit];
                    if (r2 >= p) r2 -= p;
                }
            }
        }
    }
    SBN4_GPU_SYNC();

    for (uint32_t t = t_lo; t < t_hi; ++t) {
        uint32_t cnt = rep_cnt[t];
        if (cnt > max_reps_per_b) cnt = max_reps_per_b;

        for (uint32_t base = 0u; base < cnt; base += kTile) {
            const uint32_t tile_n = (cnt - base < kTile) ? (cnt - base) : kTile;
            const uint32_t rep_row = t * max_reps_per_b + base;

            for (uint32_t k = tid; k < tile_n; k += blockDim.x) {
                const uint32_t u = rep_upos[rep_row + k];
                const uint32_t entry = (k << 24u) | u;
                uint32_t h = (u ^ (u >> 11u)) & kHtMask;
                while (atomicCAS(&s_ht[h], 0xffffffffu, entry) != 0xffffffffu) h = (h + 1u) & kHtMask;
                s_used[k] = static_cast<uint16_t>(h);
            }
            SBN4_GPU_SYNC();

            if (active) {
                for (uint32_t pos = r1; pos < total_len; pos += p) {
                    uint32_t h = (pos ^ (pos >> 11u)) & kHtMask;
                    uint32_t e = s_ht[h];
                    while (e != 0xffffffffu) {
                        if ((e & 0x00ffffffu) == pos) {
                            const uint32_t ridx = rep_row + (e >> 24u);
                            const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
                            if (hslot < max_hits_per_rep) {
                                rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = i;
                            }
                            break;
                        }
                        h = (h + 1u) & kHtMask;
                        e = s_ht[h];
                    }
                }
                for (uint32_t pos = r2; pos < total_len; pos += p) {
                    uint32_t h = (pos ^ (pos >> 11u)) & kHtMask;
                    uint32_t e = s_ht[h];
                    while (e != 0xffffffffu) {
                        if ((e & 0x00ffffffu) == pos) {
                            const uint32_t ridx = rep_row + (e >> 24u);
                            const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
                            if (hslot < max_hits_per_rep) {
                                rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = i;
                            }
                            break;
                        }
                        h = (h + 1u) & kHtMask;
                        e = s_ht[h];
                    }
                }
            }
            SBN4_GPU_SYNC();

            for (uint32_t k = tid; k < tile_n; k += blockDim.x) s_ht[s_used[k]] = 0xffffffffu;
            SBN4_GPU_SYNC();
        }

        if (t + 1u < t_hi && active) {
            const uint32_t g_cur = t ^ (t >> 1u);
            const uint32_t g_nxt = (t + 1u) ^ ((t + 1u) >> 1u);
            const uint32_t bit = ctz32(g_cur ^ g_nxt);
            const uint32_t d = select_dv<B_LOG>(dv, bit);
            if (((g_nxt >> bit) & 1u) != 0u) {
                r1 += d;
                if (r1 >= p) r1 -= p;
                r2 += d;
                if (r2 >= p) r2 -= p;
            } else {
                r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
                r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
            }
        }
    }
}

// ============================================================================
// K6: GPU-Side Exact Multi-Limb Trial Division + Hurchalla-REDC 64-bit SPRP-2 Cofactor Filter
// Runs grid = (b_batch, 1), block = 64. Reconstructs cur_b ONCE per B-poly in LDS!
// Discards ~96% non-smooth survivors on GPU and appends ONLY valid relations (full/1LP/2LP/direct)
// directly into the persistent whole-A-poly GPU buffer -> ~100x less PCIe D2H traffic & 32-128x fewer syncs!
// ============================================================================
SBN4_GPU_DEV uint64_t gpu_binvert64(uint64_t a) noexcept {
    uint64_t x = a;
    x *= 2ull - a * x;
    x *= 2ull - a * x;
    x *= 2ull - a * x;
    x *= 2ull - a * x;
    x *= 2ull - a * x;
    return x;
}

// Hurchalla REDC for any odd 64-bit n >= 3 (exact, zero overflow, 2 muls).
SBN4_GPU_DEV uint64_t gpu_mont_mul64(uint64_t a, uint64_t b, uint64_t n, uint64_t ninv) noexcept {
    const uint64_t lo = a * b;
    const uint64_t hi = umulhi64(a, b);
    const uint64_t m = lo * ninv;
    const uint64_t m_hi = umulhi64(m, n);
    return (hi >= m_hi) ? (hi - m_hi) : (hi - m_hi + n);
}

// Exact 2^64 mod n for any odd n >= 3 without 64-bit hardware/software division (eliminates __udivdi3 & VGPR bloat!).
SBN4_GPU_DEV uint64_t gpu_r_mod_n64(uint64_t n) noexcept {
    const uint32_t lz = clz64(n);
    uint64_t r = 0ull - (n << lz);
    for (uint32_t k = lz; k-- > 0u;) {
        const uint64_t s = n << k;
        if (r >= s) r -= s;
    }
    return r;
}

// Exact base-2 strong probable prime test for odd n >= 3 (matches CPU is_sprp2_u64 bit-for-bit!).
SBN4_GPU_DEV bool gpu_is_sprp2_u64(uint64_t n) noexcept {
    if (n < 3ull || (n & 1ull) == 0ull) return n == 2ull;
    const uint64_t ninv = gpu_binvert64(n);
    const uint64_t one = gpu_r_mod_n64(n);
    const uint64_t neg_one = n - one;
    uint64_t d = n - 1ull;
    const uint32_t s = ctz64(d);
    d >>= s;
    const uint32_t top_bit = 63u - clz64(d);
    uint64_t x = (one >= neg_one) ? (one - neg_one) : (one + one);  // 2 * R mod n
    for (int b = static_cast<int>(top_bit) - 1; b >= 0; --b) {
        x = gpu_mont_mul64(x, x, n, ninv);
        if ((d >> static_cast<uint32_t>(b)) & 1ull) {
            const uint64_t nx = n - x;
            x = (x >= nx) ? (x - nx) : (x + x);
        }
    }
    if (x == one || x == neg_one) return true;
    for (uint32_t r = 1u; r < s; ++r) {
        x = gpu_mont_mul64(x, x, n, ninv);
        if (x == neg_one) return true;
    }
    return false;
}

SBN4_GPU_DEV uint32_t dev_strip(const uint64_t *a, uint32_t n) noexcept {
    while (n > 0u && a[n - 1u] == 0ull) --n;
    return n;
}

SBN4_GPU_DEV int dev_ucmp(const uint64_t *a, uint32_t na, const uint64_t *b, uint32_t nb) noexcept {
    na = dev_strip(a, na);
    nb = dev_strip(b, nb);
    if (na != nb) return na < nb ? -1 : 1;
    for (uint32_t i = na; i-- > 0u;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

SBN4_GPU_DEV uint32_t dev_uadd(uint64_t *r, const uint64_t *a, uint32_t na, const uint64_t *b, uint32_t nb,
                               uint32_t cap) noexcept {
    if (na < nb) {
        const uint64_t *tp = a;
        a = b;
        b = tp;
        const uint32_t tn = na;
        na = nb;
        nb = tn;
    }
    uint64_t carry = 0ull;
    uint32_t i = 0u;
    for (; i < nb && i < cap; ++i) {
        const uint64_t ai = a[i];
        const uint64_t bi = b[i];
        const uint64_t s1 = ai + bi;
        const uint64_t c1 = (s1 < ai) ? 1ull : 0ull;
        const uint64_t s2 = s1 + carry;
        const uint64_t c2 = (s2 < s1) ? 1ull : 0ull;
        r[i] = s2;
        carry = c1 + c2;
    }
    for (; i < na && i < cap; ++i) {
        const uint64_t ai = a[i];
        const uint64_t s = ai + carry;
        carry = (s < ai) ? 1ull : 0ull;
        r[i] = s;
    }
    if (carry && i < cap) r[i++] = carry;
    return dev_strip(r, i);
}

SBN4_GPU_DEV uint32_t dev_usub(uint64_t *r, const uint64_t *a, uint32_t na, const uint64_t *b, uint32_t nb) noexcept {
    uint64_t borrow = 0ull;
    uint32_t i = 0u;
    for (; i < nb; ++i) {
        const uint64_t ai = a[i];
        const uint64_t bi = b[i];
        const uint64_t d1 = ai - bi;
        const uint64_t b1 = (ai < bi) ? 1ull : 0ull;
        const uint64_t d2 = d1 - borrow;
        const uint64_t b2 = (d1 < borrow) ? 1ull : 0ull;
        r[i] = d2;
        borrow = b1 | b2;
    }
    for (; i < na; ++i) {
        const uint64_t ai = a[i];
        const uint64_t d = ai - borrow;
        borrow = (ai < borrow) ? 1ull : 0ull;
        r[i] = d;
    }
    return dev_strip(r, na);
}

SBN4_GPU_DEV uint32_t dev_umul_u64(uint64_t *r, const uint64_t *a, uint32_t na, uint64_t b, uint32_t cap) noexcept {
    na = dev_strip(a, na);
    if (na == 0u || b == 0ull) return 0u;
    uint64_t carry = 0ull;
    uint32_t i = 0u;
    for (; i < na && i < cap; ++i) {
        const uint64_t lo = a[i] * b;
        const uint64_t hi = umulhi64(a[i], b);
        const uint64_t s = lo + carry;
        const uint64_t c = (s < lo) ? 1ull : 0ull;
        r[i] = s;
        carry = hi + c;
    }
    if (carry && i < cap) r[i++] = carry;
    return dev_strip(r, i);
}

template <uint32_t kLimbs>
struct dev_sint {
    uint64_t d[kLimbs];
    uint32_t n;
    uint8_t neg;
};

template <uint32_t kLimbs>
SBN4_GPU_DEV void dev_sadd_inplace(dev_sint<kLimbs> &acc, const uint64_t *b, uint32_t bn, uint8_t bneg) noexcept {
    bn = dev_strip(b, bn);
    if (bn == 0u) return;
    if (acc.n == 0u) {
        for (uint32_t i = 0u; i < bn; ++i) acc.d[i] = b[i];
        acc.n = bn;
        acc.neg = bneg;
        return;
    }
    uint64_t tmp[kLimbs];
    if (acc.neg == bneg) {
        const uint32_t rn = dev_uadd(tmp, acc.d, acc.n, b, bn, kLimbs);
        for (uint32_t i = 0u; i < rn; ++i) acc.d[i] = tmp[i];
        acc.n = rn;
    } else {
        const int c = dev_ucmp(acc.d, acc.n, b, bn);
        if (c == 0) {
            acc.n = 0u;
            acc.neg = 0u;
        } else if (c > 0) {
            const uint32_t rn = dev_usub(tmp, acc.d, acc.n, b, bn);
            for (uint32_t i = 0u; i < rn; ++i) acc.d[i] = tmp[i];
            acc.n = rn;
        } else {
            const uint32_t rn = dev_usub(tmp, b, bn, acc.d, acc.n);
            for (uint32_t i = 0u; i < rn; ++i) acc.d[i] = tmp[i];
            acc.n = rn;
            acc.neg = bneg;
        }
    }
}

template <uint32_t kLimbs>
SBN4_GPU_DEV uint32_t dev_umul_sq(uint64_t *r, const uint64_t *a, uint32_t na) noexcept {
    constexpr uint32_t kProd = 2u * kLimbs;
    na = dev_strip(a, na);
    if (na == 0u) return 0u;
    const uint32_t rn = 2u * na;
    for (uint32_t i = 0u; i < rn && i < kProd; ++i) r[i] = 0ull;
    for (uint32_t i = 0u; i < na; ++i) {
        const uint64_t ai = a[i];
        uint64_t carry = 0ull;
        for (uint32_t j = 0u; j < na; ++j) {
            const uint64_t lo = ai * a[j];
            const uint64_t hi = umulhi64(ai, a[j]);
            const uint64_t s1 = r[i + j] + lo;
            const uint64_t c1 = (s1 < lo) ? 1ull : 0ull;
            const uint64_t s2 = s1 + carry;
            const uint64_t c2 = (s2 < s1) ? 1ull : 0ull;
            r[i + j] = s2;
            carry = hi + c1 + c2;
        }
        r[i + na] = carry;
    }
    return dev_strip(r, rn);
}

// 2-adic exact Hensel division q = rem / b for any odd b (nb >= 1) dividing rem. Mutates `rem` in-place!
template <uint32_t kLimbs>
SBN4_GPU_DEV uint32_t dev_udivexact_inplace(uint64_t *q, uint64_t *rem, uint32_t na, const uint64_t *b, uint32_t nb,
                                            uint64_t inv) noexcept {
    na = dev_strip(rem, na);
    nb = dev_strip(b, nb);
    if (na == 0u || nb == 0u || na < nb) return 0u;
    uint32_t qmax = na - nb + 1u;
    if (qmax > kLimbs) qmax = kLimbs;
    for (uint32_t i = 0u; i < qmax; ++i) {
        const uint64_t qi = rem[i] * inv;
        q[i] = qi;
        if (qi == 0ull) continue;
        uint64_t prod_carry = 0ull;
        uint64_t borrow = 0ull;
        for (uint32_t j = 0u; j < nb; ++j) {
            const uint64_t lo = qi * b[j];
            const uint64_t hi = umulhi64(qi, b[j]);
            const uint64_t plo = lo + prod_carry;
            const uint64_t pc = (plo < lo) ? 1ull : 0ull;
            prod_carry = hi + pc;
            const uint64_t ri = rem[i + j];
            const uint64_t d1 = ri - plo;
            const uint64_t b1 = (ri < plo) ? 1ull : 0ull;
            const uint64_t d2 = d1 - borrow;
            const uint64_t b2 = (d1 < borrow) ? 1ull : 0ull;
            rem[i + j] = d2;
            borrow = b1 | b2;
        }
        uint64_t top_sub = prod_carry + borrow;
        for (uint32_t j = i + nb; top_sub != 0ull && j < na; ++j) {
            const uint64_t ri = rem[j];
            rem[j] = ri - top_sub;
            top_sub = (ri < top_sub) ? 1ull : 0ull;
        }
    }
    return dev_strip(q, qmax);
}

template <uint32_t kLimbs, bool kWriteFacs>
SBN4_GPU_DEV void dev_divide_out_prime(uint64_t *q, uint32_t &qn, uint32_t p, uint32_t pinv32, uint32_t fb_idx,
                                       uint32_t *out_facs, uint16_t &fac_cnt) noexcept {
    const uint64_t p64 = static_cast<uint64_t>(p);
    const uint64_t inv64 = static_cast<uint64_t>(pinv32) * (2ull - p64 * static_cast<uint64_t>(pinv32));
    while (qn > 0u) {
        if (qn == 1u) {
            const uint64_t c0 = q[0] * inv64;
            if (umulhi64(c0, p64) != 0ull) break;
            q[0] = c0;
            if (fac_cnt < 256u) {
                if constexpr (kWriteFacs) out_facs[fac_cnt] = fb_idx;
                ++fac_cnt;
            }
            if (c0 == 0ull) qn = 0u;
        } else {
            uint64_t tmp[kLimbs];
            uint64_t borrow = 0ull;
            for (uint32_t j = 0u; j < qn; ++j) {
                const uint64_t qj = q[j];
                const uint64_t diff = qj - borrow;
                const uint64_t b1 = (qj < borrow) ? 1ull : 0ull;
                const uint64_t cj = diff * inv64;
                tmp[j] = cj;
                borrow = umulhi64(cj, p64) + b1;
            }
            if (borrow != 0ull) break;
            while (qn > 0u && tmp[qn - 1u] == 0ull) --qn;
            for (uint32_t j = 0u; j < qn; ++j) q[j] = tmp[j];
            if (fac_cnt < 256u) {
                if constexpr (kWriteFacs) out_facs[fac_cnt] = fb_idx;
                ++fac_cnt;
            }
        }
    }
}

template <uint32_t kLimbs>
SBN4_GPU_DEV bool dev_eval_q(uint32_t u_pos, uint32_t sieve_half, const siqs_gpu_a_poly_desc *ap,
                             const siqs_gpu_n_desc *nd, const dev_sint<kLimbs> &cur_b, uint64_t a_inv64,
                             uint64_t *q_out, uint32_t &qn_out, uint8_t &q_neg_out, bool &direct_zero) noexcept {
    constexpr uint32_t kProd = 2u * kLimbs;
    direct_zero = false;
    const int64_t x = static_cast<int64_t>(u_pos) - static_cast<int64_t>(sieve_half);
    const int64_t mx = ap->is_q2 ? (x * 2ll) : x;

    dev_sint<kLimbs> u{};
    if (mx != 0ll) {
        const uint8_t mneg = (mx < 0ll) ? 1u : 0u;
        const uint64_t amx = mneg ? (static_cast<uint64_t>(-(mx + 1ll)) + 1ull) : static_cast<uint64_t>(mx);
        u.n = dev_umul_u64(u.d, ap->a_limbs, ap->a_n, amx, kLimbs);
        u.neg = u.n ? mneg : 0u;
    }
    dev_sadd_inplace<kLimbs>(u, cur_b.d, cur_b.n, cur_b.neg);

    uint64_t u2[kProd];
    const uint32_t u2n = dev_umul_sq<kLimbs>(u2, u.d, u.n);
    const int cmp = dev_ucmp(u2, u2n, nd->kn_limbs, nd->kn_n);
    if (cmp == 0) {
        direct_zero = true;
        qn_out = 0u;
        q_neg_out = 0u;
        return true;
    }
    q_neg_out = (cmp < 0) ? 1u : 0u;
    uint64_t diff[kProd];
    uint32_t dn = q_neg_out ? dev_usub(diff, nd->kn_limbs, nd->kn_n, u2, u2n)
                            : dev_usub(diff, u2, u2n, nd->kn_limbs, nd->kn_n);
    if (ap->is_q2) {
        for (uint32_t j = 0u; j < dn; ++j) {
            const uint64_t lo = diff[j] >> 2u;
            const uint64_t hi = (j + 1u < dn) ? (diff[j + 1u] << 62u) : 0ull;
            diff[j] = lo | hi;
        }
        dn = dev_strip(diff, dn);
    }
    qn_out = dev_udivexact_inplace<kLimbs>(q_out, diff, dn, ap->a_limbs, ap->a_n, a_inv64);
    return qn_out > 0u;
}

template <uint32_t kLimbs, bool kWriteFacs>
SBN4_GPU_DEV void dev_strip_all_factors(uint64_t *q, uint32_t &qn, const siqs_gpu_a_poly_desc *ap,
                                        const siqs_gpu_n_desc *nd, const uint32_t *__restrict__ fb_prime,
                                        const uint32_t *__restrict__ fb_pinv32, const uint32_t *__restrict__ hit_ptr,
                                        uint32_t hc, uint32_t *out_facs, uint16_t &fac_cnt) noexcept {
    fac_cnt = 0u;
    // 1. Strip powers of 2
    if (qn > 0u && (q[0] == 0ull || (q[0] & 1ull) == 0ull)) {
        uint32_t wz = 0u;
        while (wz < qn && q[wz] == 0ull) ++wz;
        if (wz < qn) {
            const uint32_t tz = wz * 64u + ctz64(q[wz]);
            if (tz > 0u) {
                const uint32_t ws = tz >> 6u;
                const uint32_t bs = tz & 63u;
                if (bs == 0u) {
                    for (uint32_t j = 0u; j + ws < qn; ++j) q[j] = q[j + ws];
                } else {
                    for (uint32_t j = 0u; j + ws < qn; ++j) {
                        const uint64_t lo = q[j + ws] >> bs;
                        const uint64_t hi = (j + ws + 1u < qn) ? (q[j + ws + 1u] << (64u - bs)) : 0ull;
                        q[j] = lo | hi;
                    }
                }
                qn -= ws;
                qn = dev_strip(q, qn);
                for (uint32_t ti = 0u; ti < tz && fac_cnt < 256u; ++ti) {
                    if constexpr (kWriteFacs) out_facs[fac_cnt] = 0u;
                    ++fac_cnt;
                }
            }
        }
    }
    // 2. Strip A-factors & multiplier k-factors (disabled in GPU soln1/soln2)
    for (uint32_t v = 0u; v < ap->s; ++v) {
        const uint32_t idx = ap->fb_idx[v];
        dev_divide_out_prime<kLimbs, kWriteFacs>(q, qn, fb_prime[idx], fb_pinv32[idx], idx, out_facs, fac_cnt);
    }
    for (uint32_t kf = 0u; kf < nd->num_k_facs; ++kf) {
        const uint32_t idx = nd->k_fac_idx[kf];
        dev_divide_out_prime<kLimbs, kWriteFacs>(q, qn, fb_prime[idx], fb_pinv32[idx], idx, out_facs, fac_cnt);
    }
    // 3. Strip all odd FB primes found by GPU K4 exact resieve
    for (uint32_t h = 0u; h < hc; ++h) {
        const uint32_t idx = hit_ptr[h];
        dev_divide_out_prime<kLimbs, kWriteFacs>(q, qn, fb_prime[idx], fb_pinv32[idx], idx, out_facs, fac_cnt);
    }
}

// ============================================================================
// K6 Fast Path: 100% Register-Resident Scalar Multi-Limb Trial Division + Hurchalla-REDC SPRP-2 Filter
// Handles all composites with kn_n <= 6 (<= 384 bits, c30..c115) & a_n <= 3 with ZERO local arrays ->
// ZERO VGPR spills on gfx1151 & ZERO LDL/STL spills on sm_89!
// ============================================================================
SBN4_GPU_DEV void dev_add_prod(uint64_t a, uint64_t b, uint64_t &r0, uint64_t &r1, uint64_t &r2) noexcept {
    const uint64_t lo = a * b;
    const uint64_t hi = umulhi64(a, b);
    const uint64_t s0 = r0 + lo;
    const uint64_t c0 = (s0 < r0) ? 1ull : 0ull;
    const uint64_t s1 = r1 + hi;
    const uint64_t c1a = (s1 < r1) ? 1ull : 0ull;
    const uint64_t s1b = s1 + c0;
    const uint64_t c1b = (s1b < s1) ? 1ull : 0ull;
    r0 = s0;
    r1 = s1b;
    r2 += c1a + c1b;
}

SBN4_GPU_DEV void dev_hensel_step3(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t inv, uint64_t &q_out,
                                   uint64_t &r0, uint64_t &r1, uint64_t &r2, uint64_t &r3, uint64_t &r4,
                                   uint64_t &r5, uint64_t &r6, uint64_t &r7) noexcept {
    const uint64_t qi = r0 * inv;
    q_out = qi;
    if (qi == 0ull) {
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = 0ull;
        return;
    }
    const uint64_t c0 = umulhi64(qi, a0);
    const uint64_t p1_lo = qi * a1;
    const uint64_t p1_hi = umulhi64(qi, a1);
    const uint64_t t1 = p1_lo + c0;
    const uint64_t c1 = p1_hi + ((t1 < p1_lo) ? 1ull : 0ull);
    const uint64_t nr0 = r1 - t1;
    const uint64_t b1 = (r1 < t1) ? 1ull : 0ull;

    const uint64_t p2_lo = qi * a2;
    const uint64_t p2_hi = umulhi64(qi, a2);
    const uint64_t t2a = p2_lo + c1;
    const uint64_t c2a = p2_hi + ((t2a < p2_lo) ? 1ull : 0ull);
    const uint64_t t2 = t2a + b1;
    const uint64_t c2 = c2a + ((t2 < t2a) ? 1ull : 0ull);
    const uint64_t nr1 = r2 - t2;
    const uint64_t b2 = (r2 < t2) ? 1ull : 0ull;

    const uint64_t d3a = r3 - c2;
    const uint64_t b3a = (r3 < c2) ? 1ull : 0ull;
    const uint64_t nr2 = d3a - b2;
    uint64_t br = b3a + ((d3a < b2) ? 1ull : 0ull);

    const uint64_t nr3 = r4 - br; br = (r4 < br) ? 1ull : 0ull;
    const uint64_t nr4 = r5 - br; br = (r5 < br) ? 1ull : 0ull;
    const uint64_t nr5 = r6 - br; br = (r6 < br) ? 1ull : 0ull;
    const uint64_t nr6 = r7 - br;

    r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3; r4 = nr4; r5 = nr5; r6 = nr6; r7 = 0ull;
}

template <bool kWriteFacs>
SBN4_GPU_DEV void dev_div_prime_4(uint64_t &q0, uint64_t &q1, uint64_t &q2, uint64_t &q3, uint32_t p, uint32_t pinv32,
                                  uint32_t fb_idx, uint32_t *out_facs, uint16_t &fac_cnt) noexcept {
    const uint64_t p64 = static_cast<uint64_t>(p);
    const uint64_t inv64 = static_cast<uint64_t>(pinv32) * (2ull - p64 * static_cast<uint64_t>(pinv32));
    while (true) {
        if ((q1 | q2 | q3) == 0ull) {
            if (q0 == 0ull) break;
            const uint64_t c0 = q0 * inv64;
            if (umulhi64(c0, p64) != 0ull) break;
            q0 = c0;
            if (fac_cnt < 256u) {
                if constexpr (kWriteFacs) out_facs[fac_cnt] = fb_idx;
                ++fac_cnt;
            }
        } else {
            const uint64_t c0 = q0 * inv64;
            uint64_t br = umulhi64(c0, p64);
            const uint64_t d1 = q1 - br;
            const uint64_t b1 = (q1 < br) ? 1ull : 0ull;
            const uint64_t c1 = d1 * inv64;
            br = umulhi64(c1, p64) + b1;
            if ((q2 | q3) == 0ull) {
                if (br != 0ull) break;
                q0 = c0; q1 = c1;
            } else {
                const uint64_t d2 = q2 - br;
                const uint64_t b2 = (q2 < br) ? 1ull : 0ull;
                const uint64_t c2 = d2 * inv64;
                br = umulhi64(c2, p64) + b2;
                if (q3 == 0ull) {
                    if (br != 0ull) break;
                    q0 = c0; q1 = c1; q2 = c2;
                } else {
                    const uint64_t d3 = q3 - br;
                    const uint64_t b3 = (q3 < br) ? 1ull : 0ull;
                    const uint64_t c3 = d3 * inv64;
                    br = umulhi64(c3, p64) + b3;
                    if (br != 0ull) break;
                    q0 = c0; q1 = c1; q2 = c2; q3 = c3;
                }
            }
            if (fac_cnt < 256u) {
                if constexpr (kWriteFacs) out_facs[fac_cnt] = fb_idx;
                ++fac_cnt;
            }
        }
    }
}

SBN4_GPU_DEV bool dev_eval_q_fast(uint32_t u_pos, uint32_t sieve_half, uint32_t is_q2, const uint64_t *s_a,
                                  uint64_t a_inv64, const uint64_t *s_b, uint8_t b_neg, const uint64_t *s_kn,
                                  uint64_t &q0, uint64_t &q1, uint64_t &q2, uint64_t &q3, uint8_t &q_neg_out,
                                  bool &direct_zero) noexcept {
    direct_zero = false;
    const int64_t x = static_cast<int64_t>(u_pos) - static_cast<int64_t>(sieve_half);
    const int64_t mx = is_q2 ? (x * 2ll) : x;
    const uint8_t mneg = (mx < 0ll) ? 1u : 0u;
    const uint64_t amx = mneg ? (static_cast<uint64_t>(-(mx + 1ll)) + 1ull) : static_cast<uint64_t>(mx);

    // ax = a * |mx| (3x1 -> 4 limbs; read s_a[0..2] on demand so a0..a2 stay out of live VGPRs!)
    uint64_t ax0, ax1, ax2, ax3;
    {
        const uint64_t a0 = s_a[0], a1 = s_a[1], a2 = s_a[2];
        ax0 = a0 * amx;
        uint64_t c = umulhi64(a0, amx);
        uint64_t lo = a1 * amx, hi = umulhi64(a1, amx);
        ax1 = lo + c;
        c = hi + ((ax1 < lo) ? 1ull : 0ull);
        lo = a2 * amx;
        hi = umulhi64(a2, amx);
        ax2 = lo + c;
        ax3 = hi + ((ax2 < lo) ? 1ull : 0ull);
    }

    // u = |ax + cur_b| (read s_b[0..3] on demand from LDS; sign discarded before squaring!)
    uint64_t u0, u1, u2, u3;
    {
        const uint64_t b0 = s_b[0], b1 = s_b[1], b2 = s_b[2], b3 = s_b[3];
        const bool ax_zero = ((ax0 | ax1 | ax2 | ax3) == 0ull);
        const bool b_zero = ((b0 | b1 | b2 | b3) == 0ull);
        if (ax_zero) {
            u0 = b0; u1 = b1; u2 = b2; u3 = b3;
        } else if (b_zero) {
            u0 = ax0; u1 = ax1; u2 = ax2; u3 = ax3;
        } else if (mneg == b_neg) {
            u0 = ax0 + b0; uint64_t ca = (u0 < ax0) ? 1ull : 0ull;
            uint64_t s1 = ax1 + b1; uint64_t ca1 = (s1 < ax1) ? 1ull : 0ull;
            u1 = s1 + ca; ca = ca1 + ((u1 < s1) ? 1ull : 0ull);
            uint64_t s2 = ax2 + b2; uint64_t ca2 = (s2 < ax2) ? 1ull : 0ull;
            u2 = s2 + ca; ca = ca2 + ((u2 < s2) ? 1ull : 0ull);
            u3 = ax3 + b3 + ca;
        } else {
            bool ax_ge_b = (ax3 != b3) ? (ax3 > b3)
                                       : ((ax2 != b2) ? (ax2 > b2) : ((ax1 != b1) ? (ax1 > b1) : (ax0 >= b0)));
            uint64_t x0 = ax_ge_b ? ax0 : b0, y0 = ax_ge_b ? b0 : ax0;
            uint64_t x1 = ax_ge_b ? ax1 : b1, y1 = ax_ge_b ? b1 : ax1;
            uint64_t x2 = ax_ge_b ? ax2 : b2, y2 = ax_ge_b ? b2 : ax2;
            uint64_t x3 = ax_ge_b ? ax3 : b3, y3 = ax_ge_b ? b3 : ax3;
            u0 = x0 - y0; uint64_t br = (x0 < y0) ? 1ull : 0ull;
            uint64_t d1 = x1 - y1; uint64_t br1 = (x1 < y1) ? 1ull : 0ull;
            u1 = d1 - br; br = br1 | ((d1 < br) ? 1ull : 0ull);
            uint64_t d2 = x2 - y2; uint64_t br2 = (x2 < y2) ? 1ull : 0ull;
            u2 = d2 - br; br = br2 | ((d2 < br) ? 1ull : 0ull);
            u3 = x3 - y3 - br;
        }
    }

    // 10-mul symmetric 4x4 squaring -> 8 scalar limbs p0..p7 (37.5% fewer 64-bit muls, ZERO arrays!)
    uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
    {
        // Step A: 6 off-diagonal products u_i * u_j (i < j) -> t1..t6
        uint64_t t1 = u0 * u1;
        uint64_t c0 = umulhi64(u0, u1), c1 = 0ull, c2 = 0ull;
        dev_add_prod(u0, u2, c0, c1, c2);
        uint64_t t2 = c0; c0 = c1; c1 = c2; c2 = 0ull;
        dev_add_prod(u0, u3, c0, c1, c2);
        dev_add_prod(u1, u2, c0, c1, c2);
        uint64_t t3 = c0; c0 = c1; c1 = c2; c2 = 0ull;
        dev_add_prod(u1, u3, c0, c1, c2);
        uint64_t t4 = c0; c0 = c1; c1 = c2; c2 = 0ull;
        dev_add_prod(u2, u3, c0, c1, c2);
        uint64_t t5 = c0;
        uint64_t t6 = c1;

        // Step B: Double off-diagonal sum (<< 1)
        const uint64_t t7 = t6 >> 63u;
        t6 = (t6 << 1u) | (t5 >> 63u);
        t5 = (t5 << 1u) | (t4 >> 63u);
        t4 = (t4 << 1u) | (t3 >> 63u);
        t3 = (t3 << 1u) | (t2 >> 63u);
        t2 = (t2 << 1u) | (t1 >> 63u);
        t1 = t1 << 1u;

        // Step C: Add 4 diagonal squares u_i^2
        p0 = u0 * u0;
        uint64_t d_hi = umulhi64(u0, u0);
        p1 = t1 + d_hi;
        uint64_t ca = (p1 < t1) ? 1ull : 0ull;

        uint64_t d_lo = u1 * u1; d_hi = umulhi64(u1, u1);
        uint64_t s = t2 + d_lo; uint64_t c_a = (s < t2) ? 1ull : 0ull;
        p2 = s + ca; ca = c_a + ((p2 < s) ? 1ull : 0ull);
        s = t3 + d_hi; c_a = (s < t3) ? 1ull : 0ull;
        p3 = s + ca; ca = c_a + ((p3 < s) ? 1ull : 0ull);

        d_lo = u2 * u2; d_hi = umulhi64(u2, u2);
        s = t4 + d_lo; c_a = (s < t4) ? 1ull : 0ull;
        p4 = s + ca; ca = c_a + ((p4 < s) ? 1ull : 0ull);
        s = t5 + d_hi; c_a = (s < t5) ? 1ull : 0ull;
        p5 = s + ca; ca = c_a + ((p5 < s) ? 1ull : 0ull);

        d_lo = u3 * u3; d_hi = umulhi64(u3, u3);
        s = t6 + d_lo; c_a = (s < t6) ? 1ull : 0ull;
        p6 = s + ca; ca = c_a + ((p6 < s) ? 1ull : 0ull);
        p7 = t7 + d_hi + ca;
    }

    // Compare u^2 (p0..p7) vs kN (read s_kn[0..5] on demand from LDS!)
    {
        const uint64_t kn0 = s_kn[0], kn1 = s_kn[1], kn2 = s_kn[2];
        const uint64_t kn3 = s_kn[3], kn4 = s_kn[4], kn5 = s_kn[5];
        int cmp = 0;
        if (p7 != 0ull || p6 != 0ull) cmp = 1;
        else if (p5 != kn5) cmp = (p5 < kn5) ? -1 : 1;
        else if (p4 != kn4) cmp = (p4 < kn4) ? -1 : 1;
        else if (p3 != kn3) cmp = (p3 < kn3) ? -1 : 1;
        else if (p2 != kn2) cmp = (p2 < kn2) ? -1 : 1;
        else if (p1 != kn1) cmp = (p1 < kn1) ? -1 : 1;
        else if (p0 != kn0) cmp = (p0 < kn0) ? -1 : 1;

        if (cmp == 0) {
            direct_zero = true;
            q0 = q1 = q2 = q3 = 0ull;
            q_neg_out = 0u;
            return true;
        }
        q_neg_out = (cmp < 0) ? 1u : 0u;

        // diff = |u^2 - kN| in-place into p0..p7
        auto sub8 = [](uint64_t &r0, uint64_t &r1, uint64_t &r2, uint64_t &r3, uint64_t &r4, uint64_t &r5, uint64_t &r6,
                       uint64_t &r7, uint64_t a0_, uint64_t a1_, uint64_t a2_, uint64_t a3_, uint64_t a4_, uint64_t a5_,
                       uint64_t a6_, uint64_t a7_, uint64_t b0_, uint64_t b1_, uint64_t b2_, uint64_t b3_, uint64_t b4_,
                       uint64_t b5_, uint64_t b6_, uint64_t b7_) noexcept {
            uint64_t br = 0ull;
            auto sub1 = [&](uint64_t xv, uint64_t yv) noexcept -> uint64_t {
                const uint64_t d1 = xv - yv;
                const uint64_t b1 = (xv < yv) ? 1ull : 0ull;
                const uint64_t d2 = d1 - br;
                br = b1 | ((d1 < br) ? 1ull : 0ull);
                return d2;
            };
            r0 = sub1(a0_, b0_); r1 = sub1(a1_, b1_); r2 = sub1(a2_, b2_); r3 = sub1(a3_, b3_);
            r4 = sub1(a4_, b4_); r5 = sub1(a5_, b5_); r6 = sub1(a6_, b6_); r7 = sub1(a7_, b7_);
        };
        if (q_neg_out) {
            sub8(p0, p1, p2, p3, p4, p5, p6, p7, kn0, kn1, kn2, kn3, kn4, kn5, 0ull, 0ull, p0, p1, p2, p3, p4, p5, p6,
                 p7);
        } else {
            sub8(p0, p1, p2, p3, p4, p5, p6, p7, p0, p1, p2, p3, p4, p5, p6, p7, kn0, kn1, kn2, kn3, kn4, kn5, 0ull,
                 0ull);
        }
    }
    if (is_q2) {
        p0 = (p0 >> 2u) | (p1 << 62u);
        p1 = (p1 >> 2u) | (p2 << 62u);
        p2 = (p2 >> 2u) | (p3 << 62u);
        p3 = (p3 >> 2u) | (p4 << 62u);
        p4 = (p4 >> 2u) | (p5 << 62u);
        p5 = (p5 >> 2u) | (p6 << 62u);
        p6 = (p6 >> 2u) | (p7 << 62u);
        p7 >>= 2u;
    }

    // Exact 2-adic Hensel division q = diff / a (4 unrolled scalar steps, read s_a[0..2] from LDS!)
    const uint64_t a0 = s_a[0], a1 = s_a[1], a2 = s_a[2];
    dev_hensel_step3(a0, a1, a2, a_inv64, q0, p0, p1, p2, p3, p4, p5, p6, p7);
    dev_hensel_step3(a0, a1, a2, a_inv64, q1, p0, p1, p2, p3, p4, p5, p6, p7);
    dev_hensel_step3(a0, a1, a2, a_inv64, q2, p0, p1, p2, p3, p4, p5, p6, p7);
    q3 = p0 * a_inv64;
    return (q0 | q1 | q2 | q3) != 0ull;
}

template <bool kWriteFacs>
SBN4_GPU_DEV void dev_strip_factors_fast(uint64_t &q0, uint64_t &q1, uint64_t &q2, uint64_t &q3,
                                         const uint32_t *s_a_fb, uint32_t s_a_cnt, const uint32_t *s_k_fb,
                                         uint32_t s_k_cnt, const uint32_t *__restrict__ fb_prime,
                                         const uint32_t *__restrict__ fb_pinv32, const uint32_t *__restrict__ hit_ptr,
                                         uint32_t hc, uint32_t *out_facs, uint16_t &fac_cnt) noexcept {
    fac_cnt = 0u;
    // 1. Strip powers of 2 in scalar registers
    if ((q0 & 1ull) == 0ull) {
        uint32_t tz = 0u;
        while (q0 == 0ull && (q1 | q2 | q3) != 0ull) {
            q0 = q1; q1 = q2; q2 = q3; q3 = 0ull;
            tz += 64u;
        }
        if (q0 != 0ull) {
            const uint32_t bs = ctz64(q0);
            if (bs > 0u) {
                const uint32_t ibs = 64u - bs;
                q0 = (q0 >> bs) | (q1 << ibs);
                q1 = (q1 >> bs) | (q2 << ibs);
                q2 = (q2 >> bs) | (q3 << ibs);
                q3 >>= bs;
                tz += bs;
            }
        }
        for (uint32_t ti = 0u; ti < tz && fac_cnt < 256u; ++ti) {
            if constexpr (kWriteFacs) out_facs[fac_cnt] = 0u;
            ++fac_cnt;
        }
    }
    // 2. Strip A-factors & k-factors (from LDS)
    for (uint32_t v = 0u; v < s_a_cnt; ++v) {
        const uint32_t idx = s_a_fb[v];
        dev_div_prime_4<kWriteFacs>(q0, q1, q2, q3, fb_prime[idx], fb_pinv32[idx], idx, out_facs, fac_cnt);
    }
    for (uint32_t kf = 0u; kf < s_k_cnt; ++kf) {
        const uint32_t idx = s_k_fb[kf];
        dev_div_prime_4<kWriteFacs>(q0, q1, q2, q3, fb_prime[idx], fb_pinv32[idx], idx, out_facs, fac_cnt);
    }
    // 3. Strip all odd FB primes reported by GPU K4
    for (uint32_t h = 0u; h < hc; ++h) {
        const uint32_t idx = hit_ptr[h];
        dev_div_prime_4<kWriteFacs>(q0, q1, q2, q3, fb_prime[idx], fb_pinv32[idx], idx, out_facs, fac_cnt);
    }
}

SBN4_GPU_GLOBAL void k6_tdiv_filter_fast_kernel(const uint32_t *__restrict__ fb_prime,
                                                const uint32_t *__restrict__ fb_pinv32, uint32_t sieve_half,
                                                const siqs_gpu_a_poly_desc *__restrict__ ap,
                                                const siqs_gpu_n_desc *__restrict__ nd, uint32_t a_id,
                                                uint32_t chunk_idx, uint32_t b_batch, uint32_t max_reps_per_b,
                                                uint32_t max_hits_per_rep, const uint32_t *__restrict__ rep_cnt,
                                                const uint32_t *__restrict__ rep_upos,
                                                const uint32_t *__restrict__ rep_hit_cnt,
                                                const uint32_t *__restrict__ rep_hits, uint32_t rel_cap,
                                                uint32_t fac_cap, uint32_t *__restrict__ out_hdr,
                                                siqs_gpu_rel_rec *__restrict__ out_rels,
                                                uint32_t *__restrict__ out_facs) {
    SBN4_GPU_SHARED uint64_t s_a[3];
    SBN4_GPU_SHARED uint64_t s_b[4];
    SBN4_GPU_SHARED uint64_t s_kn[6];
    SBN4_GPU_SHARED uint64_t s_a_inv64;
    SBN4_GPU_SHARED uint64_t s_lp1;
    SBN4_GPU_SHARED uint64_t s_lp2;
    SBN4_GPU_SHARED uint64_t s_pmax2_lo;
    SBN4_GPU_SHARED uint64_t s_pmax2_hi;
    SBN4_GPU_SHARED uint32_t s_a_fb[16];
    SBN4_GPU_SHARED uint32_t s_k_fb[8];
    SBN4_GPU_SHARED uint32_t s_a_cnt;
    SBN4_GPU_SHARED uint32_t s_k_cnt;
    SBN4_GPU_SHARED uint32_t s_is_q2;
    SBN4_GPU_SHARED uint32_t s_use_dlp;
    SBN4_GPU_SHARED uint32_t s_b_idx;
    SBN4_GPU_SHARED uint32_t s_cnt;
    SBN4_GPU_SHARED uint8_t s_b_neg;

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t k_base = blockIdx.y * blockDim.x;

    if (tid == 0u) {
        uint32_t cnt = rep_cnt[t];
        if (cnt > max_reps_per_b) {
            if (blockIdx.y == 0u) atomicAdd(&out_hdr[2], cnt - max_reps_per_b);
            cnt = max_reps_per_b;
        }
        s_cnt = cnt;
        if (cnt > 0u && blockIdx.y == 0u) atomicAdd(&out_hdr[3], cnt);
        if (cnt > k_base) {
            const uint32_t sub_c = t / b_batch;
            const uint32_t t_loc = t - sub_c * b_batch;
            const uint32_t c_idx = chunk_idx + sub_c;
            const uint32_t b_idx = (c_idx & 1u) ? (c_idx * b_batch + (b_batch - 1u - t_loc))
                                                : (c_idx * b_batch + t_loc);
            s_b_idx = b_idx;
            s_is_q2 = ap->is_q2;
            s_a_cnt = ap->s;
            s_k_cnt = nd->num_k_facs;
            s_use_dlp = nd->use_dlp;
            s_lp1 = nd->lp1_bound;
            s_lp2 = nd->lp2_bound;
            s_pmax2_lo = nd->pmax2_lo;
            s_pmax2_hi = nd->pmax2_hi;

            s_a[0] = (ap->a_n > 0u) ? ap->a_limbs[0] : 0ull;
            s_a[1] = (ap->a_n > 1u) ? ap->a_limbs[1] : 0ull;
            s_a[2] = (ap->a_n > 2u) ? ap->a_limbs[2] : 0ull;
            s_a_inv64 = gpu_binvert64(s_a[0]);
            for (uint32_t j = 0u; j < 6u; ++j) s_kn[j] = (j < nd->kn_n) ? nd->kn_limbs[j] : 0ull;
            for (uint32_t v = 0u; v < ap->s && v < 16u; ++v) s_a_fb[v] = ap->fb_idx[v];
            for (uint32_t kf = 0u; kf < nd->num_k_facs && kf < 8u; ++kf) s_k_fb[kf] = nd->k_fac_idx[kf];

            // Scalar reconstruct_b into s_b[0..3], s_b_neg (ZERO spills!)
            uint64_t b0 = (ap->b_n[0] > 0u) ? ap->B_limbs[0][0] : 0ull;
            uint64_t b1 = (ap->b_n[0] > 1u) ? ap->B_limbs[0][1] : 0ull;
            uint64_t b2 = (ap->b_n[0] > 2u) ? ap->B_limbs[0][2] : 0ull;
            uint64_t b3 = (ap->b_n[0] > 3u) ? ap->B_limbs[0][3] : 0ull;
            uint8_t bneg = 0u;
            auto sadd4 = [&](uint64_t y0, uint64_t y1, uint64_t y2, uint64_t y3, uint8_t yneg) noexcept {
                if ((y0 | y1 | y2 | y3) == 0ull) return;
                if ((b0 | b1 | b2 | b3) == 0ull) {
                    b0 = y0; b1 = y1; b2 = y2; b3 = y3; bneg = yneg;
                    return;
                }
                if (bneg == yneg) {
                    const uint64_t r0 = b0 + y0; uint64_t ca = (r0 < b0) ? 1ull : 0ull;
                    const uint64_t s1 = b1 + y1; const uint64_t c1 = (s1 < b1) ? 1ull : 0ull;
                    const uint64_t r1 = s1 + ca; ca = c1 + ((r1 < s1) ? 1ull : 0ull);
                    const uint64_t s2 = b2 + y2; const uint64_t c2 = (s2 < b2) ? 1ull : 0ull;
                    const uint64_t r2 = s2 + ca; ca = c2 + ((r2 < s2) ? 1ull : 0ull);
                    b0 = r0; b1 = r1; b2 = r2; b3 = b3 + y3 + ca;
                } else {
                    const bool ge = (b3 != y3) ? (b3 > y3) : ((b2 != y2) ? (b2 > y2) : ((b1 != y1) ? (b1 > y1) : (b0 >= y0)));
                    uint64_t x0 = ge ? b0 : y0, z0 = ge ? y0 : b0;
                    uint64_t x1 = ge ? b1 : y1, z1 = ge ? y1 : b1;
                    uint64_t x2 = ge ? b2 : y2, z2 = ge ? y2 : b2;
                    uint64_t x3 = ge ? b3 : y3, z3 = ge ? y3 : b3;
                    b0 = x0 - z0; uint64_t br = (x0 < z0) ? 1ull : 0ull;
                    uint64_t d1 = x1 - z1; uint64_t br1 = (x1 < z1) ? 1ull : 0ull;
                    b1 = d1 - br; br = br1 | ((d1 < br) ? 1ull : 0ull);
                    uint64_t d2 = x2 - z2; uint64_t br2 = (x2 < z2) ? 1ull : 0ull;
                    b2 = d2 - br; br = br2 | ((d2 < br) ? 1ull : 0ull);
                    b3 = x3 - z3 - br;
                    if ((b0 | b1 | b2 | b3) == 0ull) bneg = 0u;
                    else if (!ge) bneg = yneg;
                }
            };
            if (ap->b0_plus_a) sadd4(s_a[0], s_a[1], s_a[2], 0ull, 0u);
            const uint32_t gray = b_idx ^ (b_idx >> 1u);
            for (uint32_t v = 1u; v < ap->s; ++v) {
                const uint32_t vn = ap->b_n[v];
                const uint64_t y0 = (vn > 0u) ? ap->B_limbs[v][0] : 0ull;
                const uint64_t y1 = (vn > 1u) ? ap->B_limbs[v][1] : 0ull;
                const uint64_t y2 = (vn > 2u) ? ap->B_limbs[v][2] : 0ull;
                const uint64_t y3 = (vn > 3u) ? ap->B_limbs[v][3] : 0ull;
                sadd4(y0, y1, y2, y3, ((gray >> (v - 1u)) & 1u) ? 1u : 0u);
            }
            s_b[0] = b0; s_b[1] = b1; s_b[2] = b2; s_b[3] = b3; s_b_neg = bneg;
        }
    }
    SBN4_GPU_SYNC();

    const uint32_t cnt = s_cnt;
    if (cnt <= k_base) return;

    const uint32_t rep_row = t * max_reps_per_b;
    const uint32_t stride = gridDim.y * blockDim.x;
    for (uint32_t k = blockIdx.y * blockDim.x + tid; k < cnt; k += stride) {
        const uint32_t ridx = rep_row + k;
        const uint32_t u_pos = rep_upos[ridx];
        uint32_t hc = rep_hit_cnt[ridx];
        if (hc > max_hits_per_rep) hc = max_hits_per_rep;
        const uint32_t *__restrict__ hit_ptr = rep_hits + static_cast<size_t>(ridx) * max_hits_per_rep;

        uint64_t q0 = 0ull, q1 = 0ull, q2 = 0ull, q3 = 0ull;
        uint8_t q_neg = 0u;
        bool direct_zero = false;
        if (!dev_eval_q_fast(u_pos, sieve_half, s_is_q2, s_a, s_a_inv64, s_b, s_b_neg, s_kn, q0, q1, q2, q3, q_neg,
                             direct_zero)) {
            continue;
        }
        if (direct_zero) {
            const uint32_t rslot = atomicAdd(&out_hdr[0], 1u);
            if (rslot < rel_cap) {
                siqs_gpu_rel_rec rec{};
                rec.cof = 0ull;
                rec.a_id = a_id;
                rec.x = static_cast<int32_t>(u_pos) - static_cast<int32_t>(sieve_half);
                rec.b_idx = static_cast<uint16_t>(s_b_idx);
                rec.kind = 3u;
                rec.is_q2 = static_cast<uint8_t>(s_is_q2);
                out_rels[rslot] = rec;
            } else {
                atomicAdd(&out_hdr[2], 1u);
            }
            continue;
        }

        uint16_t fac_cnt = 0u;
        dev_strip_factors_fast<false>(q0, q1, q2, q3, s_a_fb, s_a_cnt, s_k_fb, s_k_cnt, fb_prime, fb_pinv32, hit_ptr,
                                      hc, nullptr, fac_cnt);

        // Reject ~96% non-smooth survivors immediately on GPU!
        if ((q1 | q2 | q3) != 0ull) continue;
        const uint64_t cof = (q0 == 0ull) ? 1ull : q0;
        uint8_t kind = 255u;
        if (cof == 1ull) {
            kind = 0u;
        } else if (cof <= s_lp1) {
            const bool ge_pmax2 = (s_pmax2_hi == 0ull && cof >= s_pmax2_lo);
            if (ge_pmax2 && !gpu_is_sprp2_u64(cof)) continue;
            kind = 1u;
        } else if (s_use_dlp != 0u && cof <= s_lp2) {
            if (gpu_is_sprp2_u64(cof)) continue;
            kind = 2u;
        } else {
            continue;
        }

        // Pass 2 (~4% passing threads ONLY): reserve slot in whole-A-poly buffer and emit exact prime list!
        const uint32_t rslot = atomicAdd(&out_hdr[0], 1u);
        const uint32_t foff = (fac_cnt > 0u) ? atomicAdd(&out_hdr[1], static_cast<uint32_t>(fac_cnt)) : 0u;
        if (rslot >= rel_cap || foff + static_cast<uint32_t>(fac_cnt) > fac_cap) {
            atomicAdd(&out_hdr[2], 1u);
            continue;
        }

        uint8_t q_neg2 = 0u;
        bool dz2 = false;
        (void)dev_eval_q_fast(u_pos, sieve_half, s_is_q2, s_a, s_a_inv64, s_b, s_b_neg, s_kn, q0, q1, q2, q3, q_neg2,
                              dz2);
        uint16_t fac_cnt2 = 0u;
        dev_strip_factors_fast<true>(q0, q1, q2, q3, s_a_fb, s_a_cnt, s_k_fb, s_k_cnt, fb_prime, fb_pinv32, hit_ptr, hc,
                                     out_facs + foff, fac_cnt2);

        siqs_gpu_rel_rec rec{};
        rec.cof = cof;
        rec.a_id = a_id;
        rec.x = static_cast<int32_t>(u_pos) - static_cast<int32_t>(sieve_half);
        rec.fac_off = foff;
        rec.b_idx = static_cast<uint16_t>(s_b_idx);
        rec.fac_cnt = fac_cnt2;
        rec.kind = kind;
        rec.q_neg = q_neg;
        rec.is_q2 = static_cast<uint8_t>(s_is_q2);
        out_rels[rslot] = rec;
    }
}

template <uint32_t kLimbs>
SBN4_GPU_GLOBAL void k6_tdiv_filter_kernel(const uint32_t *__restrict__ fb_prime,
                                           const uint32_t *__restrict__ fb_pinv32, uint32_t sieve_half,
                                           const siqs_gpu_a_poly_desc *__restrict__ ap,
                                           const siqs_gpu_n_desc *__restrict__ nd, uint32_t a_id, uint32_t chunk_idx,
                                           uint32_t b_batch, uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
                                           const uint32_t *__restrict__ rep_cnt,
                                           const uint32_t *__restrict__ rep_upos,
                                           const uint32_t *__restrict__ rep_hit_cnt,
                                           const uint32_t *__restrict__ rep_hits, uint32_t rel_cap, uint32_t fac_cap,
                                           uint32_t *__restrict__ out_hdr, siqs_gpu_rel_rec *__restrict__ out_rels,
                                           uint32_t *__restrict__ out_facs) {
    SBN4_GPU_SHARED dev_sint<kLimbs> s_cur_b;
    SBN4_GPU_SHARED uint64_t s_a_inv64;
    SBN4_GPU_SHARED uint32_t s_b_idx;
    SBN4_GPU_SHARED uint32_t s_cnt;

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        uint32_t cnt = rep_cnt[t];
        if (cnt > max_reps_per_b) {
            atomicAdd(&out_hdr[2], cnt - max_reps_per_b);
            cnt = max_reps_per_b;
        }
        s_cnt = cnt;
        if (cnt > 0u) {
            atomicAdd(&out_hdr[3], cnt);
            const uint32_t sub_c = t / b_batch;
            const uint32_t t_loc = t - sub_c * b_batch;
            const uint32_t c_idx = chunk_idx + sub_c;
            const uint32_t b_idx = (c_idx & 1u) ? (c_idx * b_batch + (b_batch - 1u - t_loc))
                                                : (c_idx * b_batch + t_loc);
            s_b_idx = b_idx;
            s_a_inv64 = gpu_binvert64(ap->a_limbs[0]);

            // Exact reconstruct_b(ap, b_idx) ONCE per B-poly in LDS!
            dev_sint<kLimbs> b{};
            b.n = ap->b_n[0];
            b.neg = 0u;
            for (uint32_t j = 0u; j < b.n; ++j) b.d[j] = ap->B_limbs[0][j];
            if (ap->b0_plus_a) dev_sadd_inplace<kLimbs>(b, ap->a_limbs, ap->a_n, 0u);
            const uint32_t gray = b_idx ^ (b_idx >> 1u);
            for (uint32_t v = 1u; v < ap->s; ++v) {
                const uint8_t sub_flag = ((gray >> (v - 1u)) & 1u) ? 1u : 0u;
                dev_sadd_inplace<kLimbs>(b, ap->B_limbs[v], ap->b_n[v], sub_flag);
            }
            s_cur_b = b;
        }
    }
    SBN4_GPU_SYNC();

    const uint32_t cnt = s_cnt;
    if (cnt == 0u) return;
    const uint32_t b_idx = s_b_idx;
    const uint64_t a_inv64 = s_a_inv64;
    const dev_sint<kLimbs> cur_b = s_cur_b;
    const uint32_t rep_row = t * max_reps_per_b;

    for (uint32_t k = tid; k < cnt; k += blockDim.x) {
        const uint32_t ridx = rep_row + k;
        const uint32_t u_pos = rep_upos[ridx];
        uint32_t hc = rep_hit_cnt[ridx];
        if (hc > max_hits_per_rep) hc = max_hits_per_rep;
        const uint32_t *__restrict__ hit_ptr = rep_hits + static_cast<size_t>(ridx) * max_hits_per_rep;

        // Pass 1: Evaluate Q(x) and divide out all known primes (NO local factor buffer -> 0 register spills!)
        uint64_t q[kLimbs];
        uint32_t qn = 0u;
        uint8_t q_neg = 0u;
        bool direct_zero = false;
        if (!dev_eval_q<kLimbs>(u_pos, sieve_half, ap, nd, cur_b, a_inv64, q, qn, q_neg, direct_zero)) continue;

        if (direct_zero) {
            const uint32_t rslot = atomicAdd(&out_hdr[0], 1u);
            if (rslot < rel_cap) {
                siqs_gpu_rel_rec rec{};
                rec.cof = 0ull;
                rec.a_id = a_id;
                rec.x = static_cast<int32_t>(u_pos) - static_cast<int32_t>(sieve_half);
                rec.fac_off = 0u;
                rec.b_idx = static_cast<uint16_t>(b_idx);
                rec.fac_cnt = 0u;
                rec.kind = 3u;
                rec.q_neg = 0u;
                rec.is_q2 = static_cast<uint8_t>(ap->is_q2);
                out_rels[rslot] = rec;
            } else {
                atomicAdd(&out_hdr[2], 1u);
            }
            continue;
        }

        uint16_t fac_cnt = 0u;
        dev_strip_all_factors<kLimbs, false>(q, qn, ap, nd, fb_prime, fb_pinv32, hit_ptr, hc, nullptr, fac_cnt);

        // Reject ~96% non-smooth survivors immediately on GPU!
        if (qn > 1u) continue;
        const uint64_t cof = (qn == 0u) ? 1ull : q[0];
        uint8_t kind = 255u;
        if (cof == 1ull) {
            kind = 0u;
        } else if (cof <= nd->lp1_bound) {
            const bool ge_pmax2 = (nd->pmax2_hi == 0ull && cof >= nd->pmax2_lo);
            if (ge_pmax2 && !gpu_is_sprp2_u64(cof)) continue;
            kind = 1u;
        } else if (nd->use_dlp != 0u && cof <= nd->lp2_bound) {
            if (gpu_is_sprp2_u64(cof)) continue;
            kind = 2u;
        } else {
            continue;
        }

        // Pass 2 (~4% passing threads ONLY): reserve slot in whole-A-poly buffer and emit exact prime list!
        const uint32_t rslot = atomicAdd(&out_hdr[0], 1u);
        const uint32_t foff = (fac_cnt > 0u) ? atomicAdd(&out_hdr[1], static_cast<uint32_t>(fac_cnt)) : 0u;
        if (rslot >= rel_cap || foff + static_cast<uint32_t>(fac_cnt) > fac_cap) {
            atomicAdd(&out_hdr[2], 1u);
            continue;
        }

        uint32_t qn2 = 0u;
        uint8_t q_neg2 = 0u;
        bool dz2 = false;
        (void)dev_eval_q<kLimbs>(u_pos, sieve_half, ap, nd, cur_b, a_inv64, q, qn2, q_neg2, dz2);
        uint16_t fac_cnt2 = 0u;
        dev_strip_all_factors<kLimbs, true>(q, qn2, ap, nd, fb_prime, fb_pinv32, hit_ptr, hc, out_facs + foff,
                                            fac_cnt2);

        siqs_gpu_rel_rec rec{};
        rec.cof = cof;
        rec.a_id = a_id;
        rec.x = static_cast<int32_t>(u_pos) - static_cast<int32_t>(sieve_half);
        rec.fac_off = foff;
        rec.b_idx = static_cast<uint16_t>(b_idx);
        rec.fac_cnt = fac_cnt2;
        rec.kind = kind;
        rec.q_neg = q_neg;
        rec.is_q2 = static_cast<uint8_t>(ap->is_q2);
        out_rels[rslot] = rec;
    }
}

// ============================================================================
// K5 (Legacy): Parallel per-B Survivor + Hit Compaction into 1 contiguous buffer `d_pack`
// ============================================================================
SBN4_GPU_GLOBAL void k5_compact_survivors_kernel(uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
                                                 const uint32_t *__restrict__ rep_cnt,
                                                 const uint32_t *__restrict__ rep_upos,
                                                 const uint32_t *__restrict__ rep_hit_cnt,
                                                 const uint32_t *__restrict__ rep_hits, uint32_t pack_max_reps,
                                                 uint32_t pack_max_hits, uint32_t *__restrict__ d_pack) {
    SBN4_GPU_SHARED uint32_t s_hc[256];
    SBN4_GPU_SHARED uint32_t s_hoff[256];
    SBN4_GPU_SHARED uint32_t s_rbase;
    SBN4_GPU_SHARED uint32_t s_hbase;
    SBN4_GPU_SHARED uint32_t s_cnt;

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        uint32_t c = rep_cnt[t];
        if (c > max_reps_per_b) {
            atomicAdd(&d_pack[2], c - max_reps_per_b);
            c = max_reps_per_b;
        }
        if (c > 256u) {
            atomicAdd(&d_pack[2], c - 256u);
            c = 256u;
        }
        uint32_t rbase = 0u;
        if (c > 0u) {
            rbase = atomicAdd(&d_pack[0], c);
            if (rbase >= pack_max_reps) {
                atomicAdd(&d_pack[2], c);
                c = 0u;
                rbase = 0u;
            } else if (rbase + c > pack_max_reps) {
                atomicAdd(&d_pack[2], rbase + c - pack_max_reps);
                c = pack_max_reps - rbase;
            }
        }
        s_rbase = rbase;
        s_cnt = c;
        d_pack[4u + t] = rbase;
        d_pack[132u + t] = c;
    }
    SBN4_GPU_SYNC();

    const uint32_t cnt = s_cnt;
    if (cnt == 0u) return;
    const uint32_t rbase = s_rbase;
    const uint32_t src_row = t * max_reps_per_b;

    if (tid < cnt) {
        uint32_t hc = rep_hit_cnt[src_row + tid];
        if (hc > max_hits_per_rep) hc = max_hits_per_rep;
        s_hc[tid] = hc;
    }
    SBN4_GPU_SYNC();

    if (tid == 0u) {
        uint32_t hsum = 0u;
        for (uint32_t k = 0u; k < cnt; ++k) {
            s_hoff[k] = hsum;
            hsum += s_hc[k];
        }
        s_hbase = (hsum > 0u) ? atomicAdd(&d_pack[1], hsum) : 0u;
    }
    SBN4_GPU_SYNC();

    const uint32_t hbase = s_hbase;
    uint32_t *__restrict__ pack_meta = d_pack + kGpuPackHeaderWords;
    uint32_t *__restrict__ pack_hit_off = pack_meta + pack_max_reps;
    uint32_t *__restrict__ pack_hit_cnt = pack_hit_off + pack_max_reps;
    uint32_t *__restrict__ pack_hits = pack_hit_cnt + pack_max_reps;

    if (tid < cnt) {
        const uint32_t dst_r = rbase + tid;
        pack_meta[dst_r] = rep_upos[src_row + tid];
        uint32_t hoff = hbase + s_hoff[tid];
        uint32_t hc = s_hc[tid];
        if (hoff >= pack_max_hits) {
            hoff = pack_max_hits;
            hc = 0u;
        } else if (hoff + hc > pack_max_hits) {
            hc = pack_max_hits - hoff;
        }
        pack_hit_off[dst_r] = hoff;
        pack_hit_cnt[dst_r] = hc;
        s_hc[tid] = hc;
    }
    SBN4_GPU_SYNC();

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5u;
    for (uint32_t k = warp; k < cnt; k += nwarps) {
        const uint32_t hc = s_hc[k];
        const uint32_t hoff = hbase + s_hoff[k];
        const uint32_t *__restrict__ src_h = rep_hits + static_cast<size_t>(src_row + k) * max_hits_per_rep;
        for (uint32_t j = lane; j < hc; j += 32u) {
            pack_hits[hoff + j] = src_h[j];
        }
    }
}

// ============================================================================
// GF(2)^64 CSR SpMV: 8-thread sub-warp per row for 100% coalesced `col_idx` loads!
// ============================================================================
SBN4_GPU_GLOBAL void k_gf2_spmv_kernel(const uint32_t *__restrict__ row_ptr,
                                       const uint32_t *__restrict__ col_idx, uint32_t nrows,
                                       const uint64_t *__restrict__ x, uint64_t *__restrict__ y) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = gid >> 3u;
    const uint32_t sub = gid & 7u;
    const bool valid = (r < nrows);

    uint64_t acc = 0ull;
    if (valid) {
        const uint32_t lo = row_ptr[r];
        const uint32_t hi = row_ptr[r + 1u];
        uint64_t acc0 = 0ull, acc1 = 0ull;
        uint32_t k = lo + sub;
        for (; k + 8u < hi; k += 16u) {
            acc0 ^= x[col_idx[k]];
            acc1 ^= x[col_idx[k + 8u]];
        }
        acc = acc0 ^ acc1;
        for (; k < hi; k += 8u) acc ^= x[col_idx[k]];
    }
    acc ^= shfl_xor64(acc, 4);
    acc ^= shfl_xor64(acc, 2);
    acc ^= shfl_xor64(acc, 1);
    if (valid && sub == 0u) y[r] = acc;
}

status check_last_launch() noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipGetLastError();
    return e == hipSuccess ? ok_status() : status{code::integrity, subject::none, static_cast<uint32_t>(e)};
#else
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? ok_status() : status{code::integrity, subject::none, static_cast<uint32_t>(e)};
#endif
}

native_stream_t to_native_stream(gpu::stream_t st) noexcept { return reinterpret_cast<native_stream_t>(st); }

status op_init_a_poly(const siqs_gpu_fb_dev &fb, const siqs_gpu_a_poly_desc *d_ap, uint32_t /*s*/,
                      uint32_t *d_soln1, uint32_t *d_soln2, uint32_t *d_b_ainv, uint32_t *d_bkt_len,
                      uint32_t bkt_len_cnt, uint32_t *d_rep_cnt, uint32_t rep_cnt_n, uint32_t *d_hdr4,
                      gpu::stream_t st) noexcept {
    uint32_t n = fb.fb_size;
    if (d_bkt_len && bkt_len_cnt > n) n = bkt_len_cnt;
    if (d_rep_cnt && rep_cnt_n > n) n = rep_cnt_n;
    if (d_hdr4 && 4u > n) n = 4u;
    if (n == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((n + 255u) / 256u);
    SBN4_GPU_LAUNCH(k0_init_a_poly_kernel, grid, block, 0, to_native_stream(st), fb.d_prime, fb.d_sqrt_kn,
                    fb.d_barrett_m, fb.fb_size, fb.fb_stride, fb.sieve_half, d_ap, d_soln1, d_soln2, d_b_ainv,
                    d_bkt_len, bkt_len_cnt, d_rep_cnt, rep_cnt_n, d_hdr4);
    return check_last_launch();
}

status op_step_chunk(const siqs_gpu_fb_dev &fb, const uint32_t *d_delta, bool add_delta, uint32_t *d_soln1,
                     uint32_t *d_soln2, uint32_t *d_bkt_len, uint32_t bkt_len_cnt, uint32_t *d_rep_cnt,
                     uint32_t rep_cnt_n, gpu::stream_t st) noexcept {
    uint32_t n = fb.fb_size;
    if (d_bkt_len && bkt_len_cnt > n) n = bkt_len_cnt;
    if (d_rep_cnt && rep_cnt_n > n) n = rep_cnt_n;
    if (n == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((n + 255u) / 256u);
    SBN4_GPU_LAUNCH(k0_step_chunk_kernel, grid, block, 0, to_native_stream(st), fb.d_prime, d_delta, fb.fb_size,
                    add_delta ? 1u : 0u, d_soln1, d_soln2, d_bkt_len, bkt_len_cnt, d_rep_cnt, rep_cnt_n);
    return check_last_launch();
}

inline uint32_t choose_adaptive_gy(uint32_t gx, uint32_t b_batch, uint32_t mps) noexcept {
#if SBN4_GPU_CUDA
    const uint32_t target = (mps > 0u ? mps : 64u) * 12u;
#else
    const uint32_t target = (mps > 0u ? mps : 20u) * 8u;
#endif
    uint32_t gy = 1u;
    const uint32_t max_gy = (b_batch >= 4u) ? (b_batch / 4u) : 1u;
    while (gx * gy < target && (gy << 1u) <= max_gy) gy <<= 1u;
    return gy;
}

status op_expand_med_roots(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (!ck.d_med_roots16 || fb.med_end_gpu <= 1u) return ok_status();
    const uint32_t n_med = fb.med_end_gpu - 1u;
#if SBN4_GPU_CUDA
    const uint32_t gx = (n_med + 127u) / 128u;
    const uint32_t gy = (ck.b_batch >= 16u) ? 16u : ck.b_batch;
    const dim3 block(128u);
#else
    const uint32_t gx = (n_med + 255u) / 256u;
    const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors);
    const dim3 block(256u);
#endif
    const dim3 grid(gx, gy);
    auto stream = to_native_stream(st);
    switch (ck.b_batch_log) {
        case 2u:
            SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<2u>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                              d_b_ainv, fb.tier_64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.hi_stride,
                              ck.d_med_roots16, ck.d_med_roots_hi);
            break;
        case 3u:
            SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<3u>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                              d_b_ainv, fb.tier_64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.hi_stride,
                              ck.d_med_roots16, ck.d_med_roots_hi);
            break;
        case 4u:
            SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<4u>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                              d_b_ainv, fb.tier_64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.hi_stride,
                              ck.d_med_roots16, ck.d_med_roots_hi);
            break;
        case 5u:
            SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<5u>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                              d_b_ainv, fb.tier_64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.hi_stride,
                              ck.d_med_roots16, ck.d_med_roots_hi);
            break;
        case 6u:
            SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<6u>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                              d_b_ainv, fb.tier_64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.hi_stride,
                              ck.d_med_roots16, ck.d_med_roots_hi);
            break;
        case 7u:
            SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<7u>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                              d_b_ainv, fb.tier_64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.hi_stride,
                              ck.d_med_roots16, ck.d_med_roots_hi);
            break;
        default:
            return status{code::unsupported, subject::domain};
    }
    return check_last_launch();
}

template <uint32_t B_LOG, bool kStoreFbIdx>
status launch_fused_bucket_m(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                             const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, dim3 grid, dim3 block,
                             native_stream_t stream) noexcept {
#if SBN4_GPU_CUDA
    constexpr uint32_t kCap16 = 480u;  // 30.8 KB -> 3 CTAs/SM with 100 KB MaxShared carveout!
    constexpr uint32_t kCap20 = 384u;  // 30.9 KB -> 3 CTAs/SM with 100 KB MaxShared carveout!
    constexpr uint32_t kCap24 = 320u;  // 30.9 KB -> 3 CTAs/SM with 100 KB MaxShared carveout!
    constexpr uint32_t kCap48 = 160u;  // 31.1 KB -> 3 CTAs/SM with 100 KB MaxShared carveout!
    static bool carveout_set = false;
    if (!carveout_set) {
        (void)cudaFuncSetAttribute(k12_fused_bucket_kernel<B_LOG, 16u, kCap16, kStoreFbIdx>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k12_fused_bucket_kernel<B_LOG, 20u, kCap20, kStoreFbIdx>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k12_fused_bucket_kernel<B_LOG, 24u, kCap24, kStoreFbIdx>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k12_fused_bucket_kernel<B_LOG, 48u, kCap48, kStoreFbIdx>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        carveout_set = true;
    }
#else
    constexpr uint32_t kCap16 = 320u;  // 20.6 KB -> 3 WGs/WGP (48 waves) in 64 KB LDS on gfx1151!
    constexpr uint32_t kCap20 = 256u;  // 20.6 KB -> 3 WGs/WGP (48 waves) in 64 KB LDS on gfx1151!
    constexpr uint32_t kCap24 = 208u;  // 20.2 KB -> 3 WGs/WGP (48 waves) in 64 KB LDS on gfx1151!
    constexpr uint32_t kCap48 = 104u;  // 20.4 KB -> 3 WGs/WGP (48 waves) in 64 KB LDS on gfx1151!
#endif
    if (fb.num_blocks <= 16u) {
        SBN4_GPU_LAUNCH_T4(k12_fused_bucket_kernel, B_LOG, 16u, kCap16, kStoreFbIdx, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride,
                           fb.total_len, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 20u) {
        SBN4_GPU_LAUNCH_T4(k12_fused_bucket_kernel, B_LOG, 20u, kCap20, kStoreFbIdx, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride,
                           fb.total_len, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 24u) {
        SBN4_GPU_LAUNCH_T4(k12_fused_bucket_kernel, B_LOG, 24u, kCap24, kStoreFbIdx, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride,
                           fb.total_len, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 48u) {
        SBN4_GPU_LAUNCH_T4(k12_fused_bucket_kernel, B_LOG, 48u, kCap48, kStoreFbIdx, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride,
                           fb.total_len, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else {
        SBN4_GPU_LAUNCH_T2(k12_direct_bucket_kernel, B_LOG, kStoreFbIdx, grid, block, 0, stream, fb.d_prime, fb.d_logp,
                           d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len,
                           fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    }
    return check_last_launch();
}

template <uint32_t B_LOG>
status launch_fused_bucket_t(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                             const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, dim3 grid, dim3 block,
                             native_stream_t stream) noexcept {
    if (fb.bkt_has_fb_idx) {
        return launch_fused_bucket_m<B_LOG, true>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
    }
    return launch_fused_bucket_m<B_LOG, false>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
}

status op_fused_bucket(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                       const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.med_end_gpu >= fb.fb_size) return ok_status();
    const uint32_t n_large = fb.fb_size - fb.med_end_gpu;
    const uint32_t gx = (n_large + 511u) / 512u;
    const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors);
    const dim3 block(512u);
    const dim3 grid(gy, gx);
    auto stream = to_native_stream(st);
    switch (ck.b_batch_log) {
        case 2u: return launch_fused_bucket_t<2u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 3u: return launch_fused_bucket_t<3u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 4u: return launch_fused_bucket_t<4u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 5u: return launch_fused_bucket_t<5u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 6u: return launch_fused_bucket_t<6u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 7u: return launch_fused_bucket_t<7u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        default: return status{code::unsupported, subject::domain};
    }
}

status op_flat_scatter(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                       const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.med_end_gpu >= fb.fb_size) return ok_status();
    const uint32_t n_large = fb.fb_size - fb.med_end_gpu;
    const uint32_t gx = (n_large + 255u) / 256u;
    const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors);
    const dim3 block(256u);
    const dim3 grid(gx, gy);
    auto stream = to_native_stream(st);
    switch (ck.b_batch_log) {
        case 2u:
            SBN4_GPU_LAUNCH_T(k1_wave32_flat_kernel<2u>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                              d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, ck.flat_cap,
                              ck.d_flat_buf, ck.d_flat_len);
            break;
        case 3u:
            SBN4_GPU_LAUNCH_T(k1_wave32_flat_kernel<3u>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                              d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, ck.flat_cap,
                              ck.d_flat_buf, ck.d_flat_len);
            break;
        case 4u:
            SBN4_GPU_LAUNCH_T(k1_wave32_flat_kernel<4u>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                              d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, ck.flat_cap,
                              ck.d_flat_buf, ck.d_flat_len);
            break;
        case 5u:
            SBN4_GPU_LAUNCH_T(k1_wave32_flat_kernel<5u>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                              d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, ck.flat_cap,
                              ck.d_flat_buf, ck.d_flat_len);
            break;
        case 6u:
            SBN4_GPU_LAUNCH_T(k1_wave32_flat_kernel<6u>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                              d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, ck.flat_cap,
                              ck.d_flat_buf, ck.d_flat_len);
            break;
        case 7u:
            SBN4_GPU_LAUNCH_T(k1_wave32_flat_kernel<7u>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                              d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, ck.flat_cap,
                              ck.d_flat_buf, ck.d_flat_len);
            break;
        default:
            return status{code::unsupported, subject::domain};
    }
    return check_last_launch();
}

status op_radix_bucket(const siqs_gpu_fb_dev &fb, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.med_end_gpu >= fb.fb_size) return ok_status();
    const dim3 block(256u);
    const dim3 grid(ck.radix_wgs, ck.b_batch);
    auto stream = to_native_stream(st);
    if (fb.num_blocks <= 16u) {
        SBN4_GPU_LAUNCH_T2(k2_flat_to_buckets_kernel, 16u, 256u, grid, block, 0, stream, ck.d_flat_buf, ck.d_flat_len,
                           ck.flat_cap, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 24u) {
        SBN4_GPU_LAUNCH_T2(k2_flat_to_buckets_kernel, 24u, 160u, grid, block, 0, stream, ck.d_flat_buf, ck.d_flat_len,
                           ck.flat_cap, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 48u) {
        SBN4_GPU_LAUNCH_T2(k2_flat_to_buckets_kernel, 48u, 80u, grid, block, 0, stream, ck.d_flat_buf, ck.d_flat_len,
                           ck.flat_cap, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else {
        SBN4_GPU_LAUNCH(k2_flat_to_buckets_direct_kernel, grid, block, 0, stream, ck.d_flat_buf, ck.d_flat_len,
                        ck.flat_cap, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    }
    return check_last_launch();
}

template <uint32_t B_LOG>
status launch_sieve_block_t(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                            const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, dim3 grid, dim3 block,
                            native_stream_t stream) noexcept {
    SBN4_GPU_LAUNCH_T(k3_sieve_block_kernel<B_LOG>, grid, block, 0, stream, fb.d_prime, fb.d_barrett32, fb.d_logp,
                      fb.d_block_thresh, d_soln1, d_soln2, d_b_ainv, fb.spv_end, fb.tier_a1_start, fb.tier_b_start,
                      fb.tier_b1_start, fb.tier_c_start, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.num_blocks,
                      ck.d_bkt_data, ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b, ck.d_rep_cnt, ck.d_rep_upos,
                      ck.d_rep_hit_cnt);
    return check_last_launch();
}

status op_sieve_block_32k(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                          const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
#if SBN4_GPU_CUDA
    static bool carveout_configured = false;
    if (!carveout_configured) {
        (void)cudaFuncSetAttribute(k3_sieve_block_fast_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_fast_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_kernel<2u>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_kernel<3u>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_kernel<4u>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_kernel<5u>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_kernel<6u>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_kernel<7u>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        carveout_configured = true;
    }
#endif
    auto stream = to_native_stream(st);
    const dim3 grid(fb.num_blocks, ck.b_batch);
    if (ck.d_med_roots16 != nullptr && fb.d_plog16 != nullptr && fb.d_blk_rem16 != nullptr &&
        (fb.tier_64k_end >= fb.med_end_gpu || (ck.d_med_roots_hi != nullptr && fb.d_blk_rem32 != nullptr))) {
        const dim3 block(512u);
        if (fb.bkt_has_fb_idx) {
            SBN4_GPU_LAUNCH_T(k3_sieve_block_fast_kernel<true>, grid, block, 0, stream, fb.d_plog16, fb.d_blk_rem16,
                              ck.d_med_roots16, fb.d_prime, fb.d_logp, fb.d_blk_rem32, ck.d_med_roots_hi,
                              fb.d_block_thresh, fb.spv_end, fb.tier_a1_start, fb.tier_b_start, fb.tier_b1_start,
                              fb.tier_c_start, fb.tier_64k_end, fb.med_end_gpu, fb.fb_size, fb.med_stride, ck.hi_stride,
                              fb.num_blocks, fb.lp_lut, ck.d_bkt_data, ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b,
                              ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
        } else {
            SBN4_GPU_LAUNCH_T(k3_sieve_block_fast_kernel<false>, grid, block, 0, stream, fb.d_plog16, fb.d_blk_rem16,
                              ck.d_med_roots16, fb.d_prime, fb.d_logp, fb.d_blk_rem32, ck.d_med_roots_hi,
                              fb.d_block_thresh, fb.spv_end, fb.tier_a1_start, fb.tier_b_start, fb.tier_b1_start,
                              fb.tier_c_start, fb.tier_64k_end, fb.med_end_gpu, fb.fb_size, fb.med_stride, ck.hi_stride,
                              fb.num_blocks, fb.lp_lut, ck.d_bkt_data, ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b,
                              ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
        }
        return check_last_launch();
    }
    const dim3 block(256u);
    switch (ck.b_batch_log) {
        case 2u: return launch_sieve_block_t<2u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 3u: return launch_sieve_block_t<3u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 4u: return launch_sieve_block_t<4u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 5u: return launch_sieve_block_t<5u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 6u: return launch_sieve_block_t<6u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        case 7u: return launch_sieve_block_t<7u>(fb, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
        default: return status{code::unsupported, subject::domain};
    }
}

template <uint32_t B_LOG>
status launch_k4b_only(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                       const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, uint32_t start_idx,
                       native_stream_t stream) noexcept {
    if (start_idx >= fb.fb_size) return ok_status();
    const dim3 block(256u);
    const uint32_t n_large = fb.fb_size - start_idx;
    const uint32_t gx = (n_large + 255u) / 256u;
    const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors);
    const dim3 grid_b(gx, gy);
    SBN4_GPU_LAUNCH_T(k4b_resieve_large_bloom_kernel<B_LOG>, grid_b, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                      d_b_ainv, start_idx, fb.fb_size, fb.fb_stride, fb.total_len, ck.max_reps_per_b,
                      ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
    return check_last_launch();
}

template <uint32_t B_LOG>
status launch_resieve_pair(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, native_stream_t stream) noexcept {
    const dim3 block(256u);
    if (fb.tier_c_start > 1u) {
        const uint32_t n_small = fb.tier_c_start - 1u;
        const dim3 grid_a((n_small + 255u) / 256u, ck.b_batch);
        SBN4_GPU_LAUNCH_T(k4a_resieve_small_kernel<B_LOG>, grid_a, block, 0, stream, fb.d_prime, fb.d_pinv32,
                          fb.d_qmax32, d_soln1, d_soln2, d_b_ainv, fb.tier_c_start, fb.fb_stride, ck.max_reps_per_b,
                          ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
        status st = check_last_launch();
        if (!st.ok()) return st;
    }
    return launch_k4b_only<B_LOG>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.tier_c_start, stream);
}

status op_resieve_survivors(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                            const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.fb_size <= 1u) return ok_status();
    auto stream = to_native_stream(st);
    if (ck.d_med_roots16 != nullptr && (fb.tier_64k_end >= fb.med_end_gpu || ck.d_med_roots_hi != nullptr)) {
        if (fb.med_end_gpu > 1u) {
            const uint32_t n_med = fb.med_end_gpu - 1u;
#if SBN4_GPU_CUDA
            const dim3 block(128u);
            const dim3 grid_a((n_med + 127u) / 128u, ck.b_batch);
#else
            const dim3 block(256u);
            const dim3 grid_a((n_med + 255u) / 256u, ck.b_batch);
#endif
            SBN4_GPU_LAUNCH(k4a_resieve_med_fast_kernel, grid_a, block, 0, stream, fb.d_prime, fb.d_pinv32,
                            fb.d_qmax32, ck.d_med_roots16, ck.d_med_roots_hi, fb.tier_64k_end, fb.med_end_gpu,
                            fb.med_stride, ck.hi_stride, ck.max_reps_per_b, ck.max_hits_per_rep, ck.d_rep_cnt,
                            ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
            status rst = check_last_launch();
            if (!rst.ok()) return rst;
        }
        // When `bkt_has_fb_idx == true`, K3 inline bitmap resieve already covered [med_end_gpu .. fb_size) -> skip K4b!
        if (fb.bkt_has_fb_idx || fb.med_end_gpu >= fb.fb_size) return ok_status();
        switch (ck.b_batch_log) {
            case 2u: return launch_k4b_only<2u>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.med_end_gpu, stream);
            case 3u: return launch_k4b_only<3u>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.med_end_gpu, stream);
            case 4u: return launch_k4b_only<4u>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.med_end_gpu, stream);
            case 5u: return launch_k4b_only<5u>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.med_end_gpu, stream);
            case 6u: return launch_k4b_only<6u>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.med_end_gpu, stream);
            case 7u: return launch_k4b_only<7u>(fb, d_soln1, d_soln2, d_b_ainv, ck, fb.med_end_gpu, stream);
            default: return status{code::unsupported, subject::domain};
        }
    }
    switch (ck.b_batch_log) {
        case 2u: return launch_resieve_pair<2u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 3u: return launch_resieve_pair<3u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 4u: return launch_resieve_pair<4u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 5u: return launch_resieve_pair<5u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 6u: return launch_resieve_pair<6u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 7u: return launch_resieve_pair<7u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        default: return status{code::unsupported, subject::domain};
    }
}

status op_tdiv_filter(const siqs_gpu_fb_dev &fb, const siqs_gpu_a_poly_desc *d_ap, const siqs_gpu_chunk_dev &ck,
                      const siqs_gpu_apoly_out &out, uint32_t kn_n, gpu::stream_t st) noexcept {
    if (!fb.d_n || !out.d_hdr) return ok_status();
    auto stream = to_native_stream(st);
    const uint32_t k6_chunks = ck.k6_chunks ? ck.k6_chunks : 1u;
    const uint32_t total_b = k6_chunks * ck.b_batch;
    if (kn_n <= 6u) {
#if SBN4_GPU_CUDA
        const uint32_t gy = (total_b < ck.multiprocessors) ? 2u : 1u;
        const dim3 block(64u);
#else
        const uint32_t gy = (total_b <= ck.multiprocessors) ? 4u : ((total_b <= ck.multiprocessors * 4u) ? 2u : 1u);
        const dim3 block(32u);
#endif
        const dim3 grid(total_b, gy);
        SBN4_GPU_LAUNCH(k6_tdiv_filter_fast_kernel, grid, block, 0, stream, fb.d_prime, fb.d_pinv32, fb.sieve_half,
                        d_ap, fb.d_n, out.a_id, out.chunk_idx, ck.b_batch, ck.max_reps_per_b, ck.max_hits_per_rep,
                        ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits, out.rel_cap, out.fac_cap,
                        out.d_hdr, out.d_rels, out.d_facs);
    } else {
        const dim3 block(64u);
        const dim3 grid(total_b);
        SBN4_GPU_LAUNCH_T(k6_tdiv_filter_kernel<18u>, grid, block, 0, stream, fb.d_prime, fb.d_pinv32, fb.sieve_half,
                          d_ap, fb.d_n, out.a_id, out.chunk_idx, ck.b_batch, ck.max_reps_per_b, ck.max_hits_per_rep,
                          ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits, out.rel_cap, out.fac_cap,
                          out.d_hdr, out.d_rels, out.d_facs);
    }
    return check_last_launch();
}

status op_compact_survivors(const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (!ck.d_pack) return ok_status();
    const dim3 block(256u);
    const dim3 grid(ck.b_batch);
    SBN4_GPU_LAUNCH(k5_compact_survivors_kernel, grid, block, 0, to_native_stream(st), ck.max_reps_per_b,
                    ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits,
                    ck.pack_max_reps, ck.pack_max_hits, ck.d_pack);
    return check_last_launch();
}

status op_gf2_spmv(const uint32_t *d_row_ptr, const uint32_t *d_col_idx, uint32_t nrows, const uint64_t *d_x,
                   uint64_t *d_y, gpu::stream_t st) noexcept {
    if (nrows == 0u) return ok_status();
    const dim3 block(256u);  // 8 threads/row -> 32 rows per workgroup
    const dim3 grid((nrows + 31u) / 32u);
    SBN4_GPU_LAUNCH(k_gf2_spmv_kernel, grid, block, 0, to_native_stream(st), d_row_ptr, d_col_idx, nrows, d_x, d_y);
    return check_last_launch();
}

}  // namespace

siqs_gpu_ops siqs_gpu_default_ops(const gpu::device_info & /*info*/) noexcept {
    siqs_gpu_ops ops{};
    ops.init_a_poly = &op_init_a_poly;
    ops.step_chunk = &op_step_chunk;
    ops.expand_med_roots = &op_expand_med_roots;
    ops.fused_bucket = &op_fused_bucket;
    ops.flat_scatter = &op_flat_scatter;
    ops.radix_bucket = &op_radix_bucket;
    ops.sieve_block_32k = &op_sieve_block_32k;
    ops.resieve_survivors = &op_resieve_survivors;
    ops.tdiv_filter = &op_tdiv_filter;
    ops.compact_survivors = &op_compact_survivors;
    ops.gf2_spmv = &op_gf2_spmv;
    return ops;
}

status siqs_gpu_bind_arch_module(siqs_gpu_ops &ops, const char *module_path) noexcept {
    if (!module_path || !module_path[0]) return status{code::unsupported, subject::domain};
    if (ops.arch_mod) {
        gpu::module_unload(ops.arch_mod);
        ops.arch_mod = nullptr;
    }
    status st = gpu::module_load_file(module_path, ops.arch_mod);
    if (!st.ok()) return st;
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k12_fused_bucket_b4", ops.fn_fused_bucket_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k12_fused_bucket_b5", ops.fn_fused_bucket_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k12_fused_bucket_b6", ops.fn_fused_bucket_b6);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k1_wave32_flat_b4", ops.fn_flat_scatter_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k1_wave32_flat_b5", ops.fn_flat_scatter_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k3_sieve_block_b4", ops.fn_sieve_block_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k3_sieve_block_b5", ops.fn_sieve_block_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k3_sieve_block_b6", ops.fn_sieve_block_b6);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k4_resieve_b4", ops.fn_resieve_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k4_resieve_b5", ops.fn_resieve_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k4_resieve_b6", ops.fn_resieve_b6);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k_gf2_spmv", ops.fn_gf2_spmv);
    return ok_status();
}

void siqs_gpu_release_ops(siqs_gpu_ops &ops) noexcept {
    if (ops.arch_mod) {
        gpu::module_unload(ops.arch_mod);
        ops.arch_mod = nullptr;
    }
    ops.fn_fused_bucket_b4 = nullptr;
    ops.fn_fused_bucket_b5 = nullptr;
    ops.fn_fused_bucket_b6 = nullptr;
    ops.fn_flat_scatter_b4 = nullptr;
    ops.fn_flat_scatter_b5 = nullptr;
    ops.fn_sieve_block_b4 = nullptr;
    ops.fn_sieve_block_b5 = nullptr;
    ops.fn_sieve_block_b6 = nullptr;
    ops.fn_resieve_b4 = nullptr;
    ops.fn_resieve_b5 = nullptr;
    ops.fn_resieve_b6 = nullptr;
    ops.fn_gf2_spmv = nullptr;
}

}  // namespace sbn4::factor
