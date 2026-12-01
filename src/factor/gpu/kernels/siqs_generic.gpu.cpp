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

// Fast Gray-code root advance: handles the 75% common cases (bit 0 = 50%, bit 1 = 25%) directly
// without ctz32 or select_dv chains, uniform across all threads in a CTA.
template <uint32_t B_LOG>
SBN4_GPU_DEV void fast_gray_step(uint32_t t, uint32_t next_t, uint32_t p, const uint32_t (&dv)[B_LOG], uint32_t &r1,
                                 uint32_t &r2) noexcept {
    const uint32_t g_cur = t ^ (t >> 1u);
    const uint32_t g_nxt = next_t ^ (next_t >> 1u);
    const uint32_t diff = g_cur ^ g_nxt;
    uint32_t d;
    bool add;
    if (diff == 1u) {
        d = dv[0];
        add = (g_nxt & 1u) != 0u;
    } else if constexpr (B_LOG >= 2u) {
        if (diff == 2u) {
            d = dv[1];
            add = (g_nxt & 2u) != 0u;
        } else {
            const uint32_t bit = ctz32(diff);
            d = select_dv<B_LOG>(dv, bit);
            add = ((g_nxt >> bit) & 1u) != 0u;
        }
    } else {
        const uint32_t bit = ctz32(diff);
        d = select_dv<B_LOG>(dv, bit);
        add = ((g_nxt >> bit) & 1u) != 0u;
    }
    if (add) {
        r1 += d;
        if (r1 >= p) r1 -= p;
        r2 += d;
        if (r2 >= p) r2 -= p;
    } else {
        r1 = (r1 >= d) ? (r1 - d) : (r1 + p - d);
        r2 = (r2 >= d) ? (r2 - d) : (r2 + p - d);
    }
}

// ============================================================================
// K12 (Fused): Single-pass large-prime scatter (`p >= med_cut`) directly into per-block buckets
// Uses warp-strided CTA load balancing (100% coalesced 128B warp loads + zero small-prime CTA straggler!),
// ping-pong s_cnt[2] (3 barriers instead of 4), tight LDS radix buffer, and 8-warp parallel flush.
// Packed bucket format: (logp << 24) | (pos & 0x7fffu).
// ============================================================================
template <uint32_t B_LOG, uint32_t kMaxBlks, uint32_t kLCap>
SBN4_GPU_GLOBAL void k12_fused_bucket_kernel(const uint32_t *__restrict__ fb_prime,
                                             const uint8_t *__restrict__ fb_logp,
                                             const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                             const uint32_t *__restrict__ b_ainv, uint32_t med_end, uint32_t fb_size,
                                             uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                             uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
                                             uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    SBN4_GPU_SHARED uint32_t s_bkt[kMaxBlks][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[2][kMaxBlks];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxBlks];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5u;
    // Warp-strided CTA assignment: each warp reads 32 contiguous primes (128B coalesced) while
    // every CTA spans [med_end .. fb_size) uniformly -> eliminates CTA stragglers & s_bkt overflow!
    const uint32_t global_warp = warp * gridDim.x + blockIdx.x;
    const uint32_t i = med_end + (global_warp << 5u) + lane;
    const bool active = (i < fb_size) && (soln1[i] != kDisabledRoot);

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (blockIdx.x & sub_mask);

    if (tid < num_blocks) s_cnt[0][tid] = 0u;

    uint32_t p = total_len;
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
    SBN4_GPU_SYNC();

    for (uint32_t step = 0u; step < t_per_wg; ++step) {
        const uint32_t cur = step & 1u;
        const uint32_t t = t_lo + ((b0 - t_lo + step) & sub_mask);
        uint32_t *__restrict__ blen_row = bkt_len + static_cast<size_t>(t) * num_blocks;
        uint32_t *__restrict__ bdata_row = bkt_data + static_cast<size_t>(t) * num_blocks * bkt_cap;

        if (active) {
            for (uint32_t pos = r1; pos < total_len; pos += p) {
                const uint32_t blk = pos >> 15u;
                const uint32_t packed = lp_shift | (pos & 0x7fffu);
                const uint32_t slot = atomicAdd(&s_cnt[cur][blk], 1u);
                if (slot < kLCap) {
                    s_bkt[blk][slot] = packed;
                } else {
                    const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
                    if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = packed;
                }
            }
            for (uint32_t pos = r2; pos < total_len; pos += p) {
                const uint32_t blk = pos >> 15u;
                const uint32_t packed = lp_shift | (pos & 0x7fffu);
                const uint32_t slot = atomicAdd(&s_cnt[cur][blk], 1u);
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
            uint32_t cnt = s_cnt[cur][tid];
            if (cnt > kLCap) cnt = kLCap;
            s_cnt[cur][tid] = cnt;
            s_gbase[tid] = (cnt > 0u) ? atomicAdd(&blen_row[tid], cnt) : 0u;
            s_cnt[cur ^ 1u][tid] = 0u;
        }
        SBN4_GPU_SYNC();

        // Warp-per-bucket parallel coalesced flush (all 8 warps write 8 buckets concurrently!)
        for (uint32_t blk = warp; blk < num_blocks; blk += nwarps) {
            const uint32_t cnt = s_cnt[cur][blk];
            if (cnt == 0u) continue;
            const uint32_t gbase = s_gbase[blk];
            uint32_t *__restrict__ dst = bdata_row + static_cast<size_t>(blk) * bkt_cap;
            for (uint32_t j = lane; j < cnt; j += 32u) {
                if (gbase + j < bkt_cap) dst[gbase + j] = s_bkt[blk][j];
            }
        }

        if (step + 1u < t_per_wg) {
            SBN4_GPU_SYNC();
            if (active) {
                const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
                fast_gray_step<B_LOG>(t, next_t, p, dv, r1, r2);
            }
        }
    }
}

// ============================================================================
// K12_u16 (Sliced 16-bit L2-Resident Buckets):
// Each slice covers primes with logp in {base_log, base_log+1} -> 2-byte uint16_t entry:
//   (logp - base_log) << 15 | (pos & 0x7fffu).
// Halves bucket memory/bandwidth (101 MB -> 50.5 MB on c100_0 B=128 -> 100% 72 MB L2 resident!).
// Launch grid = (gy, total_ctas) so ALL gy copies of Slice 0 launch FIRST at t=0 (zero tail straggler!).
// ============================================================================
template <uint32_t B_LOG, uint32_t kMaxBlks, uint32_t kLCap>
SBN4_GPU_GLOBAL void k12_fused_bucket_u16_kernel(const uint32_t *__restrict__ fb_prime,
                                                 const uint8_t *__restrict__ fb_logp,
                                                 const uint32_t *__restrict__ soln1,
                                                 const uint32_t *__restrict__ soln2,
                                                 const uint32_t *__restrict__ b_ainv, siqs_gpu_slice_desc sd,
                                                 uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                                 uint16_t *__restrict__ bkt_data16, uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    SBN4_GPU_SHARED uint16_t s_bkt[kMaxBlks][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[2][kMaxBlks];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxBlks];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5u;

    const uint32_t y_idx = blockIdx.x;
    const uint32_t gy = gridDim.x;
    const uint32_t x_cta = blockIdx.y;

    uint32_t sl = 0u;
    while (sl + 1u < sd.num_slices && x_cta >= sd.cta_off[sl + 1u]) ++sl;
    const uint32_t local_cta = x_cta - sd.cta_off[sl];
    const uint32_t sl_ctas = sd.cta_off[sl + 1u] - sd.cta_off[sl];
    const uint32_t global_warp = warp * sl_ctas + local_cta;
    const uint32_t i = sd.start[sl] + (global_warp << 5u) + lane;
    const uint32_t sl_end = sd.end[sl];
    const uint32_t base_log = sd.base_log[sl];
    const uint32_t sl_cap = sd.bkt_cap[sl];
    const size_t sl_data_off = static_cast<size_t>(sd.bkt_off[sl]);
    const size_t sl_len_off = static_cast<size_t>(sl) * B_BATCH * num_blocks;

    const bool active = (i < sl_end) && (soln1[i] != kDisabledRoot);
    const uint32_t t_per_wg = B_BATCH / gy;
    const uint32_t t_lo = y_idx * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (x_cta & sub_mask);

    if (tid < num_blocks) s_cnt[0][tid] = 0u;

    uint32_t p = total_len;
    uint32_t hi_bit = 0u;
    uint32_t r1 = total_len;
    uint32_t r2 = total_len;
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = 0u;

    if (active) {
        p = fb_prime[i];
        hi_bit = (static_cast<uint32_t>(fb_logp[i]) - base_log) << 15u;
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
    SBN4_GPU_SYNC();

    for (uint32_t step = 0u; step < t_per_wg; ++step) {
        const uint32_t cur = step & 1u;
        const uint32_t t = t_lo + ((b0 - t_lo + step) & sub_mask);
        uint32_t *__restrict__ blen_row = bkt_len + sl_len_off + static_cast<size_t>(t) * num_blocks;
        uint16_t *__restrict__ bdata_row = bkt_data16 + sl_data_off + static_cast<size_t>(t) * num_blocks * sl_cap;

        auto push_pos = [&](uint32_t pos) noexcept {
            const uint32_t blk = pos >> 15u;
            const uint16_t packed = static_cast<uint16_t>(hi_bit | (pos & 0x7fffu));
            const uint32_t slot = atomicAdd(&s_cnt[cur][blk], 1u);
            if (slot < kLCap) {
                s_bkt[blk][slot] = packed;
            } else {
                const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
                if (gidx < sl_cap) bdata_row[static_cast<size_t>(blk) * sl_cap + gidx] = packed;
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
            uint32_t cnt = s_cnt[cur][tid];
            if (cnt > kLCap) cnt = kLCap;
            s_cnt[cur][tid] = cnt;
            s_gbase[tid] = (cnt > 0u) ? atomicAdd(&blen_row[tid], cnt) : 0u;
            s_cnt[cur ^ 1u][tid] = 0u;
        }
        SBN4_GPU_SYNC();

        for (uint32_t blk = warp; blk < num_blocks; blk += nwarps) {
            const uint32_t cnt = s_cnt[cur][blk];
            if (cnt == 0u) continue;
            const uint32_t gbase = s_gbase[blk];
            uint16_t *__restrict__ dst = bdata_row + static_cast<size_t>(blk) * sl_cap;
            for (uint32_t j = lane; j < cnt; j += 32u) {
                if (gbase + j < sl_cap) dst[gbase + j] = s_bkt[blk][j];
            }
        }

        if (step + 1u < t_per_wg) {
            SBN4_GPU_SYNC();
            if (active) {
                const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
                fast_gray_step<B_LOG>(t, next_t, p, dv, r1, r2);
            }
        }
    }
}

template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k12_direct_bucket_u16_kernel(const uint32_t *__restrict__ fb_prime,
                                                  const uint8_t *__restrict__ fb_logp,
                                                  const uint32_t *__restrict__ soln1,
                                                  const uint32_t *__restrict__ soln2,
                                                  const uint32_t *__restrict__ b_ainv, siqs_gpu_slice_desc sd,
                                                  uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                                  uint16_t *__restrict__ bkt_data16, uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t y_idx = blockIdx.x;
    const uint32_t gy = gridDim.x;
    const uint32_t x_cta = blockIdx.y;
    uint32_t sl = 0u;
    while (sl + 1u < sd.num_slices && x_cta >= sd.cta_off[sl + 1u]) ++sl;
    const uint32_t local_cta = x_cta - sd.cta_off[sl];
    const uint32_t i = sd.start[sl] + local_cta * blockDim.x + threadIdx.x;
    if (i >= sd.end[sl] || soln1[i] == kDisabledRoot) return;

    const uint32_t base_log = sd.base_log[sl];
    const uint32_t sl_cap = sd.bkt_cap[sl];
    const size_t sl_data_off = static_cast<size_t>(sd.bkt_off[sl]);
    const size_t sl_len_off = static_cast<size_t>(sl) * B_BATCH * num_blocks;
    const uint32_t t_per_wg = B_BATCH / gy;
    const uint32_t t_lo = y_idx * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (x_cta & sub_mask);

    const uint32_t p = fb_prime[i];
    const uint32_t hi_bit = (static_cast<uint32_t>(fb_logp[i]) - base_log) << 15u;
    uint32_t r1 = soln1[i];
    uint32_t r2 = soln2[i];
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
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
        uint32_t *__restrict__ blen_row = bkt_len + sl_len_off + static_cast<size_t>(t) * num_blocks;
        uint16_t *__restrict__ bdata_row = bkt_data16 + sl_data_off + static_cast<size_t>(t) * num_blocks * sl_cap;
        for (uint32_t pos = r1; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < sl_cap) bdata_row[static_cast<size_t>(blk) * sl_cap + gidx] = static_cast<uint16_t>(hi_bit | (pos & 0x7fffu));
        }
        for (uint32_t pos = r2; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < sl_cap) bdata_row[static_cast<size_t>(blk) * sl_cap + gidx] = static_cast<uint16_t>(hi_bit | (pos & 0x7fffu));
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

// ============================================================================
// K12_u32_idx (Sliced 32-bit fb_idx-Embedded L2-Resident Buckets):
// Each slice has <= 65536 primes and logp in {base_log, base_log+1}.
// Packed 32-bit bucket entry: ((i - start[sl]) << 16) | ((logp - base_log) << 15) | (pos & 0x7fffu).
// Enables K3 to rescan large-prime buckets directly on survivor blocks -> 100% eliminates K4b!
// ============================================================================
template <uint32_t B_LOG, uint32_t kMaxBlks, uint32_t kLCap>
SBN4_GPU_GLOBAL void k12_fused_bucket_u32_idx_kernel(const uint32_t *__restrict__ fb_prime,
                                                     const uint8_t *__restrict__ fb_logp,
                                                     const uint32_t *__restrict__ soln1,
                                                     const uint32_t *__restrict__ soln2,
                                                     const uint32_t *__restrict__ b_ainv, siqs_gpu_slice_desc sd,
                                                     uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                                     uint32_t *__restrict__ bkt_data,
                                                     uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    SBN4_GPU_SHARED uint32_t s_bkt[kMaxBlks][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[2][kMaxBlks];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxBlks];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5u;

    const uint32_t y_idx = blockIdx.x;
    const uint32_t gy = gridDim.x;
    const uint32_t x_cta = blockIdx.y;

    uint32_t sl = 0u;
    while (sl + 1u < sd.num_slices && x_cta >= sd.cta_off[sl + 1u]) ++sl;
    const uint32_t local_cta = x_cta - sd.cta_off[sl];
    const uint32_t sl_ctas = sd.cta_off[sl + 1u] - sd.cta_off[sl];
    const uint32_t global_warp = warp * sl_ctas + local_cta;
    const uint32_t sl_start = sd.start[sl];
    const uint32_t i = sl_start + (global_warp << 5u) + lane;
    const uint32_t sl_end = sd.end[sl];
    const uint32_t base_log = sd.base_log[sl];
    const uint32_t sl_cap = sd.bkt_cap[sl];
    const size_t sl_data_off = static_cast<size_t>(sd.bkt_off[sl]);
    const size_t sl_len_off = static_cast<size_t>(sl) * B_BATCH * num_blocks;

    const bool active = (i < sl_end) && (soln1[i] != kDisabledRoot);
    const uint32_t t_per_wg = B_BATCH / gy;
    const uint32_t t_lo = y_idx * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (x_cta & sub_mask);

    if (tid < num_blocks) s_cnt[0][tid] = 0u;

    uint32_t p = total_len;
    uint32_t hi_bits = 0u;
    uint32_t r1 = total_len;
    uint32_t r2 = total_len;
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = 0u;

    if (active) {
        p = fb_prime[i];
        hi_bits = ((i - sl_start) << 16u) | ((static_cast<uint32_t>(fb_logp[i]) - base_log) << 15u);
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
    SBN4_GPU_SYNC();

    for (uint32_t step = 0u; step < t_per_wg; ++step) {
        const uint32_t cur = step & 1u;
        const uint32_t t = t_lo + ((b0 - t_lo + step) & sub_mask);
        uint32_t *__restrict__ blen_row = bkt_len + sl_len_off + static_cast<size_t>(t) * num_blocks;
        uint32_t *__restrict__ bdata_row = bkt_data + sl_data_off + static_cast<size_t>(t) * num_blocks * sl_cap;

        auto push_pos = [&](uint32_t pos) noexcept {
            const uint32_t blk = pos >> 15u;
            const uint32_t packed = hi_bits | (pos & 0x7fffu);
            const uint32_t slot = atomicAdd(&s_cnt[cur][blk], 1u);
            if (slot < kLCap) {
                s_bkt[blk][slot] = packed;
            } else {
                const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
                if (gidx < sl_cap) bdata_row[static_cast<size_t>(blk) * sl_cap + gidx] = packed;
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
            uint32_t cnt = s_cnt[cur][tid];
            if (cnt > kLCap) cnt = kLCap;
            s_cnt[cur][tid] = cnt;
            s_gbase[tid] = (cnt > 0u) ? atomicAdd(&blen_row[tid], cnt) : 0u;
            s_cnt[cur ^ 1u][tid] = 0u;
        }
        SBN4_GPU_SYNC();

        for (uint32_t blk = warp; blk < num_blocks; blk += nwarps) {
            const uint32_t cnt = s_cnt[cur][blk];
            if (cnt == 0u) continue;
            const uint32_t gbase = s_gbase[blk];
            uint32_t *__restrict__ dst = bdata_row + static_cast<size_t>(blk) * sl_cap;
            for (uint32_t j = lane; j < cnt; j += 32u) {
                if (gbase + j < sl_cap) dst[gbase + j] = s_bkt[blk][j];
            }
        }

        if (step + 1u < t_per_wg) {
            SBN4_GPU_SYNC();
            if (active) {
                const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
                fast_gray_step<B_LOG>(t, next_t, p, dv, r1, r2);
            }
        }
    }
}

template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k12_direct_bucket_u32_idx_kernel(const uint32_t *__restrict__ fb_prime,
                                                      const uint8_t *__restrict__ fb_logp,
                                                      const uint32_t *__restrict__ soln1,
                                                      const uint32_t *__restrict__ soln2,
                                                      const uint32_t *__restrict__ b_ainv, siqs_gpu_slice_desc sd,
                                                      uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                                      uint32_t *__restrict__ bkt_data,
                                                      uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t y_idx = blockIdx.x;
    const uint32_t gy = gridDim.x;
    const uint32_t x_cta = blockIdx.y;
    uint32_t sl = 0u;
    while (sl + 1u < sd.num_slices && x_cta >= sd.cta_off[sl + 1u]) ++sl;
    const uint32_t local_cta = x_cta - sd.cta_off[sl];
    const uint32_t sl_start = sd.start[sl];
    const uint32_t i = sl_start + local_cta * blockDim.x + threadIdx.x;
    if (i >= sd.end[sl] || soln1[i] == kDisabledRoot) return;

    const uint32_t base_log = sd.base_log[sl];
    const uint32_t sl_cap = sd.bkt_cap[sl];
    const size_t sl_data_off = static_cast<size_t>(sd.bkt_off[sl]);
    const size_t sl_len_off = static_cast<size_t>(sl) * B_BATCH * num_blocks;
    const uint32_t t_per_wg = B_BATCH / gy;
    const uint32_t t_lo = y_idx * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (x_cta & sub_mask);

    const uint32_t p = fb_prime[i];
    const uint32_t hi_bits = ((i - sl_start) << 16u) | ((static_cast<uint32_t>(fb_logp[i]) - base_log) << 15u);
    uint32_t r1 = soln1[i];
    uint32_t r2 = soln2[i];
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = b_ainv[static_cast<size_t>(bit + 1u) * fb_stride + i];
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
        uint32_t *__restrict__ blen_row = bkt_len + sl_len_off + static_cast<size_t>(t) * num_blocks;
        uint32_t *__restrict__ bdata_row = bkt_data + sl_data_off + static_cast<size_t>(t) * num_blocks * sl_cap;
        for (uint32_t pos = r1; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < sl_cap) bdata_row[static_cast<size_t>(blk) * sl_cap + gidx] = hi_bits | (pos & 0x7fffu);
        }
        for (uint32_t pos = r2; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < sl_cap) bdata_row[static_cast<size_t>(blk) * sl_cap + gidx] = hi_bits | (pos & 0x7fffu);
        }
        if (step + 1u < t_per_wg) {
            const uint32_t next_t = t_lo + ((t - t_lo + 1u) & sub_mask);
            fast_gray_step<B_LOG>(t, next_t, p, dv, r1, r2);
        }
    }
}

// Fallback direct scatter for huge >48-block sieves
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k12_direct_bucket_kernel(const uint32_t *__restrict__ fb_prime,
                                              const uint8_t *__restrict__ fb_logp,
                                              const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                              const uint32_t *__restrict__ b_ainv, uint32_t med_end, uint32_t fb_size,
                                              uint32_t fb_stride, uint32_t total_len, uint32_t num_blocks,
                                              uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
                                              uint32_t *__restrict__ bkt_len) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t i = med_end + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fb_size || soln1[i] == kDisabledRoot) return;

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t sub_mask = t_per_wg - 1u;
    const uint32_t b0 = t_lo + (blockIdx.x & sub_mask);

    const uint32_t p = fb_prime[i];
    const uint32_t lp_shift = static_cast<uint32_t>(fb_logp[i]) << 24u;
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
            if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = lp_shift | (pos & 0x7fffu);
        }
        for (uint32_t pos = r2; pos < total_len; pos += p) {
            const uint32_t blk = pos >> 15u;
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = lp_shift | (pos & 0x7fffu);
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
// K0c: Precompute packed per-B medium roots for [0 .. med_end_gpu) ONCE per chunk (~3-6 us, L2-resident!)
//   - p < 65536 ([0 .. med64k_end)): packed uint32_t = (r2 << 16) | r1 (0xffffffffu = disabled)
//   - [med64k_end .. med_end_gpu):   packed uint2    = {r1, r2}        (x=0xffffffffu = disabled)
// Eliminates 20x redundant Gray-code + b_ainv + Barrett fast_mod32 across all block CTAs in K3!
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k0c_expand_med_roots_kernel(const uint32_t *__restrict__ fb_prime,
                                                 const uint32_t *__restrict__ soln1,
                                                 const uint32_t *__restrict__ soln2,
                                                 const uint32_t *__restrict__ b_ainv, uint32_t med64k_end,
                                                 uint32_t med_end, uint32_t fb_stride, uint32_t med_stride,
                                                 uint32_t *__restrict__ soln_p16, uint2 *__restrict__ soln_p32) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= med_end) return;

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t t_hi = t_lo + t_per_wg;
    const bool is_p16 = (i < med64k_end);

    uint32_t r1 = soln1[i];
    if (r1 == kDisabledRoot) {
        if (is_p16) {
            for (uint32_t t = t_lo; t < t_hi; ++t) soln_p16[static_cast<size_t>(t) * med_stride + i] = kDisabledRoot;
        } else if (soln_p32) {
            const uint32_t j = i - med64k_end;
            const uint2 dis = make_uint2(kDisabledRoot, kDisabledRoot);
            for (uint32_t t = t_lo; t < t_hi; ++t) soln_p32[static_cast<size_t>(t) * med_stride + j] = dis;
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

    const uint32_t j32 = is_p16 ? 0u : (i - med64k_end);
    for (uint32_t t = t_lo; t < t_hi; ++t) {
        if (is_p16) {
            soln_p16[static_cast<size_t>(t) * med_stride + i] = (r2 << 16u) | r1;
        } else if (soln_p32) {
            soln_p32[static_cast<size_t>(t) * med_stride + j32] = make_uint2(r1, r2);
        }
        if (t + 1u < t_hi) {
            fast_gray_step<B_LOG>(t, t + 1u, p, dv, r1, r2);
        }
    }
}

// ============================================================================
// K3 Fast: Zero-Barrett, Zero-Gray-Code 32 KB LDS Block Sieve (3 CTAs/SM on sm_89!)
// Reads L2-resident packed roots (d_soln_p16/p32) + static block remainders (d_blk_rem16/32),
// interleaves dual-root ATOMS.ADD loops, and runs 128-bit LDS.128 SWAR threshold scan.
// When `kRescanU32 == true`: reuses `sieve_u32` in-place (EXACT 32,768 B SMEM -> 3 CTAs/SM!)
// to rescan L2-hot u32_idx large-prime buckets directly on survivor blocks (register fast-path
// for blk_n == 1/2, 4 KB SMEM bitmap for blk_n >= 3), 100% eliminating K4b!
// ============================================================================
template <uint32_t kThreads, bool kRescanU32>
#if SBN4_GPU_CUDA
__launch_bounds__(kThreads, 3)
#endif
SBN4_GPU_GLOBAL void k3_sieve_block_fast_kernel(
    const uint32_t *__restrict__ fb_plog16, const uint16_t *__restrict__ blk_rem16,
    const uint32_t *__restrict__ fb_prime, const uint8_t *__restrict__ fb_logp,
    const uint32_t *__restrict__ blk_rem32, const uint8_t *__restrict__ fb_block_thresh,
    const uint32_t *__restrict__ soln_p16, const uint2 *__restrict__ soln_p32, uint32_t spv_end,
    uint32_t tier_a1_start, uint32_t tier_b_start, uint32_t tier_b1_start, uint32_t tier_c_start,
    uint32_t med64k_end, uint32_t med_end_gpu, uint32_t fb_size, uint32_t med_stride, uint32_t num_blocks,
    uint32_t b_batch, siqs_gpu_slice_desc sd, const uint16_t *__restrict__ bkt_data16,
    const uint32_t *__restrict__ bkt_data, const uint32_t *__restrict__ bkt_len, uint32_t bkt_cap,
    uint32_t max_reps_per_b, uint32_t max_hits_per_rep, uint32_t *__restrict__ rep_cnt,
    uint32_t *__restrict__ rep_upos, uint32_t *__restrict__ rep_hit_cnt, uint32_t *__restrict__ rep_hits) {
    SBN4_GPU_SHARED alignas(16) uint32_t sieve_u32[kBlockWords];

    const uint32_t blk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t blk_base = blk << 15u;
    const uint32_t *__restrict__ s16_row = soln_p16 + static_cast<size_t>(t) * med_stride;
    const uint16_t *__restrict__ rem16_row = blk_rem16 + static_cast<size_t>(blk) * med_stride;

    // 1. Vectorized 128-bit zero of 32 KB LDS block
    {
        uint4 *s4 = reinterpret_cast<uint4 *>(sieve_u32);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t k = tid; k < kBlockWords / 4u; k += kThreads) s4[k] = z;
    }
    SBN4_GPU_SYNC();

    auto get_off16 = [&](uint32_t i, uint32_t &p, uint32_t &lp, uint32_t &off1, uint32_t &off2) noexcept -> bool {
        const uint32_t pk = s16_row[i];
        if (pk == kDisabledRoot) return false;
        const uint32_t pl = fb_plog16[i];
        p = pl & 0xffffu;
        lp = pl >> 24u;
        const uint32_t r1 = pk & 0xffffu;
        const uint32_t r2 = pk >> 16u;
        const uint32_t rem = static_cast<uint32_t>(rem16_row[i]);
        off1 = (r1 >= rem) ? (r1 - rem) : (r1 + p - rem);
        off2 = (r2 >= rem) ? (r2 - rem) : (r2 + p - rem);
        return true;
    };

    // 2a. Tier A0: tiny primes [spv_end .. tier_a1_start) (p < 256), 16 threads/prime
    if (spv_end < tier_a1_start) {
        const uint32_t lane16 = tid & 15u;
        const uint32_t p_grp = tid >> 4u;
        constexpr uint32_t stride_p = kThreads >> 4u;
        for (uint32_t i = spv_end + p_grp; i < tier_a1_start; i += stride_p) {
            uint32_t p, lp, o1, o2;
            if (!get_off16(i, p, lp, o1, o2)) continue;
            const uint32_t step16 = p << 4u;
            uint32_t p1 = o1 + lane16 * p;
            uint32_t p2 = o2 + lane16 * p;
            while (p1 < kBlockSize && p2 < kBlockSize) {
                k3_lds_add_byte(sieve_u32, p1, lp);
                k3_lds_add_byte(sieve_u32, p2, lp);
                p1 += step16;
                p2 += step16;
            }
            if (p1 < kBlockSize) k3_lds_add_byte(sieve_u32, p1, lp);
            if (p2 < kBlockSize) k3_lds_add_byte(sieve_u32, p2, lp);
        }
    }

    // 2b. Tier A1: small primes [tier_a1_start .. tier_b_start) (256 <= p < 1024)
    // Uses 8 thr/prime at kThreads=512 (64 primes/iter) or 4 thr/prime at kThreads=256.
    {
        constexpr uint32_t kShift = (kThreads >= 512u) ? 3u : 2u;
        constexpr uint32_t stride_p = kThreads >> kShift;
        const uint32_t lane_g = tid & ((1u << kShift) - 1u);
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

    // 3a. Tier B0: [tier_b_start .. tier_b1_start) (1024 <= p < 4096)
    // Uses 4 thr/prime at kThreads=512 (128 primes/iter, eliminates wave-tail imbalance) or 2 thr/prime at 256.
    {
        constexpr uint32_t kShift = (kThreads >= 512u) ? 2u : 1u;
        constexpr uint32_t stride_p = kThreads >> kShift;
        const uint32_t lane_g = tid & ((1u << kShift) - 1u);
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

    // 4a. Tier C1: [tier_c_start .. med64k_end) (32768 <= p < 65536), packed 16-bit roots
    for (uint32_t i = tier_c_start + tid; i < med64k_end; i += kThreads) {
        uint32_t p, lp, o1, o2;
        if (!get_off16(i, p, lp, o1, o2)) continue;
        if (o1 < kBlockSize) k3_lds_add_byte(sieve_u32, o1, lp);
        if (o2 < kBlockSize) k3_lds_add_byte(sieve_u32, o2, lp);
    }

    // 4b. Tier C2: [med64k_end .. med_end_gpu) (65536 <= p < med_cut), optional uint2 roots
    if (med64k_end < med_end_gpu && soln_p32 && blk_rem32) {
        const uint2 *__restrict__ s32_row = soln_p32 + static_cast<size_t>(t) * med_stride;
        const uint32_t *__restrict__ rem32_row = blk_rem32 + static_cast<size_t>(blk) * med_stride;
        for (uint32_t i = med64k_end + tid; i < med_end_gpu; i += kThreads) {
            const uint32_t j = i - med64k_end;
            const uint2 rr = s32_row[j];
            if (rr.x == kDisabledRoot) continue;
            const uint32_t p = fb_prime[i];
            const uint32_t rem = rem32_row[j];
            const uint32_t lp = static_cast<uint32_t>(fb_logp[i]);
            const uint32_t o1 = (rr.x >= rem) ? (rr.x - rem) : (rr.x + p - rem);
            const uint32_t o2 = (rr.y >= rem) ? (rr.y - rem) : (rr.y + p - rem);
            if (o1 < kBlockSize) k3_lds_add_byte(sieve_u32, o1, lp);
            if (o2 < kBlockSize) k3_lds_add_byte(sieve_u32, o2, lp);
        }
    }

    // 5. Large-prime bucket drain [med_end_gpu .. fb_size)
    if constexpr (kRescanU32) {
        for (uint32_t sl = 0u; sl < sd.num_slices; ++sl) {
            const uint32_t sl_cap = sd.bkt_cap[sl];
            const uint32_t base_log = sd.base_log[sl];
            const size_t sl_len_off = static_cast<size_t>(sl) * b_batch * num_blocks;
            uint32_t blen = bkt_len[sl_len_off + static_cast<size_t>(t) * num_blocks + blk];
            if (blen > sl_cap) blen = sl_cap;
            const uint32_t *__restrict__ bptr =
                bkt_data + static_cast<size_t>(sd.bkt_off[sl]) +
                (static_cast<size_t>(t) * num_blocks + blk) * sl_cap;
            const uint32_t blen4 = blen >> 2u;
            const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
            for (uint32_t k = tid; k < blen4; k += kThreads) {
                const uint4 v = bptr4[k];
                k3_lds_add_byte(sieve_u32, v.x & 0x7fffu, base_log + ((v.x >> 15u) & 1u));
                k3_lds_add_byte(sieve_u32, v.y & 0x7fffu, base_log + ((v.y >> 15u) & 1u));
                k3_lds_add_byte(sieve_u32, v.z & 0x7fffu, base_log + ((v.z >> 15u) & 1u));
                k3_lds_add_byte(sieve_u32, v.w & 0x7fffu, base_log + ((v.w >> 15u) & 1u));
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                const uint32_t e = bptr[k];
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, base_log + ((e >> 15u) & 1u));
            }
        }
    } else if (sd.num_slices > 0u && bkt_data16) {
        // 16-bit sliced L2-resident drain: 8 hits per single 128-bit LDG.E.128 load!
        for (uint32_t sl = 0u; sl < sd.num_slices; ++sl) {
            const uint32_t sl_cap = sd.bkt_cap[sl];
            const uint32_t base_log = sd.base_log[sl];
            const size_t sl_len_off = static_cast<size_t>(sl) * b_batch * num_blocks;
            uint32_t blen = bkt_len[sl_len_off + static_cast<size_t>(t) * num_blocks + blk];
            if (blen > sl_cap) blen = sl_cap;
            const uint16_t *__restrict__ bptr =
                bkt_data16 + static_cast<size_t>(sd.bkt_off[sl]) +
                (static_cast<size_t>(t) * num_blocks + blk) * sl_cap;
            const uint32_t blen8 = blen >> 3u;
            const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
            auto emit_pair = [&](uint32_t pair) noexcept {
                const uint32_t e0 = pair & 0xffffu;
                const uint32_t e1 = pair >> 16u;
                k3_lds_add_byte(sieve_u32, e0 & 0x7fffu, base_log + (e0 >> 15u));
                k3_lds_add_byte(sieve_u32, e1 & 0x7fffu, base_log + (e1 >> 15u));
            };
            for (uint32_t k = tid; k < blen8; k += kThreads) {
                const uint4 v = bptr4[k];
                emit_pair(v.x);
                emit_pair(v.y);
                emit_pair(v.z);
                emit_pair(v.w);
            }
            for (uint32_t k = (blen8 << 3u) + tid; k < blen; k += kThreads) {
                const uint32_t e = static_cast<uint32_t>(bptr[k]);
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, base_log + (e >> 15u));
            }
        }
    } else if (med_end_gpu < fb_size && bkt_data) {
        uint32_t blen = bkt_len[static_cast<size_t>(t) * num_blocks + blk];
        if (blen > bkt_cap) blen = bkt_cap;
        const uint32_t *__restrict__ bptr = bkt_data + (static_cast<size_t>(t) * num_blocks + blk) * bkt_cap;
        if ((bkt_cap & 3u) == 0u) {
            const uint32_t blen4 = blen >> 2u;
            const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
            for (uint32_t k = tid; k < blen4; k += kThreads) {
                const uint4 v = bptr4[k];
                k3_lds_add_byte(sieve_u32, v.x & 0x7fffu, v.x >> 24u);
                k3_lds_add_byte(sieve_u32, v.y & 0x7fffu, v.y >> 24u);
                k3_lds_add_byte(sieve_u32, v.z & 0x7fffu, v.z >> 24u);
                k3_lds_add_byte(sieve_u32, v.w & 0x7fffu, v.w >> 24u);
            }
            for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                const uint32_t e = bptr[k];
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, e >> 24u);
            }
        } else {
            for (uint32_t k = tid; k < blen; k += kThreads) {
                const uint32_t e = bptr[k];
                k3_lds_add_byte(sieve_u32, e & 0x7fffu, e >> 24u);
            }
        }
    }
    SBN4_GPU_SYNC();

    // 6. Compact single-copy 128-bit (`uint4` LDS.128) exact SWAR threshold scan
    const uint8_t thresh = fb_block_thresh[blk];
    const bool lo_th = (thresh <= 128u);
    const uint32_t add_mask = static_cast<uint32_t>(lo_th ? (128u - thresh) : (256u - thresh)) * 0x01010101u;
    auto tst = [&](uint32_t w) noexcept {
        const uint32_t sum = (w & 0x7f7f7f7fu) + add_mask;
        return lo_th ? ((w | sum) & 0x80808080u) : (sum & (w & 0x80808080u));
    };
    const uint4 *s4 = reinterpret_cast<const uint4 *>(sieve_u32);

    if constexpr (!kRescanU32) {
        for (uint32_t k = tid; k < kBlockWords / 4u; k += kThreads) {
            const uint4 v = s4[k];
            if ((tst(v.x) | tst(v.y) | tst(v.z) | tst(v.w)) != 0u) {
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t w = ws[j];
                    if (tst(w) != 0u) {
                        const uint32_t wb = blk_base + ((k << 4u) | (j << 2u));
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            const uint8_t val = static_cast<uint8_t>((w >> (b << 3u)) & 0xffu);
                            if (val >= thresh) {
                                const uint32_t slot = atomicAdd(&rep_cnt[t], 1u);
                                if (slot < max_reps_per_b) {
                                    const uint32_t out_idx = t * max_reps_per_b + slot;
                                    rep_upos[out_idx] = wb + b;
                                    rep_hit_cnt[out_idx] = 0u;
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        // 6b+7. Zero-extra-SMEM survivor capture + L2-hot u32_idx large-prime bucket rescan!
        // Preserves EXACT 32,768 B SMEM (3 CTAs/SM = 100% Ada occupancy) by accumulating bits in
        // register mask `my_mask[]`, early-exiting ~60% empty blocks via hardware __syncthreads_count,
        // and reusing dead `sieve_u32` in-place ONLY on survivor blocks!
        constexpr uint32_t kIters = (kBlockWords / 4u) / kThreads;
        constexpr uint32_t kMaskWords = (kIters + 3u) / 4u;
        uint64_t my_mask[kMaskWords];
#pragma unroll
        for (uint32_t m = 0u; m < kMaskWords; ++m) my_mask[m] = 0ull;

        for (uint32_t it = 0u; it < kIters; ++it) {
            const uint32_t k = tid + it * kThreads;
            const uint4 v = s4[k];
            if ((tst(v.x) | tst(v.y) | tst(v.z) | tst(v.w)) != 0u) {
                uint32_t m16 = 0u;
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t w = ws[j];
                    if (tst(w) != 0u) {
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            if (static_cast<uint8_t>((w >> (b << 3u)) & 0xffu) >= thresh) {
                                m16 |= (1u << ((j << 2u) | b));
                            }
                        }
                    }
                }
                my_mask[it >> 2u] |= (static_cast<uint64_t>(m16) << ((it & 3u) << 4u));
            }
        }
        bool has_any = false;
#pragma unroll
        for (uint32_t m = 0u; m < kMaskWords; ++m) has_any = has_any || (my_mask[m] != 0ull);
        if (__syncthreads_count(has_any ? 1 : 0) == 0) return;

        // `sieve_u32` is now 100% dead after the __syncthreads_count barrier: reuse in-place!
        // Layout: [0..1023] = 4 KB exact survivor bitmap (blk_n >= 3 only), [1024] = blk_n, [1025..] = (slot<<15)|off
        if (tid == 0u) sieve_u32[1024u] = 0u;
        SBN4_GPU_SYNC();

        if (has_any) {
#pragma unroll
            for (uint32_t m = 0u; m < kMaskWords; ++m) {
                uint64_t bits = my_mask[m];
                while (bits != 0ull) {
                    const uint32_t bpos = ctz64(bits);
                    bits &= bits - 1ull;
                    const uint32_t it = (m << 2u) | (bpos >> 4u);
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

        if (blk_n == 1u) {
            // Fast path (~75% of survivor blocks on c100_0): pure register compare, ZERO SMEM bitmap work!
            const uint32_t pk0 = sieve_u32[1025u];
            const uint32_t off0 = pk0 & 0x7fffu;
            const uint32_t ridx0 = t * max_reps_per_b + (pk0 >> 15u);
            for (uint32_t sl = 0u; sl < sd.num_slices; ++sl) {
                const uint32_t sl_cap = sd.bkt_cap[sl];
                const uint32_t sl_start = sd.start[sl];
                const size_t sl_len_off = static_cast<size_t>(sl) * b_batch * num_blocks;
                uint32_t blen = bkt_len[sl_len_off + static_cast<size_t>(t) * num_blocks + blk];
                if (blen > sl_cap) blen = sl_cap;
                const uint32_t *__restrict__ bptr =
                    bkt_data + static_cast<size_t>(sd.bkt_off[sl]) +
                    (static_cast<size_t>(t) * num_blocks + blk) * sl_cap;
                const uint32_t blen4 = blen >> 2u;
                const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
                for (uint32_t k = tid; k < blen4; k += kThreads) {
                    const uint4 v = bptr4[k];
                    const bool hx = ((v.x & 0x7fffu) == off0);
                    const bool hy = ((v.y & 0x7fffu) == off0);
                    const bool hz = ((v.z & 0x7fffu) == off0);
                    const bool hw = ((v.w & 0x7fffu) == off0);
                    if (hx | hy | hz | hw) {
                        if (hx) emit_hit(ridx0, sl_start + (v.x >> 16u));
                        if (hy) emit_hit(ridx0, sl_start + (v.y >> 16u));
                        if (hz) emit_hit(ridx0, sl_start + (v.z >> 16u));
                        if (hw) emit_hit(ridx0, sl_start + (v.w >> 16u));
                    }
                }
                for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                    const uint32_t e = bptr[k];
                    if ((e & 0x7fffu) == off0) emit_hit(ridx0, sl_start + (e >> 16u));
                }
            }
        } else if (blk_n == 2u) {
            // Fast path (~20% of survivor blocks on c100_0): 2-register compare, ZERO SMEM bitmap work!
            const uint32_t pk0 = sieve_u32[1025u];
            const uint32_t pk1 = sieve_u32[1026u];
            const uint32_t off0 = pk0 & 0x7fffu;
            const uint32_t off1 = pk1 & 0x7fffu;
            const uint32_t ridx0 = t * max_reps_per_b + (pk0 >> 15u);
            const uint32_t ridx1 = t * max_reps_per_b + (pk1 >> 15u);
            auto chk2 = [&](uint32_t e, uint32_t sl_start) noexcept {
                const uint32_t pos = e & 0x7fffu;
                if (pos == off0) emit_hit(ridx0, sl_start + (e >> 16u));
                else if (pos == off1) emit_hit(ridx1, sl_start + (e >> 16u));
            };
            for (uint32_t sl = 0u; sl < sd.num_slices; ++sl) {
                const uint32_t sl_cap = sd.bkt_cap[sl];
                const uint32_t sl_start = sd.start[sl];
                const size_t sl_len_off = static_cast<size_t>(sl) * b_batch * num_blocks;
                uint32_t blen = bkt_len[sl_len_off + static_cast<size_t>(t) * num_blocks + blk];
                if (blen > sl_cap) blen = sl_cap;
                const uint32_t *__restrict__ bptr =
                    bkt_data + static_cast<size_t>(sd.bkt_off[sl]) +
                    (static_cast<size_t>(t) * num_blocks + blk) * sl_cap;
                const uint32_t blen4 = blen >> 2u;
                const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
                for (uint32_t k = tid; k < blen4; k += kThreads) {
                    const uint4 v = bptr4[k];
                    const uint32_t px = v.x & 0x7fffu, py = v.y & 0x7fffu, pz = v.z & 0x7fffu, pw = v.w & 0x7fffu;
                    if ((px == off0) | (px == off1) | (py == off0) | (py == off1) |
                        (pz == off0) | (pz == off1) | (pw == off0) | (pw == off1)) {
                        chk2(v.x, sl_start);
                        chk2(v.y, sl_start);
                        chk2(v.z, sl_start);
                        chk2(v.w, sl_start);
                    }
                }
                for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                    chk2(bptr[k], sl_start);
                }
            }
        } else {
            // General path (blk_n >= 3): 4 KB exact 32768-bit bitmap in `sieve_u32[0..1023]`
            {
                uint4 *bm4 = reinterpret_cast<uint4 *>(sieve_u32);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t k = tid; k < 256u; k += kThreads) bm4[k] = z;
            }
            SBN4_GPU_SYNC();
            const uint32_t capped_n = (blk_n < 7167u) ? blk_n : 7167u;
            for (uint32_t j = tid; j < capped_n; j += kThreads) {
                const uint32_t off = sieve_u32[1025u + j] & 0x7fffu;
                atomicOr(&sieve_u32[off >> 5u], 1u << (off & 31u));
            }
            SBN4_GPU_SYNC();
            auto chk_bm = [&](uint32_t e, uint32_t sl_start) noexcept {
                const uint32_t pos = e & 0x7fffu;
                if ((sieve_u32[pos >> 5u] & (1u << (pos & 31u))) != 0u) {
                    for (uint32_t j = 0u; j < capped_n; ++j) {
                        const uint32_t pk = sieve_u32[1025u + j];
                        if ((pk & 0x7fffu) == pos) {
                            emit_hit(t * max_reps_per_b + (pk >> 15u), sl_start + (e >> 16u));
                            break;
                        }
                    }
                }
            };
            for (uint32_t sl = 0u; sl < sd.num_slices; ++sl) {
                const uint32_t sl_cap = sd.bkt_cap[sl];
                const uint32_t sl_start = sd.start[sl];
                const size_t sl_len_off = static_cast<size_t>(sl) * b_batch * num_blocks;
                uint32_t blen = bkt_len[sl_len_off + static_cast<size_t>(t) * num_blocks + blk];
                if (blen > sl_cap) blen = sl_cap;
                const uint32_t *__restrict__ bptr =
                    bkt_data + static_cast<size_t>(sd.bkt_off[sl]) +
                    (static_cast<size_t>(t) * num_blocks + blk) * sl_cap;
                const uint32_t blen4 = blen >> 2u;
                const uint4 *__restrict__ bptr4 = reinterpret_cast<const uint4 *>(bptr);
                for (uint32_t k = tid; k < blen4; k += kThreads) {
                    const uint4 v = bptr4[k];
                    chk_bm(v.x, sl_start);
                    chk_bm(v.y, sl_start);
                    chk_bm(v.z, sl_start);
                    chk_bm(v.w, sl_start);
                }
                for (uint32_t k = (blen4 << 2u) + tid; k < blen; k += kThreads) {
                    chk_bm(bptr[k], sl_start);
                }
            }
        }
    }
}

// ============================================================================
// K4a_p16 (Zero-Gray-Code, Zero-b_ainv): Exact Hensel Resieve for [1 .. med_end_gpu)
// Reuses L2-resident per-B roots `soln_p16` / `soln_p32` already computed by K0c!
// Paired with K12_u32_idx + K3_fast<kThreads, true> (which covers [med_end_gpu .. fb_size)),
// this completely eliminates K4b and shrinks K4 by >10x!
// ============================================================================
SBN4_GPU_GLOBAL void k4a_resieve_p16_kernel(
    const uint32_t *__restrict__ fb_prime, const uint32_t *__restrict__ fb_pinv32,
    const uint32_t *__restrict__ fb_qmax32, const uint32_t *__restrict__ soln_p16,
    const uint2 *__restrict__ soln_p32, uint32_t med64k_end, uint32_t med_end, uint32_t med_stride,
    uint32_t total_len, uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
    const uint32_t *__restrict__ rep_cnt, const uint32_t *__restrict__ rep_upos,
    uint32_t *__restrict__ rep_hit_cnt, uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t kTile = 256u;
    SBN4_GPU_SHARED uint32_t s_upos[kTile];

    const uint32_t tid = threadIdx.x;
    const uint32_t t = blockIdx.y;
    uint32_t cnt = rep_cnt[t];
    if (cnt == 0u) return;
    if (cnt > max_reps_per_b) cnt = max_reps_per_b;

    const uint32_t i = 1u + blockIdx.x * blockDim.x + tid;
    bool active = (i < med_end);
    uint32_t p = 1u, pinv32 = 1u, qmax32 = 0u, pr1 = 0u, pr2 = 0u;
    if (active) {
        uint32_t r1 = kDisabledRoot, r2 = kDisabledRoot;
        if (i < med64k_end) {
            const uint32_t pk = soln_p16[static_cast<size_t>(t) * med_stride + i];
            if (pk != kDisabledRoot) {
                r1 = pk & 0xffffu;
                r2 = pk >> 16u;
            }
        } else if (soln_p32) {
            const uint2 rr = soln_p32[static_cast<size_t>(t) * med_stride + (i - med64k_end)];
            r1 = rr.x;
            r2 = rr.y;
        }
        if (r1 == kDisabledRoot || (r1 >= total_len && r2 >= total_len)) {
            active = false;
        } else {
            p = fb_prime[i];
            pinv32 = fb_pinv32[i];
            qmax32 = fb_qmax32[i];
            pr1 = p - r1;
            pr2 = p - r2;
        }
    }

    for (uint32_t base = 0u; base < cnt; base += kTile) {
        const uint32_t tile_n = (cnt - base < kTile) ? (cnt - base) : kTile;
        const uint32_t rep_row = t * max_reps_per_b + base;
        if (tid < tile_n) s_upos[tid] = rep_upos[rep_row + tid];
        SBN4_GPU_SYNC();

        if (active) {
#pragma unroll 4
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
        if (base + kTile < cnt) SBN4_GPU_SYNC();
    }
}

// ============================================================================
// K4a (Gray-Code Ping-Pong): Exact Zero-Division Hensel Resieve for [1 .. split_idx)
// Loads p/pinv32/qmax32/soln/dv[] ONCE across t_per_wg B-polys, uses ping-pong s_upos[2][256]
// (ONLY 1 __syncthreads() per B-poly!), unrolls inner loop 4x, and handles p >= total_len directly.
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k4a_resieve_small_kernel(const uint32_t *__restrict__ fb_prime,
                                              const uint32_t *__restrict__ fb_pinv32,
                                              const uint32_t *__restrict__ fb_qmax32,
                                              const uint32_t *__restrict__ soln1,
                                              const uint32_t *__restrict__ soln2,
                                              const uint32_t *__restrict__ b_ainv, uint32_t split_idx,
                                              uint32_t fb_stride, uint32_t total_len, uint32_t max_reps_per_b,
                                              uint32_t max_hits_per_rep, const uint32_t *__restrict__ rep_cnt,
                                              const uint32_t *__restrict__ rep_upos,
                                              uint32_t *__restrict__ rep_hit_cnt,
                                              uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    constexpr uint32_t kTile = 256u;
    SBN4_GPU_SHARED uint32_t s_upos[2][kTile];

    const uint32_t tid = threadIdx.x;
    const uint32_t i = 1u + blockIdx.x * blockDim.x + tid;
    const bool active = (i < split_idx) && (soln1[i] != kDisabledRoot);

    const uint32_t t_per_wg = B_BATCH / gridDim.y;
    const uint32_t t_lo = blockIdx.y * t_per_wg;
    const uint32_t t_hi = t_lo + t_per_wg;

    uint32_t p = 1u, pinv32 = 1u, qmax32 = 0u, r1 = 0u, r2 = 0u;
    uint32_t dv[B_LOG];
#pragma unroll
    for (uint32_t bit = 0u; bit < B_LOG; ++bit) dv[bit] = 0u;

    if (active) {
        p = fb_prime[i];
        pinv32 = fb_pinv32[i];
        qmax32 = fb_qmax32[i];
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

    const bool direct_cmp = (p >= total_len);
    uint32_t cur = 0u;
    for (uint32_t t = t_lo; t < t_hi; ++t) {
        uint32_t cnt = rep_cnt[t];
        if (cnt > max_reps_per_b) cnt = max_reps_per_b;

        const uint32_t pr1 = p - r1;
        const uint32_t pr2 = p - r2;
        const bool maybe_hit = active && (r1 < total_len || r2 < total_len);

        for (uint32_t base = 0u; base < cnt; base += kTile) {
            const uint32_t tile_n = (cnt - base < kTile) ? (cnt - base) : kTile;
            const uint32_t rep_row = t * max_reps_per_b + base;
            if (tid < tile_n) s_upos[cur][tid] = rep_upos[rep_row + tid];
            SBN4_GPU_SYNC();

            if (maybe_hit) {
                if (direct_cmp) {
#pragma unroll 4
                    for (uint32_t k = 0u; k < tile_n; ++k) {
                        const uint32_t u = s_upos[cur][k];
                        if (u == r1 || u == r2) {
                            const uint32_t ridx = rep_row + k;
                            const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
                            if (hslot < max_hits_per_rep) {
                                rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = i;
                            }
                        }
                    }
                } else {
#pragma unroll 4
                    for (uint32_t k = 0u; k < tile_n; ++k) {
                        const uint32_t u = s_upos[cur][k];
                        if (((u + pr1) * pinv32) <= qmax32 || ((u + pr2) * pinv32) <= qmax32) {
                            const uint32_t ridx = rep_row + k;
                            const uint32_t hslot = atomicAdd(&rep_hit_cnt[ridx], 1u);
                            if (hslot < max_hits_per_rep) {
                                rep_hits[static_cast<size_t>(ridx) * max_hits_per_rep + hslot] = i;
                            }
                        }
                    }
                }
            }
            cur ^= 1u;
        }

        if (t + 1u < t_hi && active) {
            fast_gray_step<B_LOG>(t, t + 1u, p, dv, r1, r2);
        }
    }
}

// ============================================================================
// K4b (Triple-Buffered Rotating Hash Table): O(1) LDS Hash-Table Resieve for [split_idx .. fb_size)
// Uses 3 rotating 512-entry tables (~6.9 KB LDS, 6 CTAs/SM max occupancy!) so clearing slot (s-2)
// overlaps filling slot (s) -> ONLY 1 SINGLE __syncthreads() per B-poly (3x fewer barriers!).
// ============================================================================
template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k4b_resieve_large_bloom_kernel(const uint32_t *__restrict__ fb_prime,
                                                    const uint32_t *__restrict__ soln1,
                                                    const uint32_t *__restrict__ soln2,
                                                    const uint32_t *__restrict__ b_ainv, uint32_t split_idx,
                                                    uint32_t fb_size, uint32_t fb_stride, uint32_t total_len,
                                                    uint32_t max_reps_per_b, uint32_t max_hits_per_rep,
                                                    const uint32_t *__restrict__ rep_cnt,
                                                    const uint32_t *__restrict__ rep_upos,
                                                    uint32_t *__restrict__ rep_hit_cnt,
                                                    uint32_t *__restrict__ rep_hits) {
    constexpr uint32_t B_BATCH = 1u << B_LOG;
    constexpr uint32_t kTile = 126u;
    constexpr uint32_t kHtSize = 512u;
    constexpr uint32_t kHtMask = kHtSize - 1u;
    SBN4_GPU_SHARED uint32_t s_ht[3][kHtSize];
    SBN4_GPU_SHARED uint16_t s_used[3][kTile];

    const uint32_t tid = threadIdx.x;
    // Launch grid = (gy, gx) so all gy copies of the smallest-prime CTAs launch FIRST at t=0 (zero tail straggler!).
    const uint32_t i = split_idx + blockIdx.y * blockDim.x + tid;
    const bool active = (i < fb_size) && (soln1[i] != kDisabledRoot);

    const uint32_t t_per_wg = B_BATCH / gridDim.x;
    const uint32_t t_lo = blockIdx.x * t_per_wg;
    const uint32_t t_hi = t_lo + t_per_wg;

    for (uint32_t s = tid; s < kHtSize; s += blockDim.x) {
        s_ht[0][s] = 0xffffffffu;
        s_ht[1][s] = 0xffffffffu;
        s_ht[2][s] = 0xffffffffu;
    }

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

    const bool single_hit_p = (p >= total_len);
    uint32_t prev_tn0 = 0u, prev_tn1 = 0u, prev_tn2 = 0u;
    uint32_t slot = 0u;  // 0, 1, 2 rotating

    for (uint32_t t = t_lo; t < t_hi; ++t) {
        uint32_t cnt = rep_cnt[t];
        if (cnt > max_reps_per_b) cnt = max_reps_per_b;

        for (uint32_t base = 0u; base < cnt; base += kTile) {
            const uint32_t tile_n = (cnt - base < kTile) ? (cnt - base) : kTile;
            const uint32_t rep_row = t * max_reps_per_b + base;
            const uint32_t cur = slot;
            const uint32_t clr = (slot == 2u) ? 0u : (slot + 1u);
            const uint32_t clr_n = (clr == 0u) ? prev_tn0 : ((clr == 1u) ? prev_tn1 : prev_tn2);
            if (tid < clr_n) s_ht[clr][s_used[clr][tid]] = 0xffffffffu;
            if (clr == 0u) prev_tn0 = 0u;
            else if (clr == 1u) prev_tn1 = 0u;
            else prev_tn2 = 0u;

            if (tid < tile_n) {
                const uint32_t u = rep_upos[rep_row + tid];
                const uint32_t entry = (tid << 24u) | u;
                uint32_t h = (u ^ (u >> 9u)) & kHtMask;
                while (atomicCAS(&s_ht[cur][h], 0xffffffffu, entry) != 0xffffffffu) h = (h + 1u) & kHtMask;
                s_used[cur][tid] = static_cast<uint16_t>(h);
            }
            if (cur == 0u) prev_tn0 = tile_n;
            else if (cur == 1u) prev_tn1 = tile_n;
            else prev_tn2 = tile_n;
            SBN4_GPU_SYNC();

            if (active) {
                auto probe_pos = [&](uint32_t pos) noexcept {
                    uint32_t h = (pos ^ (pos >> 9u)) & kHtMask;
                    uint32_t e = s_ht[cur][h];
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
                        e = s_ht[cur][h];
                    }
                };
                if (single_hit_p) {
                    if (r1 < total_len) probe_pos(r1);
                    if (r2 < total_len) probe_pos(r2);
                } else {
                    for (uint32_t pos = r1; pos < total_len; pos += p) probe_pos(pos);
                    for (uint32_t pos = r2; pos < total_len; pos += p) probe_pos(pos);
                }
            }
            slot = clr;
        }

        if (t + 1u < t_hi && active) {
            fast_gray_step<B_LOG>(t, t + 1u, p, dv, r1, r2);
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

// Exact base-2 strong probable prime test for odd n >= 3 (matches CPU is_sprp2_u64 bit-for-bit!).
SBN4_GPU_DEV bool gpu_is_sprp2_u64(uint64_t n) noexcept {
    if (n < 3ull || (n & 1ull) == 0ull) return n == 2ull;
    const uint64_t ninv = gpu_binvert64(n);
    const uint64_t one = (0ull - n) % n;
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

SBN4_GPU_DEV bool dev_eval_q_fast(uint32_t u_pos, uint32_t sieve_half, uint32_t is_q2, uint64_t a0, uint64_t a1,
                                  uint64_t a2, uint64_t a_inv64, uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3,
                                  uint8_t b_neg, uint64_t kn0, uint64_t kn1, uint64_t kn2, uint64_t kn3, uint64_t kn4,
                                  uint64_t kn5, uint64_t &q0, uint64_t &q1, uint64_t &q2, uint64_t &q3,
                                  uint8_t &q_neg_out, bool &direct_zero) noexcept {
    direct_zero = false;
    const int64_t x = static_cast<int64_t>(u_pos) - static_cast<int64_t>(sieve_half);
    const int64_t mx = is_q2 ? (x * 2ll) : x;
    const uint8_t mneg = (mx < 0ll) ? 1u : 0u;
    const uint64_t amx = mneg ? (static_cast<uint64_t>(-(mx + 1ll)) + 1ull) : static_cast<uint64_t>(mx);

    // ax = a * |mx| (3x1 -> 4 limbs)
    uint64_t ax0 = a0 * amx;
    uint64_t c = umulhi64(a0, amx);
    uint64_t lo = a1 * amx, hi = umulhi64(a1, amx);
    uint64_t ax1 = lo + c; c = hi + ((ax1 < lo) ? 1ull : 0ull);
    lo = a2 * amx; hi = umulhi64(a2, amx);
    uint64_t ax2 = lo + c;
    uint64_t ax3 = hi + ((ax2 < lo) ? 1ull : 0ull);

    // u = |ax + cur_b| (sign discarded before squaring!)
    uint64_t u0, u1, u2, u3;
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
        // Compare ax vs b
        bool ax_ge_b = (ax3 != b3) ? (ax3 > b3) : ((ax2 != b2) ? (ax2 > b2) : ((ax1 != b1) ? (ax1 > b1) : (ax0 >= b0)));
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

    // Symmetric 10-mul 4x4 squaring -> 8 scalar limbs p0..p7 (ZERO arrays, 6 fewer 64x64 muls!)
    uint64_t c0 = 0ull, c1 = 0ull, c2 = 0ull;
    dev_add_prod(u0, u1, c0, c1, c2);
    const uint64_t s1 = c0; c0 = c1; c1 = c2; c2 = 0ull;
    dev_add_prod(u0, u2, c0, c1, c2);
    const uint64_t s2 = c0; c0 = c1; c1 = c2; c2 = 0ull;
    dev_add_prod(u0, u3, c0, c1, c2); dev_add_prod(u1, u2, c0, c1, c2);
    const uint64_t s3 = c0; c0 = c1; c1 = c2; c2 = 0ull;
    dev_add_prod(u1, u3, c0, c1, c2);
    const uint64_t s4 = c0; c0 = c1; c1 = c2; c2 = 0ull;
    dev_add_prod(u2, u3, c0, c1, c2);
    const uint64_t s5 = c0;
    const uint64_t s6 = c1;

    uint64_t p7 = s6 >> 63u;
    uint64_t p6 = (s6 << 1u) | (s5 >> 63u);
    uint64_t p5 = (s5 << 1u) | (s4 >> 63u);
    uint64_t p4 = (s4 << 1u) | (s3 >> 63u);
    uint64_t p3 = (s3 << 1u) | (s2 >> 63u);
    uint64_t p2 = (s2 << 1u) | (s1 >> 63u);
    uint64_t p1 = s1 << 1u;
    uint64_t p0 = u0 * u0;
    uint64_t dc = umulhi64(u0, u0);
    uint64_t tm = p1 + dc;
    uint64_t ca = (tm < p1) ? 1ull : 0ull;
    p1 = tm;
    auto add_diag = [&](uint64_t u, uint64_t &lo_p, uint64_t &hi_p) noexcept {
        const uint64_t dlo = u * u;
        const uint64_t dhi = umulhi64(u, u);
        const uint64_t t0 = lo_p + dlo;
        const uint64_t c0a = (t0 < lo_p) ? 1ull : 0ull;
        lo_p = t0 + ca;
        ca = c0a + ((lo_p < t0) ? 1ull : 0ull);
        const uint64_t t1 = hi_p + dhi;
        const uint64_t c1a = (t1 < hi_p) ? 1ull : 0ull;
        hi_p = t1 + ca;
        ca = c1a + ((hi_p < t1) ? 1ull : 0ull);
    };
    add_diag(u1, p2, p3);
    add_diag(u2, p4, p5);
    {
        const uint64_t dlo = u3 * u3;
        const uint64_t dhi = umulhi64(u3, u3);
        const uint64_t t0 = p6 + dlo;
        const uint64_t c0a = (t0 < p6) ? 1ull : 0ull;
        p6 = t0 + ca;
        ca = c0a + ((p6 < t0) ? 1ull : 0ull);
        p7 = p7 + dhi + ca;
    }

    // Compare u^2 (p0..p7) vs kN (kn0..kn5, 0, 0)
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
        auto sub1 = [&](uint64_t x, uint64_t y) noexcept -> uint64_t {
            const uint64_t d1 = x - y;
            const uint64_t b1 = (x < y) ? 1ull : 0ull;
            const uint64_t d2 = d1 - br;
            br = b1 | ((d1 < br) ? 1ull : 0ull);
            return d2;
        };
        r0 = sub1(a0_, b0_); r1 = sub1(a1_, b1_); r2 = sub1(a2_, b2_); r3 = sub1(a3_, b3_);
        r4 = sub1(a4_, b4_); r5 = sub1(a5_, b5_); r6 = sub1(a6_, b6_); r7 = sub1(a7_, b7_);
    };
    if (q_neg_out) {
        sub8(p0, p1, p2, p3, p4, p5, p6, p7, kn0, kn1, kn2, kn3, kn4, kn5, 0ull, 0ull, p0, p1, p2, p3, p4, p5, p6, p7);
    } else {
        sub8(p0, p1, p2, p3, p4, p5, p6, p7, p0, p1, p2, p3, p4, p5, p6, p7, kn0, kn1, kn2, kn3, kn4, kn5, 0ull, 0ull);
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

    // Exact 2-adic Hensel division q = diff / a (4 unrolled scalar steps, ZERO loops/arrays!)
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

    if (tid == 0u) {
        uint32_t cnt = rep_cnt[t];
        if (cnt > max_reps_per_b) {
            if (blockIdx.y == 0u) atomicAdd(&out_hdr[2], cnt - max_reps_per_b);
            cnt = max_reps_per_b;
        }
        s_cnt = cnt;
        if (cnt > 0u) {
            if (blockIdx.y == 0u) atomicAdd(&out_hdr[3], cnt);
            const uint32_t sub = t / b_batch;
            const uint32_t lt = t - sub * b_batch;
            const uint32_t rc = chunk_idx + sub;
            const uint32_t b_idx = (rc & 1u) ? (rc * b_batch + (b_batch - 1u - lt))
                                             : (rc * b_batch + lt);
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
    if (cnt == 0u) return;

    const uint32_t b_idx = s_b_idx;
    const uint32_t is_q2 = s_is_q2;
    const uint32_t a_cnt = s_a_cnt;
    const uint32_t k_cnt = s_k_cnt;
    const uint32_t use_dlp = s_use_dlp;
    const uint64_t a0 = s_a[0], a1 = s_a[1], a2 = s_a[2], a_inv64 = s_a_inv64;
    const uint64_t b0 = s_b[0], b1 = s_b[1], b2 = s_b[2], b3 = s_b[3];
    const uint8_t b_neg = s_b_neg;
    const uint64_t kn0 = s_kn[0], kn1 = s_kn[1], kn2 = s_kn[2], kn3 = s_kn[3], kn4 = s_kn[4], kn5 = s_kn[5];
    const uint64_t lp1 = s_lp1, lp2 = s_lp2, pmax2_lo = s_pmax2_lo, pmax2_hi = s_pmax2_hi;

    const uint32_t rep_row = t * max_reps_per_b;
    const uint32_t stride = gridDim.y * blockDim.x;
    for (uint32_t k = blockIdx.y + tid * gridDim.y; k < cnt; k += stride) {
        const uint32_t ridx = rep_row + k;
        const uint32_t u_pos = rep_upos[ridx];
        uint32_t hc = rep_hit_cnt[ridx];
        if (hc > max_hits_per_rep) hc = max_hits_per_rep;
        const uint32_t *__restrict__ hit_ptr = rep_hits + static_cast<size_t>(ridx) * max_hits_per_rep;

        uint64_t q0 = 0ull, q1 = 0ull, q2 = 0ull, q3 = 0ull;
        uint8_t q_neg = 0u;
        bool direct_zero = false;
        if (!dev_eval_q_fast(u_pos, sieve_half, is_q2, a0, a1, a2, a_inv64, b0, b1, b2, b3, b_neg, kn0, kn1, kn2, kn3,
                             kn4, kn5, q0, q1, q2, q3, q_neg, direct_zero)) {
            continue;
        }
        if (direct_zero) {
            const uint32_t rslot = atomicAdd(&out_hdr[0], 1u);
            if (rslot < rel_cap) {
                siqs_gpu_rel_rec rec{};
                rec.cof = 0ull;
                rec.a_id = a_id;
                rec.x = static_cast<int32_t>(u_pos) - static_cast<int32_t>(sieve_half);
                rec.b_idx = static_cast<uint16_t>(b_idx);
                rec.kind = 3u;
                rec.is_q2 = static_cast<uint8_t>(is_q2);
                out_rels[rslot] = rec;
            } else {
                atomicAdd(&out_hdr[2], 1u);
            }
            continue;
        }

        uint16_t fac_cnt = 0u;
        dev_strip_factors_fast<false>(q0, q1, q2, q3, s_a_fb, a_cnt, s_k_fb, k_cnt, fb_prime, fb_pinv32, hit_ptr, hc,
                                      nullptr, fac_cnt);

        // Reject ~96% non-smooth survivors immediately on GPU!
        if ((q1 | q2 | q3) != 0ull) continue;
        const uint64_t cof = (q0 == 0ull) ? 1ull : q0;
        uint8_t kind = 255u;
        if (cof == 1ull) {
            kind = 0u;
        } else if (cof <= lp1) {
            const bool ge_pmax2 = (pmax2_hi == 0ull && cof >= pmax2_lo);
            if (ge_pmax2 && !gpu_is_sprp2_u64(cof)) continue;
            kind = 1u;
        } else if (use_dlp != 0u && cof <= lp2) {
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
        (void)dev_eval_q_fast(u_pos, sieve_half, is_q2, a0, a1, a2, a_inv64, b0, b1, b2, b3, b_neg, kn0, kn1, kn2, kn3,
                              kn4, kn5, q0, q1, q2, q3, q_neg2, dz2);
        uint16_t fac_cnt2 = 0u;
        dev_strip_factors_fast<true>(q0, q1, q2, q3, s_a_fb, a_cnt, s_k_fb, k_cnt, fb_prime, fb_pinv32, hit_ptr, hc,
                                     out_facs + foff, fac_cnt2);

        siqs_gpu_rel_rec rec{};
        rec.cof = cof;
        rec.a_id = a_id;
        rec.x = static_cast<int32_t>(u_pos) - static_cast<int32_t>(sieve_half);
        rec.fac_off = foff;
        rec.b_idx = static_cast<uint16_t>(b_idx);
        rec.fac_cnt = fac_cnt2;
        rec.kind = kind;
        rec.q_neg = q_neg;
        rec.is_q2 = static_cast<uint8_t>(is_q2);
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
            const uint32_t sub = t / b_batch;
            const uint32_t lt = t - sub * b_batch;
            const uint32_t rc = chunk_idx + sub;
            const uint32_t b_idx = (rc & 1u) ? (rc * b_batch + (b_batch - 1u - lt))
                                             : (rc * b_batch + lt);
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
// GF(2)^64 CSR SpMV: Sub-warp coalesced `col_idx` loads + read-only cache gather + warp-shuffle XOR
// Uses 32 threads/row (1 full warp/row) on CUDA (~905-978 GB/s on sm_89) and 8 threads/row on HIP.
// ============================================================================
template <uint32_t kSub>
SBN4_GPU_GLOBAL void k_gf2_spmv_kernel(const uint32_t *__restrict__ row_ptr,
                                       const uint32_t *__restrict__ col_idx, uint32_t nrows,
                                       const uint64_t *__restrict__ x, uint64_t *__restrict__ y) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = gid / kSub;
    const uint32_t sub = gid & (kSub - 1u);
    const bool valid = (r < nrows);

    uint64_t acc = 0ull;
    if (valid) {
        const uint32_t lo = gpu::prim::ro_load_u32(&row_ptr[r]);
        const uint32_t hi = gpu::prim::ro_load_u32(&row_ptr[r + 1u]);
        uint64_t acc0 = 0ull, acc1 = 0ull;
        uint32_t k = lo + sub;
        for (; k + kSub < hi; k += 2u * kSub) {
            acc0 ^= gpu::prim::ro_load_u64(&x[gpu::prim::ro_load_u32(&col_idx[k])]);
            acc1 ^= gpu::prim::ro_load_u64(&x[gpu::prim::ro_load_u32(&col_idx[k + kSub])]);
        }
        acc = acc0 ^ acc1;
        for (; k < hi; k += kSub) acc ^= gpu::prim::ro_load_u64(&x[gpu::prim::ro_load_u32(&col_idx[k])]);
    }
    if constexpr (kSub >= 32u) acc ^= shfl_xor64(acc, 16);
    if constexpr (kSub >= 16u) acc ^= shfl_xor64(acc, 8);
    if constexpr (kSub >= 8u) acc ^= shfl_xor64(acc, 4);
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

inline uint32_t choose_adaptive_gy(uint32_t gx, uint32_t b_batch, uint32_t mps, uint32_t mult = 8u,
                                   uint32_t min_t_per_wg = 4u) noexcept {
    const uint32_t target = (mps > 0u ? mps : 20u) * mult;
    uint32_t gy = 1u;
    const uint32_t max_gy = (b_batch >= min_t_per_wg) ? (b_batch / min_t_per_wg) : 1u;
    while (gx * gy < target && (gy << 1u) <= max_gy) gy <<= 1u;
    return gy;
}

template <uint32_t B_LOG>
status launch_fused_bucket_t(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                             const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, dim3 grid, dim3 block,
                             native_stream_t stream) noexcept {
    if (fb.num_blocks <= 16u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_kernel, B_LOG, 16u, 128u, grid, block, 0, stream, fb.d_prime, fb.d_logp,
                           d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len,
                           fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 24u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_kernel, B_LOG, 24u, 96u, grid, block, 0, stream, fb.d_prime, fb.d_logp,
                           d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len,
                           fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 48u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_kernel, B_LOG, 48u, 64u, grid, block, 0, stream, fb.d_prime, fb.d_logp,
                           d_soln1, d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len,
                           fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else {
        SBN4_GPU_LAUNCH_T(k12_direct_bucket_kernel<B_LOG>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                          d_soln2, d_b_ainv, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.total_len, fb.num_blocks,
                          ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    }
    return check_last_launch();
}

template <uint32_t B_LOG>
status launch_fused_bucket_u16_t(const siqs_gpu_fb_dev &fb, const siqs_gpu_slice_desc &sd, const uint32_t *d_soln1,
                                 const uint32_t *d_soln2, const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck,
                                 dim3 grid, dim3 block, native_stream_t stream) noexcept {
#if SBN4_GPU_CUDA
    constexpr uint32_t kCap16 = 320u;
    constexpr uint32_t kCap24 = 320u;  // 24*320*2+288 = 15.6 KB -> 3 CTAs/SM (<48 KB, 80 KB L1) & ZERO Slice-0 overflow!
    constexpr uint32_t kCap48 = 160u;
#else
    constexpr uint32_t kCap16 = 256u;
    constexpr uint32_t kCap24 = 192u;
    constexpr uint32_t kCap48 = 96u;
#endif
    if (fb.num_blocks <= 16u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_u16_kernel, B_LOG, 16u, kCap16, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks,
                           ck.d_bkt_data16, ck.d_bkt_len);
    } else if (fb.num_blocks <= 24u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_u16_kernel, B_LOG, 24u, kCap24, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks,
                           ck.d_bkt_data16, ck.d_bkt_len);
    } else if (fb.num_blocks <= 48u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_u16_kernel, B_LOG, 48u, kCap48, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks,
                           ck.d_bkt_data16, ck.d_bkt_len);
    } else {
        SBN4_GPU_LAUNCH_T(k12_direct_bucket_u16_kernel<B_LOG>, grid, block, 0, stream, fb.d_prime, fb.d_logp, d_soln1,
                          d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks, ck.d_bkt_data16,
                          ck.d_bkt_len);
    }
    return check_last_launch();
}

template <uint32_t B_LOG>
status launch_fused_bucket_u32_idx_t(const siqs_gpu_fb_dev &fb, const siqs_gpu_slice_desc &sd, const uint32_t *d_soln1,
                                     const uint32_t *d_soln2, const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck,
                                     dim3 grid, dim3 block, native_stream_t stream) noexcept {
#if SBN4_GPU_CUDA
    constexpr uint32_t kCap16 = 320u;
    constexpr uint32_t kCap24 = 320u;  // 24*320*4+288 = 31.0 KB -> 3 CTAs/SM with 100 KB MaxShared carveout!
    constexpr uint32_t kCap48 = 160u;
    static bool carveout_set = false;
    if (!carveout_set) {
        (void)cudaFuncSetAttribute(k12_fused_bucket_u32_idx_kernel<B_LOG, 16u, kCap16>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k12_fused_bucket_u32_idx_kernel<B_LOG, 24u, kCap24>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k12_fused_bucket_u32_idx_kernel<B_LOG, 48u, kCap48>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        carveout_set = true;
    }
#else
    constexpr uint32_t kCap16 = 192u;
    constexpr uint32_t kCap24 = 128u;
    constexpr uint32_t kCap48 = 64u;
#endif
    if (fb.num_blocks <= 16u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_u32_idx_kernel, B_LOG, 16u, kCap16, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks,
                           ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 24u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_u32_idx_kernel, B_LOG, 24u, kCap24, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks,
                           ck.d_bkt_data, ck.d_bkt_len);
    } else if (fb.num_blocks <= 48u) {
        SBN4_GPU_LAUNCH_T3(k12_fused_bucket_u32_idx_kernel, B_LOG, 48u, kCap48, grid, block, 0, stream, fb.d_prime,
                           fb.d_logp, d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks,
                           ck.d_bkt_data, ck.d_bkt_len);
    } else {
        SBN4_GPU_LAUNCH_T(k12_direct_bucket_u32_idx_kernel<B_LOG>, grid, block, 0, stream, fb.d_prime, fb.d_logp,
                          d_soln1, d_soln2, d_b_ainv, sd, fb.fb_stride, fb.total_len, fb.num_blocks, ck.d_bkt_data,
                          ck.d_bkt_len);
    }
    return check_last_launch();
}

status op_fused_bucket(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                       const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.med_end_gpu >= fb.fb_size) return ok_status();
    auto stream = to_native_stream(st);
    const bool use_u32_idx = (fb.slices.num_slices > 0u && fb.slices.total_ctas > 0u && fb.slices.mode == 2u && ck.d_bkt_data);
    const bool use_u16 = (!use_u32_idx && fb.slices.num_slices > 0u && fb.slices.total_ctas > 0u && ck.d_bkt_data16);
    if (use_u32_idx || use_u16) {
        siqs_gpu_slice_desc sd = fb.slices;
#if SBN4_GPU_CUDA
        // blockDim=512 (16 warps): halves CTAs & global bkt_len atomics, 3 CTAs/SM = 100% Ada occupancy!
        // mult=12 with min_t_per_wg=4 saturates all 128 SMs across c70..c100 (gy=8 on c100_0, gy=16 on c90/c95).
        constexpr uint32_t kBdim = 512u;
        uint32_t cta_acc = 0u;
        for (uint32_t s = 0u; s < sd.num_slices; ++s) {
            sd.cta_off[s] = cta_acc;
            cta_acc += (sd.end[s] - sd.start[s] + (kBdim - 1u)) / kBdim;
        }
        sd.cta_off[sd.num_slices] = cta_acc;
        sd.total_ctas = cta_acc;
        const dim3 block(kBdim);
        const uint32_t gx = sd.total_ctas;
        const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 12u, 8u);
#else
        const dim3 block(256u);
        const uint32_t gx = sd.total_ctas;
        const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 8u);
#endif
        // Launch grid = (gy, gx) so all gy copies of Slice 0 launch FIRST at t=0!
        const dim3 grid(gy, gx);
        if (use_u32_idx) {
            switch (ck.b_batch_log) {
                case 2u: return launch_fused_bucket_u32_idx_t<2u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
                case 3u: return launch_fused_bucket_u32_idx_t<3u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
                case 4u: return launch_fused_bucket_u32_idx_t<4u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
                case 5u: return launch_fused_bucket_u32_idx_t<5u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
                case 6u: return launch_fused_bucket_u32_idx_t<6u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
                case 7u: return launch_fused_bucket_u32_idx_t<7u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
                default: return status{code::unsupported, subject::domain};
            }
        }
        switch (ck.b_batch_log) {
            case 2u: return launch_fused_bucket_u16_t<2u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
            case 3u: return launch_fused_bucket_u16_t<3u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
            case 4u: return launch_fused_bucket_u16_t<4u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
            case 5u: return launch_fused_bucket_u16_t<5u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
            case 6u: return launch_fused_bucket_u16_t<6u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
            case 7u: return launch_fused_bucket_u16_t<7u>(fb, sd, d_soln1, d_soln2, d_b_ainv, ck, grid, block, stream);
            default: return status{code::unsupported, subject::domain};
        }
    }
    const dim3 block(256u);
    const uint32_t n_large = fb.fb_size - fb.med_end_gpu;
    const uint32_t gx = (n_large + 255u) / 256u;
#if SBN4_GPU_CUDA
    const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 16u);
#else
    const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 8u);
#endif
    const dim3 grid(gx, gy);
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
status launch_k0c_expand_t(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, native_stream_t stream) noexcept {
    if (fb.med_end_gpu == 0u) return ok_status();
#if SBN4_GPU_CUDA
    const uint32_t gx = (fb.med_end_gpu + 127u) / 128u;
    const uint32_t gy = (ck.b_batch >= 16u) ? 16u : ck.b_batch;
    const dim3 block(128u);
#else
    const uint32_t gx = (fb.med_end_gpu + 255u) / 256u;
    const uint32_t gy = (ck.b_batch >= 8u) ? 8u : ck.b_batch;
    const dim3 block(256u);
#endif
    const dim3 grid(gx, gy);
    uint2 *soln_p32 = reinterpret_cast<uint2 *>(ck.d_soln_p32);
    SBN4_GPU_LAUNCH_T(k0c_expand_med_roots_kernel<B_LOG>, grid, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                      d_b_ainv, fb.med64k_end, fb.med_end_gpu, fb.fb_stride, fb.med_stride, ck.d_soln_p16, soln_p32);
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
    constexpr uint32_t kFastThreads = 512u;
    static bool carveout_configured = false;
    if (!carveout_configured) {
        (void)cudaFuncSetAttribute(k3_sieve_block_fast_kernel<kFastThreads, false>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(k3_sieve_block_fast_kernel<kFastThreads, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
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
#else
    constexpr uint32_t kFastThreads = 256u;
#endif
    auto stream = to_native_stream(st);
    // Fast precomputed-root path (eliminates 20x redundant Gray-code + Barrett mod across all block CTAs!)
    if (ck.d_soln_p16 && fb.d_blk_rem16 && fb.d_plog16 && fb.med_stride > 0u) {
        status st0 = ok_status();
        switch (ck.b_batch_log) {
            case 2u: st0 = launch_k0c_expand_t<2u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream); break;
            case 3u: st0 = launch_k0c_expand_t<3u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream); break;
            case 4u: st0 = launch_k0c_expand_t<4u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream); break;
            case 5u: st0 = launch_k0c_expand_t<5u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream); break;
            case 6u: st0 = launch_k0c_expand_t<6u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream); break;
            case 7u: st0 = launch_k0c_expand_t<7u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream); break;
            default: return status{code::unsupported, subject::domain};
        }
        if (!st0.ok()) return st0;
        const dim3 block(kFastThreads);
        const dim3 grid(fb.num_blocks, ck.b_batch);
        const uint2 *soln_p32 = reinterpret_cast<const uint2 *>(ck.d_soln_p32);
        const bool rescan_u32 =
            (fb.slices.num_slices > 0u && fb.slices.mode == 2u && ck.d_bkt_data && ck.d_rep_hits != nullptr);
        if (rescan_u32) {
            SBN4_GPU_LAUNCH_T2(k3_sieve_block_fast_kernel, kFastThreads, true, grid, block, 0, stream, fb.d_plog16,
                               fb.d_blk_rem16, fb.d_prime, fb.d_logp, fb.d_blk_rem32, fb.d_block_thresh, ck.d_soln_p16,
                               soln_p32, fb.spv_end, fb.tier_a1_start, fb.tier_b_start, fb.tier_b1_start,
                               fb.tier_c_start, fb.med64k_end, fb.med_end_gpu, fb.fb_size, fb.med_stride, fb.num_blocks,
                               ck.b_batch, fb.slices, ck.d_bkt_data16, ck.d_bkt_data, ck.d_bkt_len, ck.bkt_cap,
                               ck.max_reps_per_b, ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt,
                               ck.d_rep_hits);
        } else {
            SBN4_GPU_LAUNCH_T2(k3_sieve_block_fast_kernel, kFastThreads, false, grid, block, 0, stream, fb.d_plog16,
                               fb.d_blk_rem16, fb.d_prime, fb.d_logp, fb.d_blk_rem32, fb.d_block_thresh, ck.d_soln_p16,
                               soln_p32, fb.spv_end, fb.tier_a1_start, fb.tier_b_start, fb.tier_b1_start,
                               fb.tier_c_start, fb.med64k_end, fb.med_end_gpu, fb.fb_size, fb.med_stride, fb.num_blocks,
                               ck.b_batch, fb.slices, ck.d_bkt_data16, ck.d_bkt_data, ck.d_bkt_len, ck.bkt_cap,
                               ck.max_reps_per_b, ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt,
                               ck.d_rep_hits);
        }
        return check_last_launch();
    }

    const dim3 block(256u);
    const dim3 grid(fb.num_blocks, ck.b_batch);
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
status launch_resieve_pair(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, native_stream_t stream) noexcept {
    const dim3 block(256u);
    const uint32_t split_idx =
        (fb.k4_split_idx > 1u && fb.k4_split_idx <= fb.fb_size) ? fb.k4_split_idx : fb.tier_c_start;
    if (split_idx > 1u) {
        const uint32_t n_small = split_idx - 1u;
        const uint32_t gx = (n_small + 255u) / 256u;
        const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 12u);
        const dim3 grid_a(gx, gy);
        SBN4_GPU_LAUNCH_T(k4a_resieve_small_kernel<B_LOG>, grid_a, block, 0, stream, fb.d_prime, fb.d_pinv32,
                          fb.d_qmax32, d_soln1, d_soln2, d_b_ainv, split_idx, fb.fb_stride, fb.total_len,
                          ck.max_reps_per_b, ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt,
                          ck.d_rep_hits);
        status st = check_last_launch();
        if (!st.ok()) return st;
    }
    if (split_idx < fb.fb_size) {
        const uint32_t n_large = fb.fb_size - split_idx;
        const uint32_t gx = (n_large + 255u) / 256u;
#if SBN4_GPU_CUDA
        const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 16u);
#else
        const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors, 8u);
#endif
        // Launch grid = (gy, gx) so all gy copies of the smallest-prime CTAs launch FIRST at t=0!
        const dim3 grid_b(gy, gx);
        SBN4_GPU_LAUNCH_T(k4b_resieve_large_bloom_kernel<B_LOG>, grid_b, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                          d_b_ainv, split_idx, fb.fb_size, fb.fb_stride, fb.total_len, ck.max_reps_per_b,
                          ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
        return check_last_launch();
    }
    return ok_status();
}

status op_resieve_survivors(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                            const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.fb_size <= 1u) return ok_status();
    auto stream = to_native_stream(st);
    // When large primes [med_end_gpu .. fb_size) were already rescanned inside K3 (slices.mode == 2)
    // or all primes fit inside [0 .. med_end_gpu), run ONLY zero-Gray-code K4a_p16 over [1 .. med_end_gpu)!
    const bool use_k4a_p16 =
        ck.d_soln_p16 && fb.med_stride > 0u &&
        ((fb.slices.mode == 2u && fb.slices.num_slices > 0u && ck.d_bkt_data) || (fb.med_end_gpu >= fb.fb_size));
    if (use_k4a_p16) {
        const uint32_t med_end = (fb.med_end_gpu < fb.fb_size) ? fb.med_end_gpu : fb.fb_size;
        if (med_end <= 1u) return ok_status();
        const uint32_t n_med = med_end - 1u;
        const dim3 block(256u);
        const dim3 grid((n_med + 255u) / 256u, ck.b_batch);
        const uint2 *soln_p32 = reinterpret_cast<const uint2 *>(ck.d_soln_p32);
        SBN4_GPU_LAUNCH(k4a_resieve_p16_kernel, grid, block, 0, stream, fb.d_prime, fb.d_pinv32, fb.d_qmax32,
                        ck.d_soln_p16, soln_p32, fb.med64k_end, med_end, fb.med_stride, fb.total_len,
                        ck.max_reps_per_b, ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt,
                        ck.d_rep_hits);
        return check_last_launch();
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
    const uint32_t chunk_b = out.chunk_b_batch ? out.chunk_b_batch : ck.b_batch;
    if (kn_n <= 6u) {
        const uint32_t gy = (ck.b_batch < ck.multiprocessors) ? 2u : 1u;
        const dim3 block(64u);
        const dim3 grid(ck.b_batch, gy);
        SBN4_GPU_LAUNCH(k6_tdiv_filter_fast_kernel, grid, block, 0, stream, fb.d_prime, fb.d_pinv32, fb.sieve_half,
                        d_ap, fb.d_n, out.a_id, out.chunk_idx, chunk_b, ck.max_reps_per_b, ck.max_hits_per_rep,
                        ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits, out.rel_cap, out.fac_cap,
                        out.d_hdr, out.d_rels, out.d_facs);
    } else {
        const dim3 block(64u);
        const dim3 grid(ck.b_batch);
        SBN4_GPU_LAUNCH_T(k6_tdiv_filter_kernel<18u>, grid, block, 0, stream, fb.d_prime, fb.d_pinv32, fb.sieve_half,
                          d_ap, fb.d_n, out.a_id, out.chunk_idx, chunk_b, ck.max_reps_per_b, ck.max_hits_per_rep,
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
    const dim3 block(256u);
#if SBN4_GPU_CUDA
    const dim3 grid((nrows + 7u) / 8u);  // 32 threads/row (1 full warp/row) -> ~978 GB/s (97% GDDR6X peak on sm_89!)
    SBN4_GPU_LAUNCH_T(k_gf2_spmv_kernel<32u>, grid, block, 0, to_native_stream(st), d_row_ptr, d_col_idx, nrows, d_x,
                      d_y);
#else
    const dim3 grid((nrows + 31u) / 32u);  // 8 threads/row -> 32 rows/CTA (optimal on gfx1151)
    SBN4_GPU_LAUNCH_T(k_gf2_spmv_kernel<8u>, grid, block, 0, to_native_stream(st), d_row_ptr, d_col_idx, nrows, d_x,
                      d_y);
#endif
    return check_last_launch();
}

}  // namespace

siqs_gpu_ops siqs_gpu_default_ops(const gpu::device_info & /*info*/) noexcept {
    siqs_gpu_ops ops{};
    ops.init_a_poly = &op_init_a_poly;
    ops.step_chunk = &op_step_chunk;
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
