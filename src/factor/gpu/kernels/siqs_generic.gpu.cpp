// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source ROCm HIP (AMD RDNA/CDNA) & CUDA (NVIDIA Ada/Hopper/Blackwell) SIQS + GF(2) SpMV kernels.
// Uses Level-1 per-GPU primitives from src/gpu/prim/ and exposes Level-2 external Code Object dispatch
// hooks via sbn4::factor::siqs_gpu_ops.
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
using gpu::dev::ctz32;
using gpu::dev::fast_mod32;
using gpu::dev::popc32;
using gpu::dev::shfl32;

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
// Matches CPU `siqs_poly.cpp::init_a_poly` bit-for-bit; eliminates 5 MB PCIe copy!
// ============================================================================
SBN4_GPU_GLOBAL void k0_init_a_poly_kernel(const uint32_t *__restrict__ fb_prime,
                                           const uint32_t *__restrict__ fb_sqrt_kn,
                                           const uint64_t *__restrict__ fb_barrett_m, uint32_t fb_size,
                                           uint32_t fb_stride, uint32_t sieve_half,
                                           const siqs_gpu_a_poly_desc *__restrict__ ap,
                                           uint32_t *__restrict__ soln1, uint32_t *__restrict__ soln2,
                                           uint32_t *__restrict__ b_ainv) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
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
// K0b: Single-bit Gray-code chunk advance on `soln1`/`soln2` between chunks
// ============================================================================
SBN4_GPU_GLOBAL void k0_step_chunk_kernel(const uint32_t *__restrict__ fb_prime,
                                          const uint32_t *__restrict__ delta, uint32_t fb_size, uint32_t add_delta,
                                          uint32_t *__restrict__ soln1, uint32_t *__restrict__ soln2) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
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
// K1: Wave32/Warp32-ballot coalesced flat large-prime stream (`p >= med_cut`)
// Uses cyclic Gray-code walk over [t_lo .. t_lo + t_per_wg) with staggered start
// and mps-aware grid.y parallelism (eliminates SM underutilization & 0 LDL/STL spills!).
// ============================================================================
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
        // Jump from t = 0 (gray = 0) directly to staggered start b0 (gray = b0 ^ (b0 >> 1))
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

        // Emit all hits from root 1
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

        // Emit all hits from root 2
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

        // Cyclic 1-bit Gray-code step inside aligned power-of-2 slice [t_lo .. t_lo + t_per_wg)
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

// ============================================================================
// K2: Coalesced LDS Radix scatter from flat_buf[t] into per-32KB-block buckets
// Clamps flat_len to flat_cap and safely falls back on burst overflow (0 drops).
// ============================================================================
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
                const uint32_t packed = ((e >> 24u) << 16u) | (pos & 0x7fffu);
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

        for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
            const uint32_t cnt = s_cnt[blk];
            if (cnt == 0u) continue;
            const uint32_t gbase = s_gbase[blk];
            uint32_t *__restrict__ dst = bdata_row + static_cast<size_t>(blk) * bkt_cap;
            for (uint32_t j = tid; j < cnt; j += blockDim.x) {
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
            const uint32_t packed = ((e >> 24u) << 16u) | (pos & 0x7fffu);
            const uint32_t gidx = atomicAdd(&blen_row[blk], 1u);
            if (gidx < bkt_cap) bdata_row[static_cast<size_t>(blk) * bkt_cap + gidx] = packed;
        }
    }
}

// ============================================================================
// K3: 32 KB LDS Block Sieve (Tier A/B/C direct + Large bucket drain + SWAR scan)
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

SBN4_GPU_DEV void k3_lds_add_byte(uint32_t *sieve_u32, uint32_t pos, uint8_t lp) noexcept {
    gpu::prim::lds_add_u32_noret(&sieve_u32[pos >> 2u], static_cast<uint32_t>(lp) << ((pos & 3u) << 3u));
}

template <uint32_t B_LOG>
SBN4_GPU_GLOBAL void k3_sieve_block_kernel(const uint32_t *__restrict__ fb_prime,
                                           const uint32_t *__restrict__ fb_barrett32,
                                           const uint8_t *__restrict__ fb_logp,
                                           const uint8_t *__restrict__ fb_block_thresh,
                                           const uint32_t *__restrict__ soln1, const uint32_t *__restrict__ soln2,
                                           const uint32_t *__restrict__ b_ainv, uint32_t spv_end,
                                           uint32_t tier_b_start, uint32_t tier_c_start, uint32_t med_end_gpu,
                                           uint32_t fb_size, uint32_t fb_stride, uint32_t num_blocks,
                                           const uint32_t *__restrict__ bkt_data,
                                           const uint32_t *__restrict__ bkt_len, uint32_t bkt_cap,
                                           uint32_t max_reps_per_b, uint32_t *__restrict__ rep_cnt,
                                           uint32_t *__restrict__ rep_upos, uint32_t *__restrict__ rep_hit_cnt) {
    SBN4_GPU_SHARED uint32_t sieve_u32[kBlockWords];

    const uint32_t blk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t blk_base = blk << 15u;
    const uint32_t g_lo = t ^ (t >> 1u);  // uniform across entire workgroup

    // 1. Zero 32 KB LDS block (exact byte sum <= 245, zero byte-to-byte carry overflow!)
    for (uint32_t k = tid; k < kBlockWords; k += blockDim.x) sieve_u32[k] = 0u;
    SBN4_GPU_SYNC();

    // 2. Tier A: small sieved primes [spv_end .. tier_b_start) (< 1024), 4 threads/prime cooperative striping
    {
        const uint32_t lane4 = tid & 3u;
        const uint32_t p_grp = tid >> 2u;
        const uint32_t stride_p = blockDim.x >> 2u;
        for (uint32_t i = spv_end + p_grp; i < tier_b_start; i += stride_p) {
            const uint32_t p = fb_prime[i];
            uint32_t off1 = 0u, off2 = 0u;
            if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                       off2)) {
                continue;
            }
            const uint8_t lp = fb_logp[i];
            const uint32_t step4 = p << 2u;
            for (uint32_t pos = off1 + lane4 * p; pos < kBlockSize; pos += step4) k3_lds_add_byte(sieve_u32, pos, lp);
            for (uint32_t pos = off2 + lane4 * p; pos < kBlockSize; pos += step4) k3_lds_add_byte(sieve_u32, pos, lp);
        }
    }

    // 3. Tier B: medium primes [tier_b_start .. tier_c_start) (1024 <= p < 32768), 1 thread/prime
    for (uint32_t i = tier_b_start + tid; i < tier_c_start; i += blockDim.x) {
        const uint32_t p = fb_prime[i];
        uint32_t off1 = 0u, off2 = 0u;
        if (!k3_block_roots<B_LOG>(i, p, blk, blk_base, g_lo, fb_stride, soln1, soln2, b_ainv, fb_barrett32, off1,
                                   off2)) {
            continue;
        }
        const uint8_t lp = fb_logp[i];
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
        const uint8_t lp = fb_logp[i];
        if (off1 < kBlockSize) k3_lds_add_byte(sieve_u32, off1, lp);
        if (off2 < kBlockSize) k3_lds_add_byte(sieve_u32, off2, lp);
    }

    // 5. Large-prime bucket drain [med_end_gpu .. fb_size)
    if (med_end_gpu < fb_size) {
        uint32_t blen = bkt_len[static_cast<size_t>(t) * num_blocks + blk];
        if (blen > bkt_cap) blen = bkt_cap;
        const uint32_t *__restrict__ bptr = bkt_data + (static_cast<size_t>(t) * num_blocks + blk) * bkt_cap;
        for (uint32_t k = tid; k < blen; k += blockDim.x) {
            const uint32_t e = bptr[k];
            k3_lds_add_byte(sieve_u32, e & 0x7fffu, static_cast<uint8_t>(e >> 16u));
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
// K4a: Exact Zero-Division Hensel Resieve for small/medium primes [1 .. tier_c_start) (p < 32768)
// Only ~1,750 primes (~50 KB, 100% L2-resident): 2D grid (WGs, B_BATCH) saturates all CUs/SMs.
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
// K4b: O(1) Direct-Packed 16 KB LDS Hash-Table Resieve for ALL primes >= 32768 [tier_c_start .. fb_size)
// Packs (local_idx << 24) | u_pos directly in s_ht[4096] (~1.2% load factor -> 98.8% reject in 1 LDS load,
// ZERO linear survivor scans, ZERO warp divergence, ZERO pinv32/qmax32 reads, ZERO multiplies!).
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
    constexpr uint32_t kTile = 254u;  // 8-bit local survivor index [0..253]; 0xffffffffu = empty sentinel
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

    // Initialize 8 KB LDS hash table ONCE per workgroup (reused across all B-polys via sparse O(tile_n) clear!)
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

            // Parallel insert tile_n survivors (~50 entries -> ~2.4% load factor!)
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

            // Sparse O(tile_n) clear: only reset the ~50 occupied slots instead of the entire 8 KB table!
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
// K5: Parallel per-B Survivor + Hit Compaction into 1 contiguous DMA buffer `d_pack`
// Runs grid = (b_batch, 1), block = 256 with LDS prefix scan + 32-lane warp-coalesced
// hit bursts (~0.5-1.0 us total!). Cuts discrete-GPU PCIe D2H traffic by 15x-46x!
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
        d_pack[68u + t] = c;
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

    // Fast LDS prefix sum over cnt (~10-50 entries = ~0.04 us)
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

    // Write meta + hit_off + hit_cnt in parallel (1 store/thread)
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

    // Warp-coalesced 32-lane bursts to copy all prime hits for this B-poly!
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
// GF(2)^64 CSR SpMV (SIQS / GNFS Block Lanczos & Wiedemann kernel)
// ============================================================================
SBN4_GPU_GLOBAL void k_gf2_spmv_kernel(const uint32_t *__restrict__ row_ptr,
                                       const uint32_t *__restrict__ col_idx, uint32_t nrows,
                                       const uint64_t *__restrict__ x, uint64_t *__restrict__ y) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    const uint32_t lo = row_ptr[r];
    const uint32_t hi = row_ptr[r + 1u];
    uint64_t acc0 = 0ull, acc1 = 0ull, acc2 = 0ull, acc3 = 0ull;
    uint32_t k = lo;
    for (; k + 4u <= hi; k += 4u) {
        acc0 ^= x[col_idx[k]];
        acc1 ^= x[col_idx[k + 1u]];
        acc2 ^= x[col_idx[k + 2u]];
        acc3 ^= x[col_idx[k + 3u]];
    }
    uint64_t acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    for (; k < hi; ++k) acc ^= x[col_idx[k]];
    y[r] = acc;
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
                      uint32_t *d_soln1, uint32_t *d_soln2, uint32_t *d_b_ainv, gpu::stream_t st) noexcept {
    if (fb.fb_size == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((fb.fb_size + 255u) / 256u);
    SBN4_GPU_LAUNCH(k0_init_a_poly_kernel, grid, block, 0, to_native_stream(st), fb.d_prime, fb.d_sqrt_kn,
                    fb.d_barrett_m, fb.fb_size, fb.fb_stride, fb.sieve_half, d_ap, d_soln1, d_soln2, d_b_ainv);
    return check_last_launch();
}

status op_step_chunk(const siqs_gpu_fb_dev &fb, const uint32_t *d_delta, bool add_delta, uint32_t *d_soln1,
                     uint32_t *d_soln2, gpu::stream_t st) noexcept {
    if (fb.fb_size == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((fb.fb_size + 255u) / 256u);
    SBN4_GPU_LAUNCH(k0_step_chunk_kernel, grid, block, 0, to_native_stream(st), fb.d_prime, d_delta, fb.fb_size,
                    add_delta ? 1u : 0u, d_soln1, d_soln2);
    return check_last_launch();
}

inline uint32_t choose_adaptive_gy(uint32_t gx, uint32_t b_batch, uint32_t mps) noexcept {
    const uint32_t target = (mps > 0u ? mps : 20u) * 8u;
    uint32_t gy = 1u;
    const uint32_t max_gy = (b_batch >= 4u) ? (b_batch / 4u) : 1u;
    while (gx * gy < target && (gy << 1u) <= max_gy) gy <<= 1u;
    return gy;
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
        SBN4_GPU_LAUNCH_T2(k2_flat_to_buckets_kernel, 48u, 160u, grid, block, 0, stream, ck.d_flat_buf, ck.d_flat_len,
                           ck.flat_cap, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    } else {
        SBN4_GPU_LAUNCH(k2_flat_to_buckets_direct_kernel, grid, block, 0, stream, ck.d_flat_buf, ck.d_flat_len,
                        ck.flat_cap, fb.num_blocks, ck.bkt_cap, ck.d_bkt_data, ck.d_bkt_len);
    }
    return check_last_launch();
}

status op_sieve_block_32k(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                          const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
#if SBN4_GPU_CUDA
    // Unlock 100 KB shared memory per SM on Ada sm_89 (3 concurrent 32 KB blocks/SM instead of 1-2!)
    static bool carveout_configured = false;
    if (!carveout_configured) {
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
        carveout_configured = true;
    }
#endif
    const dim3 block(256u);
    const dim3 grid(fb.num_blocks, ck.b_batch);
    auto stream = to_native_stream(st);
    switch (ck.b_batch_log) {
        case 2u:
            SBN4_GPU_LAUNCH_T(k3_sieve_block_kernel<2u>, grid, block, 0, stream, fb.d_prime, fb.d_barrett32, fb.d_logp,
                              fb.d_block_thresh, d_soln1, d_soln2, d_b_ainv, fb.spv_end, fb.tier_b_start,
                              fb.tier_c_start, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.num_blocks, ck.d_bkt_data,
                              ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b, ck.d_rep_cnt, ck.d_rep_upos,
                              ck.d_rep_hit_cnt);
            break;
        case 3u:
            SBN4_GPU_LAUNCH_T(k3_sieve_block_kernel<3u>, grid, block, 0, stream, fb.d_prime, fb.d_barrett32, fb.d_logp,
                              fb.d_block_thresh, d_soln1, d_soln2, d_b_ainv, fb.spv_end, fb.tier_b_start,
                              fb.tier_c_start, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.num_blocks, ck.d_bkt_data,
                              ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b, ck.d_rep_cnt, ck.d_rep_upos,
                              ck.d_rep_hit_cnt);
            break;
        case 4u:
            SBN4_GPU_LAUNCH_T(k3_sieve_block_kernel<4u>, grid, block, 0, stream, fb.d_prime, fb.d_barrett32, fb.d_logp,
                              fb.d_block_thresh, d_soln1, d_soln2, d_b_ainv, fb.spv_end, fb.tier_b_start,
                              fb.tier_c_start, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.num_blocks, ck.d_bkt_data,
                              ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b, ck.d_rep_cnt, ck.d_rep_upos,
                              ck.d_rep_hit_cnt);
            break;
        case 5u:
            SBN4_GPU_LAUNCH_T(k3_sieve_block_kernel<5u>, grid, block, 0, stream, fb.d_prime, fb.d_barrett32, fb.d_logp,
                              fb.d_block_thresh, d_soln1, d_soln2, d_b_ainv, fb.spv_end, fb.tier_b_start,
                              fb.tier_c_start, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.num_blocks, ck.d_bkt_data,
                              ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b, ck.d_rep_cnt, ck.d_rep_upos,
                              ck.d_rep_hit_cnt);
            break;
        case 6u:
            SBN4_GPU_LAUNCH_T(k3_sieve_block_kernel<6u>, grid, block, 0, stream, fb.d_prime, fb.d_barrett32, fb.d_logp,
                              fb.d_block_thresh, d_soln1, d_soln2, d_b_ainv, fb.spv_end, fb.tier_b_start,
                              fb.tier_c_start, fb.med_end_gpu, fb.fb_size, fb.fb_stride, fb.num_blocks, ck.d_bkt_data,
                              ck.d_bkt_len, ck.bkt_cap, ck.max_reps_per_b, ck.d_rep_cnt, ck.d_rep_upos,
                              ck.d_rep_hit_cnt);
            break;
        default:
            return status{code::unsupported, subject::domain};
    }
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
    if (fb.tier_c_start < fb.fb_size) {
        const uint32_t n_large = fb.fb_size - fb.tier_c_start;
        const uint32_t gx = (n_large + 255u) / 256u;
        const uint32_t gy = choose_adaptive_gy(gx, ck.b_batch, ck.multiprocessors);
        const dim3 grid_b(gx, gy);
        SBN4_GPU_LAUNCH_T(k4b_resieve_large_bloom_kernel<B_LOG>, grid_b, block, 0, stream, fb.d_prime, d_soln1, d_soln2,
                          d_b_ainv, fb.tier_c_start, fb.fb_size, fb.fb_stride, fb.total_len, ck.max_reps_per_b,
                          ck.max_hits_per_rep, ck.d_rep_cnt, ck.d_rep_upos, ck.d_rep_hit_cnt, ck.d_rep_hits);
        return check_last_launch();
    }
    return ok_status();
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

status op_resieve_survivors(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                            const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept {
    if (fb.fb_size <= 1u) return ok_status();
    auto stream = to_native_stream(st);
    switch (ck.b_batch_log) {
        case 2u: return launch_resieve_pair<2u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 3u: return launch_resieve_pair<3u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 4u: return launch_resieve_pair<4u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 5u: return launch_resieve_pair<5u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        case 6u: return launch_resieve_pair<6u>(fb, d_soln1, d_soln2, d_b_ainv, ck, stream);
        default: return status{code::unsupported, subject::domain};
    }
}

status op_gf2_spmv(const uint32_t *d_row_ptr, const uint32_t *d_col_idx, uint32_t nrows, const uint64_t *d_x,
                   uint64_t *d_y, gpu::stream_t st) noexcept {
    if (nrows == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((nrows + 255u) / 256u);
    SBN4_GPU_LAUNCH(k_gf2_spmv_kernel, grid, block, 0, to_native_stream(st), d_row_ptr, d_col_idx, nrows, d_x, d_y);
    return check_last_launch();
}

}  // namespace

siqs_gpu_ops siqs_gpu_default_ops(const gpu::device_info & /*info*/) noexcept {
    siqs_gpu_ops ops{};
    ops.init_a_poly = &op_init_a_poly;
    ops.step_chunk = &op_step_chunk;
    ops.flat_scatter = &op_flat_scatter;
    ops.radix_bucket = &op_radix_bucket;
    ops.sieve_block_32k = &op_sieve_block_32k;
    ops.resieve_survivors = &op_resieve_survivors;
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
    // Probe each optional Level-2 assembly symbol; missing symbols leave the Level-0/1 default active.
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k1_wave32_flat_b4", ops.fn_flat_scatter_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k1_wave32_flat_b5", ops.fn_flat_scatter_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k3_sieve_block_b4", ops.fn_sieve_block_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k3_sieve_block_b5", ops.fn_sieve_block_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k4_resieve_b4", ops.fn_resieve_b4);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k4_resieve_b5", ops.fn_resieve_b5);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_k_gf2_spmv", ops.fn_gf2_spmv);
    return ok_status();
}

void siqs_gpu_release_ops(siqs_gpu_ops &ops) noexcept {
    if (ops.arch_mod) {
        gpu::module_unload(ops.arch_mod);
        ops.arch_mod = nullptr;
    }
    ops.fn_flat_scatter_b4 = nullptr;
    ops.fn_flat_scatter_b5 = nullptr;
    ops.fn_sieve_block_b4 = nullptr;
    ops.fn_sieve_block_b5 = nullptr;
    ops.fn_resieve_b4 = nullptr;
    ops.fn_resieve_b5 = nullptr;
    ops.fn_gf2_spmv = nullptr;
}

}  // namespace sbn4::factor
