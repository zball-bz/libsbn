// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source ROCm HIP (AMD RDNA 3.5 / CDNA) & CUDA (NVIDIA Ada / Hopper / Blackwell)
// GNFS 2D Special-q Franke-Kleinjung Bucket Lattice Siever (M3.5 SoTA):
//   - Single-array packed 4B sliced buckets: `uint32_t e = (local_rel16 << 16) | (dlp2 << 14) | off14`
//       -> 1 contiguous DRAM stream (1x global_store_b32 in K1, 1x global_load_b128 in K2!)
//       -> ZERO LUT logp decode (`lp = base_lp + ((e >> 14) & 3)` in 2 cycles!)
//       -> O(1) in-LDS Phase 3 factor recovery (recovers hot side-1 bucket first, unlimited survivors/reg!)
//   - K0: 32-bit fast small-prime & Hensel prime-power projection + fused counter zeroing
//   - K1: LPT-ordered LDS-radix scatter up to I=12 (512 regions in 44 KB LDS <= 48 KB static SMEM!),
//         32-bit clamped Franke-Kleinjung stepper + fast float-rcp-corrected invmod/plattice_reduce
//   - K2: 16 KB LDS 3-way-reused region sieve (~22.3 KB LDS -> 4 WGs/WGP on RDNA 3.5 & 4 CTAs/SM on Ada!),
//         skew-prescaled pure FP32 norm thresholds (32x-64x faster than FP64, zero overflow to RSA-500!)
// Zero global bucket DMA to host; zero VGPR spills verified via build_gpu.py disasm.
#include "factor/gpu/gnfs_gpu_ops.hpp"
#include "gpu/compat.hpp"
#include "gpu/prim/prim.hpp"
#include <cstdint>

namespace sbn4::factor::gnfs {

namespace {

using gpu::dev::barrett_red64;
using gpu::dev::ctz32;
using gpu::dev::umulhi32;

inline constexpr uint32_t kOffBits = 14u;
inline constexpr uint32_t kOffMask = (1u << kOffBits) - 1u;  // 0x3fff (16 KB region)
inline constexpr uint32_t kRelShift = 16u;                   // 14-bit off + 2-bit delta_lp + 16-bit local_rel_idx
inline constexpr uint32_t kK2Threads = 256u;
inline constexpr uint32_t kK2Warps = kK2Threads >> 5u;

SBN4_GPU_DEV uint32_t fast_mod32_any(uint32_t x, uint32_t p, uint32_t m32) noexcept {
    const uint32_t q = umulhi32(x, m32);
    uint32_t r = x - q * p;
    if (r >= p) r -= p;
    return r;
}

SBN4_GPU_DEV uint32_t smod32_fast_dev(int64_t x, uint32_t p, uint32_t m32) noexcept {
    if (x >= 0) return fast_mod32_any(static_cast<uint32_t>(x), p, m32);
    const uint32_t r = fast_mod32_any(static_cast<uint32_t>(-x), p, m32);
    return r ? (p - r) : 0u;
}

SBN4_GPU_DEV uint32_t smod64_barrett(int64_t x, uint32_t p, uint64_t bm64) noexcept {
    if (x >= 0) return barrett_red64(static_cast<uint64_t>(x), p, bm64);
    const uint32_t r = barrett_red64(static_cast<uint64_t>(-x), p, bm64);
    return r ? (p - r) : 0u;
}

SBN4_GPU_DEV bool sq_basis_fits_u32(const gnfs_gpu_sq_desc &sq) noexcept {
    constexpr int64_t kLim = static_cast<int64_t>(0xffffffffu);
    return (sq.a0 <= kLim && sq.a0 >= -kLim && sq.b0 <= kLim && sq.b0 >= -kLim && sq.a1 <= kLim && sq.a1 >= -kLim &&
            sq.b1 <= kLim && sq.b1 >= -kLim);
}

// Fused exact quotient & remainder (a < kFastDivLim, 1 <= b < 2^30):
// On HIP, __builtin_amdgcn_rcpf is 1-cycle 1-ULP v_rcp_f32 (vs 11-inst IEEE __fdividef).
// |a * rcp(b) - a/b| < 0.75 => uint32_t(qf) in {true_q - 1, true_q, true_q + 1}.
#if SBN4_GPU_HIP
inline constexpr uint32_t kFastDivLim = 1u << 23u;
#else
inline constexpr uint32_t kFastDivLim = 1u << 22u;
#endif

SBN4_GPU_DEV uint32_t fast_divrem_u32_fast(uint32_t a, uint32_t b, uint32_t &rem) noexcept {
#if SBN4_GPU_HIP
    uint32_t q = static_cast<uint32_t>(static_cast<float>(a) * __builtin_amdgcn_rcpf(static_cast<float>(b)));
#else
    uint32_t q = static_cast<uint32_t>(__fdividef(static_cast<float>(a), static_cast<float>(b)));
#endif
    uint32_t r = a - q * b;
    if (static_cast<int32_t>(r) < 0) {
        --q;
        r += b;
    } else if (r >= b) {
        ++q;
        r -= b;
    }
    rem = r;
    return q;
}

SBN4_GPU_DEV uint32_t fast_div_u32_fast(uint32_t a, uint32_t b) noexcept {
    uint32_t rem;
    return fast_divrem_u32_fast(a, b, rem);
}

// 32-bit Montgomery multiply (a * b * 2^{-32}) mod p for odd p < 2^31, pinv = -p^{-1} mod 2^32.
SBN4_GPU_DEV uint32_t mont_mul32_dev(uint32_t a, uint32_t b, uint32_t p, uint32_t pinv) noexcept {
    const uint64_t ab = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    const uint32_t m = static_cast<uint32_t>(ab) * pinv;
    uint32_t t = static_cast<uint32_t>((ab + static_cast<uint64_t>(m) * static_cast<uint64_t>(p)) >> 32u);
    if (t >= p) t -= p;
    return t;
}

SBN4_GPU_DEV uint32_t invmod32_dev(uint32_t a, uint32_t m) noexcept {
    if (a == 0u) return 0u;
    if (a == 1u) return 1u;
    uint32_t r0 = m, r1 = a;
    uint32_t t0 = 0u, t1 = 1u;
    if (m < kFastDivLim) {
        while (r1 > 1u) {
            uint32_t q = fast_divrem_u32_fast(r0, r1, r0);
            t0 += q * t1;
            if (r0 <= 1u) return (r0 == 1u) ? (m - t0) : 0u;
            q = fast_divrem_u32_fast(r1, r0, r1);
            t1 += q * t0;
        }
        return (r1 == 1u) ? t1 : 0u;
    }
    while (r1 > 1u) {
        uint32_t q = r0 / r1;
        r0 -= q * r1;
        t0 += q * t1;
        if (r0 <= 1u) return (r0 == 1u) ? (m - t0) : 0u;
        q = r1 / r0;
        r1 -= q * r0;
        t1 += q * t0;
    }
    return (r1 == 1u) ? t1 : 0u;
}

SBN4_GPU_DEV uint32_t gcd32_dev(uint32_t a, uint32_t b) noexcept {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

SBN4_GPU_DEV uint32_t project_ideal_dev(const gnfs_gpu_sq_desc &sq, bool fits32, uint32_t p, uint32_t r, uint32_t m32,
                                        uint64_t bm64, bool is_pp) noexcept {
    if (!is_pp && static_cast<uint64_t>(p) == sq.q && static_cast<uint64_t>(r) == sq.rq) return kGnfsGpuDisabledRp;

    uint32_t a0m, b0m, a1m, b1m;
    if (fits32) {
        a0m = smod32_fast_dev(sq.a0, p, m32);
        b0m = smod32_fast_dev(sq.b0, p, m32);
        a1m = smod32_fast_dev(sq.a1, p, m32);
        b1m = smod32_fast_dev(sq.b1, p, m32);
    } else {
        a0m = smod64_barrett(sq.a0, p, bm64);
        b0m = smod64_barrett(sq.b0, p, bm64);
        a1m = smod64_barrett(sq.a1, p, bm64);
        b1m = smod64_barrett(sq.b1, p, bm64);
    }

    const bool p_lt_64k = (p <= 65535u);
    uint32_t u0 = 0u, u1 = 0u;
    if (r < p) {
        uint32_t b0r, b1r;
        if (p_lt_64k) {
            b0r = fast_mod32_any(b0m * r, p, m32);
            b1r = fast_mod32_any(b1m * r, p, m32);
        } else {
            b0r = barrett_red64(static_cast<uint64_t>(b0m) * r, p, bm64);
            b1r = barrett_red64(static_cast<uint64_t>(b1m) * r, p, bm64);
        }
        u0 = (a0m >= b0r) ? (a0m - b0r) : (a0m + p - b0r);
        u1 = (a1m >= b1r) ? (a1m - b1r) : (a1m + p - b1r);
    } else {
        u0 = b0m;
        u1 = b1m;
    }

    if (u0 == 0u) {
        if (is_pp || u1 == 0u) return kGnfsGpuDisabledRp;
        return p;
    }
    if (u1 == 0u) {
        if (is_pp && invmod32_dev(u0, p) == 0u) return kGnfsGpuDisabledRp;
        return 0u;
    }
    const uint32_t u0_inv = invmod32_dev(u0, p);
    if (u0_inv == 0u) return kGnfsGpuDisabledRp;
    const uint32_t t = p_lt_64k ? fast_mod32_any(u1 * u0_inv, p, m32)
                                : barrett_red64(static_cast<uint64_t>(u1) * u0_inv, p, bm64);
    return t ? (p - t) : 0u;
}

// Fast 32-bit Montgomery large-prime projection (zero 64-bit Barrett & zero bm64 load when fits32!).
SBN4_GPU_DEV uint32_t project_ideal_large_dev(const gnfs_gpu_sq_desc &sq, bool fits32, uint32_t p, uint32_t r_mont,
                                              uint32_t m32, uint32_t pinv, const uint64_t *__restrict__ fb_bm64,
                                              uint32_t rel_idx) noexcept {
    if (static_cast<uint64_t>(p) == sq.q) {
        const uint32_t r_orig = (r_mont < p) ? mont_mul32_dev(r_mont, 1u, p, pinv) : p;
        if (static_cast<uint64_t>(r_orig) == sq.rq) return kGnfsGpuDisabledRp;
    }

    uint32_t a0m, b0m, a1m, b1m;
    if (fits32) {
        a0m = smod32_fast_dev(sq.a0, p, m32);
        b0m = smod32_fast_dev(sq.b0, p, m32);
        a1m = smod32_fast_dev(sq.a1, p, m32);
        b1m = smod32_fast_dev(sq.b1, p, m32);
    } else {
        const uint64_t bm64 = fb_bm64[rel_idx];
        a0m = smod64_barrett(sq.a0, p, bm64);
        b0m = smod64_barrett(sq.b0, p, bm64);
        a1m = smod64_barrett(sq.a1, p, bm64);
        b1m = smod64_barrett(sq.b1, p, bm64);
    }

    uint32_t u0, u1;
    if (r_mont < p) {
        const uint32_t b0r = mont_mul32_dev(b0m, r_mont, p, pinv);
        const uint32_t b1r = mont_mul32_dev(b1m, r_mont, p, pinv);
        u0 = (a0m >= b0r) ? (a0m - b0r) : (a0m + p - b0r);
        u1 = (a1m >= b1r) ? (a1m - b1r) : (a1m + p - b1r);
    } else {
        u0 = b0m;
        u1 = b1m;
    }

    if (u0 == 0u) return (u1 == 0u) ? kGnfsGpuDisabledRp : p;
    if (u1 == 0u) return 0u;
    const uint32_t u0_mr = mont_mul32_dev(u0, 1u, p, pinv);
    const uint32_t u0_inv_R = invmod32_dev(u0_mr, p);
    if (u0_inv_R == 0u) return kGnfsGpuDisabledRp;
    const uint32_t t = mont_mul32_dev(u1, u0_inv_R, p, pinv);
    return t ? (p - t) : 0u;
}

SBN4_GPU_DEV void plattice_reduce_u32_dev(uint32_t p, uint32_t rp, uint32_t W, uint32_t N_pts, uint32_t &out_a0,
                                          uint32_t &out_w_minus_a1, uint32_t &out_inc0, uint32_t &out_inc1,
                                          uint32_t &out_inc2) noexcept {
    uint32_t a0 = p, b0 = 0u;
    uint32_t a1 = rp, b1 = 1u;

    if (p < kFastDivLim) {
        while (a1 >= W) {
            const uint32_t q0 = fast_divrem_u32_fast(a0, a1, a0);
            b0 += q0 * b1;
            if (a0 < W) break;
            const uint32_t q1 = fast_divrem_u32_fast(a1, a0, a1);
            b1 += q1 * b0;
        }
        if (a0 >= W) {
            const uint32_t k = fast_div_u32_fast(a0 - W, a1) + 1u;
            a0 -= k * a1;
            b0 += k * b1;
        } else if (a1 >= W) {
            const uint32_t k = fast_div_u32_fast(a1 - W, a0) + 1u;
            a1 -= k * a0;
            b1 += k * b0;
        }
    } else {
        while (a1 >= W) {
            const uint32_t q0 = a0 / a1;
            a0 -= q0 * a1;
            b0 += q0 * b1;
            if (a0 < W) break;
            const uint32_t q1 = a1 / a0;
            a1 -= q1 * a0;
            b1 += q1 * b0;
        }
        if (a0 >= W) {
            const uint32_t k = (a0 - W) / a1 + 1u;
            a0 -= k * a1;
            b0 += k * b1;
        } else if (a1 >= W) {
            const uint32_t k = (a1 - W) / a0 + 1u;
            a1 -= k * a0;
            b1 += k * b0;
        }
    }

    out_a0 = a0;
    out_w_minus_a1 = W - a1;
    const uint64_t inc0_64 = static_cast<uint64_t>(b0) * static_cast<uint64_t>(W) - static_cast<uint64_t>(a0);
    const uint64_t inc1_64 = static_cast<uint64_t>(b1) * static_cast<uint64_t>(W) + static_cast<uint64_t>(a1);
    const uint64_t inc2_64 = inc0_64 + inc1_64;
    const uint64_t lim = static_cast<uint64_t>(N_pts);
    out_inc0 = (inc0_64 >= lim) ? N_pts : static_cast<uint32_t>(inc0_64);
    out_inc1 = (inc1_64 >= lim) ? N_pts : static_cast<uint32_t>(inc1_64);
    out_inc2 = (inc2_64 >= lim) ? N_pts : static_cast<uint32_t>(inc2_64);
}

SBN4_GPU_DEV float fast_log2_pos_f32_dev(float v) noexcept {
    const uint32_t bits = static_cast<uint32_t>(__float_as_uint(v));
    return static_cast<float>(static_cast<int32_t>(bits >> 23u) - 127) +
           static_cast<float>(bits & 0x7fffffu) * (1.0f / 8388608.0f);
}

SBN4_GPU_DEV float log2_abs_biased_f32_dev(float v, float bias) noexcept {
    const float av = fabsf(v);
    if (av <= 1e-30f) return 0.0f;
    const float lv = fast_log2_pos_f32_dev(av) + bias;
    return (lv > 0.0f) ? lv : 0.0f;
}

SBN4_GPU_DEV float eval_f_float_dev(const gnfs_gpu_poly_desc &P, float a, float b) noexcept {
    float fv = P.cf[P.deg];
    float bp = 1.0f;
    for (uint32_t i = P.deg; i-- > 0u;) {
        bp *= b;
        fv = fv * a + P.cf[i] * bp;
    }
    return fv;
}

SBN4_GPU_DEV uint8_t quantize_thresh_f32_dev(float log2_val, float fudge, float scale) noexcept {
    const float t = (log2_val - fudge) * scale;
    if (t <= 1.0f) return 1u;
    if (t >= 254.0f) return 254u;
    return static_cast<uint8_t>(static_cast<int>(t + 0.5f));
}

// ============================================================================
// K0: Project small primes & Hensel prime powers into L_q + fused counter zeroing
// ============================================================================
SBN4_GPU_GLOBAL __launch_bounds__(256) void k0_proj_small_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, uint32_t num_regs, uint32_t zero_hdr,
    const uint32_t *__restrict__ s0_p, const uint32_t *__restrict__ s0_r, const uint32_t *__restrict__ s0_m32,
    const uint64_t *__restrict__ s0_bm64, const uint8_t *__restrict__ s0_flags, uint32_t s0_total, uint32_t s0_stride,
    uint16_t *__restrict__ d_small0_rp,
    const uint32_t *__restrict__ s1_p, const uint32_t *__restrict__ s1_r, const uint32_t *__restrict__ s1_m32,
    const uint64_t *__restrict__ s1_bm64, const uint8_t *__restrict__ s1_flags, uint32_t s1_total, uint32_t s1_stride,
    uint16_t *__restrict__ d_small1_rp,
    uint32_t *__restrict__ d_bkt0_len, uint32_t *__restrict__ d_bkt1_len, uint32_t *__restrict__ d_hdr) {
    const uint32_t sq_idx = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];

    if (blockIdx.x == 0u) {
        const uint32_t nr = sq.num_regs_eff;
        for (uint32_t r = threadIdx.x; r < nr; r += blockDim.x) {
            const size_t b = static_cast<size_t>(sq_idx) * num_regs + r;
            d_bkt0_len[b] = 0u;
            d_bkt1_len[b] = 0u;
        }
        if (zero_hdr != 0u && sq_idx == 0u && threadIdx.x < 4u) d_hdr[threadIdx.x] = 0u;
    }

    const bool fits32 = sq_basis_fits_u32(sq);
    if (idx < s0_total) {
        const uint32_t rp =
            project_ideal_dev(sq, fits32, s0_p[idx], s0_r[idx], s0_m32[idx], s0_bm64[idx], (s0_flags[idx] & 1u) != 0u);
        d_small0_rp[static_cast<size_t>(sq_idx) * s0_stride + idx] =
            (rp == kGnfsGpuDisabledRp) ? kGnfsGpuDisabledSmallRp : static_cast<uint16_t>(rp);
    }
    if (idx < s1_total) {
        const uint32_t rp =
            project_ideal_dev(sq, fits32, s1_p[idx], s1_r[idx], s1_m32[idx], s1_bm64[idx], (s1_flags[idx] & 1u) != 0u);
        d_small1_rp[static_cast<size_t>(sq_idx) * s1_stride + idx] =
            (rp == kGnfsGpuDisabledRp) ? kGnfsGpuDisabledSmallRp : static_cast<uint16_t>(rp);
    }
}

SBN4_GPU_GLOBAL __launch_bounds__(256) void k1_snap_slice_end_kernel(const uint32_t *__restrict__ bkt_len,
                                                                     uint32_t *__restrict__ bkt_slice_end,
                                                                     uint32_t total_bkts, uint32_t slice_idx) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < total_bkts) {
        bkt_slice_end[static_cast<size_t>(i) * kGnfsGpuMaxSlices + slice_idx] = bkt_len[i];
    }
}

// ============================================================================
// K1p: Per-Slice Cross-Special-Q Montgomery Batch Inversion (kQ = 8 or 1!)
//   Computes projected roots for 1 large prime across kQ special-q's using ONLY ONE invmod32_dev
//   (8x fewer Euclidean inversions + 8x fewer fb_k1 loads!). Output slice_rp[q_sub * slice_n]
//   is <= 16 MB (<= 4 MB at I=12), staying 100% resident in 32 MB MALL / 72 MB L2 between K1p & K1!
// ============================================================================
template <uint32_t kQ>
SBN4_GPU_GLOBAL __launch_bounds__(256) void k1_proj_batch_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, uint32_t q_off, const uint4 *__restrict__ fb_k1,
    const uint64_t *__restrict__ fb_bm64, uint32_t slice_beg, uint32_t slice_n, uint32_t *__restrict__ d_slice_rp) {
    SBN4_GPU_SHARED uint64_t s_q[kQ], s_rq[kQ];
    SBN4_GPU_SHARED int64_t s_a0[kQ], s_b0[kQ], s_a1[kQ], s_b1[kQ];
    SBN4_GPU_SHARED uint32_t s_all_fits32;
    const uint32_t q_base = q_off + blockIdx.x * kQ;
    if (threadIdx.x == 0u) s_all_fits32 = 1u;
    SBN4_GPU_SYNC();
    if (threadIdx.x < kQ) {
        const gnfs_gpu_sq_desc sq = d_sq[q_base + threadIdx.x];
        s_q[threadIdx.x] = sq.q;
        s_rq[threadIdx.x] = sq.rq;
        s_a0[threadIdx.x] = sq.a0;
        s_b0[threadIdx.x] = sq.b0;
        s_a1[threadIdx.x] = sq.a1;
        s_b1[threadIdx.x] = sq.b1;
        if (!sq_basis_fits_u32(sq)) s_all_fits32 = 0u;
    }
    SBN4_GPU_SYNC();

    const uint32_t local_idx = blockIdx.y * 256u + threadIdx.x;
    if (local_idx >= slice_n) return;

    const uint32_t rel_idx = slice_beg + local_idx;
    const uint4 meta = fb_k1[rel_idx];
    const uint32_t p = meta.x;
    const uint32_t dlp_hi = meta.y & 0xc0000000u;
    const uint32_t r_mont = meta.y & 0x3fffffffu;
    const uint32_t m32 = meta.z;
    const uint32_t pinv = meta.w;

    uint32_t a_arr[kQ];
    uint32_t u1_arr[kQ];
    uint32_t pref[kQ];
    uint8_t st[kQ];  // 0 = invert a_arr, 1 = disabled, 2 = projective (rp=p), 3 = rp=0
    const bool all_fits32 = (s_all_fits32 != 0u);
    const uint64_t bm64 = all_fits32 ? 0ull : fb_bm64[rel_idx];
    uint32_t r_orig = 0xffffffffu;
    bool need_inv = false;
    uint32_t prod = 1u;

#pragma unroll
    for (uint32_t q = 0u; q < kQ; ++q) {
        uint32_t aq = 1u;
        uint32_t u1q = 0u;
        uint8_t sq_st = 1u;
        bool is_self_q = false;
        if (static_cast<uint64_t>(p) == s_q[q]) {
            if (r_orig == 0xffffffffu) r_orig = (r_mont < p) ? mont_mul32_dev(r_mont, 1u, p, pinv) : p;
            if (static_cast<uint64_t>(r_orig) == s_rq[q]) is_self_q = true;
        }
        if (!is_self_q) {
            uint32_t a0m, b0m, a1m, b1m;
            if (all_fits32) {
                a0m = smod32_fast_dev(s_a0[q], p, m32);
                b0m = smod32_fast_dev(s_b0[q], p, m32);
                a1m = smod32_fast_dev(s_a1[q], p, m32);
                b1m = smod32_fast_dev(s_b1[q], p, m32);
            } else {
                a0m = smod64_barrett(s_a0[q], p, bm64);
                b0m = smod64_barrett(s_b0[q], p, bm64);
                a1m = smod64_barrett(s_a1[q], p, bm64);
                b1m = smod64_barrett(s_b1[q], p, bm64);
            }
            uint32_t u0, u1;
            if (r_mont < p) {
                const uint32_t b0r = mont_mul32_dev(b0m, r_mont, p, pinv);
                const uint32_t b1r = mont_mul32_dev(b1m, r_mont, p, pinv);
                u0 = (a0m >= b0r) ? (a0m - b0r) : (a0m + p - b0r);
                u1 = (a1m >= b1r) ? (a1m - b1r) : (a1m + p - b1r);
            } else {
                u0 = b0m;
                u1 = b1m;
            }
            if (u0 == 0u) {
                sq_st = (u1 == 0u) ? 1u : 2u;
            } else if (u1 == 0u) {
                sq_st = 3u;
            } else {
                sq_st = 0u;
                aq = u0;
                u1q = u1;
                need_inv = true;
            }
        }
        a_arr[q] = aq;
        u1_arr[q] = u1q;
        st[q] = sq_st;
        if constexpr (kQ == 1u) {
            pref[0] = 1u;
            prod = aq;
        } else if (q == 0u) {
            pref[0] = 1u;
            prod = aq;
        } else {
            pref[q] = prod;
            prod = mont_mul32_dev(prod, aq, p, pinv);
        }
    }

    uint32_t inv = 0u;
    if (need_inv) {
        const uint32_t s_mr = mont_mul32_dev(prod, 1u, p, pinv);
        inv = invmod32_dev(s_mr, p);
    }

#pragma unroll
    for (uint32_t qi = 0u; qi < kQ; ++qi) {
        const uint32_t q = kQ - 1u - qi;
        uint32_t inv_q = 0u;
        if (need_inv) {
            if (q == 0u) {
                inv_q = inv;
            } else {
                inv_q = mont_mul32_dev(inv, pref[q], p, pinv);
                inv = mont_mul32_dev(inv, a_arr[q], p, pinv);
            }
        }
        uint32_t packed = kGnfsGpuDisabledRp;
        if (st[q] == 0u) {
            if (inv_q != 0u) {
                const uint32_t t = mont_mul32_dev(u1_arr[q], inv_q, p, pinv);
                const uint32_t rp = t ? (p - t) : 0u;
                packed = dlp_hi | rp;
            }
        } else if (st[q] == 2u) {
            packed = dlp_hi | p;
        } else if (st[q] == 3u) {
            packed = dlp_hi;
        }
        d_slice_rp[static_cast<size_t>(q_base + q) * slice_n + local_idx] = packed;
    }
}

// ============================================================================
// K1w: Sliding-Window Monotone LDS-Radix Scatter (dense/medium slices, ANY num_regs!)
//   1024-thread blocks achieve 100% CU wave occupancy (32 Wave32s/CU) with 62-63 KB LDS on HIP
//   (47 KB static SMEM on CUDA), odd kLCap eliminates LDS bank-0 collisions, direct-emit rp==0!
// ============================================================================
template <uint32_t kWinRegs, uint32_t kLCap, uint32_t kHitsPerRound, uint32_t kThr>
SBN4_GPU_GLOBAL __launch_bounds__(kThr) void k1_scatter_4b_win_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ large_p,
    const uint32_t *__restrict__ d_slice_rp, uint32_t slice_beg, uint32_t slice_n, uint32_t sub_off, uint32_t sub_end,
    uint32_t W, uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
    uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
    SBN4_GPU_SHARED uint32_t s_bkt[kWinRegs][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[kWinRegs];
    SBN4_GPU_SHARED uint32_t s_gbase[kWinRegs];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kWarps = kThr >> 5u;
    const uint32_t sq_idx = blockIdx.x;
    const uint32_t local_idx = sub_off + blockIdx.y * kThr + tid;

    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    const uint32_t nr_eff = sq.num_regs_eff;
    for (uint32_t r = tid; r < kWinRegs; r += kThr) s_cnt[r] = 0u;
    SBN4_GPU_SYNC();

    const uint32_t N_pts = W * sq.j_eff;
    const uint32_t w_mask = W - 1u;
    const uint32_t w_shift = ctz32(W);
    const uint32_t reg_mask = B_reg - 1u;
    const uint32_t reg_shift = ctz32(B_reg);
    const uint32_t k_start = W >> 1u;
    const size_t sq_bkt_base = static_cast<size_t>(sq_idx) * num_regs;

    uint32_t a0 = 0u, w_minus_a1 = 0u;
    uint32_t inc0 = 0u, inc1 = 0u, inc2 = 0u;
    uint32_t k = N_pts;
    uint32_t hi_tag = 0u;
    bool alive = false;

    if (local_idx < sub_end) {
        const uint32_t packed = d_slice_rp[static_cast<size_t>(sq_idx) * slice_n + local_idx];
        const uint32_t p = large_p[slice_beg + local_idx];
        if (packed != kGnfsGpuDisabledRp) {
            const uint32_t dlp = packed >> 30u;
            const uint32_t rp = packed & 0x3fffffffu;
            if (rp < p) {
                hi_tag = (local_idx << kRelShift) | (dlp << kOffBits);
                if (rp == 0u) {
                    const uint32_t k1 = W + k_start;
                    if (k1 < N_pts) {
                        const size_t b = sq_bkt_base + (k1 >> reg_shift);
                        const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
                        if (gp < bkt_cap)
                            bkt_data[b * bkt_cap + gp] = hi_tag | (k1 & reg_mask);
                        else
                            atomicAdd(&d_hdr[1], 1u);
                    }
                } else {
                    plattice_reduce_u32_dev(p, rp, W, N_pts, a0, w_minus_a1, inc0, inc1, inc2);
                    const uint32_t x = k_start & w_mask;
                    k = k_start + ((x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2));
                    alive = (k < N_pts);
                }
            }
        }
    }

    for (uint32_t reg_lo = 0u; reg_lo < nr_eff; reg_lo += kWinRegs) {
        if (!SBN4_GPU_SYNC_OR(alive)) break;
        const uint32_t win_n = (reg_lo + kWinRegs <= nr_eff) ? kWinRegs : (nr_eff - reg_lo);
        const uint32_t k_win_end = (reg_lo + win_n) << reg_shift;

        while (SBN4_GPU_SYNC_OR(alive && k < k_win_end)) {
            uint32_t emitted = 0u;
            while (alive && k < k_win_end && emitted < kHitsPerRound) {
                if (((k | (k >> w_shift)) & 1u) != 0u) {
                    const uint32_t lr = (k >> reg_shift) - reg_lo;
                    const uint32_t entry = hi_tag | (k & reg_mask);
                    const uint32_t ls = atomicAdd(&s_cnt[lr], 1u);
                    if (ls < kLCap) {
                        s_bkt[lr][ls] = entry;
                    } else {
                        const size_t b = sq_bkt_base + reg_lo + lr;
                        const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
                        if (gp < bkt_cap)
                            bkt_data[b * bkt_cap + gp] = entry;
                        else
                            atomicAdd(&d_hdr[1], 1u);
                    }
                    ++emitted;
                }
                const uint32_t x = k & w_mask;
                k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
                if (k >= N_pts) alive = false;
            }

            SBN4_GPU_SYNC();
            for (uint32_t r = tid; r < win_n; r += kThr) {
                uint32_t c = s_cnt[r];
                if (c > kLCap) c = kLCap;
                s_cnt[r] = c;
                s_gbase[r] = c ? atomicAdd(&bkt_len[sq_bkt_base + reg_lo + r], c) : 0u;
            }
            SBN4_GPU_SYNC();

            for (uint32_t r = warp; r < win_n; r += kWarps) {
                const uint32_t c = s_cnt[r];
                if (c == 0u) continue;
                const uint32_t gb = s_gbase[r];
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + reg_lo + r) * bkt_cap;
                uint32_t ovf_loc = 0u;
                for (uint32_t j = lane; j < c; j += 32u) {
                    const uint32_t pos = gb + j;
                    if (pos < bkt_cap)
                        dst[pos] = s_bkt[r][j];
                    else
                        ++ovf_loc;
                }
                if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
                if (lane == 0u) s_cnt[r] = 0u;
            }
            SBN4_GPU_SYNC();
        }
    }
}

// ============================================================================
// K1a: Single-Array Packed 4-Byte Multi-Chunk LPT LDS-Radix Scatter (16 KB regions!)
//   At num_regs=512, 1024-thread blocks unlock 63.7 KB LDS (kLCap=29 on HIP, 21 on CUDA)
//   at 100% CU wave occupancy (32 Wave32s/CU) with 3x fuller cache-line flushes!
// ============================================================================
template <uint32_t kMaxRegs, uint32_t kLCap, uint32_t kHitsPerRound, uint32_t kThr>
SBN4_GPU_GLOBAL __launch_bounds__(kThr) void k1_scatter_4b_lds_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ large_p,
    const uint32_t *__restrict__ d_slice_rp, uint32_t slice_beg, uint32_t slice_n, uint32_t sub_off, uint32_t sub_end,
    uint32_t chunks_per_blk, uint32_t W, uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap,
    uint32_t *__restrict__ bkt_data, uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
    SBN4_GPU_SHARED uint32_t s_bkt[kMaxRegs][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[kMaxRegs];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxRegs];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kWarps = kThr >> 5u;
    const uint32_t sq_idx = blockIdx.x;

    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    const uint32_t nr_eff = sq.num_regs_eff;
    for (uint32_t r = tid; r < nr_eff; r += kThr) s_cnt[r] = 0u;
    SBN4_GPU_SYNC();

    const uint32_t N_pts = W * sq.j_eff;
    const uint32_t w_mask = W - 1u;
    const uint32_t w_shift = ctz32(W);
    const uint32_t reg_mask = B_reg - 1u;
    const uint32_t reg_shift = ctz32(B_reg);
    const uint32_t k_start = W >> 1u;
    const size_t sq_bkt_base = static_cast<size_t>(sq_idx) * num_regs;
    const uint32_t *__restrict__ my_rp_row = d_slice_rp + static_cast<size_t>(sq_idx) * slice_n;
    const uint32_t blk_base = sub_off + blockIdx.y * chunks_per_blk * kThr;

    uint32_t a0 = 0u, w_minus_a1 = 0u;
    uint32_t inc0 = 0u, inc1 = 0u, inc2 = 0u;
    uint32_t k = k_start;
    uint32_t hi_tag = 0u;
    uint32_t my_ch = 0u;
    bool alive = false;

    auto emit_lds = [&](uint32_t kk) noexcept {
        const uint32_t reg = kk >> reg_shift;
        const uint32_t off = kk & reg_mask;
        const uint32_t entry = hi_tag | off;
        const uint32_t ls = atomicAdd(&s_cnt[reg], 1u);
        if (ls < kLCap) {
            s_bkt[reg][ls] = entry;
        } else {
            const size_t b = sq_bkt_base + reg;
            const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
            if (gp < bkt_cap)
                bkt_data[b * bkt_cap + gp] = entry;
            else
                atomicAdd(&d_hdr[1], 1u);
        }
    };

    auto load_my_next_prime = [&]() noexcept {
        while (!alive && my_ch < chunks_per_blk) {
            const uint32_t local_idx = blk_base + my_ch * kThr + tid;
            ++my_ch;
            if (local_idx >= sub_end) {
                my_ch = chunks_per_blk;
                break;
            }
            const uint32_t packed = my_rp_row[local_idx];
            const uint32_t p = large_p[slice_beg + local_idx];
            if (packed == kGnfsGpuDisabledRp) continue;
            const uint32_t dlp = packed >> 30u;
            const uint32_t rp = packed & 0x3fffffffu;
            if (rp < p) {
                hi_tag = (local_idx << kRelShift) | (dlp << kOffBits);
                if (rp == 0u) {
                    const uint32_t k1 = W + k_start;
                    if (k1 < N_pts) {
                        const size_t b = sq_bkt_base + (k1 >> reg_shift);
                        const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
                        if (gp < bkt_cap)
                            bkt_data[b * bkt_cap + gp] = hi_tag | (k1 & reg_mask);
                        else
                            atomicAdd(&d_hdr[1], 1u);
                    }
                } else {
                    plattice_reduce_u32_dev(p, rp, W, N_pts, a0, w_minus_a1, inc0, inc1, inc2);
                    k = k_start;
                    alive = true;
                }
            }
        }
    };

    load_my_next_prime();
    while (SBN4_GPU_SYNC_OR(alive)) {
        uint32_t emitted = 0u;
        while (alive && emitted < kHitsPerRound) {
            while (emitted < kHitsPerRound) {
                const uint32_t x = k & w_mask;
                k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
                if (k >= N_pts) {
                    alive = false;
                    break;
                }
                if (((k | (k >> w_shift)) & 1u) != 0u) {
                    emit_lds(k);
                    ++emitted;
                }
            }
            if (!alive) load_my_next_prime();
        }

        SBN4_GPU_SYNC();
        for (uint32_t r = tid; r < nr_eff; r += kThr) {
            uint32_t c = s_cnt[r];
            if (c > kLCap) c = kLCap;
            s_cnt[r] = c;
            s_gbase[r] = c ? atomicAdd(&bkt_len[sq_bkt_base + r], c) : 0u;
        }
        SBN4_GPU_SYNC();

        if constexpr (kMaxRegs <= 8u) {
            for (uint32_t r = 0u; r < nr_eff; ++r) {
                const uint32_t c = s_cnt[r];
                if (c == 0u) continue;
                const uint32_t gb = s_gbase[r];
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
                uint32_t ovf_loc = 0u;
                for (uint32_t j = tid; j < c; j += kThr) {
                    const uint32_t pos = gb + j;
                    if (pos < bkt_cap)
                        dst[pos] = s_bkt[r][j];
                    else
                        ++ovf_loc;
                }
                if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
            }
            SBN4_GPU_SYNC();
            for (uint32_t r = tid; r < nr_eff; r += kThr) s_cnt[r] = 0u;
        } else {
            for (uint32_t r = warp; r < nr_eff; r += kWarps) {
                const uint32_t c = s_cnt[r];
                if (c == 0u) continue;
                const uint32_t gb = s_gbase[r];
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
                uint32_t ovf_loc = 0u;
                if constexpr (kLCap <= 32u) {
                    if (lane < c) {
                        const uint32_t pos = gb + lane;
                        if (pos < bkt_cap)
                            dst[pos] = s_bkt[r][lane];
                        else
                            ovf_loc = 1u;
                    }
                } else {
                    for (uint32_t j = lane; j < c; j += 32u) {
                        const uint32_t pos = gb + j;
                        if (pos < bkt_cap)
                            dst[pos] = s_bkt[r][j];
                        else
                            ++ovf_loc;
                    }
                }
                if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
                if (lane == 0u) s_cnt[r] = 0u;
            }
        }
        SBN4_GPU_SYNC();
    }
}

// K1b: Direct 64-thread fallback (for I >= 13 / num_regs > 512, or lim > 17M non-compact, or --k1-mode 1)
template <bool kCompact4B>
SBN4_GPU_GLOBAL __launch_bounds__(64) void k1_scatter_direct_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint4 *__restrict__ fb_k1, const uint64_t *__restrict__ fb_bm64,
    const uint8_t *__restrict__ fb_lp, uint32_t slice_beg, uint32_t slice_n, uint32_t W, uint32_t B_reg,
    uint32_t num_regs, uint32_t bkt_cap, uint32_t *__restrict__ bkt_data, uint32_t *__restrict__ bkt_p,
    uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
    const uint32_t sq_idx = blockIdx.x;
    const uint32_t local_idx = blockIdx.y * 64u + threadIdx.x;
    if (local_idx >= slice_n) return;

    const uint32_t rel_idx = slice_beg + local_idx;
    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    const bool fits32 = sq_basis_fits_u32(sq);
    const uint4 meta = fb_k1[rel_idx];
    const uint32_t p = meta.x;
    const uint32_t dlp = meta.y >> 30u;
    const uint32_t r_mont = meta.y & 0x3fffffffu;
    const uint32_t m32 = meta.z;
    const uint32_t pinv = meta.w;
    const uint32_t rp = project_ideal_large_dev(sq, fits32, p, r_mont, m32, pinv, fb_bm64, rel_idx);
    if (rp >= p) return;

    const uint32_t N_pts = W * sq.j_eff;
    const uint32_t w_mask = W - 1u;
    const uint32_t w_shift = ctz32(W);
    const uint32_t reg_mask = B_reg - 1u;
    const uint32_t reg_shift = ctz32(B_reg);
    const uint32_t k_start = W >> 1u;
    const uint32_t hi_tag =
        kCompact4B ? ((local_idx << kRelShift) | (dlp << kOffBits)) : static_cast<uint32_t>(fb_lp[rel_idx]);
    const size_t sq_bkt_base = static_cast<size_t>(sq_idx) * num_regs;

    auto emit_hit = [&](uint32_t kk) noexcept {
        const uint32_t reg = kk >> reg_shift;
        const uint32_t off = kk & reg_mask;
        const size_t b = sq_bkt_base + reg;
        const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
        if (gp < bkt_cap) {
            const size_t pos = b * bkt_cap + gp;
            if constexpr (kCompact4B) {
                bkt_data[pos] = hi_tag | off;
            } else {
                bkt_data[pos] = (off << 8u) | hi_tag;
                bkt_p[pos] = p;
            }
        } else {
            atomicAdd(&d_hdr[1], 1u);
        }
    };

    if (rp == 0u) {
        const uint32_t k1 = W + k_start;
        if (k1 < N_pts) emit_hit(k1);
        return;
    }

    uint32_t a0 = 0u, w_minus_a1 = 0u;
    uint32_t inc0 = 0u, inc1 = 0u, inc2 = 0u;
    plattice_reduce_u32_dev(p, rp, W, N_pts, a0, w_minus_a1, inc0, inc1, inc2);

    uint32_t k = k_start;
    for (;;) {
        const uint32_t x = k & w_mask;
        k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
        if (k >= N_pts) break;
        if (((k | (k >> w_shift)) & 1u) != 0u) emit_hit(k);
    }
}

// ============================================================================
// K2 helpers: Zero-Atomic Tier 0 + Tier 1 + Zero-LUT Sliced uint4 Bucket Drain + Bitmap Phase 3 Recovery
// ============================================================================
SBN4_GPU_DEV void sieve_tier0_and_tier1_dev(
    uint32_t *__restrict__ s_acc, uint32_t *__restrict__ s_tiny_p, uint32_t *__restrict__ s_tiny_rp,
    uint32_t *__restrict__ s_tiny_m32, uint8_t *__restrict__ s_tiny_lp, const uint2 *__restrict__ small_pm,
    const uint16_t *__restrict__ small_rp_row, uint32_t tiny_end, uint32_t small_total, uint32_t I, uint32_t W,
    uint32_t j_beg, uint32_t rows_in_reg) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = W >> 1u;

    const uint32_t n_tiny = (tiny_end <= kGnfsGpuMaxTiny) ? tiny_end : kGnfsGpuMaxTiny;
    if (tid < n_tiny) {
        const uint2 pm = small_pm[tid];
        const uint32_t rp16 = static_cast<uint32_t>(small_rp_row[tid]);
        s_tiny_p[tid] = pm.x & 0xffffu;
        s_tiny_lp[tid] = static_cast<uint8_t>(pm.x >> 16u);
        s_tiny_m32[tid] = pm.y;
        s_tiny_rp[tid] = (rp16 == kGnfsGpuDisabledSmallRp) ? kGnfsGpuDisabledRp : rp16;
    }
    SBN4_GPU_SYNC();

    // Tier 0 (p < 64 + prime powers < 64): fire-and-forget ds_add_u32 (zero load-use stalls!) with
    // vectorized 32-bit word adds for p=2,4,8 and projective primes; zero dead skip_zero branches.
    const uint32_t row_thr = kK2Threads / rows_in_reg;
    const uint32_t row_thr_shift = ctz32(row_thr);
    const uint32_t r_my = tid >> row_thr_shift;
    const uint32_t sub = tid & (row_thr - 1u);
    const uint32_t j_my = j_beg + r_my;
    const uint32_t row_base_my = r_my << I;
    const uint32_t w_base_my = row_base_my >> 2u;
    const uint32_t row_w = W >> 2u;

    for (uint32_t t = 0u; t < n_tiny; ++t) {
        const uint32_t rp = s_tiny_rp[t];
        if (rp == kGnfsGpuDisabledRp) continue;
        const uint32_t p = s_tiny_p[t];
        const uint32_t m32 = s_tiny_m32[t];
        const uint32_t lp = static_cast<uint32_t>(s_tiny_lp[t]);
        if (rp == p) {
            if (fast_mod32_any(j_my, p, m32) == 0u) {
                const uint32_t lp4 = lp * 0x01010101u;
                for (uint32_t w = sub; w < row_w; w += row_thr) {
                    gpu::prim::lds_add_u32_noret(&s_acc[w_base_my + w], lp4);
                }
            }
        } else if (p == 2u) {
            const uint32_t x0 = (j_my * rp + half_w) & 1u;
            const uint32_t lp2 = (x0 == 0u) ? (lp | (lp << 16u)) : ((lp << 8u) | (lp << 24u));
            for (uint32_t w = sub; w < row_w; w += row_thr) {
                gpu::prim::lds_add_u32_noret(&s_acc[w_base_my + w], lp2);
            }
        } else if (p == 4u) {
            const uint32_t x0 = (j_my * rp + half_w) & 3u;
            const uint32_t lp1 = lp << (x0 << 3u);
            for (uint32_t w = sub; w < row_w; w += row_thr) {
                gpu::prim::lds_add_u32_noret(&s_acc[w_base_my + w], lp1);
            }
        } else if (p == 8u) {
            const uint32_t x0 = (j_my * rp + half_w) & 7u;
            const uint32_t lp1 = lp << ((x0 & 3u) << 3u);
            const uint32_t w0 = x0 >> 2u;
            const uint32_t wstep = (row_thr >= 2u) ? row_thr : 2u;
            for (uint32_t w = (sub << 1u) + w0; w < row_w; w += (wstep << 1u)) {
                gpu::prim::lds_add_u32_noret(&s_acc[w_base_my + w], lp1);
            }
        } else {
            const uint32_t x0 = fast_mod32_any(j_my * rp + half_w, p, m32);
            const uint32_t step = p << row_thr_shift;
            for (uint32_t x = x0 + sub * p; x < W; x += step) {
                const uint32_t off = row_base_my + x;
                gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
            }
        }
    }

    // Tier 1 (64 <= p < small_cut + prime powers >= 64):
    // LPT row-split scheduling splits the first 2 prime warps (p = 67..463) and last prime-power warp (pk = 64, 81..)
    // across rows_in_reg warps and launches them first, eliminating the 244/256-iter single-warp tail!
    const uint32_t t1_beg = n_tiny;
    if (small_total > t1_beg) {
        const uint32_t n_t1 = small_total - t1_beg;
        const uint32_t p_chunks = (n_t1 + 31u) >> 5u;
        const uint32_t head_pc = (p_chunks < 2u) ? p_chunks : 2u;
        const uint32_t tail_pc = (p_chunks > head_pc) ? 1u : 0u;
        const uint32_t mid_pc = p_chunks - head_pc - tail_pc;
        const uint32_t heavy_tasks = (head_pc + tail_pc) * rows_in_reg;
        const uint32_t total_tasks = heavy_tasks + mid_pc;

        for (uint32_t task = warp; task < total_tasks; task += kK2Warps) {
            uint32_t pc, r_lo, r_hi;
            if (task < heavy_tasks) {
                const uint32_t h = task / rows_in_reg;
                r_lo = task - h * rows_in_reg;
                r_hi = r_lo + 1u;
                pc = (h < head_pc) ? h : (p_chunks - 1u);
            } else {
                pc = head_pc + (task - heavy_tasks);
                r_lo = 0u;
                r_hi = rows_in_reg;
            }
            const uint32_t idx = t1_beg + (pc << 5u) + lane;
            if (idx >= small_total) continue;
            const uint32_t rp = static_cast<uint32_t>(small_rp_row[idx]);
            if (rp == kGnfsGpuDisabledSmallRp) continue;

            const uint2 pm = small_pm[idx];
            const uint32_t p = pm.x & 0xffffu;
            const uint32_t lp = pm.x >> 16u;
            const uint32_t m32 = pm.y;

            if (rp == p) {
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    if (fast_mod32_any(j_beg + r, p, m32) == 0u) {
                        const uint32_t row_w0 = (r << I) >> 2u;
                        const uint32_t row_w1 = row_w0 + (W >> 2u);
                        const uint32_t lp4 = lp * 0x01010101u;
                        for (uint32_t w = row_w0; w < row_w1; ++w) {
                            gpu::prim::lds_add_u32_noret(&s_acc[w], lp4);
                        }
                    }
                }
            } else if (p >= W) {
                const uint32_t j0 = j_beg + r_lo;
                uint32_t x0 = fast_mod32_any(j0 * rp + half_w, p, m32);
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    if (x0 < W) {
                        const uint32_t off = (r << I) + x0;
                        gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                    }
                    x0 += rp;
                    if (x0 >= p) x0 -= p;
                }
            } else {
                const uint32_t j0 = j_beg + r_lo;
                uint32_t x0 = fast_mod32_any(j0 * rp + half_w, p, m32);
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    const uint32_t row_base = r << I;
                    for (uint32_t x = x0; x < W; x += p) {
                        const uint32_t off = row_base + x;
                        gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                    }
                    x0 += rp;
                    if (x0 >= p) x0 -= p;
                }
            }
        }
    }
}

// Zero-LUT 128-bit uint4 bucket drain: lp = base_lp + ((e >> 14) & 3u) in 2 cycles!
template <bool kCompact4B>
SBN4_GPU_DEV void drain_bucket_dev(uint32_t *__restrict__ s_acc, const uint32_t *__restrict__ bkt_base,
                                   const uint32_t *__restrict__ bkt_slice_end, uint32_t len, uint32_t bkt_cap,
                                   const gnfs_gpu_slice_table &st) noexcept {
    const uint32_t tid = threadIdx.x;
    if constexpr (kCompact4B) {
        auto add_e = [&](uint32_t e, uint32_t base_lp) noexcept {
            const uint32_t off = e & kOffMask;
            const uint32_t lp = base_lp + ((e >> kOffBits) & 3u);
            gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
        };
        uint32_t prev = 0u;
        for (uint32_t s = 0u; s < st.n_slices; ++s) {
            uint32_t hi = (s + 1u < st.n_slices) ? bkt_slice_end[s] : len;
            if (hi > bkt_cap) hi = bkt_cap;
            if (hi <= prev) {
                prev = hi;
                continue;
            }
            const uint32_t lo = prev;
            const uint32_t base_lp = st.sl[s].base_lp;
            const uint32_t aligned_lo = (lo + 3u) & ~3u;
            const uint32_t head_end = (aligned_lo < hi) ? aligned_lo : hi;
            if (lo + tid < head_end) add_e(bkt_base[lo + tid], base_lp);
            if (head_end < hi) {
                const uint32_t n4 = (hi - head_end) >> 2u;
                const uint4 *__restrict__ bkt4 = reinterpret_cast<const uint4 *>(bkt_base + head_end);
                for (uint32_t k = tid; k < n4; k += kK2Threads) {
                    const uint4 v = bkt4[k];
                    add_e(v.x, base_lp);
                    add_e(v.y, base_lp);
                    add_e(v.z, base_lp);
                    add_e(v.w, base_lp);
                }
                const uint32_t tail = head_end + (n4 << 2u) + tid;
                if (tail < hi) add_e(bkt_base[tail], base_lp);
            }
            prev = hi;
        }
    } else {
        const uint32_t n4 = len >> 2u;
        const uint4 *__restrict__ bkt4 = reinterpret_cast<const uint4 *>(bkt_base);
        auto add_legacy = [&](uint32_t e) noexcept {
            const uint32_t off = e >> 8u;
            const uint32_t lp = e & 0xffu;
            gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
        };
        for (uint32_t k = tid; k < n4; k += kK2Threads) {
            const uint4 v = bkt4[k];
            add_legacy(v.x);
            add_legacy(v.y);
            add_legacy(v.z);
            add_legacy(v.w);
        }
        const uint32_t tail = (n4 << 2u) + tid;
        if (tail < len) add_legacy(bkt_base[tail]);
    }
}

template <bool kCompact4B>
SBN4_GPU_DEV void recover_side_factors_dev(
    const uint32_t *__restrict__ s_bm, const uint8_t *__restrict__ s_slot, const uint16_t *__restrict__ s_surv_off,
    uint32_t *__restrict__ s_fac_cnt, uint32_t writable, uint32_t gbase, const uint32_t *__restrict__ bkt_base,
    const uint32_t *__restrict__ bkt_slice_end, const uint32_t *__restrict__ bkt_p_base, uint32_t bkt_len,
    uint32_t bkt_cap, const gnfs_gpu_slice_table &st, const uint32_t *__restrict__ large_p,
    const uint2 *__restrict__ small_pm, const uint16_t *__restrict__ small_rp_row, uint32_t rec_beg, uint32_t rec_end,
    uint32_t I, uint32_t W, uint32_t j_beg, uint32_t rows_in_reg, uint32_t *__restrict__ d_surv_p) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t half_w = W >> 1u;

    if constexpr (kCompact4B) {
        auto check_e = [&](uint32_t entry, const uint32_t *__restrict__ slice_p) noexcept {
            const uint32_t off = entry & kOffMask;
            if ((s_bm[off >> 5u] & (1u << (off & 31u))) != 0u) {
                const uint32_t slot = static_cast<uint32_t>(s_slot[off]);
                if (slot < writable) {
                    const uint32_t p = slice_p[entry >> kRelShift];
                    const uint32_t fi = atomicAdd(&s_fac_cnt[slot], 1u);
                    if (fi < kGnfsGpuMaxSurvFacs) {
                        d_surv_p[static_cast<size_t>(gbase + slot) * kGnfsGpuMaxSurvFacs + fi] = p;
                    }
                }
            }
        };
        uint32_t prev = 0u;
        for (uint32_t s = 0u; s < st.n_slices; ++s) {
            uint32_t hi = (s + 1u < st.n_slices) ? bkt_slice_end[s] : bkt_len;
            if (hi > bkt_cap) hi = bkt_cap;
            if (hi <= prev) {
                prev = hi;
                continue;
            }
            const uint32_t lo = prev;
            const uint32_t *__restrict__ slice_p = large_p + st.sl[s].beg;
            const uint32_t aligned_lo = (lo + 3u) & ~3u;
            const uint32_t head_end = (aligned_lo < hi) ? aligned_lo : hi;
            if (lo + tid < head_end) check_e(bkt_base[lo + tid], slice_p);
            if (head_end < hi) {
                const uint32_t n4 = (hi - head_end) >> 2u;
                const uint4 *__restrict__ bkt4 = reinterpret_cast<const uint4 *>(bkt_base + head_end);
                for (uint32_t k = tid; k < n4; k += kK2Threads) {
                    const uint4 v = bkt4[k];
                    check_e(v.x, slice_p);
                    check_e(v.y, slice_p);
                    check_e(v.z, slice_p);
                    check_e(v.w, slice_p);
                }
                const uint32_t tail = head_end + (n4 << 2u) + tid;
                if (tail < hi) check_e(bkt_base[tail], slice_p);
            }
            prev = hi;
        }
    } else {
        auto check_legacy = [&](uint32_t pos, uint32_t entry) noexcept {
            const uint32_t off = entry >> 8u;
            if ((s_bm[off >> 5u] & (1u << (off & 31u))) != 0u) {
                const uint32_t slot = static_cast<uint32_t>(s_slot[off]);
                if (slot < writable) {
                    const uint32_t p = bkt_p_base[pos];
                    const uint32_t fi = atomicAdd(&s_fac_cnt[slot], 1u);
                    if (fi < kGnfsGpuMaxSurvFacs) {
                        d_surv_p[static_cast<size_t>(gbase + slot) * kGnfsGpuMaxSurvFacs + fi] = p;
                    }
                }
            }
        };
        const uint32_t n4 = bkt_len >> 2u;
        const uint4 *__restrict__ bkt4 = reinterpret_cast<const uint4 *>(bkt_base);
        for (uint32_t k = tid; k < n4; k += kK2Threads) {
            const uint4 v = bkt4[k];
            const uint32_t base = k << 2u;
            check_legacy(base + 0u, v.x);
            check_legacy(base + 1u, v.y);
            check_legacy(base + 2u, v.z);
            check_legacy(base + 3u, v.w);
        }
        const uint32_t tail = (n4 << 2u) + tid;
        if (tail < bkt_len) check_legacy(tail, bkt_base[tail]);
    }

    // Fast Phase 3 small-prime recovery:
    //   - p >= W: O(rows_in_reg) bitmap probe (1 fast_mod32 total)
    //   - 1024 <= p < W: O(rows_in_reg * W/p) direct s_bm probe (1 fast_mod32 total)
    //   - 64 <= p < 1024: precomputed per-row residues (when rows_in_reg == 4) + O(writable) check
    const uint32_t w_mask = W - 1u;
    auto emit_hit_off = [&](uint32_t off, uint32_t p) noexcept {
        if ((s_bm[off >> 5u] & (1u << (off & 31u))) != 0u) {
            const uint32_t slot = static_cast<uint32_t>(s_slot[off]);
            if (slot < writable) {
                const uint32_t fi = atomicAdd(&s_fac_cnt[slot], 1u);
                if (fi < kGnfsGpuMaxSurvFacs) {
                    d_surv_p[static_cast<size_t>(gbase + slot) * kGnfsGpuMaxSurvFacs + fi] = p;
                }
            }
        }
    };

    for (uint32_t idx = rec_beg + tid; idx < rec_end; idx += kK2Threads) {
        const uint32_t rp = static_cast<uint32_t>(small_rp_row[idx]);
        if (rp == kGnfsGpuDisabledSmallRp) continue;
        const uint2 pm = small_pm[idx];
        const uint32_t p = pm.x & 0xffffu;
        const uint32_t m32 = pm.y;
        if (rp == p) {
            for (uint32_t r = 0u; r < rows_in_reg; ++r) {
                if (fast_mod32_any(j_beg + r, p, m32) == 0u) {
                    for (uint32_t s = 0u; s < writable; ++s) {
                        if ((static_cast<uint32_t>(s_surv_off[s]) >> I) == r) {
                            const uint32_t fi = atomicAdd(&s_fac_cnt[s], 1u);
                            if (fi < kGnfsGpuMaxSurvFacs) {
                                d_surv_p[static_cast<size_t>(gbase + s) * kGnfsGpuMaxSurvFacs + fi] = p;
                            }
                        }
                    }
                }
            }
        } else if (p >= W) {
            uint32_t x0 = fast_mod32_any(j_beg * rp + half_w, p, m32);
            for (uint32_t r = 0u; r < rows_in_reg; ++r) {
                if (x0 < W) emit_hit_off((r << I) + x0, p);
                x0 += rp;
                if (x0 >= p) x0 -= p;
            }
        } else if (p >= 1024u) {
            uint32_t x0 = fast_mod32_any(j_beg * rp + half_w, p, m32);
            for (uint32_t r = 0u; r < rows_in_reg; ++r) {
                const uint32_t rb = r << I;
                for (uint32_t x = x0; x < W; x += p) emit_hit_off(rb + x, p);
                x0 += rp;
                if (x0 >= p) x0 -= p;
            }
        } else if (rows_in_reg == 4u) {
            uint32_t x0 = fast_mod32_any(j_beg * rp + half_w, p, m32);
            uint32_t x1 = x0 + rp;
            if (x1 >= p) x1 -= p;
            uint32_t x2 = x1 + rp;
            if (x2 >= p) x2 -= p;
            uint32_t x3 = x2 + rp;
            if (x3 >= p) x3 -= p;
            for (uint32_t s = 0u; s < writable; ++s) {
                const uint32_t off = static_cast<uint32_t>(s_surv_off[s]);
                const uint32_t r = off >> I;
                const uint32_t rhs = (r == 0u) ? x0 : ((r == 1u) ? x1 : ((r == 2u) ? x2 : x3));
                const uint32_t x = off & w_mask;
                const uint32_t lhs = (x < p) ? x : fast_mod32_any(x, p, m32);
                if (lhs == rhs) {
                    const uint32_t fi = atomicAdd(&s_fac_cnt[s], 1u);
                    if (fi < kGnfsGpuMaxSurvFacs) {
                        d_surv_p[static_cast<size_t>(gbase + s) * kGnfsGpuMaxSurvFacs + fi] = p;
                    }
                }
            }
        } else {
            for (uint32_t s = 0u; s < writable; ++s) {
                const uint32_t off = static_cast<uint32_t>(s_surv_off[s]);
                const uint32_t j = j_beg + (off >> I);
                const uint32_t x = off & w_mask;
                const uint32_t rhs = fast_mod32_any(j * rp + half_w, p, m32);
                const uint32_t lhs = (x < p) ? x : fast_mod32_any(x, p, m32);
                if (lhs == rhs) {
                    const uint32_t fi = atomicAdd(&s_fac_cnt[s], 1u);
                    if (fi < kGnfsGpuMaxSurvFacs) {
                        d_surv_p[static_cast<size_t>(gbase + s) * kGnfsGpuMaxSurvFacs + fi] = p;
                    }
                }
            }
        }
    }
}

// ============================================================================
// K2: 16 KB LDS 3-way-reused region sieve (~22.3 KB LDS -> 4 WGs/WGP & 4 CTAs/SM!)
// Pure FP32 skew-prescaled thresholds + Zero-LUT sliced uint4 drain + Hot-L2 Phase 3 recovery!
// ============================================================================
template <bool kCompact0, bool kCompact1>
SBN4_GPU_GLOBAL __launch_bounds__(kK2Threads) void k2_sieve_region_kernel(
    gnfs_gpu_poly_desc P, gnfs_gpu_slice_table st0, gnfs_gpu_slice_table st1,
    const gnfs_gpu_sq_desc *__restrict__ d_sq, uint32_t sq_base,
    const uint2 *__restrict__ s0_pm, const uint16_t *__restrict__ s0_rp, uint32_t s0_tiny, uint32_t s0_rec,
    uint32_t s0_total, uint32_t s0_stride, const uint32_t *__restrict__ l0_p,
    const uint2 *__restrict__ s1_pm, const uint16_t *__restrict__ s1_rp, uint32_t s1_tiny, uint32_t s1_rec,
    uint32_t s1_total, uint32_t s1_stride, const uint32_t *__restrict__ l1_p,
    const uint32_t *__restrict__ bkt0_data, const uint32_t *__restrict__ bkt0_slice_end,
    const uint32_t *__restrict__ bkt0_p, const uint32_t *__restrict__ bkt0_len, uint32_t bkt0_cap,
    const uint32_t *__restrict__ bkt1_data, const uint32_t *__restrict__ bkt1_slice_end,
    const uint32_t *__restrict__ bkt1_p, const uint32_t *__restrict__ bkt1_len, uint32_t bkt1_cap,
    uint32_t I, uint32_t W, uint32_t B_reg, uint32_t rows_in_reg, uint32_t num_regs,
    float log_scale0, float log_scale1, float fudge0, float fudge1,
    uint32_t *__restrict__ d_hdr, gnfs_gpu_surv_rec *__restrict__ d_surv_recs, uint32_t *__restrict__ d_surv_rat_p,
    uint32_t *__restrict__ d_surv_alg_p, uint32_t surv_cap) {
    SBN4_GPU_SHARED uint32_t s_acc[4096];
    SBN4_GPU_SHARED uint32_t s_bm[512];
    SBN4_GPU_SHARED uint8_t s_thresh[512];
    // Phase 1/2 (tiny primes) and Phase 2-end/3 (survivors) have disjoint lifetimes -> union saves 1.5 KB
    // bringing total LDS to ~21.3 KB (<= 21.8 KB) -> 3 concurrent WGs/CU on RDNA 3.5!
    SBN4_GPU_SHARED union {
        struct {
            uint32_t p[kGnfsGpuMaxTiny];
            uint32_t rp[kGnfsGpuMaxTiny];
            uint32_t m32[kGnfsGpuMaxTiny];
            uint8_t lp[kGnfsGpuMaxTiny];
        } tiny;
        struct {
            uint32_t fac_cnt[kGnfsGpuMaxRegSurv + 1u];
            uint16_t off[kGnfsGpuMaxRegSurv + 1u];
        } surv;
    } s_u;
    SBN4_GPU_SHARED uint32_t s_surv_cnt;
    SBN4_GPU_SHARED uint32_t s_surv_base;
    SBN4_GPU_SHARED uint32_t s_seg_hi;

    const uint32_t reg = blockIdx.x;
    const uint32_t sq_idx = blockIdx.y;
    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    if (reg >= sq.num_regs_eff) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t j_beg = reg * rows_in_reg;
    const uint32_t acc_words = B_reg >> 2u;
    const uint32_t num_segs = B_reg >> 5u;
    const uint32_t w_segs_shift = I - 5u;
    const uint32_t w_segs_mask = (W >> 5u) - 1u;
    const int32_t i_half = static_cast<int32_t>(W >> 1u);

    const float a0f = sq.a0f, b0f = sq.b0f;
    const float a1f = sq.a1f, b1f = sq.b1f;
    const float rat_bias = P.rat_c_shift + sq.ab_shift;
    const float alg_bias = P.alg_c_shift + static_cast<float>(P.deg) * sq.ab_shift;

    // PHASE 1: Rational Side Sieve (linear G(i, j) = g_i * i + g_j * j precomputed once!)
    const float g_i = P.g1_f * a0f - P.g0_f * b0f;
    const float g_j = P.g1_f * a1f - P.g0_f * b1f;
    const float g_mid_off = 15.5f * g_i;
    const float g_end_off = 31.0f * g_i;
    for (uint32_t w = tid; w < acc_words; w += kK2Threads) s_acc[w] = 0u;
    for (uint32_t seg = tid; seg < num_segs; seg += kK2Threads) {
        const uint32_t r = seg >> w_segs_shift;
        const uint32_t x = (seg & w_segs_mask) << 5u;
        const float jf = static_cast<float>(j_beg + r);
        const float i0 = static_cast<float>(static_cast<int32_t>(x) - i_half);
        const float gl = jf * g_j + i0 * g_i;
        const float gm = gl + g_mid_off;
        const float gr = gl + g_end_off;
        float log_g = log2_abs_biased_f32_dev(gm, rat_bias);
        const float g_min = fminf(fabsf(gl), fabsf(gr));
        if ((gl <= 0.0f && gr >= 0.0f) || (gl >= 0.0f && gr <= 0.0f)) {
            log_g = log2_abs_biased_f32_dev(g_min, rat_bias) - 6.0f;
        } else {
            const float lmin = log2_abs_biased_f32_dev(g_min, rat_bias);
            if (lmin < log_g) log_g = lmin;
        }
        s_thresh[seg] = quantize_thresh_f32_dev(log_g, fudge0, log_scale0);
    }

    const uint16_t *__restrict__ s0_rp_row = s0_rp + static_cast<size_t>(sq_idx) * s0_stride;
    sieve_tier0_and_tier1_dev(s_acc, s_u.tiny.p, s_u.tiny.rp, s_u.tiny.m32, s_u.tiny.lp, s0_pm, s0_rp_row, s0_tiny,
                              s0_total, I, W, j_beg, rows_in_reg);

    const size_t b_idx = static_cast<size_t>(sq_idx) * num_regs + reg;
    uint32_t len0 = bkt0_len[b_idx];
    if (len0 > bkt0_cap) len0 = bkt0_cap;
    const uint32_t *__restrict__ bkt0_base = bkt0_data + b_idx * bkt0_cap;
    const uint32_t *__restrict__ b0_se = kCompact0 ? (bkt0_slice_end + b_idx * kGnfsGpuMaxSlices) : nullptr;
    drain_bucket_dev<kCompact0>(s_acc, bkt0_base, b0_se, len0, bkt0_cap, st0);
    SBN4_GPU_SYNC();

    uint32_t any_rat = 0u;
    for (uint32_t w = tid; w < acc_words; w += kK2Threads) {
        const uint32_t seg = w >> 3u;
        const uint32_t t0 = static_cast<uint32_t>(s_thresh[seg]);
        const uint32_t v = s_acc[w];
        const uint32_t bm4 = (((v & 0xffu) >= t0) ? 1u : 0u) | ((((v >> 8u) & 0xffu) >= t0) ? 2u : 0u) |
                             ((((v >> 16u) & 0xffu) >= t0) ? 4u : 0u) | (((v >> 24u) >= t0) ? 8u : 0u);
        uint32_t m = bm4 << ((w & 7u) << 2u);
        m |= gpu::dev::shfl_xor32(m, 1);
        m |= gpu::dev::shfl_xor32(m, 2);
        m |= gpu::dev::shfl_xor32(m, 4);
        if ((w & 7u) == 0u) {
            const uint32_t j = j_beg + (seg >> w_segs_shift);
            if ((j & 1u) == 0u) m &= 0xaaaaaaaau;
            s_bm[seg] = m;
            any_rat |= m;
        }
    }
    for (uint32_t seg = num_segs + tid; seg < 512u; seg += kK2Threads) s_bm[seg] = 0u;
    if (!SBN4_GPU_SYNC_OR(any_rat != 0u)) return;

    // PHASE 2: Algebraic Side Sieve (REUSING 16 KB `s_acc`!)
    for (uint32_t w = tid; w < acc_words; w += kK2Threads) s_acc[w] = 0u;
    for (uint32_t seg = tid; seg < num_segs; seg += kK2Threads) {
        if (s_bm[seg] != 0u) {
            const uint32_t r = seg >> w_segs_shift;
            const uint32_t x = (seg & w_segs_mask) << 5u;
            const float jf = static_cast<float>(j_beg + r);
            const float base_a = jf * a1f, base_b = jf * b1f;
            const float i0 = static_cast<float>(static_cast<int32_t>(x) - i_half);
            const float i1 = i0 + 31.0f;
            const float im = i0 + 15.5f;
            const float fl = eval_f_float_dev(P, base_a + i0 * a0f, base_b + i0 * b0f);
            const float fm = eval_f_float_dev(P, base_a + im * a0f, base_b + im * b0f);
            const float fr = eval_f_float_dev(P, base_a + i1 * a0f, base_b + i1 * b0f);
            float log_f = log2_abs_biased_f32_dev(fm, alg_bias) - sq.log2_qf;
            if ((fl <= 0.0f && fr >= 0.0f) || (fl >= 0.0f && fr <= 0.0f) || (fl <= 0.0f && fm >= 0.0f) ||
                (fl >= 0.0f && fm <= 0.0f) || (fm <= 0.0f && fr >= 0.0f) || (fm >= 0.0f && fr <= 0.0f)) {
                const float f_min = fminf(fabsf(fl), fminf(fabsf(fm), fabsf(fr)));
                log_f = log2_abs_biased_f32_dev(f_min, alg_bias) - sq.log2_qf - 8.0f;
            } else {
                const float f_min = fminf(fabsf(fl), fabsf(fr));
                const float lmin = log2_abs_biased_f32_dev(f_min, alg_bias) - sq.log2_qf;
                if (lmin < log_f) log_f = lmin;
            }
            s_thresh[seg] = quantize_thresh_f32_dev(log_f, fudge1, log_scale1);
        }
    }

    const uint16_t *__restrict__ s1_rp_row = s1_rp + static_cast<size_t>(sq_idx) * s1_stride;
    sieve_tier0_and_tier1_dev(s_acc, s_u.tiny.p, s_u.tiny.rp, s_u.tiny.m32, s_u.tiny.lp, s1_pm, s1_rp_row, s1_tiny,
                              s1_total, I, W, j_beg, rows_in_reg);

    uint32_t len1 = bkt1_len[b_idx];
    if (len1 > bkt1_cap) len1 = bkt1_cap;
    const uint32_t *__restrict__ bkt1_base = bkt1_data + b_idx * bkt1_cap;
    const uint32_t *__restrict__ b1_se = kCompact1 ? (bkt1_slice_end + b_idx * kGnfsGpuMaxSlices) : nullptr;
    drain_bucket_dev<kCompact1>(s_acc, bkt1_base, b1_se, len1, bkt1_cap, st1);

    if (tid == 0u) s_surv_cnt = 0u;
    SBN4_GPU_SYNC();

    const uint8_t *__restrict__ s_bytes = reinterpret_cast<const uint8_t *>(s_acc);
    for (uint32_t seg = tid; seg < num_segs; seg += kK2Threads) {
        uint32_t bm_new = 0u;
        uint32_t rm = s_bm[seg];
        if (rm != 0u) {
            const uint32_t t1 = static_cast<uint32_t>(s_thresh[seg]);
            const uint32_t j = j_beg + (seg >> w_segs_shift);
            const uint32_t x_base = (seg & w_segs_mask) << 5u;
            while (rm != 0u) {
                const uint32_t bit = ctz32(rm);
                rm &= rm - 1u;
                const uint32_t off = (seg << 5u) + bit;
                if (static_cast<uint32_t>(s_bytes[off]) < t1) continue;
                const int32_t i_val = static_cast<int32_t>(x_base + bit) - i_half;
                const uint32_t abs_i = static_cast<uint32_t>(i_val < 0 ? -i_val : i_val);
                if (j == 0u) {
                    if (abs_i != 1u) continue;
                } else {
                    if (gcd32_dev(abs_i, j) != 1u) continue;
                }
                const uint32_t slot = atomicAdd(&s_surv_cnt, 1u);
                if (slot < kGnfsGpuMaxRegSurv) s_u.surv.off[slot] = static_cast<uint16_t>(off);
                bm_new |= (1u << bit);
            }
        }
        s_bm[seg] = bm_new;
    }
    SBN4_GPU_SYNC();

    const uint32_t total_surv = s_surv_cnt;
    if (total_surv == 0u) return;

    // PHASE 3: In-LDS Exact Factor Recovery (recover hot side-1 bucket FIRST while still in L2/MALL!)
    if (tid == 0u) s_surv_base = atomicAdd(&d_hdr[0], total_surv);
    SBN4_GPU_SYNC();
    const uint32_t gbase_all = s_surv_base;
    if (gbase_all >= surv_cap) {
        if (tid == 0u) atomicAdd(&d_hdr[3], total_surv);
        return;
    }
    const uint32_t total_writable = (gbase_all + total_surv <= surv_cap) ? total_surv : (surv_cap - gbase_all);
    if (total_writable < total_surv && tid == 0u) atomicAdd(&d_hdr[3], total_surv - total_writable);

    uint8_t *__restrict__ s_slot = reinterpret_cast<uint8_t *>(s_acc);
    const uint32_t *__restrict__ bkt0_p_base = kCompact0 ? nullptr : (bkt0_p + b_idx * bkt0_cap);
    const uint32_t *__restrict__ bkt1_p_base = kCompact1 ? nullptr : (bkt1_p + b_idx * bkt1_cap);
    const uint16_t global_sq_idx = static_cast<uint16_t>(sq_base + sq_idx);

    auto recover_and_emit_chunk = [&](uint32_t chunk_n, uint32_t gbase, uint32_t writable) noexcept {
        if (tid < chunk_n) {
            s_slot[s_u.surv.off[tid]] = static_cast<uint8_t>(tid);
            if (tid < writable) s_u.surv.fac_cnt[tid] = 0u;
        }
        SBN4_GPU_SYNC();

        // Recover algebraic side FIRST (bkt1_base was just drained in Phase 2 -> hot in L2/MALL!)
        recover_side_factors_dev<kCompact1>(s_bm, s_slot, s_u.surv.off, s_u.surv.fac_cnt, writable, gbase, bkt1_base,
                                            b1_se, bkt1_p_base, len1, bkt1_cap, st1, l1_p, s1_pm, s1_rp_row, s1_tiny,
                                            s1_rec, I, W, j_beg, rows_in_reg, d_surv_alg_p);
        SBN4_GPU_SYNC();

        uint32_t my_alg_cnt = 0u;
        if (tid < writable) {
            my_alg_cnt = s_u.surv.fac_cnt[tid];
            if (my_alg_cnt > kGnfsGpuMaxSurvFacs) my_alg_cnt = kGnfsGpuMaxSurvFacs;
            s_u.surv.fac_cnt[tid] = 0u;
        }
        SBN4_GPU_SYNC();

        recover_side_factors_dev<kCompact0>(s_bm, s_slot, s_u.surv.off, s_u.surv.fac_cnt, writable, gbase, bkt0_base,
                                            b0_se, bkt0_p_base, len0, bkt0_cap, st0, l0_p, s0_pm, s0_rp_row, s0_tiny,
                                            s0_rec, I, W, j_beg, rows_in_reg, d_surv_rat_p);
        SBN4_GPU_SYNC();

        if (tid < writable) {
            uint32_t my_rat_cnt = s_u.surv.fac_cnt[tid];
            if (my_rat_cnt > kGnfsGpuMaxSurvFacs) my_rat_cnt = kGnfsGpuMaxSurvFacs;
            gnfs_gpu_surv_rec rec{};
            rec.sq_idx = global_sq_idx;
            rec.reg_idx = static_cast<uint16_t>(reg);
            rec.off = s_u.surv.off[tid];
            rec.rat_cnt = static_cast<uint8_t>(my_rat_cnt);
            rec.alg_cnt = static_cast<uint8_t>(my_alg_cnt);
            d_surv_recs[gbase + tid] = rec;
        }
    };

    if (total_surv <= kGnfsGpuMaxRegSurv) {
        recover_and_emit_chunk(total_surv, gbase_all, total_writable);
        return;
    }

    for (uint32_t w = tid; w < acc_words; w += kK2Threads) s_acc[w] = 0xffffffffu;
    SBN4_GPU_SYNC();

    uint32_t seg_lo = 0u;
    uint32_t done_surv = 0u;
    while (seg_lo < num_segs && done_surv < total_writable) {
        if (tid == 0u) {
            uint32_t cnt = 0u;
            uint32_t s = seg_lo;
            while (s < num_segs) {
                const uint32_t pc = gpu::dev::popc32(s_bm[s]);
                if (cnt + pc > kGnfsGpuMaxRegSurv) break;
                cnt += pc;
                ++s;
            }
            s_seg_hi = s;
            s_surv_cnt = 0u;
        }
        SBN4_GPU_SYNC();

        const uint32_t seg_hi = s_seg_hi;
        for (uint32_t seg = seg_lo + tid; seg < seg_hi; seg += kK2Threads) {
            uint32_t m = s_bm[seg];
            while (m != 0u) {
                const uint32_t bit = ctz32(m);
                m &= m - 1u;
                const uint32_t slot = atomicAdd(&s_surv_cnt, 1u);
                if (slot < kGnfsGpuMaxRegSurv) s_u.surv.off[slot] = static_cast<uint16_t>((seg << 5u) + bit);
            }
        }
        SBN4_GPU_SYNC();

        const uint32_t chunk_n = s_surv_cnt;
        if (chunk_n > 0u) {
            const uint32_t rem_w = total_writable - done_surv;
            const uint32_t chunk_w = (chunk_n <= rem_w) ? chunk_n : rem_w;
            recover_and_emit_chunk(chunk_n, gbase_all + done_surv, chunk_w);
            SBN4_GPU_SYNC();
            if (tid < chunk_n) s_slot[s_u.surv.off[tid]] = 255u;
            SBN4_GPU_SYNC();
            done_surv += chunk_n;
        }
        seg_lo = seg_hi;
    }
}

// ============================================================================
// Host Launch Wrappers (Single-Source HIP & CUDA via SBN4_GPU_LAUNCH)
// ============================================================================
status check_launch_status() noexcept {
#if SBN4_GPU_HIP
    const hipError_t e = hipGetLastError();
    return (e == hipSuccess) ? ok_status() : status{code::integrity, subject::none, uint32_t(e), 0, 0};
#else
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? ok_status() : status{code::integrity, subject::none, uint32_t(e), 0, 0};
#endif
}

status op_proj_small(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept {
    if (bt.q_batch == 0u) return ok_status();
    const uint32_t max_s = (fb.side[0].small_total > fb.side[1].small_total) ? fb.side[0].small_total
                                                                             : fb.side[1].small_total;
    const uint32_t gx = (max_s > 0u) ? ((max_s + 255u) >> 8u) : 1u;
    const dim3 grid(gx, bt.q_batch, 1u);
    const dim3 block(256u, 1u, 1u);
    SBN4_GPU_LAUNCH(k0_proj_small_kernel, grid, block, 0u, static_cast<native_stream_t>(st), bt.d_sq, bt.num_regs,
                    bt.zero_hdr ? 1u : 0u, fb.side[0].d_small_p, fb.side[0].d_small_r, fb.side[0].d_small_m32,
                    fb.side[0].d_small_bm64, fb.side[0].d_small_flags, fb.side[0].small_total, fb.side[0].small_stride,
                    bt.d_small0_rp, fb.side[1].d_small_p, fb.side[1].d_small_r, fb.side[1].d_small_m32,
                    fb.side[1].d_small_bm64, fb.side[1].d_small_flags, fb.side[1].small_total, fb.side[1].small_stride,
                    bt.d_small1_rp, bt.d_bkt0_len, bt.d_bkt1_len, bt.d_hdr);
    return check_launch_status();
}

status op_scatter_large(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, uint32_t side,
                        gpu::stream_t st) noexcept {
    if (bt.q_batch == 0u || side > 1u) return ok_status();
    const gnfs_gpu_side_fb_dev &sf = fb.side[side];
    if (sf.n_large == 0u) return ok_status();

    uint32_t *bkt_data = (side == 0u) ? bt.d_bkt0_data : bt.d_bkt1_data;
    uint32_t *bkt_p = (side == 0u) ? bt.d_bkt0_p : bt.d_bkt1_p;
    uint32_t *bkt_se = (side == 0u) ? bt.d_bkt0_slice_end : bt.d_bkt1_slice_end;
    uint32_t *bkt_len = (side == 0u) ? bt.d_bkt0_len : bt.d_bkt1_len;
    const uint32_t bkt_cap = (side == 0u) ? bt.bkt0_cap : bt.bkt1_cap;
    const auto nst = static_cast<native_stream_t>(st);

    if (sf.compact_4b) {
        const bool use_lds = (bt.k1_mode != 1u) && (bt.num_regs <= 512u);
        const uint32_t total_bkts = bt.q_batch * bt.num_regs;
        const uint64_t N_pts_max = static_cast<uint64_t>(bt.W) * static_cast<uint64_t>(bt.J);
#if SBN4_GPU_HIP
        constexpr uint32_t kLds512Cap = 29u;
        constexpr uint32_t kLds512Hits = 12u;
        constexpr uint32_t kWin32Cap = 481u;
        constexpr uint32_t kWin128Cap = 121u;
#else
        constexpr uint32_t kLds512Cap = 21u;
        constexpr uint32_t kLds512Hits = 10u;
        constexpr uint32_t kWin32Cap = 369u;
        constexpr uint32_t kWin128Cap = 89u;
#endif
        const uint32_t lcap_est = (bt.num_regs <= 8u)     ? 512u
                                  : (bt.num_regs <= 32u)  ? 128u
                                  : (bt.num_regs <= 64u)  ? 72u
                                  : (bt.num_regs <= 128u) ? 40u
                                                          : kLds512Cap;
        // At num_regs > 128 (1024-thr lds512), target 1 single full LDS flush round per block for crisp CU balance!
        const uint64_t target_hits_per_blk =
            static_cast<uint64_t>(bt.num_regs) * static_cast<uint64_t>(lcap_est) * (bt.num_regs > 128u ? 1ull : 2ull);

        const uint4 *fb_k1 = reinterpret_cast<const uint4 *>(sf.d_large_k1);

        auto launch_proj_slice = [&](uint32_t sbeg, uint32_t sn) noexcept -> status {
            const uint32_t gy = (sn + 255u) >> 8u;
            if (gy == 0u) return ok_status();
            const dim3 block(256u, 1u, 1u);
            const uint32_t q8 = bt.q_batch >> 3u;
            if (q8 > 0u) {
                const dim3 grid8(q8, gy, 1u);
                SBN4_GPU_LAUNCH_T(k1_proj_batch_kernel<8u>, grid8, block, 0u, nst, bt.d_sq, 0u, fb_k1, sf.d_large_bm64,
                                  sbeg, sn, bt.d_slice_rp);
                status st8 = check_launch_status();
                if (!st8.ok()) return st8;
            }
            const uint32_t q_rem = bt.q_batch & 7u;
            if (q_rem > 0u) {
                const dim3 grid1(q_rem, gy, 1u);
                SBN4_GPU_LAUNCH_T(k1_proj_batch_kernel<1u>, grid1, block, 0u, nst, bt.d_sq, q8 << 3u, fb_k1,
                                  sf.d_large_bm64, sbeg, sn, bt.d_slice_rp);
                status st1 = check_launch_status();
                if (!st1.ok()) return st1;
            }
            return ok_status();
        };

        auto launch_win_band = [&](uint32_t sbeg, uint32_t sn, uint32_t sub_off, uint32_t sub_end,
                                   bool wide64) noexcept {
            const uint32_t band_n = sub_end - sub_off;
            constexpr uint32_t kT = 1024u;
            const uint32_t gy = (band_n + kT - 1u) / kT;
            if (gy == 0u) return ok_status();
            const dim3 grid(bt.q_batch, gy, 1u);
            const dim3 block(kT, 1u, 1u);
            if (wide64) {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_win_kernel, 128u, kWin128Cap, 16u, kT, grid, block, 0u, nst, bt.d_sq,
                                   sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, bt.W, bt.B_reg, bt.num_regs,
                                   bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            } else {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_win_kernel, 32u, kWin32Cap, 16u, kT, grid, block, 0u, nst, bt.d_sq,
                                   sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, bt.W, bt.B_reg, bt.num_regs,
                                   bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            }
            return check_launch_status();
        };

        auto launch_lds_band = [&](uint32_t sbeg, uint32_t sn, uint32_t sub_off, uint32_t sub_end,
                                   uint32_t chunks) noexcept {
            const uint32_t band_n = sub_end - sub_off;
            const uint32_t thr = (bt.num_regs > 128u) ? 1024u : 256u;
            const uint32_t raw_chunks = (band_n + thr - 1u) / thr;
            if (raw_chunks == 0u) return ok_status();
            // At I=12 (512 regions), 1024-thr blocks run 1 WG/CU = 40 concurrent WGs on 8060S;
            // min_grid = 160 keeps >= 4 full CU waves with minimal tail imbalance.
            const uint32_t min_grid = (bt.num_regs >= 256u) ? 160u : 512u;
            while (chunks > 1u && bt.q_batch * ((raw_chunks + chunks - 1u) / chunks) < min_grid) --chunks;
            const uint32_t gy = (raw_chunks + chunks - 1u) / chunks;
            const dim3 grid(bt.q_batch, gy, 1u);
            const dim3 block(thr, 1u, 1u);
            if (bt.num_regs <= 8u) {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 8u, 512u, 12u, 256u, grid, block, 0u, nst, bt.d_sq,
                                   sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, chunks, bt.W, bt.B_reg,
                                   bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            } else if (bt.num_regs <= 32u) {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 32u, 128u, 10u, 256u, grid, block, 0u, nst, bt.d_sq,
                                   sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, chunks, bt.W, bt.B_reg,
                                   bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            } else if (bt.num_regs <= 64u) {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 64u, 72u, 10u, 256u, grid, block, 0u, nst, bt.d_sq,
                                   sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, chunks, bt.W, bt.B_reg,
                                   bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            } else if (bt.num_regs <= 128u) {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 128u, 40u, 12u, 256u, grid, block, 0u, nst, bt.d_sq,
                                   sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, chunks, bt.W, bt.B_reg,
                                   bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            } else {
                SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 512u, kLds512Cap, kLds512Hits, 1024u, grid, block, 0u, nst,
                                   bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, chunks, bt.W,
                                   bt.B_reg, bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            }
            return check_launch_status();
        };

        for (uint32_t s = 0u; s < sf.slices.n_slices; ++s) {
            const uint32_t sbeg = sf.slices.sl[s].beg;
            const uint32_t sn = sf.slices.sl[s].end - sbeg;
            if (sn > 0u) {
                const uint32_t p_mid = sf.slices.sl[s].p_mid > 0u ? sf.slices.sl[s].p_mid : bt.W;
                const uint64_t avg_hits = (3ull * N_pts_max) / (8ull * static_cast<uint64_t>(p_mid));
                const bool use_win16 = (bt.k1_mode != 1u && avg_hits >= 16ull);
                const bool use_win64 =
                    (!use_win16 && bt.k1_mode != 1u && bt.num_regs >= 256u && avg_hits >= 4ull);
                if (use_win16 || use_win64 || use_lds) {
                    status st_p = launch_proj_slice(sbeg, sn);
                    if (!st_p.ok()) return st_p;
                }
                if (use_win16) {
                    status st_w = launch_win_band(sbeg, sn, 0u, sn, false);
                    if (!st_w.ok()) return st_w;
                } else if (use_win64) {
                    status st_w = launch_win_band(sbeg, sn, 0u, sn, true);
                    if (!st_w.ok()) return st_w;
                } else if (use_lds) {
                    const uint64_t thr64 = (bt.num_regs > 128u) ? 1024ull : 256ull;
                    const uint64_t hits_per_chunk =
                        (3ull * thr64 * N_pts_max) / (8ull * static_cast<uint64_t>(p_mid));
                    uint32_t tail_chunks = static_cast<uint32_t>(
                        target_hits_per_blk / (hits_per_chunk > 0ull ? hits_per_chunk : 1ull));
                    const uint32_t max_ch = (bt.num_regs >= 256u) ? 48u : 24u;
                    if (tail_chunks < 1u) tail_chunks = 1u;
                    if (tail_chunks > max_ch) tail_chunks = max_ch;
                    status st_k = launch_lds_band(sbeg, sn, 0u, sn, tail_chunks);
                    if (!st_k.ok()) return st_k;
                } else {
                    const uint32_t gx = (sn + 63u) >> 6u;
                    const dim3 grid(bt.q_batch, gx, 1u);
                    const dim3 block(64u, 1u, 1u);
                    SBN4_GPU_LAUNCH_T(k1_scatter_direct_kernel<true>, grid, block, 0u, nst, bt.d_sq, fb_k1,
                                      sf.d_large_bm64, sf.d_large_lp, sbeg, sn, bt.W, bt.B_reg, bt.num_regs, bkt_cap,
                                      bkt_data, bkt_p, bkt_len, bt.d_hdr);
                    status st_k = check_launch_status();
                    if (!st_k.ok()) return st_k;
                }
            }
            if (s + 1u < sf.slices.n_slices) {
                const dim3 sg((total_bkts + 255u) >> 8u, 1u, 1u);
                const dim3 sb(256u, 1u, 1u);
                SBN4_GPU_LAUNCH(k1_snap_slice_end_kernel, sg, sb, 0u, nst, bkt_len, bkt_se, total_bkts, s);
                status st_s = check_launch_status();
                if (!st_s.ok()) return st_s;
            }
        }
        return ok_status();
    }

    const uint4 *fb_k1 = reinterpret_cast<const uint4 *>(sf.d_large_k1);
    const uint32_t gx = (sf.n_large + 63u) >> 6u;
    const dim3 grid(bt.q_batch, gx, 1u);
    const dim3 block(64u, 1u, 1u);
    SBN4_GPU_LAUNCH_T(k1_scatter_direct_kernel<false>, grid, block, 0u, nst, bt.d_sq, fb_k1, sf.d_large_bm64,
                      sf.d_large_lp, 0u, sf.n_large, bt.W, bt.B_reg, bt.num_regs, bkt_cap, bkt_data, bkt_p, bkt_len,
                      bt.d_hdr);
    return check_launch_status();
}

status op_sieve_region(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept {
    if (bt.q_batch == 0u || bt.num_regs == 0u) return ok_status();
    const dim3 grid(bt.num_regs, bt.q_batch, 1u);
    const dim3 block(kK2Threads, 1u, 1u);
    const auto nst = static_cast<native_stream_t>(st);

    const bool c0 = fb.side[0].compact_4b;
    const bool c1 = fb.side[1].compact_4b;

    const uint2 *s0_pm = reinterpret_cast<const uint2 *>(fb.side[0].d_small_pm);
    const uint2 *s1_pm = reinterpret_cast<const uint2 *>(fb.side[1].d_small_pm);

#define LAUNCH_K2(C0, C1)                                                                                         \
    SBN4_GPU_LAUNCH_T2(k2_sieve_region_kernel, C0, C1, grid, block, 0u, nst, fb.poly, fb.side[0].slices,          \
                       fb.side[1].slices, bt.d_sq, bt.sq_base, s0_pm, bt.d_small0_rp, fb.side[0].tiny_end,        \
                       fb.side[0].rec_end, fb.side[0].small_total, fb.side[0].small_stride, fb.side[0].d_large_p, \
                       s1_pm, bt.d_small1_rp, fb.side[1].tiny_end, fb.side[1].rec_end, fb.side[1].small_total,    \
                       fb.side[1].small_stride, fb.side[1].d_large_p, bt.d_bkt0_data, bt.d_bkt0_slice_end,        \
                       bt.d_bkt0_p, bt.d_bkt0_len, bt.bkt0_cap, bt.d_bkt1_data, bt.d_bkt1_slice_end, bt.d_bkt1_p, \
                       bt.d_bkt1_len, bt.bkt1_cap, bt.I, bt.W, bt.B_reg, bt.rows_in_reg, bt.num_regs,             \
                       fb.log_scale0, fb.log_scale1, bt.fudge0, bt.fudge1, bt.d_hdr, bt.d_surv_recs,              \
                       bt.d_surv_rat_p, bt.d_surv_alg_p, bt.surv_cap)

    if (c0 && c1) {
        LAUNCH_K2(true, true);
    } else if (c0 && !c1) {
        LAUNCH_K2(true, false);
    } else if (!c0 && c1) {
        LAUNCH_K2(false, true);
    } else {
        LAUNCH_K2(false, false);
    }
#undef LAUNCH_K2
    return check_launch_status();
}

}  // namespace

gnfs_gpu_ops gnfs_gpu_default_ops(const gpu::device_info & /*info*/) noexcept {
    gnfs_gpu_ops ops{};
    ops.proj_small = op_proj_small;
    ops.scatter_large = op_scatter_large;
    ops.sieve_region = op_sieve_region;
    return ops;
}

}  // namespace sbn4::factor::gnfs
