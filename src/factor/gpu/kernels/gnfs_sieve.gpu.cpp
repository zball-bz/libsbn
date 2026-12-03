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
using gpu::dev::clz64;
using gpu::dev::ctz32;
using gpu::dev::ctz64;
using gpu::dev::umulhi32;
using gpu::dev::umulhi64;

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

// Fused exact quotient & remainder via hardware FP32 reciprocal (`v_rcp_f32` on HIP, `rcp.approx.f32` on CUDA, <= 1 ULP):
//   - fast_divrem_u32_fast: exact whenever a/b < 2^21 (e.g., a < 2^30 & b >= 512, or a < 2^28 & b >= 256).
//   - fast_divrem_u32_any:  exact for ALL 0 <= a < 2^30, 1 <= b < 2^30 (zero 32-bit software div!).
//     Relative error <= 5 * 2^{-24} => |a - q*b| <= 320 + b; cold 1-step residual triggers only when b <= 320.
SBN4_GPU_DEV uint32_t fast_divrem_u32_fast(uint32_t a, uint32_t b, uint32_t &rem) noexcept {
    uint32_t q = static_cast<uint32_t>(static_cast<float>(a) * gpu::prim::rcp_approx_f32(static_cast<float>(b)));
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

SBN4_GPU_DEV uint32_t fast_divrem_u32_any(uint32_t a, uint32_t b, uint32_t &rem) noexcept {
    const float inv_b = gpu::prim::rcp_approx_f32(static_cast<float>(b));
    uint32_t q = static_cast<uint32_t>(static_cast<float>(a) * inv_b);
    int32_t r = static_cast<int32_t>(a - q * b);
    if (static_cast<uint32_t>(r + static_cast<int32_t>(b)) >= 3u * b) {
        const int32_t dq = static_cast<int32_t>(static_cast<float>(r) * inv_b);
        q = static_cast<uint32_t>(static_cast<int32_t>(q) + dq);
        r -= dq * static_cast<int32_t>(b);
    }
    if (r < 0) {
        --q;
        r += static_cast<int32_t>(b);
    } else if (r >= static_cast<int32_t>(b)) {
        ++q;
        r -= static_cast<int32_t>(b);
    }
    rem = static_cast<uint32_t>(r);
    return q;
}

SBN4_GPU_DEV uint32_t fast_div_u32_any(uint32_t a, uint32_t b) noexcept {
    uint32_t rem;
    return fast_divrem_u32_any(a, b, rem);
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
    while (r1 > 1u) {
        uint32_t q = fast_divrem_u32_any(r0, r1, r0);
        t0 += q * t1;
        if (r0 <= 1u) return (r0 == 1u) ? (m - t0) : 0u;
        q = fast_divrem_u32_any(r1, r0, r1);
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

// Exact Franke-Kleinjung 2D lattice reduction using hardware FP32 reciprocal division
// (valid for all primes p < 2^30 with W >= 512, or p < 2^28 with W = 256; zero 32-bit software div!).
SBN4_GPU_DEV void plattice_reduce_u32_dev(uint32_t p, uint32_t rp, uint32_t W, uint32_t N_pts, uint32_t &out_a0,
                                          uint32_t &out_w_minus_a1, uint32_t &out_inc0, uint32_t &out_inc1,
                                          uint32_t &out_inc2) noexcept {
    uint32_t a0 = p, b0 = 0u;
    uint32_t a1 = rp, b1 = 1u;

    while (a1 >= W) {
        const uint32_t q0 = fast_divrem_u32_fast(a0, a1, a0);
        b0 += q0 * b1;
        if (a0 < W) break;
        const uint32_t q1 = fast_divrem_u32_fast(a1, a0, a1);
        b1 += q1 * b0;
    }
    if (a0 >= W) {
        const uint32_t k = fast_div_u32_any(a0 - W, a1) + 1u;
        a0 -= k * a1;
        b0 += k * b1;
    } else if (a1 >= W) {
        const uint32_t k = fast_div_u32_any(a1 - W, a0) + 1u;
        a1 -= k * a0;
        b1 += k * b0;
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
    const gnfs_gpu_sq_desc *__restrict__ d_sq, uint32_t num_regs, uint32_t zero_hdr, uint32_t zero_out_hdr,
    const uint32_t *__restrict__ s0_p, const uint32_t *__restrict__ s0_r, const uint32_t *__restrict__ s0_m32,
    const uint64_t *__restrict__ s0_bm64, const uint8_t *__restrict__ s0_flags, uint32_t s0_total, uint32_t s0_stride,
    uint16_t *__restrict__ d_small0_rp,
    const uint32_t *__restrict__ s1_p, const uint32_t *__restrict__ s1_r, const uint32_t *__restrict__ s1_m32,
    const uint64_t *__restrict__ s1_bm64, const uint8_t *__restrict__ s1_flags, uint32_t s1_total, uint32_t s1_stride,
    uint16_t *__restrict__ d_small1_rp,
    uint32_t *__restrict__ d_bkt0_len, uint32_t *__restrict__ d_bkt1_len, uint32_t *__restrict__ d_hdr,
    uint32_t *__restrict__ d_rat_pass_cnt, uint32_t *__restrict__ d_out_hdr) {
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
        if (sq_idx == 0u) {
            if (zero_hdr != 0u) {
                if (threadIdx.x < 4u) d_hdr[threadIdx.x] = 0u;
                if (d_rat_pass_cnt != nullptr && threadIdx.x == 0u) d_rat_pass_cnt[0] = 0u;
            }
            if (zero_out_hdr != 0u && d_out_hdr != nullptr && threadIdx.x < 8u) {
                d_out_hdr[threadIdx.x] = 0u;
            }
        }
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
// K1w: Sliding-Window Multi-Prime Monotone LDS-Radix Scatter (dense/medium slices, ANY num_regs!)
//   - CUDA sm_89: 512-thread CTAs run 2 CTAs/SM x 47 KB = 94 KB (kP=4 on win128 cuts global atomics 4x!)
//   - HIP gfx1151: 1024-thread WGs achieve 100% CU wave occupancy (32 Wave32s/CU) with 62-63 KB LDS
//   - Adaptive round_cap via SBN4_GPU_SYNC_COUNT eliminates straggler tail rounds & double barriers.
// ============================================================================
struct k1_win_p_state {
    uint32_t a0, wma1, inc0, inc1, inc2, k, hi_tag;
};

SBN4_GPU_DEV void k1_win_load_one_dev(
    uint32_t local_idx, uint32_t sub_end, uint32_t slice_beg, uint32_t W, uint32_t w_mask, uint32_t k_start,
    uint32_t N_pts, uint32_t reg_mask, uint32_t reg_shift, size_t sq_bkt_base, uint32_t bkt_cap,
    const uint32_t *__restrict__ rp_row, const uint32_t *__restrict__ large_p, uint32_t *__restrict__ bkt_data,
    uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr, k1_win_p_state &st) noexcept {
    st.k = N_pts;
    if (local_idx >= sub_end) return;
    const uint32_t packed = rp_row[local_idx];
    const uint32_t p = large_p[slice_beg + local_idx];
    if (packed == kGnfsGpuDisabledRp) return;
    const uint32_t dlp = packed >> 30u;
    const uint32_t rp = packed & 0x3fffffffu;
    if (rp >= p) return;
    st.hi_tag = (local_idx << kRelShift) | (dlp << kOffBits);
    if (rp == 0u) {
        const uint32_t k1 = W + k_start;
        if (k1 < N_pts) {
            const size_t b = sq_bkt_base + (k1 >> reg_shift);
            const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
            if (gp < bkt_cap)
                bkt_data[b * bkt_cap + gp] = st.hi_tag | (k1 & reg_mask);
            else
                atomicAdd(&d_hdr[1], 1u);
        }
    } else {
        plattice_reduce_u32_dev(p, rp, W, N_pts, st.a0, st.wma1, st.inc0, st.inc1, st.inc2);
        const uint32_t x = k_start & w_mask;
        const uint32_t k0 = k_start + ((x >= st.a0) ? st.inc0 : ((x < st.wma1) ? st.inc1 : st.inc2));
        st.k = (k0 < N_pts) ? k0 : N_pts;
    }
}

template <uint32_t kWinRegs, uint32_t kLCap>
SBN4_GPU_DEV void k1_win_emit_one_dev(
    k1_win_p_state &st, uint32_t reg_lo, uint32_t k_win_end, uint32_t &emitted, uint32_t round_cap, uint32_t N_pts,
    uint32_t w_mask, uint32_t w_shift, uint32_t reg_mask, uint32_t reg_shift, size_t sq_bkt_base, uint32_t bkt_cap,
    uint32_t s_bkt[][kLCap], uint32_t *__restrict__ s_cnt, uint32_t *__restrict__ bkt_data,
    uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) noexcept {
    uint32_t k = st.k;
    while (k < k_win_end && emitted < round_cap) {
        if (((k | (k >> w_shift)) & 1u) != 0u) {
            const uint32_t lr = (k >> reg_shift) - reg_lo;
            const uint32_t entry = st.hi_tag | (k & reg_mask);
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
        k += (x >= st.a0) ? st.inc0 : ((x < st.wma1) ? st.inc1 : st.inc2);
    }
    st.k = (k < N_pts) ? k : N_pts;
}

template <uint32_t kWinRegs, uint32_t kLCap, uint32_t kHitsPerRound, uint32_t kThr, uint32_t kP = 1u>
SBN4_GPU_GLOBAL
#if SBN4_GPU_CUDA
__launch_bounds__(kThr, 2)
#else
__launch_bounds__(kThr)
#endif
void k1_scatter_4b_win_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ large_p,
    const uint32_t *__restrict__ d_slice_rp, uint32_t slice_beg, uint32_t slice_n, uint32_t sub_off, uint32_t sub_end,
    uint32_t W, uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
    uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
    SBN4_GPU_SHARED uint32_t s_bkt[kWinRegs][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[kWinRegs];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kWarps = kThr >> 5u;
    constexpr uint32_t kActUnlim = kThr >> 3u;
    constexpr uint32_t kAct4x = kThr >> 1u;
    const uint32_t sq_idx = blockIdx.x;
    const uint32_t blk_base = sub_off + blockIdx.y * (kThr * kP) + tid;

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
    const uint32_t *__restrict__ rp_row = d_slice_rp + static_cast<size_t>(sq_idx) * slice_n;

    k1_win_p_state s0{}, s1{}, s2{}, s3{};
    k1_win_load_one_dev(blk_base, sub_end, slice_beg, W, w_mask, k_start, N_pts, reg_mask, reg_shift, sq_bkt_base,
                        bkt_cap, rp_row, large_p, bkt_data, bkt_len, d_hdr, s0);
    if constexpr (kP >= 2u)
        k1_win_load_one_dev(blk_base + kThr, sub_end, slice_beg, W, w_mask, k_start, N_pts, reg_mask, reg_shift,
                            sq_bkt_base, bkt_cap, rp_row, large_p, bkt_data, bkt_len, d_hdr, s1);
    if constexpr (kP >= 3u)
        k1_win_load_one_dev(blk_base + 2u * kThr, sub_end, slice_beg, W, w_mask, k_start, N_pts, reg_mask, reg_shift,
                            sq_bkt_base, bkt_cap, rp_row, large_p, bkt_data, bkt_len, d_hdr, s2);
    if constexpr (kP >= 4u)
        k1_win_load_one_dev(blk_base + 3u * kThr, sub_end, slice_beg, W, w_mask, k_start, N_pts, reg_mask, reg_shift,
                            sq_bkt_base, bkt_cap, rp_row, large_p, bkt_data, bkt_len, d_hdr, s3);

    for (uint32_t reg_lo = 0u; reg_lo < nr_eff; reg_lo += kWinRegs) {
        bool any_alive = (s0.k < N_pts);
        if constexpr (kP >= 2u) any_alive = any_alive || (s1.k < N_pts);
        if constexpr (kP >= 3u) any_alive = any_alive || (s2.k < N_pts);
        if constexpr (kP >= 4u) any_alive = any_alive || (s3.k < N_pts);
        if (!SBN4_GPU_SYNC_OR(any_alive)) break;
        const uint32_t win_n = (reg_lo + kWinRegs <= nr_eff) ? kWinRegs : (nr_eff - reg_lo);
        const uint32_t k_win_end = (reg_lo + win_n) << reg_shift;

        for (;;) {
            bool in_win = (s0.k < k_win_end);
            if constexpr (kP >= 2u) in_win = in_win || (s1.k < k_win_end);
            if constexpr (kP >= 3u) in_win = in_win || (s2.k < k_win_end);
            if constexpr (kP >= 4u) in_win = in_win || (s3.k < k_win_end);
            const uint32_t act = static_cast<uint32_t>(SBN4_GPU_SYNC_COUNT(in_win));
            if (act == 0u) break;
            const uint32_t round_cap =
                (act <= kActUnlim) ? 0xffffffffu : ((act <= kAct4x) ? (kHitsPerRound * 4u) : kHitsPerRound);
            uint32_t emitted = 0u;
            k1_win_emit_one_dev<kWinRegs, kLCap>(s0, reg_lo, k_win_end, emitted, round_cap, N_pts, w_mask, w_shift,
                                                 reg_mask, reg_shift, sq_bkt_base, bkt_cap, s_bkt, s_cnt, bkt_data,
                                                 bkt_len, d_hdr);
            if constexpr (kP >= 2u)
                k1_win_emit_one_dev<kWinRegs, kLCap>(s1, reg_lo, k_win_end, emitted, round_cap, N_pts, w_mask, w_shift,
                                                     reg_mask, reg_shift, sq_bkt_base, bkt_cap, s_bkt, s_cnt, bkt_data,
                                                     bkt_len, d_hdr);
            if constexpr (kP >= 3u)
                k1_win_emit_one_dev<kWinRegs, kLCap>(s2, reg_lo, k_win_end, emitted, round_cap, N_pts, w_mask, w_shift,
                                                     reg_mask, reg_shift, sq_bkt_base, bkt_cap, s_bkt, s_cnt, bkt_data,
                                                     bkt_len, d_hdr);
            if constexpr (kP >= 4u)
                k1_win_emit_one_dev<kWinRegs, kLCap>(s3, reg_lo, k_win_end, emitted, round_cap, N_pts, w_mask, w_shift,
                                                     reg_mask, reg_shift, sq_bkt_base, bkt_cap, s_bkt, s_cnt, bkt_data,
                                                     bkt_len, d_hdr);

            SBN4_GPU_SYNC();
            for (uint32_t r = warp; r < win_n; r += kWarps) {
                uint32_t c = 0u, gb = 0u;
                if (lane == 0u) {
                    c = s_cnt[r];
                    if (c > 0u) {
                        if (c > kLCap) c = kLCap;
                        gb = atomicAdd(&bkt_len[sq_bkt_base + reg_lo + r], c);
                        s_cnt[r] = 0u;
                    }
                }
                c = gpu::dev::shfl32(c, 0);
                if (c == 0u) continue;
                gb = gpu::dev::shfl32(gb, 0);
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + reg_lo + r) * bkt_cap;
                if (gb + c <= bkt_cap) {
                    for (uint32_t j = lane; j < c; j += 32u) dst[gb + j] = s_bkt[r][j];
                } else {
                    uint32_t ovf_loc = 0u;
                    for (uint32_t j = lane; j < c; j += 32u) {
                        const uint32_t pos = gb + j;
                        if (pos < bkt_cap)
                            dst[pos] = s_bkt[r][j];
                        else
                            ++ovf_loc;
                    }
                    if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
                }
            }
        }
    }
}

// ============================================================================
// K1a: Single-Array Packed 4-Byte Multi-Chunk LPT LDS-Radix Scatter (16 KB regions!)
//   At num_regs=512, 1024-thread blocks unlock 63.7 KB LDS on HIP (kLCap=29) and 100 KB SMEM on Ada (kLCap=47),
//   with pre-stepped load_my_next_prime & SBN4_GPU_SYNC_COUNT adaptive round_cap killing straggler tail rounds!
// ============================================================================
template <uint32_t kMaxRegs, uint32_t kLCap, uint32_t kHitsPerRound, uint32_t kThr>
SBN4_GPU_GLOBAL __launch_bounds__(kThr) void k1_scatter_4b_lds_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ large_p,
    const uint32_t *__restrict__ d_slice_rp, uint32_t slice_beg, uint32_t slice_n, uint32_t sub_off, uint32_t sub_end,
    uint32_t chunks_per_blk, uint32_t W, uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap,
    uint32_t *__restrict__ bkt_data, uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
#if SBN4_GPU_CUDA
    constexpr bool kDynSmem = (kMaxRegs * kLCap * sizeof(uint32_t) > 45056u);
#else
    constexpr bool kDynSmem = false;
#endif
    extern SBN4_GPU_SHARED uint32_t s_dyn[];
    SBN4_GPU_SHARED uint32_t s_bkt_static[kDynSmem ? 1u : (kMaxRegs * kLCap)];
    SBN4_GPU_SHARED uint32_t s_cnt[kMaxRegs];
    SBN4_GPU_SHARED uint32_t s_gbase[(kMaxRegs <= 8u) ? kMaxRegs : 1u];
    uint32_t *__restrict__ s_bkt = kDynSmem ? s_dyn : s_bkt_static;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kWarps = kThr >> 5u;
    constexpr uint32_t kAliveUnlim = kThr >> 3u;
    constexpr uint32_t kAlive4x = kThr >> 1u;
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
    uint32_t k = N_pts;
    uint32_t hi_tag = 0u;
    uint32_t my_ch = 0u;
    bool alive = false;

    auto emit_lds = [&](uint32_t kk) noexcept {
        const uint32_t reg = kk >> reg_shift;
        const uint32_t off = kk & reg_mask;
        const uint32_t entry = hi_tag | off;
        const uint32_t ls = atomicAdd(&s_cnt[reg], 1u);
        if (ls < kLCap) {
            s_bkt[reg * kLCap + ls] = entry;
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
                    const uint32_t x0 = k_start & w_mask;
                    k = k_start + ((x0 >= a0) ? inc0 : ((x0 < w_minus_a1) ? inc1 : inc2));
                    if (k < N_pts) alive = true;
                }
            }
        }
    };

    load_my_next_prime();
    for (;;) {
        const uint32_t alive_cnt = static_cast<uint32_t>(SBN4_GPU_SYNC_COUNT(alive));
        if (alive_cnt == 0u) break;
        const uint32_t round_cap =
            (alive_cnt <= kAliveUnlim) ? 0xffffffffu : ((alive_cnt <= kAlive4x) ? (kHitsPerRound * 4u) : kHitsPerRound);
        uint32_t emitted = 0u;
        while (alive && emitted < round_cap) {
            while (emitted < round_cap) {
                if (((k | (k >> w_shift)) & 1u) != 0u) {
                    emit_lds(k);
                    ++emitted;
                }
                const uint32_t x = k & w_mask;
                k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
                if (k >= N_pts) {
                    alive = false;
                    break;
                }
            }
            if (!alive) load_my_next_prime();
        }

        SBN4_GPU_SYNC();
        if constexpr (kMaxRegs <= 8u) {
            for (uint32_t r = tid; r < nr_eff; r += kThr) {
                uint32_t c = s_cnt[r];
                if (c > kLCap) c = kLCap;
                s_cnt[r] = c;
                s_gbase[r] = c ? atomicAdd(&bkt_len[sq_bkt_base + r], c) : 0u;
            }
            SBN4_GPU_SYNC();
            for (uint32_t r = 0u; r < nr_eff; ++r) {
                const uint32_t c = s_cnt[r];
                if (c == 0u) continue;
                const uint32_t gb = s_gbase[r];
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
                uint32_t ovf_loc = 0u;
                for (uint32_t j = tid; j < c; j += kThr) {
                    const uint32_t pos = gb + j;
                    if (pos < bkt_cap)
                        dst[pos] = s_bkt[r * kLCap + j];
                    else
                        ++ovf_loc;
                }
                if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
            }
            SBN4_GPU_SYNC();
            for (uint32_t r = tid; r < nr_eff; r += kThr) s_cnt[r] = 0u;
        } else if constexpr (kLCap <= 16u) {
            // Half-warp (16-lane) flush: 2 buckets/warp halves flush iterations & doubles atomicAdd parallelism!
            constexpr uint32_t kHalfWarps = kThr >> 4u;
            const uint32_t hw = tid >> 4u;
            const uint32_t hl = tid & 15u;
            const int src_lane = static_cast<int>(lane & 16u);
            for (uint32_t r_base = 0u; r_base < nr_eff; r_base += kHalfWarps) {
                const uint32_t r = r_base + hw;
                uint32_t c = 0u, gb = 0u;
                if (r < nr_eff && hl == 0u) {
                    c = s_cnt[r];
                    if (c > 0u) {
                        if (c > kLCap) c = kLCap;
                        gb = atomicAdd(&bkt_len[sq_bkt_base + r], c);
                        s_cnt[r] = 0u;
                    }
                }
                c = gpu::dev::shfl32(c, src_lane);
                gb = gpu::dev::shfl32(gb, src_lane);
                if (c == 0u) continue;
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
                if (gb + c <= bkt_cap) {
                    if (hl < c) dst[gb + hl] = s_bkt[r * kLCap + hl];
                } else if (hl < c) {
                    const uint32_t pos = gb + hl;
                    if (pos < bkt_cap)
                        dst[pos] = s_bkt[r * kLCap + hl];
                    else
                        atomicAdd(&d_hdr[1], 1u);
                }
            }
        } else {
            for (uint32_t r = warp; r < nr_eff; r += kWarps) {
                uint32_t c = 0u, gb = 0u;
                if (lane == 0u) {
                    c = s_cnt[r];
                    if (c > 0u) {
                        if (c > kLCap) c = kLCap;
                        gb = atomicAdd(&bkt_len[sq_bkt_base + r], c);
                        s_cnt[r] = 0u;
                    }
                }
                c = gpu::dev::shfl32(c, 0);
                if (c == 0u) continue;
                gb = gpu::dev::shfl32(gb, 0);
                uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
                if (gb + c <= bkt_cap) {
                    if constexpr (kLCap <= 32u) {
                        if (lane < c) dst[gb + lane] = s_bkt[r * kLCap + lane];
                    } else if constexpr (kLCap <= 64u) {
                        if (lane < c) dst[gb + lane] = s_bkt[r * kLCap + lane];
                        if (lane + 32u < c) dst[gb + lane + 32u] = s_bkt[r * kLCap + lane + 32u];
                    } else {
                        for (uint32_t j = lane; j < c; j += 32u) dst[gb + j] = s_bkt[r * kLCap + j];
                    }
                } else {
                    uint32_t ovf_loc = 0u;
                    for (uint32_t j = lane; j < c; j += 32u) {
                        const uint32_t pos = gb + j;
                        if (pos < bkt_cap)
                            dst[pos] = s_bkt[r * kLCap + j];
                        else
                            ++ovf_loc;
                    }
                    if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
                }
            }
        }
    }
}

// K1a-1pass: Single-barrier 100%-coalesced LDS-radix scatter for sparse/medium slices (hpb <= 0.80 * kLCap).
// Eliminates per-thread chunk divergence, 2x plattice code bloat, and straggler multi-round barriers/flushes
// while dropping registers to ~24 so Ada runs 100% occupancy (3 CTAs/SM @ 512T lds512, 2 CTAs/SM @ 768T lds2048).
template <uint32_t kMaxRegs, uint32_t kLCap, uint32_t kThr, uint32_t kMinBlocks = 1u>
SBN4_GPU_GLOBAL
#if SBN4_GPU_CUDA
__launch_bounds__(kThr, kMinBlocks)
#else
__launch_bounds__(kThr)
#endif
void k1_scatter_4b_lds_1pass_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ large_p,
    const uint32_t *__restrict__ d_slice_rp, uint32_t slice_beg, uint32_t slice_n, uint32_t sub_off, uint32_t sub_end,
    uint32_t chunks_per_blk, uint32_t W, uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap,
    uint32_t *__restrict__ bkt_data, uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
#if SBN4_GPU_CUDA
    constexpr bool kDynSmem = (kMaxRegs * kLCap * sizeof(uint32_t) > 45056u);
#else
    constexpr bool kDynSmem = false;
#endif
    extern SBN4_GPU_SHARED uint32_t s_dyn[];
    SBN4_GPU_SHARED uint32_t s_bkt_static[kDynSmem ? 1u : (kMaxRegs * kLCap)];
    SBN4_GPU_SHARED uint32_t s_cnt[kMaxRegs];
    uint32_t *__restrict__ s_bkt = kDynSmem ? s_dyn : s_bkt_static;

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

    for (uint32_t ch = 0u; ch < chunks_per_blk; ++ch) {
        const uint32_t local_idx = blk_base + ch * kThr + tid;
        if (local_idx >= sub_end) break;
        const uint32_t packed = my_rp_row[local_idx];
        if (packed == kGnfsGpuDisabledRp) continue;
        const uint32_t p = large_p[slice_beg + local_idx];
        const uint32_t dlp = packed >> 30u;
        const uint32_t rp = packed & 0x3fffffffu;
        if (rp >= p) continue;
        const uint32_t hi_tag = (local_idx << kRelShift) | (dlp << kOffBits);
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
            continue;
        }
        uint32_t a0 = 0u, w_minus_a1 = 0u, inc0 = 0u, inc1 = 0u, inc2 = 0u;
        plattice_reduce_u32_dev(p, rp, W, N_pts, a0, w_minus_a1, inc0, inc1, inc2);
        const uint32_t x0 = k_start & w_mask;
        uint32_t k = k_start + ((x0 >= a0) ? inc0 : ((x0 < w_minus_a1) ? inc1 : inc2));
        while (k < N_pts) {
            if (((k | (k >> w_shift)) & 1u) != 0u) {
                const uint32_t reg = k >> reg_shift;
                const uint32_t entry = hi_tag | (k & reg_mask);
                const uint32_t ls = atomicAdd(&s_cnt[reg], 1u);
                if (ls < kLCap) {
                    s_bkt[reg * kLCap + ls] = entry;
                } else {
                    const size_t b = sq_bkt_base + reg;
                    const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
                    if (gp < bkt_cap)
                        bkt_data[b * bkt_cap + gp] = entry;
                    else
                        atomicAdd(&d_hdr[1], 1u);
                }
            }
            const uint32_t x = k & w_mask;
            k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
        }
    }

    SBN4_GPU_SYNC();
    if constexpr (kLCap <= 8u) {
        // Quarter-warp (8-lane) flush: 4 buckets/warp for high-region lds2048 (kLCap = 5..8)!
        constexpr uint32_t kQWarps = kThr >> 3u;
        const uint32_t qw = tid >> 3u;
        const uint32_t ql = tid & 7u;
        const int src_lane = static_cast<int>(lane & 24u);
        for (uint32_t r_base = 0u; r_base < nr_eff; r_base += kQWarps) {
            const uint32_t r = r_base + qw;
            uint32_t c = 0u, gb = 0u;
            if (r < nr_eff && ql == 0u) {
                c = s_cnt[r];
                if (c > 0u) {
                    if (c > kLCap) c = kLCap;
                    gb = atomicAdd(&bkt_len[sq_bkt_base + r], c);
                }
            }
            c = gpu::dev::shfl32(c, src_lane);
            gb = gpu::dev::shfl32(gb, src_lane);
            if (c == 0u) continue;
            uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
            if (gb + c <= bkt_cap) {
                if (ql < c) dst[gb + ql] = s_bkt[r * kLCap + ql];
            } else if (ql < c) {
                const uint32_t pos = gb + ql;
                if (pos < bkt_cap)
                    dst[pos] = s_bkt[r * kLCap + ql];
                else
                    atomicAdd(&d_hdr[1], 1u);
            }
        }
    } else if constexpr (kLCap <= 16u) {
        // Half-warp (16-lane) flush: 2 buckets/warp for lds512 (kLCap = 15)!
        constexpr uint32_t kHalfWarps = kThr >> 4u;
        const uint32_t hw = tid >> 4u;
        const uint32_t hl = tid & 15u;
        const int src_lane = static_cast<int>(lane & 16u);
        for (uint32_t r_base = 0u; r_base < nr_eff; r_base += kHalfWarps) {
            const uint32_t r = r_base + hw;
            uint32_t c = 0u, gb = 0u;
            if (r < nr_eff && hl == 0u) {
                c = s_cnt[r];
                if (c > 0u) {
                    if (c > kLCap) c = kLCap;
                    gb = atomicAdd(&bkt_len[sq_bkt_base + r], c);
                }
            }
            c = gpu::dev::shfl32(c, src_lane);
            gb = gpu::dev::shfl32(gb, src_lane);
            if (c == 0u) continue;
            uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
            if (gb + c <= bkt_cap) {
                if (hl < c) dst[gb + hl] = s_bkt[r * kLCap + hl];
            } else if (hl < c) {
                const uint32_t pos = gb + hl;
                if (pos < bkt_cap)
                    dst[pos] = s_bkt[r * kLCap + hl];
                else
                    atomicAdd(&d_hdr[1], 1u);
            }
        }
    } else {
        for (uint32_t r = warp; r < nr_eff; r += kWarps) {
            uint32_t c = 0u, gb = 0u;
            if (lane == 0u) {
                c = s_cnt[r];
                if (c > 0u) {
                    if (c > kLCap) c = kLCap;
                    gb = atomicAdd(&bkt_len[sq_bkt_base + r], c);
                }
            }
            c = gpu::dev::shfl32(c, 0);
            if (c == 0u) continue;
            gb = gpu::dev::shfl32(gb, 0);
            uint32_t *__restrict__ dst = bkt_data + (sq_bkt_base + r) * bkt_cap;
            if (gb + c <= bkt_cap) {
                if constexpr (kLCap <= 32u) {
                    if (lane < c) dst[gb + lane] = s_bkt[r * kLCap + lane];
                } else {
                    if (lane < c) dst[gb + lane] = s_bkt[r * kLCap + lane];
                    if (lane + 32u < c) dst[gb + lane + 32u] = s_bkt[r * kLCap + lane + 32u];
                }
            } else {
                uint32_t ovf_loc = 0u;
                for (uint32_t j = lane; j < c; j += 32u) {
                    const uint32_t pos = gb + j;
                    if (pos < bkt_cap)
                        dst[pos] = s_bkt[r * kLCap + j];
                    else
                        ++ovf_loc;
                }
                if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
            }
        }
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
    uint32_t *__restrict__ s_acc, uint2 *__restrict__ s_tiny_pm, uint16_t *__restrict__ s_tiny_rp,
    const uint2 *__restrict__ small_pm, const uint16_t *__restrict__ small_rp_row, uint32_t tiny_end,
    uint32_t small_total, uint32_t I, uint32_t W, uint32_t B_reg, uint32_t j_beg, uint32_t rows_in_reg) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = W >> 1u;

    const uint32_t n_tiny = (tiny_end <= kGnfsGpuMaxTiny) ? tiny_end : kGnfsGpuMaxTiny;
#if SBN4_GPU_HIP
    if (tid < n_tiny) {
        s_tiny_pm[tid] = small_pm[tid];
        s_tiny_rp[tid] = small_rp_row[tid];
    }
    SBN4_GPU_SYNC();
#else
    bool my_proj_ge64 = false;
    if (tid < n_tiny) {
        uint2 pm = small_pm[tid];
        uint16_t rp16 = small_rp_row[tid];
        const uint32_t p = pm.x & 0xffffu;
        if (rp16 == kGnfsGpuDisabledSmallRp) {
            if (p >= 64u) {
                pm.x = p;  // lp = 0 -> branchless no-op in >= 64 fast loop
                rp16 = 0u;
            }
        } else if (p >= 64u && static_cast<uint32_t>(rp16) == p) {
            my_proj_ge64 = true;
        }
        s_tiny_pm[tid] = pm;
        s_tiny_rp[tid] = rp16;
    }
    const bool has_proj_ge64 = SBN4_GPU_SYNC_OR(my_proj_ge64);
#endif

    // Tier 0: Zero-atomic exclusive 64-byte slice per thread (universal for all I = 9..14 when B_reg == 16384)!
    //   - Pass 1 folds s_acc zeroing + {projective, p=2,3,4,5,8,16} into pure scalar registers
    //   - Staggered 16-word write (stagger = (tid >> 1) & 15) hits all 32 SMEM banks with ZERO bank conflicts
    //   - Pass 2a sieves 7 <= p < 64 non-atomically; Pass 2b sieves 64 <= p < tier0_cut via 4x-unrolled LDS.64.
    if (B_reg == kGnfsGpuRegBytes) {
        const uint32_t row_thr_shift = I - 6u;
        const uint32_t row_thr = 1u << row_thr_shift;
        const uint32_t r_my = tid >> row_thr_shift;
        const uint32_t sub = tid & (row_thr - 1u);
        const uint32_t j_my = j_beg + r_my;
        const uint32_t x_lo = sub << 6u;
        const uint32_t bias_my = half_w - x_lo;
        const uint32_t w_base = tid << 4u;

        uint32_t f0 = 0u, f1 = 0u, f2 = 0u, f3 = 0u;
        uint32_t m3_0 = 0u, m3_1 = 0u, m3_2 = 0u;
        uint32_t m5_0 = 0u, m5_1 = 0u, m5_2 = 0u, m5_3 = 0u, m5_4 = 0u;
        uint32_t t = 0u;
        for (; t < n_tiny; ++t) {
            const uint2 pm = s_tiny_pm[t];
            const uint32_t p = pm.x & 0xffffu;
            if (p > 16u || (((0x1013cu >> p) & 1u) == 0u)) break;
            const uint32_t rp = static_cast<uint32_t>(s_tiny_rp[t]);
            if (rp == kGnfsGpuDisabledSmallRp) continue;
            const uint32_t lp = pm.x >> 16u;
            if (rp == p) {
                if (fast_mod32_any(j_my, p, pm.y) == 0u) {
                    const uint32_t lp4 = lp * 0x01010101u;
                    f0 += lp4;
                    f1 += lp4;
                    f2 += lp4;
                    f3 += lp4;
                }
            } else if (p == 2u) {
                const uint32_t x0 = (j_my * rp + half_w) & 1u;
                const uint32_t lp2 = (x0 == 0u) ? (lp | (lp << 16u)) : ((lp << 8u) | (lp << 24u));
                f0 += lp2;
                f1 += lp2;
                f2 += lp2;
                f3 += lp2;
            } else if (p == 4u) {
                const uint32_t x0 = (j_my * rp + half_w) & 3u;
                const uint32_t lp1 = lp << (x0 << 3u);
                f0 += lp1;
                f1 += lp1;
                f2 += lp1;
                f3 += lp1;
            } else if (p == 8u) {
                const uint32_t x0 = (j_my * rp + half_w) & 7u;
                const uint32_t lp1 = lp << ((x0 & 3u) << 3u);
                if ((x0 & 4u) == 0u) {
                    f0 += lp1;
                    f2 += lp1;
                } else {
                    f1 += lp1;
                    f3 += lp1;
                }
            } else if (p == 16u) {
                const uint32_t x0 = (j_my * rp + half_w) & 15u;
                const uint32_t lp1 = lp << ((x0 & 3u) << 3u);
                const uint32_t w = x0 >> 2u;
                if (w == 0u)
                    f0 += lp1;
                else if (w == 1u)
                    f1 += lp1;
                else if (w == 2u)
                    f2 += lp1;
                else
                    f3 += lp1;
            } else if (p == 3u) {
                const uint32_t dx = fast_mod32_any(j_my * rp + (3u << I) + bias_my, 3u, pm.y);
                if (dx == 0u) {
                    m3_0 += lp | (lp << 24u);
                    m3_1 += lp << 16u;
                    m3_2 += lp << 8u;
                } else if (dx == 1u) {
                    m3_0 += lp << 8u;
                    m3_1 += lp | (lp << 24u);
                    m3_2 += lp << 16u;
                } else {
                    m3_0 += lp << 16u;
                    m3_1 += lp << 8u;
                    m3_2 += lp | (lp << 24u);
                }
            } else {
                const uint32_t dx = fast_mod32_any(j_my * rp + (5u << I) + bias_my, 5u, pm.y);
                const uint32_t b0 = dx;
                const uint32_t b1 = (b0 == 4u) ? 0u : (b0 + 1u);
                const uint32_t b2 = (b1 == 4u) ? 0u : (b1 + 1u);
                const uint32_t b3 = (b2 == 4u) ? 0u : (b2 + 1u);
                const uint32_t b4 = (b3 == 4u) ? 0u : (b3 + 1u);
                if (b0 < 4u) m5_0 += lp << (b0 << 3u);
                if (b1 < 4u) m5_1 += lp << (b1 << 3u);
                if (b2 < 4u) m5_2 += lp << (b2 << 3u);
                if (b3 < 4u) m5_3 += lp << (b3 << 3u);
                if (b4 < 4u) m5_4 += lp << (b4 << 3u);
            }
        }

        const uint32_t stagger = (tid >> 1u) & 15u;
        uint32_t kw = stagger;
        uint32_t r3 = stagger % 3u;
        uint32_t r5 = stagger % 5u;
#pragma unroll
        for (uint32_t step = 0u; step < 16u; ++step) {
            const uint32_t fv = (kw & 2u) ? ((kw & 1u) ? f3 : f2) : ((kw & 1u) ? f1 : f0);
            const uint32_t mv3 = (r3 == 0u) ? m3_0 : ((r3 == 1u) ? m3_1 : m3_2);
            const uint32_t mv5 =
                (r5 == 0u) ? m5_0 : ((r5 == 1u) ? m5_1 : ((r5 == 2u) ? m5_2 : ((r5 == 3u) ? m5_3 : m5_4)));
            s_acc[w_base + kw] = fv + mv3 + mv5;
            kw = (kw + 1u) & 15u;
            r3 = (kw == 0u) ? 0u : ((r3 == 2u) ? 0u : (r3 + 1u));
            r5 = (kw == 0u) ? 0u : ((r5 == 4u) ? 0u : (r5 + 1u));
        }

#if SBN4_GPU_HIP
        // On RDNA 3.5, fire-and-forget ds_add_u32 has zero load-use stall (unlike ds_load_u8/ds_store_u8 RMW),
        // while Pass 1 already folded s_acc zeroing + {proj, p=2,3,4,5,8,16} into pure registers!
        SBN4_GPU_SYNC();
        const uint32_t row_base_my = r_my << I;
        const uint32_t w_base_my = row_base_my >> 2u;
        const uint32_t row_w = W >> 2u;
        for (; t < n_tiny; ++t) {
            const uint2 pm = s_tiny_pm[t];
            const uint32_t rp = static_cast<uint32_t>(s_tiny_rp[t]);
            const uint32_t p = pm.x & 0xffffu;
            const uint32_t lp = pm.x >> 16u;
            if (rp == kGnfsGpuDisabledSmallRp || lp == 0u) continue;
            if (rp == p) {
                if (fast_mod32_any(j_my, p, pm.y) == 0u) {
                    const uint32_t lp4 = lp * 0x01010101u;
                    for (uint32_t w = sub; w < row_w; w += row_thr) {
                        gpu::prim::lds_add_u32_noret(&s_acc[w_base_my + w], lp4);
                    }
                }
            } else {
                const uint32_t x0 = fast_mod32_any(j_my * rp + half_w, p, pm.y);
                const uint32_t step = p << row_thr_shift;
                for (uint32_t x = x0 + sub * p; x < W; x += step) {
                    const uint32_t off = row_base_my + x;
                    gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                }
            }
        }
#else
        uint8_t *__restrict__ s_u8 = reinterpret_cast<uint8_t *>(s_acc) + (tid << 6u);
        for (; t < n_tiny; ++t) {
            const uint2 pm = s_tiny_pm[t];
            const uint32_t p = pm.x & 0xffffu;
            if (p >= 64u) break;
            const uint32_t rp = static_cast<uint32_t>(s_tiny_rp[t]);
            if (rp == kGnfsGpuDisabledSmallRp) continue;
            const uint32_t m32 = pm.y;
            const uint32_t lp = pm.x >> 16u;
            if (rp == p) {
                if (fast_mod32_any(j_my, p, m32) == 0u) {
                    const uint32_t lp4 = lp * 0x01010101u;
#pragma unroll
                    for (uint32_t step = 0u; step < 16u; ++step) {
                        s_acc[w_base + ((stagger + step) & 15u)] += lp4;
                    }
                }
            } else if (p == 32u) {
                const uint32_t dx = (j_my * rp + half_w) & 31u;
                const uint8_t v0 = s_u8[dx];
                const uint8_t v1 = s_u8[dx + 32u];
                s_u8[dx] = static_cast<uint8_t>(v0 + lp);
                s_u8[dx + 32u] = static_cast<uint8_t>(v1 + lp);
            } else if (p > 32u) {
                const uint32_t dx = fast_mod32_any(j_my * rp + (p << I) + bias_my, p, m32);
                const uint32_t dx2 = dx + p;
                const uint8_t v0 = s_u8[dx];
                if (dx2 < 64u) {
                    const uint8_t v1 = s_u8[dx2];
                    s_u8[dx] = static_cast<uint8_t>(v0 + lp);
                    s_u8[dx2] = static_cast<uint8_t>(v1 + lp);
                } else {
                    s_u8[dx] = static_cast<uint8_t>(v0 + lp);
                }
            } else {
                const uint32_t dx = fast_mod32_any(j_my * rp + (p << I) + bias_my, p, m32);
                for (uint32_t pos = dx; pos < 64u; pos += p) {
                    s_u8[pos] = static_cast<uint8_t>(s_u8[pos] + lp);
                }
            }
        }
        if (!has_proj_ge64) {
            for (; t + 3u < n_tiny; t += 4u) {
                const uint2 pm0 = s_tiny_pm[t];
                const uint32_t rp0 = static_cast<uint32_t>(s_tiny_rp[t]);
                const uint2 pm1 = s_tiny_pm[t + 1u];
                const uint32_t rp1 = static_cast<uint32_t>(s_tiny_rp[t + 1u]);
                const uint2 pm2 = s_tiny_pm[t + 2u];
                const uint32_t rp2 = static_cast<uint32_t>(s_tiny_rp[t + 2u]);
                const uint2 pm3 = s_tiny_pm[t + 3u];
                const uint32_t rp3 = static_cast<uint32_t>(s_tiny_rp[t + 3u]);
                const uint32_t p0 = pm0.x & 0xffffu, lp0 = pm0.x >> 16u;
                const uint32_t p1 = pm1.x & 0xffffu, lp1 = pm1.x >> 16u;
                const uint32_t p2 = pm2.x & 0xffffu, lp2 = pm2.x >> 16u;
                const uint32_t p3 = pm3.x & 0xffffu, lp3 = pm3.x >> 16u;
                const uint32_t dx0 = fast_mod32_any(j_my * rp0 + (p0 << I) + bias_my, p0, pm0.y);
                const uint32_t dx1 = fast_mod32_any(j_my * rp1 + (p1 << I) + bias_my, p1, pm1.y);
                const uint32_t dx2 = fast_mod32_any(j_my * rp2 + (p2 << I) + bias_my, p2, pm2.y);
                const uint32_t dx3 = fast_mod32_any(j_my * rp3 + (p3 << I) + bias_my, p3, pm3.y);
                if (dx0 < 64u) s_u8[dx0] = static_cast<uint8_t>(s_u8[dx0] + lp0);
                if (dx1 < 64u) s_u8[dx1] = static_cast<uint8_t>(s_u8[dx1] + lp1);
                if (dx2 < 64u) s_u8[dx2] = static_cast<uint8_t>(s_u8[dx2] + lp2);
                if (dx3 < 64u) s_u8[dx3] = static_cast<uint8_t>(s_u8[dx3] + lp3);
            }
            for (; t < n_tiny; ++t) {
                const uint2 pm = s_tiny_pm[t];
                const uint32_t rp = static_cast<uint32_t>(s_tiny_rp[t]);
                const uint32_t p = pm.x & 0xffffu, lp = pm.x >> 16u;
                const uint32_t dx = fast_mod32_any(j_my * rp + (p << I) + bias_my, p, pm.y);
                if (dx < 64u) s_u8[dx] = static_cast<uint8_t>(s_u8[dx] + lp);
            }
        } else {
            for (; t < n_tiny; ++t) {
                const uint2 pm = s_tiny_pm[t];
                const uint32_t rp = static_cast<uint32_t>(s_tiny_rp[t]);
                const uint32_t p = pm.x & 0xffffu, lp = pm.x >> 16u;
                if (rp == p) {
                    if (fast_mod32_any(j_my, p, pm.y) == 0u) {
                        const uint32_t lp4 = lp * 0x01010101u;
#pragma unroll
                        for (uint32_t step = 0u; step < 16u; ++step) {
                            s_acc[w_base + ((stagger + step) & 15u)] += lp4;
                        }
                    }
                } else {
                    const uint32_t dx = fast_mod32_any(j_my * rp + (p << I) + bias_my, p, pm.y);
                    if (dx < 64u) s_u8[dx] = static_cast<uint8_t>(s_u8[dx] + lp);
                }
            }
        }
#endif
    } else {
        const uint32_t acc_words = B_reg >> 2u;
        for (uint32_t w = tid; w < acc_words; w += kK2Threads) s_acc[w] = 0u;
        SBN4_GPU_SYNC();
        const uint32_t row_thr = kK2Threads / rows_in_reg;
        const uint32_t row_thr_shift = ctz32(row_thr);
        const uint32_t r_my = tid >> row_thr_shift;
        const uint32_t sub = tid & (row_thr - 1u);
        const uint32_t j_my = j_beg + r_my;
        const uint32_t row_base_my = r_my << I;
        const uint32_t w_base_my = row_base_my >> 2u;
        const uint32_t row_w = W >> 2u;
        for (uint32_t t = 0u; t < n_tiny; ++t) {
            const uint32_t rp = static_cast<uint32_t>(s_tiny_rp[t]);
            const uint2 pm = s_tiny_pm[t];
            const uint32_t p = pm.x & 0xffffu;
            const uint32_t lp = pm.x >> 16u;
            if (rp == kGnfsGpuDisabledSmallRp || lp == 0u) continue;
            if (rp == p) {
                if (fast_mod32_any(j_my, p, pm.y) == 0u) {
                    const uint32_t lp4 = lp * 0x01010101u;
                    for (uint32_t w = sub; w < row_w; w += row_thr) {
                        gpu::prim::lds_add_u32_noret(&s_acc[w_base_my + w], lp4);
                    }
                }
            } else {
                const uint32_t x0 = fast_mod32_any(j_my * rp + half_w, p, pm.y);
                const uint32_t step = p << row_thr_shift;
                for (uint32_t x = x0 + sub * p; x < W; x += step) {
                    const uint32_t off = row_base_my + x;
                    gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                }
            }
        }
    }
    SBN4_GPU_SYNC();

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
                if (tid < n4) {
                    uint4 cur = bkt4[tid];
                    for (uint32_t kn = tid + kK2Threads; kn < n4; kn += kK2Threads) {
                        const uint4 nxt = bkt4[kn];
                        add_e(cur.x, base_lp);
                        add_e(cur.y, base_lp);
                        add_e(cur.z, base_lp);
                        add_e(cur.w, base_lp);
                        cur = nxt;
                    }
                    add_e(cur.x, base_lp);
                    add_e(cur.y, base_lp);
                    add_e(cur.z, base_lp);
                    add_e(cur.w, base_lp);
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
                if (tid < n4) {
                    uint4 cur = bkt4[tid];
                    for (uint32_t kn = tid + kK2Threads; kn < n4; kn += kK2Threads) {
                        const uint4 nxt = bkt4[kn];
                        check_e(cur.x, slice_p);
                        check_e(cur.y, slice_p);
                        check_e(cur.z, slice_p);
                        check_e(cur.w, slice_p);
                        cur = nxt;
                    }
                    check_e(cur.x, slice_p);
                    check_e(cur.y, slice_p);
                    check_e(cur.z, slice_p);
                    check_e(cur.w, slice_p);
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
        } else if (rows_in_reg <= 2u) {
            uint32_t x0 = fast_mod32_any(j_beg * rp + half_w, p, m32);
            uint32_t x1 = x0 + rp;
            if (x1 >= p) x1 -= p;
            for (uint32_t s = 0u; s < writable; ++s) {
                const uint32_t off = static_cast<uint32_t>(s_surv_off[s]);
                const uint32_t rhs = ((off >> I) == 0u) ? x0 : x1;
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
// K2: 16 KB LDS 3-way-reused region sieve (~21.3 KB LDS -> 3 WGs/CU on RDNA3.5, 4 CTAs/SM on Ada!)
// Pure FP32 skew-prescaled thresholds + Zero-LUT sliced uint4 drain + Hot-L2 Phase 3 recovery!
// ============================================================================
template <bool kCompact0, bool kCompact1>
SBN4_GPU_GLOBAL
#if SBN4_GPU_CUDA
__launch_bounds__(kK2Threads, 4)
#else
__launch_bounds__(kK2Threads)
#endif
void k2_sieve_region_kernel(
    gnfs_gpu_poly_desc P, gnfs_gpu_slice_table st0, gnfs_gpu_slice_table st1,
    const gnfs_gpu_sq_desc *__restrict__ d_sq, uint32_t sq_base,
    const uint2 *__restrict__ s0_pm, const uint16_t *__restrict__ s0_rp, uint32_t s0_rec_beg, uint32_t s0_tiny,
    uint32_t s0_rec, uint32_t s0_total, uint32_t s0_stride, const uint32_t *__restrict__ l0_p,
    const uint2 *__restrict__ s1_pm, const uint16_t *__restrict__ s1_rp, uint32_t s1_rec_beg, uint32_t s1_tiny,
    uint32_t s1_rec, uint32_t s1_total, uint32_t s1_stride, const uint32_t *__restrict__ l1_p,
    const uint32_t *__restrict__ bkt0_data, const uint32_t *__restrict__ bkt0_slice_end,
    const uint32_t *__restrict__ bkt0_p, const uint32_t *__restrict__ bkt0_len, uint32_t bkt0_cap,
    const uint32_t *__restrict__ bkt1_data, const uint32_t *__restrict__ bkt1_slice_end,
    const uint32_t *__restrict__ bkt1_p, const uint32_t *__restrict__ bkt1_len, uint32_t bkt1_cap,
    uint32_t I, uint32_t W, uint32_t B_reg, uint32_t rows_in_reg, uint32_t num_regs,
    float log_scale0, float log_scale1, float fudge0, float fudge1,
    uint32_t *__restrict__ d_hdr, gnfs_gpu_surv_rec *__restrict__ d_surv_recs, uint32_t *__restrict__ d_surv_rat_p,
    uint32_t *__restrict__ d_surv_alg_p, uint32_t surv_cap) {
    SBN4_GPU_SHARED alignas(16) uint32_t s_acc[4096];
    SBN4_GPU_SHARED uint32_t s_bm[512];
    SBN4_GPU_SHARED uint8_t s_thresh[512];
    // Phase 1/2 (tiny primes) and Phase 2-end/3 (survivors) have disjoint lifetimes -> union saves 1.5 KB
    // bringing total LDS to ~21.2 KB (<= 21.8 KB) -> 3 concurrent WGs/CU on RDNA 3.5 & 4 CTAs/SM on Ada!
    SBN4_GPU_SHARED union {
        struct {
            uint2 pm[kGnfsGpuMaxTiny];
            uint16_t rp[kGnfsGpuMaxTiny];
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
    sieve_tier0_and_tier1_dev(s_acc, s_u.tiny.pm, s_u.tiny.rp, s0_pm, s0_rp_row, s0_tiny, s0_total, I, W, B_reg, j_beg,
                              rows_in_reg);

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
    sieve_tier0_and_tier1_dev(s_acc, s_u.tiny.pm, s_u.tiny.rp, s1_pm, s1_rp_row, s1_tiny, s1_total, I, W, B_reg, j_beg,
                              rows_in_reg);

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
                                            b1_se, bkt1_p_base, len1, bkt1_cap, st1, l1_p, s1_pm, s1_rp_row, s1_rec_beg,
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
                                            b0_se, bkt0_p_base, len0, bkt0_cap, st0, l0_p, s0_pm, s0_rp_row, s0_rec_beg,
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
// K3a & K3b: 100% Register-Resident Exact Rational (4-limb) + Algebraic (6-limb) Pre-Filter
//   - Zero local arrays -> 0 LDL/STL spills on sm_89 & 0 VGPR spills on gfx1151!
//   - Exact Hensel stripping + Hurchalla-REDC 64-bit SPRP-2 rejects ~98.5% non-smooth survivors on GPU
//   - Packs ONLY passing ~1.5% survivors into variable-length compact output (~350-500x less PCIe D2H!)
//   - Overflow-safe: if any intermediate exceeds 256b (K3a) or 384b (K3b), conservatively passes to CPU sbig!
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

SBN4_GPU_DEV uint64_t gpu_mont_mul64(uint64_t a, uint64_t b, uint64_t n, uint64_t ninv) noexcept {
    const uint64_t lo = a * b;
    const uint64_t hi = umulhi64(a, b);
    const uint64_t m = lo * ninv;
    const uint64_t m_hi = umulhi64(m, n);
    return (hi >= m_hi) ? (hi - m_hi) : (hi - m_hi + n);
}

SBN4_GPU_DEV uint64_t gpu_r_mod_n64(uint64_t n) noexcept {
    const uint32_t lz = clz64(n);
    uint64_t r = 0ull - (n << lz);
    for (uint32_t k = lz; k-- > 0u;) {
        const uint64_t s = n << k;
        if (r >= s) r -= s;
    }
    return r;
}

SBN4_GPU_DEV bool gpu_is_sprp2_u64(uint64_t n) noexcept {
    if (n < 3ull || (n & 1ull) == 0ull) return n == 2ull;
    const uint64_t ninv = gpu_binvert64(n);
    const uint64_t one = gpu_r_mod_n64(n);
    const uint64_t neg_one = n - one;
    uint64_t d = n - 1ull;
    const uint32_t s = ctz64(d);
    d >>= s;
    const uint32_t top_bit = 63u - clz64(d);
    uint64_t x = (one >= neg_one) ? (one - neg_one) : (one + one);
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

// Division-free binary Stein GCD for positive 64-bit integers.
SBN4_GPU_DEV uint64_t gcd64_stein_dev(uint64_t u, uint64_t v) noexcept {
    if (u == 0ull) return v;
    if (v == 0ull) return u;
    const uint32_t shift = ctz64(u | v);
    u >>= ctz64(u);
    do {
        v >>= ctz64(v);
        if (u > v) {
            const uint64_t t = u;
            u = v;
            v = t;
        }
        v -= u;
    } while (v != 0ull);
    return u << shift;
}

SBN4_GPU_HOST_DEV constexpr uint32_t ce_binvert32(uint32_t a) noexcept {
    uint32_t x = a;
    x *= 2u - a * x;
    x *= 2u - a * x;
    x *= 2u - a * x;
    x *= 2u - a * x;
    return x;
}

// --- 4-limb (256-bit) pure-scalar unsigned integer for K3a rational norm G(a, b) ---
struct u256 {
    uint64_t w0, w1, w2, w3;
};

SBN4_GPU_DEV bool u256_is_zero(const u256 &x) noexcept { return (x.w0 | x.w1 | x.w2 | x.w3) == 0ull; }
SBN4_GPU_DEV bool u256_is_one(const u256 &x) noexcept { return x.w0 == 1ull && (x.w1 | x.w2 | x.w3) == 0ull; }

SBN4_GPU_DEV uint32_t u256_bitlen(const u256 &x) noexcept {
    if (x.w3) return 256u - clz64(x.w3);
    if (x.w2) return 192u - clz64(x.w2);
    if (x.w1) return 128u - clz64(x.w1);
    if (x.w0) return 64u - clz64(x.w0);
    return 0u;
}

SBN4_GPU_DEV int u256_cmp(const u256 &a, const u256 &b) noexcept {
    if (a.w3 != b.w3) return (a.w3 < b.w3) ? -1 : 1;
    if (a.w2 != b.w2) return (a.w2 < b.w2) ? -1 : 1;
    if (a.w1 != b.w1) return (a.w1 < b.w1) ? -1 : 1;
    if (a.w0 != b.w0) return (a.w0 < b.w0) ? -1 : 1;
    return 0;
}

SBN4_GPU_DEV u256 u256_add(const u256 &a, const u256 &b, bool &ovf) noexcept {
    u256 r{};
    uint64_t c = 0ull, s1, c1, s2;
    s1 = a.w0 + b.w0; c = (s1 < a.w0) ? 1ull : 0ull; r.w0 = s1;
    s1 = a.w1 + b.w1; c1 = (s1 < a.w1) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w1 = s2;
    s1 = a.w2 + b.w2; c1 = (s1 < a.w2) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w2 = s2;
    s1 = a.w3 + b.w3; c1 = (s1 < a.w3) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w3 = s2;
    if (c != 0ull) ovf = true;
    return r;
}

SBN4_GPU_DEV u256 u256_sub(const u256 &a, const u256 &b) noexcept {
    u256 r{};
    uint64_t br = 0ull, d1, b1, d2;
    d1 = a.w0 - b.w0; br = (a.w0 < b.w0) ? 1ull : 0ull; r.w0 = d1;
    d1 = a.w1 - b.w1; b1 = (a.w1 < b.w1) ? 1ull : 0ull; d2 = d1 - br; br = b1 | ((d1 < br) ? 1ull : 0ull); r.w1 = d2;
    d1 = a.w2 - b.w2; b1 = (a.w2 < b.w2) ? 1ull : 0ull; d2 = d1 - br; br = b1 | ((d1 < br) ? 1ull : 0ull); r.w2 = d2;
    d1 = a.w3 - b.w3; r.w3 = d1 - br;
    return r;
}

SBN4_GPU_DEV u256 u256_mul_u64(const u256 &a, uint64_t b, bool &ovf) noexcept {
    u256 r{};
    uint64_t c = 0ull, lo, hi, s;
    lo = a.w0 * b; hi = umulhi64(a.w0, b); r.w0 = lo; c = hi;
    lo = a.w1 * b; hi = umulhi64(a.w1, b); s = lo + c; r.w1 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    lo = a.w2 * b; hi = umulhi64(a.w2, b); s = lo + c; r.w2 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    lo = a.w3 * b; hi = umulhi64(a.w3, b); s = lo + c; r.w3 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    if (c != 0ull) ovf = true;
    return r;
}

SBN4_GPU_DEV void u256_strip_2(u256 &x) noexcept {
    if (u256_is_zero(x)) return;
    while (x.w0 == 0ull) {
        x.w0 = x.w1; x.w1 = x.w2; x.w2 = x.w3; x.w3 = 0ull;
    }
    const uint32_t tz = ctz64(x.w0);
    if (tz > 0u) {
        const uint32_t sh = 64u - tz;
        x.w0 = (x.w0 >> tz) | (x.w1 << sh);
        x.w1 = (x.w1 >> tz) | (x.w2 << sh);
        x.w2 = (x.w2 >> tz) | (x.w3 << sh);
        x.w3 >>= tz;
    }
}

SBN4_GPU_DEV uint32_t u256_strip_odd(u256 &x, uint64_t p) noexcept {
    if (u256_is_zero(x)) return 0u;
    const uint64_t inv = gpu_binvert64(p);
    uint32_t ex = 0u;
    for (;;) {
        if ((x.w1 | x.w2 | x.w3) == 0ull) {
            const uint64_t q0 = x.w0 * inv;
            if (umulhi64(q0, p) != 0ull) break;
            x.w0 = q0;
            ++ex;
            continue;
        }
        uint64_t b, d, b1;
        const uint64_t q0 = x.w0 * inv; b = umulhi64(q0, p);
        d = x.w1 - b; b1 = (x.w1 < b) ? 1ull : 0ull; const uint64_t q1 = d * inv; b = umulhi64(q1, p) + b1;
        d = x.w2 - b; b1 = (x.w2 < b) ? 1ull : 0ull; const uint64_t q2 = d * inv; b = umulhi64(q2, p) + b1;
        d = x.w3 - b; b1 = (x.w3 < b) ? 1ull : 0ull; const uint64_t q3 = d * inv; b = umulhi64(q3, p) + b1;
        if (b != 0ull) break;
        x.w0 = q0; x.w1 = q1; x.w2 = q2; x.w3 = q3;
        ++ex;
    }
    return ex;
}

template <uint32_t kMod>
SBN4_GPU_DEV uint32_t u256_mod_const(const u256 &x) noexcept {
    constexpr uint64_t kBm = UINT64_MAX / static_cast<uint64_t>(kMod);
    uint64_t rem = 0ull;
    auto step = [&](uint64_t w) noexcept {
        rem = barrett_red64((rem << 32u) | (w >> 32u), kMod, kBm);
        rem = barrett_red64((rem << 32u) | (w & 0xffffffffull), kMod, kBm);
    };
    if (x.w3) step(x.w3);
    if (rem | x.w2) step(x.w2);
    if (rem | x.w1) step(x.w1);
    step(x.w0);
    return static_cast<uint32_t>(rem);
}

template <uint32_t kP>
SBN4_GPU_DEV void u256_try_tiny(u256 &x, uint32_t r, uint32_t lim) noexcept {
    constexpr uint32_t kInv = ce_binvert32(kP);
    constexpr uint32_t kQmax = UINT32_MAX / kP;
    if (kP <= lim && (r * kInv) <= kQmax) (void)u256_strip_odd(x, kP);
}

SBN4_GPU_DEV void u256_strip_tiny_primes(u256 &x, uint32_t lim) noexcept {
    if (lim >= 2u) u256_strip_2(x);
    if (lim >= 3u && !u256_is_zero(x)) {
        const uint32_t r0 = u256_mod_const<111546435u>(x);  // 3*5*7*11*13*17*19*23
        u256_try_tiny<3u>(x, r0, lim);
        u256_try_tiny<5u>(x, r0, lim);
        u256_try_tiny<7u>(x, r0, lim);
        u256_try_tiny<11u>(x, r0, lim);
        u256_try_tiny<13u>(x, r0, lim);
        u256_try_tiny<17u>(x, r0, lim);
        u256_try_tiny<19u>(x, r0, lim);
        u256_try_tiny<23u>(x, r0, lim);
        if (lim >= 29u && !u256_is_one(x)) {
            const uint32_t r1 = u256_mod_const<58642669u>(x);  // 29*31*37*41*43
            u256_try_tiny<29u>(x, r1, lim);
            u256_try_tiny<31u>(x, r1, lim);
            u256_try_tiny<37u>(x, r1, lim);
            u256_try_tiny<41u>(x, r1, lim);
            u256_try_tiny<43u>(x, r1, lim);
        }
        if (lim >= 47u && !u256_is_one(x)) {
            const uint32_t r2 = u256_mod_const<8965109u>(x);  // 47*53*59*61
            u256_try_tiny<47u>(x, r2, lim);
            u256_try_tiny<53u>(x, r2, lim);
            u256_try_tiny<59u>(x, r2, lim);
            u256_try_tiny<61u>(x, r2, lim);
        }
    }
}

// --- 6-limb (384-bit) pure-scalar unsigned integer for K3b algebraic norm F(a, b) ---
struct u384 {
    uint64_t w0, w1, w2, w3, w4, w5;
};

SBN4_GPU_DEV bool u384_is_zero(const u384 &x) noexcept {
    return (x.w0 | x.w1 | x.w2 | x.w3 | x.w4 | x.w5) == 0ull;
}

SBN4_GPU_DEV bool u384_is_one(const u384 &x) noexcept {
    return x.w0 == 1ull && (x.w1 | x.w2 | x.w3 | x.w4 | x.w5) == 0ull;
}

SBN4_GPU_DEV uint32_t u384_bitlen(const u384 &x) noexcept {
    if (x.w5) return 384u - clz64(x.w5);
    if (x.w4) return 320u - clz64(x.w4);
    if (x.w3) return 256u - clz64(x.w3);
    if (x.w2) return 192u - clz64(x.w2);
    if (x.w1) return 128u - clz64(x.w1);
    if (x.w0) return 64u - clz64(x.w0);
    return 0u;
}

SBN4_GPU_DEV int u384_cmp(const u384 &a, const u384 &b) noexcept {
    if (a.w5 != b.w5) return (a.w5 < b.w5) ? -1 : 1;
    if (a.w4 != b.w4) return (a.w4 < b.w4) ? -1 : 1;
    if (a.w3 != b.w3) return (a.w3 < b.w3) ? -1 : 1;
    if (a.w2 != b.w2) return (a.w2 < b.w2) ? -1 : 1;
    if (a.w1 != b.w1) return (a.w1 < b.w1) ? -1 : 1;
    if (a.w0 != b.w0) return (a.w0 < b.w0) ? -1 : 1;
    return 0;
}

SBN4_GPU_DEV u384 u384_add(const u384 &a, const u384 &b, bool &ovf) noexcept {
    u384 r{};
    uint64_t c = 0ull, s1, c1, s2;
    s1 = a.w0 + b.w0; c = (s1 < a.w0) ? 1ull : 0ull; r.w0 = s1;
    s1 = a.w1 + b.w1; c1 = (s1 < a.w1) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w1 = s2;
    s1 = a.w2 + b.w2; c1 = (s1 < a.w2) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w2 = s2;
    s1 = a.w3 + b.w3; c1 = (s1 < a.w3) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w3 = s2;
    s1 = a.w4 + b.w4; c1 = (s1 < a.w4) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w4 = s2;
    s1 = a.w5 + b.w5; c1 = (s1 < a.w5) ? 1ull : 0ull; s2 = s1 + c; c = c1 + ((s2 < s1) ? 1ull : 0ull); r.w5 = s2;
    if (c != 0ull) ovf = true;
    return r;
}

SBN4_GPU_DEV u384 u384_sub(const u384 &a, const u384 &b) noexcept {
    u384 r{};
    uint64_t br = 0ull, d1, b1, d2;
    d1 = a.w0 - b.w0; br = (a.w0 < b.w0) ? 1ull : 0ull; r.w0 = d1;
    d1 = a.w1 - b.w1; b1 = (a.w1 < b.w1) ? 1ull : 0ull; d2 = d1 - br; br = b1 | ((d1 < br) ? 1ull : 0ull); r.w1 = d2;
    d1 = a.w2 - b.w2; b1 = (a.w2 < b.w2) ? 1ull : 0ull; d2 = d1 - br; br = b1 | ((d1 < br) ? 1ull : 0ull); r.w2 = d2;
    d1 = a.w3 - b.w3; b1 = (a.w3 < b.w3) ? 1ull : 0ull; d2 = d1 - br; br = b1 | ((d1 < br) ? 1ull : 0ull); r.w3 = d2;
    d1 = a.w4 - b.w4; b1 = (a.w4 < b.w4) ? 1ull : 0ull; d2 = d1 - br; br = b1 | ((d1 < br) ? 1ull : 0ull); r.w4 = d2;
    d1 = a.w5 - b.w5; r.w5 = d1 - br;
    return r;
}

SBN4_GPU_DEV void u384_sadd_inplace(u384 &acc, uint8_t &acc_neg, const u384 &b, uint8_t b_neg, bool &ovf) noexcept {
    if (u384_is_zero(b)) return;
    if (u384_is_zero(acc)) {
        acc = b;
        acc_neg = b_neg;
        return;
    }
    if (acc_neg == b_neg) {
        acc = u384_add(acc, b, ovf);
    } else {
        const int c = u384_cmp(acc, b);
        if (c == 0) {
            acc = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
            acc_neg = 0u;
        } else if (c > 0) {
            acc = u384_sub(acc, b);
        } else {
            acc = u384_sub(b, acc);
            acc_neg = b_neg;
        }
    }
}

SBN4_GPU_DEV u384 u384_mul_u64(const u384 &a, uint64_t b, bool &ovf) noexcept {
    u384 r{};
    uint64_t c = 0ull, lo, hi, s;
    lo = a.w0 * b; hi = umulhi64(a.w0, b); r.w0 = lo; c = hi;
    lo = a.w1 * b; hi = umulhi64(a.w1, b); s = lo + c; r.w1 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    lo = a.w2 * b; hi = umulhi64(a.w2, b); s = lo + c; r.w2 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    lo = a.w3 * b; hi = umulhi64(a.w3, b); s = lo + c; r.w3 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    lo = a.w4 * b; hi = umulhi64(a.w4, b); s = lo + c; r.w4 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    lo = a.w5 * b; hi = umulhi64(a.w5, b); s = lo + c; r.w5 = s; c = hi + ((s < lo) ? 1ull : 0ull);
    if (c != 0ull) ovf = true;
    return r;
}

SBN4_GPU_DEV u384 u384_mul_u192(const u384 &a, uint64_t c0, uint64_t c1, uint64_t c2, bool &ovf) noexcept {
    u384 res = u384_mul_u64(a, c0, ovf);
    if (c1 != 0ull) {
        if (a.w5 != 0ull) ovf = true;
        const u384 a_lo{a.w0, a.w1, a.w2, a.w3, a.w4, 0ull};
        const u384 t1 = u384_mul_u64(a_lo, c1, ovf);
        if (t1.w5 != 0ull) ovf = true;
        const u384 t1s{0ull, t1.w0, t1.w1, t1.w2, t1.w3, t1.w4};
        res = u384_add(res, t1s, ovf);
    }
    if (c2 != 0ull) {
        if ((a.w4 | a.w5) != 0ull) ovf = true;
        const u384 a_lo{a.w0, a.w1, a.w2, a.w3, 0ull, 0ull};
        const u384 t2 = u384_mul_u64(a_lo, c2, ovf);
        if ((t2.w4 | t2.w5) != 0ull) ovf = true;
        const u384 t2s{0ull, 0ull, t2.w0, t2.w1, t2.w2, t2.w3};
        res = u384_add(res, t2s, ovf);
    }
    return res;
}

SBN4_GPU_DEV void u384_strip_2(u384 &x) noexcept {
    if (u384_is_zero(x)) return;
    while (x.w0 == 0ull) {
        x.w0 = x.w1; x.w1 = x.w2; x.w2 = x.w3; x.w3 = x.w4; x.w4 = x.w5; x.w5 = 0ull;
    }
    const uint32_t tz = ctz64(x.w0);
    if (tz > 0u) {
        const uint32_t sh = 64u - tz;
        x.w0 = (x.w0 >> tz) | (x.w1 << sh);
        x.w1 = (x.w1 >> tz) | (x.w2 << sh);
        x.w2 = (x.w2 >> tz) | (x.w3 << sh);
        x.w3 = (x.w3 >> tz) | (x.w4 << sh);
        x.w4 = (x.w4 >> tz) | (x.w5 << sh);
        x.w5 >>= tz;
    }
}

SBN4_GPU_DEV uint32_t u384_strip_odd(u384 &x, uint64_t p) noexcept {
    if (u384_is_zero(x)) return 0u;
    const uint64_t inv = gpu_binvert64(p);
    uint32_t ex = 0u;
    for (;;) {
        if ((x.w1 | x.w2 | x.w3 | x.w4 | x.w5) == 0ull) {
            const uint64_t q0 = x.w0 * inv;
            if (umulhi64(q0, p) != 0ull) break;
            x.w0 = q0;
            ++ex;
            continue;
        }
        uint64_t b, d, b1;
        const uint64_t q0 = x.w0 * inv; b = umulhi64(q0, p);
        d = x.w1 - b; b1 = (x.w1 < b) ? 1ull : 0ull; const uint64_t q1 = d * inv; b = umulhi64(q1, p) + b1;
        d = x.w2 - b; b1 = (x.w2 < b) ? 1ull : 0ull; const uint64_t q2 = d * inv; b = umulhi64(q2, p) + b1;
        d = x.w3 - b; b1 = (x.w3 < b) ? 1ull : 0ull; const uint64_t q3 = d * inv; b = umulhi64(q3, p) + b1;
        d = x.w4 - b; b1 = (x.w4 < b) ? 1ull : 0ull; const uint64_t q4 = d * inv; b = umulhi64(q4, p) + b1;
        d = x.w5 - b; b1 = (x.w5 < b) ? 1ull : 0ull; const uint64_t q5 = d * inv; b = umulhi64(q5, p) + b1;
        if (b != 0ull) break;
        x.w0 = q0; x.w1 = q1; x.w2 = q2; x.w3 = q3; x.w4 = q4; x.w5 = q5;
        ++ex;
    }
    return ex;
}

template <uint32_t kMod>
SBN4_GPU_DEV uint32_t u384_mod_const(const u384 &x) noexcept {
    constexpr uint64_t kBm = UINT64_MAX / static_cast<uint64_t>(kMod);
    uint64_t rem = 0ull;
    auto step = [&](uint64_t w) noexcept {
        rem = barrett_red64((rem << 32u) | (w >> 32u), kMod, kBm);
        rem = barrett_red64((rem << 32u) | (w & 0xffffffffull), kMod, kBm);
    };
    if (x.w5) step(x.w5);
    if (rem | x.w4) step(x.w4);
    if (rem | x.w3) step(x.w3);
    if (rem | x.w2) step(x.w2);
    if (rem | x.w1) step(x.w1);
    step(x.w0);
    return static_cast<uint32_t>(rem);
}

template <uint32_t kP>
SBN4_GPU_DEV void u384_try_tiny(u384 &x, uint32_t r, uint32_t lim) noexcept {
    constexpr uint32_t kInv = ce_binvert32(kP);
    constexpr uint32_t kQmax = UINT32_MAX / kP;
    if (kP <= lim && (r * kInv) <= kQmax) (void)u384_strip_odd(x, kP);
}

SBN4_GPU_DEV void u384_strip_tiny_primes(u384 &x, uint32_t lim) noexcept {
    if (lim >= 2u) u384_strip_2(x);
    if (lim >= 3u && !u384_is_zero(x)) {
        const uint32_t r0 = u384_mod_const<111546435u>(x);
        u384_try_tiny<3u>(x, r0, lim);
        u384_try_tiny<5u>(x, r0, lim);
        u384_try_tiny<7u>(x, r0, lim);
        u384_try_tiny<11u>(x, r0, lim);
        u384_try_tiny<13u>(x, r0, lim);
        u384_try_tiny<17u>(x, r0, lim);
        u384_try_tiny<19u>(x, r0, lim);
        u384_try_tiny<23u>(x, r0, lim);
        if (lim >= 29u && !u384_is_one(x)) {
            const uint32_t r1 = u384_mod_const<58642669u>(x);
            u384_try_tiny<29u>(x, r1, lim);
            u384_try_tiny<31u>(x, r1, lim);
            u384_try_tiny<37u>(x, r1, lim);
            u384_try_tiny<41u>(x, r1, lim);
            u384_try_tiny<43u>(x, r1, lim);
        }
        if (lim >= 47u && !u384_is_one(x)) {
            const uint32_t r2 = u384_mod_const<8965109u>(x);
            u384_try_tiny<47u>(x, r2, lim);
            u384_try_tiny<53u>(x, r2, lim);
            u384_try_tiny<59u>(x, r2, lim);
            u384_try_tiny<61u>(x, r2, lim);
        }
    }
}

// K3a: Exact Rational Pre-Filter (kills ~90% of raw K2 survivors in 4-limb registers with 0 spills!)
SBN4_GPU_GLOBAL
#if SBN4_GPU_CUDA
__launch_bounds__(256, 4)
#else
__launch_bounds__(256)
#endif
void k3a_filter_rat_kernel(
    gnfs_gpu_exact_poly_desc P, const gnfs_gpu_sq_desc *__restrict__ d_sq_slot,
    const uint32_t *__restrict__ d_raw_hdr, const gnfs_gpu_surv_rec *__restrict__ d_raw_recs,
    const uint32_t *__restrict__ d_raw_rat_p, uint32_t raw_surv_cap, uint32_t I, uint32_t W, uint32_t rows_in_reg,
    uint64_t lp1_bound0, uint32_t mfb0, uint32_t *__restrict__ d_rat_pass_idx, uint32_t *__restrict__ d_rat_pass_cnt,
    uint32_t *__restrict__ d_out_hdr) {
    const uint32_t raw_cnt = d_raw_hdr[0];
    const uint32_t n_raw = (raw_cnt < raw_surv_cap) ? raw_cnt : raw_surv_cap;
    if (blockIdx.x == 0u && threadIdx.x < 4u) {
        const uint32_t add_v = (threadIdx.x == 0u) ? n_raw : d_raw_hdr[threadIdx.x];
        d_out_hdr[threadIdx.x] += add_v;
    }
    if (n_raw == 0u) return;

    const uint32_t w_mask = W - 1u;
    const int64_t i_half = static_cast<int64_t>(W >> 1u);
    const uint32_t gtid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_round = (n_raw + 31u) & ~31u;
    uint32_t bad_div_loc = 0u;

    const u256 g1_mag{P.g1_w[0], P.g1_w[1], 0ull, 0ull};
    const u256 g0_mag{P.g0_w[0], P.g0_w[1], P.g0_w[2], 0ull};

    for (uint32_t idx = gtid; idx < n_round; idx += stride) {
        bool pass = false;
        if (idx < n_raw) {
            const gnfs_gpu_surv_rec rec = d_raw_recs[idx];
            const gnfs_gpu_sq_desc sq = d_sq_slot[rec.sq_idx];
            const uint32_t j = static_cast<uint32_t>(rec.reg_idx) * rows_in_reg + (static_cast<uint32_t>(rec.off) >> I);
            const int64_t i = static_cast<int64_t>(static_cast<uint32_t>(rec.off) & w_mask) - i_half;
            int64_t a = i * sq.a0 + static_cast<int64_t>(j) * sq.a1;
            int64_t b_s = i * sq.b0 + static_cast<int64_t>(j) * sq.b1;
            if (b_s != 0ll) {
                if (b_s < 0ll) {
                    a = -a;
                    b_s = -b_s;
                }
                const uint64_t b = static_cast<uint64_t>(b_s);
                const uint8_t a_neg = (a < 0ll) ? 1u : 0u;
                const uint64_t abs_a = a_neg ? (static_cast<uint64_t>(-(a + 1ll)) + 1ull) : static_cast<uint64_t>(a);
                if (abs_a != 0ull && (((abs_a | b) & 1ull) != 0ull) && gcd64_stein_dev(abs_a, b) == 1ull) {
                    // Exact G(a, b) = g1 * a - g0 * b in 256-bit scalar registers
                    bool ovf = false;
                    const u256 t1 = (P.g1_n > 0u) ? u256_mul_u64(g1_mag, abs_a, ovf) : u256{0ull, 0ull, 0ull, 0ull};
                    const u256 t0 = (P.g0_n > 0u) ? u256_mul_u64(g0_mag, b, ovf) : u256{0ull, 0ull, 0ull, 0ull};
                    const uint8_t s1 = P.g1_neg ^ a_neg;
                    const uint8_t s0 = P.g0_neg ^ 1u;
                    u256 G{};
                    if (u256_is_zero(t1)) {
                        G = t0;
                    } else if (u256_is_zero(t0)) {
                        G = t1;
                    } else if (s1 == s0) {
                        G = u256_add(t1, t0, ovf);
                    } else {
                        const int c = u256_cmp(t1, t0);
                        G = (c == 0) ? u256{0ull, 0ull, 0ull, 0ull} : ((c > 0) ? u256_sub(t1, t0) : u256_sub(t0, t1));
                    }

                    if (ovf) {
                        pass = true;
                    } else if (!u256_is_zero(G)) {
                        u256_strip_tiny_primes(G, P.lim0);
                        const uint32_t *__restrict__ rp_arr = d_raw_rat_p + static_cast<size_t>(idx) * kGnfsGpuMaxSurvFacs;
                        for (uint32_t k = 0u; k < rec.rat_cnt; ++k) {
                            const uint32_t p = rp_arr[k];
                            const uint32_t ex = u256_strip_odd(G, static_cast<uint64_t>(p));
                            if (ex == 0u) {
                                bool dup = false;
                                for (uint32_t t = 0u; t < k; ++t) {
                                    if (rp_arr[t] == p) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (!dup) ++bad_div_loc;
                            }
                        }
                        if (!u256_is_zero(G)) {
                            if (u256_is_one(G)) {
                                pass = true;
                            } else {
                                const uint32_t bits = u256_bitlen(G);
                                if (bits <= mfb0 && bits <= 104u) {
                                    if (G.w1 == 0ull) {
                                        if (G.w0 <= lp1_bound0 || !gpu_is_sprp2_u64(G.w0)) pass = true;
                                    } else {
                                        pass = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const uint32_t mask = gpu::dev::ballot32(pass);
        if (mask != 0u) {
            const uint32_t cnt = gpu::dev::popc32(mask);
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(d_rat_pass_cnt, cnt);
            base = gpu::dev::shfl32(base, 0);
            if (pass) {
                const uint32_t pos = base + gpu::prim::lane_rank32(mask, lane);
                if (pos < raw_surv_cap) d_rat_pass_idx[pos] = idx;
            }
        }
    }

    if (bad_div_loc != 0u) atomicAdd(&d_out_hdr[4], bad_div_loc);
}

// K3b: Exact 6-Limb Algebraic Pre-Filter + Variable-Length Compact Packing (0 spills!)
SBN4_GPU_GLOBAL
#if SBN4_GPU_CUDA
__launch_bounds__(128, 4)
#else
__launch_bounds__(128)
#endif
void k3b_filter_alg_pack_kernel(
    gnfs_gpu_exact_poly_desc P, const gnfs_gpu_sq_desc *__restrict__ d_sq_slot,
    const gnfs_gpu_surv_rec *__restrict__ d_raw_recs, const uint32_t *__restrict__ d_raw_rat_p,
    const uint32_t *__restrict__ d_raw_alg_p, uint32_t raw_surv_cap, const uint32_t *__restrict__ d_rat_pass_idx,
    const uint32_t *__restrict__ d_rat_pass_cnt, uint32_t I, uint32_t W, uint32_t rows_in_reg, uint64_t lp1_bound1,
    uint32_t mfb1, uint32_t *__restrict__ d_out_hdr, gnfs_gpu_compact_rec *__restrict__ d_out_recs,
    uint32_t *__restrict__ d_out_facs, uint32_t out_rec_cap, uint32_t out_fac_cap) {
    const uint32_t pass_cnt = d_rat_pass_cnt[0];
    const uint32_t n_pass = (pass_cnt < raw_surv_cap) ? pass_cnt : raw_surv_cap;
    if (n_pass == 0u) return;

    const uint32_t w_mask = W - 1u;
    const int64_t i_half = static_cast<int64_t>(W >> 1u);
    const uint32_t gtid = blockIdx.x * 128u + threadIdx.x;
    const uint32_t stride = gridDim.x * 128u;
    const uint32_t deg = P.deg;
    uint32_t bad_div_loc = 0u;

    for (uint32_t pi = gtid; pi < n_pass; pi += stride) {
        const uint32_t idx = d_rat_pass_idx[pi];
        const gnfs_gpu_surv_rec rec = d_raw_recs[idx];
        const gnfs_gpu_sq_desc sq = d_sq_slot[rec.sq_idx];
        const uint32_t j = static_cast<uint32_t>(rec.reg_idx) * rows_in_reg + (static_cast<uint32_t>(rec.off) >> I);
        const int64_t i = static_cast<int64_t>(static_cast<uint32_t>(rec.off) & w_mask) - i_half;
        int64_t a = i * sq.a0 + static_cast<int64_t>(j) * sq.a1;
        int64_t b_s = i * sq.b0 + static_cast<int64_t>(j) * sq.b1;
        if (b_s < 0ll) {
            a = -a;
            b_s = -b_s;
        }
        const uint64_t b = static_cast<uint64_t>(b_s);
        const uint8_t a_neg = (a < 0ll) ? 1u : 0u;
        const uint64_t abs_a = a_neg ? (static_cast<uint64_t>(-(a + 1ll)) + 1ull) : static_cast<uint64_t>(a);

        // Exact homogeneous Horner evaluation F(a, b) = sum_{k=0}^deg c[k] * a^k * b^{deg - k} in 384-bit registers
        bool ovf = false;
        u384 F{P.c_w[deg][0], P.c_w[deg][1], P.c_w[deg][2], 0ull, 0ull, 0ull};
        uint8_t f_neg = (P.c_n[deg] > 0u) ? P.c_neg[deg] : 0u;
        u384 bp{1ull, 0ull, 0ull, 0ull, 0ull, 0ull};
        for (int k = static_cast<int>(deg) - 1; k >= 0; --k) {
            F = u384_mul_u64(F, abs_a, ovf);
            if (!u384_is_zero(F))
                f_neg ^= a_neg;
            else
                f_neg = 0u;
            bp = u384_mul_u64(bp, b, ovf);
            if (P.c_n[k] > 0u) {
                const u384 term = u384_mul_u192(bp, P.c_w[k][0], P.c_w[k][1], P.c_w[k][2], ovf);
                u384_sadd_inplace(F, f_neg, term, P.c_neg[k], ovf);
            }
            if (ovf) break;
        }

        const uint32_t *__restrict__ ap_arr = d_raw_alg_p + static_cast<size_t>(idx) * kGnfsGpuMaxSurvFacs;
        bool keep = false;
        if (ovf) {
            keep = true;
        } else if (!u384_is_zero(F)) {
            const uint32_t eq = u384_strip_odd(F, sq.q);
            if (eq == 0u) {
                ++bad_div_loc;
            } else {
                u384_strip_tiny_primes(F, P.lim1);
                for (uint32_t k = 0u; k < rec.alg_cnt; ++k) {
                    const uint32_t p = ap_arr[k];
                    const uint32_t ex = u384_strip_odd(F, static_cast<uint64_t>(p));
                    if (ex == 0u && static_cast<uint64_t>(p) != sq.q) {
                        bool dup = false;
                        for (uint32_t t = 0u; t < k; ++t) {
                            if (ap_arr[t] == p) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) ++bad_div_loc;
                    }
                }
                if (!u384_is_zero(F)) {
                    if (u384_is_one(F)) {
                        keep = true;
                    } else {
                        const uint32_t bits = u384_bitlen(F);
                        if (bits <= mfb1 && bits <= 104u) {
                            if (F.w1 == 0ull) {
                                if (F.w0 <= lp1_bound1 || !gpu_is_sprp2_u64(F.w0)) keep = true;
                            } else {
                                keep = true;
                            }
                        }
                    }
                }
            }
        }

        if (keep) {
            const uint32_t rcnt = rec.rat_cnt;
            const uint32_t acnt = rec.alg_cnt;
            const uint32_t n_fac = rcnt + acnt;
            const uint32_t foff = (n_fac > 0u) ? atomicAdd(&d_out_hdr[6], n_fac) : 0u;
            if (foff + n_fac <= out_fac_cap) {
                const uint32_t oslot = atomicAdd(&d_out_hdr[5], 1u);
                if (oslot < out_rec_cap) {
                    gnfs_gpu_compact_rec crec{};
                    crec.sq_idx = rec.sq_idx;
                    crec.reg_idx = rec.reg_idx;
                    crec.off = rec.off;
                    crec.rat_cnt = rec.rat_cnt;
                    crec.alg_cnt = rec.alg_cnt;
                    crec.fac_offset = foff;
                    crec.flags = 0u;
                    d_out_recs[oslot] = crec;
                    const uint32_t *__restrict__ rp_arr = d_raw_rat_p + static_cast<size_t>(idx) * kGnfsGpuMaxSurvFacs;
                    uint32_t *__restrict__ dst_f = d_out_facs + foff;
                    for (uint32_t k = 0u; k < rcnt; ++k) dst_f[k] = rp_arr[k];
                    for (uint32_t k = 0u; k < acnt; ++k) dst_f[rcnt + k] = ap_arr[k];
                } else {
                    atomicAdd(&d_out_hdr[7], 1u);
                }
            } else {
                atomicAdd(&d_out_hdr[7], 1u);
            }
        }
    }

    if (bad_div_loc != 0u) atomicAdd(&d_out_hdr[4], bad_div_loc);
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
                    bt.zero_hdr ? 1u : 0u, bt.zero_out_hdr ? 1u : 0u, fb.side[0].d_small_p, fb.side[0].d_small_r,
                    fb.side[0].d_small_m32, fb.side[0].d_small_bm64, fb.side[0].d_small_flags, fb.side[0].small_total,
                    fb.side[0].small_stride, bt.d_small0_rp, fb.side[1].d_small_p, fb.side[1].d_small_r,
                    fb.side[1].d_small_m32, fb.side[1].d_small_bm64, fb.side[1].d_small_flags, fb.side[1].small_total,
                    fb.side[1].small_stride, bt.d_small1_rp, bt.d_bkt0_len, bt.d_bkt1_len, bt.d_hdr,
                    bt.d_rat_pass_cnt, bt.d_out_hdr);
    return check_launch_status();
}

#if SBN4_GPU_CUDA
template <typename KernelFn>
inline void cuda_prefer_max_shared(KernelFn fn, uint32_t dyn_smem_bytes = 0u) noexcept {
    static const void *seen[16]{};
    static uint32_t n_seen = 0u;
    const void *p = reinterpret_cast<const void *>(fn);
    for (uint32_t i = 0u; i < n_seen; ++i) {
        if (seen[i] == p) return;
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (dyn_smem_bytes > 0u) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem_bytes));
    }
    if (n_seen < 16u) seen[n_seen++] = p;
}
#endif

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
        const bool use_lds = (bt.k1_mode != 1u) && (bt.num_regs <= 2048u);
        const uint32_t total_bkts = bt.q_batch * bt.num_regs;
        const uint64_t N_pts_max = static_cast<uint64_t>(bt.W) * static_cast<uint64_t>(bt.J);
#if SBN4_GPU_HIP
        constexpr uint32_t kLds512Cap = 29u;
        constexpr uint32_t kLds512Hits = 12u;
        constexpr uint32_t kLds512Thr = 1024u;
        constexpr uint32_t kLds512MinBlk = 1u;
        constexpr uint32_t kLds512MinGridMul = 4u;
        constexpr uint32_t kLds2048Cap = 6u;
        constexpr uint32_t kLds2048Hits = 6u;
        constexpr uint32_t kLds2048Thr = 1024u;
        constexpr uint32_t kLds2048MinBlk = 1u;
        constexpr uint32_t kLds2048MinGridMul = 2u;
        constexpr uint32_t kWin32Cap = 481u;
        constexpr uint32_t kWin32Hits = 16u;
        constexpr uint32_t kWin32P = 1u;
        constexpr uint32_t kWin128Cap = 121u;
        constexpr uint32_t kWin128Hits = 16u;
        constexpr uint32_t kWin128P = 1u;
        constexpr uint32_t kWinThr = 1024u;
#else
        // Ada sm_89 (100 KB MaxShared opt-in, 1536 max thr/SM):
        //   - win32: 512T x 2 CTAs/SM x 47 KB, kHits=8 (adaptive tail) eliminates SMEM overflow storms
        //   - win128: 512T x 2 CTAs/SM x 47 KB, kP=4 primes/thr cuts global bkt_len atomics 4x & boosts flush fill 4x
        //   - lds512: 512T x 3 CTAs/SM = 1536 thr/SM (100% occ!), kLCap=15 (32 KB SMEM), 16-lane flush, 24 regs
        //   - lds2048 (I=13): 768T x 2 CTAs/SM = 1536 thr/SM (100% occ!), kLCap=5 (48 KB SMEM), 8-lane flush, 24 regs
        constexpr uint32_t kLds512Cap = 15u;
        constexpr uint32_t kLds512Hits = 12u;
        constexpr uint32_t kLds512Thr = 512u;
        constexpr uint32_t kLds512MinBlk = 3u;
        constexpr uint32_t kLds512MinGridMul = 18u;
        constexpr uint32_t kLds2048Cap = 5u;
        constexpr uint32_t kLds2048Hits = 10u;
        constexpr uint32_t kLds2048Thr = 768u;
        constexpr uint32_t kLds2048MinBlk = 2u;
        constexpr uint32_t kLds2048MinGridMul = 18u;
        constexpr uint32_t kWin32Cap = 369u;
        constexpr uint32_t kWin32Hits = 8u;
        constexpr uint32_t kWin32P = 1u;
        constexpr uint32_t kWin128Cap = 89u;
        constexpr uint32_t kWin128Hits = 20u;
        constexpr uint32_t kWin128P = 4u;
        constexpr uint32_t kWinThr = 512u;
#endif
        const uint32_t lcap_est = (bt.num_regs <= 8u)     ? 512u
                                  : (bt.num_regs <= 32u)  ? 128u
                                  : (bt.num_regs <= 64u)  ? 72u
                                  : (bt.num_regs <= 128u) ? 40u
                                  : (bt.num_regs <= 512u) ? kLds512Cap
                                                          : kLds2048Cap;
        // Target <= 0.65-0.70x kLCap per block on lds512/lds2048 so sparse/medium slices run 100% in 1-pass with <1% SMEM spill!
        const uint64_t target_hits_per_blk =
            (bt.num_regs > 512u)
                ? ((static_cast<uint64_t>(bt.num_regs) * static_cast<uint64_t>(lcap_est) * 65ull) / 100ull)
                : ((bt.num_regs > 128u)
                       ? ((static_cast<uint64_t>(bt.num_regs) * static_cast<uint64_t>(lcap_est) * 70ull) / 100ull)
                       : (static_cast<uint64_t>(bt.num_regs) * static_cast<uint64_t>(lcap_est) * 2ull));

        const uint4 *fb_k1 = reinterpret_cast<const uint4 *>(sf.d_large_k1);
        uint32_t cur_p_mid = 1u;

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
            const uint32_t step = kWinThr * (wide64 ? kWin128P : kWin32P);
            const uint32_t gy = (band_n + step - 1u) / step;
            if (gy == 0u) return ok_status();
            const dim3 grid(bt.q_batch, gy, 1u);
            const dim3 block(kWinThr, 1u, 1u);
            if (wide64) {
#if SBN4_GPU_CUDA
                cuda_prefer_max_shared(k1_scatter_4b_win_kernel<128u, kWin128Cap, kWin128Hits, kWinThr, kWin128P>);
#endif
                SBN4_GPU_LAUNCH_T5(k1_scatter_4b_win_kernel, 128u, kWin128Cap, kWin128Hits, kWinThr, kWin128P, grid,
                                   block, 0u, nst, bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end,
                                   bt.W, bt.B_reg, bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            } else {
#if SBN4_GPU_CUDA
                cuda_prefer_max_shared(k1_scatter_4b_win_kernel<32u, kWin32Cap, kWin32Hits, kWinThr, kWin32P>);
#endif
                SBN4_GPU_LAUNCH_T5(k1_scatter_4b_win_kernel, 32u, kWin32Cap, kWin32Hits, kWinThr, kWin32P, grid, block,
                                   0u, nst, bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end, bt.W,
                                   bt.B_reg, bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
            }
            return check_launch_status();
        };

        auto launch_lds_band = [&](uint32_t sbeg, uint32_t sn, uint32_t sub_off, uint32_t sub_end,
                                   uint32_t chunks) noexcept {
            const uint32_t band_n = sub_end - sub_off;
            const uint32_t thr = (bt.num_regs > 512u) ? kLds2048Thr : ((bt.num_regs > 128u) ? kLds512Thr : 256u);
            const uint32_t raw_chunks = (band_n + thr - 1u) / thr;
            if (raw_chunks == 0u) return ok_status();
            // Scale minimum wave count by hardware CU/SM count & occupancy (100% occ multi-CTA on Ada).
            const uint32_t mps = bt.multiprocessors ? bt.multiprocessors : 40u;
            const uint32_t min_grid = (bt.num_regs > 512u)
                                          ? (mps * kLds2048MinGridMul)
                                          : ((bt.num_regs >= 256u) ? (mps * kLds512MinGridMul) : (mps * 12u));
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
            } else if (bt.num_regs <= 512u) {
                const uint64_t hits_blk = (3ull * static_cast<uint64_t>(band_n) * N_pts_max) /
                                          (8ull * static_cast<uint64_t>(cur_p_mid) * static_cast<uint64_t>(gy));
                const uint64_t cap_thr = (static_cast<uint64_t>(bt.num_regs) * kLds512Cap * 85ull) / 100ull;
                uint32_t dyn_smem = 0u;
#if SBN4_GPU_CUDA
                constexpr uint32_t kNeedBytes = 512u * kLds512Cap * sizeof(uint32_t);
                if constexpr (kNeedBytes > 45056u) {
                    dyn_smem = kNeedBytes;
                }
#endif
                if (hits_blk <= cap_thr) {
#if SBN4_GPU_CUDA
                    cuda_prefer_max_shared(
                        k1_scatter_4b_lds_1pass_kernel<512u, kLds512Cap, kLds512Thr, kLds512MinBlk>, dyn_smem);
#endif
                    SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_1pass_kernel, 512u, kLds512Cap, kLds512Thr, kLds512MinBlk,
                                       grid, block, dyn_smem, nst, bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn,
                                       sub_off, sub_end, chunks, bt.W, bt.B_reg, bt.num_regs, bkt_cap, bkt_data,
                                       bkt_len, bt.d_hdr);
                } else {
#if SBN4_GPU_CUDA
                    cuda_prefer_max_shared(k1_scatter_4b_lds_kernel<512u, kLds512Cap, kLds512Hits, kLds512Thr>,
                                           dyn_smem);
#endif
                    SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 512u, kLds512Cap, kLds512Hits, kLds512Thr, grid, block,
                                       dyn_smem, nst, bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off, sub_end,
                                       chunks, bt.W, bt.B_reg, bt.num_regs, bkt_cap, bkt_data, bkt_len, bt.d_hdr);
                }
            } else {
                const uint64_t hits_blk = (3ull * static_cast<uint64_t>(band_n) * N_pts_max) /
                                          (8ull * static_cast<uint64_t>(cur_p_mid) * static_cast<uint64_t>(gy));
                const uint64_t cap_thr = (static_cast<uint64_t>(bt.num_regs) * kLds2048Cap * 80ull) / 100ull;
                uint32_t dyn_smem = 0u;
#if SBN4_GPU_CUDA
                constexpr uint32_t kNeedBytes = 2048u * kLds2048Cap * sizeof(uint32_t);
                if constexpr (kNeedBytes > 45056u) {
                    dyn_smem = kNeedBytes;
                }
#endif
                if (hits_blk <= cap_thr) {
#if SBN4_GPU_CUDA
                    cuda_prefer_max_shared(
                        k1_scatter_4b_lds_1pass_kernel<2048u, kLds2048Cap, kLds2048Thr, kLds2048MinBlk>, dyn_smem);
#endif
                    SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_1pass_kernel, 2048u, kLds2048Cap, kLds2048Thr, kLds2048MinBlk,
                                       grid, block, dyn_smem, nst, bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn,
                                       sub_off, sub_end, chunks, bt.W, bt.B_reg, bt.num_regs, bkt_cap, bkt_data,
                                       bkt_len, bt.d_hdr);
                } else {
#if SBN4_GPU_CUDA
                    cuda_prefer_max_shared(k1_scatter_4b_lds_kernel<2048u, kLds2048Cap, kLds2048Hits, kLds2048Thr>,
                                           dyn_smem);
#endif
                    SBN4_GPU_LAUNCH_T4(k1_scatter_4b_lds_kernel, 2048u, kLds2048Cap, kLds2048Hits, kLds2048Thr, grid,
                                       block, dyn_smem, nst, bt.d_sq, sf.d_large_p, bt.d_slice_rp, sbeg, sn, sub_off,
                                       sub_end, chunks, bt.W, bt.B_reg, bt.num_regs, bkt_cap, bkt_data, bkt_len,
                                       bt.d_hdr);
                }
            }
            return check_launch_status();
        };

        for (uint32_t s = 0u; s < sf.slices.n_slices; ++s) {
            const uint32_t sbeg = sf.slices.sl[s].beg;
            const uint32_t sn = sf.slices.sl[s].end - sbeg;
            if (sn > 0u) {
                const uint32_t p_mid = sf.slices.sl[s].p_mid > 0u ? sf.slices.sl[s].p_mid : bt.W;
                cur_p_mid = p_mid;
                const uint64_t avg_hits = (3ull * N_pts_max) / (8ull * static_cast<uint64_t>(p_mid));
                // win32 window density depends on hits per 16KB region (invariant across I=11..14!),
                // avoiding 64 near-empty 32-region sweeps on medium slices at I=13!
                const uint64_t avg_hits_512 =
                    (bt.num_regs > 512u)
                        ? ((3ull * 512ull * static_cast<uint64_t>(bt.B_reg)) / (8ull * static_cast<uint64_t>(p_mid)))
                        : avg_hits;
                const bool use_win16 = (bt.k1_mode != 1u && avg_hits_512 >= 16ull);
                const bool use_win64 =
                    (!use_win16 && bt.k1_mode != 1u && bt.num_regs >= 256u && avg_hits_512 >= 4ull);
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
                    const uint64_t thr64 =
                        (bt.num_regs > 512u) ? static_cast<uint64_t>(kLds2048Thr)
                                             : ((bt.num_regs > 128u) ? static_cast<uint64_t>(kLds512Thr) : 256ull);
                    const uint64_t hits_per_chunk =
                        (3ull * thr64 * N_pts_max) / (8ull * static_cast<uint64_t>(p_mid));
                    uint32_t tail_chunks = static_cast<uint32_t>(
                        target_hits_per_blk / (hits_per_chunk > 0ull ? hits_per_chunk : 1ull));
                    const uint32_t max_ch = (bt.num_regs > 512u) ? 64u : ((bt.num_regs >= 256u) ? 48u : 24u);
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

#define LAUNCH_K2(C0, C1)                                                                                            \
    SBN4_GPU_LAUNCH_T2(k2_sieve_region_kernel, C0, C1, grid, block, 0u, nst, fb.poly, fb.side[0].slices,             \
                       fb.side[1].slices, bt.d_sq, bt.sq_base, s0_pm, bt.d_small0_rp, fb.side[0].rec_beg,            \
                       fb.side[0].tiny_end, fb.side[0].rec_end, fb.side[0].small_total, fb.side[0].small_stride,     \
                       fb.side[0].d_large_p, s1_pm, bt.d_small1_rp, fb.side[1].rec_beg, fb.side[1].tiny_end,         \
                       fb.side[1].rec_end, fb.side[1].small_total, fb.side[1].small_stride, fb.side[1].d_large_p,    \
                       bt.d_bkt0_data, bt.d_bkt0_slice_end, bt.d_bkt0_p, bt.d_bkt0_len, bt.bkt0_cap, bt.d_bkt1_data, \
                       bt.d_bkt1_slice_end, bt.d_bkt1_p, bt.d_bkt1_len, bt.bkt1_cap, bt.I, bt.W, bt.B_reg,           \
                       bt.rows_in_reg, bt.num_regs, fb.log_scale0, fb.log_scale1, bt.fudge0, bt.fudge1, bt.d_hdr,    \
                       bt.d_surv_recs, bt.d_surv_rat_p, bt.d_surv_alg_p, bt.surv_cap)

    if (c0 && c1) {
#if SBN4_GPU_CUDA
        cuda_prefer_max_shared(k2_sieve_region_kernel<true, true>);
#endif
        LAUNCH_K2(true, true);
    } else if (c0 && !c1) {
#if SBN4_GPU_CUDA
        cuda_prefer_max_shared(k2_sieve_region_kernel<true, false>);
#endif
        LAUNCH_K2(true, false);
    } else if (!c0 && c1) {
#if SBN4_GPU_CUDA
        cuda_prefer_max_shared(k2_sieve_region_kernel<false, true>);
#endif
        LAUNCH_K2(false, true);
    } else {
#if SBN4_GPU_CUDA
        cuda_prefer_max_shared(k2_sieve_region_kernel<false, false>);
#endif
        LAUNCH_K2(false, false);
    }
#undef LAUNCH_K2
    return check_launch_status();
}

status op_filter_survivors(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept {
    if (bt.q_batch == 0u || fb.exact_poly.valid == 0u || !bt.d_out_hdr || !bt.d_rat_pass_idx || !bt.d_rat_pass_cnt) {
        return ok_status();
    }
    const auto nst = static_cast<native_stream_t>(st);
    const uint32_t mps = bt.multiprocessors ? bt.multiprocessors : 40u;
    const uint32_t grid_n = (mps * 4u < 512u) ? (mps * 4u) : 512u;

    const dim3 g3a(grid_n, 1u, 1u);
    const dim3 b3a(256u, 1u, 1u);
    SBN4_GPU_LAUNCH(k3a_filter_rat_kernel, g3a, b3a, 0u, nst, fb.exact_poly, bt.d_sq_slot, bt.d_hdr, bt.d_surv_recs,
                    bt.d_surv_rat_p, bt.surv_cap, bt.I, bt.W, bt.rows_in_reg, bt.lp1_bound0, bt.mfb0,
                    bt.d_rat_pass_idx, bt.d_rat_pass_cnt, bt.d_out_hdr);
    status s = check_launch_status();
    if (!s.ok()) return s;

    const dim3 g3b(grid_n, 1u, 1u);
    const dim3 b3b(128u, 1u, 1u);
    SBN4_GPU_LAUNCH(k3b_filter_alg_pack_kernel, g3b, b3b, 0u, nst, fb.exact_poly, bt.d_sq_slot, bt.d_surv_recs,
                    bt.d_surv_rat_p, bt.d_surv_alg_p, bt.surv_cap, bt.d_rat_pass_idx, bt.d_rat_pass_cnt, bt.I, bt.W,
                    bt.rows_in_reg, bt.lp1_bound1, bt.mfb1, bt.d_out_hdr, bt.d_out_recs, bt.d_out_facs,
                    bt.out_rec_cap, bt.out_fac_cap);
    return check_launch_status();
}

}  // namespace

gnfs_gpu_ops gnfs_gpu_default_ops(const gpu::device_info & /*info*/) noexcept {
    gnfs_gpu_ops ops{};
    ops.proj_small = op_proj_small;
    ops.scatter_large = op_scatter_large;
    ops.sieve_region = op_sieve_region;
    ops.filter_survivors = op_filter_survivors;
    return ops;
}

}  // namespace sbn4::factor::gnfs
