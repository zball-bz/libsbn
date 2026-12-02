// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source ROCm HIP (AMD RDNA 3.5 / CDNA) & CUDA (NVIDIA Ada / Hopper / Blackwell)
// GNFS 2D Special-q Franke-Kleinjung Bucket Lattice Siever:
//   K0: Small-prime & Hensel prime-power projection into L_q + fused counter zeroing
//   K1: Large-prime (p >= W) Franke-Kleinjung plattice scatter with wave-uniform 12 KB LDS radix coalescing
//       (compact 4-byte `(rel_idx << 15) | off` for c40..c105; wide 8-byte SoA for c110..RSA-250)
//   K2: 32 KB LDS 3-way-reused region sieve (~41 KB total LDS — fits 48 KB CUDA default & 64 KB RDNA LDS):
//       Phase 1: Rational-first Tier-0 (race-free 128B/thr) + Tier-1 (coalesced warp-chunked `ds_add_u32` /
//                `red.shared.add.u32`) + `uint4` 128-bit bucket drain + 32-pt threshold scan + EARLY-EXIT
//       Phase 2: Algebraic side (reusing s_acc), evaluating FP64 thresholds ONLY on rational-surviving segments
//       Phase 3: In-LDS exact factor recovery (large buckets via 4 KB bitmap + small primes 61 < p < W)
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

// Exact x % p for ALL uint32_t x and ALL p >= 2 given m32 = floor((2^32 - 1) / p).
SBN4_GPU_DEV uint32_t fast_mod32_any(uint32_t x, uint32_t p, uint32_t m32) noexcept {
    const uint32_t q = umulhi32(x, m32);
    uint32_t r = x - q * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

// Exact signed Euclidean remainder x mod p in [0, p) using 64-bit Barrett (zero 64-bit hardware division!).
SBN4_GPU_DEV uint32_t smod64_barrett(int64_t x, uint32_t p, uint64_t bm64) noexcept {
    if (x >= 0) return barrett_red64(static_cast<uint64_t>(x), p, bm64);
    const uint32_t r = barrett_red64(static_cast<uint64_t>(-x), p, bm64);
    return r ? (p - r) : 0u;
}

// Unsigned 32-bit modular inverse via 2x-unrolled alternating Euclidean algorithm.
// Works for BOTH primes and prime powers m = p^k; returns 0 iff gcd(a, m) > 1.
SBN4_GPU_DEV uint32_t invmod32_dev(uint32_t a, uint32_t m) noexcept {
    if (a == 0u) return 0u;
    if (a == 1u) return 1u;
    uint32_t r0 = m, r1 = a;
    uint32_t t0 = 0u, t1 = 1u;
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

// Project ideal (p, r) (or prime power if is_pp != 0) into L_q.
// Returns R_p in [0, p), or p if projective in (i, j) (p | j), or kGnfsGpuDisabledRp to skip.
SBN4_GPU_DEV uint32_t project_ideal_dev(const gnfs_gpu_sq_desc &sq, uint32_t p, uint32_t r, uint64_t bm64,
                                        bool is_pp) noexcept {
    if (!is_pp && static_cast<uint64_t>(p) == sq.q && static_cast<uint64_t>(r) == sq.rq) return kGnfsGpuDisabledRp;

    const uint32_t a0m = smod64_barrett(sq.a0, p, bm64);
    const uint32_t b0m = smod64_barrett(sq.b0, p, bm64);
    const uint32_t a1m = smod64_barrett(sq.a1, p, bm64);
    const uint32_t b1m = smod64_barrett(sq.b1, p, bm64);

    uint32_t u0 = 0u, u1 = 0u;
    if (r < p) {
        const uint32_t b0r = barrett_red64(static_cast<uint64_t>(b0m) * r, p, bm64);
        const uint32_t b1r = barrett_red64(static_cast<uint64_t>(b1m) * r, p, bm64);
        u0 = (a0m >= b0r) ? (a0m - b0r) : (a0m + p - b0r);
        u1 = (a1m >= b1r) ? (a1m - b1r) : (a1m + p - b1r);
    } else {
        u0 = b0m;
        u1 = b1m;
    }

    if (u0 == 0u) {
        if (is_pp || u1 == 0u) return kGnfsGpuDisabledRp;
        return p;  // projective in (i, j): p | j
    }
    if (u1 == 0u) {
        if (is_pp && invmod32_dev(u0, p) == 0u) return kGnfsGpuDisabledRp;
        return 0u;  // i == 0 (mod p)
    }
    const uint32_t u0_inv = invmod32_dev(u0, p);
    if (u0_inv == 0u) return kGnfsGpuDisabledRp;
    const uint32_t t = barrett_red64(static_cast<uint64_t>(u1) * u0_inv, p, bm64);
    return t ? (p - t) : 0u;
}

// Exact Franke-Kleinjung 32-bit p-lattice reduction matching CPU lattice.cpp::plattice_reduce bit-for-bit.
SBN4_GPU_DEV void plattice_reduce_dev(uint32_t p, uint32_t rp, uint32_t W, uint32_t &out_a0, uint32_t &out_w_minus_a1,
                                      uint64_t &out_inc0, uint64_t &out_inc1, uint64_t &out_inc2) noexcept {
    uint32_t a0 = p, b0 = 0u;
    uint32_t a1 = rp, b1 = 1u;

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

    out_a0 = a0;
    out_w_minus_a1 = W - a1;
    out_inc0 = static_cast<uint64_t>(b0) * static_cast<uint64_t>(W) - static_cast<uint64_t>(a0);
    out_inc1 = static_cast<uint64_t>(b1) * static_cast<uint64_t>(W) + static_cast<uint64_t>(a1);
    out_inc2 = out_inc0 + out_inc1;
}

// Bit-exact match with CPU lattice.cpp::fast_log2_ge1 (zero libm calls!).
SBN4_GPU_DEV double fast_log2_ge1_dev(double v) noexcept {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    return static_cast<double>(static_cast<int64_t>(bits >> 52u) - 1023) +
           static_cast<double>(bits & ((1ull << 52u) - 1ull)) * (1.0 / 4503599627370496.0);
}

SBN4_GPU_DEV double eval_f_double_dev(const gnfs_gpu_poly_desc &P, double a, double b) noexcept {
    double fv = P.cd[P.deg];
    double bp = 1.0;
    for (uint32_t i = P.deg; i-- > 0u;) {
        bp *= b;
        fv = fv * a + P.cd[i] * bp;
    }
    return fv;
}

SBN4_GPU_DEV uint8_t quantize_thresh_dev(double log2_val, float fudge, float scale) noexcept {
    const double t = (log2_val - static_cast<double>(fudge)) * static_cast<double>(scale);
    if (t <= 1.0) return 1u;
    if (t >= 254.0) return 254u;
    return static_cast<uint8_t>(static_cast<int>(t + 0.5));
}

SBN4_GPU_DEV uint32_t decode_lp_lut_dev(const gnfs_gpu_lp_lut &lut, uint32_t rel_idx) noexcept {
    uint32_t lp = lut.base_lp;
    if (lut.cut[7] == 0xffffffffu) {
#pragma unroll
        for (uint32_t k = 0u; k < 7u; ++k) {
            lp += (rel_idx >= lut.cut[k]) ? 1u : 0u;
        }
    } else {
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            lp += (rel_idx >= lut.cut[k]) ? 1u : 0u;
        }
    }
    return lp;
}

// ============================================================================
// K0: Project small primes & Hensel prime powers into L_q + fused counter zeroing
// Grid: (gx, q_batch), Block: 256
// ============================================================================
SBN4_GPU_GLOBAL __launch_bounds__(256) void k0_proj_small_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, uint32_t num_regs,
    const uint32_t *__restrict__ s0_p, const uint32_t *__restrict__ s0_r, const uint64_t *__restrict__ s0_bm64,
    const uint8_t *__restrict__ s0_flags, uint32_t s0_total, uint32_t s0_stride, uint32_t *__restrict__ d_small0_rp,
    const uint32_t *__restrict__ s1_p, const uint32_t *__restrict__ s1_r, const uint64_t *__restrict__ s1_bm64,
    const uint8_t *__restrict__ s1_flags, uint32_t s1_total, uint32_t s1_stride, uint32_t *__restrict__ d_small1_rp,
    uint32_t *__restrict__ d_bkt0_len, uint32_t *__restrict__ d_bkt1_len, uint32_t *__restrict__ d_hdr) {
    const uint32_t sq_idx = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Fused zeroing of per-batch bucket lengths and slot header (zero separate memset_async!)
    if (blockIdx.x == 0u) {
        for (uint32_t r = threadIdx.x; r < num_regs; r += blockDim.x) {
            const size_t b = static_cast<size_t>(sq_idx) * num_regs + r;
            d_bkt0_len[b] = 0u;
            d_bkt1_len[b] = 0u;
        }
        if (sq_idx == 0u && threadIdx.x < 4u) d_hdr[threadIdx.x] = 0u;
    }

    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    if (idx < s0_total) {
        d_small0_rp[static_cast<size_t>(sq_idx) * s0_stride + idx] =
            project_ideal_dev(sq, s0_p[idx], s0_r[idx], s0_bm64[idx], (s0_flags[idx] & 1u) != 0u);
    }
    if (idx < s1_total) {
        d_small1_rp[static_cast<size_t>(sq_idx) * s1_stride + idx] =
            project_ideal_dev(sq, s1_p[idx], s1_r[idx], s1_bm64[idx], (s1_flags[idx] & 1u) != 0u);
    }
}

// ============================================================================
// K1a: Large-prime (p >= W) Franke-Kleinjung scatter with 12 KB LDS radix coalescing
// Used for compact 4-byte mode with num_regs <= 64 (c40..c105).
// Grid: (q_batch, gx) so heaviest low-prime WGs (x_cta=0) launch FIRST at t=0 across all sq!
// ============================================================================
template <uint32_t kMaxRegs, uint32_t kLCap>
SBN4_GPU_GLOBAL __launch_bounds__(256) void k1_scatter_large_lds_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ fb_p, const uint32_t *__restrict__ fb_r,
    const uint64_t *__restrict__ fb_bm64, uint32_t n_large, uint32_t W, uint32_t J, uint32_t B_reg, uint32_t num_regs,
    uint32_t bkt_cap, uint32_t *__restrict__ bkt_data, uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
    SBN4_GPU_SHARED uint32_t s_bkt[kMaxRegs][kLCap];
    SBN4_GPU_SHARED uint32_t s_cnt[kMaxRegs];
    SBN4_GPU_SHARED uint32_t s_gbase[kMaxRegs];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sq_idx = blockIdx.x;
    const uint32_t rel_idx = blockIdx.y * blockDim.x + tid;

    if (tid < num_regs) s_cnt[tid] = 0u;
    SBN4_GPU_SYNC();

    const uint64_t N_pts = static_cast<uint64_t>(W) * static_cast<uint64_t>(J);
    const uint32_t w_mask = W - 1u;
    const uint32_t reg_mask = B_reg - 1u;
    const uint32_t reg_shift = ctz32(B_reg);
    const uint64_t k_start = static_cast<uint64_t>(W >> 1u);

    uint32_t a0 = 0u, w_minus_a1 = 0u;
    uint64_t inc0 = 0ull, inc1 = 0ull, inc2 = 0ull;
    uint64_t k = k_start;
    bool alive = false;
    bool single_hit = false;
    uint64_t single_k = 0ull;

    if (rel_idx < n_large) {
        const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
        const uint32_t p = fb_p[rel_idx];
        const uint32_t r = fb_r[rel_idx];
        const uint64_t bm64 = fb_bm64[rel_idx];
        const uint32_t rp = project_ideal_dev(sq, p, r, bm64, false);
        if (rp < p) {
            if (rp == 0u) {
                const uint64_t k1 = static_cast<uint64_t>(W) + k_start;
                if (k1 < N_pts) {
                    single_hit = true;
                    single_k = k1;
                    alive = true;
                }
            } else {
                plattice_reduce_dev(p, rp, W, a0, w_minus_a1, inc0, inc1, inc2);
                alive = true;
            }
        }
    }

    const uint32_t hi_tag = rel_idx << 15u;
    constexpr uint32_t kHitsPerRound = (kMaxRegs >= 64u) ? 16u : 8u;

    while (SBN4_GPU_SYNC_OR(alive)) {
        if (alive) {
            if (single_hit) {
                const uint32_t reg = static_cast<uint32_t>(single_k >> reg_shift);
                const uint32_t off = static_cast<uint32_t>(single_k) & reg_mask;
                const uint32_t entry = hi_tag | off;
                const uint32_t ls = atomicAdd(&s_cnt[reg], 1u);
                if (ls < kLCap) {
                    s_bkt[reg][ls] = entry;
                } else {
                    const size_t b = static_cast<size_t>(sq_idx) * num_regs + reg;
                    const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
                    if (gp < bkt_cap)
                        bkt_data[b * bkt_cap + gp] = entry;
                    else
                        atomicAdd(&d_hdr[1], 1u);
                }
                alive = false;
            } else {
#pragma unroll 4
                for (uint32_t h = 0u; h < kHitsPerRound; ++h) {
                    const uint32_t x = static_cast<uint32_t>(k) & w_mask;
                    k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
                    if (k >= N_pts) {
                        alive = false;
                        break;
                    }
                    const uint32_t reg = static_cast<uint32_t>(k >> reg_shift);
                    const uint32_t off = static_cast<uint32_t>(k) & reg_mask;
                    const uint32_t entry = hi_tag | off;
                    const uint32_t ls = atomicAdd(&s_cnt[reg], 1u);
                    if (ls < kLCap) {
                        s_bkt[reg][ls] = entry;
                    } else {
                        const size_t b = static_cast<size_t>(sq_idx) * num_regs + reg;
                        const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
                        if (gp < bkt_cap)
                            bkt_data[b * bkt_cap + gp] = entry;
                        else
                            atomicAdd(&d_hdr[1], 1u);
                    }
                }
            }
        }

        SBN4_GPU_SYNC();
        if (tid < num_regs) {
            uint32_t c = s_cnt[tid];
            if (c > kLCap) c = kLCap;
            s_cnt[tid] = c;
            s_gbase[tid] = c ? atomicAdd(&bkt_len[static_cast<size_t>(sq_idx) * num_regs + tid], c) : 0u;
        }
        SBN4_GPU_SYNC();

        if constexpr (kMaxRegs <= 4u) {
            for (uint32_t r = 0u; r < num_regs; ++r) {
                const uint32_t c = s_cnt[r];
                if (c == 0u) continue;
                const uint32_t gb = s_gbase[r];
                uint32_t *__restrict__ dst = bkt_data + (static_cast<size_t>(sq_idx) * num_regs + r) * bkt_cap;
                uint32_t ovf_loc = 0u;
                for (uint32_t j = tid; j < c; j += 256u) {
                    const uint32_t pos = gb + j;
                    if (pos < bkt_cap)
                        dst[pos] = s_bkt[r][j];
                    else
                        ++ovf_loc;
                }
                if (ovf_loc) atomicAdd(&d_hdr[1], ovf_loc);
            }
        } else {
            for (uint32_t r = warp; r < num_regs; r += 8u) {
                const uint32_t c = s_cnt[r];
                if (c == 0u) continue;
                const uint32_t gb = s_gbase[r];
                uint32_t *__restrict__ dst = bkt_data + (static_cast<size_t>(sq_idx) * num_regs + r) * bkt_cap;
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
        }
        if constexpr (kMaxRegs <= 4u) {
            SBN4_GPU_SYNC();
            if (tid < num_regs) s_cnt[tid] = 0u;
        }
        SBN4_GPU_SYNC();
    }
}

// ============================================================================
// K1b: Direct global-atomic Franke-Kleinjung scatter (for num_regs > 64 or wide 8-byte FB > 131K)
// ============================================================================
template <bool kCompact4B>
SBN4_GPU_GLOBAL __launch_bounds__(256) void k1_scatter_large_direct_kernel(
    const gnfs_gpu_sq_desc *__restrict__ d_sq, const uint32_t *__restrict__ fb_p, const uint32_t *__restrict__ fb_r,
    const uint64_t *__restrict__ fb_bm64, const uint8_t *__restrict__ fb_lp, uint32_t n_large, uint32_t W, uint32_t J,
    uint32_t B_reg, uint32_t num_regs, uint32_t bkt_cap, uint32_t *__restrict__ bkt_data,
    uint32_t *__restrict__ bkt_p, uint32_t *__restrict__ bkt_len, uint32_t *__restrict__ d_hdr) {
    const uint32_t sq_idx = blockIdx.x;
    const uint32_t rel_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (rel_idx >= n_large) return;

    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    const uint32_t p = fb_p[rel_idx];
    const uint32_t r = fb_r[rel_idx];
    const uint64_t bm64 = fb_bm64[rel_idx];
    const uint32_t rp = project_ideal_dev(sq, p, r, bm64, false);
    if (rp >= p) return;

    const uint64_t N_pts = static_cast<uint64_t>(W) * static_cast<uint64_t>(J);
    const uint32_t w_mask = W - 1u;
    const uint32_t reg_mask = B_reg - 1u;
    const uint32_t reg_shift = ctz32(B_reg);
    const uint64_t k_start = static_cast<uint64_t>(W >> 1u);
    const uint32_t lp = kCompact4B ? 0u : static_cast<uint32_t>(fb_lp[rel_idx]);
    const uint32_t hi_tag = rel_idx << 15u;

    auto emit_hit = [&](uint64_t kk) noexcept {
        const uint32_t reg = static_cast<uint32_t>(kk >> reg_shift);
        const uint32_t off = static_cast<uint32_t>(kk) & reg_mask;
        const size_t b = static_cast<size_t>(sq_idx) * num_regs + reg;
        const uint32_t gp = atomicAdd(&bkt_len[b], 1u);
        if (gp < bkt_cap) {
            const size_t pos = b * bkt_cap + gp;
            if constexpr (kCompact4B) {
                bkt_data[pos] = hi_tag | off;
            } else {
                bkt_data[pos] = (off << 8u) | lp;
                bkt_p[pos] = p;
            }
        } else {
            atomicAdd(&d_hdr[1], 1u);
        }
    };

    if (rp == 0u) {
        const uint64_t k1 = static_cast<uint64_t>(W) + k_start;
        if (k1 < N_pts) emit_hit(k1);
        return;
    }

    uint32_t a0 = 0u, w_minus_a1 = 0u;
    uint64_t inc0 = 0ull, inc1 = 0ull, inc2 = 0ull;
    plattice_reduce_dev(p, rp, W, a0, w_minus_a1, inc0, inc1, inc2);

    uint64_t k = k_start;
    for (;;) {
        const uint32_t x = static_cast<uint32_t>(k) & w_mask;
        k += (x >= a0) ? inc0 : ((x < w_minus_a1) ? inc1 : inc2);
        if (k >= N_pts) break;
        emit_hit(k);
    }
}

// ============================================================================
// K2 helpers: Conflict-free Tier 0 (row-cooperative ds_add_u32) + Tier 1 (coalesced warp-chunked)
// + uint4 128-bit bucket drain + in-LDS factor recovery (512-thread WG = 16 waves/WGP!)
// ============================================================================
inline constexpr uint32_t kK2Threads = 512u;
inline constexpr uint32_t kK2Warps = kK2Threads >> 5u;

SBN4_GPU_DEV void sieve_tier0_and_tier1_dev(
    uint32_t *__restrict__ s_acc, uint32_t *__restrict__ s_tiny_p, uint32_t *__restrict__ s_tiny_rp,
    uint32_t *__restrict__ s_tiny_m32, uint8_t *__restrict__ s_tiny_lp, const uint32_t *__restrict__ small_p,
    const uint32_t *__restrict__ small_rp_row, const uint32_t *__restrict__ small_m32,
    const uint8_t *__restrict__ small_lp, uint32_t tiny_end, uint32_t small_total, uint32_t I, uint32_t W,
    uint32_t /*B_reg*/, uint32_t j_beg, uint32_t rows_in_reg, uint32_t skip_zero) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = W >> 1u;

    // ---- Tier 0: p < 64 (bank-conflict-free row-cooperative fire-and-forget ds_add_u32 / red.shared) ----
    const uint32_t n_tiny = (tiny_end <= kGnfsGpuMaxTiny) ? tiny_end : kGnfsGpuMaxTiny;
    if (tid < n_tiny) {
        s_tiny_p[tid] = small_p[tid];
        s_tiny_rp[tid] = small_rp_row[tid];
        s_tiny_m32[tid] = small_m32[tid];
        s_tiny_lp[tid] = small_lp[tid];
    }
    SBN4_GPU_SYNC();

    const uint32_t row_thr = kK2Threads / rows_in_reg;
    const uint32_t row_thr_shift = ctz32(row_thr);
    const uint32_t r_my = tid >> row_thr_shift;
    const uint32_t sub = tid & (row_thr - 1u);
    const uint32_t j_my = j_beg + r_my;
    const uint32_t row_base_my = r_my << I;
    const uint32_t w_base_my = row_base_my >> 2u;
    const uint32_t row_w = W >> 2u;
    const uint32_t skip_word = skip_zero >> 2u;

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
                    const uint32_t gw = w_base_my + w;
                    const uint32_t addv = (gw == skip_word) ? (lp * 0x01010100u) : lp4;
                    gpu::prim::lds_add_u32_noret(&s_acc[gw], addv);
                }
            }
        } else if (p == 2u) {
            const uint32_t x0 = (j_my * rp + half_w) & 1u;
            const uint32_t lp2 = (x0 == 0u) ? (lp | (lp << 16u)) : ((lp << 8u) | (lp << 24u));
            for (uint32_t w = sub; w < row_w; w += row_thr) {
                const uint32_t gw = w_base_my + w;
                const uint32_t addv = (gw == skip_word && x0 == 0u) ? (lp << 16u) : lp2;
                gpu::prim::lds_add_u32_noret(&s_acc[gw], addv);
            }
        } else {
            const uint32_t x0 = fast_mod32_any(j_my * rp + half_w, p, m32);
            const uint32_t step = p << row_thr_shift;
            for (uint32_t x = x0 + sub * p; x < W; x += step) {
                const uint32_t off = row_base_my + x;
                if (off != skip_zero) {
                    gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                }
            }
        }
    }

    // ---- Tier 1: 64 <= p < small_cut (coalesced warp-chunked incremental row-stepping; no barrier needed after Tier 0!) ----
    const uint32_t t1_beg = n_tiny;
    if (small_total > t1_beg) {
        const uint32_t n_t1 = small_total - t1_beg;
        const uint32_t p_chunks = (n_t1 + 31u) >> 5u;
        const uint32_t r_chunks = (n_t1 < 512u && rows_in_reg >= 16u) ? 4u
                                                                       : ((n_t1 < 1024u && rows_in_reg >= 8u) ? 2u : 1u);
        const uint32_t r_per_chunk = rows_in_reg / r_chunks;
        const uint32_t total_tasks = p_chunks * r_chunks;

        for (uint32_t task = warp; task < total_tasks; task += kK2Warps) {
            const uint32_t pc = task / r_chunks;
            const uint32_t rc = task - pc * r_chunks;
            const uint32_t idx = t1_beg + (pc << 5u) + lane;
            if (idx >= small_total) continue;
            const uint32_t rp = small_rp_row[idx];
            if (rp == kGnfsGpuDisabledRp) continue;

            const uint32_t p = small_p[idx];
            const uint32_t m32 = small_m32[idx];
            const uint32_t lp = static_cast<uint32_t>(small_lp[idx]);
            const uint32_t r_lo = rc * r_per_chunk;
            const uint32_t r_hi = r_lo + r_per_chunk;

            if (rp == p) {
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    if (fast_mod32_any(j_beg + r, p, m32) == 0u) {
                        const uint32_t row_w0 = (r << I) >> 2u;
                        const uint32_t row_w1 = row_w0 + (W >> 2u);
                        const uint32_t lp4 = lp * 0x01010101u;
                        for (uint32_t w = row_w0; w < row_w1; ++w) {
                            const uint32_t addv = (w == skip_word) ? (lp * 0x01010100u) : lp4;
                            gpu::prim::lds_add_u32_noret(&s_acc[w], addv);
                        }
                    }
                }
            } else if (p >= W) {
                // At most 1 hit per row (zero inner loop, warp-uniform since small_p is sorted by p!)
                const uint32_t j0 = j_beg + r_lo;
                uint32_t x0 = fast_mod32_any(j0 * rp + half_w, p, m32);
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    if (x0 < W) {
                        const uint32_t off = (r << I) + x0;
                        if (off != skip_zero) {
                            gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                        }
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
                        if (off != skip_zero) {
                            gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
                        }
                    }
                    x0 += rp;
                    if (x0 >= p) x0 -= p;
                }
            }
        }
    }
}

template <bool kCompact4B>
SBN4_GPU_DEV void drain_bucket_dev(uint32_t *__restrict__ s_acc, const uint32_t *__restrict__ bkt_base, uint32_t len,
                                   const gnfs_gpu_lp_lut &lut) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t n4 = len >> 2u;
    const uint4 *__restrict__ bkt4 = reinterpret_cast<const uint4 *>(bkt_base);

    auto add_entry = [&](uint32_t entry) noexcept {
        uint32_t off, lp;
        if constexpr (kCompact4B) {
            off = entry & 0x7fffu;
            lp = decode_lp_lut_dev(lut, entry >> 15u);
        } else {
            off = entry >> 8u;
            lp = entry & 0xffu;
        }
        gpu::prim::lds_add_u32_noret(&s_acc[off >> 2u], lp << ((off & 3u) << 3u));
    };

    for (uint32_t k = tid; k < n4; k += kK2Threads) {
        const uint4 v = bkt4[k];
        add_entry(v.x);
        add_entry(v.y);
        add_entry(v.z);
        add_entry(v.w);
    }
    const uint32_t tail = (n4 << 2u) + tid;
    if (tail < len) add_entry(bkt_base[tail]);
}

template <bool kCompact4B>
SBN4_GPU_DEV void recover_side_factors_dev(
    const uint32_t *__restrict__ s_bm, const uint8_t *__restrict__ s_slot, const uint16_t *__restrict__ s_surv_off,
    uint32_t *__restrict__ s_fac_cnt, uint32_t writable, uint32_t gbase, const uint32_t *__restrict__ bkt_base,
    const uint32_t *__restrict__ bkt_p_base, uint32_t bkt_len, const uint32_t *__restrict__ large_p,
    const uint32_t *__restrict__ small_p, const uint32_t *__restrict__ small_rp_row,
    const uint32_t *__restrict__ small_m32, uint32_t rec_beg, uint32_t rec_end, uint32_t I, uint32_t W, uint32_t j_beg,
    uint32_t *__restrict__ d_surv_p) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t half_w = W >> 1u;
    const uint32_t w_mask = W - 1u;

    // 1. Large primes from this region's bucket via 4 KB L1/LDS survivor bitmap (99.95% reject in 1 cycle!)
    auto check_bkt_entry = [&](uint32_t pos, uint32_t entry) noexcept {
        const uint32_t off = kCompact4B ? (entry & 0x7fffu) : (entry >> 8u);
        if ((s_bm[off >> 5u] & (1u << (off & 31u))) != 0u) {
            const uint32_t slot = static_cast<uint32_t>(s_slot[off]);
            if (slot < writable) {
                const uint32_t p = kCompact4B ? large_p[entry >> 15u] : bkt_p_base[pos];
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
        check_bkt_entry(base + 0u, v.x);
        check_bkt_entry(base + 1u, v.y);
        check_bkt_entry(base + 2u, v.z);
        check_bkt_entry(base + 3u, v.w);
    }
    const uint32_t tail = (n4 << 2u) + tid;
    if (tail < bkt_len) check_bkt_entry(tail, bkt_base[tail]);

    // 2. Small primes 61 < p < W (`[rec_beg .. rec_end)`): direct zero-division Barrett check on `writable` survivors!
    for (uint32_t idx = rec_beg + tid; idx < rec_end; idx += kK2Threads) {
        const uint32_t rp = small_rp_row[idx];
        if (rp == kGnfsGpuDisabledRp) continue;
        const uint32_t p = small_p[idx];
        const uint32_t m32 = small_m32[idx];
        for (uint32_t s = 0u; s < writable; ++s) {
            const uint32_t off = static_cast<uint32_t>(s_surv_off[s]);
            const uint32_t j = j_beg + (off >> I);
            bool hit = false;
            if (rp == p) {
                hit = (fast_mod32_any(j, p, m32) == 0u);
            } else {
                const uint32_t x = off & w_mask;
                const uint32_t rhs = fast_mod32_any(j * rp + half_w, p, m32);
                const uint32_t lhs = (x < p) ? x : fast_mod32_any(x, p, m32);
                hit = (lhs == rhs);
            }
            if (hit) {
                const uint32_t fi = atomicAdd(&s_fac_cnt[s], 1u);
                if (fi < kGnfsGpuMaxSurvFacs) {
                    d_surv_p[static_cast<size_t>(gbase + s) * kGnfsGpuMaxSurvFacs + fi] = p;
                }
            }
        }
    }
}

// ============================================================================
// K2: 32 KB LDS 3-way-reused region sieve + rational-first early-exit + in-LDS factor recovery
// Grid: (num_regs, q_batch), Block: 512 (16 waves/WGP = 4 waves/SIMD on RDNA 3.5 & 16 warps/SM on Ada!)
// ============================================================================
template <bool kCompact0, bool kCompact1>
SBN4_GPU_GLOBAL __launch_bounds__(kK2Threads) void k2_sieve_region_kernel(
    gnfs_gpu_poly_desc P, gnfs_gpu_lp_lut lut0, gnfs_gpu_lp_lut lut1,
    const gnfs_gpu_sq_desc *__restrict__ d_sq,
    const uint32_t *__restrict__ s0_p, const uint32_t *__restrict__ s0_rp, const uint32_t *__restrict__ s0_m32,
    const uint8_t *__restrict__ s0_lp, uint32_t s0_tiny, uint32_t s0_rec, uint32_t s0_total, uint32_t s0_stride,
    const uint32_t *__restrict__ l0_p,
    const uint32_t *__restrict__ s1_p, const uint32_t *__restrict__ s1_rp, const uint32_t *__restrict__ s1_m32,
    const uint8_t *__restrict__ s1_lp, uint32_t s1_tiny, uint32_t s1_rec, uint32_t s1_total, uint32_t s1_stride,
    const uint32_t *__restrict__ l1_p,
    const uint32_t *__restrict__ bkt0_data, const uint32_t *__restrict__ bkt0_p, const uint32_t *__restrict__ bkt0_len,
    uint32_t bkt0_cap,
    const uint32_t *__restrict__ bkt1_data, const uint32_t *__restrict__ bkt1_p, const uint32_t *__restrict__ bkt1_len,
    uint32_t bkt1_cap,
    uint32_t I, uint32_t W, uint32_t B_reg, uint32_t rows_in_reg, uint32_t num_regs,
    float log_scale0, float log_scale1, float fudge0, float fudge1,
    uint32_t *__restrict__ d_hdr, gnfs_gpu_surv_rec *__restrict__ d_surv_recs, uint32_t *__restrict__ d_surv_rat_p,
    uint32_t *__restrict__ d_surv_alg_p, uint32_t surv_cap) {
    SBN4_GPU_SHARED uint32_t s_acc[8192];
    SBN4_GPU_SHARED uint32_t s_bm[1024];
    SBN4_GPU_SHARED uint8_t s_thresh[1024];
    SBN4_GPU_SHARED uint16_t s_surv_off[kGnfsGpuMaxRegSurv + 1u];
    SBN4_GPU_SHARED uint32_t s_tiny_p[kGnfsGpuMaxTiny];
    SBN4_GPU_SHARED uint32_t s_tiny_rp[kGnfsGpuMaxTiny];
    SBN4_GPU_SHARED uint32_t s_tiny_m32[kGnfsGpuMaxTiny];
    SBN4_GPU_SHARED uint8_t s_tiny_lp[kGnfsGpuMaxTiny];
    SBN4_GPU_SHARED uint32_t s_fac_cnt[kGnfsGpuMaxRegSurv + 1u];
    SBN4_GPU_SHARED uint32_t s_surv_cnt;
    SBN4_GPU_SHARED uint32_t s_surv_base;
    SBN4_GPU_SHARED uint32_t s_seg_hi;

    const uint32_t tid = threadIdx.x;
    const uint32_t reg = blockIdx.x;
    const uint32_t sq_idx = blockIdx.y;
    const uint32_t j_beg = reg * rows_in_reg;
    const uint32_t skip_zero = (j_beg == 0u) ? (W >> 1u) : 0xffffffffu;
    const uint32_t acc_words = B_reg >> 2u;
    const uint32_t num_segs = B_reg >> 5u;
    const uint32_t w_segs_shift = I - 5u;
    const uint32_t w_segs_mask = (W >> 5u) - 1u;
    const int32_t i_half = static_cast<int32_t>(W >> 1u);

    const gnfs_gpu_sq_desc sq = d_sq[sq_idx];
    const double a0d = static_cast<double>(sq.a0), b0d = static_cast<double>(sq.b0);
    const double a1d = static_cast<double>(sq.a1), b1d = static_cast<double>(sq.b1);

    // ========================================================================
    // PHASE 1: Rational Side Sieve (s_acc = rational accumulators)
    // ========================================================================
    for (uint32_t w = tid; w < acc_words; w += kK2Threads) s_acc[w] = 0u;
    for (uint32_t seg = tid; seg < num_segs; seg += kK2Threads) {
        const uint32_t r = seg >> w_segs_shift;
        const uint32_t x = (seg & w_segs_mask) << 5u;
        const double jd = static_cast<double>(j_beg + r);
        const double base_a = jd * a1d, base_b = jd * b1d;
        const double i0 = static_cast<double>(static_cast<int32_t>(x) - i_half);
        const double i1 = i0 + 31.0;
        const double im = i0 + 15.5;
        const double gl = P.g1_d * (base_a + i0 * a0d) - P.g0_d * (base_b + i0 * b0d);
        const double gm = P.g1_d * (base_a + im * a0d) - P.g0_d * (base_b + im * b0d);
        const double gr = P.g1_d * (base_a + i1 * a0d) - P.g0_d * (base_b + i1 * b0d);
        double log_g = fast_log2_ge1_dev(fabs(gm) + 1.0);
        const double g_min = fmin(fabs(gl), fabs(gr));
        if ((gl <= 0.0 && gr >= 0.0) || (gl >= 0.0 && gr <= 0.0)) {
            log_g = fast_log2_ge1_dev(g_min + 1.0) - 6.0;
        } else {
            const double lmin = fast_log2_ge1_dev(g_min + 1.0);
            if (lmin < log_g) log_g = lmin;
        }
        s_thresh[seg] = quantize_thresh_dev(log_g, fudge0, log_scale0);
    }

    const uint32_t *__restrict__ s0_rp_row = s0_rp + static_cast<size_t>(sq_idx) * s0_stride;
    sieve_tier0_and_tier1_dev(s_acc, s_tiny_p, s_tiny_rp, s_tiny_m32, s_tiny_lp, s0_p, s0_rp_row, s0_m32, s0_lp,
                              s0_tiny, s0_total, I, W, B_reg, j_beg, rows_in_reg, skip_zero);

    const size_t b_idx = static_cast<size_t>(sq_idx) * num_regs + reg;
    uint32_t len0 = bkt0_len[b_idx];
    if (len0 > bkt0_cap) len0 = bkt0_cap;
    const uint32_t *__restrict__ bkt0_base = bkt0_data + b_idx * bkt0_cap;
    drain_bucket_dev<kCompact0>(s_acc, bkt0_base, len0, lut0);
    SBN4_GPU_SYNC();

    // Bank-conflict-free shfl_xor32 rational scan (1 word/lane -> 32 distinct banks!) + EARLY-EXIT!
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
    for (uint32_t seg = num_segs + tid; seg < 1024u; seg += kK2Threads) s_bm[seg] = 0u;
    if (!SBN4_GPU_SYNC_OR(any_rat != 0u)) return;

    // ========================================================================
    // PHASE 2: Algebraic Side Sieve (REUSING 32 KB `s_acc`!)
    // ========================================================================
    for (uint32_t w = tid; w < acc_words; w += kK2Threads) s_acc[w] = 0u;
    // Compute algebraic FP64 thresholds ONLY for segments with >= 1 rational survivor!
    for (uint32_t seg = tid; seg < num_segs; seg += kK2Threads) {
        if (s_bm[seg] != 0u) {
            const uint32_t r = seg >> w_segs_shift;
            const uint32_t x = (seg & w_segs_mask) << 5u;
            const double jd = static_cast<double>(j_beg + r);
            const double base_a = jd * a1d, base_b = jd * b1d;
            const double i0 = static_cast<double>(static_cast<int32_t>(x) - i_half);
            const double i1 = i0 + 31.0;
            const double im = i0 + 15.5;
            const double fl = eval_f_double_dev(P, base_a + i0 * a0d, base_b + i0 * b0d);
            const double fm = eval_f_double_dev(P, base_a + im * a0d, base_b + im * b0d);
            const double fr = eval_f_double_dev(P, base_a + i1 * a0d, base_b + i1 * b0d);
            double log_f = fast_log2_ge1_dev(fabs(fm) + 1.0) - sq.log2_q;
            if ((fl <= 0.0 && fr >= 0.0) || (fl >= 0.0 && fr <= 0.0) || (fl <= 0.0 && fm >= 0.0) ||
                (fl >= 0.0 && fm <= 0.0) || (fm <= 0.0 && fr >= 0.0) || (fm >= 0.0 && fr <= 0.0)) {
                const double f_min = fmin(fabs(fl), fmin(fabs(fm), fabs(fr)));
                log_f = fast_log2_ge1_dev(f_min + 1.0) - sq.log2_q - 8.0;
            } else {
                const double f_min = fmin(fabs(fl), fabs(fr));
                const double lmin = fast_log2_ge1_dev(f_min + 1.0) - sq.log2_q;
                if (lmin < log_f) log_f = lmin;
            }
            s_thresh[seg] = quantize_thresh_dev(log_f, fudge1, log_scale1);
        }
    }

    const uint32_t *__restrict__ s1_rp_row = s1_rp + static_cast<size_t>(sq_idx) * s1_stride;
    sieve_tier0_and_tier1_dev(s_acc, s_tiny_p, s_tiny_rp, s_tiny_m32, s_tiny_lp, s1_p, s1_rp_row, s1_m32, s1_lp,
                              s1_tiny, s1_total, I, W, B_reg, j_beg, rows_in_reg, skip_zero);

    uint32_t len1 = bkt1_len[b_idx];
    if (len1 > bkt1_cap) len1 = bkt1_cap;
    const uint32_t *__restrict__ bkt1_base = bkt1_data + b_idx * bkt1_cap;
    drain_bucket_dev<kCompact1>(s_acc, bkt1_base, len1, lut1);

    if (tid == 0u) s_surv_cnt = 0u;
    SBN4_GPU_SYNC();

    // Test ONLY rational-surviving bits against algebraic threshold + exact gcd(|i|, j) == 1!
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
                if (slot < kGnfsGpuMaxRegSurv) {
                    s_surv_off[slot] = static_cast<uint16_t>(off);
                }
                bm_new |= (1u << bit);
            }
        }
        s_bm[seg] = bm_new;
    }
    SBN4_GPU_SYNC();

    const uint32_t total_surv = s_surv_cnt;
    if (total_surv == 0u) return;

    // ========================================================================
    // PHASE 3: In-LDS Exact Factor Recovery (ZERO Bucket DMA, UNLIMITED survivors/reg!)
    // ========================================================================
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

    auto recover_and_emit_chunk = [&](uint32_t chunk_n, uint32_t gbase, uint32_t writable) noexcept {
        if (tid < chunk_n) {
            s_slot[s_surv_off[tid]] = static_cast<uint8_t>(tid);
            if (tid < writable) s_fac_cnt[tid] = 0u;
        }
        SBN4_GPU_SYNC();

        recover_side_factors_dev<kCompact0>(s_bm, s_slot, s_surv_off, s_fac_cnt, writable, gbase, bkt0_base,
                                            bkt0_p_base, len0, l0_p, s0_p, s0_rp_row, s0_m32, s0_tiny, s0_rec, I, W,
                                            j_beg, d_surv_rat_p);
        SBN4_GPU_SYNC();

        uint32_t my_rat_cnt = 0u;
        if (tid < writable) {
            my_rat_cnt = s_fac_cnt[tid];
            if (my_rat_cnt > kGnfsGpuMaxSurvFacs) my_rat_cnt = kGnfsGpuMaxSurvFacs;
            s_fac_cnt[tid] = 0u;
        }
        SBN4_GPU_SYNC();

        recover_side_factors_dev<kCompact1>(s_bm, s_slot, s_surv_off, s_fac_cnt, writable, gbase, bkt1_base,
                                            bkt1_p_base, len1, l1_p, s1_p, s1_rp_row, s1_m32, s1_tiny, s1_rec, I, W,
                                            j_beg, d_surv_alg_p);
        SBN4_GPU_SYNC();

        if (tid < writable) {
            uint32_t my_alg_cnt = s_fac_cnt[tid];
            if (my_alg_cnt > kGnfsGpuMaxSurvFacs) my_alg_cnt = kGnfsGpuMaxSurvFacs;
            gnfs_gpu_surv_rec rec{};
            rec.sq_idx = static_cast<uint16_t>(sq_idx);
            rec.reg_idx = static_cast<uint16_t>(reg);
            rec.off = s_surv_off[tid];
            rec.rat_cnt = static_cast<uint8_t>(my_rat_cnt);
            rec.alg_cnt = static_cast<uint8_t>(my_alg_cnt);
            d_surv_recs[gbase + tid] = rec;
        }
    };

    if (total_surv <= kGnfsGpuMaxRegSurv) {
        // Fast 1-pass path (100% of regions for c70..RSA-150; zero s_acc memset!)
        recover_and_emit_chunk(total_surv, gbase_all, total_writable);
        return;
    }

    // Multi-chunk path for high-density small-N regions (> 255 survivors/region, up to 32768, 0 extra LDS!):
    // Fill `s_slot[0..B_reg)` with sentinel 255 (`0xff`) so inactive chunks are ignored automatically.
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
                if (slot < kGnfsGpuMaxRegSurv) s_surv_off[slot] = static_cast<uint16_t>((seg << 5u) + bit);
            }
        }
        SBN4_GPU_SYNC();

        const uint32_t chunk_n = s_surv_cnt;
        if (chunk_n > 0u) {
            const uint32_t rem_w = total_writable - done_surv;
            const uint32_t chunk_w = (chunk_n <= rem_w) ? chunk_n : rem_w;
            recover_and_emit_chunk(chunk_n, gbase_all + done_surv, chunk_w);
            SBN4_GPU_SYNC();
            if (tid < chunk_n) s_slot[s_surv_off[tid]] = 255u;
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
                    fb.side[0].d_small_p, fb.side[0].d_small_r, fb.side[0].d_small_bm64, fb.side[0].d_small_flags,
                    fb.side[0].small_total, fb.side[0].small_stride, bt.d_small0_rp, fb.side[1].d_small_p,
                    fb.side[1].d_small_r, fb.side[1].d_small_bm64, fb.side[1].d_small_flags, fb.side[1].small_total,
                    fb.side[1].small_stride, bt.d_small1_rp, bt.d_bkt0_len, bt.d_bkt1_len, bt.d_hdr);
    return check_launch_status();
}

status op_scatter_large(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, uint32_t side,
                        gpu::stream_t st) noexcept {
    if (bt.q_batch == 0u || side > 1u) return ok_status();
    const gnfs_gpu_side_fb_dev &sf = fb.side[side];
    if (sf.n_large == 0u) return ok_status();

    uint32_t *bkt_data = (side == 0u) ? bt.d_bkt0_data : bt.d_bkt1_data;
    uint32_t *bkt_p = (side == 0u) ? bt.d_bkt0_p : bt.d_bkt1_p;
    uint32_t *bkt_len = (side == 0u) ? bt.d_bkt0_len : bt.d_bkt1_len;
    const uint32_t bkt_cap = (side == 0u) ? bt.bkt0_cap : bt.bkt1_cap;

    const uint32_t gx = (sf.n_large + 255u) >> 8u;
    const dim3 grid(bt.q_batch, gx, 1u);
    const dim3 block(256u, 1u, 1u);
    const auto nst = static_cast<native_stream_t>(st);

    if (sf.compact_4b && bt.num_regs <= 4u) {
        SBN4_GPU_LAUNCH_T2(k1_scatter_large_lds_kernel, 4u, 768u, grid, block, 0u, nst, bt.d_sq, sf.d_large_p,
                           sf.d_large_r, sf.d_large_bm64, sf.n_large, bt.W, bt.J, bt.B_reg, bt.num_regs, bkt_cap,
                           bkt_data, bkt_len, bt.d_hdr);
    } else if (sf.compact_4b && bt.num_regs <= 16u) {
        SBN4_GPU_LAUNCH_T2(k1_scatter_large_lds_kernel, 16u, 192u, grid, block, 0u, nst, bt.d_sq, sf.d_large_p,
                           sf.d_large_r, sf.d_large_bm64, sf.n_large, bt.W, bt.J, bt.B_reg, bt.num_regs, bkt_cap,
                           bkt_data, bkt_len, bt.d_hdr);
    } else if (sf.compact_4b && bt.num_regs <= 64u) {
        SBN4_GPU_LAUNCH_T2(k1_scatter_large_lds_kernel, 64u, 64u, grid, block, 0u, nst, bt.d_sq, sf.d_large_p,
                           sf.d_large_r, sf.d_large_bm64, sf.n_large, bt.W, bt.J, bt.B_reg, bt.num_regs, bkt_cap,
                           bkt_data, bkt_len, bt.d_hdr);
    } else if (sf.compact_4b) {
        SBN4_GPU_LAUNCH_T(k1_scatter_large_direct_kernel<true>, grid, block, 0u, nst, bt.d_sq, sf.d_large_p,
                          sf.d_large_r, sf.d_large_bm64, sf.d_large_lp, sf.n_large, bt.W, bt.J, bt.B_reg, bt.num_regs,
                          bkt_cap, bkt_data, bkt_p, bkt_len, bt.d_hdr);
    } else {
        SBN4_GPU_LAUNCH_T(k1_scatter_large_direct_kernel<false>, grid, block, 0u, nst, bt.d_sq, sf.d_large_p,
                          sf.d_large_r, sf.d_large_bm64, sf.d_large_lp, sf.n_large, bt.W, bt.J, bt.B_reg, bt.num_regs,
                          bkt_cap, bkt_data, bkt_p, bkt_len, bt.d_hdr);
    }
    return check_launch_status();
}

status op_sieve_region(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept {
    if (bt.q_batch == 0u || bt.num_regs == 0u) return ok_status();
    const dim3 grid(bt.num_regs, bt.q_batch, 1u);
    const dim3 block(kK2Threads, 1u, 1u);
    const auto nst = static_cast<native_stream_t>(st);

    const bool c0 = fb.side[0].compact_4b;
    const bool c1 = fb.side[1].compact_4b;

#define LAUNCH_K2(C0, C1)                                                                                         \
    SBN4_GPU_LAUNCH_T2(k2_sieve_region_kernel, C0, C1, grid, block, 0u, nst, fb.poly, fb.side[0].lp_lut,          \
                       fb.side[1].lp_lut, bt.d_sq, fb.side[0].d_small_p, bt.d_small0_rp, fb.side[0].d_small_m32,  \
                       fb.side[0].d_small_lp, fb.side[0].tiny_end, fb.side[0].rec_end, fb.side[0].small_total,    \
                       fb.side[0].small_stride, fb.side[0].d_large_p, fb.side[1].d_small_p, bt.d_small1_rp,       \
                       fb.side[1].d_small_m32, fb.side[1].d_small_lp, fb.side[1].tiny_end, fb.side[1].rec_end,    \
                       fb.side[1].small_total, fb.side[1].small_stride, fb.side[1].d_large_p, bt.d_bkt0_data,     \
                       bt.d_bkt0_p, bt.d_bkt0_len, bt.bkt0_cap, bt.d_bkt1_data, bt.d_bkt1_p, bt.d_bkt1_len,       \
                       bt.bkt1_cap, bt.I, bt.W, bt.B_reg, bt.rows_in_reg, bt.num_regs, fb.log_scale0,             \
                       fb.log_scale1, bt.fudge0, bt.fudge1, bt.d_hdr, bt.d_surv_recs, bt.d_surv_rat_p,            \
                       bt.d_surv_alg_p, bt.surv_cap)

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
