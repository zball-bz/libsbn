// SPDX-License-Identifier: LGPL-3.0-or-later
// Target-agnostic GPU GNFS special-q lattice sieve kernel ABI and Level-2 operator dispatch table.
// Safe to include in BOTH device translation units (*.gpu.cpp compiled for AMDGCN/NVPTX) and host C++.
#pragma once
#include "common/status.hpp"
#include "gpu/runtime.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

inline constexpr uint32_t kGnfsGpuMaxSurvFacs = 48u;
inline constexpr uint32_t kGnfsGpuMaxRegSurv = 255u;
inline constexpr uint32_t kGnfsGpuMaxTiny = 160u;
inline constexpr uint32_t kGnfsGpuDisabledRp = 0xffffffffu;

// Compact by-value polynomial descriptor passed directly in kernel constant/SGPR args (zero global loads!).
struct gnfs_gpu_poly_desc {
    double cd[8]{};
    double g0_d = 0.0;
    double g1_d = 0.0;
    uint32_t deg = 0;
    uint32_t pad = 0;
};

// Fixed 64-byte ABI descriptor for one Gauss-reduced special-q ideal lattice L_q.
struct gnfs_gpu_sq_desc {
    uint64_t q = 0;
    uint64_t rq = 0;
    int64_t a0 = 0;
    int64_t b0 = 0;
    int64_t a1 = 0;
    int64_t b1 = 0;
    double log2_q = 0.0;
    uint64_t pad = 0;
};
static_assert(sizeof(gnfs_gpu_sq_desc) == 64u, "gnfs_gpu_sq_desc must be 64 bytes");

// Monotone logp lookup table for compact 4-byte bucket encoding `(rel_idx << 15) | (off & 0x7fff)`.
// Decodes exact `logp` in registers with ZERO global memory loads across 17 logp steps (up to 65536x prime ratio).
struct gnfs_gpu_lp_lut {
    uint32_t base_lp = 0;
    uint32_t cut[16]{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
                     0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
                     0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
};

// Device-resident per-side Factor Base tables uploaded ONCE per polynomial:
//   Small entries are partitioned into 3 contiguous slices:
//     [0 .. tiny_end)         : primes & prime powers < 64 (Tier 0, stripped on CPU via tiny super-mod)
//     [tiny_end .. rec_end)   : real FB primes 64 <= p < W (Tier 1 + Phase 3 factor recovery)
//     [rec_end .. small_total): prime powers 64 <= p^k < W for p <= 29 (Tier 1 only, no factor recovery)
//   Large entries [0 .. n_large): FB primes p >= W sorted ascending by (p, r).
struct gnfs_gpu_side_fb_dev {
    uint32_t tiny_end = 0;
    uint32_t rec_end = 0;
    uint32_t small_total = 0;
    uint32_t small_stride = 0;
    uint32_t n_large = 0;
    bool compact_4b = true;
    gnfs_gpu_lp_lut lp_lut{};

    // Small primes + pre-lifted prime powers
    uint32_t *d_small_p = nullptr;
    uint32_t *d_small_r = nullptr;
    uint32_t *d_small_m32 = nullptr;   // floor((2^32 - 1) / p)
    uint64_t *d_small_bm64 = nullptr;  // floor((2^64 - 1) / p)
    uint8_t *d_small_lp = nullptr;
    uint8_t *d_small_flags = nullptr;  // bit 0 = is_prime_power

    // Large primes (p >= W)
    uint32_t *d_large_p = nullptr;
    uint32_t *d_large_r = nullptr;
    uint64_t *d_large_bm64 = nullptr;
    uint8_t *d_large_lp = nullptr;
};

struct gnfs_gpu_fb_dev {
    gnfs_gpu_side_fb_dev side[2]{};
    gnfs_gpu_poly_desc poly{};
    float log_scale0 = 1.0f;
    float log_scale1 = 1.0f;
};

// Compact 8-byte two-sided survivor emitted by K2 into pinned/unified DMA ring.
struct gnfs_gpu_surv_rec {
    uint16_t sq_idx;
    uint16_t reg_idx;
    uint16_t off;
    uint8_t rat_cnt;
    uint8_t alg_cnt;
};
static_assert(sizeof(gnfs_gpu_surv_rec) == 8u, "gnfs_gpu_surv_rec must be 8 bytes");

// Header counters per batch slot:
//   hdr[0] = total survivors written (capped at surv_cap)
//   hdr[1] = bucket overflow count (K1)
//   hdr[2] = per-region survivor overflow count (> kGnfsGpuMaxRegSurv)
//   hdr[3] = global batch survivor overflow count (> surv_cap)
struct gnfs_gpu_batch_dev {
    uint32_t I = 10u;
    uint32_t W = 1024u;
    uint32_t J = 512u;
    uint32_t B_reg = 32768u;
    uint32_t rows_in_reg = 32u;
    uint32_t num_regs = 16u;
    uint32_t q_batch = 32u;
    uint32_t bkt0_cap = 0u;
    uint32_t bkt1_cap = 0u;
    float fudge0 = 40.0f;
    float fudge1 = 40.0f;

    const gnfs_gpu_sq_desc *d_sq = nullptr;  // [q_batch]
    uint32_t *d_small0_rp = nullptr;         // [q_batch * side[0].small_stride]
    uint32_t *d_small1_rp = nullptr;         // [q_batch * side[1].small_stride]
    uint32_t *d_bkt0_data = nullptr;         // [q_batch * num_regs * bkt0_cap]
    uint32_t *d_bkt0_p = nullptr;            // [q_batch * num_regs * bkt0_cap] (nullptr if compact_4b)
    uint32_t *d_bkt0_len = nullptr;          // [q_batch * num_regs]
    uint32_t *d_bkt1_data = nullptr;         // [q_batch * num_regs * bkt1_cap]
    uint32_t *d_bkt1_p = nullptr;            // [q_batch * num_regs * bkt1_cap] (nullptr if compact_4b)
    uint32_t *d_bkt1_len = nullptr;          // [q_batch * num_regs]

    // Active double-buffered output slot
    uint32_t *d_hdr = nullptr;               // [4]
    gnfs_gpu_surv_rec *d_surv_recs = nullptr;// [surv_cap]
    uint32_t *d_surv_rat_p = nullptr;        // [surv_cap * kGnfsGpuMaxSurvFacs]
    uint32_t *d_surv_alg_p = nullptr;        // [surv_cap * kGnfsGpuMaxSurvFacs]
    uint32_t surv_cap = 0u;
};

struct gnfs_gpu_ops {
    status (*proj_small)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept = nullptr;
    status (*scatter_large)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, uint32_t side,
                            gpu::stream_t st) noexcept = nullptr;
    status (*sieve_region)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept = nullptr;
};

gnfs_gpu_ops gnfs_gpu_default_ops(const gpu::device_info &info) noexcept;

}  // namespace sbn4::factor::gnfs
