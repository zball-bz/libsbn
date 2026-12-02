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
inline constexpr uint32_t kGnfsGpuMaxTiny = 224u;
inline constexpr uint32_t kGnfsGpuDisabledRp = 0xffffffffu;
inline constexpr uint16_t kGnfsGpuDisabledSmallRp = 0xffffu;
inline constexpr uint32_t kGnfsGpuRegBytes = 16384u;  // 16 KB regions -> 21.3 KB K2 LDS (3 WGs/CU on RDNA3.5, 4 CTAs/SM on Ada)!
inline constexpr uint32_t kGnfsGpuMaxSlices = 16u;    // up to 16 * 65535 = 1.04M large primes/side (c40..RSA-150+) in 4B!

// Compact by-value skew-balanced FP32 polynomial descriptor (zero FP64 in K2, zero overflow to RSA-500!).
struct gnfs_gpu_poly_desc {
    float cf[8]{};         // cd[i] * 2^{i * k_skew - alg_c_shift}  (max |cf[i]| in [0.5, 1.0])
    float g0_f = 0.0f;     // g0_d * 2^{-rat_c_shift}
    float g1_f = 0.0f;     // g1_d * 2^{k_skew - rat_c_shift}
    float alg_c_shift = 0.0f;
    float rat_c_shift = 0.0f;
    uint32_t deg = 0;
    int32_t k_skew = 0;
};

// Exact fixed-limb polynomial descriptor for GPU K3a/K3b survivor pre-filter & compact packing.
// Covers up to deg <= 6, |c[i]| < 2^192, |g1| < 2^128, |g0| < 2^192 (all GNFS polynomials up to RSA-200+).
struct gnfs_gpu_exact_poly_desc {
    uint64_t c_w[7][3]{};
    uint64_t g1_w[2]{};
    uint64_t g0_w[3]{};
    uint32_t lim0 = 0u;
    uint32_t lim1 = 0u;
    uint8_t c_n[7]{};
    uint8_t c_neg[7]{};
    uint8_t g1_n = 0u;
    uint8_t g1_neg = 0u;
    uint8_t g0_n = 0u;
    uint8_t g0_neg = 0u;
    uint8_t deg = 0u;
    uint8_t valid = 0u;
};

// Fixed 80-byte ABI descriptor for one Gauss-reduced special-q ideal lattice L_q.
struct gnfs_gpu_sq_desc {
    uint64_t q = 0;
    uint64_t rq = 0;
    int64_t a0 = 0;
    int64_t b0 = 0;
    int64_t a1 = 0;
    int64_t b1 = 0;
    float a0f = 0.0f;           // (a0 * 2^{-k_skew}) * 2^{-ab_shift}
    float b0f = 0.0f;           // b0 * 2^{-ab_shift}
    float a1f = 0.0f;           // (a1 * 2^{-k_skew}) * 2^{-ab_shift}
    float b1f = 0.0f;           // b1 * 2^{-ab_shift}
    float ab_shift = 0.0f;      // log2 basis scale added back to FP32 norm log2
    float log2_qf = 0.0f;       // log2(q) in FP32
    uint32_t j_eff = 0;         // dynamic CADO-NFS truncated height <= J (multiple of rows_in_reg)
    uint32_t num_regs_eff = 0;  // j_eff / rows_in_reg <= num_regs
};
static_assert(sizeof(gnfs_gpu_sq_desc) == 80u, "gnfs_gpu_sq_desc must be 80 bytes");

// Logp + 16-bit local-index slice for SINGLE-ARRAY packed 4-byte 16 KB buckets:
//   uint32_t entry = (local_rel16 << 16) | (delta_lp2 << 14) | (off & 0x3fff)
//   -> 1 single contiguous global array (1x global_store_b32 in K1, 1x global_load_b128 in K2!)
//   -> ZERO decode_lp_lut_dev! (`lp = base_lp + ((e >> 14) & 3u)` in 2 cycles!)
//   -> O(1) in-LDS Phase 3 factor recovery (ZERO K3 trial-division blowup!)
struct gnfs_gpu_lp_slice {
    uint32_t beg = 0;      // inclusive start in d_large_*
    uint32_t end = 0;      // exclusive end in d_large_* (end - beg <= 65535)
    uint32_t base_lp = 0;  // base logp (all entries in slice have logp in [base_lp, base_lp + 3])
    uint32_t p_mid = 0;    // median prime p in slice (for multi-chunk K1 coalescing sizing)
};

struct gnfs_gpu_slice_table {
    uint32_t n_slices = 0;
    gnfs_gpu_lp_slice sl[kGnfsGpuMaxSlices]{};
};

// Packed 16-byte K1 prime metadata loaded in a single 128-bit transaction (global_load_b128):
//   r_dlp = (delta_lp2 << 30) | r_mont, where r_mont = (r * 2^32) mod p (or p for projective root)
//   pinv  = -p^{-1} mod 2^32 (32-bit Montgomery reduction eliminates 64-bit Barrett in K1!)
struct alignas(16) gnfs_gpu_large_k1 {
    uint32_t p;
    uint32_t r_dlp;
    uint32_t m32;
    uint32_t pinv;
};
static_assert(sizeof(gnfs_gpu_large_k1) == 16u, "gnfs_gpu_large_k1 must be 16 bytes");

// Packed 8-byte K2 small-prime metadata loaded in a single 64-bit transaction (global_load_b64):
//   p_lp = (uint32_t(lp) << 16) | p  (valid for all small primes/prime powers p <= 65521 < 65535)
//   m32  = floor((2^32 - 1) / p)
struct alignas(8) gnfs_gpu_small_pm {
    uint32_t p_lp;
    uint32_t m32;
};
static_assert(sizeof(gnfs_gpu_small_pm) == 8u, "gnfs_gpu_small_pm must be 8 bytes");

struct gnfs_gpu_side_fb_dev {
    uint32_t rec_beg = 0;
    uint32_t tiny_end = 0;
    uint32_t rec_end = 0;
    uint32_t small_total = 0;
    uint32_t small_stride = 0;
    uint32_t n_large = 0;
    bool compact_4b = true;
    gnfs_gpu_slice_table slices{};

    // Small primes + pre-lifted prime powers (K0 projection arrays + packed 8B K2 array)
    uint32_t *d_small_p = nullptr;
    uint32_t *d_small_r = nullptr;
    uint32_t *d_small_m32 = nullptr;   // floor((2^32 - 1) / p)
    uint64_t *d_small_bm64 = nullptr;  // floor((2^64 - 1) / p)
    uint8_t *d_small_flags = nullptr;  // bit 0 = is_prime_power
    gnfs_gpu_small_pm *d_small_pm = nullptr;  // 8B-packed (p|(lp<<16), m32) for single-load K2 Tier 1 & Phase 3

    // Large primes (p >= small_cut)
    uint32_t *d_large_p = nullptr;           // compact 4B array for K2 Phase-3 factor recovery
    gnfs_gpu_large_k1 *d_large_k1 = nullptr; // 16B-packed metadata for single-load K1 projection
    uint64_t *d_large_bm64 = nullptr;        // only read by K1 when !fits32 (c130+ huge q-basis)
    uint8_t *d_large_lp = nullptr;           // raw quantized logp (fallback for >16 slices)
};

struct gnfs_gpu_fb_dev {
    gnfs_gpu_side_fb_dev side[2]{};
    gnfs_gpu_poly_desc poly{};
    gnfs_gpu_exact_poly_desc exact_poly{};
    float log_scale0 = 1.0f;
    float log_scale1 = 1.0f;
};

// Compact 8-byte two-sided survivor emitted by K2 into raw device scratch (or legacy DMA ring).
struct gnfs_gpu_surv_rec {
    uint16_t sq_idx;
    uint16_t reg_idx;
    uint16_t off;
    uint8_t rat_cnt;
    uint8_t alg_cnt;
};
static_assert(sizeof(gnfs_gpu_surv_rec) == 8u, "gnfs_gpu_surv_rec must be 8 bytes");

// Compact 16-byte survivor record emitted by GPU K3b after exact rational+algebraic smoothness pre-filter.
// Variable-length factors live contiguously in flat `d_out_facs[fac_offset .. fac_offset + rat_cnt + alg_cnt)`.
struct gnfs_gpu_compact_rec {
    uint16_t sq_idx;
    uint16_t reg_idx;
    uint16_t off;
    uint8_t rat_cnt;
    uint8_t alg_cnt;
    uint32_t fac_offset;
    uint32_t flags;
};
static_assert(sizeof(gnfs_gpu_compact_rec) == 16u, "gnfs_gpu_compact_rec must be 16 bytes");

struct gnfs_gpu_batch_dev {
    uint32_t I = 10u;
    uint32_t W = 1024u;
    uint32_t J = 512u;
    uint32_t B_reg = kGnfsGpuRegBytes;
    uint32_t rows_in_reg = 16u;
    uint32_t num_regs = 32u;
    uint32_t q_batch = 32u;     // active sub-batch size passed to K0/K1/K2 (<= q_sub)
    uint32_t q_sub = 32u;       // workspace special-q capacity
    uint32_t sq_base = 0u;      // base index inside outer slot's h_sq[]
    uint32_t multiprocessors = 0u;  // CU/SM count for adaptive K1 grid sizing
    uint32_t bkt0_cap = 0u;
    uint32_t bkt1_cap = 0u;
    float fudge0 = 40.0f;
    float fudge1 = 40.0f;
    uint8_t k1_mode = 0u;       // 0 = auto (LDS radix), 1 = direct 64-thr, 2 = force LDS radix
    bool zero_hdr = true;       // true on first sub-batch of a slot

    const gnfs_gpu_sq_desc *d_sq = nullptr;  // [q_batch]
    uint16_t *d_small0_rp = nullptr;         // [q_sub * side[0].small_stride] (0xffff = disabled)
    uint16_t *d_small1_rp = nullptr;         // [q_sub * side[1].small_stride] (0xffff = disabled)

    // Single-array packed 4-byte buckets (one contiguous uint32_t stream per side!)
    uint32_t *d_bkt0_data = nullptr;         // [q_sub * num_regs * bkt0_cap]
    uint32_t *d_bkt0_p = nullptr;            // [q_sub * num_regs * bkt0_cap] (nullptr if compact_4b)
    uint32_t *d_bkt0_slice_end = nullptr;    // [q_sub * num_regs * kGnfsGpuMaxSlices]
    uint32_t *d_bkt0_len = nullptr;          // [q_sub * num_regs]
    uint32_t *d_bkt1_data = nullptr;         // [q_sub * num_regs * bkt1_cap]
    uint32_t *d_bkt1_p = nullptr;            // [q_sub * num_regs * bkt1_cap] (nullptr if compact_4b)
    uint32_t *d_bkt1_slice_end = nullptr;    // [q_sub * num_regs * kGnfsGpuMaxSlices]
    uint32_t *d_bkt1_len = nullptr;          // [q_sub * num_regs]
    uint32_t *d_slice_rp = nullptr;          // [q_sub * 65536] L2/MALL-resident batch-projected (dlp<<30)|rp

    // Raw survivor output (shared device scratch when K3 filter is active, else legacy slot buffers)
    uint32_t *d_hdr = nullptr;               // [4]
    gnfs_gpu_surv_rec *d_surv_recs = nullptr;// [surv_cap]
    uint32_t *d_surv_rat_p = nullptr;        // [surv_cap * kGnfsGpuMaxSurvFacs]
    uint32_t *d_surv_alg_p = nullptr;        // [surv_cap * kGnfsGpuMaxSurvFacs]
    uint32_t surv_cap = 0u;

    // GPU K3a/K3b exact pre-filter & compact variable-length output ring slot
    const gnfs_gpu_sq_desc *d_sq_slot = nullptr;  // outer slot base [q_cnt], indexed by rec.sq_idx
    uint64_t lp1_bound0 = 0ull;
    uint64_t lp1_bound1 = 0ull;
    uint32_t mfb0 = 0u;
    uint32_t mfb1 = 0u;
    uint32_t *d_rat_pass_idx = nullptr;           // [surv_cap] indices passing K3a
    uint32_t *d_rat_pass_cnt = nullptr;           // [1] reset by K0
    uint32_t *d_out_hdr = nullptr;                // [8]: [0..3] raw/ovf, [4] bad_div, [5] rec_cnt, [6] fac_cnt, [7] out_ovf
    gnfs_gpu_compact_rec *d_out_recs = nullptr;   // [out_rec_cap]
    uint32_t *d_out_facs = nullptr;               // [out_fac_cap]
    uint32_t out_rec_cap = 0u;
    uint32_t out_fac_cap = 0u;
    bool zero_out_hdr = false;
};

struct gnfs_gpu_ops {
    status (*proj_small)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept = nullptr;
    status (*scatter_large)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, uint32_t side,
                            gpu::stream_t st) noexcept = nullptr;
    status (*sieve_region)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt, gpu::stream_t st) noexcept = nullptr;
    status (*filter_survivors)(const gnfs_gpu_fb_dev &fb, const gnfs_gpu_batch_dev &bt,
                               gpu::stream_t st) noexcept = nullptr;
};

gnfs_gpu_ops gnfs_gpu_default_ops(const gpu::device_info &info) noexcept;

}  // namespace sbn4::factor::gnfs
