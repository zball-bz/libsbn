// SPDX-License-Identifier: LGPL-3.0-or-later
// Target-agnostic GPU SIQS & GF(2) SpMV kernel ABI and Level-2 operator dispatch table.
// Safe to include in BOTH device translation units (*.gpu.cpp compiled for AMDGCN/NVPTX) and host C++.
#pragma once
#include "common/status.hpp"
#include "gpu/runtime.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

// Fixed ABI descriptor for one A-polynomial uploaded to GPU (~2.7 KB; avoids 5 MB/A-poly CPU init & PCIe copy).
struct siqs_gpu_a_poly_desc {
    uint32_t s = 0;                  // number of primes dividing A (<= 16)
    uint32_t is_q2 = 0;              // 1 if kN == 1 (mod 8) Q2 polynomial
    uint32_t a_n = 0;                // limb count of A
    uint32_t b0_n = 0;               // limb count of b0
    uint32_t b0_plus_a = 0;          // 1 if Q2 shifted b0 += a to enforce odd b0 (for GPU reconstruct_b)
    uint32_t pad0 = 0;
    uint32_t fb_idx[16]{};           // FB indices of A's prime factors
    uint32_t b_n[16]{};              // limb counts of B[0..s-1]
    uint64_t a_limbs[18]{};          // A limbs
    uint64_t b0_limbs[18]{};         // initial b0 limbs (positive)
    uint64_t B_limbs[16][18]{};      // B[0..s-1] limbs (positive)
};

// Device-resident per-N constants uploaded once per composite N for GPU K6 exact trial division & cofactor filter.
struct siqs_gpu_n_desc {
    uint32_t kn_n = 0;               // limb count of k * N
    uint32_t num_k_facs = 0;         // count of odd FB primes dividing multiplier k (<= 8)
    uint32_t use_dlp = 0;            // 1 if 2LP cofactorization is enabled
    uint32_t pad0 = 0;
    uint32_t k_fac_idx[8]{};         // FB indices of odd primes dividing k
    uint64_t kn_limbs[18]{};         // k * N limbs
    uint64_t lp1_bound = 0;          // 1LP max prime bound
    uint64_t lp2_bound = 0;          // 2LP max composite cofactor bound
    uint64_t pmax2_lo = 0;           // low 64 bits of fb.max_prime^2
    uint64_t pmax2_hi = 0;           // high 64 bits of fb.max_prime^2
};

// 1-bit-logp large-prime slice descriptor for L2-resident bucket pipeline:
//   mode == 1: 16-bit uint16_t entries `(dlog << 15) | (pos & 0x7fff)` in `d_bkt_data16`
//   mode == 2: 32-bit uint32_t entries `((i - start[s]) << 16) | (dlog << 15) | (pos & 0x7fff)` in `d_bkt_data`
//              (embeds exact FB prime index so K3 rescans buckets directly on survivor blocks, killing K4b!)
inline constexpr uint32_t kMaxGpuSlices = 12u;

struct siqs_gpu_slice_desc {
    uint32_t num_slices = 0;                  // 0 = disabled (use legacy unsliced uint32_t buckets)
    uint32_t total_ctas = 0;                  // sum of ceil((end - start)/256) across all slices
    uint32_t mode = 0;                        // 0 = legacy/default u16, 1 = u16 sliced, 2 = u32_idx sliced (+ in-K3 rescan)
    uint32_t start[kMaxGpuSlices]{};          // inclusive FB index start
    uint32_t end[kMaxGpuSlices]{};            // exclusive FB index end
    uint32_t cta_off[kMaxGpuSlices + 1u]{};   // prefix CTA offsets per slice
    uint32_t bkt_off[kMaxGpuSlices]{};        // element offset (uint16_t or uint32_t) into bucket buffer
    uint32_t bkt_cap[kMaxGpuSlices]{};        // per-(t, blk) capacity (multiple of 64)
    uint8_t base_log[kMaxGpuSlices]{};        // base logp for slice (entries encode base_log + ((e >> 15) & 1))
};

// Device-resident Factor Base tables uploaded once per composite N.
struct siqs_gpu_fb_dev {
    uint32_t fb_size = 0;
    uint32_t fb_stride = 0;          // aligned stride for soln / b_ainv rows
    uint32_t spv_end = 0;
    uint32_t tier_a1_start = 0;      // first prime >= 256 (clamped >= spv_end)
    uint32_t tier_b_start = 0;       // first prime >= 1024 (clamped >= tier_a1_start)
    uint32_t tier_b1_start = 0;      // first prime >= 4096 (clamped >= tier_b_start)
    uint32_t tier_c_start = 0;       // first prime >= 32768 (clamped >= tier_b1_start)
    uint32_t med64k_end = 0;         // first prime >= 65536 (clamped [tier_c_start .. med_end_gpu])
    uint32_t med_end_gpu = 0;        // first prime >= med_cut (clamped >= tier_c_start)
    uint32_t med_stride = 0;         // 256-aligned stride >= med_end_gpu for precomputed medium tables
    uint32_t k4_split_idx = 0;       // K4a/K4b split index (0 -> default tier_c_start)
    uint32_t sieve_half = 0;         // M
    uint32_t total_len = 0;          // 2 * M
    uint32_t num_blocks = 0;         // 2 * M / 32768
    uint32_t *d_prime = nullptr;     // [fb_stride]
    uint32_t *d_sqrt_kn = nullptr;   // [fb_stride]
    uint32_t *d_pinv32 = nullptr;    // [fb_stride]
    uint32_t *d_qmax32 = nullptr;    // [fb_stride]: floor((2^32 - 1) / p) for odd p
    uint32_t *d_barrett32 = nullptr; // [fb_stride]: uint32_t(barrett_m >> 32) = floor(2^32 / p)
    uint64_t *d_barrett_m = nullptr; // [fb_stride]: floor((2^64 - 1) / p)
    uint8_t *d_logp = nullptr;       // [fb_stride]
    uint8_t *d_block_thresh = nullptr; // [num_blocks]
    // Optional precomputed medium-prime tables (uploaded once per N; enables zero-Barrett K3 fast path!)
    uint32_t *d_plog16 = nullptr;    // [med64k_end]: (logp << 24) | prime for p < 65536
    uint16_t *d_blk_rem16 = nullptr; // [num_blocks * med_stride]: (blk * 32768) % p for p < 65536
    uint32_t *d_blk_rem32 = nullptr; // [num_blocks * med_stride]: (blk * 32768) % p for [med64k_end .. med_end_gpu)
    siqs_gpu_slice_desc slices{};    // 1-bit-logp slices for 16-bit L2-resident bucket pipeline
    const siqs_gpu_n_desc *d_n = nullptr;  // device-resident per-N descriptor for K6
};

// Compact 32-byte valid relation emitted by GPU K6 (exact trial division + SPRP-2 cofactor filter).
// Discards ~96% non-smooth survivors on GPU, cutting PCIe D2H traffic by ~100x.
struct siqs_gpu_rel_rec {
    uint64_t cof;       // remaining odd cofactor (1=full, <=lp1=1LP, <=lp2 composite=2LP, 0=direct factor)
    uint32_t a_id;
    int32_t x;
    uint32_t fac_off;   // offset into d_facs[]
    uint16_t b_idx;
    uint16_t fac_cnt;
    uint8_t kind;       // 0=full, 1=1LP, 2=2LP composite candidate, 3=direct factor (u^2 == kN)
    uint8_t q_neg;
    uint8_t is_q2;
    uint8_t pad;
};
static_assert(sizeof(siqs_gpu_rel_rec) == 32u, "siqs_gpu_rel_rec must be 32 bytes");

// Whole-A-poly GPU relation accumulation buffer (accumulated across ALL chunks of an A-polynomial!).
// Contiguous layout in one DMA buffer:
//   [0..16B)                         hdr[4]: {rel_cnt, fac_cnt, ovf_cnt, surv_cnt}
//   [32B .. 32B + rel_cap*32B)       siqs_gpu_rel_rec rels[rel_cap]
//   [+fac_cap*4B)                    uint32_t facs[fac_cap]
struct siqs_gpu_apoly_out {
    uint32_t *d_hdr = nullptr;          // [4]
    siqs_gpu_rel_rec *d_rels = nullptr; // [rel_cap]
    uint32_t *d_facs = nullptr;         // [fac_cap]
    uint32_t rel_cap = 0;
    uint32_t fac_cap = 0;
    uint32_t a_id = 0;
    uint32_t chunk_idx = 0;
    uint32_t chunk_b_batch = 0;         // original per-chunk b_batch (0 -> defaults to ck.b_batch)
};

// Device-resident per-chunk sieve workspace & output survivor/hit buffers.
struct siqs_gpu_chunk_dev {
    uint32_t b_batch_log = 4;        // active B_LOG for this chunk (2..7)
    uint32_t b_batch = 16;           // 1u << b_batch_log
    uint32_t multiprocessors = 20u;  // device CU/SM count for adaptive grid.y occupancy scaling
    uint32_t flat_cap = 262144u;
    uint32_t bkt_cap = 16384u;
    uint32_t radix_wgs = 16u;
    uint32_t max_reps_per_b = 256u;
    uint32_t max_hits_per_rep = 40u;
    // Scratch buffers (MALL / L2 resident); d_flat_* unused when fused K12 is active
    uint32_t *d_flat_buf = nullptr;  // [b_batch * flat_cap] (optional / legacy 2-pass)
    uint32_t *d_flat_len = nullptr;  // [b_batch]
    uint32_t *d_bkt_data = nullptr;  // [b_batch * num_blocks * bkt_cap] (legacy 32-bit buckets)
    uint16_t *d_bkt_data16 = nullptr; // [sum_s b_batch * num_blocks * slices.bkt_cap[s]] (16-bit sliced buckets)
    uint32_t *d_bkt_len = nullptr;   // [max(1, num_slices) * b_batch * num_blocks]
    // Optional precomputed per-B medium roots (L2 resident; eliminates 20x redundant Gray/Barrett in K3!)
    uint32_t *d_soln_p16 = nullptr;  // [b_batch * med_stride]: packed (r2 << 16) | r1 for p < 65536
    uint32_t *d_soln_p32 = nullptr;  // [b_batch * med_stride * 2]: pairs {r1, r2} for [med64k_end .. med_end_gpu)
    // Uncompacted per-B survivor & exact-resieve hit scratch in VRAM
    uint32_t *d_rep_cnt = nullptr;   // [b_batch]
    uint32_t *d_rep_upos = nullptr;  // [b_batch * max_reps_per_b]
    uint32_t *d_rep_hit_cnt = nullptr; // [b_batch * max_reps_per_b]
    uint32_t *d_rep_hits = nullptr;  // [b_batch * max_reps_per_b * max_hits_per_rep]
    // Legacy K5 single-chunk compacted output buffer (supports up to B=128)
    uint32_t *d_pack = nullptr;
    uint32_t pack_max_reps = 0u;
    uint32_t pack_max_hits = 0u;
};

inline constexpr uint32_t kGpuPackHeaderWords = 260u;  // 4 + 128 + 128

// Level-2 Per-GPU Operator Dispatch Table:
// Each operator defaults to the single-source C++20/prim kernel and can be selectively overridden at runtime
// by loading a hand-tuned per-GPU assembly Code Object (.hsaco on ROCm, .cubin/.ptx on CUDA Driver API).
struct siqs_gpu_ops {
    status (*init_a_poly)(const siqs_gpu_fb_dev &fb, const siqs_gpu_a_poly_desc *d_ap, uint32_t s, uint32_t *d_soln1,
                          uint32_t *d_soln2, uint32_t *d_b_ainv, uint32_t *d_bkt_len, uint32_t bkt_len_cnt,
                          uint32_t *d_rep_cnt, uint32_t rep_cnt_n, uint32_t *d_hdr4, gpu::stream_t st) noexcept = nullptr;
    status (*step_chunk)(const siqs_gpu_fb_dev &fb, const uint32_t *d_delta, bool add_delta, uint32_t *d_soln1,
                         uint32_t *d_soln2, uint32_t *d_bkt_len, uint32_t bkt_len_cnt, uint32_t *d_rep_cnt,
                         uint32_t rep_cnt_n, gpu::stream_t st) noexcept = nullptr;
    status (*fused_bucket)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*flat_scatter)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*radix_bucket)(const siqs_gpu_fb_dev &fb, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*sieve_block_32k)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                              const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*resieve_survivors)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                                const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*tdiv_filter)(const siqs_gpu_fb_dev &fb, const siqs_gpu_a_poly_desc *d_ap, const siqs_gpu_chunk_dev &ck,
                          const siqs_gpu_apoly_out &out, uint32_t kn_n, gpu::stream_t st) noexcept = nullptr;
    status (*compact_survivors)(const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*gf2_spmv)(const uint32_t *d_row_ptr, const uint32_t *d_col_idx, uint32_t nrows, const uint64_t *d_x,
                       uint64_t *d_y, gpu::stream_t st) noexcept = nullptr;

    // Optional Level-2 loaded per-GPU assembly Code Object & resolved entry points
    gpu::module_t arch_mod = nullptr;
    gpu::func_t fn_fused_bucket_b4 = nullptr;
    gpu::func_t fn_fused_bucket_b5 = nullptr;
    gpu::func_t fn_fused_bucket_b6 = nullptr;
    gpu::func_t fn_flat_scatter_b4 = nullptr;
    gpu::func_t fn_flat_scatter_b5 = nullptr;
    gpu::func_t fn_sieve_block_b4 = nullptr;
    gpu::func_t fn_sieve_block_b5 = nullptr;
    gpu::func_t fn_sieve_block_b6 = nullptr;
    gpu::func_t fn_resieve_b4 = nullptr;
    gpu::func_t fn_resieve_b5 = nullptr;
    gpu::func_t fn_resieve_b6 = nullptr;
    gpu::func_t fn_gf2_spmv = nullptr;
};

// Build default operator table for the queried GPU architecture.
siqs_gpu_ops siqs_gpu_default_ops(const gpu::device_info &info) noexcept;
// Load an optional Level-2 external assembly module (.hsaco / .cubin / .ptx) and bind any exported overrides.
status siqs_gpu_bind_arch_module(siqs_gpu_ops &ops, const char *module_path) noexcept;
// Unload any Level-2 external module held by `ops`.
void siqs_gpu_release_ops(siqs_gpu_ops &ops) noexcept;

}  // namespace sbn4::factor
