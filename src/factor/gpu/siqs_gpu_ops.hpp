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
    uint32_t fb_idx[16]{};           // FB indices of A's prime factors
    uint32_t b_n[16]{};              // limb counts of B[0..s-1]
    uint64_t a_limbs[18]{};          // A limbs
    uint64_t b0_limbs[18]{};         // initial b0 limbs (positive)
    uint64_t B_limbs[16][18]{};      // B[0..s-1] limbs (positive)
};

// Device-resident Factor Base tables uploaded once per composite N.
struct siqs_gpu_fb_dev {
    uint32_t fb_size = 0;
    uint32_t fb_stride = 0;          // aligned stride for soln / b_ainv rows
    uint32_t spv_end = 0;
    uint32_t tier_b_start = 0;       // first prime >= 1024 (clamped >= spv_end)
    uint32_t tier_c_start = 0;       // first prime >= 32768 (clamped >= tier_b_start)
    uint32_t med_end_gpu = 0;        // first prime >= med_cut (clamped >= tier_c_start)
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
};

// Device-resident per-chunk sieve workspace & output survivor/hit buffers (double-buffered across chunks).
struct siqs_gpu_chunk_dev {
    uint32_t b_batch_log = 4;        // active B_LOG for this chunk (2..6)
    uint32_t b_batch = 16;           // 1u << b_batch_log
    uint32_t flat_cap = 262144u;
    uint32_t bkt_cap = 16384u;
    uint32_t radix_wgs = 16u;
    uint32_t max_reps_per_b = 512u;
    uint32_t max_hits_per_rep = 64u;
    // Scratch buffers (MALL / L2 resident)
    uint32_t *d_flat_buf = nullptr;  // [b_batch * flat_cap]
    uint32_t *d_flat_len = nullptr;  // [b_batch]
    uint32_t *d_bkt_data = nullptr;  // [b_batch * num_blocks * bkt_cap]
    uint32_t *d_bkt_len = nullptr;   // [b_batch * num_blocks]
    // Output survivor & exact-resieve hit buffers (copied D2H or zero-copy read by CPU workers)
    uint32_t *d_rep_cnt = nullptr;   // [b_batch]
    uint32_t *d_rep_upos = nullptr;  // [b_batch * max_reps_per_b]
    uint32_t *d_rep_hit_cnt = nullptr; // [b_batch * max_reps_per_b]
    uint32_t *d_rep_hits = nullptr;  // [b_batch * max_reps_per_b * max_hits_per_rep]
};

// Level-2 Per-GPU Operator Dispatch Table:
// Each operator defaults to the single-source C++20/prim kernel and can be selectively overridden at runtime
// by loading a hand-tuned per-GPU assembly Code Object (.hsaco on ROCm, .cubin/.ptx on CUDA Driver API).
struct siqs_gpu_ops {
    status (*init_a_poly)(const siqs_gpu_fb_dev &fb, const siqs_gpu_a_poly_desc *d_ap, uint32_t s, uint32_t *d_soln1,
                          uint32_t *d_soln2, uint32_t *d_b_ainv, gpu::stream_t st) noexcept = nullptr;
    status (*step_chunk)(const siqs_gpu_fb_dev &fb, const uint32_t *d_delta, bool add_delta, uint32_t *d_soln1,
                         uint32_t *d_soln2, gpu::stream_t st) noexcept = nullptr;
    status (*flat_scatter)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                           const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*radix_bucket)(const siqs_gpu_fb_dev &fb, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*sieve_block_32k)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                              const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*resieve_survivors)(const siqs_gpu_fb_dev &fb, const uint32_t *d_soln1, const uint32_t *d_soln2,
                                const uint32_t *d_b_ainv, const siqs_gpu_chunk_dev &ck, gpu::stream_t st) noexcept = nullptr;
    status (*gf2_spmv)(const uint32_t *d_row_ptr, const uint32_t *d_col_idx, uint32_t nrows, const uint64_t *d_x,
                       uint64_t *d_y, gpu::stream_t st) noexcept = nullptr;

    // Optional Level-2 loaded per-GPU assembly Code Object & resolved entry points
    gpu::module_t arch_mod = nullptr;
    gpu::func_t fn_flat_scatter_b4 = nullptr;
    gpu::func_t fn_flat_scatter_b5 = nullptr;
    gpu::func_t fn_sieve_block_b4 = nullptr;
    gpu::func_t fn_sieve_block_b5 = nullptr;
    gpu::func_t fn_resieve_b4 = nullptr;
    gpu::func_t fn_resieve_b5 = nullptr;
    gpu::func_t fn_gf2_spmv = nullptr;
};

// Build default operator table for the queried GPU architecture.
siqs_gpu_ops siqs_gpu_default_ops(const gpu::device_info &info) noexcept;
// Load an optional Level-2 external assembly module (.hsaco / .cubin / .ptx) and bind any exported overrides.
status siqs_gpu_bind_arch_module(siqs_gpu_ops &ops, const char *module_path) noexcept;
// Unload any Level-2 external module held by `ops`.
void siqs_gpu_release_ops(siqs_gpu_ops &ops) noexcept;

}  // namespace sbn4::factor
