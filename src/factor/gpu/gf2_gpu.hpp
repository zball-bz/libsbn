// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host-side GPU 128-bit GF(2) Block Lanczos interface (never includes <hip/...> or <cuda...>).
// Operates directly on `sbn4::factor::gf2_matrix` (shared with SIQS and future GNFS) and produces
// exact verified dependency vectors matching CPU `gf2_block_lanczos`.
#pragma once
#include "common/status.hpp"
#include "factor/gf2.hpp"
#include "factor/gpu/gf2_gpu_ops.hpp"
#include "gpu/runtime.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

enum class gf2_spmv_mode : uint8_t {
    auto_select = 0,
    flat32 = 1,       // standard 32-bit CSR/CSC
    strip64k = 2,     // 16-bit striped, 65,536 cols/pass (1.0 MB v_base)
    strip128k = 3,    // 16-bit striped, 131,072 cols/pass (2.0 MB v_base)
    strip256k = 4,    // 16-bit striped, 262,144 cols/pass (4.0 MB v_base)
};

struct gf2_gpu_params {
    int device_id = 0;
    uint32_t subwarp_width = 0;             // 0 = auto; flat: 8/16, striped: 2/4/8
    gf2_spmv_mode spmv_mode = gf2_spmv_mode::auto_select;
    int8_t stream_indices = -1;             // -1 = auto (CUDA only when working > L2), 0 = cached, 1 = stream
    const char *arch_module_path = nullptr; // optional Level-2 .hsaco / .cubin / .ptx override
    bool enable_timing = false;             // collect per-phase GPU event timings (adds lightweight events)
    uint32_t max_iters_override = 0;        // 0 = full solve; >0 = stop after N iters (for GNFS-scale per-iter probes)
    uint32_t block_bits = 0;                // 0 = auto (256 when ncols >= 32768 else 128), 128, or 256
};

struct gf2_gpu_stats {
    gpu::device_info device{};
    bool used_gpu = false;
    uint32_t active_block_bits = 128;
    uint32_t subwarp_width = 0;
    gf2_spmv_mode active_mode = gf2_spmv_mode::flat32;
    bool used_stream_indices = false;
    double upload_ms = 0.0;
    double spmv_m_ms = 0.0;
    double dense_m_ms = 0.0;
    double spmv_mt_ms = 0.0;
    double gram_ms = 0.0;
    double update_ms = 0.0;
    double cpu_step_ms = 0.0;
    double loop_wall_ms = 0.0;
    double extract_ms = 0.0;
    double total_ms = 0.0;
};

// Conservative host frame scratch bytes required by `gf2_block_lanczos_gpu` (always <= CPU `gf2_lanczos_bytes`).
size_t gf2_lanczos_gpu_host_bytes(uint32_t nrows, uint32_t ncols) noexcept;

// Solve M * x = 0 over GF(2) using single-source 128-bit GPU Block Lanczos (HIP on AMD / CUDA on NVIDIA).
// Small matrices (ncols <= 1024) delegate directly to CPU `gf2_block_lanczos`.
status gf2_block_lanczos_gpu(const gf2_matrix &M, const exec &e, uint64_t *deps, gf2_solve_result &out,
                             const gf2_gpu_params &gp = {}, uint64_t seed = 0x51a5c0de12345678ull,
                             gf2_gpu_stats *gstats = nullptr) noexcept;

// Standalone GF(2)^128 CSR SpMV GPU microbenchmark & verification helper.
status gf2_spmv128_gpu(const uint32_t *row_ptr, const uint32_t *col_idx, uint32_t nrows, uint32_t ncols,
                       const gf2_b128 *x_in, gf2_b128 *y_out, int iters, int device_id, uint32_t subwarp_w = 16u,
                       bool stream_idx = true, double *ms_per_iter = nullptr) noexcept;

// Direct verification helper for symmetric GPU Gram kernel (T1 = v0^T * vn, T2 = vn^T * vn).
status gf2_gram2_gpu_test(const gf2_b128 *v0, const gf2_b128 *vn, uint32_t ncols, gf2_b128 t1_out[128],
                          gf2_b128 t2_out[128], int device_id = 0) noexcept;

}  // namespace sbn4::factor
