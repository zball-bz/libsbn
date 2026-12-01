// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host-side GPU SIQS & GF(2) SpMV interface (never includes <hip/...> or <cuda...>).
// Supports single-source ROCm HIP (AMD RDNA/CDNA) and CUDA (NVIDIA Ada/Hopper/Blackwell),
// plus a 3-level per-GPU assembly kernel slot via `siqs_gpu_ops` and external Code Objects.
#pragma once
#include "common/status.hpp"
#include "core/word.hpp"
#include "factor/factor_common.hpp"
#include "factor/gpu/siqs_gpu_ops.hpp"
#include "factor/siqs.hpp"
#include "gpu/runtime.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

struct siqs_gpu_params {
    int device_id = 0;
    bool use_custom_profile = false;
    gpu::arch_profile profile{};
    const char *arch_module_path = nullptr;  // optional Level-2 .hsaco / .cubin / .ptx override path
    bool enable_kernel_timing = false;       // record per-kernel GPU event timings (zero sync stalls)
    int8_t use_gpu_la = -1;                  // -1 = auto (>= 48K cols uses GPU 128-bit BL), 0 = CPU, 1 = force GPU
    uint32_t max_reps_per_b = 256u;
    uint32_t max_hits_per_rep = 40u;
};

struct siqs_gpu_stats {
    gpu::device_info device{};
    gpu::arch_profile active_profile{};
    uint64_t gpu_chunks = 0;
    uint64_t gpu_survivors = 0;
    uint64_t gpu_flat_overflows = 0;
    uint64_t gpu_bkt_overflows = 0;
    uint64_t gpu_rep_overflows = 0;
    double k0_ms = 0.0;
    double k1_ms = 0.0;   // fused K12 large-prime bucketing (or legacy K1)
    double k2_ms = 0.0;   // legacy K2 (0 when fused K12 is active)
    double k3_ms = 0.0;
    double k4_ms = 0.0;
    double k6_ms = 0.0;   // GPU exact trial division + SPRP-2 cofactor filter
    double gpu_kernel_total_ms = 0.0;
    double gpu_sieve_wall_ms = 0.0;
    double cpu_tdiv_wall_ms = 0.0;
    uint64_t gpu_filtered_rels = 0;  // valid relations passing GPU K6 (~4% of raw survivors)
    bool arch_module_loaded = false;
};

// Heterogeneous GPU+CPU SIQS factorization:
// GPU runs K0 (A-poly root init) + K1/K2/K3 (MALL/L2-resident block sieve) + K4 (exact Hensel resieve)
// double-buffered while background CPU threads run trial division + 64-way AVX-512 IFMA cofactorization.
status siqs_gpu_run(const exec &e, const core::limb *n, size_t nm, const siqs_params &sp, const siqs_gpu_params &gp,
                    core::limb *factor_out, factor_result &out, siqs_stats *stats = nullptr,
                    siqs_gpu_stats *gstats = nullptr, const plan::tuning &tu = plan::default_tuning()) noexcept;

// Standalone GF(2)^64 CSR SpMV GPU kernel driver (for SIQS/GNFS Block Lanczos & Wiedemann verification/bench).
status gf2_spmv_gpu(const uint32_t *row_ptr, const uint32_t *col_idx, uint32_t nrows, uint32_t ncols,
                    const uint64_t *x_in, uint64_t *y_out, int iters, int device_id,
                    double *ms_per_iter = nullptr) noexcept;

}  // namespace sbn4::factor
