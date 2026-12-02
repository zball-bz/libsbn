// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host-side GPU Stage-1 Kleinjung (2008) polynomial selection driver.
// Never includes <hip/...> or <cuda...>; calls sbn4::gpu and sbn4::factor::gnfs::gnfs_poly_gpu_ops exclusively.
// Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "common/status.hpp"
#include "factor/gnfs/poly.hpp"
#include "gpu/runtime.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

struct gnfs_poly_gpu_params {
    int device_id = 0;
    uint32_t q_per_ad = 0;      // 0 = auto (1..2 special-q k-tuples per ad)
    uint32_t ad_batch = 0;      // 0 = auto (e.g. 128 ad values per async GPU slot)
    bool enable_timing = false;
};

struct gnfs_poly_gpu_stats {
    gpu::device_info device{};
    uint32_t n_primes = 0;
    uint32_t n_sq_pool = 0;
    uint32_t q_per_ad_used = 0;
    uint32_t ad_searched = 0;
    uint64_t jobs_launched = 0;
    uint64_t raw_matches = 0;
    uint64_t bad_div_matches = 0;   // invariant: MUST be 0 (every GPU match satisfies l^2 | Ntilde - mtilde^d!)
    uint64_t match_overflows = 0;
    double setup_ms = 0.0;
    double gpu_ms = 0.0;
    double cpu_drain_ms = 0.0;
    double stage1_wall_ms = 0.0;
    double stage2_ropt_ms = 0.0;
    double total_ms = 0.0;
};

// GPU-accelerated Kleinjung (2008) Stage-1 collision search + CPU Stage-2 2D BKVZ `ropt` & finalize.
// Falls back cleanly to pure-CPU `gnfs_poly_select` for small targets (deg < 3, P_hi > 46340, or Kleinjung disabled).
status gnfs_poly_select_gpu(const exec &e, const core::limb *N, size_t nm, const gnfs::poly_select_params &params,
                            const gnfs_poly_gpu_params &gp, gnfs::gnfs_poly &best_out,
                            gnfs::poly_select_stats *stats = nullptr, gnfs_poly_gpu_stats *gstats = nullptr,
                            bool *found_factor = nullptr, core::limb *factor_out = nullptr,
                            size_t *factor_limbs = nullptr) noexcept;

}  // namespace sbn4::factor
