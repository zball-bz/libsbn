// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host-side GPU GNFS special-q lattice siever and end-to-end heterogeneous GPU+CPU GNFS driver.
// Never includes <hip/...> or <cuda...>; calls sbn4::gpu and sbn4::factor::gnfs::gnfs_gpu_ops exclusively.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "factor/gnfs.hpp"
#include "factor/gnfs/fb.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "factor/gnfs/sieve.hpp"
#include "gpu/runtime.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

struct gnfs_gpu_params {
    int device_id = 0;
    uint32_t q_batch = 0;          // 0 = auto outer CPU double-buffer batch size (e.g. 64)
    uint32_t q_sub = 0;            // 0 = auto MALL/L2-resident GPU sub-batch size (reuses 16-32MB cache buckets!)
    uint32_t small_cut = 0;        // 0 = auto (primes < small_cut sieved directly in K2 LDS; >= W)
    uint8_t k1_mode = 0;           // 0 = auto, 1 = barrier-free 64-thr direct, 2 = 256-thr LDS radix
    bool use_gpu_la = true;        // true => plug in 128-bit GPU Block Lanczos (`gf2_block_lanczos_gpu`)
    bool use_gpu_poly = true;      // true => plug in GPU Stage-1 Kleinjung polyselect (`gnfs_poly_select_gpu`)
    bool enable_timing = false;    // collect per-kernel GPU event timings (K0/K1/K2 vs CPU drain)
};

struct gnfs_gpu_sieve_stats {
    gpu::device_info device{};
    uint32_t q_batch_used = 0;
    uint32_t q_sub_used = 0;
    uint32_t bkt0_cap = 0;
    uint32_t bkt1_cap = 0;
    bool compact0 = false;
    bool compact1 = false;
    uint64_t batches_launched = 0;
    uint64_t bkt_overflows = 0;
    uint64_t reg_surv_overflows = 0;
    uint64_t global_surv_overflows = 0;
    uint64_t bad_div_checks = 0;   // invariant: MUST be 0 (every GPU-recovered prime divides G or F!)
    double upload_ms = 0.0;
    double gpu_k0_ms = 0.0;
    double gpu_k1_ms = 0.0;
    double gpu_k2_ms = 0.0;
    double gpu_k3_ms = 0.0;
    double cpu_drain_ms = 0.0;
    double wall_ms = 0.0;
};

// Standalone GPU special-q lattice siever (drop-in GPU replacement for CPU `gnfs::gnfs_sieve_run`).
// Double-buffered async ring overlaps GPU K0/K1/K2 with 16-core CPU AVX-512 Hensel stripping + IFMA `cofact_batch`.
status gnfs_gpu_sieve_run(const exec &e, const gnfs::gnfs_poly &P, const gnfs::gnfs_fb &fb,
                          const gnfs::gnfs_sieve_params &params, const gnfs_gpu_params &gp, gnfs::gnfs_rel_pool &pool,
                          frame &scratch, gnfs::gnfs_sieve_stats *stats = nullptr,
                          gnfs_gpu_sieve_stats *gstats = nullptr) noexcept;

// End-to-end heterogeneous GPU+CPU GNFS factorization of odd composite N[0..nm) (2 <= nm <= 16).
// Stage 1-2: CPU polyselect/ropt + FB -> Stage 3: persistent GPU lattice siever -> Stage 4: parallel CPU ideal
// filter -> Stage 5: GPU 128-bit Block Lanczos -> Stage 6: CPU NTT48 p-adic algebraic square root.
status gnfs_gpu_run(const exec &e, const core::limb *n, size_t nm, const gnfs_params &params, const gnfs_gpu_params &gp,
                    core::limb *factor_out, factor_result &out, gnfs_stats *stats = nullptr,
                    gnfs_gpu_sieve_stats *gstats = nullptr, const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor
