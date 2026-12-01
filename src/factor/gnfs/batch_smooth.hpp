// SPDX-License-Identifier: LGPL-3.0-or-later
// Bernstein (2004) Product-Tree / Remainder-Tree Batch Smoothness Detector powered by
// plan::mul_call (NTT48/PQ16/u52) and plan::fdiv_residue. Zero heap, zero TLS (contract 01).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "nt/word.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

struct batch_smooth_ctx {
    uint32_t p_lo = 0;              // inclusive lower prime bound
    uint32_t p_hi = 0;              // inclusive upper prime bound
    uint32_t num_primes = 0;        // count of primes in [p_lo, p_hi]
    core::limb *P_limbs = nullptr;  // product of all primes in [p_lo, p_hi] (allocated in persist)
    size_t P_n = 0;
};

// Conservative persistent & temporary byte quotes for `batch_smooth_build`.
void batch_smooth_build_bytes(uint32_t p_lo, uint32_t p_hi, size_t &persist_bytes, size_t &scratch_bytes) noexcept;

// Precompute P = prod_{p in [p_lo, p_hi], p prime} p via balanced binary product tree.
status batch_smooth_build(const exec &e, uint32_t p_lo, uint32_t p_hi, frame &persist, frame &scratch,
                          batch_smooth_ctx &out, const plan::tuning &tu = plan::default_tuning()) noexcept;

// Conservative scratch bytes required by `batch_smooth_extract` for `count` 128-bit inputs.
size_t batch_smooth_extract_bytes(const batch_smooth_ctx &ctx, size_t count) noexcept;

// Exact Bernstein (2004) batch smooth-part extraction:
// For each i in [0, count):
//   smooth_out[i] = maximal divisor of vals[i] supported exclusively on primes in [ctx.p_lo, ctx.p_hi]
//   rough_out[i]  = vals[i] / smooth_out[i]   (coprime to every prime in [ctx.p_lo, ctx.p_hi])
// (For vals[i] == 0: smooth_out[i] = 0, rough_out[i] = 0.)
status batch_smooth_extract(const exec &e, const batch_smooth_ctx &ctx, const nt::u128 *vals, size_t count,
                            nt::u128 *smooth_out, nt::u128 *rough_out, frame &scratch,
                            const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor::gnfs
