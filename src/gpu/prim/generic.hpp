// SPDX-License-Identifier: LGPL-3.0-or-later
// Level-1 portable fallback GPU device primitives (used when no arch-specific prim header matches).
#pragma once
#include "gpu/compat.hpp"

namespace sbn4::gpu::prim {

// Fire-and-forget 32-bit shared-memory/LDS atomic add (fallback: standard atomicAdd).
SBN4_GPU_DEV void lds_add_u32_noret(uint32_t *smem_ptr, uint32_t val) noexcept { atomicAdd(smem_ptr, val); }

// Prefix rank of active lanes strictly below current lane in a 32-bit ballot mask.
SBN4_GPU_DEV uint32_t lane_rank32(uint32_t mask, uint32_t lane) noexcept {
    return dev::popc32(mask & ((1u << lane) - 1u));
}

// Streaming global load/store (fallback: plain load/store).
SBN4_GPU_DEV uint32_t stream_load_u32(const uint32_t *ptr) noexcept { return *ptr; }
SBN4_GPU_DEV void stream_store_u32(uint32_t *ptr, uint32_t val) noexcept { *ptr = val; }
SBN4_GPU_DEV uint32_t ro_load_u32(const uint32_t *ptr) noexcept { return *ptr; }
SBN4_GPU_DEV uint64_t ro_load_u64(const uint64_t *ptr) noexcept { return *ptr; }

SBN4_GPU_DEV uint32_t lop3_mux(uint32_t a, uint32_t b, uint32_t c) noexcept { return (a & c) | (b & ~c); }

// 64-bit unsigned wide multiply (lo, hi) = a * b.
SBN4_GPU_DEV void mul_wide_u32(uint32_t a, uint32_t b, uint32_t &lo, uint32_t &hi) noexcept {
    const uint64_t p = uint64_t(a) * uint64_t(b);
    lo = uint32_t(p);
    hi = uint32_t(p >> 32);
}

// Multi-precision add with carry (for future GPU 128b-512b Montgomery / ECM).
SBN4_GPU_DEV uint32_t add_carry_u32(uint32_t a, uint32_t b, uint32_t cin, uint32_t &cout) noexcept {
    const uint64_t s = uint64_t(a) + uint64_t(b) + uint64_t(cin);
    cout = uint32_t(s >> 32);
    return uint32_t(s);
}

}  // namespace sbn4::gpu::prim
