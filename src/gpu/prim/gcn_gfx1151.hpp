// SPDX-License-Identifier: LGPL-3.0-or-later
// Level-1 per-GPU AMDGCN primitives for AMD RDNA 3.5 (Radeon 8060S / gfx1151) and RDNA 3/4 Wave32.
// Isolated inside src/gpu/prim/ per check_layout.py GPU ISA rules.
#pragma once
#include "gpu/compat.hpp"

namespace sbn4::gpu::prim {

// Fire-and-forget LDS atomic add: ROCm emits `ds_add_u32` (no return VGPR, no lgkmcnt wait on old value!)
// when the return value is discarded or via unsafeAtomicAdd / atomicAddNoRet.
SBN4_GPU_DEV void lds_add_u32_noret(uint32_t *smem_ptr, uint32_t val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // __atomic_fetch_add with relaxed order on local address space with unused result compiles directly
    // to single-instruction `ds_add_u32` (verified via llvm-objdump on gfx1151!).
    (void)__atomic_fetch_add(smem_ptr, val, __ATOMIC_RELAXED);
#else
    atomicAdd(smem_ptr, val);
#endif
}

// Single-instruction Wave32 prefix rank using RDNA hardware `v_mbcnt_lo_u32_b32`.
// Computes popcount(mask & ((1u << lane) - 1)) in 1 cycle with zero shift/sub!
SBN4_GPU_DEV uint32_t lane_rank32(uint32_t mask, uint32_t /*lane*/) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mbcnt_lo(mask, 0u);
#else
    return dev::popc32(mask);
#endif
}

// Non-temporal / cached streaming helpers (compiler emits glc/dlc/nt modifiers on gfx1151).
SBN4_GPU_DEV uint32_t stream_load_u32(const uint32_t *ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

SBN4_GPU_DEV void stream_store_u32(uint32_t *ptr, uint32_t val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_nontemporal_store(val, ptr);
#else
    *ptr = val;
#endif
}

SBN4_GPU_DEV uint32_t lop3_mux(uint32_t a, uint32_t b, uint32_t c) noexcept { return (a & c) | (b & ~c); }

SBN4_GPU_DEV void mul_wide_u32(uint32_t a, uint32_t b, uint32_t &lo, uint32_t &hi) noexcept {
    const uint64_t p = uint64_t(a) * uint64_t(b);
    lo = uint32_t(p);
    hi = uint32_t(p >> 32);
}

SBN4_GPU_DEV uint32_t add_carry_u32(uint32_t a, uint32_t b, uint32_t cin, uint32_t &cout) noexcept {
    const uint64_t s = uint64_t(a) + uint64_t(b) + uint64_t(cin);
    cout = uint32_t(s >> 32);
    return uint32_t(s);
}

// Single-instruction hardware FP32 reciprocal approximation (v_rcp_f32, <= 1 ULP for normal inputs).
SBN4_GPU_DEV float rcp_approx_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

}  // namespace sbn4::gpu::prim
