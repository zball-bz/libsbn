// SPDX-License-Identifier: LGPL-3.0-or-later
// Level-1 per-GPU inline PTX primitives for NVIDIA Ada (RTX 4090 / sm_89) and SM 7.0+ Warp32 GPUs.
// Isolated inside src/gpu/prim/ per check_layout.py GPU ISA rules.
#pragma once
#include "gpu/compat.hpp"

namespace sbn4::gpu::prim {

// True fire-and-forget PTX `red.shared.add.u32` (no return register, no global-memory clobber so ptxas
// can overlap LDG.E.128 / global loads across loop iterations; __syncthreads() orders shared memory).
SBN4_GPU_DEV void lds_add_u32_noret(uint32_t *smem_ptr, uint32_t val) noexcept {
#if defined(__CUDA_ARCH__)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("red.shared.add.u32 [%0], %1;" : : "r"(saddr), "r"(val));
#else
    atomicAdd(smem_ptr, val);
#endif
}

// Hardware %lanemask_lt Warp32 prefix rank (eliminates shift + sub).
SBN4_GPU_DEV uint32_t lane_rank32(uint32_t mask, uint32_t /*lane*/) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t lt = 0;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
    return __popc(mask & lt);
#else
    return dev::popc32(mask);
#endif
}

// Streaming cache hints preserving NVIDIA 72 MB L2 for hot FB/soln tables.
SBN4_GPU_DEV uint32_t stream_load_u32(const uint32_t *ptr) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t out = 0;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

SBN4_GPU_DEV void stream_store_u32(uint32_t *ptr, uint32_t val) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

// PTX 3-input bitwise mux (lop3.b32, truth table 0xE4 = (a & c) | (b & ~c)).
SBN4_GPU_DEV uint32_t lop3_mux(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t r = 0;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a & c) | (b & ~c);
#endif
}

SBN4_GPU_DEV void mul_wide_u32(uint32_t a, uint32_t b, uint32_t &lo, uint32_t &hi) noexcept {
#if defined(__CUDA_ARCH__)
    asm("mul.lo.u32 %0, %2, %3;\n\t"
        "mul.hi.u32 %1, %2, %3;"
        : "=r"(lo), "=r"(hi)
        : "r"(a), "r"(b));
#else
    const uint64_t p = uint64_t(a) * uint64_t(b);
    lo = uint32_t(p);
    hi = uint32_t(p >> 32);
#endif
}

// PTX carry-chain primitive (foundation for GPU 128b-512b Montgomery / ECM).
SBN4_GPU_DEV uint32_t add_carry_u32(uint32_t a, uint32_t b, uint32_t cin, uint32_t &cout) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t sum = 0;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32 %1, 0, 0;\n\t"
        "add.cc.u32 %0, %0, %4;\n\t"
        "addc.u32 %1, %1, 0;"
        : "=&r"(sum), "=&r"(cout)
        : "r"(a), "r"(b), "r"(cin));
    return sum;
#else
    const uint64_t s = uint64_t(a) + uint64_t(b) + uint64_t(cin);
    cout = uint32_t(s >> 32);
    return uint32_t(s);
#endif
}

// Single-instruction hardware FP32 reciprocal approximation (MUFU.RCP, <= 1 ULP for normal inputs).
// Eliminates the 4-instruction subnormal-guard sequence emitted by __fdividef on NVPTX.
SBN4_GPU_DEV float rcp_approx_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
    float out = 0.0f;
    asm("rcp.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
#else
    return 1.0f / x;
#endif
}

}  // namespace sbn4::gpu::prim
