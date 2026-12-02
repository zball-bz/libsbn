// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source HIP (AMD ROCm) / native CUDA (NVIDIA nvcc) device compatibility header.
// Included ONLY by GPU translation units (*.gpu.cpp / *.hip / *.cu) inside src/gpu/ and src/*/gpu/.
#pragma once
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    #define SBN4_GPU_HIP 1
    #define SBN4_GPU_CUDA 0
    #include <hip/hip_runtime.h>
    #define SBN4_GPU_LAUNCH(fn, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL((fn), (grid), (block), (smem), (stream), ##__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T(fn_expr, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL(fn_expr, (grid), (block), (smem), (stream), ##__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T2(fn, t1, t2, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(fn<t1, t2>), (grid), (block), (smem), (stream), ##__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T3(fn, t1, t2, t3, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(fn<t1, t2, t3>), (grid), (block), (smem), (stream), ##__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T4(fn, t1, t2, t3, t4, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(fn<t1, t2, t3, t4>), (grid), (block), (smem), (stream), ##__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T5(fn, t1, t2, t3, t4, t5, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(fn<t1, t2, t3, t4, t5>), (grid), (block), (smem), (stream), ##__VA_ARGS__)
    using native_stream_t = hipStream_t;
    #define SBN4_GPU_DEV __device__ __forceinline__
    #define SBN4_GPU_HOST_DEV __host__ __device__ __forceinline__
    #define SBN4_GPU_GLOBAL __global__
    #define SBN4_GPU_SHARED __shared__
    #define SBN4_GPU_SYNC() __syncthreads()
    #define SBN4_GPU_SYNC_OR(pred) __syncthreads_or(pred)
    #define SBN4_GPU_SYNC_COUNT(pred) __syncthreads_count(pred)
#elif defined(__CUDACC__)
    #define SBN4_GPU_HIP 0
    #define SBN4_GPU_CUDA 1
    #include <cuda.h>
    #include <cuda_runtime.h>
    #define SBN4_GPU_LAUNCH(fn, grid, block, smem, stream, ...) \
        fn<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T(fn_expr, grid, block, smem, stream, ...) \
        fn_expr<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T2(fn, t1, t2, grid, block, smem, stream, ...) \
        fn<t1, t2><<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T3(fn, t1, t2, t3, grid, block, smem, stream, ...) \
        fn<t1, t2, t3><<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T4(fn, t1, t2, t3, t4, grid, block, smem, stream, ...) \
        fn<t1, t2, t3, t4><<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
    #define SBN4_GPU_LAUNCH_T5(fn, t1, t2, t3, t4, t5, grid, block, smem, stream, ...) \
        fn<t1, t2, t3, t4, t5><<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
    using native_stream_t = cudaStream_t;
    #define SBN4_GPU_DEV __device__ __forceinline__
    #define SBN4_GPU_HOST_DEV __host__ __device__ __forceinline__
    #define SBN4_GPU_GLOBAL __global__
    #define SBN4_GPU_SHARED __shared__
    #define SBN4_GPU_SYNC() __syncthreads()
    #define SBN4_GPU_SYNC_OR(pred) __syncthreads_or(pred)
    #define SBN4_GPU_SYNC_COUNT(pred) __syncthreads_count(pred)
#else
    #error "gpu/compat.hpp must be compiled with hipcc (ROCm) or nvcc (CUDA)"
#endif

namespace sbn4::gpu::dev {

// Unified Wave32 (RDNA3.5) / Warp32 (NVIDIA Ada/Hopper/Blackwell) subgroup primitives.
SBN4_GPU_DEV uint32_t ballot32(bool pred) noexcept {
#if SBN4_GPU_CUDA
    return __ballot_sync(0xffffffffu, pred);
#else
    return static_cast<uint32_t>(__ballot(pred));
#endif
}

SBN4_GPU_DEV bool any32(bool pred) noexcept {
#if SBN4_GPU_CUDA
    return __any_sync(0xffffffffu, pred) != 0;
#else
    return __any(pred) != 0;
#endif
}

SBN4_GPU_DEV uint32_t shfl32(uint32_t v, int src_lane) noexcept {
#if SBN4_GPU_CUDA
    return __shfl_sync(0xffffffffu, v, src_lane);
#else
    return __shfl(v, src_lane);
#endif
}

SBN4_GPU_DEV uint32_t shfl_xor32(uint32_t v, int lane_mask) noexcept {
#if SBN4_GPU_CUDA
    return __shfl_xor_sync(0xffffffffu, v, lane_mask);
#else
    return __shfl_xor(v, lane_mask, 32);
#endif
}

SBN4_GPU_DEV uint64_t shfl_xor64(uint64_t v, int lane_mask) noexcept {
    const uint32_t lo = shfl_xor32(static_cast<uint32_t>(v), lane_mask);
    const uint32_t hi = shfl_xor32(static_cast<uint32_t>(v >> 32u), lane_mask);
    return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
}

SBN4_GPU_DEV uint32_t ffs32(uint32_t x) noexcept { return static_cast<uint32_t>(__ffs(static_cast<int>(x))); }
SBN4_GPU_DEV uint32_t ctz32(uint32_t x) noexcept { return ffs32(x) - 1u; }
SBN4_GPU_DEV uint32_t ctz64(uint64_t x) noexcept {
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(x))) - 1u;
}
SBN4_GPU_DEV uint32_t clz64(uint64_t x) noexcept {
    return static_cast<uint32_t>(__clzll(static_cast<long long>(x)));
}
SBN4_GPU_DEV uint32_t popc32(uint32_t x) noexcept { return static_cast<uint32_t>(__popc(x)); }
SBN4_GPU_DEV uint32_t umulhi32(uint32_t a, uint32_t b) noexcept { return __umulhi(a, b); }
SBN4_GPU_DEV uint64_t umulhi64(uint64_t a, uint64_t b) noexcept {
    return static_cast<uint64_t>(__umul64hi(static_cast<unsigned long long>(a), static_cast<unsigned long long>(b)));
}

// Fast exact remainder `x % p` given precomputed `m = floor((2^32 - 1) / p)` for x < 2^32, p >= 3.
SBN4_GPU_DEV uint32_t fast_mod32(uint32_t x, uint32_t p, uint32_t m) noexcept {
    const uint32_t q = umulhi32(x, m);
    uint32_t r = x - q * p;
    if (r >= p) r -= p;
    return r;
}

// Exact 64-bit Barrett reduction `x % p` matching CPU `siqs_poly.cpp::barrett_red64` bit-for-bit.
SBN4_GPU_DEV uint32_t barrett_red64(uint64_t x, uint32_t p, uint64_t m) noexcept {
    const uint64_t q = umulhi64(x, m);
    uint64_t r = x - q * uint64_t(p);
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return static_cast<uint32_t>(r);
}

}  // namespace sbn4::gpu::dev
