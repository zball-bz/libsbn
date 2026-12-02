// SPDX-License-Identifier: LGPL-3.0-or-later
// Dual-backend HIP (ROCm) / native CUDA runtime + Level-2 Code Object (.hsaco/.cubin/.ptx) loader.
#include "gpu/runtime.hpp"
#include "gpu/compat.hpp"
#include <cstdio>
#include <cstring>

namespace sbn4::gpu {

namespace {

inline void copy_str(char *dst, size_t cap, const char *src) noexcept {
    if (!cap) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0;
    for (; i + 1u < cap && src[i]; ++i) dst[i] = src[i];
    dst[i] = '\0';
}

inline bool str_contains(const char *hay, const char *needle) noexcept {
    return hay && needle && std::strstr(hay, needle) != nullptr;
}

}  // namespace

backend_kind active_backend() noexcept {
#if SBN4_GPU_HIP
    return backend_kind::hip;
#elif SBN4_GPU_CUDA
    return backend_kind::cuda;
#else
    return backend_kind::none;
#endif
}

status device_count(int &count) noexcept {
    count = 0;
#if SBN4_GPU_HIP
    hipError_t e = hipGetDeviceCount(&count);
    return (e == hipSuccess) ? ok_status() : status{code::unsupported, subject::cpu_feature, uint32_t(e)};
#else
    cudaError_t e = cudaGetDeviceCount(&count);
    return (e == cudaSuccess) ? ok_status() : status{code::unsupported, subject::cpu_feature, uint32_t(e)};
#endif
}

status set_device(int device_id) noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipSetDevice(device_id);
    return (e == hipSuccess) ? ok_status() : status{code::unsupported, subject::cpu_feature, uint32_t(e)};
#else
    cudaError_t e = cudaSetDevice(device_id);
    return (e == cudaSuccess) ? ok_status() : status{code::unsupported, subject::cpu_feature, uint32_t(e)};
#endif
}

status query_device(int device_id, device_info &info) noexcept {
    info = {};
    info.backend = active_backend();
    info.device_id = device_id;
#if SBN4_GPU_HIP
    hipDeviceProp_t prop{};
    hipError_t e = hipGetDeviceProperties(&prop, device_id);
    if (e != hipSuccess) return status{code::unsupported, subject::cpu_feature, uint32_t(e)};
    copy_str(info.name, sizeof(info.name), prop.name);
    copy_str(info.arch, sizeof(info.arch), prop.gcnArchName);
    // Strip trailing feature suffixes like ":xnack-" for clean arch key matching
    for (char *p = info.arch; *p; ++p) {
        if (*p == ':') {
            *p = '\0';
            break;
        }
    }
    info.multiprocessors = uint32_t(prop.multiProcessorCount);
    info.warp_size = uint32_t(prop.warpSize);
    info.clock_mhz = uint32_t(prop.clockRate / 1000);
    info.lds_bytes_per_block = uint32_t(prop.sharedMemPerBlock);
    // Strix Halo gfx1151 has 32 MB MALL (L3) beyond L2; report effective cache budget.
    info.l2_cache_bytes = uint32_t(prop.l2CacheSize);
    if (str_contains(info.arch, "gfx1151") && info.l2_cache_bytes < (32u << 20)) info.l2_cache_bytes = 32u << 20;
    info.total_vram_bytes = uint64_t(prop.totalGlobalMem);
    info.integrated_unified = (prop.integrated != 0);
    return ok_status();
#else
    cudaDeviceProp prop{};
    cudaError_t e = cudaGetDeviceProperties(&prop, device_id);
    if (e != cudaSuccess) return status{code::unsupported, subject::cpu_feature, uint32_t(e)};
    copy_str(info.name, sizeof(info.name), prop.name);
    std::snprintf(info.arch, sizeof(info.arch), "sm_%d%d", prop.major, prop.minor);
    info.multiprocessors = uint32_t(prop.multiProcessorCount);
    info.warp_size = uint32_t(prop.warpSize);
    int clk_khz = 0;
    (void)cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, device_id);
    info.clock_mhz = clk_khz > 0 ? uint32_t(clk_khz / 1000) : 0u;
    info.lds_bytes_per_block = uint32_t(prop.sharedMemPerBlock);
    info.l2_cache_bytes = uint32_t(prop.l2CacheSize);
    info.total_vram_bytes = uint64_t(prop.totalGlobalMem);
    info.integrated_unified = (prop.integrated != 0);
    return ok_status();
#endif
}

arch_profile default_profile(const device_info &info) noexcept {
    arch_profile p{};
    if (str_contains(info.arch, "gfx1151")) {
        // AMD Radeon 8060S (Strix Halo): 32 MB MALL, unified LPDDR5X, shared TDP with 16C Zen 5
        p.b_batch_log = 6u;       // B_batch = 64 up to c90; P3 MALL budget auto-steps to B=32 on c95/c100!
        p.med_cut = 131072u;      // exact sweet spot measured on gfx1151 across 32K..256K sweep
        p.flat_cap = 262144u;
        p.bucket_cap = 24576u;    // generous cap for Mertens auto-tightening at med_cut=131072 on c100_0+
        p.radix_wgs_per_b = 16u;
        p.bg_cpu_threads = 4u;    // keep TDP headroom for 8060S 2.9 GHz clocks
        p.prefer_zero_copy = false;  // device VRAM keeps L2/MALL atomic caching (hipHostMallocMapped bypasses L2!)
    } else if (str_contains(info.arch, "sm_89") || str_contains(info.arch, "sm_90") ||
               str_contains(info.arch, "sm_100")) {
        // NVIDIA RTX 4090 (Ada sm_89: 128 SM, 72 MB L2, 1 TB/s GDDR6X) & Hopper/Blackwell
        p.b_batch_log = 6u;       // B_batch = 64 -> keeps 32-bit fb_idx-embedded buckets (~64 MB) inside 72 MB L2
        p.med_cut = 65536u;       // packed 16-bit K0c+K3+K4a + warp-interleaved K12 minimizes K12+K3+K4 on sm_89
        p.flat_cap = 262144u;
        p.bucket_cap = 24576u;
        p.radix_wgs_per_b = 16u;
        p.bg_cpu_threads = 16u;   // discrete GPU: 7950X has independent TDP budget
        p.prefer_zero_copy = false;
    } else {
        p.b_batch_log = (info.l2_cache_bytes >= (48u << 20)) ? 5u : 4u;
        p.med_cut = 131072u;
        p.flat_cap = 262144u;
        p.bucket_cap = 24576u;
        p.radix_wgs_per_b = 16u;
        p.bg_cpu_threads = info.integrated_unified ? 4u : 8u;
        p.prefer_zero_copy = false;
    }
    return p;
}

status alloc_device(void **ptr, size_t bytes) noexcept {
    *ptr = nullptr;
#if SBN4_GPU_HIP
    hipError_t e = hipMalloc(ptr, bytes);
    return (e == hipSuccess) ? ok_status() : status{code::insufficient, subject::memory_bytes, uint32_t(e), bytes, 0};
#else
    cudaError_t e = cudaMalloc(ptr, bytes);
    return (e == cudaSuccess) ? ok_status() : status{code::insufficient, subject::memory_bytes, uint32_t(e), bytes, 0};
#endif
}

void free_device(void *ptr) noexcept {
    if (!ptr) return;
#if SBN4_GPU_HIP
    (void)hipFree(ptr);
#else
    (void)cudaFree(ptr);
#endif
}

status alloc_host_pinned(void **ptr, size_t bytes) noexcept {
    *ptr = nullptr;
#if SBN4_GPU_HIP
    hipError_t e = hipHostMalloc(ptr, bytes, hipHostMallocMapped);
    return (e == hipSuccess) ? ok_status() : status{code::insufficient, subject::memory_bytes, uint32_t(e), bytes, 0};
#else
    cudaError_t e = cudaHostAlloc(ptr, bytes, cudaHostAllocMapped);
    return (e == cudaSuccess) ? ok_status() : status{code::insufficient, subject::memory_bytes, uint32_t(e), bytes, 0};
#endif
}

void free_host_pinned(void *ptr) noexcept {
    if (!ptr) return;
#if SBN4_GPU_HIP
    (void)hipHostFree(ptr);
#else
    (void)cudaFreeHost(ptr);
#endif
}

status alloc_unified(void **ptr, size_t bytes) noexcept {
    *ptr = nullptr;
#if SBN4_GPU_HIP
    hipError_t e = hipMallocManaged(ptr, bytes, hipMemAttachGlobal);
    return (e == hipSuccess) ? ok_status() : status{code::insufficient, subject::memory_bytes, uint32_t(e), bytes, 0};
#else
    cudaError_t e = cudaMallocManaged(ptr, bytes, cudaMemAttachGlobal);
    return (e == cudaSuccess) ? ok_status() : status{code::insufficient, subject::memory_bytes, uint32_t(e), bytes, 0};
#endif
}

void free_unified(void *ptr) noexcept { free_device(ptr); }

status memcpy_h2d(void *dst, const void *src, size_t bytes, stream_t st) noexcept {
    if (bytes == 0) return ok_status();
#if SBN4_GPU_HIP
    hipError_t e = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(st));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(st));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status memcpy_d2h(void *dst, const void *src, size_t bytes, stream_t st) noexcept {
    if (bytes == 0) return ok_status();
#if SBN4_GPU_HIP
    hipError_t e = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, static_cast<hipStream_t>(st));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status memset_async(void *dst, int val, size_t bytes, stream_t st) noexcept {
    if (bytes == 0) return ok_status();
#if SBN4_GPU_HIP
    hipError_t e = hipMemsetAsync(dst, val, bytes, static_cast<hipStream_t>(st));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaMemsetAsync(dst, val, bytes, static_cast<cudaStream_t>(st));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status stream_create(stream_t &st) noexcept {
    st = nullptr;
#if SBN4_GPU_HIP
    hipStream_t hs = nullptr;
    hipError_t e = hipStreamCreateWithFlags(&hs, hipStreamNonBlocking);
    st = hs;
    return (e == hipSuccess) ? ok_status() : status{code::insufficient, subject::none, uint32_t(e)};
#else
    cudaStream_t cs = nullptr;
    cudaError_t e = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    st = cs;
    return (e == cudaSuccess) ? ok_status() : status{code::insufficient, subject::none, uint32_t(e)};
#endif
}

void stream_destroy(stream_t st) noexcept {
    if (!st) return;
#if SBN4_GPU_HIP
    (void)hipStreamDestroy(static_cast<hipStream_t>(st));
#else
    (void)cudaStreamDestroy(static_cast<cudaStream_t>(st));
#endif
}

status stream_sync(stream_t st) noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipStreamSynchronize(static_cast<hipStream_t>(st));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(st));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

void stream_flush(stream_t st) noexcept {
#if SBN4_GPU_HIP
    (void)hipStreamQuery(static_cast<hipStream_t>(st));
#else
    (void)cudaStreamQuery(static_cast<cudaStream_t>(st));
#endif
}

status stream_wait_event(stream_t st, event_t ev) noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipStreamWaitEvent(static_cast<hipStream_t>(st), static_cast<hipEvent_t>(ev), 0);
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaStreamWaitEvent(static_cast<cudaStream_t>(st), static_cast<cudaEvent_t>(ev), 0);
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status device_sync() noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipDeviceSynchronize();
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaDeviceSynchronize();
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status event_create(event_t &ev) noexcept {
    ev = nullptr;
#if SBN4_GPU_HIP
    hipEvent_t he = nullptr;
    hipError_t e = hipEventCreate(&he);
    ev = he;
    return (e == hipSuccess) ? ok_status() : status{code::insufficient, subject::none, uint32_t(e)};
#else
    cudaEvent_t ce = nullptr;
    cudaError_t e = cudaEventCreate(&ce);
    ev = ce;
    return (e == cudaSuccess) ? ok_status() : status{code::insufficient, subject::none, uint32_t(e)};
#endif
}

status event_create_fast(event_t &ev) noexcept {
    ev = nullptr;
#if SBN4_GPU_HIP
    hipEvent_t he = nullptr;
    hipError_t e = hipEventCreateWithFlags(&he, hipEventDisableTiming);
    ev = he;
    return (e == hipSuccess) ? ok_status() : status{code::insufficient, subject::none, uint32_t(e)};
#else
    cudaEvent_t ce = nullptr;
    cudaError_t e = cudaEventCreateWithFlags(&ce, cudaEventDisableTiming);
    ev = ce;
    return (e == cudaSuccess) ? ok_status() : status{code::insufficient, subject::none, uint32_t(e)};
#endif
}

void event_destroy(event_t ev) noexcept {
    if (!ev) return;
#if SBN4_GPU_HIP
    (void)hipEventDestroy(static_cast<hipEvent_t>(ev));
#else
    (void)cudaEventDestroy(static_cast<cudaEvent_t>(ev));
#endif
}

status event_record(event_t ev, stream_t st) noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipEventRecord(static_cast<hipEvent_t>(ev), static_cast<hipStream_t>(st));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(st));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

void event_flush(event_t ev) noexcept {
    if (!ev) return;
#if SBN4_GPU_HIP
    (void)hipEventQuery(static_cast<hipEvent_t>(ev));
#else
    (void)cudaEventQuery(static_cast<cudaEvent_t>(ev));
#endif
}

status event_sync(event_t ev) noexcept {
#if SBN4_GPU_HIP
    hipError_t e = hipEventSynchronize(static_cast<hipEvent_t>(ev));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaEventSynchronize(static_cast<cudaEvent_t>(ev));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status event_elapsed_ms(float &ms, event_t start, event_t stop) noexcept {
    ms = 0.0f;
#if SBN4_GPU_HIP
    hipError_t e = hipEventElapsedTime(&ms, static_cast<hipEvent_t>(start), static_cast<hipEvent_t>(stop));
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    cudaError_t e = cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(stop));
    return (e == cudaSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status module_load_file(const char *path, module_t &mod) noexcept {
    mod = nullptr;
    if (!path) return status{code::unsupported, subject::domain};
#if SBN4_GPU_HIP
    hipModule_t hm = nullptr;
    hipError_t e = hipModuleLoad(&hm, path);
    if (e != hipSuccess) {
        (void)hipGetLastError();
        return status{code::io, subject::none, uint32_t(e)};
    }
    mod = hm;
    return ok_status();
#else
    // Ensure CUDA primary context is active before driver API call
    (void)cudaFree(nullptr);
    CUmodule cm = nullptr;
    CUresult e = cuModuleLoad(&cm, path);
    mod = cm;
    return (e == CUDA_SUCCESS) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

status module_load_data(const void *image, size_t /*bytes*/, module_t &mod) noexcept {
    mod = nullptr;
    if (!image) return status{code::unsupported, subject::domain};
#if SBN4_GPU_HIP
    hipModule_t hm = nullptr;
    hipError_t e = hipModuleLoadData(&hm, image);
    if (e != hipSuccess) {
        (void)hipGetLastError();
        return status{code::io, subject::none, uint32_t(e)};
    }
    mod = hm;
    return ok_status();
#else
    (void)cudaFree(nullptr);
    CUmodule cm = nullptr;
    CUresult e = cuModuleLoadData(&cm, image);
    mod = cm;
    return (e == CUDA_SUCCESS) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

void module_unload(module_t mod) noexcept {
    if (!mod) return;
#if SBN4_GPU_HIP
    (void)hipModuleUnload(static_cast<hipModule_t>(mod));
#else
    (void)cuModuleUnload(static_cast<CUmodule>(mod));
#endif
}

status module_get_func(module_t mod, const char *symbol, func_t &fn) noexcept {
    fn = nullptr;
    if (!mod || !symbol) return status{code::unsupported, subject::domain};
#if SBN4_GPU_HIP
    hipFunction_t hf = nullptr;
    hipError_t e = hipModuleGetFunction(&hf, static_cast<hipModule_t>(mod), symbol);
    if (e != hipSuccess) {
        (void)hipGetLastError();
        return status{code::unsupported, subject::none, uint32_t(e)};
    }
    fn = hf;
    return ok_status();
#else
    CUfunction cf = nullptr;
    CUresult e = cuModuleGetFunction(&cf, static_cast<CUmodule>(mod), symbol);
    fn = cf;
    return (e == CUDA_SUCCESS) ? ok_status() : status{code::unsupported, subject::none, uint32_t(e)};
#endif
}

status launch_func(func_t fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                   uint32_t shared_bytes, stream_t st, void **kernel_params) noexcept {
    if (!fn) return status{code::unsupported, subject::domain};
#if SBN4_GPU_HIP
    hipError_t e = hipModuleLaunchKernel(static_cast<hipFunction_t>(fn), gx, gy, gz, bx, by, bz, shared_bytes,
                                         static_cast<hipStream_t>(st), kernel_params, nullptr);
    return (e == hipSuccess) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#else
    CUresult e = cuLaunchKernel(static_cast<CUfunction>(fn), gx, gy, gz, bx, by, bz, shared_bytes,
                                static_cast<CUstream>(st), kernel_params, nullptr);
    return (e == CUDA_SUCCESS) ? ok_status() : status{code::io, subject::none, uint32_t(e)};
#endif
}

}  // namespace sbn4::gpu
