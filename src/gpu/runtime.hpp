// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host-side GPU runtime abstraction (never exposes <hip/hip_runtime.h> or <cuda_runtime.h>).
// Supports ROCm HIP (AMD RDNA/CDNA), native CUDA (NVIDIA Ada/Hopper/Blackwell), and Level-2 external
// per-GPU assembly Code Object loading (.hsaco / .ptx / .cubin).
#pragma once
#include "common/status.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::gpu {

enum class backend_kind : uint8_t {
    none = 0,
    hip = 1,
    cuda = 2,
};

struct device_info {
    backend_kind backend = backend_kind::none;
    int device_id = -1;
    char name[128]{};
    char arch[32]{};                  // e.g. "gfx1151", "sm_89"
    uint32_t multiprocessors = 0;     // WGPs/CUs on AMD, SMs on NVIDIA
    uint32_t warp_size = 32;          // 32 on RDNA3.5 / Ada, 64 on CDNA
    uint32_t clock_mhz = 0;
    uint32_t lds_bytes_per_block = 0;
    uint32_t l2_cache_bytes = 0;      // effective L2 / MALL cache budget
    uint64_t total_vram_bytes = 0;
    bool integrated_unified = false;  // true on Strix Halo APU (zero-copy unified LPDDR5X)
};

// Auto-tuned per-architecture dispatch parameters (overridable by caller or benchmark probes).
struct arch_profile {
    uint32_t b_batch_log = 4;         // B_batch = 1 << b_batch_log (16 on gfx1151 MALL, 32 on sm_89 72MB L2)
    uint32_t med_cut = 131072u;       // primes < med_cut sieved directly inside 32 KB LDS block kernel
    uint32_t flat_cap = 262144u;      // max large-prime hits per B-poly in flat Wave32 stream
    uint32_t bucket_cap = 16384u;     // max large-prime hits per 32 KB block bucket
    uint32_t radix_wgs_per_b = 16u;   // workgroups per B-poly in LDS radix scatter
    uint32_t bg_cpu_threads = 4u;     // recommended CPU threads for async trial-div + 64-way IFMA cofact
    bool prefer_zero_copy = false;    // host-mapped unified buffers for low-latency APU handoff
};

using stream_t = void *;
using event_t = void *;
using module_t = void *;
using func_t = void *;

// Runtime queries & device selection
backend_kind active_backend() noexcept;
status device_count(int &count) noexcept;
status set_device(int device_id) noexcept;
status query_device(int device_id, device_info &info) noexcept;
arch_profile default_profile(const device_info &info) noexcept;

// Memory management (device VRAM, host-pinned DMA, and APU unified host-mapped zero-copy)
status alloc_device(void **ptr, size_t bytes) noexcept;
void free_device(void *ptr) noexcept;
status alloc_host_pinned(void **ptr, size_t bytes) noexcept;
void free_host_pinned(void *ptr) noexcept;
status alloc_unified(void **ptr, size_t bytes) noexcept;
void free_unified(void *ptr) noexcept;

// Async data transfers & memset
status memcpy_h2d(void *dst, const void *src, size_t bytes, stream_t st = nullptr) noexcept;
status memcpy_d2h(void *dst, const void *src, size_t bytes, stream_t st = nullptr) noexcept;
status memset_async(void *dst, int val, size_t bytes, stream_t st = nullptr) noexcept;

// Streams & events
status stream_create(stream_t &st) noexcept;
void stream_destroy(stream_t st) noexcept;
status stream_sync(stream_t st) noexcept;
void stream_flush(stream_t st) noexcept;  // Non-blocking WDDM/driver queue kick (ensures GPU+CPU async overlap)
status stream_wait_event(stream_t st, event_t ev) noexcept;
status device_sync() noexcept;

status event_create(event_t &ev) noexcept;
status event_create_fast(event_t &ev) noexcept;  // DisableTiming sync-only event (lower WDDM/driver overhead)
void event_destroy(event_t ev) noexcept;
status event_record(event_t ev, stream_t st = nullptr) noexcept;
void event_flush(event_t ev) noexcept;  // Non-blocking event query to force WDDM command-buffer submission
status event_sync(event_t ev) noexcept;
status event_elapsed_ms(float &ms, event_t start, event_t stop) noexcept;

// Level-2 Per-GPU External Assembly Code Object Loader (.hsaco on ROCm, .cubin/.ptx on CUDA Driver API).
// Allows dropping hand-tuned or Python-generated per-GPU assembly kernels into kernels/arch/<arch>/
// and binding them into operator dispatch tables at runtime without modifying upper layers.
status module_load_file(const char *path, module_t &mod) noexcept;
status module_load_data(const void *image, size_t bytes, module_t &mod) noexcept;
void module_unload(module_t mod) noexcept;
status module_get_func(module_t mod, const char *symbol, func_t &fn) noexcept;
status launch_func(func_t fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                   uint32_t shared_bytes, stream_t st, void **kernel_params) noexcept;

}  // namespace sbn4::gpu
