// SPDX-License-Identifier: LGPL-3.0-or-later
// Target-agnostic GPU 128-bit & 256-bit Block Lanczos ABI and Level-2 per-GPU operator dispatch table.
// Safe to include in BOTH device translation units (*.gpu.cpp compiled for AMDGCN/NVPTX) and host C++.
#pragma once
#include "common/status.hpp"
#include "gpu/runtime.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

// 128-bit GF(2) block vector element (16-byte aligned; matches CUDA/HIP uint4 little-endian layout:
//   x = lo[0..31], y = lo[32..63], z = hi[0..31], w = hi[32..63]).
struct alignas(16) gf2_b128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
};
static_assert(sizeof(gf2_b128) == 16u && alignof(gf2_b128) == 16u, "gf2_b128 must match uint4 ABI");

// 256-bit GF(2) block vector element (32-byte aligned; matches two consecutive uint4 loads/stores
// and 1 NVIDIA 32B L2 sector / half of 1 AMD 64B cache line):
//   w[0] -> lo.x/lo.y, w[1] -> lo.z/lo.w, w[2] -> hi.x/hi.y, w[3] -> hi.z/hi.w.
struct alignas(32) gf2_b256 {
    uint64_t w[4]{};
};
static_assert(sizeof(gf2_b256) == 32u && alignof(gf2_b256) == 32u, "gf2_b256 must be 32-byte aligned");

// Cache-blocked 16-bit striped row/col headers:
//   - pass2: covers 2 x 65536 = 131,072 input entries (2.0 MB of uint4 vector -> 100% L2-resident) in 1 single 8B load.
//   - pass4: covers 4 x 65536 = 262,144 input entries (4.0 MB of uint4 vector -> L2/MALL-resident) in 1 single 16B load.
struct alignas(8) gf2_pass2_row {
    uint32_t start = 0;
    uint16_t len0 = 0;
    uint16_t len1 = 0;
};
static_assert(sizeof(gf2_pass2_row) == 8u && alignof(gf2_pass2_row) == 8u, "gf2_pass2_row must be 8 bytes");

struct alignas(16) gf2_pass4_row {
    uint32_t start = 0;
    uint16_t e0 = 0;   // len0
    uint16_t e1 = 0;   // len0 + len1
    uint16_t e2 = 0;   // len0 + len1 + len2
    uint16_t tot = 0;  // len0 + len1 + len2 + len3
    uint32_t pad = 0;
};
static_assert(sizeof(gf2_pass4_row) == 16u && alignof(gf2_pass4_row) == 16u, "gf2_pass4_row must be 16 bytes");

// Device-resident 16-bit striped CSR (for M*v) or CSC (for M^T*u) slice descriptor.
//   pass_width == 1: 65,536 cols/pass (1.0 MB uint4 vector -> locks in 2 MB L2), uses d_p1[num_passes * (num_rows + 1)]
//   pass_width == 2: 131,072 cols/pass (2.0 MB uint4 vector), uses d_p2[num_passes * num_rows]
//   pass_width == 4: 262,144 cols/pass (4.0 MB uint4 vector), uses d_p4[num_passes * num_rows]
struct gf2_gpu_striped_dev {
    uint32_t num_rows = 0;
    uint32_t num_passes = 0;
    uint32_t pass_width = 2;  // 1 (64K/pass), 2 (131K/pass), or 4 (262K/pass)
    uint32_t subwarp_w = 4;   // 2, 4, or 8 lanes per row/col
    const uint32_t *d_p1 = nullptr;       // [num_passes * (num_rows + 1)] when pass_width == 1
    const gf2_pass2_row *d_p2 = nullptr;  // [num_passes * num_rows] when pass_width == 2
    const gf2_pass4_row *d_p4 = nullptr;  // [num_passes * num_rows] when pass_width == 4
    const uint16_t *d_idx = nullptr;      // [sparse_nnz]
};

// 16-bit strip-sorted heavy-row chunk descriptor (sorted ascending by 64K strip for L2/MALL locality).
struct alignas(16) gf2_heavy_chunk {
    uint32_t row = 0;          // sparse row index in [0, heavy_rows)
    uint32_t beg = 0;          // start offset in d_heavy_cols16
    uint32_t end = 0;          // end offset in d_heavy_cols16
    uint32_t strip_flags = 0;  // low 31 bits: 64K strip index `s`; bit 31: is_multi (1 => atomicXor)
};
static_assert(sizeof(gf2_heavy_chunk) == 16u && alignof(gf2_heavy_chunk) == 16u, "gf2_heavy_chunk must be 16 bytes");

// Device-resident GF(2) sparse+dense matrix descriptor uploaded once per solve.
struct gf2_gpu_mat_dev {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    uint32_t dense_rows = 0;       // <= 64
    uint32_t sparse_rows = 0;      // nrows - dense_rows
    uint32_t sparse_nnz = 0;
    uint32_t subwarp_w = 8;        // 8 or 16 lanes per row/col (flat CSR/CSC)
    uint32_t multiprocessors = 20; // device CU/SM count for grid-stride reduction sizing
    bool stream_indices = false;   // non-temporal streaming loads on flat row_cols / col_rows
    bool use_striped = false;      // true when striped 16-bit CSR/CSC is uploaded

    uint32_t heavy_rows = 0;        // contiguous prefix [0, heavy_rows) handled by strip-sorted 16-bit heavy chunks
    uint32_t heavy_multi_rows = 0;  // prefix [0, heavy_multi_rows) containing multi-chunk rows requiring zero + atomicXor
    uint32_t heavy_num_chunks = 0;  // number of chunks in d_heavy_chunks

    const uint64_t *d_dense_cols = nullptr;           // [ncols]
    const uint32_t *d_row_ptr = nullptr;              // [sparse_rows + 1] (flat mode)
    const uint32_t *d_row_cols = nullptr;             // [sparse_nnz]      (flat mode)
    const uint32_t *d_col_ptr = nullptr;              // [ncols + 1]       (flat mode)
    const uint32_t *d_col_rows = nullptr;             // [sparse_nnz]      (flat mode)
    const gf2_heavy_chunk *d_heavy_chunks = nullptr;  // [heavy_num_chunks]
    const uint16_t *d_heavy_cols16 = nullptr;         // [heavy_nnz] 16-bit strip-local col offsets

    gf2_gpu_striped_dev csr_s{};             // 16-bit column-striped CSR (for M * v tail [heavy_rows, sparse_rows))
    gf2_gpu_striped_dev csc_s{};             // 16-bit row-striped CSC    (for M^T * u)
};

// Per-iteration Montgomery (1995) 128x128 update matrices copied H2D (~6.2 KB without F, ~8.2 KB with F).
// F is placed last so the common `!has_f` case transfers only `offsetof(gf2_gpu_bl_params, F)` bytes.
struct alignas(16) gf2_gpu_bl_params {
    gf2_b128 D[128]{};
    gf2_b128 E[128]{};
    gf2_b128 CX[128]{};
    gf2_b128 m0{};
    uint32_t has_f = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
    gf2_b128 F[128]{};
};
static_assert(offsetof(gf2_gpu_bl_params, F) == 6176u, "gf2_gpu_bl_params layout mismatch");
static_assert(sizeof(gf2_gpu_bl_params) == 8224u, "gf2_gpu_bl_params size mismatch");

// Per-iteration Montgomery (1995) 256x256 update matrices copied H2D (~24.6 KB without F, ~32.8 KB with F).
// F is placed last so the common `!has_f` case transfers only `offsetof(gf2_gpu_bl256_params, F)` bytes.
struct alignas(32) gf2_gpu_bl256_params {
    gf2_b256 D[256]{};
    gf2_b256 E[256]{};
    gf2_b256 CX[256]{};
    gf2_b256 m0{};
    uint32_t has_f = 0;
    uint32_t pad[7]{};
    gf2_b256 F[256]{};
};
static_assert(offsetof(gf2_gpu_bl256_params, F) == 24640u, "gf2_gpu_bl256_params layout mismatch");
static_assert(sizeof(gf2_gpu_bl256_params) == 32832u, "gf2_gpu_bl256_params size mismatch");

// Level-2 Per-GPU Operator Dispatch Table for 128-bit & 256-bit GF(2) Block Lanczos.
struct gf2_gpu_ops {
    // 128-bit operators
    status (*spmv_m)(const gf2_gpu_mat_dev &m, const gf2_b128 *d_v, gf2_b128 *d_y_sparse,
                     gpu::stream_t st) noexcept = nullptr;
    status (*dense_m)(const gf2_gpu_mat_dev &m, const gf2_b128 *d_v, gf2_b128 *d_y_dense,
                      gpu::stream_t st) noexcept = nullptr;
    status (*spmv_mt)(const gf2_gpu_mat_dev &m, const gf2_b128 *d_u_sparse, const gf2_b128 *d_y_dense,
                      gf2_b128 *d_out, gpu::stream_t st) noexcept = nullptr;
    // Computes symmetric upper-block 32x32 halves of T1 = v0^T * vn and T2 = vn^T * vn into d_gram[0..256).
    status (*gram2_sym)(const gf2_b128 *d_v0, const gf2_b128 *d_vn, uint32_t ncols, uint32_t multiprocessors,
                        gf2_b128 *d_gram, gpu::stream_t st) noexcept = nullptr;
    // Computes general 128x128 Gram product out = A^T * B into d_out[0..128) (used for it < 4 vt_v0).
    status (*gram1)(const gf2_b128 *d_a, const gf2_b128 *d_b, uint32_t ncols, uint32_t multiprocessors,
                    gf2_b128 *d_out, gpu::stream_t st) noexcept = nullptr;
    // Phase 5 update: vnext = (vnext & m0) ^ v0*D ^ v1*E (^ v2*F), X ^= v0*CX, plus block-0 zero of y_dense & gram.
    status (*update)(const gf2_b128 *d_v0, const gf2_b128 *d_v1, const gf2_b128 *d_v2, gf2_b128 *d_vnext,
                     gf2_b128 *d_x, const gf2_gpu_bl_params *d_params, uint32_t ncols, bool has_f,
                     gf2_b128 *d_y_dense_zero, gf2_b128 *d_gram_zero, gpu::stream_t st) noexcept = nullptr;
    status (*xor_inplace)(gf2_b128 *d_dst, const gf2_b128 *d_src, uint32_t ncols, gpu::stream_t st) noexcept = nullptr;

    // 256-bit operators
    status (*spmv_m_256)(const gf2_gpu_mat_dev &m, const gf2_b256 *d_v, gf2_b256 *d_y_sparse,
                         gpu::stream_t st) noexcept = nullptr;
    status (*dense_m_256)(const gf2_gpu_mat_dev &m, const gf2_b256 *d_v, gf2_b256 *d_y_dense,
                          gpu::stream_t st) noexcept = nullptr;
    status (*spmv_mt_256)(const gf2_gpu_mat_dev &m, const gf2_b256 *d_u_sparse, const gf2_b256 *d_y_dense,
                          gf2_b256 *d_out, gpu::stream_t st) noexcept = nullptr;
    // Computes symmetric upper-block 32x32 halves of T1 = v0^T * vn and T2 = vn^T * vn into d_gram[0..512).
    status (*gram2_sym_256)(const gf2_b256 *d_v0, const gf2_b256 *d_vn, uint32_t ncols, uint32_t multiprocessors,
                            gf2_b256 *d_gram, gpu::stream_t st) noexcept = nullptr;
    // Computes general 256x256 Gram product out = A^T * B into d_out[0..256) (used for it < 4 vt_v0).
    status (*gram1_256)(const gf2_b256 *d_a, const gf2_b256 *d_b, uint32_t ncols, uint32_t multiprocessors,
                        gf2_b256 *d_out, gpu::stream_t st) noexcept = nullptr;
    // Phase 5 256-bit update + block-0 zero of y_dense[0..64) & gram[0..768).
    status (*update_256)(const gf2_b256 *d_v0, const gf2_b256 *d_v1, const gf2_b256 *d_v2, gf2_b256 *d_vnext,
                         gf2_b256 *d_x, const gf2_gpu_bl256_params *d_params, uint32_t ncols, bool has_f,
                         gf2_b256 *d_y_dense_zero, gf2_b256 *d_gram_zero, gpu::stream_t st) noexcept = nullptr;
    status (*xor_inplace_256)(gf2_b256 *d_dst, const gf2_b256 *d_src, uint32_t ncols,
                              gpu::stream_t st) noexcept = nullptr;

    // Optional Level-2 external per-GPU assembly Code Object overrides (.hsaco / .cubin / .ptx)
    gpu::module_t arch_mod = nullptr;
    gpu::func_t fn_spmv_m = nullptr;
    gpu::func_t fn_spmv_mt = nullptr;
    gpu::func_t fn_gram2 = nullptr;
    gpu::func_t fn_update = nullptr;
};

gf2_gpu_ops gf2_gpu_default_ops(const gpu::device_info &info) noexcept;
status gf2_gpu_bind_arch_module(gf2_gpu_ops &ops, const char *module_path) noexcept;
void gf2_gpu_release_ops(gf2_gpu_ops &ops) noexcept;

}  // namespace sbn4::factor
