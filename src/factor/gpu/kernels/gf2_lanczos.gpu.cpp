// SPDX-License-Identifier: LGPL-3.0-or-later
// Single-source ROCm HIP (AMD RDNA/CDNA) & CUDA (NVIDIA Ada/Hopper/Blackwell) 128-bit GF(2) Block Lanczos kernels.
// Architecture:
//   - k_bl128_spmv_m_kernel  : Adaptive 8/16-lane sub-warp CSR SpMV (uint4 128-bit gathers + non-temporal index stream)
//   - k_bl128_dense_m_kernel : Warp bit-parallel M_dense * v0 (dense_rows <= 64, 6 KB LDS, 0 bank conflicts)
//   - k_bl128_spmv_mt_kernel : Fused CSC SpMV + 4 KB LDS 4-bit M4R dense strip (nibbles split across sub-warp lanes!)
//   - k_bl128_gram2_kernel   : Symmetric upper-block 128x128 Gram (T1=v0^T*vn, T2=vn^T*vn; 20 VGPR accumulators, 8 KB LDS)
//   - k_bl128_gram1_kernel   : General 128x128 Gram (A^T*B for initial vt_v0 when it < 4)
//   - k_bl128_update_kernel  : 2-pass 16 KB LDS 4-bit M4R update keeping vnext in registers (single write!) + next-iter zero
//   - k_bl128_xor_kernel     : Vectorized uint4 in-place XOR (X ^= Y)
// Uses Level-1 per-GPU primitives from src/gpu/prim/ and exposes Level-2 external Code Object hooks.
#include "factor/gpu/gf2_gpu_ops.hpp"
#include "gpu/compat.hpp"
#include "gpu/prim/prim.hpp"
#include <cstdint>

namespace sbn4::factor {

namespace {

using gpu::dev::shfl_xor32;

SBN4_GPU_DEV uint4 xor4(uint4 a, uint4 b) noexcept {
    return make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}

SBN4_GPU_DEV uint4 and4(uint4 a, uint4 b) noexcept {
    return make_uint4(a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w);
}

SBN4_GPU_DEV void atomic_xor_u4(uint4 *dst, uint4 v) noexcept {
    auto *p = reinterpret_cast<uint32_t *>(dst);
    if (v.x) atomicXor(p + 0u, v.x);
    if (v.y) atomicXor(p + 1u, v.y);
    if (v.z) atomicXor(p + 2u, v.z);
    if (v.w) atomicXor(p + 3u, v.w);
}

SBN4_GPU_GLOBAL void k_bl128_zero_u4_kernel(uint4 *__restrict__ dst, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < count) dst[i] = make_uint4(0u, 0u, 0u, 0u);
}

// Heavy-row strip-sorted 16-bit chunked 128-thread CSR SpMV for rows [0, heavy_rows) whose degree
// exceeds subwarp balance (e.g. GNFS small primes with >2048 nonzeros). Chunks are sorted ascending
// by 64K strip so all CUs/SMs stream through one L2/MALL-resident v_base strip at a time.
SBN4_GPU_GLOBAL __launch_bounds__(128) void k_bl128_spmv_heavy_m_kernel(
    const gf2_heavy_chunk *__restrict__ chunks, const uint16_t *__restrict__ heavy_cols16,
    const uint4 *__restrict__ v, uint4 *__restrict__ y_sparse) {
    SBN4_GPU_SHARED uint4 s_warp[4];
    const gf2_heavy_chunk ch = chunks[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t strip = ch.strip_flags & 0x7fffffffu;
    const bool is_multi = (ch.strip_flags >> 31u) != 0u;
    const uint4 *__restrict__ v_base = v + (static_cast<size_t>(strip) << 16u);

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    uint32_t p = ch.beg + tid;
    for (; p + 128u < ch.end; p += 256u) {
        const uint4 v0 = v_base[heavy_cols16[p]];
        const uint4 v1 = v_base[heavy_cols16[p + 128u]];
        acc.x ^= v0.x ^ v1.x;
        acc.y ^= v0.y ^ v1.y;
        acc.z ^= v0.z ^ v1.z;
        acc.w ^= v0.w ^ v1.w;
    }
    if (p < ch.end) {
        const uint4 v0 = v_base[heavy_cols16[p]];
        acc.x ^= v0.x;
        acc.y ^= v0.y;
        acc.z ^= v0.z;
        acc.w ^= v0.w;
    }

#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1u) {
        acc.x ^= shfl_xor32(acc.x, static_cast<int>(off));
        acc.y ^= shfl_xor32(acc.y, static_cast<int>(off));
        acc.z ^= shfl_xor32(acc.z, static_cast<int>(off));
        acc.w ^= shfl_xor32(acc.w, static_cast<int>(off));
    }
    if (lane == 0u) s_warp[warp] = acc;
    SBN4_GPU_SYNC();
    if (tid == 0u) {
        uint4 sum = s_warp[0];
#pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) sum = xor4(sum, s_warp[w]);
        if (is_multi) {
            atomic_xor_u4(y_sparse + ch.row, sum);
        } else {
            y_sparse[ch.row] = sum;
        }
    }
}

// ============================================================================
// K1: Adaptive sub-warp 128-bit CSR SpMV: y_sparse = M_sparse * v
// ============================================================================
template <uint32_t kSub, bool kStream>
SBN4_GPU_GLOBAL void k_bl128_spmv_m_kernel(const uint32_t *__restrict__ row_ptr,
                                           const uint32_t *__restrict__ row_cols, uint32_t sparse_rows,
                                           const uint4 *__restrict__ v, uint4 *__restrict__ y_sparse) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < sparse_rows);

    const uint32_t k = valid ? row_ptr[r] : 0u;
    const uint32_t end = valid ? row_ptr[r + 1u] : 0u;

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    uint32_t p = k + sub;
    for (; p + kSub < end; p += 2u * kSub) {
        const uint32_t c0 = kStream ? gpu::prim::stream_load_u32(row_cols + p) : row_cols[p];
        const uint32_t c1 = kStream ? gpu::prim::stream_load_u32(row_cols + p + kSub) : row_cols[p + kSub];
        const uint4 v0 = v[c0];
        const uint4 v1 = v[c1];
        acc.x ^= v0.x ^ v1.x;
        acc.y ^= v0.y ^ v1.y;
        acc.z ^= v0.z ^ v1.z;
        acc.w ^= v0.w ^ v1.w;
    }
    if (p < end) {
        const uint32_t c0 = kStream ? gpu::prim::stream_load_u32(row_cols + p) : row_cols[p];
        const uint4 v0 = v[c0];
        acc.x ^= v0.x;
        acc.y ^= v0.y;
        acc.z ^= v0.z;
        acc.w ^= v0.w;
    }

    // All 32 warp lanes must participate unconditionally in shfl_xor32!
#pragma unroll
    for (uint32_t off = kSub >> 1; off >= 1u; off >>= 1) {
        acc.x ^= shfl_xor32(acc.x, static_cast<int>(off));
        acc.y ^= shfl_xor32(acc.y, static_cast<int>(off));
        acc.z ^= shfl_xor32(acc.z, static_cast<int>(off));
        acc.w ^= shfl_xor32(acc.w, static_cast<int>(off));
    }

    if (valid && sub == 0u) y_sparse[r] = acc;
}

// ============================================================================
// K2: Dense top-strip matvec: y_dense[0..dense_rows) = M_dense * v0
// Each Wave32/Warp32 lane owns 2 output rows (lane and lane+32). 6 KB LDS.
// ============================================================================
SBN4_GPU_GLOBAL void k_bl128_dense_m_kernel(const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                            uint32_t ncols, const uint4 *__restrict__ v0,
                                            uint4 *__restrict__ y_dense) {
    SBN4_GPU_SHARED uint64_t s_dc[8][32];
    SBN4_GPU_SHARED uint4 s_v[8][32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t shift = 31u - lane;

    uint4 acc0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 acc1 = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t base = blockIdx.x * 256u; base < ncols; base += gridDim.x * 256u) {
        const uint32_t idx = base + threadIdx.x;
        s_dc[warp][lane] = (idx < ncols) ? dense_cols[idx] : 0ull;
        s_v[warp][lane] = (idx < ncols) ? v0[idx] : make_uint4(0u, 0u, 0u, 0u);
        SBN4_GPU_SYNC();

#pragma unroll 4
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint64_t dm = s_dc[warp][k];
            const uint4 vv = s_v[warp][k];
            const uint32_t lo = static_cast<uint32_t>(dm);
            const uint32_t hi = static_cast<uint32_t>(dm >> 32u);
            const uint32_t m0 = static_cast<uint32_t>(static_cast<int32_t>(lo << shift) >> 31);
            const uint32_t m1 = static_cast<uint32_t>(static_cast<int32_t>(hi << shift) >> 31);
            acc0.x ^= vv.x & m0;
            acc0.y ^= vv.y & m0;
            acc0.z ^= vv.z & m0;
            acc0.w ^= vv.w & m0;
            acc1.x ^= vv.x & m1;
            acc1.y ^= vv.y & m1;
            acc1.z ^= vv.z & m1;
            acc1.w ^= vv.w & m1;
        }
        SBN4_GPU_SYNC();
    }

    // Reduce rows 0..31 across the 8 warps
    s_v[warp][lane] = acc0;
    SBN4_GPU_SYNC();
    if (warp == 0u && lane < dense_rows) {
        uint4 sum = s_v[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) sum = xor4(sum, s_v[w][lane]);
        atomic_xor_u4(y_dense + lane, sum);
    }
    if (dense_rows > 32u) {
        SBN4_GPU_SYNC();
        s_v[warp][lane] = acc1;
        SBN4_GPU_SYNC();
        if (warp == 0u && (lane + 32u) < dense_rows) {
            uint4 sum = s_v[0][lane];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum = xor4(sum, s_v[w][lane]);
            atomic_xor_u4(y_dense + 32u + lane, sum);
        }
    }
}

// ============================================================================
// K3: Fused 128-bit CSC SpMV + dense-strip transpose: out = M^T * u
// When kHasDense=true, builds 4 KB LDS 4-bit M4R table `s_dtab[16][16]` in parallel
// and splits the 16 nibble lookups across all kSub sub-warp lanes (1 or 2 lookups/lane!).
// ============================================================================
template <uint32_t kSub, bool kHasDense, bool kStream>
SBN4_GPU_GLOBAL void k_bl128_spmv_mt_kernel(const uint32_t *__restrict__ col_ptr,
                                            const uint32_t *__restrict__ col_rows,
                                            const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                            uint32_t ncols, const uint4 *__restrict__ u_sparse,
                                            const uint4 *__restrict__ y_dense, uint4 *__restrict__ out) {
    SBN4_GPU_SHARED uint4 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2;
        uint4 sum = make_uint4(0u, 0u, 0u, 0u);
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor4(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor4(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor4(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor4(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t j = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (j < ncols);

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[j];
            if constexpr (kSub == 16u) {
                if ((sub << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[sub][static_cast<uint32_t>((dm >> (sub << 2)) & 15ull)]);
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2)) & 15ull)]);
                }
                if ((n1 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2)) & 15ull)]);
                }
            }
        }
    }

    const uint32_t k = valid ? col_ptr[j] : 0u;
    const uint32_t end = valid ? col_ptr[j + 1u] : 0u;
    uint32_t p = k + sub;
    for (; p + kSub < end; p += 2u * kSub) {
        const uint32_t r0 = kStream ? gpu::prim::stream_load_u32(col_rows + p) : col_rows[p];
        const uint32_t r1 = kStream ? gpu::prim::stream_load_u32(col_rows + p + kSub) : col_rows[p + kSub];
        const uint4 u0 = u_sparse[r0];
        const uint4 u1 = u_sparse[r1];
        acc.x ^= u0.x ^ u1.x;
        acc.y ^= u0.y ^ u1.y;
        acc.z ^= u0.z ^ u1.z;
        acc.w ^= u0.w ^ u1.w;
    }
    if (p < end) {
        const uint32_t r0 = kStream ? gpu::prim::stream_load_u32(col_rows + p) : col_rows[p];
        const uint4 u0 = u_sparse[r0];
        acc.x ^= u0.x;
        acc.y ^= u0.y;
        acc.z ^= u0.z;
        acc.w ^= u0.w;
    }

#pragma unroll
    for (uint32_t off = kSub >> 1; off >= 1u; off >>= 1) {
        acc.x ^= shfl_xor32(acc.x, static_cast<int>(off));
        acc.y ^= shfl_xor32(acc.y, static_cast<int>(off));
        acc.z ^= shfl_xor32(acc.z, static_cast<int>(off));
        acc.w ^= shfl_xor32(acc.w, static_cast<int>(off));
    }

    if (valid && sub == 0u) out[j] = acc;
}

// ============================================================================
// K3a: Cache-blocked 16-bit striped SpMV (pass1: 65,536 cols/pass = 1.0 MB v_base)
// Zero sub-strip branching/select; 4 B/row CSR pointers; locks 1.0 MB v_base inside 2 MB L2!
// ============================================================================
template <uint32_t kSub, bool kHasDense, bool kAccum>
SBN4_GPU_GLOBAL void k_bl128_spmv_pass1_kernel(const uint32_t *__restrict__ row_ptr,
                                               const uint16_t *__restrict__ idx,
                                               const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                               uint32_t num_rows, const uint4 *__restrict__ v_base,
                                               const uint4 *__restrict__ y_dense, uint4 *__restrict__ out) {
    SBN4_GPU_SHARED uint4 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2;
        uint4 sum = make_uint4(0u, 0u, 0u, 0u);
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor4(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor4(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor4(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor4(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < num_rows);

    const uint32_t start = valid ? row_ptr[r] : 0u;
    const uint32_t end = valid ? row_ptr[r + 1u] : 0u;
    const bool nonempty = (start < end);

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kAccum) {
        if (valid && sub == 0u && nonempty) acc = out[r];
    }
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[r];
            if constexpr (kSub == 2u) {
#pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t nib = sub + (t << 1);
                    if ((nib << 2) < dense_rows) {
                        acc = xor4(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2)) & 15ull)]);
                    }
                }
            } else if constexpr (kSub == 4u) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t nib = sub + (t << 2);
                    if ((nib << 2) < dense_rows) {
                        acc = xor4(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2)) & 15ull)]);
                    }
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2)) & 15ull)]);
                }
                if ((n1 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2)) & 15ull)]);
                }
            }
        }
    }

    uint32_t p = start + sub;
    for (; p + kSub < end; p += 2u * kSub) {
        const uint4 v0 = v_base[idx[p]];
        const uint4 v1 = v_base[idx[p + kSub]];
        acc.x ^= v0.x ^ v1.x;
        acc.y ^= v0.y ^ v1.y;
        acc.z ^= v0.z ^ v1.z;
        acc.w ^= v0.w ^ v1.w;
    }
    if (p < end) {
        const uint4 v0 = v_base[idx[p]];
        acc.x ^= v0.x;
        acc.y ^= v0.y;
        acc.z ^= v0.z;
        acc.w ^= v0.w;
    }

#pragma unroll
    for (uint32_t d = kSub >> 1; d >= 1u; d >>= 1) {
        acc.x ^= shfl_xor32(acc.x, static_cast<int>(d));
        acc.y ^= shfl_xor32(acc.y, static_cast<int>(d));
        acc.z ^= shfl_xor32(acc.z, static_cast<int>(d));
        acc.w ^= shfl_xor32(acc.w, static_cast<int>(d));
    }

    if (valid && sub == 0u) {
        if constexpr (!kAccum) {
            out[r] = acc;
        } else if (nonempty) {
            out[r] = acc;
        }
    }
}

// ============================================================================
// K3b: Cache-blocked 16-bit striped SpMV (pass2: 131,072 cols/pass = 2 MB v_base)
// Unified for both M * v (kHasDense=false) and M^T * u (kHasDense=true on pass 0).
// ============================================================================
template <uint32_t kSub, bool kHasDense, bool kAccum>
SBN4_GPU_GLOBAL void k_bl128_spmv_pass2_kernel(const gf2_pass2_row *__restrict__ rows,
                                               const uint16_t *__restrict__ idx,
                                               const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                               uint32_t num_rows, const uint4 *__restrict__ v_base,
                                               const uint4 *__restrict__ y_dense, uint4 *__restrict__ out) {
    SBN4_GPU_SHARED uint4 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2;
        uint4 sum = make_uint4(0u, 0u, 0u, 0u);
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor4(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor4(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor4(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor4(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < num_rows);

    const gf2_pass2_row hdr = valid ? rows[r] : gf2_pass2_row{};
    const uint32_t start = hdr.start;
    const uint32_t len0 = hdr.len0;
    const uint32_t tot = len0 + static_cast<uint32_t>(hdr.len1);

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kAccum) {
        if (valid && sub == 0u && tot > 0u) acc = out[r];
    }
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[r];
            if constexpr (kSub == 4u) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t nib = sub + (t << 2);
                    if ((nib << 2) < dense_rows) {
                        acc = xor4(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2)) & 15ull)]);
                    }
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2)) & 15ull)]);
                }
                if ((n1 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2)) & 15ull)]);
                }
            }
        }
    }

    uint32_t off = sub;
    for (; off + kSub < tot; off += 2u * kSub) {
        const uint32_t c0 = static_cast<uint32_t>(idx[start + off]) + ((off >= len0) ? 65536u : 0u);
        const uint32_t off1 = off + kSub;
        const uint32_t c1 = static_cast<uint32_t>(idx[start + off1]) + ((off1 >= len0) ? 65536u : 0u);
        const uint4 v0 = v_base[c0];
        const uint4 v1 = v_base[c1];
        acc.x ^= v0.x ^ v1.x;
        acc.y ^= v0.y ^ v1.y;
        acc.z ^= v0.z ^ v1.z;
        acc.w ^= v0.w ^ v1.w;
    }
    if (off < tot) {
        const uint32_t c0 = static_cast<uint32_t>(idx[start + off]) + ((off >= len0) ? 65536u : 0u);
        const uint4 v0 = v_base[c0];
        acc.x ^= v0.x;
        acc.y ^= v0.y;
        acc.z ^= v0.z;
        acc.w ^= v0.w;
    }

#pragma unroll
    for (uint32_t d = kSub >> 1; d >= 1u; d >>= 1) {
        acc.x ^= shfl_xor32(acc.x, static_cast<int>(d));
        acc.y ^= shfl_xor32(acc.y, static_cast<int>(d));
        acc.z ^= shfl_xor32(acc.z, static_cast<int>(d));
        acc.w ^= shfl_xor32(acc.w, static_cast<int>(d));
    }

    if (valid && sub == 0u) {
        if constexpr (!kAccum) {
            out[r] = acc;
        } else if (tot > 0u) {
            out[r] = acc;
        }
    }
}

// ============================================================================
// K3c: Cache-blocked 16-bit striped SpMV (pass4: 262,144 cols/pass = 4 MB v_base)
// ============================================================================
template <uint32_t kSub, bool kHasDense, bool kAccum>
SBN4_GPU_GLOBAL void k_bl128_spmv_pass4_kernel(const gf2_pass4_row *__restrict__ rows,
                                               const uint16_t *__restrict__ idx,
                                               const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                               uint32_t num_rows, const uint4 *__restrict__ v_base,
                                               const uint4 *__restrict__ y_dense, uint4 *__restrict__ out) {
    SBN4_GPU_SHARED uint4 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2;
        uint4 sum = make_uint4(0u, 0u, 0u, 0u);
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor4(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor4(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor4(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor4(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < num_rows);

    const gf2_pass4_row hdr = valid ? rows[r] : gf2_pass4_row{};
    const uint32_t start = hdr.start;
    const uint32_t e0 = hdr.e0;
    const uint32_t e1 = hdr.e1;
    const uint32_t e2 = hdr.e2;
    const uint32_t tot = hdr.tot;

    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kAccum) {
        if (valid && sub == 0u && tot > 0u) acc = out[r];
    }
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[r];
            if constexpr (kSub == 4u) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t nib = sub + (t << 2);
                    if ((nib << 2) < dense_rows) {
                        acc = xor4(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2)) & 15ull)]);
                    }
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2)) & 15ull)]);
                }
                if ((n1 << 2) < dense_rows) {
                    acc = xor4(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2)) & 15ull)]);
                }
            }
        }
    }

    uint32_t off = sub;
    for (; off + kSub < tot; off += 2u * kSub) {
        const uint32_t hi0 =
            (static_cast<uint32_t>(off >= e0) + static_cast<uint32_t>(off >= e1) + static_cast<uint32_t>(off >= e2))
            << 16u;
        const uint32_t c0 = static_cast<uint32_t>(idx[start + off]) | hi0;
        const uint32_t off1 = off + kSub;
        const uint32_t hi1 =
            (static_cast<uint32_t>(off1 >= e0) + static_cast<uint32_t>(off1 >= e1) + static_cast<uint32_t>(off1 >= e2))
            << 16u;
        const uint32_t c1 = static_cast<uint32_t>(idx[start + off1]) | hi1;
        const uint4 v0 = v_base[c0];
        const uint4 v1 = v_base[c1];
        acc.x ^= v0.x ^ v1.x;
        acc.y ^= v0.y ^ v1.y;
        acc.z ^= v0.z ^ v1.z;
        acc.w ^= v0.w ^ v1.w;
    }
    if (off < tot) {
        const uint32_t hi0 =
            (static_cast<uint32_t>(off >= e0) + static_cast<uint32_t>(off >= e1) + static_cast<uint32_t>(off >= e2))
            << 16u;
        const uint32_t c0 = static_cast<uint32_t>(idx[start + off]) | hi0;
        const uint4 v0 = v_base[c0];
        acc.x ^= v0.x;
        acc.y ^= v0.y;
        acc.z ^= v0.z;
        acc.w ^= v0.w;
    }

#pragma unroll
    for (uint32_t d = kSub >> 1; d >= 1u; d >>= 1) {
        acc.x ^= shfl_xor32(acc.x, static_cast<int>(d));
        acc.y ^= shfl_xor32(acc.y, static_cast<int>(d));
        acc.z ^= shfl_xor32(acc.z, static_cast<int>(d));
        acc.w ^= shfl_xor32(acc.w, static_cast<int>(d));
    }

    if (valid && sub == 0u) {
        if constexpr (!kAccum) {
            out[r] = acc;
        } else if (tot > 0u) {
            out[r] = acc;
        }
    }
}

// ============================================================================
// K4a: Symmetric upper-block 128x128 dual Gram:
//   d_gram[0..128)   += upper-32x32-blocks(v0^T * vn)
//   d_gram[128..256) += upper-32x32-blocks(vn^T * vn)
// Exploits algebraic symmetry of T1 = V^T B V and T2 = (BV)^T(BV):
// computes 10/16 32x32 blocks per matrix -> 20 VGPR accumulators total (0 spills!), 37.5% less VALU.
// ============================================================================
SBN4_GPU_GLOBAL void k_bl128_gram2_kernel(const uint4 *__restrict__ v0, const uint4 *__restrict__ vn, uint32_t ncols,
                                          uint4 *__restrict__ d_gram) {
    SBN4_GPU_SHARED uint4 s_a[8][32];
    SBN4_GPU_SHARED uint4 s_b[8][32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t shift = 31u - lane;

    uint32_t t1_0x = 0u, t1_0y = 0u, t1_0z = 0u, t1_0w = 0u;
    uint32_t t1_1y = 0u, t1_1z = 0u, t1_1w = 0u;
    uint32_t t1_2z = 0u, t1_2w = 0u;
    uint32_t t1_3w = 0u;

    uint32_t t2_0x = 0u, t2_0y = 0u, t2_0z = 0u, t2_0w = 0u;
    uint32_t t2_1y = 0u, t2_1z = 0u, t2_1w = 0u;
    uint32_t t2_2z = 0u, t2_2w = 0u;
    uint32_t t2_3w = 0u;

    for (uint32_t base = blockIdx.x * 256u; base < ncols; base += gridDim.x * 256u) {
        const uint32_t idx = base + threadIdx.x;
        s_a[warp][lane] = (idx < ncols) ? v0[idx] : make_uint4(0u, 0u, 0u, 0u);
        s_b[warp][lane] = (idx < ncols) ? vn[idx] : make_uint4(0u, 0u, 0u, 0u);
        SBN4_GPU_SYNC();

#pragma unroll 4
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint4 a = s_a[warp][k];
            const uint4 b = s_b[warp][k];

            const uint32_t ma0 = static_cast<uint32_t>(static_cast<int32_t>(a.x << shift) >> 31);
            const uint32_t ma1 = static_cast<uint32_t>(static_cast<int32_t>(a.y << shift) >> 31);
            const uint32_t ma2 = static_cast<uint32_t>(static_cast<int32_t>(a.z << shift) >> 31);
            const uint32_t ma3 = static_cast<uint32_t>(static_cast<int32_t>(a.w << shift) >> 31);
            t1_0x ^= b.x & ma0;
            t1_0y ^= b.y & ma0;
            t1_0z ^= b.z & ma0;
            t1_0w ^= b.w & ma0;
            t1_1y ^= b.y & ma1;
            t1_1z ^= b.z & ma1;
            t1_1w ^= b.w & ma1;
            t1_2z ^= b.z & ma2;
            t1_2w ^= b.w & ma2;
            t1_3w ^= b.w & ma3;

            const uint32_t mb0 = static_cast<uint32_t>(static_cast<int32_t>(b.x << shift) >> 31);
            const uint32_t mb1 = static_cast<uint32_t>(static_cast<int32_t>(b.y << shift) >> 31);
            const uint32_t mb2 = static_cast<uint32_t>(static_cast<int32_t>(b.z << shift) >> 31);
            const uint32_t mb3 = static_cast<uint32_t>(static_cast<int32_t>(b.w << shift) >> 31);
            t2_0x ^= b.x & mb0;
            t2_0y ^= b.y & mb0;
            t2_0z ^= b.z & mb0;
            t2_0w ^= b.w & mb0;
            t2_1y ^= b.y & mb1;
            t2_1z ^= b.z & mb1;
            t2_1w ^= b.w & mb1;
            t2_2z ^= b.z & mb2;
            t2_2w ^= b.w & mb2;
            t2_3w ^= b.w & mb3;
        }
        SBN4_GPU_SYNC();
    }

    // Pass 1: reduce rows 0..31 of T1 and T2
    s_a[warp][lane] = make_uint4(t1_0x, t1_0y, t1_0z, t1_0w);
    s_b[warp][lane] = make_uint4(t2_0x, t2_0y, t2_0z, t2_0w);
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        uint4 s1 = s_a[0][lane];
        uint4 s2 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s1 = xor4(s1, s_a[w][lane]);
            s2 = xor4(s2, s_b[w][lane]);
        }
        atomic_xor_u4(d_gram + lane, s1);
        atomic_xor_u4(d_gram + 128u + lane, s2);
    }
    SBN4_GPU_SYNC();

    // Pass 2: reduce rows 32..63 (upper blocks .y, .z, .w)
    s_a[warp][lane] = make_uint4(0u, t1_1y, t1_1z, t1_1w);
    s_b[warp][lane] = make_uint4(0u, t2_1y, t2_1z, t2_1w);
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        uint4 s1 = s_a[0][lane];
        uint4 s2 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s1 = xor4(s1, s_a[w][lane]);
            s2 = xor4(s2, s_b[w][lane]);
        }
        atomic_xor_u4(d_gram + 32u + lane, s1);
        atomic_xor_u4(d_gram + 128u + 32u + lane, s2);
    }
    SBN4_GPU_SYNC();

    // Pass 3: reduce rows 64..95 (.z, .w) and 96..127 (.w) packed into 3 uint32s
    s_a[warp][lane] = make_uint4(t1_2z, t1_2w, t1_3w, 0u);
    s_b[warp][lane] = make_uint4(t2_2z, t2_2w, t2_3w, 0u);
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        uint4 s1 = s_a[0][lane];
        uint4 s2 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s1 = xor4(s1, s_a[w][lane]);
            s2 = xor4(s2, s_b[w][lane]);
        }
        atomic_xor_u4(d_gram + 64u + lane, make_uint4(0u, 0u, s1.x, s1.y));
        atomic_xor_u4(d_gram + 96u + lane, make_uint4(0u, 0u, 0u, s1.z));
        atomic_xor_u4(d_gram + 128u + 64u + lane, make_uint4(0u, 0u, s2.x, s2.y));
        atomic_xor_u4(d_gram + 128u + 96u + lane, make_uint4(0u, 0u, 0u, s2.z));
    }
}

// ============================================================================
// K4b: General (non-symmetric) 128x128 Gram: d_out[0..128) += A^T * B
// Used only for it < 4 (vt_v0 = v0^T * V0).
// ============================================================================
SBN4_GPU_GLOBAL void k_bl128_gram1_kernel(const uint4 *__restrict__ va, const uint4 *__restrict__ vb, uint32_t ncols,
                                          uint4 *__restrict__ d_out) {
    SBN4_GPU_SHARED uint4 s_a[8][32];
    SBN4_GPU_SHARED uint4 s_b[8][32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t shift = 31u - lane;

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r3 = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t base = blockIdx.x * 256u; base < ncols; base += gridDim.x * 256u) {
        const uint32_t idx = base + threadIdx.x;
        s_a[warp][lane] = (idx < ncols) ? va[idx] : make_uint4(0u, 0u, 0u, 0u);
        s_b[warp][lane] = (idx < ncols) ? vb[idx] : make_uint4(0u, 0u, 0u, 0u);
        SBN4_GPU_SYNC();

#pragma unroll 4
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint4 a = s_a[warp][k];
            const uint4 b = s_b[warp][k];
            const uint32_t m0 = static_cast<uint32_t>(static_cast<int32_t>(a.x << shift) >> 31);
            const uint32_t m1 = static_cast<uint32_t>(static_cast<int32_t>(a.y << shift) >> 31);
            const uint32_t m2 = static_cast<uint32_t>(static_cast<int32_t>(a.z << shift) >> 31);
            const uint32_t m3 = static_cast<uint32_t>(static_cast<int32_t>(a.w << shift) >> 31);
            r0.x ^= b.x & m0;
            r0.y ^= b.y & m0;
            r0.z ^= b.z & m0;
            r0.w ^= b.w & m0;
            r1.x ^= b.x & m1;
            r1.y ^= b.y & m1;
            r1.z ^= b.z & m1;
            r1.w ^= b.w & m1;
            r2.x ^= b.x & m2;
            r2.y ^= b.y & m2;
            r2.z ^= b.z & m2;
            r2.w ^= b.w & m2;
            r3.x ^= b.x & m3;
            r3.y ^= b.y & m3;
            r3.z ^= b.z & m3;
            r3.w ^= b.w & m3;
        }
        SBN4_GPU_SYNC();
    }

    s_a[warp][lane] = r0;
    s_b[warp][lane] = r1;
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        uint4 s0 = s_a[0][lane];
        uint4 s1 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s0 = xor4(s0, s_a[w][lane]);
            s1 = xor4(s1, s_b[w][lane]);
        }
        atomic_xor_u4(d_out + lane, s0);
        atomic_xor_u4(d_out + 32u + lane, s1);
    }
    SBN4_GPU_SYNC();

    s_a[warp][lane] = r2;
    s_b[warp][lane] = r3;
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        uint4 s2 = s_a[0][lane];
        uint4 s3 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s2 = xor4(s2, s_a[w][lane]);
            s3 = xor4(s3, s_b[w][lane]);
        }
        atomic_xor_u4(d_out + 64u + lane, s2);
        atomic_xor_u4(d_out + 96u + lane, s3);
    }
}

// ============================================================================
// K5: Phase 5 4-bit M4R vector update + fused next-iteration zeroing!
//   vnext = (vnext & m0) ^ v0*D ^ v1*E (^ v2*F)
//   X    ^= v0*CX
// 2-pass reuse of 16 KB LDS keeping `vn_reg[kElems]` in registers so `vnext` is written ONCE.
// Block 0 simultaneously zeroes `d_y_dense_zero[0..64)` and `d_gram_zero[0..384)`.
// ============================================================================
SBN4_GPU_DEV void build_m4r_128_lds(const uint4 *__restrict__ mat128, uint4 tab[32][16]) noexcept {
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t id = threadIdx.x + pass * 256u;
        const uint32_t nib = id >> 4;
        const uint32_t val = id & 15u;
        const uint32_t r = nib << 2;
        uint4 s = make_uint4(0u, 0u, 0u, 0u);
        if (val & 1u) s = xor4(s, mat128[r + 0u]);
        if (val & 2u) s = xor4(s, mat128[r + 1u]);
        if (val & 4u) s = xor4(s, mat128[r + 2u]);
        if (val & 8u) s = xor4(s, mat128[r + 3u]);
        tab[nib][val] = s;
    }
}

SBN4_GPU_DEV uint4 eval_m4r_128_lds(const uint4 tab[32][16], uint4 w) noexcept {
    uint4 acc = tab[0][w.x & 15u];
    acc = xor4(acc, tab[1][(w.x >> 4u) & 15u]);
    acc = xor4(acc, tab[2][(w.x >> 8u) & 15u]);
    acc = xor4(acc, tab[3][(w.x >> 12u) & 15u]);
    acc = xor4(acc, tab[4][(w.x >> 16u) & 15u]);
    acc = xor4(acc, tab[5][(w.x >> 20u) & 15u]);
    acc = xor4(acc, tab[6][(w.x >> 24u) & 15u]);
    acc = xor4(acc, tab[7][w.x >> 28u]);

    acc = xor4(acc, tab[8][w.y & 15u]);
    acc = xor4(acc, tab[9][(w.y >> 4u) & 15u]);
    acc = xor4(acc, tab[10][(w.y >> 8u) & 15u]);
    acc = xor4(acc, tab[11][(w.y >> 12u) & 15u]);
    acc = xor4(acc, tab[12][(w.y >> 16u) & 15u]);
    acc = xor4(acc, tab[13][(w.y >> 20u) & 15u]);
    acc = xor4(acc, tab[14][(w.y >> 24u) & 15u]);
    acc = xor4(acc, tab[15][w.y >> 28u]);

    acc = xor4(acc, tab[16][w.z & 15u]);
    acc = xor4(acc, tab[17][(w.z >> 4u) & 15u]);
    acc = xor4(acc, tab[18][(w.z >> 8u) & 15u]);
    acc = xor4(acc, tab[19][(w.z >> 12u) & 15u]);
    acc = xor4(acc, tab[20][(w.z >> 16u) & 15u]);
    acc = xor4(acc, tab[21][(w.z >> 20u) & 15u]);
    acc = xor4(acc, tab[22][(w.z >> 24u) & 15u]);
    acc = xor4(acc, tab[23][w.z >> 28u]);

    acc = xor4(acc, tab[24][w.w & 15u]);
    acc = xor4(acc, tab[25][(w.w >> 4u) & 15u]);
    acc = xor4(acc, tab[26][(w.w >> 8u) & 15u]);
    acc = xor4(acc, tab[27][(w.w >> 12u) & 15u]);
    acc = xor4(acc, tab[28][(w.w >> 16u) & 15u]);
    acc = xor4(acc, tab[29][(w.w >> 20u) & 15u]);
    acc = xor4(acc, tab[30][(w.w >> 24u) & 15u]);
    acc = xor4(acc, tab[31][w.w >> 28u]);
    return acc;
}

template <uint32_t kElems, bool kHasF>
SBN4_GPU_GLOBAL void k_bl128_update_kernel(const uint4 *__restrict__ v0, const uint4 *__restrict__ v1,
                                           const uint4 *__restrict__ v2, uint4 *__restrict__ vnext,
                                           uint4 *__restrict__ x_vec, const gf2_gpu_bl_params *__restrict__ params,
                                           uint32_t ncols, uint4 *__restrict__ d_y_dense_zero,
                                           uint4 *__restrict__ d_gram_zero) {
    SBN4_GPU_SHARED uint4 s_tab0[32][16];
    SBN4_GPU_SHARED uint4 s_tab1[32][16];

    if (blockIdx.x == 0u) {
        if (d_y_dense_zero && threadIdx.x < 64u) d_y_dense_zero[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
        if (d_gram_zero) {
            d_gram_zero[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
            if (threadIdx.x < 128u) d_gram_zero[256u + threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // Pass 1: build D and CX tables in LDS
    build_m4r_128_lds(reinterpret_cast<const uint4 *>(params->D), s_tab0);
    build_m4r_128_lds(reinterpret_cast<const uint4 *>(params->CX), s_tab1);
    SBN4_GPU_SYNC();

    const uint4 m0 = *reinterpret_cast<const uint4 *>(&params->m0);
    const uint32_t base = blockIdx.x * (256u * kElems) + threadIdx.x;
    uint4 vn_reg[kElems];

#pragma unroll
    for (uint32_t e = 0u; e < kElems; ++e) {
        const uint32_t idx = base + e * 256u;
        if (idx < ncols) {
            const uint4 w0 = v0[idx];
            vn_reg[e] = xor4(and4(vnext[idx], m0), eval_m4r_128_lds(s_tab0, w0));
            x_vec[idx] = xor4(x_vec[idx], eval_m4r_128_lds(s_tab1, w0));
        }
    }
    SBN4_GPU_SYNC();

    // Pass 2: build E (and F if needed) tables in LDS, finish vnext in registers, single DRAM store!
    build_m4r_128_lds(reinterpret_cast<const uint4 *>(params->E), s_tab0);
    if constexpr (kHasF) {
        build_m4r_128_lds(reinterpret_cast<const uint4 *>(params->F), s_tab1);
    }
    SBN4_GPU_SYNC();

#pragma unroll
    for (uint32_t e = 0u; e < kElems; ++e) {
        const uint32_t idx = base + e * 256u;
        if (idx < ncols) {
            uint4 res = xor4(vn_reg[e], eval_m4r_128_lds(s_tab0, v1[idx]));
            if constexpr (kHasF) {
                res = xor4(res, eval_m4r_128_lds(s_tab1, v2[idx]));
            }
            vnext[idx] = res;
        }
    }
}

// ============================================================================
// K6: In-place uint4 XOR: dst[i] ^= src[i]
// ============================================================================
SBN4_GPU_GLOBAL void k_bl128_xor_kernel(uint4 *__restrict__ dst, const uint4 *__restrict__ src, uint32_t ncols) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < ncols) dst[idx] = xor4(dst[idx], src[idx]);
}

// ============================================================================
// Operator dispatch wrappers
// ============================================================================
inline native_stream_t to_native_stream(gpu::stream_t st) noexcept { return reinterpret_cast<native_stream_t>(st); }

inline status check_last_launch() noexcept {
#if SBN4_GPU_HIP
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? ok_status() : status{code::io, subject::none, static_cast<uint32_t>(err)};
#else
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? ok_status() : status{code::io, subject::none, static_cast<uint32_t>(err)};
#endif
}

inline uint32_t choose_reduce_grid(uint32_t ncols, uint32_t multiprocessors) noexcept {
    const uint32_t max_b = (ncols + 255u) / 256u;
    uint32_t want = multiprocessors ? (multiprocessors * 8u) : 160u;
    if (want < 32u) want = 32u;
    if (want > 512u) want = 512u;
    return want < max_b ? want : (max_b ? max_b : 1u);
}

template <uint32_t kSub>
status launch_striped_pass1(const gf2_gpu_striped_dev &sp, const uint64_t *d_dense_cols, uint32_t dense_rows,
                            const uint4 *v, const uint4 *y_dense, uint4 *out, native_stream_t stream) noexcept {
    if (sp.num_rows == 0u || sp.num_passes == 0u) return ok_status();
    const uint32_t rows_per_blk = 256u / kSub;
    const dim3 block(256u);
    const dim3 grid((sp.num_rows + rows_per_blk - 1u) / rows_per_blk);
    const size_t ptr_stride = size_t(sp.num_rows) + 1u;

    for (uint32_t p = 0u; p < sp.num_passes; ++p) {
        const uint4 *v_base = v + size_t(p) * 65536u;
        const uint32_t *rp = sp.d_p1 + size_t(p) * ptr_stride;
        const bool accum = (p > 0u);
        const bool has_d = (p == 0u && dense_rows > 0u);
        if (has_d) {
            SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass1_kernel, kSub, true, false, grid, block, 0, stream, rp, sp.d_idx,
                               d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
        } else if (accum) {
            SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass1_kernel, kSub, false, true, grid, block, 0, stream, rp, sp.d_idx,
                               d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
        } else {
            SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass1_kernel, kSub, false, false, grid, block, 0, stream, rp, sp.d_idx,
                               d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
        }
        status st = check_last_launch();
        if (!st.ok()) return st;
    }
    return ok_status();
}

template <uint32_t kSub>
status launch_striped_passes(const gf2_gpu_striped_dev &sp, const uint64_t *d_dense_cols, uint32_t dense_rows,
                             const uint4 *v, const uint4 *y_dense, uint4 *out, native_stream_t stream) noexcept {
    if (sp.num_rows == 0u || sp.num_passes == 0u) return ok_status();
    if (sp.pass_width == 1u) {
        return launch_striped_pass1<kSub>(sp, d_dense_cols, dense_rows, v, y_dense, out, stream);
    }
    const uint32_t rows_per_blk = 256u / kSub;
    const dim3 block(256u);
    const dim3 grid((sp.num_rows + rows_per_blk - 1u) / rows_per_blk);
    const size_t step_in = size_t(sp.pass_width) * 65536u;

    for (uint32_t p = 0u; p < sp.num_passes; ++p) {
        const uint4 *v_base = v + size_t(p) * step_in;
        const bool accum = (p > 0u);
        const bool has_d = (p == 0u && dense_rows > 0u);
        if (sp.pass_width == 2u) {
            const gf2_pass2_row *rows = sp.d_p2 + size_t(p) * sp.num_rows;
            if (has_d) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass2_kernel, kSub, true, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else if (accum) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass2_kernel, kSub, false, true, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass2_kernel, kSub, false, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            }
        } else {
            const gf2_pass4_row *rows = sp.d_p4 + size_t(p) * sp.num_rows;
            if (has_d) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass4_kernel, kSub, true, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else if (accum) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass4_kernel, kSub, false, true, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_pass4_kernel, kSub, false, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            }
        }
        status st = check_last_launch();
        if (!st.ok()) return st;
    }
    return ok_status();
}

status op_spmv_m(const gf2_gpu_mat_dev &m, const gf2_b128 *d_v, gf2_b128 *d_y_sparse, gpu::stream_t st) noexcept {
    if (m.sparse_rows == 0u) return ok_status();
    auto stream = to_native_stream(st);
    const auto *v = reinterpret_cast<const uint4 *>(d_v);
    auto *ys = reinterpret_cast<uint4 *>(d_y_sparse);

    if (m.heavy_rows > 0u && m.heavy_num_chunks > 0u) {
        if (m.heavy_multi_rows > 0u) {
            const dim3 zblk(256u);
            const dim3 zgrd((m.heavy_multi_rows + 255u) / 256u);
            SBN4_GPU_LAUNCH(k_bl128_zero_u4_kernel, zgrd, zblk, 0, stream, ys, m.heavy_multi_rows);
            status zs = check_last_launch();
            if (!zs.ok()) return zs;
        }
        const dim3 hblk(128u);
        const dim3 hgrd(m.heavy_num_chunks);
        SBN4_GPU_LAUNCH(k_bl128_spmv_heavy_m_kernel, hgrd, hblk, 0, stream, m.d_heavy_chunks, m.d_heavy_cols16, v, ys);
        status hs = check_last_launch();
        if (!hs.ok()) return hs;
    }

    const uint32_t tail_rows = m.sparse_rows - m.heavy_rows;
    if (tail_rows == 0u) return ok_status();
    uint4 *ys_tail = ys + m.heavy_rows;

    if (m.use_striped) {
        if (m.csr_s.pass_width == 1u && m.csr_s.subwarp_w == 2u) {
            return launch_striped_pass1<2u>(m.csr_s, nullptr, 0u, v, nullptr, ys_tail, stream);
        }
        if (m.csr_s.subwarp_w == 4u) {
            return launch_striped_passes<4u>(m.csr_s, nullptr, 0u, v, nullptr, ys_tail, stream);
        }
        return launch_striped_passes<8u>(m.csr_s, nullptr, 0u, v, nullptr, ys_tail, stream);
    }
    const uint32_t sub = (m.subwarp_w == 8u) ? 8u : 16u;
    const uint32_t rows_per_blk = 256u / sub;
    const dim3 block(256u);
    const dim3 grid((tail_rows + rows_per_blk - 1u) / rows_per_blk);
    const uint32_t *rp_tail = m.d_row_ptr + m.heavy_rows;
    if (sub == 8u) {
        if (m.stream_indices) {
            SBN4_GPU_LAUNCH_T2(k_bl128_spmv_m_kernel, 8u, true, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        } else {
            SBN4_GPU_LAUNCH_T2(k_bl128_spmv_m_kernel, 8u, false, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        }
    } else {
        if (m.stream_indices) {
            SBN4_GPU_LAUNCH_T2(k_bl128_spmv_m_kernel, 16u, true, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        } else {
            SBN4_GPU_LAUNCH_T2(k_bl128_spmv_m_kernel, 16u, false, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        }
    }
    return check_last_launch();
}

status op_dense_m(const gf2_gpu_mat_dev &m, const gf2_b128 *d_v, gf2_b128 *d_y_dense, gpu::stream_t st) noexcept {
    if (m.dense_rows == 0u || m.ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid(choose_reduce_grid(m.ncols, m.multiprocessors));
    SBN4_GPU_LAUNCH(k_bl128_dense_m_kernel, grid, block, 0, to_native_stream(st), m.d_dense_cols, m.dense_rows,
                    m.ncols, reinterpret_cast<const uint4 *>(d_v), reinterpret_cast<uint4 *>(d_y_dense));
    return check_last_launch();
}

status op_spmv_mt(const gf2_gpu_mat_dev &m, const gf2_b128 *d_u_sparse, const gf2_b128 *d_y_dense, gf2_b128 *d_out,
                  gpu::stream_t st) noexcept {
    if (m.ncols == 0u) return ok_status();
    auto stream = to_native_stream(st);
    const auto *us = reinterpret_cast<const uint4 *>(d_u_sparse);
    const auto *yd = reinterpret_cast<const uint4 *>(d_y_dense);
    auto *out = reinterpret_cast<uint4 *>(d_out);
    if (m.use_striped) {
        if (m.csc_s.pass_width == 1u && m.csc_s.subwarp_w == 2u) {
            return launch_striped_pass1<2u>(m.csc_s, m.d_dense_cols, m.dense_rows, us, yd, out, stream);
        }
        if (m.csc_s.subwarp_w == 4u) {
            return launch_striped_passes<4u>(m.csc_s, m.d_dense_cols, m.dense_rows, us, yd, out, stream);
        }
        return launch_striped_passes<8u>(m.csc_s, m.d_dense_cols, m.dense_rows, us, yd, out, stream);
    }
    const uint32_t sub = (m.subwarp_w == 8u) ? 8u : 16u;
    const uint32_t cols_per_blk = 256u / sub;
    const dim3 block(256u);
    const dim3 grid((m.ncols + cols_per_blk - 1u) / cols_per_blk);
    const bool has_d = (m.dense_rows > 0u);
    if (sub == 8u) {
        if (has_d) {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 8u, true, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 8u, true, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        } else {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 8u, false, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 8u, false, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        }
    } else {
        if (has_d) {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 16u, true, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 16u, true, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        } else {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 16u, false, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl128_spmv_mt_kernel, 16u, false, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        }
    }
    return check_last_launch();
}

status op_gram2_sym(const gf2_b128 *d_v0, const gf2_b128 *d_vn, uint32_t ncols, uint32_t multiprocessors,
                    gf2_b128 *d_gram, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid(choose_reduce_grid(ncols, multiprocessors));
    SBN4_GPU_LAUNCH(k_bl128_gram2_kernel, grid, block, 0, to_native_stream(st), reinterpret_cast<const uint4 *>(d_v0),
                    reinterpret_cast<const uint4 *>(d_vn), ncols, reinterpret_cast<uint4 *>(d_gram));
    return check_last_launch();
}

status op_gram1(const gf2_b128 *d_a, const gf2_b128 *d_b, uint32_t ncols, uint32_t multiprocessors, gf2_b128 *d_out,
                gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid(choose_reduce_grid(ncols, multiprocessors));
    SBN4_GPU_LAUNCH(k_bl128_gram1_kernel, grid, block, 0, to_native_stream(st), reinterpret_cast<const uint4 *>(d_a),
                    reinterpret_cast<const uint4 *>(d_b), ncols, reinterpret_cast<uint4 *>(d_out));
    return check_last_launch();
}

status op_update(const gf2_b128 *d_v0, const gf2_b128 *d_v1, const gf2_b128 *d_v2, gf2_b128 *d_vnext, gf2_b128 *d_x,
                 const gf2_gpu_bl_params *d_params, uint32_t ncols, bool has_f, gf2_b128 *d_y_dense_zero,
                 gf2_b128 *d_gram_zero, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    auto stream = to_native_stream(st);
    const auto *v0 = reinterpret_cast<const uint4 *>(d_v0);
    const auto *v1 = reinterpret_cast<const uint4 *>(d_v1);
    const auto *v2 = reinterpret_cast<const uint4 *>(d_v2);
    auto *vn = reinterpret_cast<uint4 *>(d_vnext);
    auto *xv = reinterpret_cast<uint4 *>(d_x);
    auto *ydz = reinterpret_cast<uint4 *>(d_y_dense_zero);
    auto *gz = reinterpret_cast<uint4 *>(d_gram_zero);

    if (ncols >= 131072u) {
        const dim3 grid((ncols + 1023u) / 1024u);
        if (has_f) {
            SBN4_GPU_LAUNCH_T2(k_bl128_update_kernel, 4u, true, grid, block, 0, stream, v0, v1, v2, vn, xv, d_params,
                               ncols, ydz, gz);
        } else {
            SBN4_GPU_LAUNCH_T2(k_bl128_update_kernel, 4u, false, grid, block, 0, stream, v0, v1, v2, vn, xv, d_params,
                               ncols, ydz, gz);
        }
    } else {
        const dim3 grid((ncols + 511u) / 512u);
        if (has_f) {
            SBN4_GPU_LAUNCH_T2(k_bl128_update_kernel, 2u, true, grid, block, 0, stream, v0, v1, v2, vn, xv, d_params,
                               ncols, ydz, gz);
        } else {
            SBN4_GPU_LAUNCH_T2(k_bl128_update_kernel, 2u, false, grid, block, 0, stream, v0, v1, v2, vn, xv, d_params,
                               ncols, ydz, gz);
        }
    }
    return check_last_launch();
}

status op_xor_inplace(gf2_b128 *d_dst, const gf2_b128 *d_src, uint32_t ncols, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((ncols + 255u) / 256u);
    SBN4_GPU_LAUNCH(k_bl128_xor_kernel, grid, block, 0, to_native_stream(st), reinterpret_cast<uint4 *>(d_dst),
                    reinterpret_cast<const uint4 *>(d_src), ncols);
    return check_last_launch();
}

// ============================================================================
// 256-bit GF(2) Block Lanczos kernels (32-byte aligned = 1 NVIDIA L2 sector / half RDNA cache line)
// Halves iterations, index bandwidth, and launch/sync overhead while maintaining 0 spills!
// ============================================================================
struct alignas(32) u256 {
    uint4 lo;
    uint4 hi;
};
static_assert(sizeof(u256) == 32u && alignof(u256) == 32u, "u256 must match gf2_b256 ABI");

SBN4_GPU_DEV u256 u256_zero() noexcept {
    return {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
}

SBN4_GPU_DEV u256 xor8(u256 a, u256 b) noexcept { return {xor4(a.lo, b.lo), xor4(a.hi, b.hi)}; }

SBN4_GPU_DEV u256 and8(u256 a, u256 b) noexcept { return {and4(a.lo, b.lo), and4(a.hi, b.hi)}; }

SBN4_GPU_DEV void atomic_xor_u8(u256 *dst, u256 v) noexcept {
    atomic_xor_u4(&dst->lo, v.lo);
    atomic_xor_u4(&dst->hi, v.hi);
}

SBN4_GPU_DEV u256 shfl_xor_u8(u256 v, int off) noexcept {
    v.lo.x ^= shfl_xor32(v.lo.x, off);
    v.lo.y ^= shfl_xor32(v.lo.y, off);
    v.lo.z ^= shfl_xor32(v.lo.z, off);
    v.lo.w ^= shfl_xor32(v.lo.w, off);
    v.hi.x ^= shfl_xor32(v.hi.x, off);
    v.hi.y ^= shfl_xor32(v.hi.y, off);
    v.hi.z ^= shfl_xor32(v.hi.z, off);
    v.hi.w ^= shfl_xor32(v.hi.w, off);
    return v;
}

SBN4_GPU_GLOBAL void k_bl256_zero_u8_kernel(u256 *__restrict__ dst, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < count) dst[i] = u256_zero();
}

SBN4_GPU_GLOBAL __launch_bounds__(128) void k_bl256_spmv_heavy_m_kernel(
    const gf2_heavy_chunk *__restrict__ chunks, const uint16_t *__restrict__ heavy_cols16,
    const u256 *__restrict__ v, u256 *__restrict__ y_sparse) {
    SBN4_GPU_SHARED u256 s_warp[4];
    const gf2_heavy_chunk ch = chunks[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t strip = ch.strip_flags & 0x7fffffffu;
    const bool is_multi = (ch.strip_flags >> 31u) != 0u;
    const u256 *__restrict__ v_base = v + (static_cast<size_t>(strip) << 16u);

    u256 acc = u256_zero();
    uint32_t p = ch.beg + tid;
    for (; p + 128u < ch.end; p += 256u) {
        const u256 v0 = v_base[heavy_cols16[p]];
        const u256 v1 = v_base[heavy_cols16[p + 128u]];
        acc = xor8(acc, xor8(v0, v1));
    }
    if (p < ch.end) {
        acc = xor8(acc, v_base[heavy_cols16[p]]);
    }

#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1u) {
        acc = shfl_xor_u8(acc, static_cast<int>(off));
    }
    if (lane == 0u) s_warp[warp] = acc;
    SBN4_GPU_SYNC();
    if (tid == 0u) {
        u256 sum = s_warp[0];
#pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) sum = xor8(sum, s_warp[w]);
        if (is_multi) {
            atomic_xor_u8(y_sparse + ch.row, sum);
        } else {
            y_sparse[ch.row] = sum;
        }
    }
}

template <uint32_t kSub, bool kStream>
SBN4_GPU_GLOBAL void k_bl256_spmv_m_kernel(const uint32_t *__restrict__ row_ptr,
                                           const uint32_t *__restrict__ row_cols, uint32_t sparse_rows,
                                           const u256 *__restrict__ v, u256 *__restrict__ y_sparse) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < sparse_rows);

    const uint32_t k = valid ? row_ptr[r] : 0u;
    const uint32_t end = valid ? row_ptr[r + 1u] : 0u;

    u256 acc = u256_zero();
    uint32_t p = k + sub;
    for (; p + kSub < end; p += 2u * kSub) {
        const uint32_t c0 = kStream ? gpu::prim::stream_load_u32(row_cols + p) : row_cols[p];
        const uint32_t c1 = kStream ? gpu::prim::stream_load_u32(row_cols + p + kSub) : row_cols[p + kSub];
        acc = xor8(acc, xor8(v[c0], v[c1]));
    }
    if (p < end) {
        const uint32_t c0 = kStream ? gpu::prim::stream_load_u32(row_cols + p) : row_cols[p];
        acc = xor8(acc, v[c0]);
    }

#pragma unroll
    for (uint32_t off = kSub >> 1u; off >= 1u; off >>= 1u) {
        acc = shfl_xor_u8(acc, static_cast<int>(off));
    }

    if (valid && sub == 0u) y_sparse[r] = acc;
}

SBN4_GPU_GLOBAL void k_bl256_dense_m_kernel(const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                            uint32_t ncols, const u256 *__restrict__ v0,
                                            u256 *__restrict__ y_dense) {
    SBN4_GPU_SHARED uint64_t s_dc[8][32];
    SBN4_GPU_SHARED u256 s_v[8][32];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t shift = 31u - lane;

    u256 acc0 = u256_zero();
    u256 acc1 = u256_zero();

    for (uint32_t base = blockIdx.x * 256u; base < ncols; base += gridDim.x * 256u) {
        const uint32_t idx = base + threadIdx.x;
        s_dc[warp][lane] = (idx < ncols) ? dense_cols[idx] : 0ull;
        s_v[warp][lane] = (idx < ncols) ? v0[idx] : u256_zero();
        SBN4_GPU_SYNC();

#pragma unroll 2
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint64_t dm = s_dc[warp][k];
            const u256 vv = s_v[warp][k];
            const uint32_t lo = static_cast<uint32_t>(dm);
            const uint32_t hi = static_cast<uint32_t>(dm >> 32u);
            const uint32_t m0 = static_cast<uint32_t>(static_cast<int32_t>(lo << shift) >> 31);
            const uint32_t m1 = static_cast<uint32_t>(static_cast<int32_t>(hi << shift) >> 31);
            acc0.lo.x ^= vv.lo.x & m0;
            acc0.lo.y ^= vv.lo.y & m0;
            acc0.lo.z ^= vv.lo.z & m0;
            acc0.lo.w ^= vv.lo.w & m0;
            acc0.hi.x ^= vv.hi.x & m0;
            acc0.hi.y ^= vv.hi.y & m0;
            acc0.hi.z ^= vv.hi.z & m0;
            acc0.hi.w ^= vv.hi.w & m0;
            acc1.lo.x ^= vv.lo.x & m1;
            acc1.lo.y ^= vv.lo.y & m1;
            acc1.lo.z ^= vv.lo.z & m1;
            acc1.lo.w ^= vv.lo.w & m1;
            acc1.hi.x ^= vv.hi.x & m1;
            acc1.hi.y ^= vv.hi.y & m1;
            acc1.hi.z ^= vv.hi.z & m1;
            acc1.hi.w ^= vv.hi.w & m1;
        }
        SBN4_GPU_SYNC();
    }

    s_v[warp][lane] = acc0;
    SBN4_GPU_SYNC();
    if (warp == 0u && lane < dense_rows) {
        u256 sum = s_v[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) sum = xor8(sum, s_v[w][lane]);
        atomic_xor_u8(y_dense + lane, sum);
    }
    if (dense_rows > 32u) {
        SBN4_GPU_SYNC();
        s_v[warp][lane] = acc1;
        SBN4_GPU_SYNC();
        if (warp == 0u && (lane + 32u) < dense_rows) {
            u256 sum = s_v[0][lane];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum = xor8(sum, s_v[w][lane]);
            atomic_xor_u8(y_dense + 32u + lane, sum);
        }
    }
}

template <uint32_t kSub, bool kHasDense, bool kStream>
SBN4_GPU_GLOBAL void k_bl256_spmv_mt_kernel(const uint32_t *__restrict__ col_ptr,
                                            const uint32_t *__restrict__ col_rows,
                                            const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                            uint32_t ncols, const u256 *__restrict__ u_sparse,
                                            const u256 *__restrict__ y_dense, u256 *__restrict__ out) {
    SBN4_GPU_SHARED u256 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4u;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2u;
        u256 sum = u256_zero();
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor8(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor8(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor8(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor8(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t j = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (j < ncols);

    u256 acc = u256_zero();
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[j];
            if constexpr (kSub == 16u) {
                if ((sub << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[sub][static_cast<uint32_t>((dm >> (sub << 2u)) & 15ull)]);
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2u)) & 15ull)]);
                }
                if ((n1 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2u)) & 15ull)]);
                }
            }
        }
    }

    const uint32_t k = valid ? col_ptr[j] : 0u;
    const uint32_t end = valid ? col_ptr[j + 1u] : 0u;
    uint32_t p = k + sub;
    for (; p + kSub < end; p += 2u * kSub) {
        const uint32_t r0 = kStream ? gpu::prim::stream_load_u32(col_rows + p) : col_rows[p];
        const uint32_t r1 = kStream ? gpu::prim::stream_load_u32(col_rows + p + kSub) : col_rows[p + kSub];
        acc = xor8(acc, xor8(u_sparse[r0], u_sparse[r1]));
    }
    if (p < end) {
        const uint32_t r0 = kStream ? gpu::prim::stream_load_u32(col_rows + p) : col_rows[p];
        acc = xor8(acc, u_sparse[r0]);
    }

#pragma unroll
    for (uint32_t off = kSub >> 1u; off >= 1u; off >>= 1u) {
        acc = shfl_xor_u8(acc, static_cast<int>(off));
    }

    if (valid && sub == 0u) out[j] = acc;
}

template <uint32_t kSub, bool kHasDense, bool kAccum>
SBN4_GPU_GLOBAL void k_bl256_spmv_pass1_kernel(const uint32_t *__restrict__ row_ptr,
                                               const uint16_t *__restrict__ idx,
                                               const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                               uint32_t num_rows, const u256 *__restrict__ v_base,
                                               const u256 *__restrict__ y_dense, u256 *__restrict__ out) {
    SBN4_GPU_SHARED u256 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4u;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2u;
        u256 sum = u256_zero();
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor8(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor8(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor8(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor8(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < num_rows);

    const uint32_t start = valid ? row_ptr[r] : 0u;
    const uint32_t end = valid ? row_ptr[r + 1u] : 0u;
    const bool nonempty = (start < end);

    u256 acc = u256_zero();
    if constexpr (kAccum) {
        if (valid && sub == 0u && nonempty) acc = out[r];
    }
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[r];
            if constexpr (kSub == 2u) {
#pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t nib = sub + (t << 1u);
                    if ((nib << 2u) < dense_rows) {
                        acc = xor8(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2u)) & 15ull)]);
                    }
                }
            } else if constexpr (kSub == 4u) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t nib = sub + (t << 2u);
                    if ((nib << 2u) < dense_rows) {
                        acc = xor8(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2u)) & 15ull)]);
                    }
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2u)) & 15ull)]);
                }
                if ((n1 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2u)) & 15ull)]);
                }
            }
        }
    }

    uint32_t p = start + sub;
    for (; p + kSub < end; p += 2u * kSub) {
        acc = xor8(acc, xor8(v_base[idx[p]], v_base[idx[p + kSub]]));
    }
    if (p < end) {
        acc = xor8(acc, v_base[idx[p]]);
    }

#pragma unroll
    for (uint32_t d = kSub >> 1u; d >= 1u; d >>= 1u) {
        acc = shfl_xor_u8(acc, static_cast<int>(d));
    }

    if (valid && sub == 0u) {
        if constexpr (!kAccum) {
            out[r] = acc;
        } else if (nonempty) {
            out[r] = acc;
        }
    }
}

template <uint32_t kSub, bool kHasDense, bool kAccum>
SBN4_GPU_GLOBAL void k_bl256_spmv_pass2_kernel(const gf2_pass2_row *__restrict__ rows,
                                               const uint16_t *__restrict__ idx,
                                               const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                               uint32_t num_rows, const u256 *__restrict__ v_base,
                                               const u256 *__restrict__ y_dense, u256 *__restrict__ out) {
    SBN4_GPU_SHARED u256 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4u;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2u;
        u256 sum = u256_zero();
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor8(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor8(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor8(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor8(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < num_rows);

    const gf2_pass2_row hdr = valid ? rows[r] : gf2_pass2_row{};
    const uint32_t start = hdr.start;
    const uint32_t len0 = hdr.len0;
    const uint32_t tot = len0 + static_cast<uint32_t>(hdr.len1);

    u256 acc = u256_zero();
    if constexpr (kAccum) {
        if (valid && sub == 0u && tot > 0u) acc = out[r];
    }
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[r];
            if constexpr (kSub == 4u) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t nib = sub + (t << 2u);
                    if ((nib << 2u) < dense_rows) {
                        acc = xor8(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2u)) & 15ull)]);
                    }
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2u)) & 15ull)]);
                }
                if ((n1 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2u)) & 15ull)]);
                }
            }
        }
    }

    const uint32_t s0_end = start + len0;
    uint32_t p = start + sub;
    for (; p + kSub < s0_end; p += 2u * kSub) {
        acc = xor8(acc, xor8(v_base[idx[p]], v_base[idx[p + kSub]]));
    }
    if (p < s0_end) {
        acc = xor8(acc, v_base[idx[p]]);
    }
    const u256 *__restrict__ v_base1 = v_base + 65536u;
    const uint32_t s1_end = start + tot;
    p = s0_end + sub;
    for (; p + kSub < s1_end; p += 2u * kSub) {
        acc = xor8(acc, xor8(v_base1[idx[p]], v_base1[idx[p + kSub]]));
    }
    if (p < s1_end) {
        acc = xor8(acc, v_base1[idx[p]]);
    }

#pragma unroll
    for (uint32_t d = kSub >> 1u; d >= 1u; d >>= 1u) {
        acc = shfl_xor_u8(acc, static_cast<int>(d));
    }

    if (valid && sub == 0u) {
        if constexpr (!kAccum) {
            out[r] = acc;
        } else if (tot > 0u) {
            out[r] = acc;
        }
    }
}

template <uint32_t kSub, bool kHasDense, bool kAccum>
SBN4_GPU_GLOBAL void k_bl256_spmv_pass4_kernel(const gf2_pass4_row *__restrict__ rows,
                                               const uint16_t *__restrict__ idx,
                                               const uint64_t *__restrict__ dense_cols, uint32_t dense_rows,
                                               uint32_t num_rows, const u256 *__restrict__ v_base,
                                               const u256 *__restrict__ y_dense, u256 *__restrict__ out) {
    SBN4_GPU_SHARED u256 s_dtab[kHasDense ? 16 : 1][kHasDense ? 16 : 1];

    if constexpr (kHasDense) {
        const uint32_t nib = threadIdx.x >> 4u;
        const uint32_t val = threadIdx.x & 15u;
        const uint32_t rbase = nib << 2u;
        u256 sum = u256_zero();
        if ((val & 1u) && (rbase + 0u < dense_rows)) sum = xor8(sum, y_dense[rbase + 0u]);
        if ((val & 2u) && (rbase + 1u < dense_rows)) sum = xor8(sum, y_dense[rbase + 1u]);
        if ((val & 4u) && (rbase + 2u < dense_rows)) sum = xor8(sum, y_dense[rbase + 2u]);
        if ((val & 8u) && (rbase + 3u < dense_rows)) sum = xor8(sum, y_dense[rbase + 3u]);
        s_dtab[nib][val] = sum;
        SBN4_GPU_SYNC();
    }

    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = tid / kSub;
    const uint32_t sub = tid & (kSub - 1u);
    const bool valid = (r < num_rows);

    const gf2_pass4_row hdr = valid ? rows[r] : gf2_pass4_row{};
    const uint32_t start = hdr.start;
    const uint32_t e0 = hdr.e0;
    const uint32_t e1 = hdr.e1;
    const uint32_t e2 = hdr.e2;
    const uint32_t tot = hdr.tot;

    u256 acc = u256_zero();
    if constexpr (kAccum) {
        if (valid && sub == 0u && tot > 0u) acc = out[r];
    }
    if constexpr (kHasDense) {
        if (valid) {
            const uint64_t dm = dense_cols[r];
            if constexpr (kSub == 4u) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t nib = sub + (t << 2u);
                    if ((nib << 2u) < dense_rows) {
                        acc = xor8(acc, s_dtab[nib][static_cast<uint32_t>((dm >> (nib << 2u)) & 15ull)]);
                    }
                }
            } else {
                const uint32_t n0 = sub;
                const uint32_t n1 = sub + 8u;
                if ((n0 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n0][static_cast<uint32_t>((dm >> (n0 << 2u)) & 15ull)]);
                }
                if ((n1 << 2u) < dense_rows) {
                    acc = xor8(acc, s_dtab[n1][static_cast<uint32_t>((dm >> (n1 << 2u)) & 15ull)]);
                }
            }
        }
    }

    const uint32_t p0_end = start + e0;
    const uint32_t p1_end = start + e1;
    const uint32_t p2_end = start + e2;
    const uint32_t p3_end = start + tot;
    uint32_t p = start + sub;
    for (; p + kSub < p0_end; p += 2u * kSub) acc = xor8(acc, xor8(v_base[idx[p]], v_base[idx[p + kSub]]));
    if (p < p0_end) acc = xor8(acc, v_base[idx[p]]);
    const u256 *__restrict__ vb1 = v_base + 65536u;
    p = p0_end + sub;
    for (; p + kSub < p1_end; p += 2u * kSub) acc = xor8(acc, xor8(vb1[idx[p]], vb1[idx[p + kSub]]));
    if (p < p1_end) acc = xor8(acc, vb1[idx[p]]);
    const u256 *__restrict__ vb2 = v_base + 131072u;
    p = p1_end + sub;
    for (; p + kSub < p2_end; p += 2u * kSub) acc = xor8(acc, xor8(vb2[idx[p]], vb2[idx[p + kSub]]));
    if (p < p2_end) acc = xor8(acc, vb2[idx[p]]);
    const u256 *__restrict__ vb3 = v_base + 196608u;
    p = p2_end + sub;
    for (; p + kSub < p3_end; p += 2u * kSub) acc = xor8(acc, xor8(vb3[idx[p]], vb3[idx[p + kSub]]));
    if (p < p3_end) acc = xor8(acc, vb3[idx[p]]);

#pragma unroll
    for (uint32_t d = kSub >> 1u; d >= 1u; d >>= 1u) {
        acc = shfl_xor_u8(acc, static_cast<int>(d));
    }

    if (valid && sub == 0u) {
        if constexpr (!kAccum) {
            out[r] = acc;
        } else if (tot > 0u) {
            out[r] = acc;
        }
    }
}

// K4a-256: Symmetric upper-block 256x256 dual Gram via 2D grid(G, 2):
//   blockIdx.y == 0 -> T1 = upper-32x32-blocks(v0^T * vn) into d_gram[0..256)
//   blockIdx.y == 1 -> T2 = upper-32x32-blocks(vn^T * vn) into d_gram[256..512) (reads ONLY vn!)
// Holds only 36 scalar uint32 accumulators (~56 VGPRs, 16 KB LDS, 0 spills on sm_89 & gfx1151!).
SBN4_GPU_GLOBAL __launch_bounds__(256) void k_bl256_gram2_kernel(const u256 *__restrict__ v0,
                                                                 const u256 *__restrict__ vn, uint32_t ncols,
                                                                 u256 *__restrict__ d_gram) {
    SBN4_GPU_SHARED u256 s_a[8][32];
    SBN4_GPU_SHARED u256 s_b[8][32];

    const bool is_t2 = (blockIdx.y != 0u);
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t shift = 31u - lane;

    uint32_t c00 = 0u, c01 = 0u, c02 = 0u, c03 = 0u, c04 = 0u, c05 = 0u, c06 = 0u, c07 = 0u;
    uint32_t c11 = 0u, c12 = 0u, c13 = 0u, c14 = 0u, c15 = 0u, c16 = 0u, c17 = 0u;
    uint32_t c22 = 0u, c23 = 0u, c24 = 0u, c25 = 0u, c26 = 0u, c27 = 0u;
    uint32_t c33 = 0u, c34 = 0u, c35 = 0u, c36 = 0u, c37 = 0u;
    uint32_t c44 = 0u, c45 = 0u, c46 = 0u, c47 = 0u;
    uint32_t c55 = 0u, c56 = 0u, c57 = 0u;
    uint32_t c66 = 0u, c67 = 0u;
    uint32_t c77 = 0u;

    for (uint32_t base = blockIdx.x * 256u; base < ncols; base += gridDim.x * 256u) {
        const uint32_t idx = base + threadIdx.x;
        s_b[warp][lane] = (idx < ncols) ? vn[idx] : u256_zero();
        if (!is_t2) {
            s_a[warp][lane] = (idx < ncols) ? v0[idx] : u256_zero();
        }
        SBN4_GPU_SYNC();

#pragma unroll 2
        for (uint32_t k = 0u; k < 32u; ++k) {
            const u256 b = s_b[warp][k];
            const uint4 alo = is_t2 ? b.lo : s_a[warp][k].lo;
            uint32_t m = static_cast<uint32_t>(static_cast<int32_t>(alo.x << shift) >> 31);
            c00 ^= b.lo.x & m;
            c01 ^= b.lo.y & m;
            c02 ^= b.lo.z & m;
            c03 ^= b.lo.w & m;
            c04 ^= b.hi.x & m;
            c05 ^= b.hi.y & m;
            c06 ^= b.hi.z & m;
            c07 ^= b.hi.w & m;

            m = static_cast<uint32_t>(static_cast<int32_t>(alo.y << shift) >> 31);
            c11 ^= b.lo.y & m;
            c12 ^= b.lo.z & m;
            c13 ^= b.lo.w & m;
            c14 ^= b.hi.x & m;
            c15 ^= b.hi.y & m;
            c16 ^= b.hi.z & m;
            c17 ^= b.hi.w & m;

            m = static_cast<uint32_t>(static_cast<int32_t>(alo.z << shift) >> 31);
            c22 ^= b.lo.z & m;
            c23 ^= b.lo.w & m;
            c24 ^= b.hi.x & m;
            c25 ^= b.hi.y & m;
            c26 ^= b.hi.z & m;
            c27 ^= b.hi.w & m;

            m = static_cast<uint32_t>(static_cast<int32_t>(alo.w << shift) >> 31);
            c33 ^= b.lo.w & m;
            c34 ^= b.hi.x & m;
            c35 ^= b.hi.y & m;
            c36 ^= b.hi.z & m;
            c37 ^= b.hi.w & m;

            const uint4 ahi = is_t2 ? b.hi : s_a[warp][k].hi;
            m = static_cast<uint32_t>(static_cast<int32_t>(ahi.x << shift) >> 31);
            c44 ^= b.hi.x & m;
            c45 ^= b.hi.y & m;
            c46 ^= b.hi.z & m;
            c47 ^= b.hi.w & m;

            m = static_cast<uint32_t>(static_cast<int32_t>(ahi.y << shift) >> 31);
            c55 ^= b.hi.y & m;
            c56 ^= b.hi.z & m;
            c57 ^= b.hi.w & m;

            m = static_cast<uint32_t>(static_cast<int32_t>(ahi.z << shift) >> 31);
            c66 ^= b.hi.z & m;
            c67 ^= b.hi.w & m;

            m = static_cast<uint32_t>(static_cast<int32_t>(ahi.w << shift) >> 31);
            c77 ^= b.hi.w & m;
        }
        SBN4_GPU_SYNC();
    }

    u256 *dst = d_gram + (is_t2 ? 256u : 0u);

    // Pass 1: rows 0..31 and 32..63
    s_a[warp][lane] = {make_uint4(c00, c01, c02, c03), make_uint4(c04, c05, c06, c07)};
    s_b[warp][lane] = {make_uint4(0u, c11, c12, c13), make_uint4(c14, c15, c16, c17)};
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        u256 sa = s_a[0][lane];
        u256 sb = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            sa = xor8(sa, s_a[w][lane]);
            sb = xor8(sb, s_b[w][lane]);
        }
        atomic_xor_u8(dst + lane, sa);
        atomic_xor_u8(dst + 32u + lane, sb);
    }
    SBN4_GPU_SYNC();

    // Pass 2: rows 64..95 and 96..127
    s_a[warp][lane] = {make_uint4(0u, 0u, c22, c23), make_uint4(c24, c25, c26, c27)};
    s_b[warp][lane] = {make_uint4(0u, 0u, 0u, c33), make_uint4(c34, c35, c36, c37)};
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        u256 sa = s_a[0][lane];
        u256 sb = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            sa = xor8(sa, s_a[w][lane]);
            sb = xor8(sb, s_b[w][lane]);
        }
        atomic_xor_u8(dst + 64u + lane, sa);
        atomic_xor_u8(dst + 96u + lane, sb);
    }
    SBN4_GPU_SYNC();

    // Pass 3: rows 128..255 (10 upper words packed into s_a[8] + s_b.lo[2])
    s_a[warp][lane] = {make_uint4(c44, c45, c46, c47), make_uint4(c55, c56, c57, c66)};
    s_b[warp][lane] = {make_uint4(c67, c77, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        u256 sa = s_a[0][lane];
        uint4 sb_lo = s_b[0][lane].lo;
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            sa = xor8(sa, s_a[w][lane]);
            sb_lo = xor4(sb_lo, s_b[w][lane].lo);
        }
        atomic_xor_u4(&(dst + 128u + lane)->hi, sa.lo);
        atomic_xor_u4(&(dst + 160u + lane)->hi, make_uint4(0u, sa.hi.x, sa.hi.y, sa.hi.z));
        atomic_xor_u4(&(dst + 192u + lane)->hi, make_uint4(0u, 0u, sa.hi.w, sb_lo.x));
        atomic_xor_u4(&(dst + 224u + lane)->hi, make_uint4(0u, 0u, 0u, sb_lo.y));
    }
}

// K4b-256: General (non-symmetric) 256x256 Gram via 2D grid(G, 2):
//   blockIdx.y == 0 -> rows 0..127, blockIdx.y == 1 -> rows 128..255 (32 VGPR accumulators, 16 KB LDS, 0 spills).
SBN4_GPU_GLOBAL __launch_bounds__(256) void k_bl256_gram1_kernel(const u256 *__restrict__ va,
                                                                 const u256 *__restrict__ vb, uint32_t ncols,
                                                                 u256 *__restrict__ d_out) {
    SBN4_GPU_SHARED u256 s_a[8][32];
    SBN4_GPU_SHARED u256 s_b[8][32];

    const bool hi_half = (blockIdx.y != 0u);
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t shift = 31u - lane;

    u256 r0 = u256_zero();
    u256 r1 = u256_zero();
    u256 r2 = u256_zero();
    u256 r3 = u256_zero();

    for (uint32_t base = blockIdx.x * 256u; base < ncols; base += gridDim.x * 256u) {
        const uint32_t idx = base + threadIdx.x;
        if (idx < ncols) {
            s_a[warp][lane].lo = hi_half ? va[idx].hi : va[idx].lo;
            s_b[warp][lane] = vb[idx];
        } else {
            s_a[warp][lane].lo = make_uint4(0u, 0u, 0u, 0u);
            s_b[warp][lane] = u256_zero();
        }
        SBN4_GPU_SYNC();

#pragma unroll 2
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint4 a = s_a[warp][k].lo;
            const u256 b = s_b[warp][k];
            uint32_t m = static_cast<uint32_t>(static_cast<int32_t>(a.x << shift) >> 31);
            r0.lo.x ^= b.lo.x & m; r0.lo.y ^= b.lo.y & m; r0.lo.z ^= b.lo.z & m; r0.lo.w ^= b.lo.w & m;
            r0.hi.x ^= b.hi.x & m; r0.hi.y ^= b.hi.y & m; r0.hi.z ^= b.hi.z & m; r0.hi.w ^= b.hi.w & m;
            m = static_cast<uint32_t>(static_cast<int32_t>(a.y << shift) >> 31);
            r1.lo.x ^= b.lo.x & m; r1.lo.y ^= b.lo.y & m; r1.lo.z ^= b.lo.z & m; r1.lo.w ^= b.lo.w & m;
            r1.hi.x ^= b.hi.x & m; r1.hi.y ^= b.hi.y & m; r1.hi.z ^= b.hi.z & m; r1.hi.w ^= b.hi.w & m;
            m = static_cast<uint32_t>(static_cast<int32_t>(a.z << shift) >> 31);
            r2.lo.x ^= b.lo.x & m; r2.lo.y ^= b.lo.y & m; r2.lo.z ^= b.lo.z & m; r2.lo.w ^= b.lo.w & m;
            r2.hi.x ^= b.hi.x & m; r2.hi.y ^= b.hi.y & m; r2.hi.z ^= b.hi.z & m; r2.hi.w ^= b.hi.w & m;
            m = static_cast<uint32_t>(static_cast<int32_t>(a.w << shift) >> 31);
            r3.lo.x ^= b.lo.x & m; r3.lo.y ^= b.lo.y & m; r3.lo.z ^= b.lo.z & m; r3.lo.w ^= b.lo.w & m;
            r3.hi.x ^= b.hi.x & m; r3.hi.y ^= b.hi.y & m; r3.hi.z ^= b.hi.z & m; r3.hi.w ^= b.hi.w & m;
        }
        SBN4_GPU_SYNC();
    }

    u256 *dst = d_out + (hi_half ? 128u : 0u);

    s_a[warp][lane] = r0;
    s_b[warp][lane] = r1;
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        u256 s0 = s_a[0][lane];
        u256 s1 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s0 = xor8(s0, s_a[w][lane]);
            s1 = xor8(s1, s_b[w][lane]);
        }
        atomic_xor_u8(dst + lane, s0);
        atomic_xor_u8(dst + 32u + lane, s1);
    }
    SBN4_GPU_SYNC();

    s_a[warp][lane] = r2;
    s_b[warp][lane] = r3;
    SBN4_GPU_SYNC();
    if (warp == 0u) {
        u256 s2 = s_a[0][lane];
        u256 s3 = s_b[0][lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            s2 = xor8(s2, s_a[w][lane]);
            s3 = xor8(s3, s_b[w][lane]);
        }
        atomic_xor_u8(dst + 64u + lane, s2);
        atomic_xor_u8(dst + 96u + lane, s3);
    }
}

// K5-256: Phase 5 4-bit M4R 256-bit vector update + fused next-iteration zeroing!
// Uses a bank-conflict-free 32 KB static LDS table `uint64_t s_tab[64][4][16]`:
// each 16-entry row is 128 B = 32 distinct banks (0% bank conflicts on both sm_89 and gfx1151!).
SBN4_GPU_DEV void build_m4r_256_lds(const gf2_b256 *__restrict__ mat256, uint64_t tab[64][4][16]) noexcept {
#if SBN4_GPU_HIP
#pragma clang loop unroll(disable)
#else
#pragma unroll
#endif
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t id = threadIdx.x + pass * 256u;
        const uint32_t nib = id >> 4u;
        const uint32_t val = id & 15u;
        const uint32_t r = nib << 2u;
        uint64_t s0 = 0ull, s1 = 0ull, s2 = 0ull, s3 = 0ull;
        if (val & 1u) {
            s0 ^= mat256[r + 0u].w[0];
            s1 ^= mat256[r + 0u].w[1];
            s2 ^= mat256[r + 0u].w[2];
            s3 ^= mat256[r + 0u].w[3];
        }
        if (val & 2u) {
            s0 ^= mat256[r + 1u].w[0];
            s1 ^= mat256[r + 1u].w[1];
            s2 ^= mat256[r + 1u].w[2];
            s3 ^= mat256[r + 1u].w[3];
        }
        if (val & 4u) {
            s0 ^= mat256[r + 2u].w[0];
            s1 ^= mat256[r + 2u].w[1];
            s2 ^= mat256[r + 2u].w[2];
            s3 ^= mat256[r + 2u].w[3];
        }
        if (val & 8u) {
            s0 ^= mat256[r + 3u].w[0];
            s1 ^= mat256[r + 3u].w[1];
            s2 ^= mat256[r + 3u].w[2];
            s3 ^= mat256[r + 3u].w[3];
        }
        tab[nib][0][val] = s0;
        tab[nib][1][val] = s1;
        tab[nib][2][val] = s2;
        tab[nib][3][val] = s3;
    }
}

template <uint32_t kBaseNib>
SBN4_GPU_DEV void eval_m4r_256_word(const uint64_t tab[64][4][16], uint32_t word, uint64_t &a0, uint64_t &a1,
                                    uint64_t &a2, uint64_t &a3) noexcept {
#if SBN4_GPU_HIP
#pragma clang loop unroll(disable)
#else
#pragma unroll
#endif
    for (uint32_t n = 0u; n < 8u; ++n) {
        const uint32_t v = (word >> (n * 4u)) & 15u;
        a0 ^= tab[kBaseNib + n][0][v];
        a1 ^= tab[kBaseNib + n][1][v];
        a2 ^= tab[kBaseNib + n][2][v];
        a3 ^= tab[kBaseNib + n][3][v];
    }
}

SBN4_GPU_DEV u256 eval_m4r_256_lds(const uint64_t tab[64][4][16], u256 w) noexcept {
    uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull, a3 = 0ull;
    eval_m4r_256_word<0u>(tab, w.lo.x, a0, a1, a2, a3);
    eval_m4r_256_word<8u>(tab, w.lo.y, a0, a1, a2, a3);
    eval_m4r_256_word<16u>(tab, w.lo.z, a0, a1, a2, a3);
    eval_m4r_256_word<24u>(tab, w.lo.w, a0, a1, a2, a3);
    eval_m4r_256_word<32u>(tab, w.hi.x, a0, a1, a2, a3);
    eval_m4r_256_word<40u>(tab, w.hi.y, a0, a1, a2, a3);
    eval_m4r_256_word<48u>(tab, w.hi.z, a0, a1, a2, a3);
    eval_m4r_256_word<56u>(tab, w.hi.w, a0, a1, a2, a3);
    return {make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32u), static_cast<uint32_t>(a1),
                       static_cast<uint32_t>(a1 >> 32u)),
            make_uint4(static_cast<uint32_t>(a2), static_cast<uint32_t>(a2 >> 32u), static_cast<uint32_t>(a3),
                       static_cast<uint32_t>(a3 >> 32u))};
}

template <uint32_t kElems, bool kHasF>
SBN4_GPU_GLOBAL __launch_bounds__(256) void k_bl256_update_kernel(
    const u256 *__restrict__ v0, const u256 *__restrict__ v1, const u256 *__restrict__ v2,
    u256 *__restrict__ vnext, u256 *__restrict__ x_vec, const gf2_gpu_bl256_params *__restrict__ params,
    uint32_t ncols, u256 *__restrict__ d_y_dense_zero, u256 *__restrict__ d_gram_zero) {
    SBN4_GPU_SHARED uint64_t s_tab[64][4][16];

    if (blockIdx.x == 0u) {
        const u256 z = u256_zero();
        if (d_y_dense_zero && threadIdx.x < 64u) d_y_dense_zero[threadIdx.x] = z;
        if (d_gram_zero) {
            d_gram_zero[threadIdx.x] = z;
            d_gram_zero[256u + threadIdx.x] = z;
            d_gram_zero[512u + threadIdx.x] = z;
        }
    }

    const uint32_t base = blockIdx.x * (256u * kElems) + threadIdx.x;
    u256 vn_reg[kElems];

    // Pass 1: D -> vn_reg[e] = (vnext[idx] & m0) ^ v0[idx] * D
    build_m4r_256_lds(params->D, s_tab);
    SBN4_GPU_SYNC();
    {
        const u256 m0 = *reinterpret_cast<const u256 *>(&params->m0);
#pragma unroll
        for (uint32_t e = 0u; e < kElems; ++e) {
            const uint32_t idx = base + e * 256u;
            if (idx < ncols) {
                vn_reg[e] = xor8(and8(vnext[idx], m0), eval_m4r_256_lds(s_tab, v0[idx]));
            }
        }
    }
    SBN4_GPU_SYNC();

    // Pass 2: CX -> x_vec[idx] ^= v0[idx] * CX (v0[idx] stays hot in L1/L2)
    build_m4r_256_lds(params->CX, s_tab);
    SBN4_GPU_SYNC();
#pragma unroll
    for (uint32_t e = 0u; e < kElems; ++e) {
        const uint32_t idx = base + e * 256u;
        if (idx < ncols) {
            x_vec[idx] = xor8(x_vec[idx], eval_m4r_256_lds(s_tab, v0[idx]));
        }
    }
    SBN4_GPU_SYNC();

    // Pass 3: E -> vn_reg[e] ^= v1[idx] * E (store directly when !kHasF)
    build_m4r_256_lds(params->E, s_tab);
    SBN4_GPU_SYNC();
#pragma unroll
    for (uint32_t e = 0u; e < kElems; ++e) {
        const uint32_t idx = base + e * 256u;
        if (idx < ncols) {
            vn_reg[e] = xor8(vn_reg[e], eval_m4r_256_lds(s_tab, v1[idx]));
            if constexpr (!kHasF) {
                vnext[idx] = vn_reg[e];
            }
        }
    }

    // Pass 4 (rare, rank < 256 on previous step): F -> vn_reg[e] ^= v2[idx] * F, store vnext
    if constexpr (kHasF) {
        SBN4_GPU_SYNC();
        build_m4r_256_lds(params->F, s_tab);
        SBN4_GPU_SYNC();
#pragma unroll
        for (uint32_t e = 0u; e < kElems; ++e) {
            const uint32_t idx = base + e * 256u;
            if (idx < ncols) {
                vnext[idx] = xor8(vn_reg[e], eval_m4r_256_lds(s_tab, v2[idx]));
            }
        }
    }
}

SBN4_GPU_GLOBAL void k_bl256_xor_kernel(u256 *__restrict__ dst, const u256 *__restrict__ src, uint32_t ncols) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < ncols) dst[idx] = xor8(dst[idx], src[idx]);
}

template <uint32_t kSub>
status launch_striped_pass1_256(const gf2_gpu_striped_dev &sp, const uint64_t *d_dense_cols, uint32_t dense_rows,
                                const u256 *v, const u256 *y_dense, u256 *out, native_stream_t stream) noexcept {
    if (sp.num_rows == 0u || sp.num_passes == 0u) return ok_status();
    const uint32_t rows_per_blk = 256u / kSub;
    const dim3 block(256u);
    const dim3 grid((sp.num_rows + rows_per_blk - 1u) / rows_per_blk);
    const size_t ptr_stride = size_t(sp.num_rows) + 1u;

    for (uint32_t p = 0u; p < sp.num_passes; ++p) {
        const u256 *v_base = v + size_t(p) * 65536u;
        const uint32_t *rp = sp.d_p1 + size_t(p) * ptr_stride;
        const bool accum = (p > 0u);
        const bool has_d = (p == 0u && dense_rows > 0u);
        if (has_d) {
            SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass1_kernel, kSub, true, false, grid, block, 0, stream, rp, sp.d_idx,
                               d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
        } else if (accum) {
            SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass1_kernel, kSub, false, true, grid, block, 0, stream, rp, sp.d_idx,
                               d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
        } else {
            SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass1_kernel, kSub, false, false, grid, block, 0, stream, rp, sp.d_idx,
                               d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
        }
        status st = check_last_launch();
        if (!st.ok()) return st;
    }
    return ok_status();
}

template <uint32_t kSub>
status launch_striped_passes_256(const gf2_gpu_striped_dev &sp, const uint64_t *d_dense_cols, uint32_t dense_rows,
                                 const u256 *v, const u256 *y_dense, u256 *out, native_stream_t stream) noexcept {
    if (sp.num_rows == 0u || sp.num_passes == 0u) return ok_status();
    if (sp.pass_width == 1u) {
        return launch_striped_pass1_256<kSub>(sp, d_dense_cols, dense_rows, v, y_dense, out, stream);
    }
    const uint32_t rows_per_blk = 256u / kSub;
    const dim3 block(256u);
    const dim3 grid((sp.num_rows + rows_per_blk - 1u) / rows_per_blk);
    const size_t step_in = size_t(sp.pass_width) * 65536u;

    for (uint32_t p = 0u; p < sp.num_passes; ++p) {
        const u256 *v_base = v + size_t(p) * step_in;
        const bool accum = (p > 0u);
        const bool has_d = (p == 0u && dense_rows > 0u);
        if (sp.pass_width == 2u) {
            const gf2_pass2_row *rows = sp.d_p2 + size_t(p) * sp.num_rows;
            if (has_d) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass2_kernel, kSub, true, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else if (accum) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass2_kernel, kSub, false, true, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass2_kernel, kSub, false, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            }
        } else {
            const gf2_pass4_row *rows = sp.d_p4 + size_t(p) * sp.num_rows;
            if (has_d) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass4_kernel, kSub, true, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else if (accum) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass4_kernel, kSub, false, true, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_pass4_kernel, kSub, false, false, grid, block, 0, stream, rows,
                                   sp.d_idx, d_dense_cols, dense_rows, sp.num_rows, v_base, y_dense, out);
            }
        }
        status st = check_last_launch();
        if (!st.ok()) return st;
    }
    return ok_status();
}

status op_spmv_m_256(const gf2_gpu_mat_dev &m, const gf2_b256 *d_v, gf2_b256 *d_y_sparse, gpu::stream_t st) noexcept {
    if (m.sparse_rows == 0u) return ok_status();
    auto stream = to_native_stream(st);
    const auto *v = reinterpret_cast<const u256 *>(d_v);
    auto *ys = reinterpret_cast<u256 *>(d_y_sparse);

    if (m.heavy_rows > 0u && m.heavy_num_chunks > 0u) {
        if (m.heavy_multi_rows > 0u) {
            const dim3 zblk(256u);
            const dim3 zgrd((m.heavy_multi_rows + 255u) / 256u);
            SBN4_GPU_LAUNCH(k_bl256_zero_u8_kernel, zgrd, zblk, 0, stream, ys, m.heavy_multi_rows);
            status zs = check_last_launch();
            if (!zs.ok()) return zs;
        }
        const dim3 hblk(128u);
        const dim3 hgrd(m.heavy_num_chunks);
        SBN4_GPU_LAUNCH(k_bl256_spmv_heavy_m_kernel, hgrd, hblk, 0, stream, m.d_heavy_chunks, m.d_heavy_cols16, v, ys);
        status hs = check_last_launch();
        if (!hs.ok()) return hs;
    }

    const uint32_t tail_rows = m.sparse_rows - m.heavy_rows;
    if (tail_rows == 0u) return ok_status();
    u256 *ys_tail = ys + m.heavy_rows;

    if (m.use_striped) {
        if (m.csr_s.pass_width == 1u && m.csr_s.subwarp_w == 2u) {
            return launch_striped_pass1_256<2u>(m.csr_s, nullptr, 0u, v, nullptr, ys_tail, stream);
        }
        if (m.csr_s.subwarp_w == 4u) {
            return launch_striped_passes_256<4u>(m.csr_s, nullptr, 0u, v, nullptr, ys_tail, stream);
        }
        return launch_striped_passes_256<8u>(m.csr_s, nullptr, 0u, v, nullptr, ys_tail, stream);
    }
    const uint32_t sub = (m.subwarp_w == 8u) ? 8u : 16u;
    const uint32_t rows_per_blk = 256u / sub;
    const dim3 block(256u);
    const dim3 grid((tail_rows + rows_per_blk - 1u) / rows_per_blk);
    const uint32_t *rp_tail = m.d_row_ptr + m.heavy_rows;
    if (sub == 8u) {
        if (m.stream_indices) {
            SBN4_GPU_LAUNCH_T2(k_bl256_spmv_m_kernel, 8u, true, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        } else {
            SBN4_GPU_LAUNCH_T2(k_bl256_spmv_m_kernel, 8u, false, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        }
    } else {
        if (m.stream_indices) {
            SBN4_GPU_LAUNCH_T2(k_bl256_spmv_m_kernel, 16u, true, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        } else {
            SBN4_GPU_LAUNCH_T2(k_bl256_spmv_m_kernel, 16u, false, grid, block, 0, stream, rp_tail, m.d_row_cols,
                               tail_rows, v, ys_tail);
        }
    }
    return check_last_launch();
}

status op_dense_m_256(const gf2_gpu_mat_dev &m, const gf2_b256 *d_v, gf2_b256 *d_y_dense, gpu::stream_t st) noexcept {
    if (m.dense_rows == 0u || m.ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid(choose_reduce_grid(m.ncols, m.multiprocessors));
    SBN4_GPU_LAUNCH(k_bl256_dense_m_kernel, grid, block, 0, to_native_stream(st), m.d_dense_cols, m.dense_rows,
                    m.ncols, reinterpret_cast<const u256 *>(d_v), reinterpret_cast<u256 *>(d_y_dense));
    return check_last_launch();
}

status op_spmv_mt_256(const gf2_gpu_mat_dev &m, const gf2_b256 *d_u_sparse, const gf2_b256 *d_y_dense,
                      gf2_b256 *d_out, gpu::stream_t st) noexcept {
    if (m.ncols == 0u) return ok_status();
    auto stream = to_native_stream(st);
    const auto *us = reinterpret_cast<const u256 *>(d_u_sparse);
    const auto *yd = reinterpret_cast<const u256 *>(d_y_dense);
    auto *out = reinterpret_cast<u256 *>(d_out);
    if (m.use_striped) {
        if (m.csc_s.pass_width == 1u && m.csc_s.subwarp_w == 2u) {
            return launch_striped_pass1_256<2u>(m.csc_s, m.d_dense_cols, m.dense_rows, us, yd, out, stream);
        }
        if (m.csc_s.subwarp_w == 4u) {
            return launch_striped_passes_256<4u>(m.csc_s, m.d_dense_cols, m.dense_rows, us, yd, out, stream);
        }
        return launch_striped_passes_256<8u>(m.csc_s, m.d_dense_cols, m.dense_rows, us, yd, out, stream);
    }
    const uint32_t sub = (m.subwarp_w == 8u) ? 8u : 16u;
    const uint32_t cols_per_blk = 256u / sub;
    const dim3 block(256u);
    const dim3 grid((m.ncols + cols_per_blk - 1u) / cols_per_blk);
    const bool has_d = (m.dense_rows > 0u);
    if (sub == 8u) {
        if (has_d) {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 8u, true, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 8u, true, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        } else {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 8u, false, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 8u, false, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        }
    } else {
        if (has_d) {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 16u, true, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 16u, true, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        } else {
            if (m.stream_indices) {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 16u, false, true, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            } else {
                SBN4_GPU_LAUNCH_T3(k_bl256_spmv_mt_kernel, 16u, false, false, grid, block, 0, stream, m.d_col_ptr,
                                   m.d_col_rows, m.d_dense_cols, m.dense_rows, m.ncols, us, yd, out);
            }
        }
    }
    return check_last_launch();
}

status op_gram2_sym_256(const gf2_b256 *d_v0, const gf2_b256 *d_vn, uint32_t ncols, uint32_t multiprocessors,
                        gf2_b256 *d_gram, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid(choose_reduce_grid(ncols, multiprocessors), 2u);
    SBN4_GPU_LAUNCH(k_bl256_gram2_kernel, grid, block, 0, to_native_stream(st), reinterpret_cast<const u256 *>(d_v0),
                    reinterpret_cast<const u256 *>(d_vn), ncols, reinterpret_cast<u256 *>(d_gram));
    return check_last_launch();
}

status op_gram1_256(const gf2_b256 *d_a, const gf2_b256 *d_b, uint32_t ncols, uint32_t multiprocessors,
                    gf2_b256 *d_out, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid(choose_reduce_grid(ncols, multiprocessors), 2u);
    SBN4_GPU_LAUNCH(k_bl256_gram1_kernel, grid, block, 0, to_native_stream(st), reinterpret_cast<const u256 *>(d_a),
                    reinterpret_cast<const u256 *>(d_b), ncols, reinterpret_cast<u256 *>(d_out));
    return check_last_launch();
}

status op_update_256(const gf2_b256 *d_v0, const gf2_b256 *d_v1, const gf2_b256 *d_v2, gf2_b256 *d_vnext,
                     gf2_b256 *d_x, const gf2_gpu_bl256_params *d_params, uint32_t ncols, bool has_f,
                     gf2_b256 *d_y_dense_zero, gf2_b256 *d_gram_zero, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    auto stream = to_native_stream(st);
    const auto *v0 = reinterpret_cast<const u256 *>(d_v0);
    const auto *v1 = reinterpret_cast<const u256 *>(d_v1);
    const auto *v2 = reinterpret_cast<const u256 *>(d_v2);
    auto *vn = reinterpret_cast<u256 *>(d_vnext);
    auto *xv = reinterpret_cast<u256 *>(d_x);
    auto *ydz = reinterpret_cast<u256 *>(d_y_dense_zero);
    auto *gz = reinterpret_cast<u256 *>(d_gram_zero);

    // Use kElems=2 (~76 REG -> 3 blocks/SM on sm_89 & 2 blocks/CU on gfx1151, 0 spills on both HIP & CUDA).
    const dim3 grid((ncols + 511u) / 512u);
    if (has_f) {
        SBN4_GPU_LAUNCH_T2(k_bl256_update_kernel, 2u, true, grid, block, 0, stream, v0, v1, v2, vn, xv, d_params,
                           ncols, ydz, gz);
    } else {
        SBN4_GPU_LAUNCH_T2(k_bl256_update_kernel, 2u, false, grid, block, 0, stream, v0, v1, v2, vn, xv, d_params,
                           ncols, ydz, gz);
    }
    return check_last_launch();
}

status op_xor_inplace_256(gf2_b256 *d_dst, const gf2_b256 *d_src, uint32_t ncols, gpu::stream_t st) noexcept {
    if (ncols == 0u) return ok_status();
    const dim3 block(256u);
    const dim3 grid((ncols + 255u) / 256u);
    SBN4_GPU_LAUNCH(k_bl256_xor_kernel, grid, block, 0, to_native_stream(st), reinterpret_cast<u256 *>(d_dst),
                    reinterpret_cast<const u256 *>(d_src), ncols);
    return check_last_launch();
}

}  // namespace

gf2_gpu_ops gf2_gpu_default_ops(const gpu::device_info & /*info*/) noexcept {
    gf2_gpu_ops ops{};
    ops.spmv_m = &op_spmv_m;
    ops.dense_m = &op_dense_m;
    ops.spmv_mt = &op_spmv_mt;
    ops.gram2_sym = &op_gram2_sym;
    ops.gram1 = &op_gram1;
    ops.update = &op_update;
    ops.xor_inplace = &op_xor_inplace;
    ops.spmv_m_256 = &op_spmv_m_256;
    ops.dense_m_256 = &op_dense_m_256;
    ops.spmv_mt_256 = &op_spmv_mt_256;
    ops.gram2_sym_256 = &op_gram2_sym_256;
    ops.gram1_256 = &op_gram1_256;
    ops.update_256 = &op_update_256;
    ops.xor_inplace_256 = &op_xor_inplace_256;
    return ops;
}

status gf2_gpu_bind_arch_module(gf2_gpu_ops &ops, const char *module_path) noexcept {
    if (!module_path || !module_path[0]) return status{code::unsupported, subject::domain};
    if (ops.arch_mod) {
        gpu::module_unload(ops.arch_mod);
        ops.arch_mod = nullptr;
    }
    status st = gpu::module_load_file(module_path, ops.arch_mod);
    if (!st.ok()) return st;
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_bl128_spmv_m", ops.fn_spmv_m);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_bl128_spmv_mt", ops.fn_spmv_mt);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_bl128_gram2", ops.fn_gram2);
    (void)gpu::module_get_func(ops.arch_mod, "sbn4_bl128_update", ops.fn_update);
    return ok_status();
}

void gf2_gpu_release_ops(gf2_gpu_ops &ops) noexcept {
    if (ops.arch_mod) {
        gpu::module_unload(ops.arch_mod);
        ops.arch_mod = nullptr;
    }
    ops.fn_spmv_m = nullptr;
    ops.fn_spmv_mt = nullptr;
    ops.fn_gram2 = nullptr;
    ops.fn_update = nullptr;
}

}  // namespace sbn4::factor
