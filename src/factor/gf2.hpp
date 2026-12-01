// SPDX-License-Identifier: LGPL-3.0-or-later
// Sparse binary linear algebra over GF(2) (shared by SIQS and future GNFS; zero heap, zero TLS).
// Provides:
//   - gf2_matrix: top <= 64 densest rows packed in uint64_t dense_cols[ncols] + sparse CSR & CSC
//   - gf2_block_lanczos: Montgomery (1995) 64-bit Block Lanczos (with dense Gauss fast path for tiny matrices)
//     and sbn4::team parallel gather-XOR SpMV.
//   - Phase 3 extends this module with Coppersmith Block Wiedemann (Krylov + VPCLMULQDQ Lingen + Mksol)
//     operating on the exact same CSR representation.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor {

// Sparse binary matrix M over GF(2), dimensions `nrows x ncols` (ncols > nrows).
// Rows 0 .. dense_rows - 1 (dense_rows <= 64) are bit-packed into `dense_cols[j]` for each column j.
// Remaining sparse rows `r = dense_rows .. nrows - 1` are stored in both CSR (row index `r - dense_rows`)
// and CSC (column index `j`, storing shifted row index `r - dense_rows`).
struct gf2_matrix {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    uint32_t dense_rows = 0;   // <= 64
    uint32_t sparse_rows = 0;  // nrows - dense_rows
    size_t sparse_nnz = 0;

    uint64_t *dense_cols = nullptr;  // [ncols], bit r is M[r, j] for r < dense_rows
    uint32_t *row_ptr = nullptr;     // [sparse_rows + 1]
    uint32_t *row_cols = nullptr;    // [sparse_nnz]
    uint32_t *col_ptr = nullptr;     // [ncols + 1]
    uint32_t *col_rows = nullptr;    // [sparse_nnz] (values in [0, sparse_rows))
};

struct gf2_solve_result {
    uint32_t num_deps = 0;     // number of independent non-trivial kernel vectors found (up to 64)
    uint32_t iterations = 0;   // Lanczos iterations executed (0 if solved by small dense Gauss)
    bool used_lanczos = false;
};

// Conservative scratch frame bytes required by gf2_block_lanczos on `M` (excluding output `deps[ncols]`).
size_t gf2_lanczos_bytes(uint32_t nrows, uint32_t ncols) noexcept;

// Find up to 64 linearly independent kernel vectors x in GF(2)^ncols such that M * x = 0.
// `deps[0 .. M.ncols)` stores up to 64 dependency vectors bit-packed (bit d of deps[j] is entry j of dep d).
// Every returned dependency `d in [0, out.num_deps)` is verified non-zero and strictly in ker(M).
// `seed`: deterministic PRNG seed for initial Lanczos block Y.
status gf2_block_lanczos(const gf2_matrix &M, const exec &e, uint64_t *deps, gf2_solve_result &out,
                         uint64_t seed = 0x51a5c0de12345678ull) noexcept;

// Helper: verify that every dependency bit `0 .. num_deps - 1` in `deps[0 .. M.ncols)` satisfies M * x = 0.
// Returns bitmask of valid non-zero dependencies (bit d = 1 iff dep d is non-zero and in ker(M)).
uint64_t gf2_verify_deps(const gf2_matrix &M, const uint64_t *deps, uint32_t num_deps, frame &scratch) noexcept;

}  // namespace sbn4::factor
