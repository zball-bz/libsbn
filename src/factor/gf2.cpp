// SPDX-License-Identifier: LGPL-3.0-or-later
// Sparse binary linear algebra over GF(2):
//   - Dense exact Gauss-Jordan fast path for tiny matrices (ncols <= 512)
//   - Montgomery (1995) 64-bit Block Lanczos with Method-of-Four-Russians dense updates
//     and sbn4::team parallel pure-gather SpMV (M*v via CSR + dense strip, M^T*u via CSC + dense strip).
// Zero heap allocation, zero TLS (contract 01).
#include "factor/gf2.hpp"
#include "common/check.hpp"
#include <cstring>

namespace sbn4::factor {

namespace {

inline uint64_t splitmix64(uint64_t &state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Fast 6-step bit-delta-swap 64x64 bit matrix transpose (Hacker's Delight).
void transpose_64x64(const uint64_t *a, uint64_t *out) noexcept {
    uint64_t b[64];
    std::memcpy(b, a, sizeof(b));
    uint64_t m = 0x00000000ffffffffull;
    for (unsigned j = 32; j != 0; j >>= 1, m ^= (m << j)) {
        for (unsigned k = 0; k < 64; k = (k + j + 1) & ~j) {
            uint64_t t = ((b[k] >> j) ^ b[k + j]) & m;
            b[k + j] ^= t;
            b[k] ^= (t << j);
        }
    }
    std::memcpy(out, b, sizeof(b));
}

// c = a * b over GF(2), all 64x64 bit matrices (row-major uint64_t[64]). Aliasing safe.
void mul_64x64_64x64(const uint64_t *a, const uint64_t *b, uint64_t *c) noexcept {
    uint64_t tmp[64];
    for (unsigned i = 0; i < 64; ++i) {
        uint64_t ai = a[i];
        uint64_t acc = 0;
        while (ai) {
            unsigned j = unsigned(__builtin_ctzll(ai));
            acc ^= b[j];
            ai &= ai - 1;
        }
        tmp[i] = acc;
    }
    std::memcpy(c, tmp, sizeof(tmp));
}

// Build 8x256 lookup table for multiplying row vectors by 64x64 matrix `x`.
void build_m4r_table(const uint64_t *x, uint64_t tab[8][256]) noexcept {
    for (unsigned b = 0; b < 8; ++b) {
        const uint64_t *xb = x + 8 * b;
        uint64_t *tb = tab[b];
        tb[0] = 0;
        for (unsigned k = 0; k < 8; ++k) {
            const uint64_t xk = xb[k];
            const unsigned step = 1u << k;
            for (unsigned j = 0; j < step; ++j) tb[j + step] = tb[j] ^ xk;
        }
    }
}

// out[i] ^= v[i] * x64 for i in [0, n) using Method of Four Russians.
void mul_Nx64_64x64_acc(const uint64_t *v, const uint64_t *x64, uint64_t *out, uint32_t n) noexcept {
    uint64_t tab[8][256];
    build_m4r_table(x64, tab);
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t w = v[i];
        out[i] ^= tab[0][w & 255u] ^ tab[1][(w >> 8) & 255u] ^ tab[2][(w >> 16) & 255u] ^
                  tab[3][(w >> 24) & 255u] ^ tab[4][(w >> 32) & 255u] ^ tab[5][(w >> 40) & 255u] ^
                  tab[6][(w >> 48) & 255u] ^ tab[7][w >> 56];
    }
}

// out64 = X^T * Y (64x64 over GF(2)), where X and Y are n x 64 matrices.
// Accumulates into 8x256 byte buckets in L1, then reduces to 64 rows.
void mul_64xN_Nx64(const uint64_t *x, const uint64_t *y, uint64_t *out64, uint32_t n) noexcept {
    uint64_t c[8][256];
    std::memset(c, 0, sizeof(c));
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t xi = x[i];
        const uint64_t yi = y[i];
        c[0][xi & 255u] ^= yi;
        c[1][(xi >> 8) & 255u] ^= yi;
        c[2][(xi >> 16) & 255u] ^= yi;
        c[3][(xi >> 24) & 255u] ^= yi;
        c[4][(xi >> 32) & 255u] ^= yi;
        c[5][(xi >> 40) & 255u] ^= yi;
        c[6][(xi >> 48) & 255u] ^= yi;
        c[7][xi >> 56] ^= yi;
    }
    for (unsigned b = 0; b < 8; ++b) {
        for (unsigned bit = 0; bit < 8; ++bit) {
            uint64_t acc = 0;
            for (unsigned j = 0; j < 256; ++j)
                if ((j >> bit) & 1u) acc ^= c[b][j];
            out64[8 * b + bit] = acc;
        }
    }
}

// Compute y[0 .. M.nrows) = M * v[0 .. M.ncols) over GF(2)^64.
struct spmv_m_job {
    const gf2_matrix *M;
    const uint64_t *v;
    uint64_t *y_sparse;
};

void spmv_m_worker(void *ctx, unsigned rank, unsigned width) {
    const auto &job = *static_cast<const spmv_m_job *>(ctx);
    const gf2_matrix &M = *job.M;
    const uint32_t sr = M.sparse_rows;
    const uint32_t lo = uint32_t((uint64_t(sr) * rank) / width);
    const uint32_t hi = uint32_t((uint64_t(sr) * (rank + 1)) / width);
    const uint32_t *rp = M.row_ptr;
    const uint32_t *rc = M.row_cols;
    const uint64_t *v = job.v;
    uint64_t *ys = job.y_sparse;
    for (uint32_t i = lo; i < hi; ++i) {
        uint64_t acc = 0;
        const uint32_t end = rp[i + 1];
        for (uint32_t k = rp[i]; k < end; ++k) acc ^= v[rc[k]];
        ys[i] = acc;
    }
}

void mul_M_v(const gf2_matrix &M, const exec &e, const uint64_t *v, uint64_t *y) noexcept {
    // 1. Dense top rows [0 .. M.dense_rows) via byte-bucket accumulation
    if (M.dense_rows > 0) {
        const unsigned nbytes = (M.dense_rows + 7u) / 8u;
        uint64_t c[8][256];
        std::memset(c, 0, nbytes * 256u * sizeof(uint64_t));
        const uint64_t *dc = M.dense_cols;
        const uint32_t nc = M.ncols;
        for (uint32_t j = 0; j < nc; ++j) {
            const uint64_t m = dc[j];
            const uint64_t vj = v[j];
            for (unsigned b = 0; b < nbytes; ++b) c[b][(m >> (8u * b)) & 255u] ^= vj;
        }
        for (unsigned r = 0; r < M.dense_rows; ++r) {
            const unsigned b = r >> 3;
            const unsigned bit = r & 7u;
            uint64_t acc = 0;
            for (unsigned k = 0; k < 256; ++k)
                if ((k >> bit) & 1u) acc ^= c[b][k];
            y[r] = acc;
        }
    }
    // 2. Sparse rows [M.dense_rows .. M.nrows) via CSR pure gather-XOR
    if (M.sparse_rows > 0) {
        spmv_m_job job{&M, v, y + M.dense_rows};
        if (M.sparse_nnz >= 131072 && e.team.t && e.team.width > 1) {
            team_run(e.team, spmv_m_worker, &job);
        } else {
            spmv_m_worker(&job, 0, 1);
        }
    }
}

// Compute z[0 .. M.ncols) = M^T * u[0 .. M.nrows) over GF(2)^64.
struct spmv_mt_job {
    const gf2_matrix *M;
    const uint64_t *u_sparse;
    const uint64_t (*dense_tab)[256];
    unsigned dense_bytes;
    uint64_t *z;
};

void spmv_mt_worker(void *ctx, unsigned rank, unsigned width) {
    const auto &job = *static_cast<const spmv_mt_job *>(ctx);
    const gf2_matrix &M = *job.M;
    const uint32_t nc = M.ncols;
    const uint32_t lo = uint32_t((uint64_t(nc) * rank) / width);
    const uint32_t hi = uint32_t((uint64_t(nc) * (rank + 1)) / width);
    const uint32_t *cp = M.col_ptr;
    const uint32_t *cr = M.col_rows;
    const uint64_t *dc = M.dense_cols;
    const uint64_t *us = job.u_sparse;
    const unsigned db = job.dense_bytes;
    uint64_t *z = job.z;
    for (uint32_t j = lo; j < hi; ++j) {
        uint64_t acc = 0;
        if (db > 0) {
            const uint64_t m = dc[j];
            for (unsigned b = 0; b < db; ++b) acc ^= job.dense_tab[b][(m >> (8u * b)) & 255u];
        }
        const uint32_t end = cp[j + 1];
        for (uint32_t k = cp[j]; k < end; ++k) acc ^= us[cr[k]];
        z[j] = acc;
    }
}

void mul_Mt_u(const gf2_matrix &M, const exec &e, const uint64_t *u, uint64_t *z) noexcept {
    uint64_t tab[8][256];
    unsigned nbytes = 0;
    if (M.dense_rows > 0) {
        uint64_t u_pad[64];
        std::memset(u_pad, 0, sizeof(u_pad));
        std::memcpy(u_pad, u, M.dense_rows * sizeof(uint64_t));
        nbytes = (M.dense_rows + 7u) / 8u;
        for (unsigned b = 0; b < nbytes; ++b) {
            const uint64_t *ub = u_pad + 8 * b;
            uint64_t *tb = tab[b];
            tb[0] = 0;
            for (unsigned k = 0; k < 8; ++k) {
                const uint64_t uk = ub[k];
                const unsigned step = 1u << k;
                for (unsigned j = 0; j < step; ++j) tb[j + step] = tb[j] ^ uk;
            }
        }
    }
    spmv_mt_job job{&M, u + M.dense_rows, tab, nbytes, z};
    if (M.sparse_nnz >= 131072 && e.team.t && e.team.width > 1) {
        team_run(e.team, spmv_mt_worker, &job);
    } else {
        spmv_mt_worker(&job, 0, 1);
    }
}

// Compute out = M^T * (M * v) using scratch buffer `tmp[M.nrows]`.
void mul_B_v(const gf2_matrix &M, const exec &e, const uint64_t *v, uint64_t *tmp_rows, uint64_t *out) noexcept {
    mul_M_v(M, e, v, tmp_rows);
    mul_Mt_u(M, e, tmp_rows, out);
}

// Montgomery (1995) Section 7: select maximal invertible principal submatrix of symmetric 64x64 `t`,
// prioritizing columns NOT in `last_s[0 .. last_dim)`, writing accepted indices to `s[0 .. ret)` and
// its inverse into `w[0 .. 64)` (zero outside the selected submatrix).
uint32_t find_nonsingular_submatrix(const uint64_t *t, uint32_t *s, const uint32_t *last_s, uint32_t last_dim,
                                    uint64_t *w) noexcept {
    uint64_t M[64][2];
    for (unsigned i = 0; i < 64; ++i) {
        M[i][0] = t[i];
        M[i][1] = 1ull << i;
    }

    uint32_t cols[64];
    uint64_t mask = 0;
    for (uint32_t i = 0; i < last_dim; ++i) {
        cols[63u - i] = last_s[i];
        mask |= 1ull << last_s[i];
    }
    uint32_t pos = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (!(mask & (1ull << i))) cols[pos++] = i;
    }

    uint32_t dim = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t ci = cols[i];
        const uint64_t bit = 1ull << ci;
        uint64_t *row_i = M[ci];

        uint32_t j = i;
        for (; j < 64; ++j) {
            uint64_t *row_j = M[cols[j]];
            if (row_j[0] & bit) {
                uint64_t t0 = row_j[0], t1 = row_j[1];
                row_j[0] = row_i[0];
                row_j[1] = row_i[1];
                row_i[0] = t0;
                row_i[1] = t1;
                break;
            }
        }
        if (j < 64) {
            for (uint32_t k = 0; k < 64; ++k) {
                uint64_t *row_k = M[cols[k]];
                if (row_k != row_i && (row_k[0] & bit)) {
                    row_k[0] ^= row_i[0];
                    row_k[1] ^= row_i[1];
                }
            }
            s[dim++] = ci;
            continue;
        }

        // No pivot in left half: eliminate using right half and zero row ci.
        for (j = i; j < 64; ++j) {
            uint64_t *row_j = M[cols[j]];
            if (row_j[1] & bit) {
                uint64_t t0 = row_j[0], t1 = row_j[1];
                row_j[0] = row_i[0];
                row_j[1] = row_i[1];
                row_i[0] = t0;
                row_i[1] = t1;
                break;
            }
        }
        if (j == 64) return 0;

        for (uint32_t k = 0; k < 64; ++k) {
            uint64_t *row_k = M[cols[k]];
            if (row_k != row_i && (row_k[1] & bit)) {
                row_k[0] ^= row_i[0];
                row_k[1] ^= row_i[1];
            }
        }
        row_i[0] = 0;
        row_i[1] = 0;
    }

    for (unsigned i = 0; i < 64; ++i) w[i] = M[i][1];
    return dim;
}

// Transpose `vec[0 .. len)` (each uint64_t holds 64 columns) into `out[0 .. 64)` rows of `words` uint64_t each.
void transpose_vec_to_rows(const uint64_t *vec, uint32_t len, uint64_t *out_rows, size_t row_words) noexcept {
    std::memset(out_rows, 0, 64u * row_words * sizeof(uint64_t));
    for (uint32_t i = 0; i < len; ++i) {
        uint64_t w = vec[i];
        const size_t wi = i >> 6;
        const uint64_t bm = 1ull << (i & 63u);
        while (w) {
            const unsigned c = unsigned(__builtin_ctzll(w));
            out_rows[c * row_words + wi] |= bm;
            w &= w - 1;
        }
    }
}

// Extract linearly independent non-zero vectors in ker(M) from the 128 candidate columns `[X | V]`
// given their images `[MX | MV]` (each of height `M.nrows`). Writes up to 64 packed dependencies to `deps[ncols]`.
uint32_t extract_kernel_deps(uint32_t nrows, uint32_t ncols, const uint64_t *X, const uint64_t *V, const uint64_t *MX,
                             const uint64_t *MV, uint64_t *deps, frame &scratch) noexcept {
    frame_scope sc(scratch);
    const size_t cwords = (size_t(ncols) + 63u) / 64u;
    const size_t rwords = (size_t(nrows) + 63u) / 64u;

    uint64_t *mat = scratch.take<uint64_t>(128u * cwords);
    uint64_t *amat = scratch.take<uint64_t>(128u * rwords);
    uint64_t *mptr[128];
    uint64_t *aptr[128];
    for (unsigned i = 0; i < 128; ++i) {
        mptr[i] = mat + i * cwords;
        aptr[i] = amat + i * rwords;
    }

    transpose_vec_to_rows(X, ncols, mat, cwords);
    transpose_vec_to_rows(V, ncols, mat + 64u * cwords, cwords);
    transpose_vec_to_rows(MX, nrows, amat, rwords);
    transpose_vec_to_rows(MV, nrows, amat + 64u * rwords, rwords);

    // Step 1: Gauss elimination on `amat` (128 x nrows), mirroring row ops on `mat` (128 x ncols).
    unsigned rank = 0;
    for (uint32_t bitpos = 0; rank < 128 && bitpos < nrows; ++bitpos) {
        const size_t wi = bitpos >> 6;
        const uint64_t bm = 1ull << (bitpos & 63u);
        unsigned piv = rank;
        while (piv < 128 && !(aptr[piv][wi] & bm)) ++piv;
        if (piv == 128) continue;
        if (piv != rank) {
            uint64_t *t = aptr[rank];
            aptr[rank] = aptr[piv];
            aptr[piv] = t;
            t = mptr[rank];
            mptr[rank] = mptr[piv];
            mptr[piv] = t;
        }
        uint64_t *ap = aptr[rank];
        uint64_t *mp = mptr[rank];
        for (unsigned j = rank + 1; j < 128; ++j) {
            if (aptr[j][wi] & bm) {
                uint64_t *aj = aptr[j];
                uint64_t *mj = mptr[j];
                for (size_t k = wi; k < rwords; ++k) aj[k] ^= ap[k];
                for (size_t k = 0; k < cwords; ++k) mj[k] ^= mp[k];
            }
        }
        ++rank;
    }

    // Step 2: Rows `rank .. 127` satisfy M * mptr[r] == 0.
    // Reduce them among themselves to drop zero & linearly dependent rows, keeping up to 64 independent vectors.
    uint64_t *basis[64];
    uint32_t bpiv[64];
    unsigned nb = 0;
    for (unsigned r = rank; r < 128 && nb < 64; ++r) {
        uint64_t *row = mptr[r];
        for (unsigned b = 0; b < nb; ++b) {
            const size_t wi = bpiv[b] >> 6;
            const uint64_t bm = 1ull << (bpiv[b] & 63u);
            if (row[wi] & bm) {
                const uint64_t *br = basis[b];
                for (size_t k = 0; k < cwords; ++k) row[k] ^= br[k];
            }
        }
        // Locate leading nonzero bit in `row`
        uint32_t lead = ncols;
        for (size_t k = 0; k < cwords; ++k) {
            if (row[k]) {
                lead = uint32_t((k << 6) + unsigned(__builtin_ctzll(row[k])));
                break;
            }
        }
        if (lead < ncols) {
            basis[nb] = row;
            bpiv[nb] = lead;
            ++nb;
        }
    }

    // Pack `basis[0 .. nb)` back into `deps[0 .. ncols)`.
    std::memset(deps, 0, size_t(ncols) * sizeof(uint64_t));
    for (unsigned b = 0; b < nb; ++b) {
        const uint64_t *br = basis[b];
        const uint64_t out_bit = 1ull << b;
        for (size_t wi = 0; wi < cwords; ++wi) {
            uint64_t w = br[wi];
            const uint32_t base = uint32_t(wi << 6);
            while (w) {
                const uint32_t c = base + unsigned(__builtin_ctzll(w));
                if (c < ncols) deps[c] |= out_bit;
                w &= w - 1;
            }
        }
    }
    return nb;
}

// Exact dense Gaussian elimination over GF(2) for small matrices (ncols <= 512).
status solve_small_dense_gauss(const gf2_matrix &M, uint64_t *deps, gf2_solve_result &out, frame &scratch) noexcept {
    frame_scope sc(scratch);
    const uint32_t nr = M.nrows;
    const uint32_t nc = M.ncols;
    const size_t cwords = (size_t(nc) + 63u) / 64u;

    uint64_t *rows = scratch.take<uint64_t>(size_t(nr) * cwords);
    std::memset(rows, 0, size_t(nr) * cwords * sizeof(uint64_t));

    // Populate dense rows
    for (uint32_t j = 0; j < nc; ++j) {
        uint64_t dm = M.dense_rows ? M.dense_cols[j] : 0;
        const size_t wi = j >> 6;
        const uint64_t bm = 1ull << (j & 63u);
        while (dm) {
            const uint32_t r = unsigned(__builtin_ctzll(dm));
            if (r < M.dense_rows) rows[size_t(r) * cwords + wi] |= bm;
            dm &= dm - 1;
        }
    }
    // Populate sparse rows
    for (uint32_t sr = 0; sr < M.sparse_rows; ++sr) {
        uint64_t *dst = rows + size_t(sr + M.dense_rows) * cwords;
        for (uint32_t k = M.row_ptr[sr]; k < M.row_ptr[sr + 1]; ++k) {
            const uint32_t j = M.row_cols[k];
            dst[j >> 6] |= 1ull << (j & 63u);
        }
    }

    uint32_t *piv_col = scratch.take<uint32_t>(nr);
    uint8_t *is_piv = scratch.take<uint8_t>(nc);
    std::memset(is_piv, 0, nc);

    // RREF
    uint32_t rank = 0;
    for (uint32_t c = 0; c < nc && rank < nr; ++c) {
        const size_t wi = c >> 6;
        const uint64_t bm = 1ull << (c & 63u);
        uint32_t piv = rank;
        while (piv < nr && !(rows[size_t(piv) * cwords + wi] & bm)) ++piv;
        if (piv == nr) continue;
        if (piv != rank) {
            uint64_t *a = rows + size_t(rank) * cwords;
            uint64_t *b = rows + size_t(piv) * cwords;
            for (size_t k = 0; k < cwords; ++k) {
                uint64_t t = a[k];
                a[k] = b[k];
                b[k] = t;
            }
        }
        uint64_t *pr = rows + size_t(rank) * cwords;
        for (uint32_t r = 0; r < nr; ++r) {
            if (r != rank && (rows[size_t(r) * cwords + wi] & bm)) {
                uint64_t *rr = rows + size_t(r) * cwords;
                for (size_t k = 0; k < cwords; ++k) rr[k] ^= pr[k];
            }
        }
        piv_col[rank++] = c;
        is_piv[c] = 1;
    }

    std::memset(deps, 0, size_t(nc) * sizeof(uint64_t));
    uint32_t nd = 0;
    for (uint32_t f = 0; f < nc && nd < 64; ++f) {
        if (is_piv[f]) continue;
        const uint64_t out_bit = 1ull << nd;
        const size_t wi = f >> 6;
        const uint64_t bm = 1ull << (f & 63u);
        deps[f] |= out_bit;
        for (uint32_t r = 0; r < rank; ++r) {
            if (rows[size_t(r) * cwords + wi] & bm) deps[piv_col[r]] |= out_bit;
        }
        ++nd;
    }

    out.num_deps = nd;
    out.iterations = 0;
    out.used_lanczos = false;
    return ok_status();
}

}  // namespace

size_t gf2_lanczos_bytes(uint32_t nrows, uint32_t ncols) noexcept {
    const size_t n = ncols;
    const size_t r = nrows;
    // Small dense Gauss worst case (ncols <= 512)
    const size_t cwords = (n + 63u) / 64u;
    const size_t rwords = (r + 63u) / 64u;
    size_t gauss_b = (r <= 512 && n <= 512) ? (r * cwords * 8u + r * 4u + n + 4096u) : 0u;
    // Block Lanczos vectors: Y, V0, V[0..2], Vnext, X (7 * ncols * 8) + tmp_rows (2 * nrows * 8)
    // + extract_kernel_deps: 128 * (cwords + rwords) * 8
    size_t bl_b = 7u * n * sizeof(uint64_t) + 2u * r * sizeof(uint64_t) + 128u * (cwords + rwords) * sizeof(uint64_t) +
                  65536u;
    return bl_b > gauss_b ? bl_b : gauss_b;
}

uint64_t gf2_verify_deps(const gf2_matrix &M, const uint64_t *deps, uint32_t num_deps, frame &scratch) noexcept {
    if (num_deps == 0 || M.ncols == 0) return 0;
    if (num_deps > 64) num_deps = 64;
    frame_scope sc(scratch);
    const uint64_t full_mask = num_deps == 64 ? ~uint64_t(0) : ((1ull << num_deps) - 1ull);

    uint64_t nonzero = 0;
    for (uint32_t j = 0; j < M.ncols; ++j) nonzero |= deps[j];

    uint64_t *y = scratch.take<uint64_t>(M.nrows ? M.nrows : 1u);
    exec solo{scratch, {}};
    mul_M_v(M, solo, deps, y);
    uint64_t bad = 0;
    for (uint32_t i = 0; i < M.nrows; ++i) bad |= y[i];
    return full_mask & nonzero & ~bad;
}

status gf2_block_lanczos(const gf2_matrix &M, const exec &e, uint64_t *deps, gf2_solve_result &out,
                         uint64_t seed) noexcept {
    out = {};
    if (M.ncols == 0 || M.ncols <= M.nrows) return status{code::unsupported, subject::domain};

    const size_t need = gf2_lanczos_bytes(M.nrows, M.ncols);
    if (e.stack.room() < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room()};

    // Small exact dense Gauss fast path
    if (M.ncols <= 512) return solve_small_dense_gauss(M, deps, out, e.stack);

    frame_scope sc(e.stack);
    const uint32_t n = M.ncols;
    const uint32_t r = M.nrows;

    uint64_t *Y = e.stack.take<uint64_t>(n);
    uint64_t *V0 = e.stack.take<uint64_t>(n);
    uint64_t *v_buf[3] = {e.stack.take<uint64_t>(n), e.stack.take<uint64_t>(n), e.stack.take<uint64_t>(n)};
    uint64_t *vnext = e.stack.take<uint64_t>(n);
    uint64_t *X = e.stack.take<uint64_t>(n);
    uint64_t *tmp_r0 = e.stack.take<uint64_t>(r);
    uint64_t *tmp_r1 = e.stack.take<uint64_t>(r);

    // Random initial block Y
    uint64_t rng = seed ? seed : 0x51a5c0de12345678ull;
    for (uint32_t i = 0; i < n; ++i) Y[i] = splitmix64(rng);

    // V0 = B * Y = M^T * (M * Y)
    mul_B_v(M, e, Y, tmp_r0, V0);
    std::memcpy(v_buf[0], V0, size_t(n) * sizeof(uint64_t));
    std::memset(v_buf[1], 0, size_t(n) * sizeof(uint64_t));
    std::memset(v_buf[2], 0, size_t(n) * sizeof(uint64_t));
    std::memset(X, 0, size_t(n) * sizeof(uint64_t));

    uint64_t winv_store[3][64]{};
    uint64_t vt_v0_store[3][64]{};
    uint64_t vt_v0_next_store[64]{};
    uint64_t vt_a_v_store[2][64]{};
    uint64_t vt_a2_v_store[2][64]{};

    uint64_t *winv[3] = {winv_store[0], winv_store[1], winv_store[2]};
    uint64_t *vt_v0[3] = {vt_v0_store[0], vt_v0_store[1], vt_v0_store[2]};
    uint64_t *vt_v0_next = vt_v0_next_store;
    uint64_t *vt_a_v[2] = {vt_a_v_store[0], vt_a_v_store[1]};
    uint64_t *vt_a2_v[2] = {vt_a2_v_store[0], vt_a2_v_store[1]};

    uint32_t s[2][64];
    for (uint32_t i = 0; i < 64; ++i) s[1][i] = i;
    uint32_t dim1 = 64;
    uint64_t mask1 = ~uint64_t(0);
    uint32_t dim_solved = 0;
    uint32_t iter = 0;
    const uint32_t max_iters = (r / 32u) + 256u;

    uint64_t d[64], e_mat[64], f_mat[64], f2[64];

    for (; iter < max_iters; ++iter) {
        // vnext = B * v[0]
        mul_B_v(M, e, v_buf[0], tmp_r0, vnext);

        // Gram matrices T1 = v[0]^T * B * v[0], T2 = (B * v[0])^T * (B * v[0])
        mul_64xN_Nx64(v_buf[0], vnext, vt_a_v[0], n);
        mul_64xN_Nx64(vnext, vnext, vt_a2_v[0], n);

        // Termination check: v[0]^T B v[0] == 0
        uint64_t any = 0;
        for (unsigned i = 0; i < 64; ++i) any |= vt_a_v[0][i];
        if (!any) break;

        uint32_t dim0 = find_nonsingular_submatrix(vt_a_v[0], s[0], s[1], dim1, winv[0]);
        if (dim0 == 0) break;

        uint64_t mask0 = 0;
        for (uint32_t i = 0; i < dim0; ++i) mask0 |= 1ull << s[0][i];
        dim_solved += dim0;

        if (dim_solved + 64u < r && (mask0 | mask1) != ~uint64_t(0)) break;

        if (mask0 != ~uint64_t(0)) {
            for (uint32_t i = 0; i < n; ++i) vnext[i] &= mask0;
        }

        if (iter < 4) mul_64xN_Nx64(v_buf[0], V0, vt_v0[0], n);

        // d = I + winv[0] * (vt_a2_v[0] * S0 + vt_a_v[0])
        for (unsigned i = 0; i < 64; ++i) d[i] = (vt_a2_v[0][i] & mask0) ^ vt_a_v[0][i];
        mul_64x64_64x64(winv[0], d, d);
        for (unsigned i = 0; i < 64; ++i) d[i] ^= 1ull << i;
        mul_Nx64_64x64_acc(v_buf[0], d, vnext, n);
        transpose_64x64(d, d);
        mul_64x64_64x64(d, vt_v0[0], vt_v0_next);

        // e = (winv[1] * vt_a_v[0]) * S0
        mul_64x64_64x64(winv[1], vt_a_v[0], e_mat);
        for (unsigned i = 0; i < 64; ++i) e_mat[i] &= mask0;
        mul_Nx64_64x64_acc(v_buf[1], e_mat, vnext, n);
        transpose_64x64(e_mat, e_mat);
        mul_64x64_64x64(e_mat, vt_v0[1], e_mat);
        for (unsigned i = 0; i < 64; ++i) vt_v0_next[i] ^= e_mat[i];

        // f (only needed when previous step had rank < 64)
        if (mask1 != ~uint64_t(0)) {
            mul_64x64_64x64(vt_a_v[1], winv[1], f_mat);
            for (unsigned i = 0; i < 64; ++i) f_mat[i] ^= 1ull << i;
            mul_64x64_64x64(winv[2], f_mat, f_mat);
            for (unsigned i = 0; i < 64; ++i) f2[i] = ((vt_a2_v[1][i] & mask1) ^ vt_a_v[1][i]) & mask0;
            mul_64x64_64x64(f_mat, f2, f_mat);
            mul_Nx64_64x64_acc(v_buf[2], f_mat, vnext, n);
            transpose_64x64(f_mat, f_mat);
            mul_64x64_64x64(f_mat, vt_v0[2], f_mat);
            for (unsigned i = 0; i < 64; ++i) vt_v0_next[i] ^= f_mat[i];
        }

        // X += v[0] * (winv[0] * vt_v0[0])
        mul_64x64_64x64(winv[0], vt_v0[0], d);
        mul_Nx64_64x64_acc(v_buf[0], d, X, n);

        // Rotate sliding windows
        uint64_t *tv = v_buf[2];
        v_buf[2] = v_buf[1];
        v_buf[1] = v_buf[0];
        v_buf[0] = vnext;
        vnext = tv;

        uint64_t *tw = winv[2];
        winv[2] = winv[1];
        winv[1] = winv[0];
        winv[0] = tw;

        uint64_t *tv0 = vt_v0[2];
        vt_v0[2] = vt_v0[1];
        vt_v0[1] = vt_v0[0];
        vt_v0[0] = vt_v0_next;
        vt_v0_next = tv0;

        uint64_t *ta = vt_a_v[1];
        vt_a_v[1] = vt_a_v[0];
        vt_a_v[0] = ta;

        uint64_t *ta2 = vt_a2_v[1];
        vt_a2_v[1] = vt_a2_v[0];
        vt_a2_v[0] = ta2;

        std::memcpy(s[1], s[0], sizeof(s[0]));
        mask1 = mask0;
        dim1 = dim0;
    }

    // X solves B*X = B*Y, so X ^ Y is near ker(B); combine [X ^ Y | v[0]] against M.
    for (uint32_t i = 0; i < n; ++i) X[i] ^= Y[i];
    mul_M_v(M, e, X, tmp_r0);
    mul_M_v(M, e, v_buf[0], tmp_r1);

    out.num_deps = extract_kernel_deps(r, n, X, v_buf[0], tmp_r0, tmp_r1, deps, e.stack);
    out.iterations = iter;
    out.used_lanczos = true;
    return ok_status();
}

}  // namespace sbn4::factor
