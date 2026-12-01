// SPDX-License-Identifier: LGPL-3.0-or-later
// Sparse binary linear algebra over GF(2):
//   - Dense exact Gauss-Jordan fast path for tiny matrices (ncols <= 512)
//   - Montgomery (1995) 64-bit Block Lanczos with Method-of-Four-Russians dense updates
//     and sbn4::team parallel pure-gather SpMV (M*v via CSR + dense strip, M^T*u via CSC + dense strip).
// Zero heap allocation, zero TLS (contract 01).
#include "factor/gf2.hpp"
#include "common/algo.hpp"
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

[[gnu::always_inline]] inline uint64_t eval_m4r(const uint64_t tab[8][256], uint64_t w) noexcept {
    return tab[0][w & 255u] ^ tab[1][(w >> 8) & 255u] ^ tab[2][(w >> 16) & 255u] ^ tab[3][(w >> 24) & 255u] ^
           tab[4][(w >> 32) & 255u] ^ tab[5][(w >> 40) & 255u] ^ tab[6][(w >> 48) & 255u] ^ tab[7][w >> 56];
}

// Reduce an 8x256 byte-bucket accumulator `c` into 64 rows `out64[0..64)`.
void reduce_byte_buckets(const uint64_t c[8][256], uint64_t *out64, unsigned nbytes = 8u) noexcept {
    for (unsigned b = 0; b < nbytes; ++b) {
        const uint64_t *cb = c[b];
        for (unsigned bit = 0; bit < 8u; ++bit) {
            uint64_t acc = 0;
            for (unsigned j = 0; j < 256u; ++j)
                if ((j >> bit) & 1u) acc ^= cb[j];
            out64[8u * b + bit] = acc;
        }
    }
}

// Accumulate partial Gram matrix X[lo..hi)^T * Y[lo..hi) into 64 rows `out64[0..64)` using L1-resident `c[8][256]`.
void gram_slice(const uint64_t *x, const uint64_t *y, uint32_t lo, uint32_t hi, uint64_t c[8][256],
                uint64_t *out64) noexcept {
    std::memset(c, 0, 8u * 256u * sizeof(uint64_t));
    for (uint32_t i = lo; i < hi; ++i) {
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
    reduce_byte_buckets(c, out64, 8u);
}

// Compute equal-NNZ partition `splits[0..width]` over monotone prefix-sum array `ptr[0..count]`.
void partition_by_nnz(const uint32_t *ptr, uint32_t count, unsigned width, uint32_t *splits) noexcept {
    splits[0] = 0;
    splits[width] = count;
    if (width <= 1u || count == 0u) {
        for (unsigned r = 1u; r < width; ++r) splits[r] = count;
        return;
    }
    const uint64_t total = ptr[count];
    for (unsigned r = 1u; r < width; ++r) {
        const uint32_t target = uint32_t((total * r) / width);
        const uint32_t *it = algo::lower_bound(ptr, ptr + count + 1u, target);
        uint32_t idx = uint32_t(it - ptr);
        if (idx > count) idx = count;
        splits[r] = idx;
    }
}

// 4x unrolled CSR gather-XOR slice: y_sparse[lo..hi) = M_sparse[lo..hi) * v
void spmv_m_slice(const gf2_matrix &M, const uint64_t *v, uint64_t *ys, uint32_t lo, uint32_t hi) noexcept {
    const uint32_t *rp = M.row_ptr;
    const uint32_t *rc = M.row_cols;
    for (uint32_t i = lo; i < hi; ++i) {
        uint32_t k = rp[i];
        const uint32_t end = rp[i + 1];
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (; k + 4u <= end; k += 4u) {
            a0 ^= v[rc[k]];
            a1 ^= v[rc[k + 1u]];
            a2 ^= v[rc[k + 2u]];
            a3 ^= v[rc[k + 3u]];
        }
        uint64_t acc = (a0 ^ a1) ^ (a2 ^ a3);
        for (; k < end; ++k) acc ^= v[rc[k]];
        ys[i] = acc;
    }
}

// 4x unrolled CSC gather-XOR + dense-strip slice: z[lo..hi) = M^T[lo..hi) * u
void spmv_mt_slice(const gf2_matrix &M, const uint64_t *u_sparse, const uint64_t dense_tab[8][256], unsigned db,
                   uint64_t *z, uint32_t lo, uint32_t hi) noexcept {
    const uint32_t *cp = M.col_ptr;
    const uint32_t *cr = M.col_rows;
    const uint64_t *dc = M.dense_cols;
    for (uint32_t j = lo; j < hi; ++j) {
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (db > 0u) {
            const uint64_t m = dc[j];
            for (unsigned b = 0; b < db; ++b) a0 ^= dense_tab[b][(m >> (8u * b)) & 255u];
        }
        uint32_t k = cp[j];
        const uint32_t end = cp[j + 1];
        for (; k + 4u <= end; k += 4u) {
            a0 ^= u_sparse[cr[k]];
            a1 ^= u_sparse[cr[k + 1u]];
            a2 ^= u_sparse[cr[k + 2u]];
            a3 ^= u_sparse[cr[k + 3u]];
        }
        uint64_t acc = (a0 ^ a1) ^ (a2 ^ a3);
        for (; k < end; ++k) acc ^= u_sparse[cr[k]];
        z[j] = acc;
    }
}

// Compute y[0 .. M.nrows) = M * v[0 .. M.ncols) over GF(2)^64 (used outside the main Lanczos loop).
struct spmv_m_job {
    const gf2_matrix *M;
    const uint64_t *v;
    uint64_t *y_sparse;
    uint32_t splits[team_max_width + 1u];
};

void spmv_m_worker(void *ctx, unsigned rank, unsigned /*width*/) {
    const auto &job = *static_cast<const spmv_m_job *>(ctx);
    spmv_m_slice(*job.M, job.v, job.y_sparse, job.splits[rank], job.splits[rank + 1u]);
}

void mul_M_v(const gf2_matrix &M, const exec &e, const uint64_t *v, uint64_t *y) noexcept {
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
        uint64_t yd[64]{};
        reduce_byte_buckets(c, yd, nbytes);
        std::memcpy(y, yd, M.dense_rows * sizeof(uint64_t));
    }
    if (M.sparse_rows > 0) {
        spmv_m_job job{&M, v, y + M.dense_rows, {}};
        const unsigned W = (M.sparse_nnz >= 65536u && e.team.t && e.team.width > 1u) ? e.team.width : 1u;
        partition_by_nnz(M.row_ptr, M.sparse_rows, W, job.splits);
        if (W > 1u) {
            team_run(e.team, spmv_m_worker, &job);
        } else {
            spmv_m_slice(M, v, y + M.dense_rows, 0, M.sparse_rows);
        }
    }
}

struct spmv_mt_job {
    const gf2_matrix *M;
    const uint64_t *u_sparse;
    const uint64_t (*dense_tab)[256];
    unsigned dense_bytes;
    uint64_t *z;
    uint32_t splits[team_max_width + 1u];
};

void spmv_mt_worker(void *ctx, unsigned rank, unsigned /*width*/) {
    const auto &job = *static_cast<const spmv_mt_job *>(ctx);
    spmv_mt_slice(*job.M, job.u_sparse, job.dense_tab, job.dense_bytes, job.z, job.splits[rank], job.splits[rank + 1u]);
}

void mul_Mt_u(const gf2_matrix &M, const exec &e, const uint64_t *u, uint64_t *z) noexcept {
    uint64_t tab[8][256];
    unsigned nbytes = 0;
    if (M.dense_rows > 0) {
        uint64_t u_pad[64]{};
        std::memcpy(u_pad, u, M.dense_rows * sizeof(uint64_t));
        nbytes = (M.dense_rows + 7u) / 8u;
        build_m4r_table(u_pad, tab);
    }
    spmv_mt_job job{&M, u + M.dense_rows, tab, nbytes, z, {}};
    const unsigned W = (M.sparse_nnz >= 65536u && e.team.t && e.team.width > 1u) ? e.team.width : 1u;
    partition_by_nnz(M.col_ptr, M.ncols, W, job.splits);
    if (W > 1u) {
        team_run(e.team, spmv_mt_worker, &job);
    } else {
        spmv_mt_slice(M, u + M.dense_rows, tab, nbytes, z, 0, M.ncols);
    }
}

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

struct lanczos_team_ctx {
    const gf2_matrix *M = nullptr;
    team_view tv{};
    unsigned W = 1;
    uint32_t n = 0;
    uint32_t r = 0;
    uint32_t max_iters = 0;
    unsigned dense_bytes = 0;

    uint32_t row_split[team_max_width + 1u]{};
    uint32_t col_split[team_max_width + 1u]{};
    uint32_t vec_split[team_max_width + 1u]{};

    uint64_t *V0 = nullptr;
    uint64_t *v_buf[3]{};
    uint64_t *vnext = nullptr;
    uint64_t *X = nullptr;
    uint64_t *tmp_r0 = nullptr;

    // Per-rank 64-word partial reductions (allocated in frame: W * 64 uint64_t each, cache-line aligned)
    uint64_t *part_yd = nullptr;
    uint64_t *part_t1 = nullptr;
    uint64_t *part_t2 = nullptr;
    uint64_t *part_tv0 = nullptr;

    // Shared M4R tables built once per iteration by rank 0 (allocated in frame: 5 * 8 * 256 uint64_t = 80 KB)
    uint64_t (*tab_dense)[256] = nullptr;
    uint64_t (*tab_d)[256] = nullptr;
    uint64_t (*tab_e)[256] = nullptr;
    uint64_t (*tab_f)[256] = nullptr;
    uint64_t (*tab_cx)[256] = nullptr;

    // Rank-0 scalar Lanczos state shared for broadcast across barriers
    uint64_t winv_store[3][64]{};
    uint64_t vt_v0_store[3][64]{};
    uint64_t vt_v0_next_store[64]{};
    uint64_t vt_a_v_store[2][64]{};
    uint64_t vt_a2_v_store[2][64]{};
    uint64_t *winv[3]{};
    uint64_t *vt_v0[3]{};
    uint64_t *vt_v0_next = nullptr;
    uint64_t *vt_a_v[2]{};
    uint64_t *vt_a2_v[2]{};
    uint32_t s[2][64]{};
    uint32_t dim1 = 64;
    uint32_t dim_solved = 0;
    uint64_t mask0 = ~uint64_t(0);
    uint64_t mask1 = ~uint64_t(0);
    bool has_f = false;
    bool done = false;
    uint32_t iter = 0;
};

void lanczos_team_worker(void *p, unsigned rank, unsigned width) {
    auto &ctx = *static_cast<lanczos_team_ctx *>(p);
    const gf2_matrix &M = *ctx.M;
    const bool par = width > 1u;
    const uint32_t rlo = ctx.row_split[rank];
    const uint32_t rhi = ctx.row_split[rank + 1u];
    const uint32_t clo = ctx.col_split[rank];
    const uint32_t chi = ctx.col_split[rank + 1u];
    const uint32_t vlo = ctx.vec_split[rank];
    const uint32_t vhi = ctx.vec_split[rank + 1u];
    const unsigned db = ctx.dense_bytes;

    // Single L1-resident 16 KB byte-bucket scratch reused sequentially across dense_cols / T1 / T2 / vt_v0.
    uint64_t local_c[8][256];

    auto barrier = [&]() noexcept {
        if (par) team_barrier(ctx.tv, rank);
    };

    for (uint32_t it = 0; it < ctx.max_iters; ++it) {
        const uint64_t *v0 = ctx.v_buf[0];

        // Phase 1: Parallel y = M * v0 (dense top strip + equal-NNZ CSR sparse rows)
        if (db > 0u) {
            std::memset(local_c, 0, db * 256u * sizeof(uint64_t));
            const uint64_t *dc = M.dense_cols;
            for (uint32_t j = vlo; j < vhi; ++j) {
                const uint64_t m = dc[j];
                const uint64_t vj = v0[j];
                for (unsigned b = 0; b < db; ++b) local_c[b][(m >> (8u * b)) & 255u] ^= vj;
            }
            uint64_t *dst = ctx.part_yd + size_t(rank) * 64u;
            reduce_byte_buckets(local_c, dst, db);
        }
        if (rlo < rhi) spmv_m_slice(M, v0, ctx.tmp_r0 + M.dense_rows, rlo, rhi);
        barrier();

        // Phase 2: Rank 0 finishes dense-row reduction and builds dense_tab for M^T
        if (db > 0u) {
            if (rank == 0u) {
                uint64_t u_pad[64]{};
                for (unsigned r_i = 0; r_i < M.dense_rows; ++r_i) {
                    uint64_t acc = 0;
                    for (unsigned t = 0; t < width; ++t) acc ^= ctx.part_yd[size_t(t) * 64u + r_i];
                    u_pad[r_i] = acc;
                    ctx.tmp_r0[r_i] = acc;
                }
                build_m4r_table(u_pad, ctx.tab_dense);
            }
            barrier();
        }

        // Phase 3: Parallel vnext = M^T * tmp_r0 (equal-NNZ CSC) + parallel Gram matrices T1, T2 (, vt_v0)
        if (clo < chi) spmv_mt_slice(M, ctx.tmp_r0 + M.dense_rows, ctx.tab_dense, db, ctx.vnext, clo, chi);
        gram_slice(v0, ctx.vnext, clo, chi, local_c, ctx.part_t1 + size_t(rank) * 64u);
        gram_slice(ctx.vnext, ctx.vnext, clo, chi, local_c, ctx.part_t2 + size_t(rank) * 64u);
        if (it < 4u) gram_slice(v0, ctx.V0, clo, chi, local_c, ctx.part_tv0 + size_t(rank) * 64u);
        barrier();

        // Phase 4: Rank 0 reduces 64x64 Gram matrices, runs Montgomery step, builds M4R update tables
        if (rank == 0u) {
            uint64_t *t1 = ctx.vt_a_v[0];
            uint64_t *t2 = ctx.vt_a2_v[0];
            for (unsigned i = 0; i < 64u; ++i) {
                uint64_t a1 = 0, a2 = 0;
                for (unsigned t = 0; t < width; ++t) {
                    a1 ^= ctx.part_t1[size_t(t) * 64u + i];
                    a2 ^= ctx.part_t2[size_t(t) * 64u + i];
                }
                t1[i] = a1;
                t2[i] = a2;
            }
            if (it < 4u) {
                for (unsigned i = 0; i < 64u; ++i) {
                    uint64_t av0 = 0;
                    for (unsigned t = 0; t < width; ++t) av0 ^= ctx.part_tv0[size_t(t) * 64u + i];
                    ctx.vt_v0[0][i] = av0;
                }
            }

            uint64_t any = 0;
            for (unsigned i = 0; i < 64u; ++i) any |= t1[i];
            if (!any) {
                ctx.done = true;
                ctx.iter = it;
            } else {
                const uint32_t dim0 = find_nonsingular_submatrix(t1, ctx.s[0], ctx.s[1], ctx.dim1, ctx.winv[0]);
                if (dim0 == 0u) {
                    ctx.done = true;
                    ctx.iter = it;
                } else {
                    uint64_t m0 = 0;
                    for (uint32_t i = 0; i < dim0; ++i) m0 |= 1ull << ctx.s[0][i];
                    ctx.dim_solved += dim0;
                    if (ctx.dim_solved + 64u < ctx.r && (m0 | ctx.mask1) != ~uint64_t(0)) {
                        ctx.done = true;
                        ctx.iter = it;
                    } else {
                        ctx.mask0 = m0;
                        uint64_t d[64], e_mat[64], f_mat[64], f2[64], cx[64];

                        // d = I + winv[0] * (vt_a2_v[0] * S0 + vt_a_v[0])
                        for (unsigned i = 0; i < 64u; ++i) d[i] = (t2[i] & m0) ^ t1[i];
                        mul_64x64_64x64(ctx.winv[0], d, d);
                        for (unsigned i = 0; i < 64u; ++i) d[i] ^= 1ull << i;
                        build_m4r_table(d, ctx.tab_d);
                        transpose_64x64(d, d);
                        mul_64x64_64x64(d, ctx.vt_v0[0], ctx.vt_v0_next);

                        // e = (winv[1] * vt_a_v[0]) * S0
                        mul_64x64_64x64(ctx.winv[1], t1, e_mat);
                        for (unsigned i = 0; i < 64u; ++i) e_mat[i] &= m0;
                        build_m4r_table(e_mat, ctx.tab_e);
                        transpose_64x64(e_mat, e_mat);
                        mul_64x64_64x64(e_mat, ctx.vt_v0[1], e_mat);
                        for (unsigned i = 0; i < 64u; ++i) ctx.vt_v0_next[i] ^= e_mat[i];

                        // f (rare: only when previous step had rank < 64)
                        ctx.has_f = (ctx.mask1 != ~uint64_t(0));
                        if (ctx.has_f) {
                            mul_64x64_64x64(ctx.vt_a_v[1], ctx.winv[1], f_mat);
                            for (unsigned i = 0; i < 64u; ++i) f_mat[i] ^= 1ull << i;
                            mul_64x64_64x64(ctx.winv[2], f_mat, f_mat);
                            for (unsigned i = 0; i < 64u; ++i)
                                f2[i] = ((ctx.vt_a2_v[1][i] & ctx.mask1) ^ ctx.vt_a_v[1][i]) & m0;
                            mul_64x64_64x64(f_mat, f2, f_mat);
                            build_m4r_table(f_mat, ctx.tab_f);
                            transpose_64x64(f_mat, f_mat);
                            mul_64x64_64x64(f_mat, ctx.vt_v0[2], f_mat);
                            for (unsigned i = 0; i < 64u; ++i) ctx.vt_v0_next[i] ^= f_mat[i];
                        }

                        // cx = winv[0] * vt_v0[0]
                        mul_64x64_64x64(ctx.winv[0], ctx.vt_v0[0], cx);
                        build_m4r_table(cx, ctx.tab_cx);

                        ctx.dim1 = dim0;
                        ctx.iter = it + 1u;
                    }
                }
            }
        }
        barrier();
        if (ctx.done) break;

        // Phase 5: Parallel L1-chunked vector updates:
        //   vnext = (vnext & mask0) ^ v0*d ^ v1*e (^ v2*f),  X ^= v0*cx
        // Process in 2048-element (16 KB) L1 chunks keeping at most 2 M4R tables (32 KB) active per sub-loop.
        const uint64_t *v1 = ctx.v_buf[1];
        const uint64_t *v2 = ctx.v_buf[2];
        uint64_t *vn = ctx.vnext;
        uint64_t *X = ctx.X;
        const uint64_t m0 = ctx.mask0;
        const bool has_f = ctx.has_f;
        const auto *td = ctx.tab_d;
        const auto *te = ctx.tab_e;
        const auto *tf = ctx.tab_f;
        const auto *tcx = ctx.tab_cx;

        for (uint32_t c0 = vlo; c0 < vhi; c0 += 2048u) {
            const uint32_t c1 = (c0 + 2048u < vhi) ? (c0 + 2048u) : vhi;
            for (uint32_t i = c0; i < c1; ++i) {
                const uint64_t w0 = v0[i];
                vn[i] = (vn[i] & m0) ^ eval_m4r(td, w0);
                X[i] ^= eval_m4r(tcx, w0);
            }
            if (!has_f) {
                for (uint32_t i = c0; i < c1; ++i) vn[i] ^= eval_m4r(te, v1[i]);
            } else {
                for (uint32_t i = c0; i < c1; ++i) vn[i] ^= eval_m4r(te, v1[i]) ^ eval_m4r(tf, v2[i]);
            }
        }

        // Rank 0 rotates sliding-window pointers after all ranks finish Phase 5?
        // Barrier BEFORE rotating pointers is NOT needed if only rank 0 reads/writes ctx pointers AFTER a barrier!
        barrier();
        if (rank == 0u) {
            uint64_t *tv = ctx.v_buf[2];
            ctx.v_buf[2] = ctx.v_buf[1];
            ctx.v_buf[1] = ctx.v_buf[0];
            ctx.v_buf[0] = ctx.vnext;
            ctx.vnext = tv;

            uint64_t *tw = ctx.winv[2];
            ctx.winv[2] = ctx.winv[1];
            ctx.winv[1] = ctx.winv[0];
            ctx.winv[0] = tw;

            uint64_t *tv0 = ctx.vt_v0[2];
            ctx.vt_v0[2] = ctx.vt_v0[1];
            ctx.vt_v0[1] = ctx.vt_v0[0];
            ctx.vt_v0[0] = ctx.vt_v0_next;
            ctx.vt_v0_next = tv0;

            uint64_t *ta = ctx.vt_a_v[1];
            ctx.vt_a_v[1] = ctx.vt_a_v[0];
            ctx.vt_a_v[0] = ta;

            uint64_t *ta2 = ctx.vt_a2_v[1];
            ctx.vt_a2_v[1] = ctx.vt_a2_v[0];
            ctx.vt_a2_v[0] = ta2;

            std::memcpy(ctx.s[1], ctx.s[0], sizeof(ctx.s[0]));
            ctx.mask1 = ctx.mask0;
        }
        barrier();
    }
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
    // + extract_kernel_deps: 128 * (cwords + rwords) * 8 + shared M4R/reduction buffers (256 KB)
    size_t bl_b = 7u * n * sizeof(uint64_t) + 2u * r * sizeof(uint64_t) + 128u * (cwords + rwords) * sizeof(uint64_t) +
                  327680u;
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
    uint64_t *v_buf0 = e.stack.take<uint64_t>(n);
    uint64_t *v_buf1 = e.stack.take<uint64_t>(n);
    uint64_t *v_buf2 = e.stack.take<uint64_t>(n);
    uint64_t *vnext = e.stack.take<uint64_t>(n);
    uint64_t *X = e.stack.take<uint64_t>(n);
    uint64_t *tmp_r0 = e.stack.take<uint64_t>(r);
    uint64_t *tmp_r1 = e.stack.take<uint64_t>(r);

    // Random initial block Y
    uint64_t rng = seed ? seed : 0x51a5c0de12345678ull;
    for (uint32_t i = 0; i < n; ++i) Y[i] = splitmix64(rng);

    // V0 = B * Y = M^T * (M * Y)
    mul_B_v(M, e, Y, tmp_r0, V0);
    std::memcpy(v_buf0, V0, size_t(n) * sizeof(uint64_t));
    std::memset(v_buf1, 0, size_t(n) * sizeof(uint64_t));
    std::memset(v_buf2, 0, size_t(n) * sizeof(uint64_t));
    std::memset(X, 0, size_t(n) * sizeof(uint64_t));

    const unsigned W = (M.sparse_nnz >= 65536u && e.team.t && e.team.width > 1u) ? e.team.width : 1u;

    lanczos_team_ctx ctx{};
    ctx.M = &M;
    ctx.tv = e.team;
    ctx.W = W;
    ctx.n = n;
    ctx.r = r;
    ctx.max_iters = (r / 32u) + 256u;
    ctx.dense_bytes = M.dense_rows ? ((M.dense_rows + 7u) / 8u) : 0u;

    partition_by_nnz(M.row_ptr, M.sparse_rows, W, ctx.row_split);
    partition_by_nnz(M.col_ptr, M.ncols, W, ctx.col_split);
    for (unsigned k = 0; k <= W; ++k) ctx.vec_split[k] = uint32_t((uint64_t(n) * k) / W);

    ctx.V0 = V0;
    ctx.v_buf[0] = v_buf0;
    ctx.v_buf[1] = v_buf1;
    ctx.v_buf[2] = v_buf2;
    ctx.vnext = vnext;
    ctx.X = X;
    ctx.tmp_r0 = tmp_r0;

    ctx.part_yd = e.stack.take<uint64_t>(size_t(W) * 64u);
    ctx.part_t1 = e.stack.take<uint64_t>(size_t(W) * 64u);
    ctx.part_t2 = e.stack.take<uint64_t>(size_t(W) * 64u);
    ctx.part_tv0 = e.stack.take<uint64_t>(size_t(W) * 64u);

    auto *tabs = e.stack.take<uint64_t>(5u * 8u * 256u);
    ctx.tab_dense = reinterpret_cast<uint64_t (*)[256]>(tabs + 0u * 2048u);
    ctx.tab_d = reinterpret_cast<uint64_t (*)[256]>(tabs + 1u * 2048u);
    ctx.tab_e = reinterpret_cast<uint64_t (*)[256]>(tabs + 2u * 2048u);
    ctx.tab_f = reinterpret_cast<uint64_t (*)[256]>(tabs + 3u * 2048u);
    ctx.tab_cx = reinterpret_cast<uint64_t (*)[256]>(tabs + 4u * 2048u);

    for (unsigned i = 0; i < 3u; ++i) {
        ctx.winv[i] = ctx.winv_store[i];
        ctx.vt_v0[i] = ctx.vt_v0_store[i];
    }
    ctx.vt_v0_next = ctx.vt_v0_next_store;
    for (unsigned i = 0; i < 2u; ++i) {
        ctx.vt_a_v[i] = ctx.vt_a_v_store[i];
        ctx.vt_a2_v[i] = ctx.vt_a2_v_store[i];
    }
    for (uint32_t i = 0; i < 64u; ++i) ctx.s[1][i] = i;

    if (W > 1u) {
        team_run(e.team, lanczos_team_worker, &ctx);
    } else {
        lanczos_team_worker(&ctx, 0, 1);
    }

    // X solves B*X = B*Y, so X ^ Y is near ker(B); combine [X ^ Y | v[0]] against M.
    for (uint32_t i = 0; i < n; ++i) X[i] ^= Y[i];
    mul_M_v(M, e, X, tmp_r0);
    mul_M_v(M, e, ctx.v_buf[0], tmp_r1);

    out.num_deps = extract_kernel_deps(r, n, X, ctx.v_buf[0], tmp_r0, tmp_r1, deps, e.stack);
    out.iterations = ctx.iter;
    out.used_lanczos = true;
    return ok_status();
}

}  // namespace sbn4::factor
