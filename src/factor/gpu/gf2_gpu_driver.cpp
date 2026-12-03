// SPDX-License-Identifier: LGPL-3.0-or-later
// Pure C++ host driver for 128-bit GPU Block Lanczos over GF(2) (Montgomery 1995).
// Never includes <hip/...> or <cuda...>; communicates solely through sbn4::gpu runtime and gf2_gpu_ops.
// Zero host heap allocation (all host scratch uses caller `e.stack`; GPU buffers use gpu::alloc_*).
#include "factor/gpu/gf2_gpu.hpp"
#include "common/frame.hpp"
#include "team/team.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sbn4::factor {

namespace {

inline uint64_t splitmix64(uint64_t &state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline gf2_b128 b128_bit(uint32_t bit) noexcept {
    return (bit < 64u) ? gf2_b128{1ull << bit, 0ull} : gf2_b128{0ull, 1ull << (bit - 64u)};
}

inline gf2_b128 b128_xor(gf2_b128 a, gf2_b128 b) noexcept { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
inline gf2_b128 b128_and(gf2_b128 a, gf2_b128 b) noexcept { return {a.lo & b.lo, a.hi & b.hi}; }
inline gf2_b128 b128_or(gf2_b128 a, gf2_b128 b) noexcept { return {a.lo | b.lo, a.hi | b.hi}; }

inline bool b128_is_full(gf2_b128 v) noexcept { return v.lo == ~uint64_t(0) && v.hi == ~uint64_t(0); }

inline bool b128_test(gf2_b128 v, uint32_t bit) noexcept {
    return (((bit < 64u ? v.lo : v.hi) >> (bit & 63u)) & 1ull) != 0ull;
}

// Fast 5-step Hacker's Delight 32x32 bit-matrix transpose.
void transpose_32x32(const uint32_t src[32], uint32_t dst[32]) noexcept {
    uint32_t b[32];
    std::memcpy(b, src, sizeof(b));
    uint32_t m = 0x0000ffffu;
    for (unsigned j = 16u; j != 0u; j >>= 1, m ^= (m << j)) {
        for (unsigned k = 0u; k < 32u; k = (k + j + 1u) & ~j) {
            uint32_t t = ((b[k] >> j) ^ b[k + j]) & m;
            b[k + j] ^= t;
            b[k] ^= (t << j);
        }
    }
    std::memcpy(dst, b, sizeof(b));
}

// Fast 6-step Hacker's Delight 64x64 bit-matrix transpose.
void transpose_64x64(const uint64_t src[64], uint64_t dst[64]) noexcept {
    uint64_t b[64];
    std::memcpy(b, src, sizeof(b));
    uint64_t m = 0x00000000ffffffffull;
    for (unsigned j = 32u; j != 0u; j >>= 1, m ^= (m << j)) {
        for (unsigned k = 0u; k < 64u; k = (k + j + 1u) & ~j) {
            uint64_t t = ((b[k] >> j) ^ b[k + j]) & m;
            b[k + j] ^= t;
            b[k] ^= (t << j);
        }
    }
    std::memcpy(dst, b, sizeof(b));
}

// Fill the 6 lower off-diagonal 32x32 blocks of a symmetric 128x128 GF(2) matrix from its upper blocks.
void symmetrize_upper_128(gf2_b128 T[128]) noexcept {
    auto *w = reinterpret_cast<uint32_t (*)[4]>(T);
    for (unsigned bi = 0u; bi < 4u; ++bi) {
        for (unsigned bj = bi + 1u; bj < 4u; ++bj) {
            uint32_t src[32], dst[32];
            for (unsigned r = 0u; r < 32u; ++r) src[r] = w[bi * 32u + r][bj];
            transpose_32x32(src, dst);
            for (unsigned r = 0u; r < 32u; ++r) w[bj * 32u + r][bi] = dst[r];
        }
    }
}

// Transpose a 128x128 GF(2) matrix (aliasing safe) via four 64x64 transposes.
void transpose_128x128(const gf2_b128 a[128], gf2_b128 out[128]) noexcept {
    uint64_t q00[64], q01[64], q10[64], q11[64];
    uint64_t t00[64], t01[64], t10[64], t11[64];
    for (unsigned i = 0u; i < 64u; ++i) {
        q00[i] = a[i].lo;
        q01[i] = a[i].hi;
        q10[i] = a[i + 64u].lo;
        q11[i] = a[i + 64u].hi;
    }
    transpose_64x64(q00, t00);
    transpose_64x64(q01, t01);
    transpose_64x64(q10, t10);
    transpose_64x64(q11, t11);
    for (unsigned i = 0u; i < 64u; ++i) {
        out[i].lo = t00[i];
        out[i].hi = t10[i];
        out[i + 64u].lo = t01[i];
        out[i + 64u].hi = t11[i];
    }
}

// 4-bit M4R 128x128 GF(2) matrix multiply: c = a * b (aliasing safe; ~0.8 us on Zen 5).
void mul_128x128(const gf2_b128 a[128], const gf2_b128 b[128], gf2_b128 c[128]) noexcept {
    gf2_b128 tab[32][16];
    for (unsigned nib = 0u; nib < 32u; ++nib) {
        const gf2_b128 *br = b + 4u * nib;
        gf2_b128 *tb = tab[nib];
        tb[0] = {0ull, 0ull};
        tb[1] = br[0];
        tb[2] = br[1];
        tb[3] = b128_xor(br[0], br[1]);
        tb[4] = br[2];
        tb[5] = b128_xor(br[0], br[2]);
        tb[6] = b128_xor(br[1], br[2]);
        tb[7] = b128_xor(tb[3], br[2]);
        for (unsigned j = 0u; j < 8u; ++j) tb[j + 8u] = b128_xor(tb[j], br[3]);
    }
    gf2_b128 tmp[128];
    for (unsigned i = 0u; i < 128u; ++i) {
        uint64_t lo = a[i].lo;
        uint64_t hi = a[i].hi;
        uint64_t rlo = 0ull, rhi = 0ull;
        for (unsigned nib = 0u; nib < 16u; ++nib) {
            const gf2_b128 t = tab[nib][(lo >> (4u * nib)) & 15u];
            rlo ^= t.lo;
            rhi ^= t.hi;
        }
        for (unsigned nib = 0u; nib < 16u; ++nib) {
            const gf2_b128 t = tab[16u + nib][(hi >> (4u * nib)) & 15u];
            rlo ^= t.lo;
            rhi ^= t.hi;
        }
        tmp[i] = {rlo, rhi};
    }
    std::memcpy(c, tmp, sizeof(tmp));
}

// Montgomery (1995) Section 7 generalized to 128x128:
// Select maximal invertible principal submatrix of symmetric 128x128 `t`, prioritizing columns NOT in
// `last_s[0 .. last_dim)`. Writes accepted column indices to `s[0 .. ret)` and inverse into `w[0 .. 128)`.
uint32_t find_nonsingular_submatrix_128(const gf2_b128 t[128], uint32_t s[128], const uint32_t last_s[128],
                                        uint32_t last_dim, gf2_b128 w[128]) noexcept {
    gf2_b128 M[128][2];
    for (unsigned i = 0u; i < 128u; ++i) {
        M[i][0] = t[i];
        M[i][1] = b128_bit(i);
    }

    uint32_t cols[128];
    gf2_b128 mask{0ull, 0ull};
    for (uint32_t i = 0u; i < last_dim; ++i) {
        cols[127u - i] = last_s[i];
        mask = b128_or(mask, b128_bit(last_s[i]));
    }
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < 128u; ++i) {
        if (!b128_test(mask, i)) cols[pos++] = i;
    }

    uint32_t dim = 0u;
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint32_t ci = cols[i];
        const bool hi_half = (ci >= 64u);
        const uint64_t bit = 1ull << (ci & 63u);
        gf2_b128 *row_i = M[ci];

        uint32_t j = i;
        for (; j < 128u; ++j) {
            gf2_b128 *row_j = M[cols[j]];
            if ((hi_half ? row_j[0].hi : row_j[0].lo) & bit) {
                const gf2_b128 t0 = row_j[0], t1 = row_j[1];
                row_j[0] = row_i[0];
                row_j[1] = row_i[1];
                row_i[0] = t0;
                row_i[1] = t1;
                break;
            }
        }
        if (j < 128u) {
            const uint64_t r0lo = row_i[0].lo, r0hi = row_i[0].hi;
            const uint64_t r1lo = row_i[1].lo, r1hi = row_i[1].hi;
            const unsigned lshift = 63u - (ci & 63u);
            auto elim_left = [&](uint32_t k0, uint32_t k1) noexcept {
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint64_t w = hi_half ? M[k][0].hi : M[k][0].lo;
                    const uint64_t m = static_cast<uint64_t>(static_cast<int64_t>(w << lshift) >> 63);
                    M[k][0].lo ^= r0lo & m;
                    M[k][0].hi ^= r0hi & m;
                    M[k][1].lo ^= r1lo & m;
                    M[k][1].hi ^= r1hi & m;
                }
            };
            elim_left(0u, ci);
            elim_left(ci + 1u, 128u);
            s[dim++] = ci;
            continue;
        }

        // No pivot in left half: eliminate using right half and zero row ci.
        for (j = i; j < 128u; ++j) {
            gf2_b128 *row_j = M[cols[j]];
            if ((hi_half ? row_j[1].hi : row_j[1].lo) & bit) {
                const gf2_b128 t0 = row_j[0], t1 = row_j[1];
                row_j[0] = row_i[0];
                row_j[1] = row_i[1];
                row_i[0] = t0;
                row_i[1] = t1;
                break;
            }
        }
        if (j == 128u) return 0u;

        {
            const uint64_t r0lo = row_i[0].lo, r0hi = row_i[0].hi;
            const uint64_t r1lo = row_i[1].lo, r1hi = row_i[1].hi;
            const unsigned lshift = 63u - (ci & 63u);
            auto elim_right = [&](uint32_t k0, uint32_t k1) noexcept {
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint64_t w = hi_half ? M[k][1].hi : M[k][1].lo;
                    const uint64_t m = static_cast<uint64_t>(static_cast<int64_t>(w << lshift) >> 63);
                    M[k][0].lo ^= r0lo & m;
                    M[k][0].hi ^= r0hi & m;
                    M[k][1].lo ^= r1lo & m;
                    M[k][1].hi ^= r1hi & m;
                }
            };
            elim_right(0u, ci);
            elim_right(ci + 1u, 128u);
        }
        row_i[0] = {0ull, 0ull};
        row_i[1] = {0ull, 0ull};
    }

    for (unsigned i = 0u; i < 128u; ++i) w[i] = M[i][1];
    return dim;
}

// Stream a device 128-bit vector `d_vec[0..len)` in 64K-element chunks through `h_chunk` and transpose
// its 128 bit-columns into 128 rows `out_rows[0..128)` (each `row_words` uint64s).
status d2h_transpose_vec128(const gf2_b128 *d_vec, uint32_t len, gf2_b128 *h_chunk, uint32_t chunk_cap,
                            uint64_t *out_rows, size_t row_words, gpu::stream_t st) noexcept {
    std::memset(out_rows, 0, 128u * row_words * sizeof(uint64_t));
    for (uint32_t off = 0u; off < len; off += chunk_cap) {
        const uint32_t cnt = (off + chunk_cap < len) ? chunk_cap : (len - off);
        status s = gpu::memcpy_d2h(h_chunk, d_vec + off, size_t(cnt) * sizeof(gf2_b128), st);
        if (s.ok()) s = gpu::stream_sync(st);
        if (!s.ok()) return s;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = off + i;
            const size_t wi = pos >> 6;
            const uint64_t bm = 1ull << (pos & 63u);
            uint64_t wlo = h_chunk[i].lo;
            while (wlo) {
                const unsigned c = unsigned(__builtin_ctzll(wlo));
                out_rows[size_t(c) * row_words + wi] |= bm;
                wlo &= wlo - 1ull;
            }
            uint64_t whi = h_chunk[i].hi;
            while (whi) {
                const unsigned c = 64u + unsigned(__builtin_ctzll(whi));
                out_rows[size_t(c) * row_words + wi] |= bm;
                whi &= whi - 1ull;
            }
        }
    }
    return ok_status();
}

// Extract up to 64 linearly independent non-zero vectors in ker(M) from 256 candidate columns `[X | V]`
// given their transposed images `amat[256][rwords]` and vectors `mat[256][cwords]`.
uint32_t extract_kernel_deps_256(uint32_t nrows, uint32_t ncols, uint64_t *mat, uint64_t *amat, size_t cwords,
                                 size_t rwords, uint64_t *deps) noexcept {
    uint64_t *mptr[256];
    uint64_t *aptr[256];
    for (unsigned i = 0u; i < 256u; ++i) {
        mptr[i] = mat + size_t(i) * cwords;
        aptr[i] = amat + size_t(i) * rwords;
    }

    // Step 1: Gauss elimination on `amat` (256 x nrows), mirroring row ops on `mat` (256 x ncols).
    unsigned rank = 0u;
    for (uint32_t bitpos = 0u; rank < 256u && bitpos < nrows; ++bitpos) {
        const size_t wi = bitpos >> 6;
        const uint64_t bm = 1ull << (bitpos & 63u);
        unsigned piv = rank;
        while (piv < 256u && !(aptr[piv][wi] & bm)) ++piv;
        if (piv == 256u) continue;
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
        for (unsigned j = rank + 1u; j < 256u; ++j) {
            if (aptr[j][wi] & bm) {
                uint64_t *aj = aptr[j];
                uint64_t *mj = mptr[j];
                for (size_t k = wi; k < rwords; ++k) aj[k] ^= ap[k];
                for (size_t k = 0u; k < cwords; ++k) mj[k] ^= mp[k];
            }
        }
        ++rank;
    }

    // Step 2: Rows `rank .. 255` satisfy M * mptr[r] == 0. Keep up to 64 linearly independent non-zero vectors.
    uint64_t *basis[64];
    uint32_t bpiv[64];
    unsigned nb = 0u;
    for (unsigned r = rank; r < 256u && nb < 64u; ++r) {
        uint64_t *row = mptr[r];
        for (unsigned b = 0u; b < nb; ++b) {
            const size_t wi = bpiv[b] >> 6;
            const uint64_t bm = 1ull << (bpiv[b] & 63u);
            if (row[wi] & bm) {
                const uint64_t *br = basis[b];
                for (size_t k = 0u; k < cwords; ++k) row[k] ^= br[k];
            }
        }
        uint32_t lead = ncols;
        for (size_t k = 0u; k < cwords; ++k) {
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

    std::memset(deps, 0, size_t(ncols) * sizeof(uint64_t));
    for (unsigned b = 0u; b < nb; ++b) {
        const uint64_t *br = basis[b];
        const uint64_t out_bit = 1ull << b;
        for (size_t wi = 0u; wi < cwords; ++wi) {
            uint64_t w = br[wi];
            const uint32_t base = uint32_t(wi << 6);
            while (w) {
                const uint32_t c = base + unsigned(__builtin_ctzll(w));
                if (c < ncols) deps[c] |= out_bit;
                w &= w - 1ull;
            }
        }
    }
    return nb;
}

// ============================================================================
// 256-bit host GF(2) Block Lanczos algebra & zero-extra-RAM streaming extractor
// ============================================================================
inline gf2_b256 b256_bit(uint32_t bit) noexcept {
    gf2_b256 r{};
    r.w[bit >> 6u] = 1ull << (bit & 63u);
    return r;
}

inline gf2_b256 b256_xor(gf2_b256 a, gf2_b256 b) noexcept {
    return {{a.w[0] ^ b.w[0], a.w[1] ^ b.w[1], a.w[2] ^ b.w[2], a.w[3] ^ b.w[3]}};
}

inline gf2_b256 b256_and(gf2_b256 a, gf2_b256 b) noexcept {
    return {{a.w[0] & b.w[0], a.w[1] & b.w[1], a.w[2] & b.w[2], a.w[3] & b.w[3]}};
}

inline gf2_b256 b256_or(gf2_b256 a, gf2_b256 b) noexcept {
    return {{a.w[0] | b.w[0], a.w[1] | b.w[1], a.w[2] | b.w[2], a.w[3] | b.w[3]}};
}

inline bool b256_is_full(gf2_b256 v) noexcept {
    return (v.w[0] & v.w[1] & v.w[2] & v.w[3]) == ~uint64_t(0);
}

inline bool b256_test(gf2_b256 v, uint32_t bit) noexcept {
    return ((v.w[bit >> 6u] >> (bit & 63u)) & 1ull) != 0ull;
}

// Fill the 28 lower off-diagonal 32x32 blocks of a symmetric 256x256 GF(2) matrix from its upper blocks.
void symmetrize_upper_256(gf2_b256 T[256]) noexcept {
    auto *w = reinterpret_cast<uint32_t (*)[8]>(T);
    for (unsigned bi = 0u; bi < 8u; ++bi) {
        for (unsigned bj = bi + 1u; bj < 8u; ++bj) {
            uint32_t src[32], dst[32];
            for (unsigned r = 0u; r < 32u; ++r) src[r] = w[bi * 32u + r][bj];
            transpose_32x32(src, dst);
            for (unsigned r = 0u; r < 32u; ++r) w[bj * 32u + r][bi] = dst[r];
        }
    }
}

// Transpose a 256x256 GF(2) matrix (aliasing safe) via sixteen 64x64 transposes.
void transpose_256x256(const gf2_b256 a[256], gf2_b256 out[256]) noexcept {
    gf2_b256 tmp[256];
    for (unsigned bi = 0u; bi < 4u; ++bi) {
        for (unsigned bj = 0u; bj < 4u; ++bj) {
            uint64_t src[64], dst[64];
            for (unsigned r = 0u; r < 64u; ++r) src[r] = a[bi * 64u + r].w[bj];
            transpose_64x64(src, dst);
            for (unsigned r = 0u; r < 64u; ++r) tmp[bj * 64u + r].w[bi] = dst[r];
        }
    }
    std::memcpy(out, tmp, sizeof(tmp));
}

// 8-bit M4R 256x256 GF(2) matrix multiply: c = a * b (aliasing safe; 4-byte 32 KB L1-blocked tables).
void mul_256x256(const gf2_b256 a[256], const gf2_b256 b[256], gf2_b256 c[256]) noexcept {
    alignas(64) uint64_t tab[4][256][4];
    alignas(64) uint64_t tmp[256][4];
    std::memset(tmp, 0, sizeof(tmp));
    const auto *ab = reinterpret_cast<const uint8_t *>(a);
    for (unsigned blk = 0u; blk < 8u; ++blk) {
        for (unsigned q = 0u; q < 4u; ++q) {
            const gf2_b256 *br = b + (blk * 4u + q) * 8u;
            uint64_t (*tb)[4] = tab[q];
            tb[0][0] = tb[0][1] = tb[0][2] = tb[0][3] = 0ull;
            for (unsigned k = 0u; k < 4u; ++k) tb[1][k] = br[0].w[k];
            for (unsigned j = 0u; j < 2u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[2u + j][k] = tb[j][k] ^ br[1].w[k];
            for (unsigned j = 0u; j < 4u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[4u + j][k] = tb[j][k] ^ br[2].w[k];
            for (unsigned j = 0u; j < 8u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[8u + j][k] = tb[j][k] ^ br[3].w[k];
            for (unsigned j = 0u; j < 16u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[16u + j][k] = tb[j][k] ^ br[4].w[k];
            for (unsigned j = 0u; j < 32u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[32u + j][k] = tb[j][k] ^ br[5].w[k];
            for (unsigned j = 0u; j < 64u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[64u + j][k] = tb[j][k] ^ br[6].w[k];
            for (unsigned j = 0u; j < 128u; ++j)
                for (unsigned k = 0u; k < 4u; ++k) tb[128u + j][k] = tb[j][k] ^ br[7].w[k];
        }
        const unsigned boff = blk * 4u;
        for (unsigned i = 0u; i < 256u; ++i) {
            const uint8_t *ar = ab + i * 32u + boff;
            const uint64_t *t0 = tab[0][ar[0]];
            const uint64_t *t1 = tab[1][ar[1]];
            const uint64_t *t2 = tab[2][ar[2]];
            const uint64_t *t3 = tab[3][ar[3]];
            for (unsigned k = 0u; k < 4u; ++k) tmp[i][k] ^= t0[k] ^ t1[k] ^ t2[k] ^ t3[k];
        }
    }
    std::memcpy(c, tmp, sizeof(tmp));
}

// Montgomery (1995) Section 7 generalized to 256x256.
uint32_t find_nonsingular_submatrix_256(const gf2_b256 t[256], uint32_t s[256], const uint32_t last_s[256],
                                        uint32_t last_dim, gf2_b256 w[256]) noexcept {
    gf2_b256 M[256][2];
    for (unsigned i = 0u; i < 256u; ++i) {
        M[i][0] = t[i];
        M[i][1] = b256_bit(i);
    }

    uint32_t cols[256];
    gf2_b256 mask{};
    for (uint32_t i = 0u; i < last_dim; ++i) {
        cols[255u - i] = last_s[i];
        mask = b256_or(mask, b256_bit(last_s[i]));
    }
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < 256u; ++i) {
        if (!b256_test(mask, i)) cols[pos++] = i;
    }

    uint32_t dim = 0u;
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t ci = cols[i];
        const unsigned wd = ci >> 6u;
        const uint64_t bit = 1ull << (ci & 63u);
        gf2_b256 *row_i = M[ci];

        uint32_t j = i;
        for (; j < 256u; ++j) {
            gf2_b256 *row_j = M[cols[j]];
            if (row_j[0].w[wd] & bit) {
                const gf2_b256 t0 = row_j[0], t1 = row_j[1];
                row_j[0] = row_i[0];
                row_j[1] = row_i[1];
                row_i[0] = t0;
                row_i[1] = t1;
                break;
            }
        }
        if (j < 256u) {
            const gf2_b256 r0 = row_i[0];
            const gf2_b256 r1 = row_i[1];
            const unsigned lshift = 63u - (ci & 63u);
            auto elim_left = [&](uint32_t k0, uint32_t k1) noexcept {
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint64_t m = static_cast<uint64_t>(static_cast<int64_t>(M[k][0].w[wd] << lshift) >> 63);
                    M[k][0].w[0] ^= r0.w[0] & m;
                    M[k][0].w[1] ^= r0.w[1] & m;
                    M[k][0].w[2] ^= r0.w[2] & m;
                    M[k][0].w[3] ^= r0.w[3] & m;
                    M[k][1].w[0] ^= r1.w[0] & m;
                    M[k][1].w[1] ^= r1.w[1] & m;
                    M[k][1].w[2] ^= r1.w[2] & m;
                    M[k][1].w[3] ^= r1.w[3] & m;
                }
            };
            elim_left(0u, ci);
            elim_left(ci + 1u, 256u);
            s[dim++] = ci;
            continue;
        }

        // No pivot in left half: eliminate using right half and zero row ci.
        for (j = i; j < 256u; ++j) {
            gf2_b256 *row_j = M[cols[j]];
            if (row_j[1].w[wd] & bit) {
                const gf2_b256 t0 = row_j[0], t1 = row_j[1];
                row_j[0] = row_i[0];
                row_j[1] = row_i[1];
                row_i[0] = t0;
                row_i[1] = t1;
                break;
            }
        }
        if (j == 256u) return 0u;

        {
            const gf2_b256 r0 = row_i[0];
            const gf2_b256 r1 = row_i[1];
            const unsigned lshift = 63u - (ci & 63u);
            auto elim_right = [&](uint32_t k0, uint32_t k1) noexcept {
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint64_t m = static_cast<uint64_t>(static_cast<int64_t>(M[k][1].w[wd] << lshift) >> 63);
                    M[k][0].w[0] ^= r0.w[0] & m;
                    M[k][0].w[1] ^= r0.w[1] & m;
                    M[k][0].w[2] ^= r0.w[2] & m;
                    M[k][0].w[3] ^= r0.w[3] & m;
                    M[k][1].w[0] ^= r1.w[0] & m;
                    M[k][1].w[1] ^= r1.w[1] & m;
                    M[k][1].w[2] ^= r1.w[2] & m;
                    M[k][1].w[3] ^= r1.w[3] & m;
                }
            };
            elim_right(0u, ci);
            elim_right(ci + 1u, 256u);
        }
        row_i[0] = {};
        row_i[1] = {};
    }

    for (unsigned i = 0u; i < 256u; ++i) w[i] = M[i][1];
    return dim;
}

// Build bitmasks over 4 uint64 words selecting column bits `[col_beg, col_beg + count)` in `[0, 256)`.
void make_b256_col_masks(uint32_t col_beg, uint32_t count, uint64_t wmask[4]) noexcept {
    wmask[0] = wmask[1] = wmask[2] = wmask[3] = 0ull;
    const uint32_t col_end = col_beg + count;
    for (uint32_t wd = 0u; wd < 4u; ++wd) {
        const uint32_t lo = wd * 64u;
        const uint32_t hi = lo + 64u;
        const uint32_t a = (col_beg > lo) ? col_beg : lo;
        const uint32_t b = (col_end < hi) ? col_end : hi;
        if (a < b) {
            const uint32_t len = b - a;
            const uint64_t m = (len == 64u) ? ~uint64_t(0) : ((1ull << len) - 1ull);
            wmask[wd] = m << (a - lo);
        }
    }
}

// Stream a device 256-bit vector slice `[col_beg, col_beg + count)` into `dst_ptrs[0..count)`.
status d2h_transpose_vec256_slice(const gf2_b256 *d_vec, uint32_t len, uint32_t row_off, uint32_t col_beg,
                                  uint32_t count, gf2_b256 *h_chunk, uint32_t chunk_cap, uint64_t *const *dst_ptrs,
                                  gpu::stream_t st) noexcept {
    uint64_t wmask[4];
    make_b256_col_masks(col_beg, count, wmask);
    for (uint32_t off = 0u; off < len; off += chunk_cap) {
        const uint32_t cnt = (off + chunk_cap < len) ? chunk_cap : (len - off);
        status s = gpu::memcpy_d2h(h_chunk, d_vec + off, size_t(cnt) * sizeof(gf2_b256), st);
        if (s.ok()) s = gpu::stream_sync(st);
        if (!s.ok()) return s;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = row_off + off + i;
            const size_t wi = pos >> 6u;
            const uint64_t bm = 1ull << (pos & 63u);
            for (uint32_t wd = 0u; wd < 4u; ++wd) {
                uint64_t bits = h_chunk[i].w[wd] & wmask[wd];
                const uint32_t base = wd * 64u;
                while (bits) {
                    const uint32_t c = base + unsigned(__builtin_ctzll(bits));
                    dst_ptrs[c - col_beg][wi] |= bm;
                    bits &= bits - 1ull;
                }
            }
        }
    }
    return ok_status();
}

// Streaming incremental Gauss kernel extractor operating inside a fixed 256-row buffer (`mat` + `amat`).
// Keeps active pivots in `[0, rank)`, kernel basis in `[256 - nb, 256)`, and free scratch in `[rank, 256 - nb)`.
struct kernel_extractor_256 {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    size_t cwords = 0;
    size_t rwords = 0;
    uint64_t *mptr[256]{};
    uint64_t *aptr[256]{};
    uint32_t piv_bit[256]{};
    uint32_t bpiv[64]{};
    uint32_t rank = 0;
    uint32_t nb = 0;

    void init(uint32_t nr, uint32_t nc, uint64_t *mat, uint64_t *amat, size_t cw, size_t rw) noexcept {
        nrows = nr;
        ncols = nc;
        cwords = cw;
        rwords = rw;
        rank = 0u;
        nb = 0u;
        for (unsigned i = 0u; i < 256u; ++i) {
            mptr[i] = mat + size_t(i) * cwords;
            aptr[i] = amat + size_t(i) * rwords;
        }
    }

    uint32_t free_slots() const noexcept { return (rank + nb < 256u) ? (256u - rank - nb) : 0u; }

    void ingest_batch(uint32_t count) noexcept {
        const uint32_t start = rank;
        uint32_t end = start + count;  // invariant: end <= 256 - nb
        for (uint32_t idx = start; idx < end && nb < 64u;) {
            uint64_t *ar = aptr[idx];
            uint64_t *mr = mptr[idx];
            for (uint32_t p = 0u; p < rank; ++p) {
                const uint32_t pb = piv_bit[p];
                const size_t wi = pb >> 6u;
                const uint64_t bm = 1ull << (pb & 63u);
                if (ar[wi] & bm) {
                    const uint64_t *ap = aptr[p];
                    const uint64_t *mp = mptr[p];
                    for (size_t k = 0u; k < rwords; ++k) ar[k] ^= ap[k];
                    for (size_t k = 0u; k < cwords; ++k) mr[k] ^= mp[k];
                }
            }
            uint32_t lead_a = nrows;
            for (size_t k = 0u; k < rwords; ++k) {
                if (ar[k]) {
                    lead_a = uint32_t((k << 6u) + unsigned(__builtin_ctzll(ar[k])));
                    break;
                }
            }
            if (lead_a < nrows) {
                if (idx != rank) {
                    uint64_t *ta = aptr[rank];
                    aptr[rank] = aptr[idx];
                    aptr[idx] = ta;
                    uint64_t *tm = mptr[rank];
                    mptr[rank] = mptr[idx];
                    mptr[idx] = tm;
                }
                piv_bit[rank] = lead_a;
                ++rank;
                ++idx;
            } else {
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t bb = bpiv[b];
                    const size_t wi = bb >> 6u;
                    const uint64_t bm = 1ull << (bb & 63u);
                    if (mr[wi] & bm) {
                        const uint64_t *br = mptr[255u - b];
                        for (size_t k = 0u; k < cwords; ++k) mr[k] ^= br[k];
                    }
                }
                uint32_t lead_m = ncols;
                for (size_t k = 0u; k < cwords; ++k) {
                    if (mr[k]) {
                        lead_m = uint32_t((k << 6u) + unsigned(__builtin_ctzll(mr[k])));
                        break;
                    }
                }
                if (lead_m < ncols && nb < 64u) {
                    const uint32_t dst = 255u - nb;
                    uint64_t *ta = aptr[dst];
                    aptr[dst] = aptr[idx];
                    aptr[idx] = ta;
                    uint64_t *tm = mptr[dst];
                    mptr[dst] = mptr[idx];
                    mptr[idx] = tm;
                    bpiv[nb] = lead_m;
                    ++nb;
                    if (dst < end) {
                        end = dst;  // restore end <= 256 - nb; unprocessed row moved from dst to idx (if idx < dst)
                    } else {
                        ++idx;
                    }
                } else {
                    ++idx;
                }
            }
        }
    }

    uint32_t scatter_deps(uint64_t *deps) const noexcept {
        std::memset(deps, 0, size_t(ncols) * sizeof(uint64_t));
        for (unsigned b = 0u; b < nb; ++b) {
            const uint64_t *br = mptr[255u - b];
            const uint64_t out_bit = 1ull << b;
            for (size_t wi = 0u; wi < cwords; ++wi) {
                uint64_t w = br[wi];
                const uint32_t base = uint32_t(wi << 6u);
                while (w) {
                    const uint32_t c = base + unsigned(__builtin_ctzll(w));
                    if (c < ncols) deps[c] |= out_bit;
                    w &= w - 1ull;
                }
            }
        }
        return nb;
    }
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Parallel builder for 16-bit cache-blocked striped CSR/CSC (pass1=64K, pass2=128K, pass4=256K).
// Supports chunked pass-window uploads (<= 128 MiB pinned host RAM even on 4M+ RSA-150..RSA-165 matrices!).
constexpr uint32_t kMaxStripedPasses = 64u;
constexpr uint32_t kMaxStripedStrips = 128u;

struct striped_build_ctx {
    const uint32_t *ptr = nullptr;
    const uint32_t *idx = nullptr;
    uint32_t num_rows = 0;
    uint32_t pass_beg = 0;
    uint32_t pass_cnt = 0;
    uint32_t pass_width = 2;
    uint32_t base_idx_off = 0;
    uint32_t row_split[team_max_width + 1u]{};
    uint32_t rank_pass_nnz[team_max_width][kMaxStripedPasses]{};
    uint32_t rank_pass_off[team_max_width][kMaxStripedPasses]{};
    bool rank_overflow[team_max_width]{};
    uint32_t *h_p1 = nullptr;
    gf2_pass2_row *h_p2 = nullptr;
    gf2_pass4_row *h_p4 = nullptr;
    uint16_t *h_idx = nullptr;
};

void striped_precount_worker(void *p, unsigned rank, unsigned /*width*/) {
    auto &ctx = *static_cast<striped_build_ctx *>(p);
    const uint32_t rlo = ctx.row_split[rank];
    const uint32_t rhi = ctx.row_split[rank + 1u];
    const uint32_t np = ctx.pass_cnt;
    const uint32_t pw = ctx.pass_width;
    const uint32_t ns = np * pw;
    uint32_t cnt[kMaxStripedStrips];
    bool ovf = false;

    for (uint32_t pp = 0u; pp < np; ++pp) ctx.rank_pass_nnz[rank][pp] = 0u;
    for (uint32_t r = rlo; r < rhi; ++r) {
        for (uint32_t s = 0u; s < ns; ++s) cnt[s] = 0u;
        for (uint32_t k = ctx.ptr[r]; k < ctx.ptr[r + 1u]; ++k) ++cnt[ctx.idx[k] >> 16u];
        if (pw == 1u) {
            for (uint32_t pp = 0u; pp < np; ++pp) ctx.rank_pass_nnz[rank][pp] += cnt[pp];
        } else if (pw == 2u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                const uint32_t c0 = cnt[2u * pp];
                const uint32_t c1 = cnt[2u * pp + 1u];
                if (c0 > 65535u || c1 > 65535u) ovf = true;
                ctx.rank_pass_nnz[rank][pp] += c0 + c1;
            }
        } else {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                const uint32_t tot = cnt[4u * pp] + cnt[4u * pp + 1u] + cnt[4u * pp + 2u] + cnt[4u * pp + 3u];
                if (tot > 65535u) ovf = true;
                ctx.rank_pass_nnz[rank][pp] += tot;
            }
        }
    }
    ctx.rank_overflow[rank] = ovf;
}

void striped_count_worker(void *p, unsigned rank, unsigned /*width*/) {
    auto &ctx = *static_cast<striped_build_ctx *>(p);
    const uint32_t rlo = ctx.row_split[rank];
    const uint32_t rhi = ctx.row_split[rank + 1u];
    const uint32_t np = ctx.pass_cnt;
    const uint32_t pw = ctx.pass_width;
    const uint32_t s_lo = ctx.pass_beg * pw;
    const uint32_t ns = np * pw;
    const size_t p1_stride = size_t(ctx.num_rows) + 1u;
    uint32_t cnt[kMaxStripedStrips];
    bool ovf = false;

    for (uint32_t pp = 0u; pp < np; ++pp) ctx.rank_pass_nnz[rank][pp] = 0u;
    for (uint32_t r = rlo; r < rhi; ++r) {
        for (uint32_t s = 0u; s < ns; ++s) cnt[s] = 0u;
        for (uint32_t k = ctx.ptr[r]; k < ctx.ptr[r + 1u]; ++k) {
            const uint32_t s = ctx.idx[k] >> 16u;
            if (s >= s_lo && s < s_lo + ns) ++cnt[s - s_lo];
        }
        if (pw == 1u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                const uint32_t c0 = cnt[pp];
                ctx.h_p1[size_t(pp) * p1_stride + r] = c0;  // temporarily store row degree
                ctx.rank_pass_nnz[rank][pp] += c0;
            }
        } else if (pw == 2u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                const uint32_t c0 = cnt[2u * pp];
                const uint32_t c1 = cnt[2u * pp + 1u];
                if (c0 > 65535u || c1 > 65535u) ovf = true;
                ctx.h_p2[size_t(pp) * ctx.num_rows + r] = {0u, uint16_t(c0), uint16_t(c1)};
                ctx.rank_pass_nnz[rank][pp] += c0 + c1;
            }
        } else {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                const uint32_t c0 = cnt[4u * pp];
                const uint32_t c1 = cnt[4u * pp + 1u];
                const uint32_t c2 = cnt[4u * pp + 2u];
                const uint32_t c3 = cnt[4u * pp + 3u];
                const uint32_t tot = c0 + c1 + c2 + c3;
                if (tot > 65535u) ovf = true;
                ctx.h_p4[size_t(pp) * ctx.num_rows + r] = {0u,
                                                           uint16_t(c0),
                                                           uint16_t(c0 + c1),
                                                           uint16_t(c0 + c1 + c2),
                                                           uint16_t(tot),
                                                           0u};
                ctx.rank_pass_nnz[rank][pp] += tot;
            }
        }
    }
    ctx.rank_overflow[rank] = ovf;
}

void striped_scatter_worker(void *p, unsigned rank, unsigned /*width*/) {
    auto &ctx = *static_cast<striped_build_ctx *>(p);
    const uint32_t rlo = ctx.row_split[rank];
    const uint32_t rhi = ctx.row_split[rank + 1u];
    const uint32_t np = ctx.pass_cnt;
    const uint32_t pw = ctx.pass_width;
    const uint32_t s_lo = ctx.pass_beg * pw;
    const uint32_t ns = np * pw;
    const uint32_t base_off = ctx.base_idx_off;
    const size_t p1_stride = size_t(ctx.num_rows) + 1u;
    uint32_t cur[kMaxStripedPasses];
    uint32_t sc[kMaxStripedStrips];
    for (uint32_t pp = 0u; pp < np; ++pp) cur[pp] = ctx.rank_pass_off[rank][pp];

    for (uint32_t r = rlo; r < rhi; ++r) {
        if (pw == 1u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                uint32_t &slot = ctx.h_p1[size_t(pp) * p1_stride + r];
                const uint32_t deg = slot;
                slot = base_off + cur[pp];
                sc[pp] = cur[pp];
                cur[pp] += deg;
            }
        } else if (pw == 2u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                gf2_pass2_row &hdr = ctx.h_p2[size_t(pp) * ctx.num_rows + r];
                hdr.start = base_off + cur[pp];
                sc[2u * pp] = cur[pp];
                sc[2u * pp + 1u] = cur[pp] + hdr.len0;
                cur[pp] += uint32_t(hdr.len0) + uint32_t(hdr.len1);
            }
        } else {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                gf2_pass4_row &hdr = ctx.h_p4[size_t(pp) * ctx.num_rows + r];
                hdr.start = base_off + cur[pp];
                sc[4u * pp] = cur[pp];
                sc[4u * pp + 1u] = cur[pp] + hdr.e0;
                sc[4u * pp + 2u] = cur[pp] + hdr.e1;
                sc[4u * pp + 3u] = cur[pp] + hdr.e2;
                cur[pp] += hdr.tot;
            }
        }
        for (uint32_t k = ctx.ptr[r]; k < ctx.ptr[r + 1u]; ++k) {
            const uint32_t c = ctx.idx[k];
            const uint32_t s = c >> 16u;
            if (s >= s_lo && s < s_lo + ns) {
                ctx.h_idx[sc[s - s_lo]++] = uint16_t(c & 65535u);
            }
        }
    }
    if (pw == 1u && rhi == ctx.num_rows) {
        for (uint32_t pp = 0u; pp < np; ++pp) ctx.h_p1[size_t(pp) * p1_stride + ctx.num_rows] = base_off + cur[pp];
    }
}

// Build and upload 16-bit striped CSR or CSC to GPU. Returns `built=false` if overflow/unsupported (caller falls back).
// Automatically chunks pass uploads to <= 128 MiB pinned host RAM so WSL2/Linux pinned caps never block RSA-150+!
status build_and_upload_striped(const uint32_t *ptr, const uint32_t *idx, uint32_t num_rows, uint32_t dim_in,
                                size_t nnz, uint32_t pass_width, uint32_t subwarp_w, const team_view &tv,
                                gpu::stream_t stream, gf2_gpu_striped_dev &out_dev, uint32_t *&d_p1,
                                gf2_pass2_row *&d_p2, gf2_pass4_row *&d_p4, uint16_t *&d_idx, bool &built) noexcept {
    built = false;
    out_dev = {};
    if (num_rows == 0u || nnz == 0u || (pass_width != 1u && pass_width != 2u && pass_width != 4u)) return ok_status();
    const uint32_t num_strips = (dim_in + 65535u) / 65536u;
    const uint32_t num_passes = (num_strips + pass_width - 1u) / pass_width;
    if (num_passes == 0u || num_passes > kMaxStripedPasses || num_passes * pass_width > kMaxStripedStrips) {
        return ok_status();
    }

    const size_t p1_stride = size_t(num_rows) + 1u;
    const size_t hdr_per_pass_bytes =
        (pass_width == 1u) ? (p1_stride * sizeof(uint32_t))
                           : ((pass_width == 2u) ? (size_t(num_rows) * sizeof(gf2_pass2_row))
                                                 : (size_t(num_rows) * sizeof(gf2_pass4_row)));
    const size_t total_hdr_bytes = size_t(num_passes) * hdr_per_pass_bytes;
    const size_t total_idx_bytes = nnz * sizeof(uint16_t);
    constexpr size_t kPinnedBudget = 128ull << 20;

    const unsigned W = (nnz >= 131072u && tv.t && tv.width > 1u) ? tv.width : 1u;
    striped_build_ctx ctx{};
    ctx.ptr = ptr;
    ctx.idx = idx;
    ctx.num_rows = num_rows;
    ctx.pass_width = pass_width;
    for (unsigned k = 0u; k <= W; ++k) ctx.row_split[k] = uint32_t((uint64_t(num_rows) * k) / W);

    // Determine exact pass NNZs & overflow check before pinning if chunking is needed
    uint32_t pass_nnz[kMaxStripedPasses]{};
    uint32_t pass_off[kMaxStripedPasses + 1u]{};
    const bool use_chunked = (total_hdr_bytes + total_idx_bytes > kPinnedBudget) && (num_passes > 1u);
    if (use_chunked) {
        ctx.pass_beg = 0u;
        ctx.pass_cnt = num_passes;
        if (W > 1u)
            team_run(tv, striped_precount_worker, &ctx);
        else
            striped_precount_worker(&ctx, 0u, 1u);
        for (unsigned k = 0u; k < W; ++k) {
            if (ctx.rank_overflow[k]) return ok_status();
        }
        uint32_t acc = 0u;
        for (uint32_t pp = 0u; pp < num_passes; ++pp) {
            pass_off[pp] = acc;
            uint32_t pn = 0u;
            for (unsigned k = 0u; k < W; ++k) pn += ctx.rank_pass_nnz[k][pp];
            pass_nnz[pp] = pn;
            acc += pn;
        }
        pass_off[num_passes] = acc;
    }

    // Plan pass chunks [chunk_beg[c], chunk_end[c]) fitting cleanly within kPinnedBudget
    uint32_t chunk_beg[kMaxStripedPasses]{};
    uint32_t chunk_end[kMaxStripedPasses]{};
    uint32_t n_chunks = 0u;
    size_t max_chunk_hdr_bytes = 0u;
    size_t max_chunk_idx_bytes = 0u;
    if (!use_chunked) {
        chunk_beg[0] = 0u;
        chunk_end[0] = num_passes;
        n_chunks = 1u;
        max_chunk_hdr_bytes = total_hdr_bytes;
        max_chunk_idx_bytes = total_idx_bytes;
    } else {
        uint32_t pb = 0u;
        while (pb < num_passes) {
            uint32_t pe = pb + 1u;
            size_t ch_hdr = hdr_per_pass_bytes;
            size_t ch_idx = size_t(pass_nnz[pb]) * sizeof(uint16_t);
            while (pe < num_passes) {
                const size_t nh = ch_hdr + hdr_per_pass_bytes;
                const size_t ni = ch_idx + size_t(pass_nnz[pe]) * sizeof(uint16_t);
                if (nh + ni > kPinnedBudget) break;
                ch_hdr = nh;
                ch_idx = ni;
                ++pe;
            }
            chunk_beg[n_chunks] = pb;
            chunk_end[n_chunks] = pe;
            ++n_chunks;
            if (ch_hdr > max_chunk_hdr_bytes) max_chunk_hdr_bytes = ch_hdr;
            if (ch_idx > max_chunk_idx_bytes) max_chunk_idx_bytes = ch_idx;
            pb = pe;
        }
    }

    uint32_t *h_p1 = nullptr;
    gf2_pass2_row *h_p2 = nullptr;
    gf2_pass4_row *h_p4 = nullptr;
    uint16_t *h_idx = nullptr;

    auto free_host = [&]() noexcept {
        gpu::free_host_pinned(h_p1);
        gpu::free_host_pinned(h_p2);
        gpu::free_host_pinned(h_p4);
        gpu::free_host_pinned(h_idx);
    };

    status st = ok_status();
    if (pass_width == 1u) {
        st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_p1), max_chunk_hdr_bytes);
    } else if (pass_width == 2u) {
        st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_p2), max_chunk_hdr_bytes);
    } else {
        st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_p4), max_chunk_hdr_bytes);
    }
    const size_t h_idx_alloc = max_chunk_idx_bytes > 0u ? max_chunk_idx_bytes : 64u;
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_idx), h_idx_alloc);
    if (!st.ok()) {
        free_host();
        return st;
    }

    // Allocate device destination arrays once
    if (pass_width == 1u) {
        st = gpu::alloc_device(reinterpret_cast<void **>(&d_p1), total_hdr_bytes);
    } else if (pass_width == 2u) {
        st = gpu::alloc_device(reinterpret_cast<void **>(&d_p2), total_hdr_bytes);
    } else {
        st = gpu::alloc_device(reinterpret_cast<void **>(&d_p4), total_hdr_bytes);
    }
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_idx), total_idx_bytes);
    if (!st.ok()) {
        free_host();
        return st;
    }

    ctx.h_p1 = h_p1;
    ctx.h_p2 = h_p2;
    ctx.h_p4 = h_p4;
    ctx.h_idx = h_idx;

    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t pb = chunk_beg[ci];
        const uint32_t pe = chunk_end[ci];
        const uint32_t pc = pe - pb;
        ctx.pass_beg = pb;
        ctx.pass_cnt = pc;
        ctx.base_idx_off = use_chunked ? pass_off[pb] : 0u;

        if (W > 1u)
            team_run(tv, striped_count_worker, &ctx);
        else
            striped_count_worker(&ctx, 0u, 1u);

        for (unsigned k = 0u; k < W; ++k) {
            if (ctx.rank_overflow[k]) {
                free_host();
                gpu::free_device(d_p1); d_p1 = nullptr;
                gpu::free_device(d_p2); d_p2 = nullptr;
                gpu::free_device(d_p4); d_p4 = nullptr;
                gpu::free_device(d_idx); d_idx = nullptr;
                return ok_status();
            }
        }

        uint32_t running = 0u;
        for (uint32_t pp = 0u; pp < pc; ++pp) {
            for (unsigned k = 0u; k < W; ++k) {
                ctx.rank_pass_off[k][pp] = running;
                running += ctx.rank_pass_nnz[k][pp];
            }
        }

        if (W > 1u)
            team_run(tv, striped_scatter_worker, &ctx);
        else
            striped_scatter_worker(&ctx, 0u, 1u);

        const size_t ch_hdr_bytes = size_t(pc) * hdr_per_pass_bytes;
        const size_t ch_idx_bytes = size_t(running) * sizeof(uint16_t);
        if (pass_width == 1u) {
            st = gpu::memcpy_h2d(d_p1 + size_t(pb) * p1_stride, h_p1, ch_hdr_bytes, stream);
        } else if (pass_width == 2u) {
            st = gpu::memcpy_h2d(d_p2 + size_t(pb) * size_t(num_rows), h_p2, ch_hdr_bytes, stream);
        } else {
            st = gpu::memcpy_h2d(d_p4 + size_t(pb) * size_t(num_rows), h_p4, ch_hdr_bytes, stream);
        }
        if (st.ok() && ch_idx_bytes > 0u) {
            st = gpu::memcpy_h2d(d_idx + ctx.base_idx_off, h_idx, ch_idx_bytes, stream);
        }
        if (st.ok()) st = gpu::stream_sync(stream);
        if (!st.ok()) {
            free_host();
            return st;
        }
    }
    free_host();

    out_dev.num_rows = num_rows;
    out_dev.num_passes = num_passes;
    out_dev.pass_width = pass_width;
    out_dev.subwarp_w = (pass_width == 1u && subwarp_w == 2u) ? 2u : ((subwarp_w == 4u) ? 4u : 8u);
    out_dev.d_p1 = d_p1;
    out_dev.d_p2 = d_p2;
    out_dev.d_p4 = d_p4;
    out_dev.d_idx = d_idx;
    built = true;
    return ok_status();
}

// Execute 256-bit GPU Block Lanczos solve given an already uploaded device matrix `mdev`.
status run_bl256_gpu(const gf2_matrix &M, const gf2_gpu_mat_dev &mdev, const gf2_gpu_ops &ops, const exec &e,
                     gpu::stream_t stream, gpu::event_t ev_sync, gpu::event_t ev_t[6], const gf2_gpu_params &gp,
                     uint64_t seed, uint64_t *deps, gf2_solve_result &out, gf2_gpu_stats *gstats,
                     std::chrono::steady_clock::time_point t_up0,
                     std::chrono::steady_clock::time_point t_total0) noexcept {
    const uint32_t n = M.ncols;
    const uint32_t r = M.nrows;
    const uint32_t dr = M.dense_rows;
    const uint32_t sr = M.sparse_rows;
    const uint32_t kChunkCap = 32768u;  // 32K * 32B = 1 MB pinned staging chunk
    const size_t vec_bytes = size_t(n) * sizeof(gf2_b256);

    gf2_b256 *d_Y = nullptr;
    gf2_b256 *d_V0 = nullptr;
    gf2_b256 *d_v0 = nullptr;
    gf2_b256 *d_v1 = nullptr;
    gf2_b256 *d_v2 = nullptr;
    gf2_b256 *d_vnext = nullptr;
    gf2_b256 *d_X = nullptr;
    gf2_b256 *d_tmp_sparse = nullptr;
    gf2_b256 *d_y_dense = nullptr;
    gf2_b256 *d_gram = nullptr;  // [768]: T1[256], T2[256], vt_v0[256]
    gf2_gpu_bl256_params *d_params = nullptr;

    gf2_b256 *h_gram = nullptr;
    gf2_gpu_bl256_params *h_params = nullptr;
    gf2_b256 *h_chunk = nullptr;

    auto cleanup = [&]() noexcept {
        gpu::free_device(d_Y);
        gpu::free_device(d_V0);
        gpu::free_device(d_v0);
        gpu::free_device(d_v1);
        gpu::free_device(d_v2);
        gpu::free_device(d_vnext);
        gpu::free_device(d_X);
        gpu::free_device(d_tmp_sparse);
        gpu::free_device(d_y_dense);
        gpu::free_device(d_gram);
        gpu::free_device(d_params);
        gpu::free_host_pinned(h_gram);
        gpu::free_host_pinned(h_params);
        gpu::free_host_pinned(h_chunk);
    };

    status st = gpu::alloc_device(reinterpret_cast<void **>(&d_Y), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_V0), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v0), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v1), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v2), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_vnext), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_X), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_tmp_sparse), size_t(sr ? sr : 1u) * sizeof(gf2_b256));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_y_dense), 64u * sizeof(gf2_b256));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_gram), 768u * sizeof(gf2_b256));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_params), sizeof(gf2_gpu_bl256_params));

    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_gram), 768u * sizeof(gf2_b256));
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_params), sizeof(gf2_gpu_bl256_params));
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_chunk), size_t(kChunkCap) * sizeof(gf2_b256));
    if (!st.ok()) {
        cleanup();
        return st;
    }

    // Generate deterministic random 256-bit initial block Y and stream to d_Y in 1 MB chunks
    uint64_t rng = seed ? seed : 0x51a5c0de12345678ull;
    for (uint32_t off = 0u; st.ok() && off < n; off += kChunkCap) {
        const uint32_t cnt = (off + kChunkCap < n) ? kChunkCap : (n - off);
        for (uint32_t i = 0u; i < cnt; ++i) {
            h_chunk[i].w[0] = splitmix64(rng);
            h_chunk[i].w[1] = splitmix64(rng);
            h_chunk[i].w[2] = splitmix64(rng);
            h_chunk[i].w[3] = splitmix64(rng);
        }
        st = gpu::memcpy_h2d(d_Y + off, h_chunk, size_t(cnt) * sizeof(gf2_b256), stream);
        if (st.ok()) st = gpu::stream_sync(stream);
    }

    if (st.ok()) st = gpu::memset_async(d_v1, 0, vec_bytes, stream);
    if (st.ok()) st = gpu::memset_async(d_v2, 0, vec_bytes, stream);
    if (st.ok()) st = gpu::memset_async(d_X, 0, vec_bytes, stream);
    if (st.ok()) st = gpu::memset_async(d_y_dense, 0, 64u * sizeof(gf2_b256), stream);
    if (st.ok()) st = gpu::memset_async(d_gram, 0, 768u * sizeof(gf2_b256), stream);

    // Initial V0 = B * Y = M^T * (M * Y); copy V0 -> v0; clear d_y_dense for iteration 0
    if (st.ok() && dr > 0u) st = ops.dense_m_256(mdev, d_Y, d_y_dense, stream);
    if (st.ok() && sr > 0u) st = ops.spmv_m_256(mdev, d_Y, d_tmp_sparse, stream);
    if (st.ok()) st = ops.spmv_mt_256(mdev, d_tmp_sparse, d_y_dense, d_V0, stream);
    if (st.ok()) {
        st = gpu::memset_async(d_v0, 0, vec_bytes, stream);
        if (st.ok()) st = ops.xor_inplace_256(d_v0, d_V0, n, stream);
    }
    if (st.ok() && dr > 0u) st = gpu::memset_async(d_y_dense, 0, 64u * sizeof(gf2_b256), stream);
    if (st.ok()) st = gpu::stream_sync(stream);
    if (!st.ok()) {
        cleanup();
        return st;
    }
    if (gstats) gstats->upload_ms = elapsed_ms(t_up0);

    // Host 256x256 Montgomery Lanczos scalar state (~90 KB on host stack)
    gf2_b256 winv_store[3][256]{};
    gf2_b256 vt_v0_store[3][256]{};
    gf2_b256 vt_v0_next_store[256]{};
    gf2_b256 vt_a_v_store[2][256]{};
    gf2_b256 vt_a2_v_store[2][256]{};

    gf2_b256 *winv[3] = {winv_store[0], winv_store[1], winv_store[2]};
    gf2_b256 *vt_v0[3] = {vt_v0_store[0], vt_v0_store[1], vt_v0_store[2]};
    gf2_b256 *vt_v0_next = vt_v0_next_store;
    gf2_b256 *vt_a_v[2] = {vt_a_v_store[0], vt_a_v_store[1]};
    gf2_b256 *vt_a2_v[2] = {vt_a2_v_store[0], vt_a2_v_store[1]};

    gf2_b256 *v_buf[3] = {d_v0, d_v1, d_v2};
    gf2_b256 *vnext = d_vnext;

    uint32_t s_idx[2][256]{};
    for (uint32_t i = 0u; i < 256u; ++i) s_idx[1][i] = i;
    uint32_t dim1 = 256u;
    uint32_t dim_solved = 0u;
    gf2_b256 mask1{{~uint64_t(0), ~uint64_t(0), ~uint64_t(0), ~uint64_t(0)}};

    const uint32_t max_iters = gp.max_iters_override ? gp.max_iters_override : ((r / 128u) + 256u);
    uint32_t iter_done = 0u;
    bool timing_has_prev_update = false;

    const auto t_loop0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0u; it < max_iters; ++it) {
        if (gp.enable_timing) (void)gpu::event_record(ev_t[0], stream);
        if (dr > 0u) {
            st = ops.dense_m_256(mdev, v_buf[0], d_y_dense, stream);
            if (!st.ok()) break;
        }
        if (gp.enable_timing) (void)gpu::event_record(ev_t[1], stream);
        if (sr > 0u) {
            st = ops.spmv_m_256(mdev, v_buf[0], d_tmp_sparse, stream);
            if (!st.ok()) break;
        }
        if (gp.enable_timing) (void)gpu::event_record(ev_t[2], stream);
        st = ops.spmv_mt_256(mdev, d_tmp_sparse, d_y_dense, vnext, stream);
        if (!st.ok()) break;
        if (gp.enable_timing) (void)gpu::event_record(ev_t[3], stream);

        st = ops.gram2_sym_256(v_buf[0], vnext, n, mdev.multiprocessors, d_gram, stream);
        if (!st.ok()) break;
        if (it < 4u) {
            st = ops.gram1_256(v_buf[0], d_V0, n, mdev.multiprocessors, d_gram + 512u, stream);
            if (!st.ok()) break;
        }
        if (gp.enable_timing) (void)gpu::event_record(ev_t[4], stream);

        const size_t gram_bytes = (it < 4u ? 768u : 512u) * sizeof(gf2_b256);
        st = gpu::memcpy_d2h(h_gram, d_gram, gram_bytes, stream);
        if (st.ok()) st = gpu::event_record(ev_sync, stream);
        if (st.ok()) st = gpu::event_sync(ev_sync);
        if (!st.ok()) break;

        if (gp.enable_timing && gstats) {
            float ms = 0.0f;
            if (timing_has_prev_update && gpu::event_elapsed_ms(ms, ev_t[5], ev_t[0]).ok()) gstats->update_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[0], ev_t[1]).ok()) gstats->dense_m_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[1], ev_t[2]).ok()) gstats->spmv_m_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[2], ev_t[3]).ok()) gstats->spmv_mt_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[3], ev_t[4]).ok()) gstats->gram_ms += ms;
        }

        // Phase 4 on CPU (~50 us): symmetrize T1/T2, Montgomery 256x256 step, prepare D/E/F/CX
        const auto t_cpu0 = std::chrono::steady_clock::now();
        gf2_b256 *t1 = vt_a_v[0];
        gf2_b256 *t2 = vt_a2_v[0];
        std::memcpy(t1, h_gram, 256u * sizeof(gf2_b256));
        std::memcpy(t2, h_gram + 256u, 256u * sizeof(gf2_b256));
        symmetrize_upper_256(t1);
        symmetrize_upper_256(t2);
        if (it < 4u) std::memcpy(vt_v0[0], h_gram + 512u, 256u * sizeof(gf2_b256));

        uint64_t any = 0ull;
        for (unsigned i = 0u; i < 256u; ++i) any |= t1[i].w[0] | t1[i].w[1] | t1[i].w[2] | t1[i].w[3];
        if (!any) {
            iter_done = it;
            if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);
            break;
        }

        const uint32_t dim0 = find_nonsingular_submatrix_256(t1, s_idx[0], s_idx[1], dim1, winv[0]);
        if (dim0 == 0u) {
            iter_done = it;
            if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);
            break;
        }

        gf2_b256 m0{};
        for (uint32_t i = 0u; i < dim0; ++i) m0 = b256_or(m0, b256_bit(s_idx[0][i]));
        dim_solved += dim0;
        if (dim_solved + 256u < r && !b256_is_full(b256_or(m0, mask1))) {
            iter_done = it;
            if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);
            break;
        }

        gf2_b256 d_mat[256], e_mat[256], f_mat[256], f2[256], cx_mat[256], tmp_t[256];

        // D = I + winv[0] * (T2 * S0 + T1)
        for (unsigned i = 0u; i < 256u; ++i) d_mat[i] = b256_xor(b256_and(t2[i], m0), t1[i]);
        mul_256x256(winv[0], d_mat, d_mat);
        for (unsigned i = 0u; i < 256u; ++i) d_mat[i] = b256_xor(d_mat[i], b256_bit(i));
        std::memcpy(h_params->D, d_mat, sizeof(d_mat));
        transpose_256x256(d_mat, tmp_t);
        mul_256x256(tmp_t, vt_v0[0], vt_v0_next);

        // E = (winv[1] * T1) * S0
        mul_256x256(winv[1], t1, e_mat);
        for (unsigned i = 0u; i < 256u; ++i) e_mat[i] = b256_and(e_mat[i], m0);
        std::memcpy(h_params->E, e_mat, sizeof(e_mat));
        transpose_256x256(e_mat, tmp_t);
        mul_256x256(tmp_t, vt_v0[1], tmp_t);
        for (unsigned i = 0u; i < 256u; ++i) vt_v0_next[i] = b256_xor(vt_v0_next[i], tmp_t[i]);

        // F (only when previous step had rank < 256)
        const bool has_f = !b256_is_full(mask1);
        if (has_f) {
            mul_256x256(vt_a_v[1], winv[1], f_mat);
            for (unsigned i = 0u; i < 256u; ++i) f_mat[i] = b256_xor(f_mat[i], b256_bit(i));
            mul_256x256(winv[2], f_mat, f_mat);
            for (unsigned i = 0u; i < 256u; ++i) {
                f2[i] = b256_and(b256_xor(b256_and(vt_a2_v[1][i], mask1), vt_a_v[1][i]), m0);
            }
            mul_256x256(f_mat, f2, f_mat);
            std::memcpy(h_params->F, f_mat, sizeof(f_mat));
            transpose_256x256(f_mat, tmp_t);
            mul_256x256(tmp_t, vt_v0[2], tmp_t);
            for (unsigned i = 0u; i < 256u; ++i) vt_v0_next[i] = b256_xor(vt_v0_next[i], tmp_t[i]);
        }

        // CX = winv[0] * vt_v0[0]
        mul_256x256(winv[0], vt_v0[0], cx_mat);
        std::memcpy(h_params->CX, cx_mat, sizeof(cx_mat));
        h_params->m0 = m0;
        h_params->has_f = has_f ? 1u : 0u;

        dim1 = dim0;
        iter_done = it + 1u;
        if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);

        // Phase 5 on GPU: H2D 24.6 KB (or 32.8 KB) params + update vnext/X + zero y_dense & gram for next iter
        const size_t xfer_bytes = has_f ? sizeof(gf2_gpu_bl256_params) : offsetof(gf2_gpu_bl256_params, F);
        st = gpu::memcpy_h2d(d_params, h_params, xfer_bytes, stream);
        if (st.ok() && gp.enable_timing) (void)gpu::event_record(ev_t[5], stream);
        if (st.ok()) {
            st = ops.update_256(v_buf[0], v_buf[1], v_buf[2], vnext, d_X, d_params, n, has_f,
                                dr > 0u ? d_y_dense : nullptr, d_gram, stream);
        }
        if (!st.ok()) break;
        timing_has_prev_update = true;

        gf2_b256 *tv = v_buf[2];
        v_buf[2] = v_buf[1];
        v_buf[1] = v_buf[0];
        v_buf[0] = vnext;
        vnext = tv;

        gf2_b256 *tw = winv[2];
        winv[2] = winv[1];
        winv[1] = winv[0];
        winv[0] = tw;

        gf2_b256 *tv0 = vt_v0[2];
        vt_v0[2] = vt_v0[1];
        vt_v0[1] = vt_v0[0];
        vt_v0[0] = vt_v0_next;
        vt_v0_next = tv0;

        gf2_b256 *ta = vt_a_v[1];
        vt_a_v[1] = vt_a_v[0];
        vt_a_v[0] = ta;

        gf2_b256 *ta2 = vt_a2_v[1];
        vt_a2_v[1] = vt_a2_v[0];
        vt_a2_v[0] = ta2;

        std::memcpy(s_idx[1], s_idx[0], sizeof(s_idx[0]));
        mask1 = m0;
    }

    if (st.ok()) st = gpu::stream_sync(stream);
    if (gstats) gstats->loop_wall_ms = elapsed_ms(t_loop0);

    if (!st.ok()) {
        cleanup();
        return st;
    }

    if (gp.max_iters_override > 0u) {
        out.num_deps = 0u;
        out.iterations = iter_done;
        out.used_lanczos = true;
        if (gstats) gstats->total_ms = elapsed_ms(t_total0);
        cleanup();
        return ok_status();
    }

    // Final streaming kernel extraction inside fixed 256-row buffer (zero extra host RAM vs b128):
    // First ingest all 256 cols of X ^= Y; only compute & stream V if fewer than 64 independent deps found.
    const auto t_ext0 = std::chrono::steady_clock::now();
    {
        frame_scope sc(e.stack);
        const size_t cwords = (size_t(n) + 63u) / 64u;
        const size_t rwords = (size_t(r) + 63u) / 64u;
        uint64_t *mat = e.stack.take<uint64_t>(256u * cwords);
        uint64_t *amat = e.stack.take<uint64_t>(256u * rwords);

        kernel_extractor_256 ext{};
        ext.init(r, n, mat, amat, cwords, rwords);

        auto compute_mv = [&](const gf2_b256 *d_vec) -> status {
            status s = ok_status();
            if (dr > 0u) {
                s = gpu::memset_async(d_y_dense, 0, 64u * sizeof(gf2_b256), stream);
                if (s.ok()) s = ops.dense_m_256(mdev, d_vec, d_y_dense, stream);
            }
            if (s.ok() && sr > 0u) s = ops.spmv_m_256(mdev, d_vec, d_tmp_sparse, stream);
            return s;
        };

        auto load_and_ingest_slice = [&](const gf2_b256 *d_vec, uint32_t col_beg, uint32_t count) -> status {
            uint64_t *const *mp = ext.mptr + ext.rank;
            uint64_t *const *ap = ext.aptr + ext.rank;
            for (uint32_t i = 0u; i < count; ++i) {
                std::memset(mp[i], 0, cwords * sizeof(uint64_t));
                std::memset(ap[i], 0, rwords * sizeof(uint64_t));
            }
            status s = d2h_transpose_vec256_slice(d_vec, n, 0u, col_beg, count, h_chunk, kChunkCap, mp, stream);
            if (s.ok() && dr > 0u) {
                s = d2h_transpose_vec256_slice(d_y_dense, dr, 0u, col_beg, count, h_chunk, kChunkCap, ap, stream);
            }
            if (s.ok() && sr > 0u) {
                s = d2h_transpose_vec256_slice(d_tmp_sparse, sr, dr, col_beg, count, h_chunk, kChunkCap, ap, stream);
            }
            if (s.ok()) ext.ingest_batch(count);
            return s;
        };

        // Pass 1: X ^= Y (all 256 columns)
        st = ops.xor_inplace_256(d_X, d_Y, n, stream);
        if (st.ok()) st = compute_mv(d_X);
        if (st.ok()) st = load_and_ingest_slice(d_X, 0u, 256u);

        // Pass 2 (only if < 64 deps found from X): stream V = v_buf[0]
        if (st.ok() && ext.nb < 64u) {
            st = compute_mv(v_buf[0]);
            uint32_t v_col = 0u;
            while (st.ok() && v_col < 256u && ext.nb < 64u) {
                if (ext.free_slots() == 0u) ext.rank = 0u;  // preserve found basis in [256-nb..256)
                const uint32_t avail = ext.free_slots();
                const uint32_t rem = 256u - v_col;
                const uint32_t take = (avail < rem) ? avail : rem;
                st = load_and_ingest_slice(v_buf[0], v_col, take);
                v_col += take;
            }
        }

        if (st.ok()) {
            out.num_deps = ext.scatter_deps(deps);
            out.iterations = iter_done;
            out.used_lanczos = true;
        }
    }
    if (gstats) {
        gstats->extract_ms = elapsed_ms(t_ext0);
        gstats->total_ms = elapsed_ms(t_total0);
    }

    cleanup();
    return st;
}

}  // namespace

size_t gf2_lanczos_gpu_host_bytes(uint32_t nrows, uint32_t ncols) noexcept {
    if (ncols <= 1024u) return gf2_lanczos_bytes(nrows, ncols);
    const size_t cwords = (size_t(ncols) + 63u) / 64u;
    const size_t rwords = (size_t(nrows) + 63u) / 64u;
    // 256 streaming candidate rows (mat + amat) + alignment headroom (always <= CPU gf2_lanczos_bytes)
    return 256u * (cwords + rwords) * sizeof(uint64_t) + 65536u;
}

status gf2_block_lanczos_gpu(const gf2_matrix &M, const exec &e, uint64_t *deps, gf2_solve_result &out,
                             const gf2_gpu_params &gp, uint64_t seed, gf2_gpu_stats *gstats) noexcept {
    out = {};
    if (gstats) *gstats = {};
    if (M.ncols == 0u || M.ncols <= M.nrows) return status{code::unsupported, subject::domain};

    const auto t_total0 = std::chrono::steady_clock::now();

    // Small matrices: delegate directly to CPU exact dense Gauss / CPU Block Lanczos
    if (M.ncols <= 1024u && gp.max_iters_override == 0u) {
        status s = gf2_block_lanczos(M, e, deps, out, seed);
        if (gstats) {
            gstats->used_gpu = false;
            gstats->total_ms = elapsed_ms(t_total0);
        }
        return s;
    }

    const size_t need = gf2_lanczos_gpu_host_bytes(M.nrows, M.ncols);
    if (e.stack.room() < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room()};

    status st = gpu::set_device(gp.device_id);
    if (!st.ok()) return st;
    gpu::device_info info{};
    st = gpu::query_device(gp.device_id, info);
    if (!st.ok()) return st;

    gf2_gpu_ops ops = gf2_gpu_default_ops(info);
    if (gp.arch_module_path && gp.arch_module_path[0]) {
        st = gf2_gpu_bind_arch_module(ops, gp.arch_module_path);
        if (!st.ok()) return st;
    }

    const uint32_t n = M.ncols;
    const uint32_t r = M.nrows;
    const uint32_t dr = M.dense_rows;
    const uint32_t sr = M.sparse_rows;
    const size_t nnz = M.sparse_nnz;

    // Choose block width (256-bit for large matrices >= 32K cols, 128-bit for smaller matrices unless forced),
    // SpMV layout mode, subwarp width, & cache streaming policy automatically.
    const bool use_b256 = (gp.block_bits == 256u) || (gp.block_bits != 128u && n >= 32768u);
    const double avg_w = sr ? (double(nnz) / double(sr)) : 0.0;
    gf2_spmv_mode mode = gp.spmv_mode;
    if (mode == gf2_spmv_mode::auto_select) {
        if (n < 16384u) {
            mode = gf2_spmv_mode::flat32;
        } else if (info.l2_cache_bytes >= (48u << 20) && n > (use_b256 ? 524288u : 262144u)) {
            mode = gf2_spmv_mode::strip256k;  // 4 MB (b128) or 8 MB (b256) v_base fits easily in >=48 MB L2 (RTX 4090)
        } else {
            mode = gf2_spmv_mode::strip128k;  // 2 MB (b128) or 4 MB (b256) v_base optimal on 32 MB MALL (gfx1151)
        }
    }
    uint32_t pass_w = 0u;
    if (mode == gf2_spmv_mode::strip64k) pass_w = 1u;
    else if (mode == gf2_spmv_mode::strip128k) pass_w = 2u;
    else if (mode == gf2_spmv_mode::strip256k) pass_w = 4u;

    bool stream_idx = false;
    if (gp.stream_indices == 0) {
        stream_idx = false;
    } else if (gp.stream_indices > 0) {
        stream_idx = true;
    } else {
        const uint64_t working = uint64_t(nnz) * 8ull + uint64_t(n + sr) * (use_b256 ? 32ull : 16ull);
        const uint64_t l2 = info.l2_cache_bytes ? uint64_t(info.l2_cache_bytes) : (32ull << 20);
        stream_idx = (info.backend == gpu::backend_kind::cuda) && (working > (l2 * 7ull) / 8ull);
    }

    uint32_t flat_subw = gp.subwarp_width;
    if (flat_subw != 8u && flat_subw != 16u) flat_subw = 8u;

    uint32_t striped_subw_m = gp.subwarp_width;
    uint32_t striped_subw_mt = gp.subwarp_width;
    if (pass_w >= 1u) {
        const uint32_t np_m = ((n + 65535u) / 65536u + pass_w - 1u) / pass_w;
        const uint32_t np_mt = ((sr + 65535u) / 65536u + pass_w - 1u) / pass_w;
        const double pw_m = avg_w / double(np_m ? np_m : 1u);
        const double pw_mt = avg_w / double(np_mt ? np_mt : 1u);
        auto pick_sub = [&](uint32_t req, double w_per_pass) -> uint32_t {
            if (pass_w == 1u && req == 2u) return 2u;
            if (req == 4u || req == 8u) return req;
            if (pass_w == 1u && w_per_pass < 8.0) return 2u;
            if (pass_w == 4u && w_per_pass >= 10.0) return 8u;  // s256k on >=48 MB L2 (sm_89): sub=8 beats sub=4
            if (use_b256 && pass_w == 2u && info.l2_cache_bytes >= (48u << 20) && w_per_pass >= 10.0) return 8u;
            return 4u;  // empirically optimal on s128k for b128 and 32 MB MALL (gfx1151)
        };
        striped_subw_m = pick_sub(striped_subw_m, pw_m);
        striped_subw_mt = pick_sub(striped_subw_mt, pw_mt);
    }

    // GPU resource handles (cleaned up uniformly on exit)
    gpu::stream_t stream = nullptr;
    gpu::event_t ev_sync = nullptr;
    gpu::event_t ev_t[6]{};  // optional timing events

    uint64_t *d_dense_cols = nullptr;
    uint32_t *d_row_ptr = nullptr;
    uint32_t *d_row_cols = nullptr;
    uint32_t *d_col_ptr = nullptr;
    uint32_t *d_col_rows = nullptr;
    gf2_heavy_chunk *d_heavy_chunks = nullptr;
    uint16_t *d_heavy_cols16 = nullptr;
    uint32_t *d_csr_p1 = nullptr;
    gf2_pass2_row *d_csr_p2 = nullptr;
    gf2_pass4_row *d_csr_p4 = nullptr;
    uint16_t *d_csr_idx = nullptr;
    uint32_t *d_csc_p1 = nullptr;
    gf2_pass2_row *d_csc_p2 = nullptr;
    gf2_pass4_row *d_csc_p4 = nullptr;
    uint16_t *d_csc_idx = nullptr;

    gf2_b128 *d_Y = nullptr;
    gf2_b128 *d_V0 = nullptr;
    gf2_b128 *d_v0 = nullptr;
    gf2_b128 *d_v1 = nullptr;
    gf2_b128 *d_v2 = nullptr;
    gf2_b128 *d_vnext = nullptr;
    gf2_b128 *d_X = nullptr;
    gf2_b128 *d_tmp_sparse = nullptr;
    gf2_b128 *d_y_dense = nullptr;
    gf2_b128 *d_gram = nullptr;  // [384]: T1[128], T2[128], vt_v0[128]
    gf2_gpu_bl_params *d_params = nullptr;

    gf2_b128 *h_gram = nullptr;            // pinned [384]
    gf2_gpu_bl_params *h_params = nullptr; // pinned [1]
    gf2_b128 *h_chunk = nullptr;           // pinned [65536] for Y upload + X/V/MX/MV chunked D2H

    auto cleanup = [&]() noexcept {
        if (ev_sync) gpu::event_destroy(ev_sync);
        for (int i = 0; i < 6; ++i) {
            if (ev_t[i]) gpu::event_destroy(ev_t[i]);
        }
        if (stream) gpu::stream_destroy(stream);
        gpu::free_device(d_dense_cols);
        gpu::free_device(d_row_ptr);
        gpu::free_device(d_row_cols);
        gpu::free_device(d_col_ptr);
        gpu::free_device(d_col_rows);
        gpu::free_device(d_heavy_chunks);
        gpu::free_device(d_heavy_cols16);
        gpu::free_device(d_csr_p1);
        gpu::free_device(d_csr_p2);
        gpu::free_device(d_csr_p4);
        gpu::free_device(d_csr_idx);
        gpu::free_device(d_csc_p1);
        gpu::free_device(d_csc_p2);
        gpu::free_device(d_csc_p4);
        gpu::free_device(d_csc_idx);
        gpu::free_device(d_Y);
        gpu::free_device(d_V0);
        gpu::free_device(d_v0);
        gpu::free_device(d_v1);
        gpu::free_device(d_v2);
        gpu::free_device(d_vnext);
        gpu::free_device(d_X);
        gpu::free_device(d_tmp_sparse);
        gpu::free_device(d_y_dense);
        gpu::free_device(d_gram);
        gpu::free_device(d_params);
        gpu::free_host_pinned(h_gram);
        gpu::free_host_pinned(h_params);
        gpu::free_host_pinned(h_chunk);
        gf2_gpu_release_ops(ops);
    };

    const uint32_t kChunkCap = 65536u;
    const auto t_up0 = std::chrono::steady_clock::now();

    st = gpu::stream_create(stream);
    if (st.ok()) st = gpu::event_create_fast(ev_sync);
    if (st.ok() && gp.enable_timing) {
        for (int i = 0; st.ok() && i < 6; ++i) st = gpu::event_create(ev_t[i]);
    }
    if (st.ok() && dr > 0u) st = gpu::alloc_device(reinterpret_cast<void **>(&d_dense_cols), size_t(n) * sizeof(uint64_t));

    // Split heavy sparse prefix rows (deg > 2048, sorted descending by filter.cpp) into 16-bit strip-sorted
    // chunks grouped ascending by 64K strip. Rows <= 2048 enter zero-atomic 16-bit striped CSR (`csr_s`),
    // while monster small-prime rows (>2048 nnz) run at 2B/idx with L2/MALL-resident v_base strips!
    constexpr uint32_t kHeavyRowThresh = 2048u;
    constexpr uint32_t kHeavyChunkNnz = 2048u;
    constexpr uint32_t kMaxHeavyStrips = 256u;
    const uint32_t num_strips = (n + 65535u) / 65536u;
    uint32_t heavy_rows = 0u;
    uint32_t heavy_multi_rows = 0u;
    uint32_t heavy_num_chunks = 0u;
    size_t heavy_nnz = 0u;
    if (num_strips <= kMaxHeavyStrips) {
        while (heavy_rows < sr && (M.row_ptr[heavy_rows + 1u] - M.row_ptr[heavy_rows]) > kHeavyRowThresh) {
            ++heavy_rows;
        }
    }
    if (heavy_rows > 0u) {
        heavy_nnz = M.row_ptr[heavy_rows];
        uint32_t strip_nnz[kMaxHeavyStrips]{};
        uint32_t strip_chunks[kMaxHeavyStrips]{};
        uint32_t scnt[kMaxHeavyStrips];
        for (uint32_t hr = 0u; hr < heavy_rows; ++hr) {
            for (uint32_t s = 0u; s < num_strips; ++s) scnt[s] = 0u;
            for (uint32_t k = M.row_ptr[hr]; k < M.row_ptr[hr + 1u]; ++k) ++scnt[M.row_cols[k] >> 16u];
            uint32_t row_chunks = 0u;
            for (uint32_t s = 0u; s < num_strips; ++s) {
                if (scnt[s] > 0u) {
                    const uint32_t nc_s = (scnt[s] + kHeavyChunkNnz - 1u) / kHeavyChunkNnz;
                    strip_nnz[s] += scnt[s];
                    strip_chunks[s] += nc_s;
                    row_chunks += nc_s;
                }
            }
            heavy_num_chunks += row_chunks;
            if (row_chunks > 1u) heavy_multi_rows = hr + 1u;
        }

        uint32_t cur_nnz[kMaxHeavyStrips];
        uint32_t cur_chk[kMaxHeavyStrips];
        uint32_t acc_nnz = 0u, acc_chk = 0u;
        for (uint32_t s = 0u; s < num_strips; ++s) {
            cur_nnz[s] = acc_nnz;
            cur_chk[s] = acc_chk;
            acc_nnz += strip_nnz[s];
            acc_chk += strip_chunks[s];
        }

        // Upload heavy chunks & cols16 in strip-windowed pinned batches (<= 128 MiB pinned even at RSA-165!)
        if (st.ok()) {
            st = gpu::alloc_device(reinterpret_cast<void **>(&d_heavy_chunks),
                                   size_t(heavy_num_chunks) * sizeof(gf2_heavy_chunk));
        }
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_heavy_cols16), heavy_nnz * sizeof(uint16_t));

        constexpr size_t kHeavyPinBudget = 128ull << 20;
        uint32_t s_beg[kMaxHeavyStrips]{}, s_end[kMaxHeavyStrips]{};
        uint32_t n_hbatches = 0u;
        size_t max_hb_chk = 0u, max_hb_nnz = 0u;
        for (uint32_t sb = 0u; sb < num_strips;) {
            uint32_t se = sb + 1u;
            size_t bc = strip_chunks[sb];
            size_t bn = strip_nnz[sb];
            while (se < num_strips) {
                const size_t nc2 = bc + strip_chunks[se];
                const size_t nn2 = bn + strip_nnz[se];
                if (nc2 * sizeof(gf2_heavy_chunk) + nn2 * sizeof(uint16_t) > kHeavyPinBudget) break;
                bc = nc2;
                bn = nn2;
                ++se;
            }
            s_beg[n_hbatches] = sb;
            s_end[n_hbatches] = se;
            ++n_hbatches;
            if (bc > max_hb_chk) max_hb_chk = bc;
            if (bn > max_hb_nnz) max_hb_nnz = bn;
            sb = se;
        }

        gf2_heavy_chunk *h_chunks = nullptr;
        uint16_t *h_cols16 = nullptr;
        if (st.ok()) {
            st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_chunks),
                                        (max_hb_chk > 0u ? max_hb_chk : 1u) * sizeof(gf2_heavy_chunk));
        }
        if (st.ok()) {
            st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_cols16),
                                        (max_hb_nnz > 0u ? max_hb_nnz : 32u) * sizeof(uint16_t));
        }
        for (uint32_t bi = 0u; st.ok() && bi < n_hbatches; ++bi) {
            const uint32_t sb = s_beg[bi];
            const uint32_t se = s_end[bi];
            const uint32_t base_nnz = cur_nnz[sb];
            const uint32_t base_chk = cur_chk[sb];
            uint32_t loc_nnz[kMaxHeavyStrips];
            uint32_t loc_chk[kMaxHeavyStrips];
            uint32_t b_nnz = 0u, b_chk = 0u;
            for (uint32_t s = sb; s < se; ++s) {
                loc_nnz[s] = b_nnz;
                loc_chk[s] = b_chk;
                b_nnz += strip_nnz[s];
                b_chk += strip_chunks[s];
            }
            if (b_nnz == 0u || b_chk == 0u) continue;
            uint32_t row_s_beg[kMaxHeavyStrips];
            uint32_t row_s_cur[kMaxHeavyStrips];
            for (uint32_t hr = 0u; hr < heavy_rows; ++hr) {
                for (uint32_t s = sb; s < se; ++s) scnt[s] = 0u;
                for (uint32_t k = M.row_ptr[hr]; k < M.row_ptr[hr + 1u]; ++k) {
                    const uint32_t s = M.row_cols[k] >> 16u;
                    if (s >= sb && s < se) ++scnt[s];
                }
                bool any_in = false;
                for (uint32_t s = sb; s < se; ++s) {
                    row_s_beg[s] = loc_nnz[s];
                    row_s_cur[s] = loc_nnz[s];
                    if (scnt[s] > 0u) {
                        loc_nnz[s] += scnt[s];
                        any_in = true;
                    }
                }
                if (!any_in) continue;
                for (uint32_t k = M.row_ptr[hr]; k < M.row_ptr[hr + 1u]; ++k) {
                    const uint32_t c = M.row_cols[k];
                    const uint32_t s = c >> 16u;
                    if (s >= sb && s < se) h_cols16[row_s_cur[s]++] = uint16_t(c & 65535u);
                }
                const uint32_t multi_flag = (hr < heavy_multi_rows) ? (1u << 31u) : 0u;
                for (uint32_t s = sb; s < se; ++s) {
                    if (scnt[s] == 0u) continue;
                    const uint32_t gbeg = base_nnz + row_s_beg[s];
                    const uint32_t gend = gbeg + scnt[s];
                    const uint32_t sflags = s | multi_flag;
                    for (uint32_t p = gbeg; p < gend; p += kHeavyChunkNnz) {
                        const uint32_t pe = (p + kHeavyChunkNnz < gend) ? (p + kHeavyChunkNnz) : gend;
                        h_chunks[loc_chk[s]++] = {hr, p, pe, sflags};
                    }
                }
            }
            st = gpu::memcpy_h2d(d_heavy_chunks + base_chk, h_chunks, size_t(b_chk) * sizeof(gf2_heavy_chunk), stream);
            if (st.ok()) {
                st = gpu::memcpy_h2d(d_heavy_cols16 + base_nnz, h_cols16, size_t(b_nnz) * sizeof(uint16_t), stream);
            }
            if (st.ok()) st = gpu::stream_sync(stream);
        }
        gpu::free_host_pinned(h_chunks);
        gpu::free_host_pinned(h_cols16);
    }

    // Try building & uploading 16-bit striped CSR (tail [heavy_rows, sr)) + full CSC first!
    gf2_gpu_striped_dev csr_s{}, csc_s{};
    bool use_striped = false;
    if (st.ok() && pass_w >= 1u && sr > 0u && nnz > 0u) {
        const uint32_t tail_sr = sr - heavy_rows;
        const size_t tail_nnz = nnz - heavy_nnz;
        bool ok_csr = (tail_sr == 0u || tail_nnz == 0u);
        bool ok_csc = false;
        if (!ok_csr) {
            st = build_and_upload_striped(M.row_ptr + heavy_rows, M.row_cols, tail_sr, n, tail_nnz, pass_w,
                                          striped_subw_m, e.team, stream, csr_s, d_csr_p1, d_csr_p2, d_csr_p4,
                                          d_csr_idx, ok_csr);
        }
        if (st.ok() && ok_csr) {
            st = build_and_upload_striped(M.col_ptr, M.col_rows, n, sr, nnz, pass_w, striped_subw_mt, e.team, stream,
                                          csc_s, d_csc_p1, d_csc_p2, d_csc_p4, d_csc_idx, ok_csc);
        }
        if (st.ok() && ok_csr && ok_csc) {
            use_striped = true;
        } else if (st.ok()) {
            gpu::free_device(d_csr_p1); d_csr_p1 = nullptr;
            gpu::free_device(d_csr_p2); d_csr_p2 = nullptr;
            gpu::free_device(d_csr_p4); d_csr_p4 = nullptr;
            gpu::free_device(d_csr_idx); d_csr_idx = nullptr;
            gpu::free_device(d_csc_p1); d_csc_p1 = nullptr;
            gpu::free_device(d_csc_p2); d_csc_p2 = nullptr;
            gpu::free_device(d_csc_p4); d_csc_p4 = nullptr;
            gpu::free_device(d_csc_idx); d_csc_idx = nullptr;
            mode = gf2_spmv_mode::flat32;
            pass_w = 0u;
        }
    }

    if (st.ok() && !use_striped) {
        if (sr > 0u) st = gpu::alloc_device(reinterpret_cast<void **>(&d_row_ptr), size_t(sr + 1u) * sizeof(uint32_t));
        if (st.ok() && nnz > 0u) st = gpu::alloc_device(reinterpret_cast<void **>(&d_row_cols), nnz * sizeof(uint32_t));
        if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_col_ptr), size_t(n + 1u) * sizeof(uint32_t));
        if (st.ok() && nnz > 0u) st = gpu::alloc_device(reinterpret_cast<void **>(&d_col_rows), nnz * sizeof(uint32_t));
    }

    // Upload remaining matrix arrays once (shared by both 128-bit and 256-bit solvers)
    if (st.ok() && dr > 0u) st = gpu::memcpy_h2d(d_dense_cols, M.dense_cols, size_t(n) * sizeof(uint64_t), stream);
    if (st.ok() && !use_striped) {
        if (sr > 0u) st = gpu::memcpy_h2d(d_row_ptr, M.row_ptr, size_t(sr + 1u) * sizeof(uint32_t), stream);
        if (st.ok() && nnz > 0u) st = gpu::memcpy_h2d(d_row_cols, M.row_cols, nnz * sizeof(uint32_t), stream);
        if (st.ok()) st = gpu::memcpy_h2d(d_col_ptr, M.col_ptr, size_t(n + 1u) * sizeof(uint32_t), stream);
        if (st.ok() && nnz > 0u) st = gpu::memcpy_h2d(d_col_rows, M.col_rows, nnz * sizeof(uint32_t), stream);
    }
    if (!st.ok()) {
        cleanup();
        return st;
    }

    if (gstats) {
        gstats->device = info;
        gstats->used_gpu = true;
        gstats->active_block_bits = use_b256 ? 256u : 128u;
        gstats->subwarp_width = use_striped ? csr_s.subwarp_w : flat_subw;
        gstats->active_mode = use_striped ? mode : gf2_spmv_mode::flat32;
        gstats->used_stream_indices = use_striped ? false : stream_idx;
    }

    gf2_gpu_mat_dev mdev{};
    mdev.nrows = r;
    mdev.ncols = n;
    mdev.dense_rows = dr;
    mdev.sparse_rows = sr;
    mdev.sparse_nnz = uint32_t(nnz);
    mdev.subwarp_w = flat_subw;
    mdev.multiprocessors = info.multiprocessors ? info.multiprocessors : 20u;
    mdev.stream_indices = stream_idx;
    mdev.use_striped = use_striped;
    mdev.heavy_rows = heavy_rows;
    mdev.heavy_multi_rows = heavy_multi_rows;
    mdev.heavy_num_chunks = heavy_num_chunks;
    mdev.d_dense_cols = d_dense_cols;
    mdev.d_row_ptr = d_row_ptr;
    mdev.d_row_cols = d_row_cols;
    mdev.d_col_ptr = d_col_ptr;
    mdev.d_col_rows = d_col_rows;
    mdev.d_heavy_chunks = d_heavy_chunks;
    mdev.d_heavy_cols16 = d_heavy_cols16;
    mdev.csr_s = csr_s;
    mdev.csc_s = csc_s;

    if (use_b256) {
        st = run_bl256_gpu(M, mdev, ops, e, stream, ev_sync, ev_t, gp, seed, deps, out, gstats, t_up0, t_total0);
        cleanup();
        return st;
    }

    const size_t vec_bytes = size_t(n) * sizeof(gf2_b128);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_Y), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_V0), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v0), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v1), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v2), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_vnext), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_X), vec_bytes);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_tmp_sparse), size_t(sr ? sr : 1u) * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_y_dense), 64u * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_gram), 384u * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_params), sizeof(gf2_gpu_bl_params));

    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_gram), 384u * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_params), sizeof(gf2_gpu_bl_params));
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_chunk), size_t(kChunkCap) * sizeof(gf2_b128));

    if (!st.ok()) {
        cleanup();
        return st;
    }

    // Generate deterministic random 128-bit initial block Y and stream to d_Y in 1 MB chunks
    uint64_t rng = seed ? seed : 0x51a5c0de12345678ull;
    for (uint32_t off = 0u; st.ok() && off < n; off += kChunkCap) {
        const uint32_t cnt = (off + kChunkCap < n) ? kChunkCap : (n - off);
        for (uint32_t i = 0u; i < cnt; ++i) {
            h_chunk[i].lo = splitmix64(rng);
            h_chunk[i].hi = splitmix64(rng);
        }
        st = gpu::memcpy_h2d(d_Y + off, h_chunk, size_t(cnt) * sizeof(gf2_b128), stream);
        if (st.ok()) st = gpu::stream_sync(stream);
    }

    // Zero initial vectors and scratch buffers
    if (st.ok()) st = gpu::memset_async(d_v1, 0, vec_bytes, stream);
    if (st.ok()) st = gpu::memset_async(d_v2, 0, vec_bytes, stream);
    if (st.ok()) st = gpu::memset_async(d_X, 0, vec_bytes, stream);
    if (st.ok()) st = gpu::memset_async(d_y_dense, 0, 64u * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::memset_async(d_gram, 0, 384u * sizeof(gf2_b128), stream);

    // Initial V0 = B * Y = M^T * (M * Y); copy V0 -> v0; clear d_y_dense for iteration 0
    if (st.ok() && dr > 0u) st = ops.dense_m(mdev, d_Y, d_y_dense, stream);
    if (st.ok() && sr > 0u) st = ops.spmv_m(mdev, d_Y, d_tmp_sparse, stream);
    if (st.ok()) st = ops.spmv_mt(mdev, d_tmp_sparse, d_y_dense, d_V0, stream);
    if (st.ok()) {
        // v0 = V0 via xor into zeroed d_v0 (avoids extra D2D memcpy API)
        st = gpu::memset_async(d_v0, 0, vec_bytes, stream);
        if (st.ok()) st = ops.xor_inplace(d_v0, d_V0, n, stream);
    }
    if (st.ok() && dr > 0u) st = gpu::memset_async(d_y_dense, 0, 64u * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::stream_sync(stream);
    if (!st.ok()) {
        cleanup();
        return st;
    }
    if (gstats) gstats->upload_ms = elapsed_ms(t_up0);

    // Host 128x128 Montgomery Lanczos scalar state
    gf2_b128 winv_store[3][128]{};
    gf2_b128 vt_v0_store[3][128]{};
    gf2_b128 vt_v0_next_store[128]{};
    gf2_b128 vt_a_v_store[2][128]{};
    gf2_b128 vt_a2_v_store[2][128]{};

    gf2_b128 *winv[3] = {winv_store[0], winv_store[1], winv_store[2]};
    gf2_b128 *vt_v0[3] = {vt_v0_store[0], vt_v0_store[1], vt_v0_store[2]};
    gf2_b128 *vt_v0_next = vt_v0_next_store;
    gf2_b128 *vt_a_v[2] = {vt_a_v_store[0], vt_a_v_store[1]};
    gf2_b128 *vt_a2_v[2] = {vt_a2_v_store[0], vt_a2_v_store[1]};

    gf2_b128 *v_buf[3] = {d_v0, d_v1, d_v2};
    gf2_b128 *vnext = d_vnext;

    uint32_t s_idx[2][128]{};
    for (uint32_t i = 0u; i < 128u; ++i) s_idx[1][i] = i;
    uint32_t dim1 = 128u;
    uint32_t dim_solved = 0u;
    gf2_b128 mask1{~uint64_t(0), ~uint64_t(0)};

    const uint32_t max_iters = gp.max_iters_override ? gp.max_iters_override : ((r / 64u) + 256u);
    uint32_t iter_done = 0u;
    bool timing_has_prev_update = false;

    const auto t_loop0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0u; it < max_iters; ++it) {
        // Phase 1-3 on GPU: y = M * v0 -> vnext = M^T * y -> Gram(T1, T2 [, vt_v0]) -> 4 KB D2H
        if (gp.enable_timing) (void)gpu::event_record(ev_t[0], stream);
        if (dr > 0u) {
            st = ops.dense_m(mdev, v_buf[0], d_y_dense, stream);
            if (!st.ok()) break;
        }
        if (gp.enable_timing) (void)gpu::event_record(ev_t[1], stream);
        if (sr > 0u) {
            st = ops.spmv_m(mdev, v_buf[0], d_tmp_sparse, stream);
            if (!st.ok()) break;
        }
        if (gp.enable_timing) (void)gpu::event_record(ev_t[2], stream);
        st = ops.spmv_mt(mdev, d_tmp_sparse, d_y_dense, vnext, stream);
        if (!st.ok()) break;
        if (gp.enable_timing) (void)gpu::event_record(ev_t[3], stream);

        st = ops.gram2_sym(v_buf[0], vnext, n, mdev.multiprocessors, d_gram, stream);
        if (!st.ok()) break;
        if (it < 4u) {
            st = ops.gram1(v_buf[0], d_V0, n, mdev.multiprocessors, d_gram + 256u, stream);
            if (!st.ok()) break;
        }
        if (gp.enable_timing) (void)gpu::event_record(ev_t[4], stream);

        const size_t gram_bytes = (it < 4u ? 384u : 256u) * sizeof(gf2_b128);
        st = gpu::memcpy_d2h(h_gram, d_gram, gram_bytes, stream);
        if (st.ok()) st = gpu::event_record(ev_sync, stream);
        if (st.ok()) st = gpu::event_sync(ev_sync);
        if (!st.ok()) break;

        if (gp.enable_timing && gstats) {
            float ms = 0.0f;
            if (timing_has_prev_update && gpu::event_elapsed_ms(ms, ev_t[5], ev_t[0]).ok()) gstats->update_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[0], ev_t[1]).ok()) gstats->dense_m_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[1], ev_t[2]).ok()) gstats->spmv_m_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[2], ev_t[3]).ok()) gstats->spmv_mt_ms += ms;
            if (gpu::event_elapsed_ms(ms, ev_t[3], ev_t[4]).ok()) gstats->gram_ms += ms;
        }

        // Phase 4 on CPU (~10 us): symmetrize T1/T2, Montgomery 128x128 step, prepare D/E/F/CX
        const auto t_cpu0 = std::chrono::steady_clock::now();
        gf2_b128 *t1 = vt_a_v[0];
        gf2_b128 *t2 = vt_a2_v[0];
        std::memcpy(t1, h_gram, 128u * sizeof(gf2_b128));
        std::memcpy(t2, h_gram + 128u, 128u * sizeof(gf2_b128));
        symmetrize_upper_128(t1);
        symmetrize_upper_128(t2);
        if (it < 4u) std::memcpy(vt_v0[0], h_gram + 256u, 128u * sizeof(gf2_b128));

        uint64_t any = 0ull;
        for (unsigned i = 0u; i < 128u; ++i) any |= t1[i].lo | t1[i].hi;
        if (!any) {
            iter_done = it;
            if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);
            break;
        }

        const uint32_t dim0 = find_nonsingular_submatrix_128(t1, s_idx[0], s_idx[1], dim1, winv[0]);
        if (dim0 == 0u) {
            iter_done = it;
            if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);
            break;
        }

        gf2_b128 m0{0ull, 0ull};
        for (uint32_t i = 0u; i < dim0; ++i) m0 = b128_or(m0, b128_bit(s_idx[0][i]));
        dim_solved += dim0;
        if (dim_solved + 128u < r && !b128_is_full(b128_or(m0, mask1))) {
            iter_done = it;
            if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);
            break;
        }

        gf2_b128 d_mat[128], e_mat[128], f_mat[128], f2[128], cx_mat[128], tmp_t[128];

        // D = I + winv[0] * (T2 * S0 + T1)
        for (unsigned i = 0u; i < 128u; ++i) d_mat[i] = b128_xor(b128_and(t2[i], m0), t1[i]);
        mul_128x128(winv[0], d_mat, d_mat);
        for (unsigned i = 0u; i < 128u; ++i) d_mat[i] = b128_xor(d_mat[i], b128_bit(i));
        std::memcpy(h_params->D, d_mat, sizeof(d_mat));
        transpose_128x128(d_mat, tmp_t);
        mul_128x128(tmp_t, vt_v0[0], vt_v0_next);

        // E = (winv[1] * T1) * S0
        mul_128x128(winv[1], t1, e_mat);
        for (unsigned i = 0u; i < 128u; ++i) e_mat[i] = b128_and(e_mat[i], m0);
        std::memcpy(h_params->E, e_mat, sizeof(e_mat));
        transpose_128x128(e_mat, tmp_t);
        mul_128x128(tmp_t, vt_v0[1], tmp_t);
        for (unsigned i = 0u; i < 128u; ++i) vt_v0_next[i] = b128_xor(vt_v0_next[i], tmp_t[i]);

        // F (only when previous step had rank < 128)
        const bool has_f = !b128_is_full(mask1);
        if (has_f) {
            mul_128x128(vt_a_v[1], winv[1], f_mat);
            for (unsigned i = 0u; i < 128u; ++i) f_mat[i] = b128_xor(f_mat[i], b128_bit(i));
            mul_128x128(winv[2], f_mat, f_mat);
            for (unsigned i = 0u; i < 128u; ++i) {
                f2[i] = b128_and(b128_xor(b128_and(vt_a2_v[1][i], mask1), vt_a_v[1][i]), m0);
            }
            mul_128x128(f_mat, f2, f_mat);
            std::memcpy(h_params->F, f_mat, sizeof(f_mat));
            transpose_128x128(f_mat, tmp_t);
            mul_128x128(tmp_t, vt_v0[2], tmp_t);
            for (unsigned i = 0u; i < 128u; ++i) vt_v0_next[i] = b128_xor(vt_v0_next[i], tmp_t[i]);
        }

        // CX = winv[0] * vt_v0[0]
        mul_128x128(winv[0], vt_v0[0], cx_mat);
        std::memcpy(h_params->CX, cx_mat, sizeof(cx_mat));
        h_params->m0 = m0;
        h_params->has_f = has_f ? 1u : 0u;

        dim1 = dim0;
        iter_done = it + 1u;
        if (gstats) gstats->cpu_step_ms += elapsed_ms(t_cpu0);

        // Phase 5 on GPU: H2D 6.2 KB (or 8.2 KB) params + update vnext/X + zero y_dense & gram for next iter
        const size_t xfer_bytes = has_f ? sizeof(gf2_gpu_bl_params) : offsetof(gf2_gpu_bl_params, F);
        st = gpu::memcpy_h2d(d_params, h_params, xfer_bytes, stream);
        if (st.ok() && gp.enable_timing) (void)gpu::event_record(ev_t[5], stream);
        if (st.ok()) {
            st = ops.update(v_buf[0], v_buf[1], v_buf[2], vnext, d_X, d_params, n, has_f,
                            dr > 0u ? d_y_dense : nullptr, d_gram, stream);
        }
        if (!st.ok()) break;
        timing_has_prev_update = true;

        // Rotate sliding-window pointers on host (zero memory copies!)
        gf2_b128 *tv = v_buf[2];
        v_buf[2] = v_buf[1];
        v_buf[1] = v_buf[0];
        v_buf[0] = vnext;
        vnext = tv;

        gf2_b128 *tw = winv[2];
        winv[2] = winv[1];
        winv[1] = winv[0];
        winv[0] = tw;

        gf2_b128 *tv0 = vt_v0[2];
        vt_v0[2] = vt_v0[1];
        vt_v0[1] = vt_v0[0];
        vt_v0[0] = vt_v0_next;
        vt_v0_next = tv0;

        gf2_b128 *ta = vt_a_v[1];
        vt_a_v[1] = vt_a_v[0];
        vt_a_v[0] = ta;

        gf2_b128 *ta2 = vt_a2_v[1];
        vt_a2_v[1] = vt_a2_v[0];
        vt_a2_v[0] = ta2;

        std::memcpy(s_idx[1], s_idx[0], sizeof(s_idx[0]));
        mask1 = m0;
    }

    if (st.ok()) st = gpu::stream_sync(stream);
    if (gstats) gstats->loop_wall_ms = elapsed_ms(t_loop0);

    if (!st.ok()) {
        cleanup();
        return st;
    }

    // If caller only requested a fixed-iteration timing probe, skip final kernel extraction
    if (gp.max_iters_override > 0u) {
        out.num_deps = 0u;
        out.iterations = iter_done;
        out.used_lanczos = true;
        if (gstats) gstats->total_ms = elapsed_ms(t_total0);
        cleanup();
        return ok_status();
    }

    // Final kernel extraction: X ^= Y, compute MX = M * X and MV = M * v_buf[0] on GPU,
    // stream-transpose into `mat[256][cwords]` and `amat[256][rwords]` on host, extract up to 64 deps.
    const auto t_ext0 = std::chrono::steady_clock::now();
    {
        frame_scope sc(e.stack);
        const size_t cwords = (size_t(n) + 63u) / 64u;
        const size_t rwords = (size_t(r) + 63u) / 64u;
        uint64_t *mat = e.stack.take<uint64_t>(256u * cwords);
        uint64_t *amat = e.stack.take<uint64_t>(256u * rwords);

        // X ^= Y
        st = ops.xor_inplace(d_X, d_Y, n, stream);

        // Transpose X (cols 0..127) and V = v_buf[0] (cols 128..255) into `mat`
        if (st.ok()) st = d2h_transpose_vec128(d_X, n, h_chunk, kChunkCap, mat, cwords, stream);
        if (st.ok()) st = d2h_transpose_vec128(v_buf[0], n, h_chunk, kChunkCap, mat + 128u * cwords, cwords, stream);

        // Helper: compute M * vec on GPU and transpose dense + sparse rows into `dst_rows[128][rwords]`
        auto compute_and_transpose_mv = [&](const gf2_b128 *d_vec, uint64_t *dst_rows) -> status {
            status s = ok_status();
            if (dr > 0u) {
                s = gpu::memset_async(d_y_dense, 0, 64u * sizeof(gf2_b128), stream);
                if (s.ok()) s = ops.dense_m(mdev, d_vec, d_y_dense, stream);
            }
            if (s.ok() && sr > 0u) s = ops.spmv_m(mdev, d_vec, d_tmp_sparse, stream);
            if (!s.ok()) return s;

            std::memset(dst_rows, 0, 128u * rwords * sizeof(uint64_t));
            if (dr > 0u) {
                s = gpu::memcpy_d2h(h_chunk, d_y_dense, size_t(dr) * sizeof(gf2_b128), stream);
                if (s.ok()) s = gpu::stream_sync(stream);
                if (!s.ok()) return s;
                for (uint32_t i = 0u; i < dr; ++i) {
                    const uint64_t bm = 1ull << i;  // dr <= 64 -> wi == 0
                    uint64_t wlo = h_chunk[i].lo;
                    while (wlo) {
                        const unsigned c = unsigned(__builtin_ctzll(wlo));
                        dst_rows[size_t(c) * rwords] |= bm;
                        wlo &= wlo - 1ull;
                    }
                    uint64_t whi = h_chunk[i].hi;
                    while (whi) {
                        const unsigned c = 64u + unsigned(__builtin_ctzll(whi));
                        dst_rows[size_t(c) * rwords] |= bm;
                        whi &= whi - 1ull;
                    }
                }
            }
            for (uint32_t off = 0u; off < sr; off += kChunkCap) {
                const uint32_t cnt = (off + kChunkCap < sr) ? kChunkCap : (sr - off);
                s = gpu::memcpy_d2h(h_chunk, d_tmp_sparse + off, size_t(cnt) * sizeof(gf2_b128), stream);
                if (s.ok()) s = gpu::stream_sync(stream);
                if (!s.ok()) return s;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t row_id = dr + off + i;
                    const size_t wi = row_id >> 6;
                    const uint64_t bm = 1ull << (row_id & 63u);
                    uint64_t wlo = h_chunk[i].lo;
                    while (wlo) {
                        const unsigned c = unsigned(__builtin_ctzll(wlo));
                        dst_rows[size_t(c) * rwords + wi] |= bm;
                        wlo &= wlo - 1ull;
                    }
                    uint64_t whi = h_chunk[i].hi;
                    while (whi) {
                        const unsigned c = 64u + unsigned(__builtin_ctzll(whi));
                        dst_rows[size_t(c) * rwords + wi] |= bm;
                        whi &= whi - 1ull;
                    }
                }
            }
            return ok_status();
        };

        if (st.ok()) st = compute_and_transpose_mv(d_X, amat);
        if (st.ok()) st = compute_and_transpose_mv(v_buf[0], amat + 128u * rwords);

        if (st.ok()) {
            out.num_deps = extract_kernel_deps_256(r, n, mat, amat, cwords, rwords, deps);
            out.iterations = iter_done;
            out.used_lanczos = true;
        }
    }
    if (gstats) {
        gstats->extract_ms = elapsed_ms(t_ext0);
        gstats->total_ms = elapsed_ms(t_total0);
    }

    cleanup();
    return st;
}

status gf2_spmv128_gpu(const uint32_t *row_ptr, const uint32_t *col_idx, uint32_t nrows, uint32_t ncols,
                       const gf2_b128 *x_in, gf2_b128 *y_out, int iters, int device_id, uint32_t subwarp_w,
                       bool stream_idx, double *ms_per_iter) noexcept {
    if (nrows == 0u || iters <= 0) return ok_status();
    status st = gpu::set_device(device_id);
    if (!st.ok()) return st;
    gpu::device_info info{};
    st = gpu::query_device(device_id, info);
    if (!st.ok()) return st;
    gf2_gpu_ops ops = gf2_gpu_default_ops(info);

    const uint32_t nnz = row_ptr[nrows];
    uint32_t *d_rp = nullptr, *d_ci = nullptr;
    gf2_b128 *d_x = nullptr, *d_y = nullptr;
    gpu::stream_t stream = nullptr;
    gpu::event_t ev0 = nullptr, ev1 = nullptr;

    auto cleanup = [&]() noexcept {
        if (ev0) gpu::event_destroy(ev0);
        if (ev1) gpu::event_destroy(ev1);
        if (stream) gpu::stream_destroy(stream);
        gpu::free_device(d_rp);
        gpu::free_device(d_ci);
        gpu::free_device(d_x);
        gpu::free_device(d_y);
        gf2_gpu_release_ops(ops);
    };

    st = gpu::stream_create(stream);
    if (st.ok()) st = gpu::event_create(ev0);
    if (st.ok()) st = gpu::event_create(ev1);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_rp), size_t(nrows + 1u) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_ci), size_t(nnz ? nnz : 1u) * sizeof(uint32_t));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_x), size_t(ncols ? ncols : 1u) * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_y), size_t(nrows) * sizeof(gf2_b128));
    if (st.ok()) st = gpu::memcpy_h2d(d_rp, row_ptr, size_t(nrows + 1u) * sizeof(uint32_t), stream);
    if (st.ok() && nnz) st = gpu::memcpy_h2d(d_ci, col_idx, size_t(nnz) * sizeof(uint32_t), stream);
    if (st.ok() && ncols) st = gpu::memcpy_h2d(d_x, x_in, size_t(ncols) * sizeof(gf2_b128), stream);

    gf2_gpu_mat_dev mdev{};
    mdev.nrows = nrows;
    mdev.ncols = ncols;
    mdev.sparse_rows = nrows;
    mdev.sparse_nnz = nnz;
    mdev.subwarp_w = (subwarp_w == 8u) ? 8u : 16u;
    mdev.stream_indices = stream_idx;
    mdev.d_row_ptr = d_rp;
    mdev.d_row_cols = d_ci;

    if (st.ok()) st = ops.spmv_m(mdev, d_x, d_y, stream);  // warmup
    if (st.ok()) st = gpu::event_record(ev0, stream);
    for (int it = 0; st.ok() && it < iters; ++it) st = ops.spmv_m(mdev, d_x, d_y, stream);
    if (st.ok()) st = gpu::event_record(ev1, stream);
    if (st.ok()) st = gpu::memcpy_d2h(y_out, d_y, size_t(nrows) * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::stream_sync(stream);
    if (st.ok() && ms_per_iter) {
        float total_ms = 0.0f;
        if (gpu::event_elapsed_ms(total_ms, ev0, ev1).ok()) *ms_per_iter = double(total_ms) / double(iters);
    }
    cleanup();
    return st;
}

status gf2_gram2_gpu_test(const gf2_b128 *v0, const gf2_b128 *vn, uint32_t ncols, gf2_b128 t1_out[128],
                          gf2_b128 t2_out[128], int device_id) noexcept {
    status st = gpu::set_device(device_id);
    if (!st.ok()) return st;
    gpu::device_info info{};
    st = gpu::query_device(device_id, info);
    if (!st.ok()) return st;
    gf2_gpu_ops ops = gf2_gpu_default_ops(info);

    gf2_b128 *d_v0 = nullptr, *d_vn = nullptr, *d_gram = nullptr;
    gpu::stream_t stream = nullptr;
    auto cleanup = [&]() noexcept {
        if (stream) gpu::stream_destroy(stream);
        gpu::free_device(d_v0);
        gpu::free_device(d_vn);
        gpu::free_device(d_gram);
        gf2_gpu_release_ops(ops);
    };

    st = gpu::stream_create(stream);
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_v0), size_t(ncols) * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_vn), size_t(ncols) * sizeof(gf2_b128));
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_gram), 256u * sizeof(gf2_b128));
    if (st.ok()) st = gpu::memcpy_h2d(d_v0, v0, size_t(ncols) * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::memcpy_h2d(d_vn, vn, size_t(ncols) * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::memset_async(d_gram, 0, 256u * sizeof(gf2_b128), stream);
    if (st.ok()) st = ops.gram2_sym(d_v0, d_vn, ncols, info.multiprocessors, d_gram, stream);
    if (st.ok()) st = gpu::memcpy_d2h(t1_out, d_gram, 128u * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::memcpy_d2h(t2_out, d_gram + 128u, 128u * sizeof(gf2_b128), stream);
    if (st.ok()) st = gpu::stream_sync(stream);
    if (st.ok()) {
        symmetrize_upper_128(t1_out);
        symmetrize_upper_128(t2_out);
    }
    cleanup();
    return st;
}

}  // namespace sbn4::factor
