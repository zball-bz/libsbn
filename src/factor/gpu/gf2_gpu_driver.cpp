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

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Parallel builder for 16-bit cache-blocked striped CSR/CSC (pass1=64K, pass2=128K, pass4=256K).
struct striped_build_ctx {
    const uint32_t *ptr = nullptr;
    const uint32_t *idx = nullptr;
    uint32_t num_rows = 0;
    uint32_t num_passes = 0;
    uint32_t pass_width = 2;
    uint32_t row_split[team_max_width + 1u]{};
    uint32_t rank_pass_nnz[team_max_width][32]{};
    uint32_t rank_pass_off[team_max_width][32]{};
    bool rank_overflow[team_max_width]{};
    uint32_t *h_p1 = nullptr;
    gf2_pass2_row *h_p2 = nullptr;
    gf2_pass4_row *h_p4 = nullptr;
    uint16_t *h_idx = nullptr;
};

void striped_count_worker(void *p, unsigned rank, unsigned /*width*/) {
    auto &ctx = *static_cast<striped_build_ctx *>(p);
    const uint32_t rlo = ctx.row_split[rank];
    const uint32_t rhi = ctx.row_split[rank + 1u];
    const uint32_t np = ctx.num_passes;
    const uint32_t pw = ctx.pass_width;
    const uint32_t ns = np * pw;
    const size_t p1_stride = size_t(ctx.num_rows) + 1u;
    uint32_t cnt[64];
    bool ovf = false;

    for (uint32_t r = rlo; r < rhi; ++r) {
        for (uint32_t s = 0u; s < ns; ++s) cnt[s] = 0u;
        for (uint32_t k = ctx.ptr[r]; k < ctx.ptr[r + 1u]; ++k) ++cnt[ctx.idx[k] >> 16u];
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
    const uint32_t np = ctx.num_passes;
    const uint32_t pw = ctx.pass_width;
    const size_t p1_stride = size_t(ctx.num_rows) + 1u;
    uint32_t cur[32];
    uint32_t sc[64];
    for (uint32_t pp = 0u; pp < np; ++pp) cur[pp] = ctx.rank_pass_off[rank][pp];

    for (uint32_t r = rlo; r < rhi; ++r) {
        if (pw == 1u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                uint32_t &slot = ctx.h_p1[size_t(pp) * p1_stride + r];
                const uint32_t deg = slot;
                slot = cur[pp];
                sc[pp] = cur[pp];
                cur[pp] += deg;
            }
        } else if (pw == 2u) {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                gf2_pass2_row &hdr = ctx.h_p2[size_t(pp) * ctx.num_rows + r];
                hdr.start = cur[pp];
                sc[2u * pp] = cur[pp];
                sc[2u * pp + 1u] = cur[pp] + hdr.len0;
                cur[pp] += uint32_t(hdr.len0) + uint32_t(hdr.len1);
            }
        } else {
            for (uint32_t pp = 0u; pp < np; ++pp) {
                gf2_pass4_row &hdr = ctx.h_p4[size_t(pp) * ctx.num_rows + r];
                hdr.start = cur[pp];
                sc[4u * pp] = cur[pp];
                sc[4u * pp + 1u] = cur[pp] + hdr.e0;
                sc[4u * pp + 2u] = cur[pp] + hdr.e1;
                sc[4u * pp + 3u] = cur[pp] + hdr.e2;
                cur[pp] += hdr.tot;
            }
        }
        for (uint32_t k = ctx.ptr[r]; k < ctx.ptr[r + 1u]; ++k) {
            const uint32_t c = ctx.idx[k];
            ctx.h_idx[sc[c >> 16u]++] = uint16_t(c & 65535u);
        }
    }
    if (pw == 1u && rhi == ctx.num_rows) {
        for (uint32_t pp = 0u; pp < np; ++pp) ctx.h_p1[size_t(pp) * p1_stride + ctx.num_rows] = cur[pp];
    }
}

// Build and upload 16-bit striped CSR or CSC to GPU. Returns `built=false` if overflow/unsupported (caller falls back).
status build_and_upload_striped(const uint32_t *ptr, const uint32_t *idx, uint32_t num_rows, uint32_t dim_in,
                                size_t nnz, uint32_t pass_width, uint32_t subwarp_w, const team_view &tv,
                                gpu::stream_t stream, gf2_gpu_striped_dev &out_dev, uint32_t *&d_p1,
                                gf2_pass2_row *&d_p2, gf2_pass4_row *&d_p4, uint16_t *&d_idx, bool &built) noexcept {
    built = false;
    out_dev = {};
    if (num_rows == 0u || nnz == 0u || (pass_width != 1u && pass_width != 2u && pass_width != 4u)) return ok_status();
    const uint32_t num_strips = (dim_in + 65535u) / 65536u;
    const uint32_t num_passes = (num_strips + pass_width - 1u) / pass_width;
    if (num_passes == 0u || num_passes > 32u || num_passes * pass_width > 64u) return ok_status();

    const size_t p1_cnt = size_t(num_passes) * (size_t(num_rows) + 1u);
    const size_t hdr_cnt = size_t(num_passes) * size_t(num_rows);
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
        st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_p1), p1_cnt * sizeof(uint32_t));
    } else if (pass_width == 2u) {
        st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_p2), hdr_cnt * sizeof(gf2_pass2_row));
    } else {
        st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_p4), hdr_cnt * sizeof(gf2_pass4_row));
    }
    if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_idx), nnz * sizeof(uint16_t));
    if (!st.ok()) {
        free_host();
        return st;
    }

    const unsigned W = (nnz >= 131072u && tv.t && tv.width > 1u) ? tv.width : 1u;
    striped_build_ctx ctx{};
    ctx.ptr = ptr;
    ctx.idx = idx;
    ctx.num_rows = num_rows;
    ctx.num_passes = num_passes;
    ctx.pass_width = pass_width;
    ctx.h_p1 = h_p1;
    ctx.h_p2 = h_p2;
    ctx.h_p4 = h_p4;
    ctx.h_idx = h_idx;
    for (unsigned k = 0u; k <= W; ++k) ctx.row_split[k] = uint32_t((uint64_t(num_rows) * k) / W);

    if (W > 1u) {
        team_run(tv, striped_count_worker, &ctx);
    } else {
        striped_count_worker(&ctx, 0u, 1u);
    }

    for (unsigned k = 0u; k < W; ++k) {
        if (ctx.rank_overflow[k]) {
            free_host();
            return ok_status();
        }
    }

    uint32_t running = 0u;
    for (uint32_t pp = 0u; pp < num_passes; ++pp) {
        for (unsigned k = 0u; k < W; ++k) {
            ctx.rank_pass_off[k][pp] = running;
            running += ctx.rank_pass_nnz[k][pp];
        }
    }

    if (W > 1u) {
        team_run(tv, striped_scatter_worker, &ctx);
    } else {
        striped_scatter_worker(&ctx, 0u, 1u);
    }

    if (pass_width == 1u) {
        st = gpu::alloc_device(reinterpret_cast<void **>(&d_p1), p1_cnt * sizeof(uint32_t));
        if (st.ok()) st = gpu::memcpy_h2d(d_p1, h_p1, p1_cnt * sizeof(uint32_t), stream);
    } else if (pass_width == 2u) {
        st = gpu::alloc_device(reinterpret_cast<void **>(&d_p2), hdr_cnt * sizeof(gf2_pass2_row));
        if (st.ok()) st = gpu::memcpy_h2d(d_p2, h_p2, hdr_cnt * sizeof(gf2_pass2_row), stream);
    } else {
        st = gpu::alloc_device(reinterpret_cast<void **>(&d_p4), hdr_cnt * sizeof(gf2_pass4_row));
        if (st.ok()) st = gpu::memcpy_h2d(d_p4, h_p4, hdr_cnt * sizeof(gf2_pass4_row), stream);
    }
    if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_idx), nnz * sizeof(uint16_t));
    if (st.ok()) st = gpu::memcpy_h2d(d_idx, h_idx, nnz * sizeof(uint16_t), stream);
    if (st.ok()) st = gpu::stream_sync(stream);
    free_host();
    if (!st.ok()) return st;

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

}  // namespace

size_t gf2_lanczos_gpu_host_bytes(uint32_t nrows, uint32_t ncols) noexcept {
    if (ncols <= 1024u) return gf2_lanczos_bytes(nrows, ncols);
    const size_t cwords = (size_t(ncols) + 63u) / 64u;
    const size_t rwords = (size_t(nrows) + 63u) / 64u;
    // 256 candidate rows (mat + amat) + 65536-entry chunk buffer (1 MB) + alignment headroom
    return 256u * (cwords + rwords) * sizeof(uint64_t) + (1u << 20) + 65536u;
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

    // Choose SpMV layout mode, subwarp width, & cache streaming policy automatically
    const double avg_w = sr ? (double(nnz) / double(sr)) : 0.0;
    gf2_spmv_mode mode = gp.spmv_mode;
    if (mode == gf2_spmv_mode::auto_select) {
        if (n < 16384u) {
            mode = gf2_spmv_mode::flat32;
        } else if (info.l2_cache_bytes >= (48u << 20) && n > 262144u) {
            mode = gf2_spmv_mode::strip256k;  // 4 MB v_base fits easily in 72 MB L2 (e.g. RTX 4090) with 2x fewer passes
        } else {
            mode = gf2_spmv_mode::strip128k;  // 2 MB v_base optimal for 2-4 MB L2 + 32 MB MALL (e.g. Radeon 8060S)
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
        const uint64_t working = uint64_t(nnz) * 8ull + uint64_t(n + sr) * 16ull;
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
            if (pass_w == 4u && w_per_pass >= 10.0) return 8u;  // s256k on >=48 MB L2 (sm_89): sub=8 beats sub=4 on 500K & 1M
            return 4u;  // empirically beats sub=8 by 5-10% across 67K..1M on s128k (64 rows/blk, 2 shfl steps)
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
    uint32_t *d_heavy_cols = nullptr;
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
        gpu::free_device(d_heavy_cols);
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

    // Split heavy sparse prefix rows (deg > 512, sorted descending by filter.cpp) into chunked 256T blocks
    // so monster small-prime rows (e.g. 5K..100K+ nnz in GNFS) never stall 39/40 CUs on 4-lane subwarps!
    constexpr uint32_t kHeavyRowThresh = 512u;
    constexpr uint32_t kHeavyChunkNnz = 2048u;
    uint32_t heavy_rows = 0u;
    uint32_t heavy_multi_rows = 0u;
    uint32_t heavy_num_chunks = 0u;
    size_t heavy_nnz = 0u;
    while (heavy_rows < sr && (M.row_ptr[heavy_rows + 1u] - M.row_ptr[heavy_rows]) > kHeavyRowThresh) {
        const uint32_t deg = M.row_ptr[heavy_rows + 1u] - M.row_ptr[heavy_rows];
        const uint32_t nc = (deg + kHeavyChunkNnz - 1u) / kHeavyChunkNnz;
        heavy_num_chunks += nc;
        if (nc > 1u) heavy_multi_rows = heavy_rows + 1u;
        ++heavy_rows;
    }
    if (heavy_rows > 0u) {
        heavy_nnz = M.row_ptr[heavy_rows];
        gf2_heavy_chunk *h_chunks = nullptr;
        if (st.ok()) st = gpu::alloc_host_pinned(reinterpret_cast<void **>(&h_chunks), size_t(heavy_num_chunks) * sizeof(gf2_heavy_chunk));
        if (st.ok()) {
            uint32_t ci = 0u;
            for (uint32_t hr = 0u; hr < heavy_rows; ++hr) {
                const uint32_t rbeg = M.row_ptr[hr];
                const uint32_t rend = M.row_ptr[hr + 1u];
                const uint32_t is_m = ((rend - rbeg) > kHeavyChunkNnz) ? 1u : 0u;
                for (uint32_t p = rbeg; p < rend; p += kHeavyChunkNnz) {
                    const uint32_t pe = (p + kHeavyChunkNnz < rend) ? (p + kHeavyChunkNnz) : rend;
                    h_chunks[ci++] = {hr, p, pe, is_m};
                }
            }
            st = gpu::alloc_device(reinterpret_cast<void **>(&d_heavy_chunks), size_t(heavy_num_chunks) * sizeof(gf2_heavy_chunk));
            if (st.ok()) st = gpu::memcpy_h2d(d_heavy_chunks, h_chunks, size_t(heavy_num_chunks) * sizeof(gf2_heavy_chunk), stream);
            if (st.ok()) st = gpu::alloc_device(reinterpret_cast<void **>(&d_heavy_cols), heavy_nnz * sizeof(uint32_t));
            if (st.ok()) st = gpu::memcpy_h2d(d_heavy_cols, M.row_cols, heavy_nnz * sizeof(uint32_t), stream);
            if (st.ok()) st = gpu::stream_sync(stream);
        }
        gpu::free_host_pinned(h_chunks);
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

    if (gstats) {
        gstats->device = info;
        gstats->used_gpu = true;
        gstats->subwarp_width = use_striped ? csr_s.subwarp_w : flat_subw;
        gstats->active_mode = use_striped ? mode : gf2_spmv_mode::flat32;
        gstats->used_stream_indices = use_striped ? false : stream_idx;
    }

    // Upload remaining matrix arrays once
    if (dr > 0u) st = gpu::memcpy_h2d(d_dense_cols, M.dense_cols, size_t(n) * sizeof(uint64_t), stream);
    if (!use_striped) {
        if (st.ok() && sr > 0u) st = gpu::memcpy_h2d(d_row_ptr, M.row_ptr, size_t(sr + 1u) * sizeof(uint32_t), stream);
        if (st.ok() && nnz > 0u) st = gpu::memcpy_h2d(d_row_cols, M.row_cols, nnz * sizeof(uint32_t), stream);
        if (st.ok()) st = gpu::memcpy_h2d(d_col_ptr, M.col_ptr, size_t(n + 1u) * sizeof(uint32_t), stream);
        if (st.ok() && nnz > 0u) st = gpu::memcpy_h2d(d_col_rows, M.col_rows, nnz * sizeof(uint32_t), stream);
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
    mdev.d_heavy_cols = d_heavy_cols;
    mdev.csr_s = csr_s;
    mdev.csc_s = csc_s;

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
