// SPDX-License-Identifier: LGPL-3.0-or-later
// AVX-512 BW/VL kernels for GNFS bucket lattice sieve:
//   - 64-points/cycle two-sided survivor scan with coprime even-j masking
//   - 64-bytes/cycle uniform-row add & tiny-prime pattern presieve
// Zero heap allocation, zero TLS (contract 01).
#include "factor/gnfs/sieve_simd.hpp"
#include <immintrin.h>

namespace sbn4::factor::gnfs {

uint32_t gnfs_scan_survivors_avx512(const uint8_t *rat_acc, const uint8_t *rat_thresh, const uint8_t *alg_acc,
                                    const uint8_t *alg_thresh, uint32_t W, uint32_t j_beg, uint32_t rows_in_reg,
                                    uint16_t *surv_offs, uint32_t max_surv) noexcept {
    uint32_t n_surv = 0;
    const uint32_t i_half = W >> 1;

    for (uint32_t r = 0; r < rows_in_reg && n_surv < max_surv; ++r) {
        const uint32_t j = j_beg + r;
        const uint32_t row_off = r * W;
        if (j == 0) {
            const uint32_t off = row_off + i_half + 1u;
            if (rat_acc[off] >= rat_thresh[off] && alg_acc[off] >= alg_thresh[off]) {
                surv_offs[n_surv++] = uint16_t(off);
            }
            continue;
        }
        // On even j, only odd x (odd i, since i_half is even) can have gcd(i, j) == 1!
        const uint64_t coprime_mask = (j & 1u) ? ~uint64_t(0) : 0xAAAAAAAAAAAAAAAAull;
        const uint8_t *ra = rat_acc + row_off;
        const uint8_t *rt = rat_thresh + row_off;
        const uint8_t *aa = alg_acc + row_off;
        const uint8_t *at = alg_thresh + row_off;

        for (uint32_t x = 0; x < W; x += 64u) {
            const __m512i vr = _mm512_loadu_si512(reinterpret_cast<const void *>(ra + x));
            const __m512i vrt = _mm512_loadu_si512(reinterpret_cast<const void *>(rt + x));
            const __mmask64 mr = _mm512_cmpge_epu8_mask(vr, vrt);
            uint64_t m = uint64_t(mr) & coprime_mask;
            if (__builtin_expect(m != 0, 0)) {
                const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void *>(aa + x));
                const __m512i vat = _mm512_loadu_si512(reinterpret_cast<const void *>(at + x));
                m &= uint64_t(_mm512_cmpge_epu8_mask(va, vat));
                while (m) {
                    const uint32_t bit = uint32_t(__builtin_ctzll(m));
                    surv_offs[n_surv++] = uint16_t(row_off + x + bit);
                    if (n_surv == max_surv) return n_surv;
                    m &= m - 1ull;
                }
            }
        }
    }
    return n_surv;
}

void gnfs_add_const_row_avx512(uint8_t *row, uint32_t W, uint8_t lp) noexcept {
    const __m512i vlp = _mm512_set1_epi8(char(lp));
    for (uint32_t x = 0; x < W; x += 64u) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void *>(row + x));
        v = _mm512_add_epi8(v, vlp);
        _mm512_storeu_si512(reinterpret_cast<void *>(row + x), v);
    }
}

void gnfs_add_pattern_row_avx512(uint8_t *row, uint32_t W, const uint8_t *pat, uint32_t p, uint32_t cur_x) noexcept {
    // `pat[0 .. p + 64)` stores lp at offsets 0, p, 2p, ... (and 0 elsewhere).
    // Starting at index `off = (p - cur_x) % p` into `pat` aligns the first hit with `cur_x`!
    uint32_t off = cur_x ? (p - cur_x) : 0u;
    const uint32_t step = 64u % p;
    for (uint32_t x = 0; x < W; x += 64u) {
        const __m512i vp = _mm512_loadu_si512(reinterpret_cast<const void *>(pat + off));
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void *>(row + x));
        v = _mm512_add_epi8(v, vp);
        _mm512_storeu_si512(reinterpret_cast<void *>(row + x), v);
        off += step;
        if (off >= p) off -= p;
    }
}

}  // namespace sbn4::factor::gnfs
