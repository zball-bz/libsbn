// SPDX-License-Identifier: LGPL-3.0-or-later
// AVX-512BW/VL hot kernels for SIQS (compiled with -O3 in config/sources.json).
// Zero heap allocation, zero TLS (contract 01).
#include "factor/avx512/siqs_avx512.hpp"
#include <cstring>
#include <immintrin.h>

namespace sbn4::factor::siqs_avx512 {

namespace {

inline constexpr uint32_t kBlockSize = 32768u;
inline constexpr uint32_t kBlockShift = 15u;
inline constexpr uint32_t kBlockMask = kBlockSize - 1u;
inline constexpr uint32_t kMaxCursorBlocks = 128u;

// 3-instruction 16-lane Gray-code root update:
//   add_delta == true:  sum = vr + vd; wrap = signed(sum >= vp); return wrap ? sum - vp : sum
//     Active lane: 0 <= r, d < p < 2^30 => 0 <= sum < 2^31 (non-negative signed int32).
//     Disabled lane: r = 0xffffffff (-1 signed), d = 0, p > 0 => signed(-1 >= p) is FALSE => stays 0xffffffff.
//   add_delta == false: borrow = unsigned(vr < vd); return (borrow ? vr + vp : vr) - vd
//     Disabled lane: unsigned(0xffffffff < 0) is FALSE => 0xffffffff - 0 stays 0xffffffff.
template <bool AddDelta>
[[gnu::always_inline]] inline __m512i step_roots_16(__m512i vr, __m512i vp, __m512i vd) noexcept {
    if constexpr (AddDelta) {
        const __m512i sum = _mm512_add_epi32(vr, vd);
        const __mmask16 wrap = _mm512_cmpge_epi32_mask(sum, vp);
        return _mm512_mask_sub_epi32(sum, wrap, sum, vp);
    } else {
        const __mmask16 borrow = _mm512_cmplt_epu32_mask(vr, vd);
        return _mm512_sub_epi32(_mm512_mask_add_epi32(vr, borrow, vr, vp), vd);
    }
}

// Branchless single sieve step using dummy sink byte at sieve[kBlockSize] (caller allocates kBlockSize + 64).
[[gnu::always_inline]] inline void branchless_step(uint8_t *__restrict sieve, uint32_t &r, uint32_t p,
                                                   uint8_t lp) noexcept {
    const bool hit = r < kBlockSize;
    sieve[hit ? r : kBlockSize] += lp;
    r += hit ? p : 0u;
}

}  // namespace

void update_small_roots(uint32_t *soln1, uint32_t *soln2, const uint32_t *primes, const uint32_t *delta, uint32_t lo,
                        uint32_t hi, bool add_delta) noexcept {
    if (lo >= hi) return;
    uint32_t i = lo;
    if (add_delta) {
        for (; i + 16u <= hi; i += 16u) {
            const __m512i vp = _mm512_loadu_si512(primes + i);
            const __m512i vd = _mm512_loadu_si512(delta + i);
            _mm512_storeu_si512(soln1 + i, step_roots_16<true>(_mm512_loadu_si512(soln1 + i), vp, vd));
            _mm512_storeu_si512(soln2 + i, step_roots_16<true>(_mm512_loadu_si512(soln2 + i), vp, vd));
        }
    } else {
        for (; i + 16u <= hi; i += 16u) {
            const __m512i vp = _mm512_loadu_si512(primes + i);
            const __m512i vd = _mm512_loadu_si512(delta + i);
            _mm512_storeu_si512(soln1 + i, step_roots_16<false>(_mm512_loadu_si512(soln1 + i), vp, vd));
            _mm512_storeu_si512(soln2 + i, step_roots_16<false>(_mm512_loadu_si512(soln2 + i), vp, vd));
        }
    }
    for (; i < hi; ++i) {
        const uint32_t d = delta[i];
        if (d == 0u) continue;
        const uint32_t p = primes[i];
        uint32_t r1 = soln1[i];
        uint32_t r2 = soln2[i];
        if (add_delta) {
            r1 += d;
            if (r1 >= p) r1 -= p;
            r2 += d;
            if (r2 >= p) r2 -= p;
        } else {
            r1 = r1 >= d ? (r1 - d) : (r1 + p - d);
            r2 = r2 >= d ? (r2 - d) : (r2 + p - d);
        }
        soln1[i] = r1;
        soln2[i] = r2;
    }
}

void resieve_small_u32(uint32_t u_pos, uint32_t lo, uint32_t hi, const uint32_t *soln1, const uint32_t *soln2,
                       const uint32_t *primes, const uint32_t *pinv32, const uint32_t *qmax32, uint32_t *out_fb,
                       uint16_t &out_cnt, uint16_t max_cnt) noexcept {
    if (lo >= hi) return;
    // Exact 32-bit Granlund-Montgomery Hensel divisibility:
    //   d = u_pos + p - soln in [1, 2*M + p] < 2^32.
    //   p | d  <=>  uint32_t(d * pinv32 - 1) < floor(0xffffffff / p).
    // Disabled lanes (p | k) have qmax32 == 0, where unsigned `(q - 1) < 0` is identically false.
    const __m512i v_u = _mm512_set1_epi32(int32_t(u_pos));
    const __m512i v_one = _mm512_set1_epi32(1);

    uint32_t i = lo;
    for (; i + 16u <= hi; i += 16u) {
        const __m512i vp = _mm512_loadu_si512(primes + i);
        const __m512i vup = _mm512_add_epi32(v_u, vp);
        const __m512i vd1 = _mm512_sub_epi32(vup, _mm512_loadu_si512(soln1 + i));
        const __m512i vd2 = _mm512_sub_epi32(vup, _mm512_loadu_si512(soln2 + i));
        const __m512i vinv = _mm512_loadu_si512(pinv32 + i);
        const __m512i vqm = _mm512_loadu_si512(qmax32 + i);

        const __m512i q1 = _mm512_mullo_epi32(vd1, vinv);
        const __m512i q2 = _mm512_mullo_epi32(vd2, vinv);
        const __m512i qmin_m1 = _mm512_sub_epi32(_mm512_min_epu32(q1, q2), v_one);
        uint32_t hit = uint32_t(_mm512_cmplt_epu32_mask(qmin_m1, vqm));
        while (hit) {
            const uint32_t lane = unsigned(__builtin_ctz(hit));
            hit &= hit - 1u;
            if (out_cnt < max_cnt) out_fb[out_cnt++] = i + lane;
        }
    }
    for (; i < hi; ++i) {
        const uint32_t qm = qmax32[i];
        if (qm == 0u) continue;
        const uint32_t up = u_pos + primes[i];
        const uint32_t inv = pinv32[i];
        const uint32_t q1 = (up - soln1[i]) * inv;
        const uint32_t q2 = (up - soln2[i]) * inv;
        const uint32_t qmin = q1 < q2 ? q1 : q2;
        if (uint32_t(qmin - 1u) < qm) {
            if (out_cnt < max_cnt) out_fb[out_cnt++] = i;
        }
    }
}

void update_and_pack_med_roots(uint32_t *soln1, uint32_t *soln2, const uint32_t *primes, const uint32_t *delta,
                               uint16_t *run1_16, uint16_t *run2_16, uint32_t lo, uint32_t hi, bool do_update,
                               bool add_delta) noexcept {
    if (lo >= hi) return;
    const __m512i v_cap = _mm512_set1_epi32(int32_t(kDisabledMedRoot));

    uint32_t i = lo;
    if (do_update) {
        if (add_delta) {
            for (; i + 16u <= hi; i += 16u) {
                const __m512i vp = _mm512_loadu_si512(primes + i);
                const __m512i vd = _mm512_loadu_si512(delta + i);
                __m512i r1 = step_roots_16<true>(_mm512_loadu_si512(soln1 + i), vp, vd);
                __m512i r2 = step_roots_16<true>(_mm512_loadu_si512(soln2 + i), vp, vd);
                _mm512_storeu_si512(soln1 + i, r1);
                _mm512_storeu_si512(soln2 + i, r2);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(run1_16 + i),
                                    _mm512_cvtepi32_epi16(_mm512_min_epu32(r1, v_cap)));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(run2_16 + i),
                                    _mm512_cvtepi32_epi16(_mm512_min_epu32(r2, v_cap)));
            }
        } else {
            for (; i + 16u <= hi; i += 16u) {
                const __m512i vp = _mm512_loadu_si512(primes + i);
                const __m512i vd = _mm512_loadu_si512(delta + i);
                __m512i r1 = step_roots_16<false>(_mm512_loadu_si512(soln1 + i), vp, vd);
                __m512i r2 = step_roots_16<false>(_mm512_loadu_si512(soln2 + i), vp, vd);
                _mm512_storeu_si512(soln1 + i, r1);
                _mm512_storeu_si512(soln2 + i, r2);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(run1_16 + i),
                                    _mm512_cvtepi32_epi16(_mm512_min_epu32(r1, v_cap)));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(run2_16 + i),
                                    _mm512_cvtepi32_epi16(_mm512_min_epu32(r2, v_cap)));
            }
        }
        for (; i < hi; ++i) {
            const uint32_t p = primes[i];
            const uint32_t d = delta[i];
            uint32_t r1 = soln1[i];
            uint32_t r2 = soln2[i];
            if (d != 0u) {
                if (add_delta) {
                    r1 += d;
                    if (r1 >= p) r1 -= p;
                    r2 += d;
                    if (r2 >= p) r2 -= p;
                } else {
                    r1 = r1 >= d ? (r1 - d) : (r1 + p - d);
                    r2 = r2 >= d ? (r2 - d) : (r2 + p - d);
                }
                soln1[i] = r1;
                soln2[i] = r2;
            }
            run1_16[i] = uint16_t(r1 < kDisabledMedRoot ? r1 : kDisabledMedRoot);
            run2_16[i] = uint16_t(r2 < kDisabledMedRoot ? r2 : kDisabledMedRoot);
        }
    } else {
        for (; i + 16u <= hi; i += 16u) {
            const __m512i r1 = _mm512_loadu_si512(soln1 + i);
            const __m512i r2 = _mm512_loadu_si512(soln2 + i);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(run1_16 + i),
                                _mm512_cvtepi32_epi16(_mm512_min_epu32(r1, v_cap)));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(run2_16 + i),
                                _mm512_cvtepi32_epi16(_mm512_min_epu32(r2, v_cap)));
        }
        for (; i < hi; ++i) {
            const uint32_t r1 = soln1[i];
            const uint32_t r2 = soln2[i];
            run1_16[i] = uint16_t(r1 < kDisabledMedRoot ? r1 : kDisabledMedRoot);
            run2_16[i] = uint16_t(r2 < kDisabledMedRoot ? r2 : kDisabledMedRoot);
        }
    }
}

namespace {

// Multi-hit path (primes < total_len): ~70% of large-prime bucket writes at 80d-100d.
// Split by log_split (loop-invariant hi_mask), batched 64-prime AVX-512 root update followed by
// zero-tzcnt, zero-STLF, zero-per-hit-bounds-check scatter (safe since p >= 32768 hits each block <= 2x/prime).
template <bool DoUpdate, bool AddDelta>
[[gnu::noinline]] void scatter_multi_impl(uint32_t *__restrict soln1, uint32_t *__restrict soln2,
                                          const uint32_t *__restrict primes, const uint32_t *__restrict delta,
                                          uint32_t hi_mask, uint32_t slice_base, uint32_t i_lo, uint32_t i_hi,
                                          uint32_t total_len, uint32_t bucket_cap, uint32_t *__restrict slen,
                                          uint32_t *__restrict sdata) noexcept {
    const uint32_t nb = total_len >> kBlockShift;
    const uint32_t nb_clamped = nb <= kMaxCursorBlocks ? nb : kMaxCursorBlocks;
    const uint32_t safe_cap = bucket_cap >= 128u ? (bucket_cap - 128u) : 0u;
    uint32_t *bcur[kMaxCursorBlocks];
    uint32_t *safe_end[kMaxCursorBlocks];
    uint32_t *hard_end[kMaxCursorBlocks];
    for (uint32_t b = 0; b < nb_clamped; ++b) {
        uint32_t *base = sdata + size_t(b) * bucket_cap;
        bcur[b] = base + slen[b];
        safe_end[b] = base + safe_cap;
        hard_end[b] = base + bucket_cap;
    }

    auto emit_multi_checked = [&](uint32_t pos, uint32_t p, uint32_t hdr) __attribute__((always_inline)) noexcept {
        while (pos < total_len) {
            const uint32_t blk = pos >> kBlockShift;
            uint32_t *dst = bcur[blk];
            if (__builtin_expect(dst < hard_end[blk], 1)) {
                *dst = (pos & kBlockMask) | hdr;
                bcur[blk] = dst + 1;
            }
            pos += p;
        }
    };

    auto step_scalar = [&](uint32_t idx) __attribute__((always_inline)) noexcept {
        const uint32_t p = primes[idx];
        uint32_t r1 = soln1[idx];
        uint32_t r2 = soln2[idx];
        if constexpr (DoUpdate) {
            const uint32_t d = delta[idx];
            if (d != 0u) {
                if constexpr (AddDelta) {
                    r1 += d;
                    if (r1 >= p) r1 -= p;
                    r2 += d;
                    if (r2 >= p) r2 -= p;
                } else {
                    r1 = r1 >= d ? (r1 - d) : (r1 + p - d);
                    r2 = r2 >= d ? (r2 - d) : (r2 + p - d);
                }
                soln1[idx] = r1;
                soln2[idx] = r2;
            }
        }
        const uint32_t hdr = hi_mask | ((idx - slice_base) << 16u);
        emit_multi_checked(r1, p, hdr);
        emit_multi_checked(r2, p, hdr);
    };

    uint32_t i = i_lo;
    while (i < i_hi && (i & 15u) != 0u) {
        step_scalar(i);
        ++i;
    }

    if (i + 64u <= i_hi && safe_cap > 0u) {
        for (uint32_t b = 0; b < nb_clamped; ++b) {
            if (__builtin_expect(bcur[b] > safe_end[b], 0)) bcur[b] = safe_end[b];
        }

        for (; i + 64u <= i_hi; i += 64u) {
            if constexpr (DoUpdate) {
                // Phase 1: pure AVX-512 root update for 64 primes (256B sequential -> drains store buffer before reads!)
                for (uint32_t k = 0; k < 64u; k += 16u) {
                    const __m512i vp = _mm512_load_si512(primes + i + k);
                    const __m512i vd = _mm512_load_si512(delta + i + k);
                    const __m512i r1 = step_roots_16<AddDelta>(_mm512_load_si512(soln1 + i + k), vp, vd);
                    const __m512i r2 = step_roots_16<AddDelta>(_mm512_load_si512(soln2 + i + k), vp, vd);
                    _mm512_store_si512(soln1 + i + k, r1);
                    _mm512_store_si512(soln2 + i + k, r2);
                }
            }
            // Phase 2: tight branchless-cursor scatter (no tzcnt, no log_split, no per-hit bend check!)
            uint32_t hdr = hi_mask | ((i - slice_base) << 16u);
            for (uint32_t k = 0; k < 64u; ++k, hdr += 0x10000u) {
                const uint32_t idx = i + k;
                uint32_t r1 = soln1[idx];
                if (__builtin_expect(r1 >= total_len, 0)) continue;  // skips disabled A/k lanes (0xffffffff)
                uint32_t r2 = soln2[idx];
                const uint32_t p = primes[idx];
                do {
                    const uint32_t blk = r1 >> kBlockShift;
                    uint32_t *dst = bcur[blk];
                    *dst = (r1 & kBlockMask) | hdr;
                    bcur[blk] = dst + 1;
                    r1 += p;
                } while (r1 < total_len);
                do {
                    const uint32_t blk = r2 >> kBlockShift;
                    uint32_t *dst = bcur[blk];
                    *dst = (r2 & kBlockMask) | hdr;
                    bcur[blk] = dst + 1;
                    r2 += p;
                } while (r2 < total_len);
            }
            for (uint32_t b = 0; b < nb_clamped; ++b) {
                if (__builtin_expect(bcur[b] > safe_end[b], 0)) bcur[b] = safe_end[b];
            }
        }
    }

    for (; i < i_hi; ++i) step_scalar(i);

    for (uint32_t b = 0; b < nb_clamped; ++b) {
        slen[b] = uint32_t(bcur[b] - (sdata + size_t(b) * bucket_cap));
    }
}

// Ultra-fast SingleHitOnly path (primes >= total_len, 75-95% of large FB):
// Batched 64-prime AVX-512 root update + vpcompressd hit compaction + branchless 4x-unrolled cursor scatter!
// Zero STLF stalls, zero tzcnt chains, zero per-hit bounds checks, zero logp[] reads!
template <bool DoUpdate, bool AddDelta>
[[gnu::noinline]] void scatter_single_vpcompress_impl(uint32_t *__restrict soln1, uint32_t *__restrict soln2,
                                                      const uint32_t *__restrict primes,
                                                      const uint32_t *__restrict delta, uint32_t hi_mask,
                                                      uint32_t slice_base, uint32_t i_lo, uint32_t i_hi,
                                                      uint32_t total_len, uint32_t bucket_cap,
                                                      uint32_t *__restrict slen, uint32_t *__restrict sdata) noexcept {
    const uint32_t nb = total_len >> kBlockShift;
    const uint32_t nb_clamped = nb <= kMaxCursorBlocks ? nb : kMaxCursorBlocks;
    const uint32_t safe_cap = bucket_cap >= 128u ? (bucket_cap - 128u) : 0u;
    uint32_t *bcur[kMaxCursorBlocks];
    uint32_t *safe_end[kMaxCursorBlocks];
    uint32_t *hard_end[kMaxCursorBlocks];
    for (uint32_t b = 0; b < nb_clamped; ++b) {
        uint32_t *base = sdata + size_t(b) * bucket_cap;
        bcur[b] = base + slen[b];
        safe_end[b] = base + safe_cap;
        hard_end[b] = base + bucket_cap;
    }

    auto step_scalar = [&](uint32_t idx) __attribute__((always_inline)) noexcept {
        uint32_t r1 = soln1[idx];
        uint32_t r2 = soln2[idx];
        if constexpr (DoUpdate) {
            const uint32_t p = primes[idx];
            const uint32_t d = delta[idx];
            if (d != 0u) {
                if constexpr (AddDelta) {
                    r1 += d;
                    if (r1 >= p) r1 -= p;
                    r2 += d;
                    if (r2 >= p) r2 -= p;
                } else {
                    r1 = r1 >= d ? (r1 - d) : (r1 + p - d);
                    r2 = r2 >= d ? (r2 - d) : (r2 + p - d);
                }
                soln1[idx] = r1;
                soln2[idx] = r2;
            }
        }
        const uint32_t hdr = hi_mask | ((idx - slice_base) << 16u);
        if (r1 < total_len) {
            const uint32_t blk = r1 >> kBlockShift;
            uint32_t *dst = bcur[blk];
            if (__builtin_expect(dst < hard_end[blk], 1)) {
                *dst = (r1 & kBlockMask) | hdr;
                bcur[blk] = dst + 1;
            }
        }
        if (r2 < total_len) {
            const uint32_t blk = r2 >> kBlockShift;
            uint32_t *dst = bcur[blk];
            if (__builtin_expect(dst < hard_end[blk], 1)) {
                *dst = (r2 & kBlockMask) | hdr;
                bcur[blk] = dst + 1;
            }
        }
    };

    uint32_t i = i_lo;
    while (i < i_hi && (i & 15u) != 0u) {
        step_scalar(i);
        ++i;
    }

    if (i + 16u <= i_hi && safe_cap > 0u) {
        const __m512i v_tot = _mm512_set1_epi32(int32_t(total_len));
        const __m512i v_mask = _mm512_set1_epi32(int32_t(kBlockMask));
        const __m512i v_lane_hdr =
            _mm512_set_epi32(15 << 16, 14 << 16, 13 << 16, 12 << 16, 11 << 16, 10 << 16, 9 << 16, 8 << 16, 7 << 16,
                             6 << 16, 5 << 16, 4 << 16, 3 << 16, 2 << 16, 1 << 16, 0);
        const __m512i v_step16 = _mm512_set1_epi32(16 << 16);
        __m512i v_hdr = _mm512_add_epi32(_mm512_set1_epi32(int32_t(((i - slice_base) << 16u) | hi_mask)), v_lane_hdr);

        alignas(64) uint32_t ents[128];
        alignas(64) uint32_t blks[128];

        // Ensure all cursors start <= safe_end before entering zero-check batched loops
        for (uint32_t b = 0; b < nb_clamped; ++b) {
            if (__builtin_expect(bcur[b] > safe_end[b], 0)) bcur[b] = safe_end[b];
        }

        auto compress_16 = [&](uint32_t idx, uint32_t &n) __attribute__((always_inline)) noexcept {
            __m512i r1 = _mm512_load_si512(soln1 + idx);
            __m512i r2 = _mm512_load_si512(soln2 + idx);
            if constexpr (DoUpdate) {
                const __m512i vp = _mm512_load_si512(primes + idx);
                const __m512i vd = _mm512_load_si512(delta + idx);
                r1 = step_roots_16<AddDelta>(r1, vp, vd);
                r2 = step_roots_16<AddDelta>(r2, vp, vd);
                _mm512_store_si512(soln1 + idx, r1);
                _mm512_store_si512(soln2 + idx, r2);
            }
            const __mmask16 k1 = _mm512_cmplt_epu32_mask(r1, v_tot);
            if (k1) {
                // 0xEA = (r1 & kBlockMask) | v_hdr in 1 vpternlogd instruction
                const __m512i e1 = _mm512_ternarylogic_epi32(r1, v_mask, v_hdr, 0xEA);
                const __m512i b1 = _mm512_srli_epi32(r1, kBlockShift);
                _mm512_mask_compressstoreu_epi32(ents + n, k1, e1);
                _mm512_mask_compressstoreu_epi32(blks + n, k1, b1);
                n += uint32_t(__builtin_popcount(uint32_t(k1)));
            }
            const __mmask16 k2 = _mm512_cmplt_epu32_mask(r2, v_tot);
            if (k2) {
                const __m512i e2 = _mm512_ternarylogic_epi32(r2, v_mask, v_hdr, 0xEA);
                const __m512i b2 = _mm512_srli_epi32(r2, kBlockShift);
                _mm512_mask_compressstoreu_epi32(ents + n, k2, e2);
                _mm512_mask_compressstoreu_epi32(blks + n, k2, b2);
                n += uint32_t(__builtin_popcount(uint32_t(k2)));
            }
            v_hdr = _mm512_add_epi32(v_hdr, v_step16);
        };

        auto drain_batch = [&](uint32_t n) __attribute__((always_inline)) noexcept {
            uint32_t k = 0;
            for (; k + 4u <= n; k += 4u) {
                const uint32_t b0 = blks[k];
                uint32_t *d0 = bcur[b0];
                *d0 = ents[k];
                bcur[b0] = d0 + 1;

                const uint32_t b1 = blks[k + 1u];
                uint32_t *d1 = bcur[b1];
                *d1 = ents[k + 1u];
                bcur[b1] = d1 + 1;

                const uint32_t b2 = blks[k + 2u];
                uint32_t *d2 = bcur[b2];
                *d2 = ents[k + 2u];
                bcur[b2] = d2 + 1;

                const uint32_t b3 = blks[k + 3u];
                uint32_t *d3 = bcur[b3];
                *d3 = ents[k + 3u];
                bcur[b3] = d3 + 1;
            }
            for (; k < n; ++k) {
                const uint32_t b = blks[k];
                uint32_t *d = bcur[b];
                *d = ents[k];
                bcur[b] = d + 1;
            }
            for (uint32_t b = 0; b < nb_clamped; ++b) {
                if (__builtin_expect(bcur[b] > safe_end[b], 0)) bcur[b] = safe_end[b];
            }
        };

        for (; i + 64u <= i_hi; i += 64u) {
            uint32_t n = 0;
            compress_16(i, n);
            compress_16(i + 16u, n);
            compress_16(i + 32u, n);
            compress_16(i + 48u, n);
            if (n) drain_batch(n);
        }
        if (i + 16u <= i_hi) {
            uint32_t n = 0;
            for (; i + 16u <= i_hi; i += 16u) compress_16(i, n);
            if (n) drain_batch(n);
        }
    }

    for (; i < i_hi; ++i) step_scalar(i);

    for (uint32_t b = 0; b < nb_clamped; ++b) {
        slen[b] = uint32_t(bcur[b] - (sdata + size_t(b) * bucket_cap));
    }
}

}  // namespace

void update_and_scatter_slice(uint32_t *soln1, uint32_t *soln2, const uint32_t *primes, const uint32_t *delta,
                              uint32_t log_split, uint32_t i_lo, uint32_t i_hi, uint32_t total_len,
                              uint32_t bucket_cap, uint32_t *slen, uint32_t *sdata, bool do_update,
                              bool add_delta) noexcept {
    if (i_lo >= i_hi) return;
    // Split at first prime >= total_len so all primes >= total_len take the batched vpcompressd SingleHitOnly path!
    uint32_t split = i_lo;
    if (primes[i_lo] >= total_len) {
        split = i_lo;
    } else if (primes[i_hi - 1u] < total_len) {
        split = i_hi;
    } else {
        uint32_t lo = i_lo, hi = i_hi;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (primes[mid] < total_len)
                lo = mid + 1u;
            else
                hi = mid;
        }
        split = lo;
    }

    if (split > i_lo) {
        uint32_t mid_log = log_split;
        if (mid_log < i_lo) mid_log = i_lo;
        if (mid_log > split) mid_log = split;
        if (mid_log > i_lo) {
            if (!do_update)
                scatter_multi_impl<false, false>(soln1, soln2, primes, delta, 0u, i_lo, i_lo, mid_log, total_len,
                                                 bucket_cap, slen, sdata);
            else if (add_delta)
                scatter_multi_impl<true, true>(soln1, soln2, primes, delta, 0u, i_lo, i_lo, mid_log, total_len,
                                               bucket_cap, slen, sdata);
            else
                scatter_multi_impl<true, false>(soln1, soln2, primes, delta, 0u, i_lo, i_lo, mid_log, total_len,
                                                bucket_cap, slen, sdata);
        }
        if (split > mid_log) {
            if (!do_update)
                scatter_multi_impl<false, false>(soln1, soln2, primes, delta, 0x8000u, i_lo, mid_log, split, total_len,
                                                 bucket_cap, slen, sdata);
            else if (add_delta)
                scatter_multi_impl<true, true>(soln1, soln2, primes, delta, 0x8000u, i_lo, mid_log, split, total_len,
                                               bucket_cap, slen, sdata);
            else
                scatter_multi_impl<true, false>(soln1, soln2, primes, delta, 0x8000u, i_lo, mid_log, split, total_len,
                                                bucket_cap, slen, sdata);
        }
    }
    if (i_hi > split) {
        // Split [split, i_hi) at log_split so hi_mask is loop-invariant (0u then 0x8000u).
        uint32_t mid_log = log_split;
        if (mid_log < split) mid_log = split;
        if (mid_log > i_hi) mid_log = i_hi;
        if (mid_log > split) {
            if (!do_update)
                scatter_single_vpcompress_impl<false, false>(soln1, soln2, primes, delta, 0u, i_lo, split, mid_log,
                                                             total_len, bucket_cap, slen, sdata);
            else if (add_delta)
                scatter_single_vpcompress_impl<true, true>(soln1, soln2, primes, delta, 0u, i_lo, split, mid_log,
                                                           total_len, bucket_cap, slen, sdata);
            else
                scatter_single_vpcompress_impl<true, false>(soln1, soln2, primes, delta, 0u, i_lo, split, mid_log,
                                                            total_len, bucket_cap, slen, sdata);
        }
        if (i_hi > mid_log) {
            if (!do_update)
                scatter_single_vpcompress_impl<false, false>(soln1, soln2, primes, delta, 0x8000u, i_lo, mid_log, i_hi,
                                                             total_len, bucket_cap, slen, sdata);
            else if (add_delta)
                scatter_single_vpcompress_impl<true, true>(soln1, soln2, primes, delta, 0x8000u, i_lo, mid_log, i_hi,
                                                           total_len, bucket_cap, slen, sdata);
            else
                scatter_single_vpcompress_impl<true, false>(soln1, soln2, primes, delta, 0x8000u, i_lo, mid_log, i_hi,
                                                            total_len, bucket_cap, slen, sdata);
        }
    }
}

void sieve_med_block_32k(uint8_t *__restrict sieve, const uint32_t *__restrict primes, const uint8_t *__restrict logp,
                         uint16_t *__restrict run1_16, uint16_t *__restrict run2_16, uint32_t spv_end,
                         uint32_t med_end) noexcept {
    // Fast AVX-512 zero of 32 KB L1 block (64-byte aligned; caller provides kBlockSize + 64 bytes for dummy sink).
    const __m512i z = _mm512_setzero_si512();
    for (uint32_t off = 0; off < kBlockSize; off += 256u) {
        _mm512_store_si512(sieve + off, z);
        _mm512_store_si512(sieve + off + 64u, z);
        _mm512_store_si512(sieve + off + 128u, z);
        _mm512_store_si512(sieve + off + 192u, z);
    }

    uint32_t i = spv_end;

    // Tier 1: p < 4096 (8+ hits/root): 4x unrolled interleaved loop + 5 branchless cmov tail steps (zero tail mispredicts!)
    for (; i < med_end && primes[i] < 4096u; ++i) {
        uint32_t r1 = run1_16[i];
        if (__builtin_expect(r1 >= kBlockSize, 0)) continue;
        uint32_t r2 = run2_16[i];
        const uint32_t p = primes[i];
        const uint32_t p2 = p + p;
        const uint32_t p3 = p2 + p;
        const uint32_t p4 = p2 + p2;
        const uint8_t lp = logp[i];
        const uint32_t lim = kBlockSize - p4;

        while (r1 < lim && r2 < lim) {
            sieve[r1] += lp;
            sieve[r2] += lp;
            sieve[r1 + p] += lp;
            sieve[r2 + p] += lp;
            sieve[r1 + p2] += lp;
            sieve[r2 + p2] += lp;
            sieve[r1 + p3] += lp;
            sieve[r2 + p3] += lp;
            r1 += p4;
            r2 += p4;
        }
        // Invariant: |r1 - r2| < p and max(r1, r2) >= kBlockSize - 4*p => each root has <= 5 hits left.
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        run1_16[i] = uint16_t(r1 - kBlockSize);
        run2_16[i] = uint16_t(r2 - kBlockSize);
    }

    // Tier 2: 4096 <= p < 5462 (6..8 hits/root): 6 guaranteed hits + 2 branchless cmov steps (ZERO branches!)
    for (; i < med_end && primes[i] < 5462u; ++i) {
        uint32_t r1 = run1_16[i];
        if (__builtin_expect(r1 >= kBlockSize, 0)) continue;
        uint32_t r2 = run2_16[i];
        const uint32_t p = primes[i];
        const uint32_t p2 = p + p;
        const uint32_t p3 = p2 + p;
        const uint8_t lp = logp[i];
        sieve[r1] += lp;
        sieve[r2] += lp;
        sieve[r1 + p] += lp;
        sieve[r2 + p] += lp;
        sieve[r1 + p2] += lp;
        sieve[r2 + p2] += lp;
        r1 += p3;
        r2 += p3;
        sieve[r1] += lp;
        sieve[r2] += lp;
        sieve[r1 + p] += lp;
        sieve[r2 + p] += lp;
        sieve[r1 + p2] += lp;
        sieve[r2 + p2] += lp;
        r1 += p3;
        r2 += p3;
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        run1_16[i] = uint16_t(r1 - kBlockSize);
        run2_16[i] = uint16_t(r2 - kBlockSize);
    }

    // Tier 3: 5462 <= p < 8192 (4..6 hits/root): 4 guaranteed hits + 2 branchless cmov steps (ZERO branches!)
    for (; i < med_end && primes[i] < 8192u; ++i) {
        uint32_t r1 = run1_16[i];
        if (__builtin_expect(r1 >= kBlockSize, 0)) continue;
        uint32_t r2 = run2_16[i];
        const uint32_t p = primes[i];
        const uint32_t p2 = p + p;
        const uint32_t p3 = p2 + p;
        const uint32_t p4 = p2 + p2;
        const uint8_t lp = logp[i];
        sieve[r1] += lp;
        sieve[r2] += lp;
        sieve[r1 + p] += lp;
        sieve[r2 + p] += lp;
        sieve[r1 + p2] += lp;
        sieve[r2 + p2] += lp;
        sieve[r1 + p3] += lp;
        sieve[r2 + p3] += lp;
        r1 += p4;
        r2 += p4;
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        run1_16[i] = uint16_t(r1 - kBlockSize);
        run2_16[i] = uint16_t(r2 - kBlockSize);
    }

    // Tier 4: 8192 <= p < 10923 (3..4 hits/root): 3 guaranteed hits + 1 branchless cmov step (ZERO branches!)
    for (; i < med_end && primes[i] < 10923u; ++i) {
        uint32_t r1 = run1_16[i];
        if (__builtin_expect(r1 >= kBlockSize, 0)) continue;
        uint32_t r2 = run2_16[i];
        const uint32_t p = primes[i];
        const uint32_t p2 = p + p;
        const uint32_t p3 = p2 + p;
        const uint8_t lp = logp[i];
        sieve[r1] += lp;
        sieve[r2] += lp;
        sieve[r1 + p] += lp;
        sieve[r2 + p] += lp;
        sieve[r1 + p2] += lp;
        sieve[r2 + p2] += lp;
        r1 += p3;
        r2 += p3;
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        run1_16[i] = uint16_t(r1 - kBlockSize);
        run2_16[i] = uint16_t(r2 - kBlockSize);
    }

    // Tier 5: 10923 <= p < 16384 (2..3 hits/root): 2 guaranteed hits + 1 branchless cmov step (ZERO branches!)
    for (; i < med_end && primes[i] < 16384u; ++i) {
        uint32_t r1 = run1_16[i];
        if (__builtin_expect(r1 >= kBlockSize, 0)) continue;
        uint32_t r2 = run2_16[i];
        const uint32_t p = primes[i];
        const uint32_t p2 = p + p;
        const uint8_t lp = logp[i];
        sieve[r1] += lp;
        sieve[r2] += lp;
        sieve[r1 + p] += lp;
        sieve[r2 + p] += lp;
        r1 += p2;
        r2 += p2;
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        run1_16[i] = uint16_t(r1 - kBlockSize);
        run2_16[i] = uint16_t(r2 - kBlockSize);
    }

    // Tier 6: 16384 <= p < 32768 (1..2 hits/root): 1 guaranteed hit + 1 branchless cmov step (ZERO branches!)
    for (; i < med_end; ++i) {
        uint32_t r1 = run1_16[i];
        if (__builtin_expect(r1 >= kBlockSize, 0)) continue;
        uint32_t r2 = run2_16[i];
        const uint32_t p = primes[i];
        const uint8_t lp = logp[i];
        sieve[r1] += lp;
        r1 += p;
        sieve[r2] += lp;
        r2 += p;
        branchless_step(sieve, r1, p, lp);
        branchless_step(sieve, r2, p, lp);
        run1_16[i] = uint16_t(r1 - kBlockSize);
        run2_16[i] = uint16_t(r2 - kBlockSize);
    }
}

void sieve_large_bucket_32k(uint8_t *sieve, const uint32_t *bptr, uint32_t len, uint8_t base_log) noexcept {
    uint32_t k = 0;
    for (; k + 4u <= len; k += 4u) {
        const uint32_t e0 = bptr[k];
        const uint32_t e1 = bptr[k + 1u];
        const uint32_t e2 = bptr[k + 2u];
        const uint32_t e3 = bptr[k + 3u];
        sieve[e0 & kBlockMask] += uint8_t(base_log + ((e0 >> 15u) & 1u));
        sieve[e1 & kBlockMask] += uint8_t(base_log + ((e1 >> 15u) & 1u));
        sieve[e2 & kBlockMask] += uint8_t(base_log + ((e2 >> 15u) & 1u));
        sieve[e3 & kBlockMask] += uint8_t(base_log + ((e3 >> 15u) & 1u));
    }
    for (; k < len; ++k) {
        const uint32_t e = bptr[k];
        sieve[e & kBlockMask] += uint8_t(base_log + ((e >> 15u) & 1u));
    }
}

uint32_t scan_block_32k(const uint8_t *sieve, uint8_t thresh, uint16_t *reports, uint32_t max_reports) noexcept {
    const __m512i v_th = _mm512_set1_epi8(static_cast<char>(thresh));
    uint32_t nrep = 0;

    auto extract_64 = [&](uint32_t base, __m512i v) __attribute__((always_inline)) noexcept {
        uint64_t m = uint64_t(_mm512_cmpge_epu8_mask(v, v_th));
        while (m) {
            const uint32_t bit = unsigned(__builtin_ctzll(m));
            m &= m - 1ull;
            if (nrep < max_reports) reports[nrep++] = uint16_t(base + bit);
        }
    };

    for (uint32_t off = 0; off < kBlockSize; off += 256u) {
        const __m512i v0 = _mm512_load_si512(sieve + off);
        const __m512i v1 = _mm512_load_si512(sieve + off + 64u);
        const __m512i v2 = _mm512_load_si512(sieve + off + 128u);
        const __m512i v3 = _mm512_load_si512(sieve + off + 192u);
        const __m512i mx = _mm512_max_epu8(_mm512_max_epu8(v0, v1), _mm512_max_epu8(v2, v3));
        if (__builtin_expect(_mm512_cmpge_epu8_mask(mx, v_th) != 0, 0)) {
            extract_64(off, v0);
            extract_64(off + 64u, v1);
            extract_64(off + 128u, v2);
            extract_64(off + 192u, v3);
        }
    }
    return nrep;
}

void resieve_med_32k(uint16_t off, uint32_t spv_end, uint32_t med_end, const uint16_t *run1_16,
                     const uint16_t *run2_16, const uint16_t *pinv16, const uint16_t *qmax16_eff, uint32_t *out_fb,
                     uint16_t &out_cnt, uint16_t max_cnt) noexcept {
    if (spv_end >= med_end) return;
    // Exact 16-bit Hensel divisibility (Granlund & Montgomery Theorem 9.1):
    //   d = run + (32768 - off) in [1, 65516] for active primes p < 32768.
    //   p | d  <=>  1 <= uint16_t(d * pinv16) <= qmax  <=>  uint16_t(q - 1) < qmax.
    // Disabled lanes have qmax == 0, for which unsigned `(q - 1) < 0` is identically false.
    const __m512i v_c = _mm512_set1_epi16(static_cast<int16_t>(uint16_t(kBlockSize - off)));
    const __m512i v_one = _mm512_set1_epi16(1);

    uint32_t i = spv_end;
    for (; i + 32u <= med_end; i += 32u) {
        const __m512i vr1 = _mm512_loadu_si512(run1_16 + i);
        const __m512i vr2 = _mm512_loadu_si512(run2_16 + i);
        const __m512i vinv = _mm512_loadu_si512(pinv16 + i);
        const __m512i vqm = _mm512_loadu_si512(qmax16_eff + i);

        const __m512i q1 = _mm512_mullo_epi16(_mm512_add_epi16(vr1, v_c), vinv);
        const __m512i q2 = _mm512_mullo_epi16(_mm512_add_epi16(vr2, v_c), vinv);
        const __m512i qmin_m1 = _mm512_sub_epi16(_mm512_min_epu16(q1, q2), v_one);
        uint32_t hit = uint32_t(_mm512_cmplt_epu16_mask(qmin_m1, vqm));
        while (__builtin_expect(hit != 0u, 0)) {
            const uint32_t lane = unsigned(__builtin_ctz(hit));
            hit &= hit - 1u;
            if (out_cnt < max_cnt) out_fb[out_cnt++] = i + lane;
        }
    }

    const uint16_t c16 = uint16_t(kBlockSize - off);
    for (; i < med_end; ++i) {
        const uint16_t qm = qmax16_eff[i];
        if (qm == 0u) continue;
        const uint16_t inv = pinv16[i];
        const uint16_t q1 = uint16_t(uint16_t(run1_16[i] + c16) * inv);
        const uint16_t q2 = uint16_t(uint16_t(run2_16[i] + c16) * inv);
        const uint16_t qmin = q1 < q2 ? q1 : q2;
        if (uint16_t(qmin - 1u) < qm) {
            if (out_cnt < max_cnt) out_fb[out_cnt++] = i;
        }
    }
}

void resieve_large_bucket_32k(const uint32_t *__restrict bptr, uint32_t len, uint32_t s_base,
                              const uint16_t *__restrict reps, uint32_t chunk, const uint64_t *__restrict rbits,
                              uint32_t *__restrict hit_fb, uint16_t *__restrict hit_cnt, uint32_t max_hits) noexcept {
    if (len == 0u || chunk == 0u) return;

    auto push_hit = [&](uint32_t k_rep, uint32_t e) __attribute__((always_inline)) noexcept {
        uint16_t c = hit_cnt[k_rep];
        if (c < max_hits) {
            hit_fb[k_rep * max_hits + c] = s_base + (e >> 16u);
            hit_cnt[k_rep] = uint16_t(c + 1u);
        }
    };

    if (chunk == 1u) {
        const uint32_t r0 = reps[0];
        const __m512i v_mask = _mm512_set1_epi32(int32_t(kBlockMask));
        const __m512i v_r0 = _mm512_set1_epi32(int32_t(r0));
        uint32_t k = 0;
        for (; k + 16u <= len; k += 16u) {
            const __m512i ve = _mm512_loadu_si512(bptr + k);
            const __m512i vo = _mm512_and_si512(ve, v_mask);
            uint32_t m = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r0));
            while (__builtin_expect(m != 0u, 0)) {
                const uint32_t lane = unsigned(__builtin_ctz(m));
                m &= m - 1u;
                push_hit(0u, bptr[k + lane]);
            }
        }
        for (; k < len; ++k) {
            const uint32_t e = bptr[k];
            if ((e & kBlockMask) == r0) push_hit(0u, e);
        }
        return;
    }

    if (chunk == 2u) {
        const uint32_t r0 = reps[0], r1 = reps[1];
        const __m512i v_mask = _mm512_set1_epi32(int32_t(kBlockMask));
        const __m512i v_r0 = _mm512_set1_epi32(int32_t(r0));
        const __m512i v_r1 = _mm512_set1_epi32(int32_t(r1));
        uint32_t k = 0;
        for (; k + 16u <= len; k += 16u) {
            const __m512i ve = _mm512_loadu_si512(bptr + k);
            const __m512i vo = _mm512_and_si512(ve, v_mask);
            uint32_t m0 = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r0));
            uint32_t m1 = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r1));
            if (__builtin_expect((m0 | m1) != 0u, 0)) {
                while (m0) {
                    const uint32_t lane = unsigned(__builtin_ctz(m0));
                    m0 &= m0 - 1u;
                    push_hit(0u, bptr[k + lane]);
                }
                while (m1) {
                    const uint32_t lane = unsigned(__builtin_ctz(m1));
                    m1 &= m1 - 1u;
                    push_hit(1u, bptr[k + lane]);
                }
            }
        }
        for (; k < len; ++k) {
            const uint32_t e = bptr[k];
            const uint32_t off = e & kBlockMask;
            if (off == r0)
                push_hit(0u, e);
            else if (off == r1)
                push_hit(1u, e);
        }
        return;
    }

    if (chunk <= 4u) {
        const uint32_t r0 = reps[0];
        const uint32_t r1 = reps[1];
        const uint32_t r2 = reps[2];
        const uint32_t r3 = chunk == 4u ? reps[3] : 0xffffffffu;
        const __m512i v_mask = _mm512_set1_epi32(int32_t(kBlockMask));
        const __m512i v_r0 = _mm512_set1_epi32(int32_t(r0));
        const __m512i v_r1 = _mm512_set1_epi32(int32_t(r1));
        const __m512i v_r2 = _mm512_set1_epi32(int32_t(r2));
        const __m512i v_r3 = _mm512_set1_epi32(int32_t(r3));
        uint32_t k = 0;
        for (; k + 16u <= len; k += 16u) {
            const __m512i ve = _mm512_loadu_si512(bptr + k);
            const __m512i vo = _mm512_and_si512(ve, v_mask);
            uint32_t m0 = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r0));
            uint32_t m1 = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r1));
            uint32_t m2 = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r2));
            uint32_t m3 = uint32_t(_mm512_cmpeq_epi32_mask(vo, v_r3));
            if (__builtin_expect((m0 | m1 | m2 | m3) != 0u, 0)) {
                while (m0) {
                    const uint32_t lane = unsigned(__builtin_ctz(m0));
                    m0 &= m0 - 1u;
                    push_hit(0u, bptr[k + lane]);
                }
                while (m1) {
                    const uint32_t lane = unsigned(__builtin_ctz(m1));
                    m1 &= m1 - 1u;
                    push_hit(1u, bptr[k + lane]);
                }
                while (m2) {
                    const uint32_t lane = unsigned(__builtin_ctz(m2));
                    m2 &= m2 - 1u;
                    push_hit(2u, bptr[k + lane]);
                }
                while (m3) {
                    const uint32_t lane = unsigned(__builtin_ctz(m3));
                    m3 &= m3 - 1u;
                    push_hit(3u, bptr[k + lane]);
                }
            }
        }
        for (; k < len; ++k) {
            const uint32_t e = bptr[k];
            const uint32_t off = e & kBlockMask;
            if (off == r0)
                push_hit(0u, e);
            else if (off == r1)
                push_hit(1u, e);
            else if (off == r2)
                push_hit(2u, e);
            else if (off == r3)
                push_hit(3u, e);
        }
        return;
    }

    // General path (chunk >= 5): 4x-unrolled 4 KB bitmap probe with single combined branch
    auto record_bsearch = [&](uint32_t e) __attribute__((always_inline)) noexcept {
        const uint16_t off = uint16_t(e & kBlockMask);
        uint32_t lo = 0, hi = chunk;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (reps[mid] < off)
                lo = mid + 1u;
            else
                hi = mid;
        }
        if (lo < chunk && reps[lo] == off) push_hit(lo, e);
    };

    uint32_t k = 0;
    for (; k + 4u <= len; k += 4u) {
        const uint32_t e0 = bptr[k];
        const uint32_t e1 = bptr[k + 1u];
        const uint32_t e2 = bptr[k + 2u];
        const uint32_t e3 = bptr[k + 3u];
        const uint32_t o0 = e0 & kBlockMask;
        const uint32_t o1 = e1 & kBlockMask;
        const uint32_t o2 = e2 & kBlockMask;
        const uint32_t o3 = e3 & kBlockMask;
        const uint64_t m = ((rbits[o0 >> 6] >> (o0 & 63u)) & 1ull) |
                           (((rbits[o1 >> 6] >> (o1 & 63u)) & 1ull) << 1u) |
                           (((rbits[o2 >> 6] >> (o2 & 63u)) & 1ull) << 2u) |
                           (((rbits[o3 >> 6] >> (o3 & 63u)) & 1ull) << 3u);
        if (__builtin_expect(m != 0ull, 0)) {
            if (m & 1ull) record_bsearch(e0);
            if (m & 2ull) record_bsearch(e1);
            if (m & 4ull) record_bsearch(e2);
            if (m & 8ull) record_bsearch(e3);
        }
    }
    for (; k < len; ++k) {
        const uint32_t e = bptr[k];
        const uint32_t off = e & kBlockMask;
        if (rbits[off >> 6] & (1ull << (off & 63u))) record_bsearch(e);
    }
}

}  // namespace sbn4::factor::siqs_avx512
