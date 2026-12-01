// SPDX-License-Identifier: LGPL-3.0-or-later
// Thin 1D L1-resident AVX-512 IFMA p48 NTT / INTT / TFT / ITFT backend for sbn4::poly::ntt_port.
// Reuses core/ntt48/avx512/rows.hpp (fold-free radix-8/16 moths + Harvey blocked TFT/ITFT)
// across all 64 primes in poly/gen/p48_primes.hpp, with a vectorized 3-level leaf8 (tr8 + radix-8)
// and Montgomery redc1 pointwise multiply (2^52 mod p absorbed into INTT scale for zero cost).
#include "core/ntt48/avx512/rows.hpp"
#include "poly/avx512/p48_internal.hpp"
#include "poly/gen/p48_primes.hpp"
#include "poly/ntt_port.hpp"
#include <cstring>

namespace sbn4::poly {

namespace {

using sbn4::ntt48::xf::b52;
using sbn4::ntt48::xf::bf;
using sbn4::ntt48::xf::bfn_f;
using sbn4::ntt48::xf::cc;
using sbn4::ntt48::xf::cc_ld;
using sbn4::ntt48::xf::cc_of;
using sbn4::ntt48::xf::colpass_fwd;
using sbn4::ntt48::xf::colpass_inv;
using sbn4::ntt48::xf::forward_prefix;
using sbn4::ntt48::xf::full;
using sbn4::ntt48::xf::inverse_powers_build;
using sbn4::ntt48::xf::invm;
using sbn4::ntt48::xf::itft_blk;
using sbn4::ntt48::xf::M52;
using sbn4::ntt48::xf::m8_lv;
using sbn4::ntt48::xf::mulm;
using sbn4::ntt48::xf::Prime;
using sbn4::ntt48::xf::PrimeV;
using sbn4::ntt48::xf::pv_regs;
using sbn4::ntt48::xf::redc1;
using sbn4::ntt48::xf::scale_vec;
using sbn4::ntt48::xf::sh2;
using sbn4::ntt48::xf::sh4;
using sbn4::ntt48::xf::sh8;
using sbn4::ntt48::xf::shp;
using sbn4::ntt48::xf::tr8;
using sbn4::ntt48::xf::TwCur;
using sbn4::ntt48::xf::twcur;
using sbn4::ntt48::xf::twv;
using sbn4::ntt48::xf::V;
using sbn4::ntt48::xf::vcc;
using sbn4::ntt48::xf::vcc_of;
using sbn4::ntt48::xf::vcc_ofr;
using sbn4::ntt48::xf::vrec_of;
using sbn4::ntt48::xf::vset;

inline constexpr size_t k_tower_zero_slots = 64;

inline size_t tower_nodes_for(unsigned lg) noexcept {
    const size_t n = lg ? (size_t(1) << (lg - 1)) : 1;
    return n < 16 ? 16 : n;
}

inline size_t tower_bytes_for(unsigned lg) noexcept {
    return take_bytes(tower_nodes_for(lg) * sizeof(uint64_t) + 64);
}

inline void fill_tower_vec(uint64_t *out, size_t n, const uint64_t *z, const Prime &pr, const PrimeV &pv_) noexcept {
    const PrimeV pv = pv_regs(pv_);
    const uint64_t p = pr.p;
    if (!n) return;
    out[0] = pr.r1;
    size_t t = 1, blk = 1;
    for (; blk < 8 && blk < n; blk <<= 1, ++t)
        for (size_t s = 0; s < blk && blk + s < n; ++s)
            out[blk + s] = cc_of(mulm(z[t], cc_ld(out[s], p).c, p), p).rec;
    const V one = vset(1);
    for (; blk < n; blk <<= 1, ++t) {
        const vcc zv = vcc_of(cc_of(z[t], p));
        const size_t count = blk < n - blk ? blk : n - blk;
        for (size_t s = 0; s < count; s += 8) {
            const V c = _mm512_madd52hi_epu64(one, _mm512_loadu_si512(out + s), pv.p);
            _mm512_storeu_si512(out + blk + s, vrec_of(shp(b52(c, zv.c, zv.rec, pv.pn), pv.p), pv));
        }
    }
}

struct alignas(64) p48_prime_state {
    Prime P{};
    PrimeV pv{};
    cc invpow2[37]{};   // required by rows.hpp::cfinv_fast (ROOT_LOG = 36)
    uint64_t r52_mod_p = 0;
    uint64_t inv8_r52 = 0;
    // Precomputed block-0 (slots s = 0..7) inverse leaf8 rec twiddles: [0]=L1, [1..2]=L2, [3..6]=L3.
    alignas(64) uint64_t inv_b0[7][8]{};
};

struct p48_ctx {
    uint32_t m = 0;
    unsigned max_lg = 0;
    size_t max_len = 0;
    p48_prime_state *st = nullptr;   // [m]
};

inline uint64_t inv_rec_at(const uint64_t *e, size_t idx) noexcept {
    if (idx == 0) return e[0];
    const size_t bf = size_t(1) << (63 - __builtin_clzll(idx));
    return M52 - e[3 * bf - 1 - idx];
}

inline vcc vcc_from_rec(V rec, V vp) noexcept {
    return { _mm512_madd52hi_epu64(vset(1), rec, vp), rec };
}

// Forward 3-level radix-8 leaf on `nblk` blocks of 8 slots (`64 * nblk` elements).
// Transforms each slot s's 8 lanes [f_0..f_7] mod (x^8 - w[s]) into 8 evaluations (in transposed layout).
void leaf8_fwd_blocks(uint64_t *buf, size_t nblk, const Prime &P, const PrimeV &pv_) noexcept {
    const PrimeV pv = pv_regs(pv_);
    const uint64_t *e = P.e;
    const V idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const V idx_odd  = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    const V idx_c01  = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13);
    const V idx_c23  = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);

    for (size_t b = 0; b < nblk; ++b) {
        V x[8];
        uint64_t *p = buf + 64 * b;
        for (int i = 0; i < 8; ++i) x[i] = _mm512_load_si512(p + 8 * i);
        tr8(x);

        const vcc t1 = vcc_from_rec(_mm512_loadu_si512(e + 8 * b), pv.p);

        const V e2a = _mm512_loadu_si512(e + 16 * b);
        const V e2b = _mm512_loadu_si512(e + 16 * b + 8);
        const vcc t20 = vcc_from_rec(_mm512_permutex2var_epi64(e2a, idx_even, e2b), pv.p);
        const vcc t21 = vcc_from_rec(_mm512_permutex2var_epi64(e2a, idx_odd, e2b), pv.p);

        const V e30 = _mm512_loadu_si512(e + 32 * b);
        const V e31 = _mm512_loadu_si512(e + 32 * b + 8);
        const V e32 = _mm512_loadu_si512(e + 32 * b + 16);
        const V e33 = _mm512_loadu_si512(e + 32 * b + 24);
        const V p0 = _mm512_permutex2var_epi64(e30, idx_c01, e31);
        const V p1 = _mm512_permutex2var_epi64(e32, idx_c01, e33);
        const V p2 = _mm512_permutex2var_epi64(e30, idx_c23, e31);
        const V p3 = _mm512_permutex2var_epi64(e32, idx_c23, e33);
        const vcc t30 = vcc_from_rec(_mm512_shuffle_i64x2(p0, p1, 0x44), pv.p);
        const vcc t31 = vcc_from_rec(_mm512_shuffle_i64x2(p0, p1, 0xee), pv.p);
        const vcc t32 = vcc_from_rec(_mm512_shuffle_i64x2(p2, p3, 0x44), pv.p);
        const vcc t33 = vcc_from_rec(_mm512_shuffle_i64x2(p2, p3, 0xee), pv.p);

        // Fold-free 3-level DIT: input < 4p -> L1 < 6p -> L2 < 8p -> L3 < 10p < 16p, then fold to [0, 4p).
        bfn_f(x[0], x[4], t1.c, t1.rec, pv);
        bfn_f(x[1], x[5], t1.c, t1.rec, pv);
        bfn_f(x[2], x[6], t1.c, t1.rec, pv);
        bfn_f(x[3], x[7], t1.c, t1.rec, pv);

        bfn_f(x[0], x[2], t20.c, t20.rec, pv);
        bfn_f(x[1], x[3], t20.c, t20.rec, pv);
        bfn_f(x[4], x[6], t21.c, t21.rec, pv);
        bfn_f(x[5], x[7], t21.c, t21.rec, pv);

        bfn_f(x[0], x[1], t30.c, t30.rec, pv);
        bfn_f(x[2], x[3], t31.c, t31.rec, pv);
        bfn_f(x[4], x[5], t32.c, t32.rec, pv);
        bfn_f(x[6], x[7], t33.c, t33.rec, pv);

        for (int i = 0; i < 8; ++i) _mm512_store_si512(p + 8 * i, sh4(sh8(x[i], pv.p8), pv.p4));
    }
}

// Inverse 3-level radix-8 leaf on `nblk` blocks of 8 slots (`64 * nblk` elements).
void leaf8_inv_blocks(uint64_t *buf, size_t nblk, const p48_prime_state &st) noexcept {
    const PrimeV pv = pv_regs(st.pv);
    const uint64_t *e = st.P.e;
    const V vM52 = vset(M52);
    const V idx_rev   = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const V idx_rodd  = _mm512_setr_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    const V idx_reven = _mm512_setr_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const V idx_rc01  = _mm512_setr_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    const V idx_rc23  = _mm512_setr_epi64(13, 9, 5, 1, 12, 8, 4, 0);

    for (size_t b = 0; b < nblk; ++b) {
        V x[8];
        uint64_t *p = buf + 64 * b;
        for (int i = 0; i < 8; ++i) x[i] = _mm512_load_si512(p + 8 * i);

        V r1, r20, r21, r30, r31, r32, r33;
        if (b == 0) {
            r1  = _mm512_load_si512(st.inv_b0[0]);
            r20 = _mm512_load_si512(st.inv_b0[1]);
            r21 = _mm512_load_si512(st.inv_b0[2]);
            r30 = _mm512_load_si512(st.inv_b0[3]);
            r31 = _mm512_load_si512(st.inv_b0[4]);
            r32 = _mm512_load_si512(st.inv_b0[5]);
            r33 = _mm512_load_si512(st.inv_b0[6]);
        } else {
            const size_t bf = size_t(1) << (63 - __builtin_clzll(8 * b));
            const size_t base1 = 3 * bf - 8 * b - 8;
            r1 = _mm512_sub_epi64(vM52, _mm512_permutexvar_epi64(idx_rev, _mm512_loadu_si512(e + base1)));

            const size_t base2 = 6 * bf - 16 * b - 16;
            const V v20 = _mm512_loadu_si512(e + base2);
            const V v21 = _mm512_loadu_si512(e + base2 + 8);
            r20 = _mm512_sub_epi64(vM52, _mm512_permutex2var_epi64(v20, idx_rodd, v21));
            r21 = _mm512_sub_epi64(vM52, _mm512_permutex2var_epi64(v20, idx_reven, v21));

            const size_t base3 = 12 * bf - 32 * b - 32;
            const V v30 = _mm512_loadu_si512(e + base3);
            const V v31 = _mm512_loadu_si512(e + base3 + 8);
            const V v32 = _mm512_loadu_si512(e + base3 + 16);
            const V v33 = _mm512_loadu_si512(e + base3 + 24);
            const V p0 = _mm512_permutex2var_epi64(v32, idx_rc01, v33);
            const V p1 = _mm512_permutex2var_epi64(v30, idx_rc01, v31);
            const V p2 = _mm512_permutex2var_epi64(v32, idx_rc23, v33);
            const V p3 = _mm512_permutex2var_epi64(v30, idx_rc23, v31);
            r30 = _mm512_sub_epi64(vM52, _mm512_shuffle_i64x2(p0, p1, 0x44));
            r31 = _mm512_sub_epi64(vM52, _mm512_shuffle_i64x2(p0, p1, 0xee));
            r32 = _mm512_sub_epi64(vM52, _mm512_shuffle_i64x2(p2, p3, 0x44));
            r33 = _mm512_sub_epi64(vM52, _mm512_shuffle_i64x2(p2, p3, 0xee));
        }

        const vcc t30 = vcc_from_rec(r30, pv.p);
        const vcc t31 = vcc_from_rec(r31, pv.p);
        const vcc t32 = vcc_from_rec(r32, pv.p);
        const vcc t33 = vcc_from_rec(r33, pv.p);
        const vcc t20 = vcc_from_rec(r20, pv.p);
        const vcc t21 = vcc_from_rec(r21, pv.p);
        const vcc t1  = vcc_from_rec(r1, pv.p);

        bf<true>(x[0], x[1], t30.c, t30.rec, pv);
        bf<true>(x[2], x[3], t31.c, t31.rec, pv);
        bf<true>(x[4], x[5], t32.c, t32.rec, pv);
        bf<true>(x[6], x[7], t33.c, t33.rec, pv);

        bf<true>(x[0], x[2], t20.c, t20.rec, pv);
        bf<true>(x[1], x[3], t20.c, t20.rec, pv);
        bf<true>(x[4], x[6], t21.c, t21.rec, pv);
        bf<true>(x[5], x[7], t21.c, t21.rec, pv);

        bf<true>(x[0], x[4], t1.c, t1.rec, pv);
        bf<true>(x[1], x[5], t1.c, t1.rec, pv);
        bf<true>(x[2], x[6], t1.c, t1.rec, pv);
        bf<true>(x[3], x[7], t1.c, t1.rec, pv);

        tr8(x);
        for (int i = 0; i < 8; ++i) _mm512_store_si512(p + 8 * i, x[i]);
    }
}

// Half-block forward 3-level radix-8 leaf on 4 slots (`32` elements = 4 vectors) at slot base `8 * blk_idx`.
// Packs two coefficients per vector ([slots 0..3 of c_lo | slots 0..3 of c_hi]) so all 3 levels run in
// exactly 6 butterflies (half of leaf8) and produce 4 vectors (half of pointwise_mul), zero wasted lanes!
[[gnu::noinline]] void leaf8_half_fwd(uint64_t *p, size_t blk_idx, const Prime &P, const PrimeV &pv_) noexcept {
    const PrimeV pv = pv_regs(pv_);
    const uint64_t *e = P.e;
    V x[4];
    for (int i = 0; i < 4; ++i) x[i] = _mm512_load_si512(p + 8 * i);

    // 4x8 -> 4-vector paired transpose: z0=[c0|c2], z1=[c1|c3], z2=[c4|c6], z3=[c5|c7].
    const V u0 = _mm512_unpacklo_epi64(x[0], x[1]);
    const V u1 = _mm512_unpackhi_epi64(x[0], x[1]);
    const V u2 = _mm512_unpacklo_epi64(x[2], x[3]);
    const V u3 = _mm512_unpackhi_epi64(x[2], x[3]);
    const V idx_02 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const V idx_46 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    V z0 = _mm512_permutex2var_epi64(u0, idx_02, u2);
    V z2 = _mm512_permutex2var_epi64(u0, idx_46, u2);
    V z1 = _mm512_permutex2var_epi64(u1, idx_02, u3);
    V z3 = _mm512_permutex2var_epi64(u1, idx_46, u3);

    const V r1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(e + 8 * blk_idx)));
    const vcc t1 = vcc_from_rec(r1, pv.p);

    const V r2 = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7),
                                          _mm512_loadu_si512(e + 16 * blk_idx));
    const vcc t2 = vcc_from_rec(r2, pv.p);

    const V e30 = _mm512_loadu_si512(e + 32 * blk_idx);
    const V e31 = _mm512_loadu_si512(e + 32 * blk_idx + 8);
    const vcc t3a = vcc_from_rec(_mm512_permutex2var_epi64(e30, _mm512_setr_epi64(0, 4, 8, 12, 2, 6, 10, 14), e31), pv.p);
    const vcc t3b = vcc_from_rec(_mm512_permutex2var_epi64(e30, _mm512_setr_epi64(1, 5, 9, 13, 3, 7, 11, 15), e31), pv.p);

    bfn_f(z0, z2, t1.c, t1.rec, pv);
    bfn_f(z1, z3, t1.c, t1.rec, pv);

    V w0 = _mm512_shuffle_i64x2(z0, z2, 0x44);
    V w2 = _mm512_shuffle_i64x2(z0, z2, 0xee);
    V w1 = _mm512_shuffle_i64x2(z1, z3, 0x44);
    V w3 = _mm512_shuffle_i64x2(z1, z3, 0xee);

    bfn_f(w0, w2, t2.c, t2.rec, pv);
    bfn_f(w1, w3, t2.c, t2.rec, pv);

    bfn_f(w0, w1, t3a.c, t3a.rec, pv);
    bfn_f(w2, w3, t3b.c, t3b.rec, pv);

    _mm512_store_si512(p +  0, sh4(sh8(w0, pv.p8), pv.p4));
    _mm512_store_si512(p +  8, sh4(sh8(w1, pv.p8), pv.p4));
    _mm512_store_si512(p + 16, sh4(sh8(w2, pv.p8), pv.p4));
    _mm512_store_si512(p + 24, sh4(sh8(w3, pv.p8), pv.p4));
}

// Inverse mirror of leaf8_half_fwd on 4 slots (`32` elements = 4 vectors) at slot base `8 * blk_idx`.
[[gnu::noinline]] void leaf8_half_inv(uint64_t *p, size_t blk_idx, const p48_prime_state &st) noexcept {
    const PrimeV pv = pv_regs(st.pv);
    const uint64_t *e = st.P.e;
    const V vM52 = vset(M52);

    V w0 = _mm512_load_si512(p +  0);
    V w1 = _mm512_load_si512(p +  8);
    V w2 = _mm512_load_si512(p + 16);
    V w3 = _mm512_load_si512(p + 24);

    V r1, r2, r3a, r3b;
    if (blk_idx == 0) {
        r1 = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[0])));
        r2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[1]))),
                                _mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[2])), 1);
        r3a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[3]))),
                                 _mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[5])), 1);
        r3b = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[4]))),
                                 _mm256_load_si256(reinterpret_cast<const __m256i *>(st.inv_b0[6])), 1);
    } else {
        const size_t bf = size_t(1) << (63 - __builtin_clzll(8 * blk_idx));
        const size_t base1 = 3 * bf - 8 * blk_idx - 4;
        const V v1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(e + base1)));
        r1 = _mm512_sub_epi64(vM52, _mm512_permutexvar_epi64(_mm512_setr_epi64(3, 2, 1, 0, 3, 2, 1, 0), v1));

        const size_t base2 = 6 * bf - 16 * blk_idx - 8;
        const V v2 = _mm512_loadu_si512(e + base2);
        r2 = _mm512_sub_epi64(vM52, _mm512_permutexvar_epi64(_mm512_setr_epi64(7, 5, 3, 1, 6, 4, 2, 0), v2));

        const size_t base3 = 12 * bf - 32 * blk_idx - 16;
        const V v30 = _mm512_loadu_si512(e + base3);
        const V v31 = _mm512_loadu_si512(e + base3 + 8);
        r3a = _mm512_sub_epi64(vM52, _mm512_permutex2var_epi64(v30, _mm512_setr_epi64(15, 11, 7, 3, 13, 9, 5, 1), v31));
        r3b = _mm512_sub_epi64(vM52, _mm512_permutex2var_epi64(v30, _mm512_setr_epi64(14, 10, 6, 2, 12, 8, 4, 0), v31));
    }

    const vcc t3a = vcc_from_rec(r3a, pv.p);
    const vcc t3b = vcc_from_rec(r3b, pv.p);
    const vcc t2  = vcc_from_rec(r2, pv.p);
    const vcc t1  = vcc_from_rec(r1, pv.p);

    bf<true>(w0, w1, t3a.c, t3a.rec, pv);
    bf<true>(w2, w3, t3b.c, t3b.rec, pv);

    bf<true>(w0, w2, t2.c, t2.rec, pv);
    bf<true>(w1, w3, t2.c, t2.rec, pv);

    V z0 = _mm512_shuffle_i64x2(w0, w2, 0x44);
    V z2 = _mm512_shuffle_i64x2(w0, w2, 0xee);
    V z1 = _mm512_shuffle_i64x2(w1, w3, 0x44);
    V z3 = _mm512_shuffle_i64x2(w1, w3, 0xee);

    bf<true>(z0, z2, t1.c, t1.rec, pv);
    bf<true>(z1, z3, t1.c, t1.rec, pv);

    const V idx_lo = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
    const V idx_hi = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    const V u0 = _mm512_permutex2var_epi64(z0, idx_lo, z2);
    const V u2 = _mm512_permutex2var_epi64(z0, idx_hi, z2);
    const V u1 = _mm512_permutex2var_epi64(z1, idx_lo, z3);
    const V u3 = _mm512_permutex2var_epi64(z1, idx_hi, z3);

    _mm512_store_si512(p +  0, _mm512_unpacklo_epi64(u0, u1));
    _mm512_store_si512(p +  8, _mm512_unpackhi_epi64(u0, u1));
    _mm512_store_si512(p + 16, _mm512_unpacklo_epi64(u2, u3));
    _mm512_store_si512(p + 24, _mm512_unpackhi_epi64(u2, u3));
}

// ---- In-register building blocks for specialized small TFT / ITFT (L = 96 .. 480) ----

__attribute__((always_inline)) inline void m8_fwd_regs(V x[8], size_t j, const Prime &P, const PrimeV &pv) noexcept {
    const TwCur tc = twcur<false, false>(P, j);
    const vcc t1  = twv<false, false>(tc, 1, 0, pv);
    const vcc t2a = twv<false, false>(tc, 2, 0, pv), t2b = twv<false, false>(tc, 2, 1, pv);
    const vcc t30 = twv<false, false>(tc, 4, 0, pv), t31 = twv<false, false>(tc, 4, 1, pv);
    const vcc t32 = twv<false, false>(tc, 4, 2, pv), t33 = twv<false, false>(tc, 4, 3, pv);
    m8_lv<false, true>(x, t1, t2a, t2b, t30, t31, t32, t33, pv);
}

__attribute__((always_inline)) inline void m8_inv_regs(V x[8], size_t j, const Prime &P, const PrimeV &pv) noexcept {
    const TwCur tc = twcur<true, false>(P, j);
    const vcc t1  = twv<true, false>(tc, 1, 0, pv);
    const vcc t2a = twv<true, false>(tc, 2, 0, pv), t2b = twv<true, false>(tc, 2, 1, pv);
    const vcc t30 = twv<true, false>(tc, 4, 0, pv), t31 = twv<true, false>(tc, 4, 1, pv);
    const vcc t32 = twv<true, false>(tc, 4, 2, pv), t33 = twv<true, false>(tc, 4, 3, pv);
    m8_lv<true, true>(x, t1, t2a, t2b, t30, t31, t32, t33, pv);
}

__attribute__((always_inline)) inline void fwd4_regs(V x[4], size_t j, const Prime &P, const PrimeV &pv) noexcept {
    const TwCur tc = twcur<false, false>(P, j);
    const vcc t1  = twv<false, false>(tc, 1, 0, pv);
    const vcc t2a = twv<false, false>(tc, 2, 0, pv), t2b = twv<false, false>(tc, 2, 1, pv);
    bfn_f(x[0], x[2], t1.c, t1.rec, pv);
    bfn_f(x[1], x[3], t1.c, t1.rec, pv);
    bfn_f(x[0], x[1], t2a.c, t2a.rec, pv);
    bfn_f(x[2], x[3], t2b.c, t2b.rec, pv);
    for (int i = 0; i < 4; ++i) x[i] = sh4(sh8(x[i], pv.p8), pv.p4);
}

__attribute__((always_inline)) inline void inv4_regs(V x[4], size_t j, const Prime &P, const PrimeV &pv) noexcept {
    const TwCur tc = twcur<true, false>(P, j);
    const vcc t1  = twv<true, false>(tc, 1, 0, pv);
    const vcc t2a = twv<true, false>(tc, 2, 0, pv), t2b = twv<true, false>(tc, 2, 1, pv);
    bf<true>(x[0], x[1], t2a.c, t2a.rec, pv);
    bf<true>(x[2], x[3], t2b.c, t2b.rec, pv);
    bf<true>(x[0], x[2], t1.c, t1.rec, pv);
    bf<true>(x[1], x[3], t1.c, t1.rec, pv);
}

__attribute__((always_inline)) inline void fwd8_to_4_regs(V x[8], size_t j, const Prime &P, const PrimeV &pv) noexcept {
    const vcc w = vcc_ofr(P.e[j], pv.p);
    for (int i = 0; i < 4; ++i) x[i] = _mm512_add_epi64(sh2(x[i], pv.p2), b52(x[i + 4], w.c, w.rec, pv.pn));
    fwd4_regs(x, 2 * j, P, pv);
}

__attribute__((always_inline)) inline void store_vec_clamped(uint64_t *out, size_t vec_idx, size_t len, V val) noexcept {
    const size_t off = vec_idx * 8;
    if (off + 8 <= len) {
        _mm512_storeu_si512(out + off, val);
    } else if (off < len) {
        const __mmask8 mask = __mmask8((1u << (len - off)) - 1u);
        _mm512_mask_storeu_epi64(out + off, mask, val);
    }
}

// ---- Specialized L = 96 (N = 16 vectors, l = 12 vectors): 100% 16-ZMM register-resident! ----

[[gnu::noinline]] void small_tft_16_12(V *buf, size_t lin, const Prime &P, const PrimeV &pv_) noexcept {
    const PrimeV pv = pv_regs(pv_);
    const V z = _mm512_setzero_si512();
    V x[16];
    for (size_t k = 0; k < 16; ++k) x[k] = (k < lin) ? buf[k] : z;

    // Level 1 at root j = 0 (w[0] == 1): zero b52 multiplies!
    for (size_t i = 0; i < 8; ++i) {
        if (i + 8 < lin) {
            const V a = sh2(x[i], pv.p2), b = sh2(x[i + 8], pv.p2);
            x[i]     = _mm512_add_epi64(a, b);
            x[i + 8] = _mm512_add_epi64(a, _mm512_sub_epi64(pv.p2, b));
        } else {
            x[i + 8] = x[i];
        }
    }

    // Left child (8, j = 0): full fold-free radix-8.
    m8_fwd_regs(x, 0, P, pv);
    // Right child (8, j = 1): only first 4 outputs needed.
    fwd8_to_4_regs(x + 8, 1, P, pv);

    for (int k = 0; k < 12; ++k) buf[k] = x[k];
}

[[gnu::noinline]] void small_itft_16_12(V *buf, uint64_t *out, size_t len, uint64_t extra_scale, const p48_prime_state &st) noexcept {
    const PrimeV pv = pv_regs(st.pv);
    const Prime &P = st.P;
    const uint64_t p = P.p;

    V u[8];
    for (int i = 0; i < 8; ++i) u[i] = buf[i];
    // Unnormalized I_8 on left child (j=0) first, keeping live ZMMs minimal before loading t[0..3].
    m8_inv_regs(u, 0, P, pv);

    V t[4];
    for (int i = 0; i < 4; ++i) t[i] = buf[8 + i];
    inv4_regs(t, 2, P, pv);

    // Subtract 4*w1*c[4..7] = (w1/2)*u[4..7] from t[0..3], then double to 8*c[0..3].
    const uint64_t w1_half = mulm(cc_ld(P.e[1], p).c, P.inv2.c, p);
    const vcc vw1h = vcc_of(cc_of(w1_half, p));
    const uint64_t sc8 = mulm(st.inv8_r52, mulm(st.invpow2[3].c, extra_scale % p, p), p);
    const uint64_t sc16 = mulm(sc8, P.inv2.c, p);
    const vcc vsc8 = vcc_of(cc_of(sc8, p));
    const vcc vsc16 = vcc_of(cc_of(sc16, p));

    for (int i = 0; i < 4; ++i) {
        const V wt = b52(u[4 + i], vw1h.c, vw1h.rec, pv.pn);
        const V diff4 = _mm512_add_epi64(sh2(t[i], pv.p2), _mm512_sub_epi64(pv.p2, wt));
        const V d4c = sh2(diff4, pv.p2);
        const V vi = sh2(_mm512_add_epi64(d4c, d4c), pv.p2);
        const V ui = sh2(u[i], pv.p2);
        const V lo = shp(b52(_mm512_add_epi64(ui, vi), vsc16.c, vsc16.rec, pv.pn), pv.p);
        const V hi = shp(b52(_mm512_add_epi64(ui, _mm512_sub_epi64(pv.p2, vi)), vsc16.c, vsc16.rec, pv.pn), pv.p);
        store_vec_clamped(out, size_t(i), len, lo);
        store_vec_clamped(out, size_t(8 + i), len, hi);
    }
    for (int i = 4; i < 8; ++i) {
        store_vec_clamped(out, size_t(i), len, shp(b52(u[i], vsc8.c, vsc8.rec, pv.pn), pv.p));
    }
}

// ---- Specialized L = 160, 192, 224 (N = 32 vectors, L_VECS in {20, 24, 28}): radix-4 column + m8_lv ----

template <size_t L_VECS>
[[gnu::noinline]] void small_tft_32(V *buf, size_t lin, const Prime &P, const PrimeV &pv_) noexcept {
    static_assert(L_VECS == 20 || L_VECS == 24 || L_VECS == 28);
    constexpr size_t KF = (L_VECS + 7) >> 3;   // 3 for 20/24, 4 for 28
    constexpr bool HAS_PARTIAL = (L_VECS & 4) != 0;
    const PrimeV pv = pv_regs(pv_);
    const vcc w1 = vcc_ofr(P.e[1], pv.p);
    const V z = _mm512_setzero_si512();

    // 4-point column pass across i = 0..7 at root j = 0 (w0 == 1, only 1 b52 per column!).
    for (size_t i = 0; i < 8; ++i) {
        const V x0 = (i < lin) ? buf[i] : z;
        const V x1 = (i + 8 < lin) ? buf[i + 8] : z;
        const bool has2 = (i + 16 < lin);
        const bool has3 = (i + 24 < lin);
        V a0 = sh2(x0, pv.p2), b0 = a0;
        if (has2) {
            const V x2 = sh2(buf[i + 16], pv.p2);
            a0 = sh2(_mm512_add_epi64(a0, x2), pv.p2);
            b0 = sh2(_mm512_add_epi64(b0, _mm512_sub_epi64(pv.p2, x2)), pv.p2);
        }
        V a1 = sh2(x1, pv.p2), b1 = a1;
        if (has3) {
            const V x3 = sh2(buf[i + 24], pv.p2);
            a1 = sh2(_mm512_add_epi64(a1, x3), pv.p2);
            b1 = _mm512_add_epi64(b1, _mm512_sub_epi64(pv.p2, x3));
        }
        buf[i]      = _mm512_add_epi64(a0, a1);
        buf[i + 8]  = _mm512_add_epi64(a0, _mm512_sub_epi64(pv.p2, a1));
        const V wb1 = b52(b1, w1.c, w1.rec, pv.pn);
        buf[i + 16] = _mm512_add_epi64(b0, wb1);
        if constexpr (KF == 4) {
            buf[i + 24] = _mm512_add_epi64(b0, _mm512_sub_epi64(pv.p2, wb1));
        }
    }

    constexpr size_t FULL_BLKS = L_VECS >> 3;
    for (size_t k = 0; k < FULL_BLKS; ++k) {
        V r[8];
        for (int i = 0; i < 8; ++i) r[i] = buf[8 * k + i];
        m8_fwd_regs(r, k, P, pv);
        for (int i = 0; i < 8; ++i) buf[8 * k + i] = r[i];
    }
    if constexpr (HAS_PARTIAL) {
        V r[8];
        for (int i = 0; i < 8; ++i) r[i] = buf[8 * FULL_BLKS + i];
        fwd8_to_4_regs(r, FULL_BLKS, P, pv);
        for (int i = 0; i < 4; ++i) buf[8 * FULL_BLKS + i] = r[i];
    }
}

template <size_t L_VECS>
[[gnu::noinline]] void small_itft_32(V *buf, uint64_t *out, size_t len, uint64_t extra_scale, const p48_prime_state &st) noexcept {
    static_assert(L_VECS == 20 || L_VECS == 24 || L_VECS == 28);
    constexpr size_t FULL_BLKS = L_VECS >> 3;   // 2 for 20, 3 for 24/28
    const PrimeV pv = pv_regs(st.pv);
    const Prime &P = st.P;
    const uint64_t p = P.p;

    // Step 1: Unnormalized m8_inv_regs on all full 8-vector blocks (output scale = 8).
    for (size_t k = 0; k < FULL_BLKS; ++k) {
        V r[8];
        for (int i = 0; i < 8; ++i) r[i] = buf[8 * k + i];
        m8_inv_regs(r, k, P, pv);
        for (int i = 0; i < 8; ++i) buf[8 * k + i] = r[i];
    }

    const uint64_t w1_c = cc_ld(P.e[1], p).c;
    const vcc vw1 = vcc_ofr(P.e[1], pv.p);
    // Cancel leaf8 (8) * redc1 (2^-52) * m8_inv (8) * col4 (2 or 4) + apply extra_scale.
    const uint64_t sc16 = mulm(st.inv8_r52, mulm(st.invpow2[4].c, extra_scale % p, p), p);
    const uint64_t sc32 = mulm(sc16, P.inv2.c, p);
    const vcc vsc16 = vcc_of(cc_of(sc16, p));
    const vcc vsc32 = vcc_of(cc_of(sc32, p));

    auto col_l3_fused = [&](size_t i, bool want_tail3, V &tail3_out) noexcept {
        const V y0 = sh2(buf[i], pv.p2), y1 = sh2(buf[i + 8], pv.p2);
        const V s0 = _mm512_add_epi64(y0, y1);
        const V d0 = _mm512_add_epi64(y0, _mm512_sub_epi64(pv.p2, y1));
        const V wb = b52(d0, vw1.c, vw1.rec, pv.pn);
        const V y2c = sh2(buf[i + 16], pv.p2);
        const V y2_2 = sh2(_mm512_add_epi64(y2c, y2c), pv.p2);
        const V b0_16 = _mm512_add_epi64(y2_2, _mm512_sub_epi64(pv.p2, wb));
        if (want_tail3) tail3_out = _mm512_add_epi64(sh2(b0_16, pv.p2), _mm512_sub_epi64(pv.p2, wb));
        const V s0c = sh2(s0, pv.p2), b0c = sh2(b0_16, pv.p2);
        store_vec_clamped(out, i,      len, shp(b52(_mm512_add_epi64(s0c, b0c), vsc32.c, vsc32.rec, pv.pn), pv.p));
        store_vec_clamped(out, i + 8,  len, shp(b52(d0, vsc16.c, vsc16.rec, pv.pn), pv.p));
        store_vec_clamped(out, i + 16, len, shp(b52(_mm512_add_epi64(s0c, _mm512_sub_epi64(pv.p2, b0c)), vsc32.c, vsc32.rec, pv.pn), pv.p));
    };

    if constexpr (L_VECS == 24) {
        V dummy{};
        for (size_t i = 0; i < 8; ++i) col_l3_fused(i, false, dummy);
    } else if constexpr (L_VECS == 20) {
        // Cols 4..7 have L_col = 2 (x2=x3=0); emit tail2 (scale 16) for partial block 2.
        V tail[4];
        for (size_t i = 4; i < 8; ++i) {
            const V y0 = sh2(buf[i], pv.p2), y1 = sh2(buf[i + 8], pv.p2);
            const V s0 = _mm512_add_epi64(y0, y1);
            const V d0 = _mm512_add_epi64(y0, _mm512_sub_epi64(pv.p2, y1));
            tail[i - 4] = _mm512_add_epi64(sh2(s0, pv.p2), b52(d0, vw1.c, vw1.rec, pv.pn));
            store_vec_clamped(out, i,     len, shp(b52(s0, vsc16.c, vsc16.rec, pv.pn), pv.p));
            store_vec_clamped(out, i + 8, len, shp(b52(d0, vsc16.c, vsc16.rec, pv.pn), pv.p));
        }
        // Finish partial block 2 (j = 2, child j = 4): recover 8 * y2[0..3].
        V t[4];
        for (int i = 0; i < 4; ++i) t[i] = buf[16 + i];
        inv4_regs(t, 4, P, pv);
        const vcc vw2q = vcc_of(cc_of(mulm(cc_ld(P.e[2], p).c, st.invpow2[2].c, p), p));
        for (int i = 0; i < 4; ++i) {
            const V wt = b52(tail[i], vw2q.c, vw2q.rec, pv.pn);
            const V d4 = sh2(_mm512_add_epi64(sh2(t[i], pv.p2), _mm512_sub_epi64(pv.p2, wt)), pv.p2);
            buf[16 + i] = _mm512_add_epi64(d4, d4);
        }
        // Cols 0..3 now have L_col = 3.
        V dummy{};
        for (size_t i = 0; i < 4; ++i) col_l3_fused(i, false, dummy);
    } else {
        // L_VECS == 28: Cols 4..7 have L_col = 3; emit tail3 (scale 16) for partial block 3.
        V tail[4];
        for (size_t i = 4; i < 8; ++i) col_l3_fused(i, true, tail[i - 4]);
        // Finish partial block 3 (j = 3, child j = 6): recover 8 * y3[0..3].
        V t[4];
        for (int i = 0; i < 4; ++i) t[i] = buf[24 + i];
        inv4_regs(t, 6, P, pv);
        const vcc vw3q = vcc_of(cc_of(mulm(cc_ld(P.e[3], p).c, st.invpow2[2].c, p), p));
        for (int i = 0; i < 4; ++i) {
            const V wt = b52(tail[i], vw3q.c, vw3q.rec, pv.pn);
            const V d4 = sh2(_mm512_add_epi64(sh2(t[i], pv.p2), _mm512_sub_epi64(pv.p2, wt)), pv.p2);
            buf[24 + i] = _mm512_add_epi64(d4, d4);
        }
        // Cols 0..3 now have all 4 values known (L_col = 4); w1^-1 = p - w1 since w1^2 = -1.
        const vcc vw1inv = vcc_of(cc_of(w1_c ? (p - w1_c) : 0ull, p));
        for (size_t i = 0; i < 4; ++i) {
            const V y0 = sh2(buf[i], pv.p2), y1 = sh2(buf[i + 8], pv.p2);
            const V y2 = sh2(buf[i + 16], pv.p2), y3 = sh2(buf[i + 24], pv.p2);
            const V s0c = sh2(_mm512_add_epi64(y0, y1), pv.p2);
            const V d0c = sh2(_mm512_add_epi64(y0, _mm512_sub_epi64(pv.p2, y1)), pv.p2);
            const V s1c = sh2(_mm512_add_epi64(y2, y3), pv.p2);
            const V d1  = _mm512_add_epi64(y2, _mm512_sub_epi64(pv.p2, y3));
            const V b1  = b52(d1, vw1inv.c, vw1inv.rec, pv.pn);
            store_vec_clamped(out, i,      len, shp(b52(_mm512_add_epi64(s0c, s1c), vsc32.c, vsc32.rec, pv.pn), pv.p));
            store_vec_clamped(out, i + 8,  len, shp(b52(_mm512_add_epi64(d0c, b1), vsc32.c, vsc32.rec, pv.pn), pv.p));
            store_vec_clamped(out, i + 16, len, shp(b52(_mm512_add_epi64(s0c, _mm512_sub_epi64(pv.p2, s1c)), vsc32.c, vsc32.rec, pv.pn), pv.p));
            store_vec_clamped(out, i + 24, len, shp(b52(_mm512_add_epi64(d0c, _mm512_sub_epi64(pv.p2, b1)), vsc32.c, vsc32.rec, pv.pn), pv.p));
        }
    }
}

// ---- Specialized L = 288..480 (N = 64 vectors, l in {36,40,44,48,52,56,60}): Harvey radix-8 bypassing CR_BLK_MIN! ----

[[gnu::noinline]] void small_tft_64(V *buf, size_t l, size_t lin, const Prime &P, const PrimeV &pv_) noexcept {
    const PrimeV pv = pv_regs(pv_);
    const int kf = int((l + 7) >> 3);
    const int kin = int((lin + 7) >> 3);
    colpass_fwd(buf, 8, 0, kf, kin, P, pv, nullptr);
    const size_t full_blks = l >> 3;
    for (size_t k = 0; k < full_blks; ++k) {
        V r[8];
        for (int i = 0; i < 8; ++i) r[i] = buf[8 * k + i];
        m8_fwd_regs(r, k, P, pv);
        for (int i = 0; i < 8; ++i) buf[8 * k + i] = r[i];
    }
    if (l & 4) {
        V r[8];
        for (int i = 0; i < 8; ++i) r[i] = buf[8 * full_blks + i];
        fwd8_to_4_regs(r, full_blks, P, pv);
        for (int i = 0; i < 4; ++i) buf[8 * full_blks + i] = r[i];
    }
}

[[gnu::noinline]] void small_itft_64(V *buf, uint64_t *out, size_t len, size_t l, uint64_t extra_scale, const p48_prime_state &st) noexcept {
    const PrimeV pv = pv_regs(st.pv);
    const Prime &P = st.P;
    const uint64_t p = P.p;
    const size_t kf = l >> 3;

    // Step 1: Unnormalized m8_inv_regs on full blocks 0..kf-1 (output scale = 8, saving kf*8 scale_vec muls!).
    for (size_t k = 0; k < kf; ++k) {
        V r[8];
        for (int i = 0; i < 8; ++i) r[i] = buf[8 * k + i];
        m8_inv_regs(r, k, P, pv);
        for (int i = 0; i < 8; ++i) buf[8 * k + i] = r[i];
    }

    if ((l & 4) == 0) {
        colpass_inv<true, false>(buf, 8, 0, 8, 0, int(kf), P, pv, nullptr);
    } else {
        // Cols 4..7: recover 8*x for k < kf and write 8*tail into buf[8*kf + 4..7].
        colpass_inv<true, true>(buf, 8, 4, 8, 0, int(kf), P, pv, nullptr);
        // Partial block kf (child 2*kf): inv4 gives 4*(c[0..3] + w_kf*c[4..7]); tail is 8*c[4..7] => subtract (w_kf/2)*tail.
        V t[4];
        for (int i = 0; i < 4; ++i) t[i] = buf[8 * kf + i];
        inv4_regs(t, 2 * kf, P, pv);
        const vcc vwkh = vcc_of(cc_of(mulm(cc_ld(P.e[kf], p).c, P.inv2.c, p), p));
        for (int i = 0; i < 4; ++i) {
            const V wt = b52(buf[8 * kf + 4 + i], vwkh.c, vwkh.rec, pv.pn);
            const V d4 = sh2(_mm512_add_epi64(sh2(t[i], pv.p2), _mm512_sub_epi64(pv.p2, wt)), pv.p2);
            buf[8 * kf + i] = _mm512_add_epi64(d4, d4);
        }
        colpass_inv<true, false>(buf, 8, 0, 4, 0, int(kf + 1), P, pv, nullptr);
    }

    // colpass_inv divided by 8; cancel m8_inv's 8, leaf8's 8, and redc1's 2^-52, plus apply extra_scale.
    const uint64_t sc_val = mulm(st.inv8_r52, mulm(st.invpow2[3].c, extra_scale % p, p), p);
    const vcc vsc = vcc_of(cc_of(sc_val, p));
    const size_t full8 = len & ~size_t(7);
    auto *b64 = reinterpret_cast<uint64_t *>(buf);
    for (size_t i = 0; i < full8; i += 8) {
        const V v = shp(b52(_mm512_load_si512(b64 + i), vsc.c, vsc.rec, pv.pn), pv.p);
        _mm512_storeu_si512(out + i, v);
    }
    if (full8 < len) {
        const __mmask8 mask = __mmask8((1u << (len - full8)) - 1u);
        const V v = shp(b52(_mm512_load_si512(b64 + full8), vsc.c, vsc.rec, pv.pn), pv.p);
        _mm512_mask_storeu_epi64(out + full8, mask, v);
    }
}

status p48_query(const ntt_req &req, ntt_layout &out) noexcept {
    if (req.num_primes == 0 || req.num_primes > gen::p48_max_primes)
        return status{code::unsupported, subject::size_limit, 0, req.num_primes, gen::p48_max_primes};
    size_t k = 64;
    unsigned lg = 6;
    while (k < req.max_len) {
        k <<= 1;
        ++lg;
    }
    if (lg > gen::p48_min_root_log)
        return status{code::unsupported, subject::size_limit, 0, lg, gen::p48_min_root_log};
    const uint32_t m = req.num_primes;
    const bool share10 = (lg <= ::sbn4::ntt48::root_bank::tower_log);
    const uint32_t custom_primes = share10 ? (m > gen::p48_shared_ntt48_count ? m - gen::p48_shared_ntt48_count : 0u) : m;
    const size_t per_tower = tower_bytes_for(lg) + take_bytes(k_tower_zero_slots * sizeof(uint64_t));
    out.prime_ctx_bytes = take_bytes(sizeof(p48_ctx)) + take_bytes(size_t(m) * sizeof(p48_prime_state)) +
                          size_t(custom_primes) * per_tower + 256;
    // Upper bound for CRT priv (up to D = 32 digits covers 1664-bit moduli).
    out.crt_priv_bytes = avx512_detail::p48_crt_priv_bytes(m, 32);
    out.spec_slot_bytes = take_bytes(k * sizeof(uint64_t));
    out.scratch_bytes = 512;
    return ok_status();
}

void p48_init_primes(void *prime_ctx_mem, uint32_t m, size_t max_len, frame &) noexcept {
    size_t k = 64;
    unsigned lg = 6;
    while (k < max_len) {
        k <<= 1;
        ++lg;
    }
    const bool share10 = (lg <= ::sbn4::ntt48::root_bank::tower_log);
    const uint32_t custom_primes = share10 ? (m > gen::p48_shared_ntt48_count ? m - gen::p48_shared_ntt48_count : 0u) : m;
    const size_t per_tower = tower_bytes_for(lg) + take_bytes(k_tower_zero_slots * sizeof(uint64_t));
    const size_t cap = take_bytes(sizeof(p48_ctx)) + take_bytes(size_t(m) * sizeof(p48_prime_state)) +
                       size_t(custom_primes) * per_tower + 256;
    auto *ctx = static_cast<p48_ctx *>(prime_ctx_mem);
    frame pf(static_cast<uint8_t *>(prime_ctx_mem) + sizeof(p48_ctx), cap - sizeof(p48_ctx));
    ctx->m = m;
    ctx->max_lg = lg;
    ctx->max_len = k;
    ctx->st = pf.take<p48_prime_state>(m);

    for (uint32_t r = 0; r < m; ++r) {
        const auto &ent = gen::p48_bank[r];
        auto &s = ctx->st[r];
        const uint64_t p = ent.p;
        s.P.p = p;
        s.P.p2 = 2 * p;
        s.P.J = ent.J;
        s.P.r1 = ent.r1;
        s.P.inv2 = cc_of((p + 1) >> 1, p);
        inverse_powers_build(s.invpow2, p);
        s.P.invpow2 = s.invpow2;
        s.P.lg = lg;
        s.P.heap = nullptr;
        s.P.F[0] = s.P.F[1] = nullptr;
        s.P.lgF = 0;
        s.P.M2f = 0;
        s.pv.init(s.P);
        s.r52_mod_p = ent.b52_c;
        s.inv8_r52 = mulm(s.invpow2[3].c, s.r52_mod_p, p);

        if (share10 && r < gen::p48_shared_ntt48_count) {
            s.P.e = ::sbn4::ntt48::root_bank::tower(r, lg);
            s.P.ez = ::sbn4::ntt48::root_bank::zero_image(r);
        } else {
            uint64_t *e_mem = pf.take<uint64_t>(tower_nodes_for(lg) + 8);
            uint64_t *ez_mem = pf.take<uint64_t>(k_tower_zero_slots);
            uint64_t z[40]{};
            z[ent.root_log] = ent.root_top;
            for (unsigned t = ent.root_log; t > 1; --t) z[t - 1] = mulm(z[t], z[t], p);
            fill_tower_vec(e_mem, tower_nodes_for(lg), z + 1, s.P, s.pv);
            std::memset(ez_mem, 0, k_tower_zero_slots * sizeof(uint64_t));
            for (size_t kk = 1; kk <= 8; kk <<= 1) {
                for (size_t c = 0; c < kk; ++c) {
                    const size_t bf = size_t(1) << (63 - __builtin_clzll(c | 1));
                    ez_mem[8 * kk - 1 - c] = c ? e_mem[3 * bf - 1 - c] : M52 - e_mem[0];
                }
            }
            s.P.e = e_mem;
            s.P.ez = ez_mem;
        }

        // Precompute block-0 (slots s = 0..7) inverse leaf8 rec twiddles.
        for (size_t q = 0; q < 8; ++q) {
            s.inv_b0[0][q] = inv_rec_at(s.P.e, q);
            s.inv_b0[1][q] = inv_rec_at(s.P.e, 2 * q + 0);
            s.inv_b0[2][q] = inv_rec_at(s.P.e, 2 * q + 1);
            s.inv_b0[3][q] = inv_rec_at(s.P.e, 4 * q + 0);
            s.inv_b0[4][q] = inv_rec_at(s.P.e, 4 * q + 1);
            s.inv_b0[5][q] = inv_rec_at(s.P.e, 4 * q + 2);
            s.inv_b0[6][q] = inv_rec_at(s.P.e, 4 * q + 3);
        }
    }
}

void p48_forward(const void *prime_ctx_mem, uint32_t p_idx, void *spec_out, const uint64_t *in, size_t len,
                 const exec &) noexcept {
    const auto &ctx = *static_cast<const p48_ctx *>(prime_ctx_mem);
    const auto &st = ctx.st[p_idx];
    auto *buf = static_cast<uint64_t *>(spec_out);
    if (buf != in) std::memcpy(buf, in, len * sizeof(uint64_t));

    if (len == 32) {
        full<false, false, 1>(buf, 4, 0, st.P, st.pv);
        leaf8_half_fwd(buf, 0, st.P, st.pv);
        return;
    }
    if (len < 64) {
        // Tiny length (< 32, i.e. 8, 16): pad slot buffer to 64 for uniform leaf8.
        const size_t m = len >> 3;
        if (m > 1) full<false, false, 1>(buf, m, 0, st.P, st.pv);
        std::memset(buf + len, 0, (64 - len) * sizeof(uint64_t));
        leaf8_fwd_blocks(buf, 1, st.P, st.pv);
        return;
    }
    const size_t m = len >> 3;
    full<false, false, 1>(buf, m, 0, st.P, st.pv);
    leaf8_fwd_blocks(buf, m >> 3, st.P, st.pv);
}

void p48_pointwise_mul(const void *prime_ctx_mem, uint32_t p_idx, void *spec_dst, const void *spec_a,
                       const void *spec_b, size_t len) noexcept {
    const auto &ctx = *static_cast<const p48_ctx *>(prime_ctx_mem);
    const PrimeV pv = pv_regs(ctx.st[p_idx].pv);
    auto *dst = static_cast<uint64_t *>(spec_dst);
    const auto *a = static_cast<const uint64_t *>(spec_a);
    const auto *b = static_cast<const uint64_t *>(spec_b);
    const size_t n = len < 32 ? 64 : len;
    for (size_t i = 0; i < n; i += 8) {
        const V va = _mm512_load_si512(a + i);
        const V vb = _mm512_load_si512(b + i);
        _mm512_store_si512(dst + i, redc1(va, vb, pv.J, pv.p, pv.M));
    }
}

void p48_pointwise_fma(const void *prime_ctx_mem, uint32_t p_idx, void *spec_acc, const void *spec_a,
                       const void *spec_b, size_t len) noexcept {
    const auto &ctx = *static_cast<const p48_ctx *>(prime_ctx_mem);
    const PrimeV pv = pv_regs(ctx.st[p_idx].pv);
    auto *acc = static_cast<uint64_t *>(spec_acc);
    const auto *a = static_cast<const uint64_t *>(spec_a);
    const auto *b = static_cast<const uint64_t *>(spec_b);
    const size_t n = len < 32 ? 64 : len;
    for (size_t i = 0; i < n; i += 8) {
        const V cur = sh2(_mm512_load_si512(acc + i), pv.p2);
        const V prod = redc1(_mm512_load_si512(a + i), _mm512_load_si512(b + i), pv.J, pv.p, pv.M);
        _mm512_store_si512(acc + i, sh4(_mm512_add_epi64(cur, prod), pv.p4));
    }
}

void p48_inverse(const void *prime_ctx_mem, uint32_t p_idx, uint64_t *out, void *spec_in, size_t len,
                 uint64_t extra_scale, const exec &) noexcept {
    const auto &ctx = *static_cast<const p48_ctx *>(prime_ctx_mem);
    const auto &st = ctx.st[p_idx];
    const PrimeV pv = pv_regs(st.pv);
    const uint64_t p = st.P.p;
    auto *buf = static_cast<uint64_t *>(spec_in);

    const unsigned lg = unsigned(__builtin_ctzll(len));
    // Cancel K * 2^(-52) (from leaf8*8 * full*m * redc1*2^-52) and apply extra_scale in one fused pass.
    const uint64_t sc_val = mulm(mulm(st.invpow2[lg].c, st.r52_mod_p, p), extra_scale % p, p);
    const cc sc = cc_of(sc_val, p);

    if (len == 32) {
        leaf8_half_inv(buf, 0, st);
        full<true, true, 1>(buf, 4, 0, st.P, pv, nullptr, &sc);
        for (size_t i = 0; i < 32; i += 8) {
            const V v = shp(sh2(_mm512_load_si512(buf + i), pv.p2), pv.p);
            _mm512_storeu_si512(out + i, v);
        }
        return;
    }
    if (len < 64) {
        const size_t m = len >> 3;
        leaf8_inv_blocks(buf, 1, st);
        if (m > 1) full<true, true, 1>(buf, m, 0, st.P, pv, nullptr, &sc);
        else scale_vec(reinterpret_cast<V *>(buf), m, sc, pv);
        for (size_t i = 0; i < len; i += 8) {
            const V v = shp(sh2(_mm512_load_si512(buf + i), pv.p2), pv.p);
            _mm512_storeu_si512(out + i, v);
        }
        return;
    }
    const size_t m = len >> 3;
    leaf8_inv_blocks(buf, m >> 3, st);
    full<true, true, 1>(buf, m, 0, st.P, pv, nullptr, &sc);
    for (size_t i = 0; i < len; i += 8) {
        const V v = shp(sh2(_mm512_load_si512(buf + i), pv.p2), pv.p);
        _mm512_storeu_si512(out + i, v);
    }
}

// Truncated Fourier Transform: 32-element granularity for 65..512 (register-specialized TFT/ITFT + leaf8_half),
// 64-element granularity above 512 (Harvey blocked radix-8 TFT/ITFT).
size_t p48_tft_round_len(size_t target_len) noexcept {
    if (target_len <= 64) return 64;
    if (target_len <= 512) return (target_len + 31) & ~size_t(31);
    return (target_len + 63) & ~size_t(63);
}

void p48_tft_forward(const void *prime_ctx_mem, uint32_t p_idx, void *spec_out, const uint64_t *in, size_t in_len,
                     size_t out_len, const exec &) noexcept {
    const auto &ctx = *static_cast<const p48_ctx *>(prime_ctx_mem);
    const auto &st = ctx.st[p_idx];
    auto *buf = static_cast<uint64_t *>(spec_out);
    const size_t L_rnd = p48_tft_round_len(out_len);
    const size_t l = L_rnd >> 3;   // multiple of 4 (<= 64) or multiple of 8 (> 64)
    if (in_len == 0) {
        std::memset(buf, 0, L_rnd * sizeof(uint64_t));
        return;
    }
    const size_t lin = (in_len + 7) >> 3;
    if (buf != in) std::memcpy(buf, in, in_len * sizeof(uint64_t));

    if (l == 12) {
        if (in_len < lin * 8) std::memset(buf + in_len, 0, (lin * 8 - in_len) * sizeof(uint64_t));
        small_tft_16_12(reinterpret_cast<V *>(buf), lin, st.P, st.pv);
    } else if (l == 20 || l == 24 || l == 28) {
        if (in_len < lin * 8) std::memset(buf + in_len, 0, (lin * 8 - in_len) * sizeof(uint64_t));
        if (l == 20) small_tft_32<20>(reinterpret_cast<V *>(buf), lin, st.P, st.pv);
        else if (l == 24) small_tft_32<24>(reinterpret_cast<V *>(buf), lin, st.P, st.pv);
        else small_tft_32<28>(reinterpret_cast<V *>(buf), lin, st.P, st.pv);
    } else if (l > 32 && l < 64) {
        const size_t kin_elems = ((lin + 7) & ~size_t(7)) * 8;
        if (in_len < kin_elems) std::memset(buf + in_len, 0, (kin_elems - in_len) * sizeof(uint64_t));
        small_tft_64(reinterpret_cast<V *>(buf), l, lin, st.P, st.pv);
    } else {
        size_t n = 8;
        while (n < l) n <<= 1;
        if (in_len < 8 * n) std::memset(buf + in_len, 0, (8 * n - in_len) * sizeof(uint64_t));
        forward_prefix(reinterpret_cast<V *>(buf), n, 0, l, lin, st.P, st.pv);
    }

    leaf8_fwd_blocks(buf, l >> 3, st.P, st.pv);
    if (l & 4) leaf8_half_fwd(buf + 8 * (l & ~size_t(7)), l >> 3, st.P, st.pv);
}

void p48_tft_inverse(const void *prime_ctx_mem, uint32_t p_idx, uint64_t *out, void *spec_in, size_t len,
                     uint64_t extra_scale, const exec &) noexcept {
    const auto &ctx = *static_cast<const p48_ctx *>(prime_ctx_mem);
    const auto &st = ctx.st[p_idx];
    const PrimeV pv = pv_regs(st.pv);
    const uint64_t p = st.P.p;
    auto *buf = static_cast<uint64_t *>(spec_in);
    const size_t L_rnd = p48_tft_round_len(len);
    const size_t l = L_rnd >> 3;

    leaf8_inv_blocks(buf, l >> 3, st);
    if (l & 4) leaf8_half_inv(buf + 8 * (l & ~size_t(7)), l >> 3, st);

    if (l == 12) {
        small_itft_16_12(reinterpret_cast<V *>(buf), out, len, extra_scale, st);
        return;
    }
    if (l == 20) {
        small_itft_32<20>(reinterpret_cast<V *>(buf), out, len, extra_scale, st);
        return;
    }
    if (l == 24) {
        small_itft_32<24>(reinterpret_cast<V *>(buf), out, len, extra_scale, st);
        return;
    }
    if (l == 28) {
        small_itft_32<28>(reinterpret_cast<V *>(buf), out, len, extra_scale, st);
        return;
    }
    if (l > 32 && l < 64) {
        small_itft_64(reinterpret_cast<V *>(buf), out, len, l, extra_scale, st);
        return;
    }

    size_t n = 8;
    while (n < l) n <<= 1;
    itft_blk<true>(reinterpret_cast<V *>(buf), n, 0, l, st.P, pv);

    // itft_blk already divided by n; cancel leaf8's 8 and redc1's 2^-52 and apply extra_scale.
    const uint64_t sc_val = mulm(st.inv8_r52, extra_scale % p, p);
    const cc sc = cc_of(sc_val, p);
    const vcc vsc = vcc_of(sc);
    const size_t full8 = len & ~size_t(7);
    for (size_t i = 0; i < full8; i += 8) {
        const V v = shp(b52(_mm512_load_si512(buf + i), vsc.c, vsc.rec, pv.pn), pv.p);
        _mm512_storeu_si512(out + i, v);
    }
    if (full8 < len) {
        const __mmask8 mask = __mmask8((1u << (len - full8)) - 1u);
        const V v = shp(b52(_mm512_load_si512(buf + full8), vsc.c, vsc.rec, pv.pn), pv.p);
        _mm512_mask_storeu_epi64(out + full8, mask, v);
    }
}

constexpr ntt_port k_p48_ifma_port = {
    {
        "p48_ifma",
        48,
        uint8_t(gen::p48_min_root_log),
        uint16_t(gen::p48_max_primes),
        uint32_t(ntt_cap::tft) | uint32_t(ntt_cap::mulmid_native) | uint32_t(ntt_cap::stored_spectrum) |
            uint32_t(ntt_cap::fuse_crt_scale) | uint32_t(ntt_cap::custom_crt) | uint32_t(ntt_cap::pointwise_fma),
        gen::p48_primes,
    },
    p48_query,
    p48_init_primes,
    p48_forward,
    p48_pointwise_mul,
    p48_inverse,
    p48_tft_round_len,
    p48_tft_forward,
    p48_tft_inverse,
    p48_pointwise_fma,
    avx512_detail::p48_crt_init,
    avx512_detail::p48_multi_mod,
    avx512_detail::p48_explicit_crt,
    &avx512_detail::k_p48_u52_hooks,
};

}  // namespace

const ntt_port &ntt_port_p48_ifma() noexcept { return k_p48_ifma_port; }

}  // namespace sbn4::poly
