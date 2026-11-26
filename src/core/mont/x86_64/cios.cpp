// SPDX-License-Identifier: LGPL-3.0-or-later
// Fixed-width scalar ADX/BMI2 Montgomery multiplication (CIOS) and Montgomery reduction (mpn_redc_1 structure)
// for odd moduli up to 16 limbs (1024 bits). Uses _mulx_u64 / _addcarry_u64 (x86_64 ISA directory).
#include "core/mont/backend.hpp"
#include "core/bdiv.hpp"
#include <x86intrin.h>

namespace sbn4::core::mont::kernel {
namespace {

using u128 = unsigned __int128;

inline limb cmp_ge(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : 0;
    return 1;
}

template <size_t N>
void mul_cios_fixed(limb *r, const limb *a, const limb *b, const limb *m, limb inv) noexcept {
    if constexpr (N == 1) {
        const u128 p = u128(a[0]) * b[0];
        const limb q = limb(p) * inv;
        const u128 s = p + u128(q) * m[0];
        const limb cy = limb(s < p);
        const limb hi = limb(s >> 64);
        // True reduced value is cy * 2^64 + hi < 2 * m[0]; when cy == 1, hi < m[0] and 2^64 + hi - m[0] == hi - m[0].
        r[0] = (cy || hi >= m[0]) ? limb(hi - m[0]) : hi;
        return;
    } else {
        limb t[N + 1] = {};
        for (size_t i = 0; i < N; ++i) {
            const limb bi = b[i];
            limb prev_hi = 0;
            unsigned char c = 0;
            for (size_t j = 0; j < N; ++j) {
                unsigned long long hi = 0;
                const limb lo = limb(_mulx_u64(a[j], bi, &hi));
                unsigned long long s = 0;
                const unsigned char c1 = _addcarry_u64(c, t[j], prev_hi, &s);
                c = _addcarry_u64(0, s, lo, reinterpret_cast<unsigned long long *>(&t[j]));
                prev_hi = limb(hi) + c1;
            }
            const unsigned char top_c = _addcarry_u64(c, t[N], prev_hi, reinterpret_cast<unsigned long long *>(&t[N]));

            const limb q = t[0] * inv;
            unsigned long long qm_hi = 0;
            const limb qm_lo = limb(_mulx_u64(q, m[0], &qm_hi));
            unsigned long long dummy = 0;
            const unsigned char qc = _addcarry_u64(0, t[0], qm_lo, &dummy);
            limb carry_prev = limb(qm_hi) + qc;
            unsigned char mc = 0;
            for (size_t j = 1; j < N; ++j) {
                unsigned long long hi = 0;
                const limb lo = limb(_mulx_u64(q, m[j], &hi));
                unsigned long long s = 0;
                const unsigned char c1 = _addcarry_u64(mc, t[j], carry_prev, &s);
                mc = _addcarry_u64(0, s, lo, reinterpret_cast<unsigned long long *>(&t[j - 1]));
                carry_prev = limb(hi) + c1;
            }
            const unsigned char c_last =
                _addcarry_u64(mc, t[N], carry_prev, reinterpret_cast<unsigned long long *>(&t[N - 1]));
            t[N] = top_c + c_last;
        }
        if (t[N] || cmp_ge(t, m, N)) {
            core::sub_n(r, t, m, N);
        } else {
            for (size_t i = 0; i < N; ++i) r[i] = t[i];
        }
    }
}

template <size_t N>
void redc_fixed(limb *r, limb *t, const limb *m, limb inv) noexcept {
    if constexpr (N == 1) {
        const limb q = t[0] * inv;
        const u128 qm = u128(q) * m[0];
        const limb qm_hi = limb(qm >> 64);
        const limb cy0 = limb(t[0] != 0);
        const u128 sum = u128(t[1]) + qm_hi + cy0;
        const limb cy = limb(sum >> 64);
        const limb hi = limb(sum);
        r[0] = (cy || hi >= m[0]) ? limb(hi - m[0]) : hi;
        return;
    } else {
        for (size_t i = 0; i < N; ++i) {
            const limb q = t[i] * inv;
            limb prev_hi = 0;
            unsigned char c = 0;
            for (size_t j = 0; j < N; ++j) {
                unsigned long long hi = 0;
                const limb lo = limb(_mulx_u64(q, m[j], &hi));
                unsigned long long s = 0;
                const unsigned char c1 = _addcarry_u64(c, t[i + j], prev_hi, &s);
                c = _addcarry_u64(0, s, lo, reinterpret_cast<unsigned long long *>(&t[i + j]));
                prev_hi = limb(hi) + c1;
            }
            t[i] = prev_hi + c;
        }
        const limb cy = core::add_n(r, t + N, t, N);
        if (cy || cmp_ge(r, m, N)) core::sub_n(r, r, m, N);
    }
}

}  // namespace

void mul_cios(limb *r, const limb *a, const limb *b, const limb *m, limb inv, size_t n) noexcept {
    switch (n) {
    case 1: mul_cios_fixed<1>(r, a, b, m, inv); break;
    case 2: sbn4_mont_mul_2(r, a, b, m, inv); break;
    case 3: sbn4_mont_mul_3(r, a, b, m, inv); break;
    case 4: sbn4_mont_mul_4(r, a, b, m, inv); break;
    case 5: sbn4_mont_mul_5(r, a, b, m, inv); break;
    case 6: sbn4_mont_mul_6(r, a, b, m, inv); break;
    case 7: sbn4_mont_mul_7(r, a, b, m, inv); break;
    case 8: sbn4_mont_mul_8(r, a, b, m, inv); break;
    case 9: mul_cios_fixed<9>(r, a, b, m, inv); break;
    case 10: mul_cios_fixed<10>(r, a, b, m, inv); break;
    case 11: mul_cios_fixed<11>(r, a, b, m, inv); break;
    case 12: mul_cios_fixed<12>(r, a, b, m, inv); break;
    case 13: mul_cios_fixed<13>(r, a, b, m, inv); break;
    case 14: mul_cios_fixed<14>(r, a, b, m, inv); break;
    case 15: mul_cios_fixed<15>(r, a, b, m, inv); break;
    case 16: mul_cios_fixed<16>(r, a, b, m, inv); break;
    default: SBN4_INVARIANT(false, "mul_cios: n in [1, 16]");
    }
}

void sqr_mont(limb *r, const limb *a, const limb *m, limb inv, size_t n) noexcept {
    limb t[16];
    switch (n) {
    case 1: mul_cios_fixed<1>(r, a, a, m, inv); break;
    case 2: sbn4_mont_sqr_2(r, a, m, inv); break;
    case 3: sbn4_mont_sqr_3(r, a, m, inv); break;
    case 4: sbn4_mont_sqr_4(r, a, m, inv); break;
    case 5:
        core::sqr_fixed[4](t, a);
        sbn4_mont_redc_5(r, t, m, inv);
        break;
    case 6:
        core::sqr_fixed[5](t, a);
        sbn4_mont_redc_6(r, t, m, inv);
        break;
    case 7:
        core::sqr_fixed[6](t, a);
        sbn4_mont_redc_7(r, t, m, inv);
        break;
    case 8:
        core::sqr_fixed[7](t, a);
        sbn4_mont_redc_8(r, t, m, inv);
        break;
    default: {
        limb tw[32];
        core::sqr_basecase(tw, a, n);
        redc(r, tw, m, inv, n);
        break;
    }
    }
}

void redc(limb *r, limb *t, const limb *m, limb inv, size_t n) noexcept {
    switch (n) {
    case 1: redc_fixed<1>(r, t, m, inv); break;
    case 2: sbn4_mont_redc_2(r, t, m, inv); break;
    case 3: sbn4_mont_redc_3(r, t, m, inv); break;
    case 4: sbn4_mont_redc_4(r, t, m, inv); break;
    case 5: sbn4_mont_redc_5(r, t, m, inv); break;
    case 6: sbn4_mont_redc_6(r, t, m, inv); break;
    case 7: sbn4_mont_redc_7(r, t, m, inv); break;
    case 8: sbn4_mont_redc_8(r, t, m, inv); break;
    case 9: redc_fixed<9>(r, t, m, inv); break;
    case 10: redc_fixed<10>(r, t, m, inv); break;
    case 11: redc_fixed<11>(r, t, m, inv); break;
    case 12: redc_fixed<12>(r, t, m, inv); break;
    case 13: redc_fixed<13>(r, t, m, inv); break;
    case 14: redc_fixed<14>(r, t, m, inv); break;
    case 15: redc_fixed<15>(r, t, m, inv); break;
    case 16: redc_fixed<16>(r, t, m, inv); break;
    default: SBN4_INVARIANT(false, "redc: n in [1, 16]");
    }
}

}  // namespace sbn4::core::mont::kernel
