// SPDX-License-Identifier: LGPL-3.0-or-later
// The leaves' words, inline (per term in the word batches and the exact batch's word instance): a product's word at k,
// a leaf's T, D, U words.
#pragma once
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

inline bool product_word(const struct product &x, uint64_t k, limb &w, uint32_t &neg) noexcept {
    u128 v = x.cofactor;
    for (unsigned i = 0; i < x.nc; ++i)
        for (uint32_t e = 0; e < x.c[i].e; ++e)
            if ((v *= x.c[i].p) >> 64) return false;
    for (unsigned i = 0; i < x.nf; ++i) {
        const linear_factor &f = x.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 m = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        if (m >> 64) return false;
        for (uint32_t e = 0; e < f.power; ++e)
            if ((v *= m) >> 64) return false;
    }
    w = limb(v), neg = (x.sign0 + x.sign1 * (k & 1)) & 1;
    return true;
}

// a(k) on limbs by Horner, signed (A: a_room limbs): returns its limbs (0: a(k) = 0), the sign into neg
inline constexpr unsigned a_room = max_a_limbs + max_a_degree + 3;
inline uint64_t a_value_limbs(const series_term &t, uint64_t k, limb *A, bool &neg) noexcept {
    uint64_t an = 0;
    bool aneg = false;
    for (int i = int(t.a_degree); i >= 0; --i) {
        if (an) {   // A *= k, inline (a few limbs)
            limb c = 0;
            for (uint64_t j = 0; j < an; ++j) {
                const u128 p = u128(A[j]) * k + c;
                A[j] = limb(p), c = limb(p >> 64);
            }
            if (c) A[an++] = c;
            while (an && !A[an - 1]) --an;
        }
        limb C[max_a_limbs];
        bool s;
        uint64_t cn;
        if (t.a_words < 2) {   // (the common case: a word)
            const int64_t ci = t.a[i];
            s = ci < 0, C[0] = ci < 0 ? limb(-(ci + 1)) + 1 : limb(ci), cn = C[0] ? 1 : 0;
        } else
            cn = a_coefficient(t, unsigned(i), C, s);
        if (!cn) continue;
        if (!an) {
            for (uint64_t j = 0; j < cn; ++j) A[j] = C[j];
            an = cn, aneg = s;
            continue;
        }
        if (aneg == s) {   // |A| += |C|
            const uint64_t n = sbn4::algo::max(an, cn);
            for (uint64_t j = an; j < n; ++j) A[j] = 0;
            unsigned char c = 0;
            for (uint64_t j = 0; j < n; ++j) c = machine::addc(c, A[j], j < cn ? C[j] : 0, A[j]);
            an = n;
            if (c) A[an++] = 1;
            continue;
        }
        // |A| - |C| or |C| - |A|: the larger magnitude's sign
        int cmp = an != cn ? (an > cn ? 1 : -1) : 0;
        for (uint64_t j = an; cmp == 0 && j-- > 0;)
            if (A[j] != C[j]) cmp = A[j] > C[j] ? 1 : -1;
        if (cmp == 0) {
            an = 0, aneg = false;
            continue;
        }
        unsigned char b = 0;
        if (cmp > 0)
            for (uint64_t j = 0; j < an; ++j) b = machine::subb(b, A[j], j < cn ? C[j] : 0, A[j]);
        else {
            for (uint64_t j = 0; j < cn; ++j) b = machine::subb(b, C[j], j < an ? A[j] : 0, A[j]);
            an = cn, aneg = s;
        }
        while (an && !A[an - 1]) --an;
    }
    neg = an && aneg;
    return an;
}

inline bool leaf_words(const series_facts &F, uint64_t k, word_leaf &o) noexcept {
    const series_term &t = F.term;
    if (t.first.present && k == t.begin) {
        o = {t.first.t, t.first.d, t.first.u, t.first.t ? t.first.t_negative : 0u, 0, 0};
        return true;
    }
    uint32_t sp = 0;
    limb p = 0;
    if (!product_word(t.P, k, p, sp) || !product_word(t.Q, k, o.d, o.dn)) return false;
    if (F.kind == recipe::common) {
        if (!product_word(t.R, k, o.u, o.un)) return false;
    } else
        o.u = 1, o.un = 0;
    if (t.a_words >= 2) return false;   // wide a(k): past a word
    __int128 a = 0;   // a(k): within 2^100 by the bound's check before (poly_bits_upper <= 64 at the batch's last k)
    for (int i = int(t.a_degree); i >= 0; --i) {
        a = a * __int128(k) + t.a[i];
        if (a > (__int128(1) << 100) || a < -(__int128(1) << 100)) return false;
    }
    const u128 am = u128(a < 0 ? -a : a), v = u128(p) * am;
    if (v >> 64) return false;
    o.t = limb(v), o.tn = v ? (sp ^ (a < 0 ? 1u : 0u)) : 0;
    return true;
}

}  // namespace sbn4::series::engine
