// SPDX-License-Identifier: LGPL-3.0-or-later
// The leaves' words, inline (per term in the word batches and the exact batch's word instance): a product's word at k,
// a leaf's T, D, U words.
#pragma once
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
