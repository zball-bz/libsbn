// SPDX-License-Identifier: LGPL-3.0-or-later
// The exact leaf batch's integers (docs/design/bsplit.md 4.4): signed limb integers (sint) and words (wint), the
// recipe's merge program on them expanded at compile time (exact_out), word groups.
#pragma once
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

// a signed integer of the executor: |v| = p[0 .. n) (n = 0: zero, top limb nonzero), its sign
struct sint {
    limb *p;
    uint64_t n;
    uint32_t neg;
};
inline void sint_trim(sint &r) noexcept {
    while (r.n && !r.p[r.n - 1]) --r.n;
    if (!r.n) r.neg = 0;
}
// r = x y (r overlaps neither; its room x.n + y.n)
inline void sint_mul(sint &r, const sint &x, const sint &y) noexcept {
    if (!x.n || !y.n) {
        r.n = 0, r.neg = 0;
        return;
    }
    if (y.n == 1) r.p[x.n] = core::mul_1(r.p, x.p, x.n, y.p[0]), r.n = x.n + 1;
    else if (x.n == 1) r.p[y.n] = core::mul_1(r.p, y.p, y.n, x.p[0]), r.n = y.n + 1;
    else core::mul_basecase(r.p, x.p, x.n, y.p, y.n), r.n = x.n + y.n;
    r.neg = x.neg ^ y.neg;
    sint_trim(r);
}
inline void sint_copy(sint &r, const sint &x) noexcept {
    for (uint64_t i = 0; i < x.n; ++i) r.p[i] = x.p[i];
    r.n = x.n, r.neg = x.neg;
}
// r += s (r's room max(r.n, s.n) + 1; s overlaps r not): magnitudes compared first, so no complement pass
inline void sint_add(sint &r, const sint &s) noexcept {
    if (!s.n) return;
    if (!r.n) {
        sint_copy(r, s);
        return;
    }
    const uint64_t rn = r.n, sn = s.n;
    if (r.neg == s.neg) {
        if (rn >= sn) {
            limb c = core::add_n(r.p, r.p, s.p, sn);
            if (rn > sn) c = core::add_1(r.p + sn, rn - sn, c);
            r.p[rn] = c, r.n = rn + (c ? 1 : 0);
        } else {
            for (uint64_t i = rn; i < sn; ++i) r.p[i] = s.p[i];
            const limb c = core::add_1(r.p + rn, sn - rn, core::add_n(r.p, r.p, s.p, rn));
            r.p[sn] = c, r.n = sn + (c ? 1 : 0);
        }
        return;
    }
    int cmp = rn > sn ? 1 : rn < sn ? -1 : 0;
    for (uint64_t i = rn; !cmp && i-- > 0;)
        if (r.p[i] != s.p[i]) cmp = r.p[i] > s.p[i] ? 1 : -1;
    if (!cmp) {
        r.n = 0, r.neg = 0;
        return;
    }
    if (cmp > 0) {   // |r| - |s|
        const limb b = core::sub_n(r.p, r.p, s.p, sn);
        if (rn > sn) core::sub_1(r.p + sn, rn - sn, b);
    } else {   // |s| - |r|, s's sign
        for (uint64_t i = rn; i < sn; ++i) r.p[i] = s.p[i];
        const limb b = core::sub_n(r.p, s.p, r.p, rn);
        if (sn > rn) core::sub_1(r.p + rn, sn - rn, b);
        r.n = sn, r.neg = s.neg;
    }
    sint_trim(r);
}
// r += x y, signed (r overlaps neither; r's room max(r.n, x.n + y.n) + 2): one pass of the shorter operand's limbs
// into r (word_mac's for any length), the difference by borrows mod B^m and one complement where it goes below zero
inline void sint_addmul(sint &r, const sint &x0, const sint &y0) noexcept {
    if (!x0.n || !y0.n) return;
    if (!r.n) {
        sint_mul(r, x0, y0);
        return;
    }
    const sint &x = x0.n >= y0.n ? x0 : y0, &y = x0.n >= y0.n ? y0 : x0;
    const uint32_t s = x.neg ^ y.neg;
    const uint64_t m = sbn4::algo::max(r.n, x.n + y.n) + 1;
    r.p[r.n] = 0, r.p[r.n + 1] = 0;   // (m - r.n is 1 or 2 but for a short r: no memset call per term)
    for (uint64_t i = r.n + 2; i < m; ++i) r.p[i] = 0;
    if (s == r.neg) {
        for (uint64_t j = 0; j < y.n; ++j) {
            const limb c = core::addmul_1(r.p + j, x.p, x.n, y.p[j]);
            if (c) core::add_1(r.p + j + x.n, m - j - x.n, c);
        }
    } else {
        limb under = 0;
        for (uint64_t j = 0; j < y.n; ++j) {
            const limb b = core::submul_1(r.p + j, x.p, x.n, y.p[j]);
            if (b) under |= core::sub_1(r.p + j + x.n, m - j - x.n, b);
        }
        if (under) {   // below zero: the magnitude, the product's sign
            for (uint64_t i = 0; i < m; ++i) r.p[i] = ~r.p[i];
            core::add_1(r.p, m, 1);
            r.neg = s;
        }
    }
    r.n = m;
    sint_trim(r);
}
// r <<= s bits (r's room r.n + s / 64 + 1)
inline void sint_shl(sint &r, uint64_t s) noexcept {
    if (!r.n || !s) return;
    const uint64_t sw = s / 64, sb = s % 64;
    if (sb) {
        r.p[r.n] = r.p[r.n - 1] >> (64 - sb);
        for (uint64_t i = r.n - 1; i > 0; --i) r.p[i] = r.p[i] << sb | r.p[i - 1] >> (64 - sb);
        r.p[0] <<= sb;
        ++r.n;
    }
    if (sw) {
        for (uint64_t i = r.n; i-- > 0;) r.p[i + sw] = r.p[i];
        for (uint64_t i = 0; i < sw; ++i) r.p[i] = 0;
        r.n += sw;
    }
    sint_trim(r);
}
// A one-word leaf part (the batch's every part a word: exact_batch's word instance, word_mac's passes for any program)
struct wint {
    limb v;   // 0: zero
    uint32_t neg;
};
inline void sint_copy(sint &r, const wint &y) noexcept { r.p[0] = y.v, r.n = y.v ? 1 : 0, r.neg = y.v ? y.neg : 0; }
inline void sint_mul(sint &r, const sint &x, const wint &y) noexcept {
    if (!x.n || !y.v) {
        r.n = 0, r.neg = 0;
        return;
    }
    const limb c = core::mul_1(r.p, x.p, x.n, y.v);
    r.p[x.n] = c, r.n = x.n + (c ? 1 : 0), r.neg = x.neg ^ y.neg;
}
inline void sint_addmul(sint &r, const sint &x, const wint &y) noexcept {
    if (!x.n || !y.v) return;
    if (!r.n) {
        sint_mul(r, x, y);
        return;
    }
    const uint32_t s = x.neg ^ y.neg;
    const uint64_t m = sbn4::algo::max(r.n, x.n + 1) + 1;
    r.p[r.n] = 0, r.p[r.n + 1] = 0;   // (m - r.n is 1 or 2 but for a short r: no memset call per term)
    for (uint64_t i = r.n + 2; i < m; ++i) r.p[i] = 0;
    if (s == r.neg) {
        const limb c = core::addmul_1(r.p, x.p, x.n, y.v);
        if (c) core::add_1(r.p + x.n, m - x.n, c);
    } else {
        const limb b = core::submul_1(r.p, x.p, x.n, y.v);
        if (b && core::sub_1(r.p + x.n, m - x.n, b)) {   // below zero: the magnitude, the product's sign
            for (uint64_t i = 0; i < m; ++i) r.p[i] = ~r.p[i];
            core::add_1(r.p, m, 1);
            r.neg = s;
        }
    }
    r.n = m;
    sint_trim(r);
}
inline void sint_add(sint &r, const wint &y) noexcept {
    limb v = y.v;
    const sint w{&v, y.v ? 1u : 0u, y.neg};
    sint_add(r, w);
}
// r[0 .. n) *= w (r's room n + 2; small n inline)
inline void times_u128(limb *r, uint64_t &n, u128 w, limb *scratch) noexcept {
    const limb lo = limb(w), hi = limb(w >> 64);
    if (!hi) {
        limb c = 0;
        if (n <= 8)
            for (uint64_t i = 0; i < n; ++i) {
                const u128 p = u128(r[i]) * lo + c;
                r[i] = limb(p), c = limb(p >> 64);
            }
        else
            c = core::mul_1(r, r, n, lo);
        r[n++] = c;
    } else if (n <= 8) {
        limb t[10];
        limb c = 0;
        for (uint64_t i = 0; i < n; ++i) {   // r lo, then r hi one limb up
            const u128 p = u128(r[i]) * lo + c;
            t[i] = limb(p), c = limb(p >> 64);
        }
        t[n] = c, c = 0;
        for (uint64_t i = 0; i < n; ++i) {
            const u128 p = u128(r[i]) * hi + t[i + 1] + c;
            t[i + 1] = limb(p), c = limb(p >> 64);
        }
        t[n + 1] = c;
        for (uint64_t i = 0; i < n + 2; ++i) r[i] = t[i];
        n += 2;
    } else {
        for (uint64_t i = 0; i < n; ++i) scratch[i] = r[i];
        const limb ww[2] = {lo, hi};
        core::mul_basecase(r, scratch, n, ww, 2);
        n += 2;
    }
    while (n > 1 && !r[n - 1]) --n;
}
// A batch's plan of one part (exact_part): its factors' values all below 2^64 at the batch's last k (groups then
// close on g >= 2^64 alone), its constant one, a(k) within 2^125 there (Horner in 128 bits unchecked).
struct part_plan {
    bool narrow, unit, small_a;
};
// Output X of a one-term merge by recipe K's program, expanded at compile time (O: the outputs, L: the accumulator's
// T, D, U, R: the leaf's): the program's products, sums and added operand as straight code.
template <recipe K, unsigned X, class V>
inline void exact_out(sint *O, const sint *L, const V *R) noexcept {
    constexpr merge_program pg = merge_program_of(K);
    constexpr merge_output o = pg.out[X];
    sint &r = O[X];
    if constexpr (o.prod[0] >= 0) {
        constexpr merge_product m0 = pg.prod[o.prod[0]];
        static_assert(!m0.scaled && unsigned(m0.a) < 3 && unsigned(m0.b) >= 3, "a left operand times a right one");
        sint_mul(r, L[unsigned(m0.a)], R[unsigned(m0.b) - 3]);
        if constexpr (o.prod[1] >= 0) {
            constexpr merge_product m1 = pg.prod[o.prod[1]];
            static_assert(!m1.scaled && unsigned(m1.a) < 3 && unsigned(m1.b) >= 3, "a left operand times a right one");
            sint_addmul(r, L[unsigned(m1.a)], R[unsigned(m1.b) - 3]);
        }
        if constexpr (o.plus != operand::none) {
            constexpr unsigned pi = unsigned(o.plus);
            if constexpr (pi < 3) sint_add(r, L[pi]);
            else sint_add(r, R[pi - 3]);
        }
    } else if constexpr (o.plus != operand::none) {
        constexpr unsigned pi = unsigned(o.plus);
        if constexpr (pi < 3) sint_copy(r, L[pi]);
        else sint_copy(r, R[pi - 3]);
    } else
        r.n = 0, r.neg = 0;
}
// The merge of two one-word nodes by recipe K's program in 128 bits (g = g o x, x one more term): false where a product
// or a sum leaves 127 bits, or a result a word; g unchanged then. The word instance groups consecutive terms so (e's
// positive hyper batches combined terms this way, 2026-11-03; now every recipe but binary, whose scale grows with the
// group).
template <recipe K>
inline bool word_group(wint *g, const wint *x) noexcept {
    constexpr merge_program pg = merge_program_of(K);
    __int128 v[3] = {0, 0, 0};
    auto sv = [](const wint &w) { return w.neg ? -__int128(w.v) : __int128(w.v); };
    for (unsigned o = 0; o < 3; ++o) {
        const merge_output &out = pg.out[o];
        if (out.prod[0] < 0 && out.plus == operand::none) {
            v[o] = 1;   // (U = 1 of hyper)
            continue;
        }
        __int128 acc = 0;
        for (int8_t q : out.prod) {
            if (q < 0) continue;
            const merge_product &mp = pg.prod[q];
            const u128 m = u128(g[unsigned(mp.a)].v) * x[unsigned(mp.b) - 3].v;
            if (m >> 127) return false;
            const __int128 t = (g[unsigned(mp.a)].neg ^ x[unsigned(mp.b) - 3].neg) ? -__int128(m) : __int128(m);
            if (__builtin_add_overflow(acc, t, &acc)) return false;
        }
        if (out.plus != operand::none) {
            const unsigned pi = unsigned(out.plus);
            if (__builtin_add_overflow(acc, sv(pi < 3 ? g[pi] : x[pi - 3]), &acc)) return false;
        }
        const u128 mag = u128(acc < 0 ? -acc : acc);
        if (mag >> 64) return false;
        v[o] = acc;
    }
    for (unsigned o = 0; o < 3; ++o) g[o] = wint{limb(v[o] < 0 ? -v[o] : v[o]), v[o] < 0 ? 1u : 0u};
    return true;
}

}  // namespace sbn4::series::engine
