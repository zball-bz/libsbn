// SPDX-License-Identifier: LGPL-3.0-or-later
// Leaf parts by finite differences (series_tree::diffs; docs/design/bsplit.md 4.4): the generator's tables and the
// per-term output; the kernels that step the tables are the target's (leaf/backend.hpp).
#pragma once
#include "series/engine/internal.hpp"
#include "series/leaf/exact.hpp"

namespace sbn4::series::engine {

// ---- Leaf parts by finite differences (series_tree::diffs; bsplit.md 4.4) ----
// A leaf part (-1)^sign0 c prod (alpha k + beta)^power (P: times a(k)) is a polynomial of degree d in k, so from its
// difference table each next value takes d additions. In W-limb two's complement every addition is exact mod
// 2^(64 W): the rows may wrap, only the value itself must fit (W from the part's bound at the serial subtree's last k
// and a sign bit). diffs 2: eight lanes, lane j the table of p(k0 + j + 8 t), limb j of a row's eight lanes one 512-bit
// word, a step the next eight terms (the carry of s = a + b + c is bit 63 of (a & b) | ((a | b) & ~s): ternlog 0xD4);
// diffs 1: one table, eight scalar steps a fill. (-1)^(sign1 k) and the sign-magnitude form at the output. The tables
// start from the polynomial's coefficients (mod 2^(64 W)) at the subtree's first leaf, then follow its leaves in order
// across its batches; a leaf out of that order starts them again. Measured 2026-11-03 (bench/runs/2026-11-03_fd): per
// term zeta(3) 137.6 ns directly, 33.6 on one table, 10.8 on eight lanes.
constexpr unsigned diff_max_degree = 32, diff_max_limbs = 8;
using diff_fill_fn = void (*)(limb *, limb *, unsigned) noexcept;
struct diff_part {
    limb *tab = nullptr;   // rows (d + 1) x W x lanes
    limb *cur = nullptr;   // the values at [kb, kb + 8): W x 8 (eight lanes: the table's row 0)
    diff_fill_fn fill = nullptr;   // cur = the next eight values
    unsigned d = 0, W = 0;
    uint32_t s1 = 0;
};
struct diff_gen {
    diff_part p[3];
    limb *scratch = nullptr;              // the start's: the constant (leaf_room), coefficients, values, products
    uint64_t kb = 0, next = UINT64_MAX;   // cur's first k, the next leaf (UINT64_MAX: not started)
    unsigned lanes = 8, parts = 0;        // parts: bit x, part x by differences
};
// the terms a subtree needs for a part's table to pay (its start: about 8 (d + 1) evaluations of d steps a lane)
constexpr uint64_t diff_min_terms(unsigned d, unsigned lanes) noexcept { return uint64_t(lanes == 8 ? 16 : 4) * (d + 1); }
// W-limb two's complement (mod 2^(64 W)): r = x m (r may be x), r += x, r -= x, r = -r
inline void tc_mul(limb *r, const limb *x, unsigned W, uint64_t m) noexcept {
    limb c = 0;
    for (unsigned j = 0; j < W; ++j) {
        const u128 p = u128(x[j]) * m + c;
        r[j] = limb(p), c = limb(p >> 64);
    }
}
inline void tc_add(limb *r, const limb *x, unsigned W) noexcept {
    unsigned char c = 0;
    for (unsigned j = 0; j < W; ++j) c = machine::addc(c, r[j], x[j], r[j]);
}
inline void tc_sub(limb *r, const limb *x, unsigned W) noexcept {
    unsigned char c = 0;
    for (unsigned j = 0; j < W; ++j) c = machine::subb(c, r[j], x[j], r[j]);
}
inline void tc_neg(limb *r, unsigned W) noexcept {
    limb c = 1;
    for (unsigned j = 0; j < W; ++j) {
        const limb x = ~r[j] + c;
        c &= x == 0;
        r[j] = x;
    }
}
// r += x s (s signed); tmp: W limbs
inline void tc_addmul(limb *r, const limb *x, unsigned W, int64_t s, limb *tmp) noexcept {
    if (!s) return;
    tc_mul(tmp, x, W, s < 0 ? uint64_t(0) - uint64_t(s) : uint64_t(s));
    if (s < 0) tc_sub(r, tmp, W);
    else tc_add(r, tmp, W);
}
// the lane of leaf k in cur (the next eight values, or the tables started at k, as needed)
[[gnu::always_inline]] inline unsigned diff_lane(const ctx &c, diff_gen &g, uint64_t k) noexcept {
    if (k != g.next) diff_start(c, g, k);
    else if (k - g.kb == 8) {
        for (unsigned x = 0; x < 3; ++x)
            if (g.parts >> x & 1) g.p[x].fill(g.p[x].tab, g.p[x].cur, g.p[x].d);
        g.kb += 8;
    }
    g.next = k + 1;
    return unsigned(k - g.kb);
}
// part p's value at lane l (leaf k) into r: sign-magnitude, trimmed (r's room W)
template <unsigned W>
[[gnu::always_inline]] inline void diff_out_w(const diff_part &p, unsigned l, uint64_t k, sint &r) noexcept {
    const limb *v = p.cur + l;
    const bool neg = v[8 * (W - 1)] >> 63;
    if (!neg)
        for (unsigned j = 0; j < W; ++j) r.p[j] = v[8 * j];
    else {
        limb cy = 1;
        for (unsigned j = 0; j < W; ++j) {
            const limb x = ~v[8 * j] + cy;
            cy &= x == 0;
            r.p[j] = x;
        }
    }
    uint64_t n = W;
    while (n && !r.p[n - 1]) --n;
    r.n = n, r.neg = n ? (uint32_t(neg) ^ (p.s1 & uint32_t(k))) & 1 : 0;
}
[[gnu::always_inline]] inline void diff_out(const diff_part &p, unsigned l, uint64_t k, sint &r) noexcept {
    switch (p.W) {
        case 1: return diff_out_w<1>(p, l, k, r);
        case 2: return diff_out_w<2>(p, l, k, r);
        case 3: return diff_out_w<3>(p, l, k, r);
        case 4: return diff_out_w<4>(p, l, k, r);
        case 5: return diff_out_w<5>(p, l, k, r);
        case 6: return diff_out_w<6>(p, l, k, r);
        case 7: return diff_out_w<7>(p, l, k, r);
        default: return diff_out_w<8>(p, l, k, r);
    }
}
// the same value as a word (it is one: words_fit at the batch's last k)
inline wint diff_word(const diff_part &p, unsigned l, uint64_t k) noexcept {
    const limb *v = p.cur + l;
    const bool neg = v[8 * (p.W - 1)] >> 63;
    const limb m = neg ? limb(0) - v[0] : v[0];
    return wint{m, m ? (uint32_t(neg) ^ (p.s1 & uint32_t(k))) & 1 : 0u};
}

}  // namespace sbn4::series::engine
