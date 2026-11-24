// SPDX-License-Identifier: LGPL-3.0-or-later
// The finite-difference generator's start: the part's polynomial's coefficients mod 2^(64 W), the tables at k0, the
// tables a serial subtree opens.
#include "common/algo.hpp"
#include "series/engine/internal.hpp"
#include "series/leaf/exact.hpp"
#include "series/leaf/diff.hpp"
#include "series/leaf/backend.hpp"

namespace sbn4::series::engine {

constexpr diff_fill_fn diff_fills[2][diff_max_limbs] = {
    {diff_fill1<1>, diff_fill1<2>, diff_fill1<3>, diff_fill1<4>, diff_fill1<5>, diff_fill1<6>, diff_fill1<7>, diff_fill1<8>},
    {diff_step8<1>, diff_step8<2>, diff_step8<3>, diff_step8<4>, diff_step8<5>, diff_step8<6>, diff_step8<7>, diff_step8<8>}};
// co (rows of W limbs, degree d) = part X's polynomial: (-1)^sign0 c, times each factor's (alpha k + beta) power
// times, P: then times a(k); cx: |c| (cn limbs); y: (d + 1) W limbs, tmp: W
void diff_coeffs(const series_term &t, const struct product &X, bool is_p, const limb *cx, uint64_t cn, unsigned W,
                 unsigned d, limb *co, limb *y, limb *tmp) noexcept {
    std::memset(co, 0, uint64_t(d + 1) * W * 8);
    for (unsigned j = 0; j < W && j < cn; ++j) co[j] = cx[j];
    if (X.sign0) tc_neg(co, W);
    unsigned deg = 0;
    for (unsigned i = 0; i < X.nf; ++i)
        for (uint32_t e = 0; e < X.f[i].power; ++e, ++deg) {   // co(k) *= alpha k + beta: from the top
            const uint64_t al = X.f[i].alpha;
            const int64_t be = X.f[i].beta;
            for (unsigned r = deg + 2; r-- > 0;) {   // rows deg + 1 .. 0
                limb *cr = co + uint64_t(r) * W;
                tc_mul(cr, cr, W, be < 0 ? uint64_t(0) - uint64_t(be) : uint64_t(be));
                if (be < 0) tc_neg(cr, W);
                if (r) tc_mul(tmp, cr - W, W, al), tc_add(cr, tmp, W);
            }
        }
    if (!is_p) return;
    std::memset(y, 0, uint64_t(d + 1) * W * 8);
    for (unsigned r = 0; r <= deg; ++r)
        for (unsigned i = 0; i <= t.a_degree; ++i) {
            if (t.a_words < 2) {
                tc_addmul(y + uint64_t(r + i) * W, co + uint64_t(r) * W, W, t.a[i], tmp);
                continue;
            }
            // wide: a limb at a time, limb j shifted j limbs (mod 2^(64 W))
            uint64_t w[max_a_limbs];
            bool neg;
            const unsigned n = a_coefficient(t, i, w, neg);
            for (unsigned j = 0; j < n && j < W; ++j) {
                if (!w[j]) continue;
                tc_mul(tmp, co + uint64_t(r) * W, W - j, w[j]);
                limb *dst = y + uint64_t(r + i) * W + j;
                if (neg) tc_sub(dst, tmp, W - j);
                else tc_add(dst, tmp, W - j);
            }
        }
    std::memcpy(co, y, uint64_t(d + 1) * W * 8);
}
// part p's table at k0 (lanes of step `lanes`) from its coefficients co; y: (d + 1) W limbs
void diff_table(diff_part &p, const limb *co, uint64_t k0, unsigned lanes, limb *y) noexcept {
    const unsigned W = p.W, d = p.d;
    for (unsigned l = 0; l < lanes; ++l) {
        for (unsigned i = 0; i <= d; ++i) {   // the value at k0 + l + lanes i by Horner
            limb *v = y + uint64_t(i) * W;
            const uint64_t k = k0 + l + uint64_t(lanes) * i;
            std::memcpy(v, co + uint64_t(d) * W, W * 8);
            for (unsigned r = d; r-- > 0;) tc_mul(v, v, W, k), tc_add(v, co + uint64_t(r) * W, W);
        }
        for (unsigned r = 1; r <= d; ++r)
            for (unsigned i = d; i >= r; --i) tc_sub(y + uint64_t(i) * W, y + uint64_t(i - 1) * W, W);
        for (unsigned i = 0; i <= d; ++i)
            for (unsigned j = 0; j < W; ++j) p.tab[(uint64_t(i) * W + j) * lanes + l] = y[uint64_t(i) * W + j];
    }
}
// the tables at k0: cur holds [k0, k0 + 8)
[[gnu::noinline]] void diff_start(const ctx &c, diff_gen &g, uint64_t k0) noexcept {
    const series_term &t = c.F.term;
    const struct product *X[3] = {&t.P, &t.Q, &t.R};
    limb *const cx = g.scratch, *const co = cx + leaf_room(c.F);
    for (unsigned x = 0; x < 3; ++x) {
        if (!(g.parts >> x & 1)) continue;
        diff_part &p = g.p[x];
        limb *const y = co + uint64_t(p.d + 1) * p.W, *const tmp = y + uint64_t(p.d + 1) * p.W;
        diff_coeffs(t, *X[x], x == 0, cx, exact_constant(*X[x], cx), p.W, p.d, co, y, tmp);
        diff_table(p, co, k0, g.lanes, y);
        if (g.lanes == 1) p.fill(p.tab, p.cur, p.d);
    }
    g.kb = k0, g.next = k0;
}
// part x's bits at k <= kmax at most: its constant's, its factors' at kmax, P: |a(k)| <= sum |a_i| kmax^i
uint64_t diff_part_bits(const series_facts &F, unsigned x, uint64_t kmax) noexcept {
    const series_term &t = F.term;
    const struct product &X = x == 0 ? t.P : x == 1 ? t.Q : t.R;
    uint64_t bits = x == 0 ? F.bits_cp : x == 1 ? F.bits_cq : F.bits_cr;
    for (unsigned i = 0; i < X.nf; ++i) {
        const u128 v = u128(X.f[i].alpha) * kmax + (X.f[i].beta > 0 ? uint64_t(X.f[i].beta) : 0);
        bits += uint64_t(X.f[i].power) * (128 - (v >> 64 ? __builtin_clzll(uint64_t(v >> 64)) : 64 + __builtin_clzll(uint64_t(v) | 1)));
    }
    if (x == 0) {   // |a(k)| <= sum |a_i| kmax^i (2 bits for the long double's rounding)
        long double am = 0, kk = 1;
        for (unsigned i = 0; i <= t.a_degree; ++i, kk *= (long double)kmax) am += a_magnitude(t, i) * kk;
        bits += uint64_t(std::log2(am + 1)) + 2;
    }
    return bits;
}
// The serial subtree [a, b)'s tables (g; their takes the account's too): each part of degree <= diff_max_degree whose
// bound at b - 1 takes <= diff_max_limbs limbs with its sign bit, in a subtree of at least diff_min_terms leaves on
// the factored form
void diff_open(ctx &c, uint64_t a, uint64_t b, diff_gen &g) noexcept {
    const series_term &t = c.F.term;
    const uint64_t a1 = t.first.present && a == t.begin ? a + 1 : a;
    if (b <= a1) return;
    g.lanes = c.opt.diffs >= 2 ? 8 : 1;
    const struct product *X[3] = {&t.P, &t.Q, &t.R};
    uint64_t dmax = 0, wmax = 0;
    for (unsigned x = 0; x < (c.F.kind == recipe::common ? 3u : 2u); ++x) {
        uint64_t d = x == 0 ? t.a_degree : 0;
        for (unsigned i = 0; i < X[x]->nf; ++i) d += X[x]->f[i].power;
        const uint64_t W = (diff_part_bits(c.F, x, b - 1) + 64) / 64;
        if (d > diff_max_degree || W > diff_max_limbs || b - a1 < diff_min_terms(unsigned(d), g.lanes)) continue;
        diff_part &p = g.p[x];
        p.d = unsigned(d), p.W = unsigned(W), p.s1 = X[x]->sign1, p.fill = diff_fills[g.lanes == 8][W - 1];
        p.tab = c.take((d + 1) * W * g.lanes);
        p.cur = g.lanes == 8 ? p.tab : c.take(8 * W);
        g.parts |= 1u << x;
        dmax = sbn4::algo::max(dmax, d), wmax = sbn4::algo::max(wmax, W);
    }
    if (g.parts) g.scratch = c.take(leaf_room(c.F) + 2 * (dmax + 1) * wmax + wmax);
}

}  // namespace sbn4::series::engine
