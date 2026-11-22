// SPDX-License-Identifier: LGPL-3.0-or-later
// The leaf batch on words (positive hyper series, e): adjacent terms grouped in a word, one mul_1 pass a group (bsplit.md 4.4,
// libsbn v3's mul_1 batch).
#include "common/algo.hpp"
#include "series/engine/internal.hpp"
#include "series/leaf/values.hpp"

namespace sbn4::series::engine {

// The batch [a, b) on words where its level allows it (level::words): T' = T d + U t, D' = D d, U' = U u per term
// (hyper: U = 1), exact integers to the batch's end, then stripped into the outputs. The frame's takes are batch's.
void word_batch(ctx &c, const uint64_t *rooms, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    const uint64_t lr = leaf_room(c.F);
    const bool common = c.F.kind == recipe::common;
    const uint64_t accr[3] = {rooms[0], rooms[1], common ? rooms[2] : lr};
    const auto mk = c.save();
    limb *buf[2][3];
    for (auto &v : buf)
        for (unsigned x = 0; x < 3; ++x) v[x] = c.take(accr[x]);
    for (unsigned x = 0; x < 3; ++x) c.take(lr);   // (batch's leaf rooms: the same account)
    if (!c.e) {
        c.restore(mk);
        return;
    }
    uint64_t n[2][3] = {};
    uint32_t sg[2][3] = {};
    word_leaf w{};
    SBN4_INVARIANT(leaf_words(c.F, a, w), "series: a word batch's leaf");
    buf[0][0][0] = w.t, n[0][0] = w.t ? 1 : 0, sg[0][0] = w.tn;
    buf[0][1][0] = w.d, n[0][1] = 1, sg[0][1] = w.dn;
    buf[0][2][0] = w.u, n[0][2] = 1, sg[0][2] = w.un;
    unsigned cur = 0;
    const limb one = 1;
    const series_term &st = c.F.term;
    // A hyper series of positive terms (T' = T d + t, D' = D d): consecutive terms' words combined while they fit a
    // word, (t1, d1) then (t2, d2) being (t1 d2 + t2, d1 d2), so a group takes one pass over T (t as mul_1's carry in)
    // and one over D, in place, instead of a zeroing, a multiply, a one-limb multiply-add and its carry over T per term
    // (the same exact integers; e: two terms a word at 10^9 digits). Signed terms take the general loop below.
    const bool positive = positive_hyper(c.F) && !w.tn && !w.dn;
    if (positive) {
        limb *T = buf[0][0], *D = buf[0][1];
        uint64_t tl = n[0][0], dl = 1, k = a + 1;
        // the terms' words: a constant P and one linear factor in Q (e: t = 1, d = k) directly, t and Q's constant
        // from the batch's first leaf (every part one word: the level's admission); else leaf_words per term
        const bool simple = !st.first.present && !st.P.nf && st.Q.nf == 1 && st.Q.f[0].power == 1;
        const linear_factor qf = st.Q.f[0];
        const limb t0 = w.t, qc = simple ? limb(w.d / limb(u128(qf.alpha) * a + qf.beta)) : 0;
        auto term = [&](uint64_t kk, word_leaf &x) {
            if (simple) x.t = t0, x.d = qc * limb(qf.alpha * kk + uint64_t(qf.beta));
            else SBN4_INVARIANT(leaf_words(c.F, kk, x), "series: a word batch's leaf");
        };
        word_leaf x{};
        bool pending = false;   // x: the term k - 1, not yet applied
        for (;;) {
            if (!pending) {
                if (k >= b) break;
                term(k++, x);
            }
            u128 dd = x.d, tt = x.t;   // (|t| d + t' below 2^128: no wrap before the test)
            pending = false;
            while (k < b) {
                term(k++, x);
                const u128 d2 = dd * x.d, t2 = tt * x.d + x.t;
                if ((d2 >> 64) || (t2 >> 64)) {
                    pending = true;
                    break;
                }
                dd = d2, tt = t2;
            }
            SBN4_INVARIANT(tl + 1 <= accr[0] && dl + 1 <= accr[1], "series: a word batch in its rooms");
            const limb ct = core::mul_1(T, T, tl, limb(dd), limb(tt));   // tl 0: tt itself
            if (ct) T[tl++] = ct;
            const limb cd = core::mul_1(D, D, dl, limb(dd));
            if (cd) D[dl++] = cd;
        }
        n[0][0] = tl, n[0][1] = dl, sg[0][0] = sg[0][1] = 0;
    }
    for (uint64_t k = a + 1; k < (positive ? a + 1 : b); ++k) {
        SBN4_INVARIANT(leaf_words(c.F, k, w), "series: a word batch's leaf");
        limb *const *X = buf[cur], *const *Y = buf[cur ^ 1];
        const uint64_t *xn = n[cur];
        uint64_t *yn = n[cur ^ 1];
        const uint32_t *xs = sg[cur];
        uint32_t *ys = sg[cur ^ 1];
        const uint64_t m = sbn4::algo::max(xn[0], common ? xn[2] : 1) + 2;
        SBN4_INVARIANT(m <= accr[0] && xn[1] + 1 <= accr[1] && (!common || xn[2] + 1 <= accr[2]), "series: a word batch in its rooms");
        if (common) ys[0] = word_mac(Y[0], m, X[0], xn[0], xs[0] ^ w.dn, w.d, X[2], xn[2], xs[2] ^ w.tn, w.t);
        else ys[0] = word_mac(Y[0], m, X[0], xn[0], xs[0] ^ w.dn, w.d, &one, 1, w.tn, w.t);
        yn[0] = m;
        while (yn[0] && !Y[0][yn[0] - 1]) --yn[0];
        if (!yn[0]) ys[0] = 0;
        const limb cd = core::mul_1(Y[1], X[1], xn[1], w.d);
        yn[1] = xn[1] + (cd ? 1 : 0), Y[1][xn[1]] = cd, ys[1] = xs[1] ^ w.dn;
        if (common) {
            const limb cu = core::mul_1(Y[2], X[2], xn[2], w.u);
            yn[2] = xn[2] + (cu ? 1 : 0), Y[2][xn[2]] = cu, ys[2] = xs[2] ^ w.un;
        }
        cur ^= 1;
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1) strip_into(*outs[x], buf[cur][x], n[cur][x], sg[cur][x]);
    c.restore(mk);
}

}  // namespace sbn4::series::engine
