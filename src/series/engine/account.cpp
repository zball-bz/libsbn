// SPDX-License-Identifier: LGPL-3.0-or-later
// The cost estimate: products, passes, merges and serial subtrees from the tuning's measured costs.
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

// A product's time (ns) on up to `threads` ranks: the tuning's measured route by the total at the width the rule
// takes (tuning::bcost.total serial, bcost_w[class].total on a team: lines per 1/8 octave, timed at an = 3 bn), an
// unbalanced shape as chunks of 3 bn x bn; below the measured totals (3 tune_bcost_bn_lo) quadratic from there, above
// the last measured piece (the tuner's cost_an) n log n from there. Choices only (bsplit.md 3.2).
double line_at(const plan::key_table<uint32_t, plan::cost_line> &t, uint64_t T) noexcept {
    const plan::cost_line &l = plan::query(t, T);
    return double(l.base) + double(l.per_limb) * double(T);
}
double product_ns(const plan::tuning &tu, uint64_t an, uint64_t bn, unsigned threads) noexcept {
    if (!an || !bn) return 0;
    if (an < bn) std::swap(an, bn);
    if (an > 3 * bn) return double((an + 3 * bn - 1) / (3 * bn)) * product_ns(tu, 3 * bn, bn, threads);
    const uint64_t T = an + bn;
    const unsigned w = plan::team_width_for(T, threads);
    const auto *tab = &tu.bcost.total;
    const unsigned wc = threads > 8 && T >= plan::ntt48_team_handover(threads, false) ? 16 : w;
    if (wc > 1 && tu.bcost_w[plan::unbal_width_index(wc)].total.count) tab = &tu.bcost_w[plan::unbal_width_index(wc)].total;
    if (!tab->count) return 0.4 * double(T) * std::log2(double(T));
    constexpr uint64_t lo = 3 * plan::tune_bcost_bn_lo;
    if (T < lo) return std::max(line_at(*tab, lo), 1.0) * double(T) * double(T) / double(lo * lo);
    const uint64_t hi = tab->count >= 2 ? tab->key[tab->count - 2] : lo;   // the last finite key
    if (T > hi && hi > lo)
        return line_at(*tab, hi) * double(T) / double(hi) * std::log2(double(T)) / std::log2(double(hi));
    return std::max(line_at(*tab, T), 1.0);
}
// the sums' and copies' passes: about 0.5 ns a limb on one rank, on up to exec_copy_width from exec_copy_min
double pass_ns(uint64_t limbs, unsigned threads) noexcept {
    const unsigned w = limbs >= exec_copy_min ? std::min(threads, exec_copy_width) : 1;
    return 0.5 * double(limbs) / double(w);
}
// a merge's products and sums at children's rooms lr, rr
double merge_ns(const ctx &c, const uint64_t *lr, const uint64_t *rr, unsigned need, unsigned threads) noexcept {
    double ns = 0;
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &o = c.prog.out[x];
        uint64_t sum = 0;
        for (int8_t q : o.prod)
            if (q >= 0) {
                const merge_product &mp = c.prog.prod[q];
                const uint64_t an = operand_room(mp.a, lr, rr), bn = operand_room(mp.b, lr, rr);
                ns += product_ns(*c.tu, an, bn, threads), sum = std::max(sum, an + bn);
            }
        if (o.prod[1] >= 0 || o.plus != operand::none) ns += pass_ns(2 * sum, threads);
    }
    return ns;
}
// a serial subtree on `threads` ranks: per level its merges (its nodes of more than leaf terms) at the next level's
// rooms, its leaf batches' merges (a batch of L terms: L - 1) at about half the level's rooms times one leaf. A level
// has nodes of two consecutive lengths at most (the halves of k and k + 1 are k / 2 or k / 2 + 1 rounded).
double serial_ns(const ctx &c, uint64_t a, uint64_t b, unsigned need, unsigned threads) noexcept {
    level_table tab;
    level *const lv = tab.data();
    const unsigned n = levels_of(c, a, b, lv, false);
    const uint64_t lr = leaf_room(c.F);
    uint64_t len[2] = {b - a, 0}, cnt[2] = {1, 0};   // the level's lengths and their node counts
    double ns = 0;
    for (unsigned l = 0; l < n; ++l) {
        uint64_t merges = 0, batch_merges = 0, nlen[2] = {0, 0}, ncnt[2] = {0, 0};
        for (unsigned i = 0; i < 2; ++i) {
            if (!cnt[i]) continue;
            if (len[i] <= c.leaf) {
                batch_merges += cnt[i] * (len[i] - 1);
                continue;
            }
            merges += cnt[i];
            for (const uint64_t h : {len[i] / 2, len[i] - len[i] / 2}) {   // the children
                unsigned j = 0;
                while (j < 2 && ncnt[j] && nlen[j] != h) ++j;
                SBN4_INVARIANT(j < 2, "series: two lengths a level");
                nlen[j] = h, ncnt[j] += cnt[i];
            }
        }
        const unsigned nd = l == 0 ? need : need_t | need_d | need_u;
        if (merges && l + 1 < n) ns += double(merges) * merge_ns(c, lv[l + 1].room, lv[l + 1].room, nd, threads);
        if (batch_merges) {
            uint64_t half[3], one[3];
            for (unsigned x = 0; x < 3; ++x) half[x] = lv[l].room[x] / 2 + 1, one[x] = lr / 2;
            ns += double(batch_merges) * merge_ns(c, half, one, need_t | need_d | need_u, 1);
        }
        len[0] = nlen[0], len[1] = nlen[1], cnt[0] = ncnt[0], cnt[1] = ncnt[1];
    }
    return ns;
}

}  // namespace sbn4::series::engine

namespace sbn4::series {

using namespace engine;

double series_product_ns(uint64_t an, uint64_t bn, unsigned threads) noexcept {
    return product_ns(plan::default_tuning(), an, bn, threads);
}

}  // namespace sbn4::series
