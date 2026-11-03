// SPDX-License-Identifier: LGPL-3.0-or-later
// The leaf batch by merges (series_tree::words 0, 1): each term's leaf, then a merge with the accumulator.
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

// [a, b) term by term (b - a <= leaf): the first term's leaf, then merges with one-term right children (every leaf part
// computed, the intermediate nodes complete: a chain of left children needs them all; the last merge only what `need`
// asks). rooms: the node's (its level's: the accumulators' too), S: the merges' slots (an accumulator times one leaf).
void batch(ctx &c, const uint64_t *rooms, const merge_slots &S, uint64_t a, uint64_t b, unsigned need,
           node_value &out) noexcept {
    const series_term &t = c.F.term;
    const uint64_t lr = leaf_room(c.F);
    const unsigned full = c.F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    const uint64_t accr[3] = {rooms[0], rooms[1], c.F.kind == recipe::common ? rooms[2] : lr};
    const auto mk = c.save();
    node_value acc[2], one{};
    for (node_value &v : acc) {
        v.t.p = c.take(accr[0]), v.d.p = c.take(accr[1]), v.u.p = c.take(accr[2]);
        if (!c.e) v.t.n = accr[0], v.d.n = accr[1], v.u.n = accr[2];
    }
    one.t.p = c.take(lr), one.d.p = c.take(lr), one.u.p = c.take(lr);
    auto leaf_of = [&](uint64_t k, node_value &v) {
        if (!c.e) {
            v.t.n = v.d.n = v.u.n = lr / 2;
            return;
        }
        if (t.first.present && k == t.begin) {
            v.t.p[0] = t.first.t, v.t.n = t.first.t ? 1 : 0, v.t.e2 = 0, v.t.neg = t.first.t ? t.first.t_negative : 0;
            v.d.p[0] = t.first.d, v.d.n = 1, v.d.e2 = 0, v.d.neg = 0;
            v.u.p[0] = t.first.u, v.u.n = 1, v.u.e2 = 0, v.u.neg = 0;
            for (value *x : {&v.t, &v.d, &v.u}) {   // the words' powers of two
                if (!x->n) continue;
                const unsigned z = unsigned(__builtin_ctzll(x->p[0]));
                x->p[0] >>= z, x->e2 = z;
            }
            return;
        }
        leaf_value(t, t.P, true, k, v.t);
        leaf_value(t, t.Q, false, k, v.d);
        if (c.F.kind == recipe::common) leaf_value(t, t.R, false, k, v.u);
        else v.u.p[0] = 1, v.u.n = 1, v.u.e2 = 0, v.u.neg = 0;
    };
    leaf_of(a, one);   // in the leaf rooms (a 128-bit factor needs their slack), then into the accumulator
    if (c.e) copy(acc[0].t, one.t), copy(acc[0].d, one.d), copy(acc[0].u, one.u);
    unsigned cur = 0;
    for (uint64_t k = a + 1; k < b; ++k) {
        leaf_of(k, one);
        merge(c, acc[cur], one, a, k, k + 1, k + 1 == b ? need : full, acc[cur ^ 1], accr, S, false);
        cur ^= 1;
    }
    if (c.e)
        for (unsigned x = 0; x < 3; ++x) {
            if (!(need >> x & 1)) continue;
            const value *src = x == 0 ? &acc[cur].t : x == 1 ? &acc[cur].d : &acc[cur].u;
            value *dst = x == 0 ? &out.t : x == 1 ? &out.d : &out.u;
            copy(*dst, *src);
        }
    c.restore(mk);
}

}  // namespace sbn4::series::engine
