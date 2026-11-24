// SPDX-License-Identifier: LGPL-3.0-or-later
// Serial subtrees: one set of rooms per level, the cancellation's simulation and division, the nodes down to the
// leaf batches, the subtree's root (its cancellation feed and finite-difference tables).
#include "common/algo.hpp"
#include "series/engine/internal.hpp"
#include "series/leaf/values.hpp"
#include "series/leaf/diff.hpp"

namespace sbn4::series::engine {

// ---- The cancellation's simulation (series/cancel.hpp): a cancelling node's tree on the tracked primes' vectors ----
// The tree [a, b) as snode runs it (halves at the term midpoint, leaf batches of at most c.leaf terms), on vectors of
// c.cp->vec_bytes: each leaf's chain (rows eq, er from term a0, lanes bytes a term) and each merge; their g's (a
// chain's: the sum of its steps') into rec[at ..] in post-order, as snode meets them; u, d the node's U and D.
void simulate(const ctx &c, uint64_t a, uint64_t b, uint64_t a0, const uint8_t *eq, const uint8_t *er, uint8_t *u,
              uint8_t *d, uint8_t *rec, uint32_t &at) noexcept {
    const uint64_t L = c.cp->lanes, V = c.cp->vec_bytes;
    if (b - a <= c.leaf) {
        const uint64_t skip = a < c.F.factored ? sbn4::algo::min(b, c.F.factored) - a : 0;   // the explicit first leaf
        cancel_chain(*c.cp, eq + (a - a0) * L, er + (a - a0) * L, uint32_t(b - a), uint32_t(skip), u, d,
                     rec + uint64_t(at++) * V);
        return;
    }
    const uint64_t m = a + (b - a) / 2;
    alignas(64) uint8_t ul[cancel_vec_bytes], dl[cancel_vec_bytes];
    simulate(c, a, m, a0, eq, er, ul, dl, rec, at);
    simulate(c, m, b, a0, eq, er, u, d, rec, at);
    cancel_merge(*c.cp, ul, dl, u, d, u, d, rec + uint64_t(at++) * V);
}
// The records a cancelling node of at most `rows` terms leaves at most (its leaves of at least (leaf + 1) / 2 terms but
// for one, and their merges).
uint64_t cancel_records(uint64_t rows, uint64_t leaf) noexcept { return 2 * (2 * rows / (leaf + 1) + 2); }
// v /= the record's g where it has one (g's limbs in gl, its room).
void divide_by(const ctx &c, const uint8_t *g, limb *gl, value *const *v, unsigned n) noexcept {
    if (!cancel_any(*c.cp, g)) return;
    uint32_t gn[cancel_max_chunks];
    const unsigned chunks = cancel_expand(gl, *c.cp, g, gn);
    limb *u[3];
    uint64_t len[3];
    for (unsigned i = 0; i < n; ++i) u[i] = v[i]->p, len[i] = v[i]->n;
    const limb *f = gl;
    for (unsigned k = 0; k < chunks; f += gn[k++])   // g's factors one after another (one divisor's chains interleaved)
        if (gn[k] > 1 || f[0] != 1) cancel_div_many(u, len, n, f, gn[k]);
    for (unsigned i = 0; i < n; ++i) v[i]->n = len[i];
}
uint64_t level_room(const ctx &c, part x, uint64_t a, uint64_t b, uint64_t hi, uint64_t lo, bool root) noexcept {
    if (x == part::u && c.F.kind != recipe::common) return 1;   // unused (U = 1)
    if (root) return series_exact_room(c.F, x, a, b, c.memo);
    uint64_t bits = series_bits(c.F, x, b - hi, b, c.memo);
    const bool first = c.F.term.first.present && a == c.F.term.begin;
    if (first) bits = sbn4::algo::max(bits, series_bits(c.F, x, a, a + hi, c.memo));
    const uint64_t tw = sbn4::algo::min(bits, series_twos_min(c.F, x, first ? lo - 1 : lo));
    return (bits - tw) / 64 + 4;
}
// The room of a value the engine itself allocates (a fork's children, a serial subtree's levels below its root): a
// series whose merges share D_R (merge_shared: hyper and common) gives T and D the same room max(T, D), so D's product
// on the shared NTT48 plan (an + bn limbs, an = max(T_L, D_L)) lands directly in out.d and the shorter fresh side
// pads in place without a temporary copy. The caller's rooms (the tree's root: series_exact_room) stay as they are.
uint64_t store_room(const ctx &c, part x, uint64_t a, uint64_t b, uint64_t hi, uint64_t lo, bool root) noexcept {
    const uint64_t r = level_room(c, x, a, b, hi, lo, root);
    if ((x != part::t && x != part::d) || !c.opt.shared) return r;
    if (c.F.kind != recipe::hyper && c.F.kind != recipe::common) return r;
    return sbn4::algo::max(r, level_room(c, x == part::d ? part::t : part::d, a, b, hi, lo, root));
}
merge_slots slots_at(const ctx &c, const uint64_t *lr, const uint64_t *rr, const plan::mul_need *need) noexcept {
    merge_slots m{};
    for (unsigned q = 0; q < c.prog.nprod; ++q) {
        const merge_product &mp = c.prog.prod[q];
        m.s[q].an = operand_room(mp.a, lr, rr), m.s[q].bn = operand_room(mp.b, lr, rr), m.s[q].need = need[q];
    }
    return m;
}
// the batch's operand rooms: the accumulator's (non-common U a leaf's), one leaf's
void batch_rooms(const ctx &c, const uint64_t *room, uint64_t *accr, uint64_t *oner) noexcept {
    const uint64_t lr = leaf_room(c.F);
    accr[0] = room[0], accr[1] = room[1], accr[2] = c.F.kind == recipe::common ? room[2] : lr;
    oner[0] = oner[1] = oner[2] = lr;
}
// every leaf of a subtree ending at b on words: the parts at k = b - 1 bound the rest (the factors and the polynomial's
// bound grow with k) and the first leaf's words
bool words_fit(const ctx &c, uint64_t b) noexcept {
    if (b <= c.F.term.begin + (c.F.term.first.present ? 1 : 0)) return true;
    word_leaf w{};
    const series_term &t = c.F.term;
    if (!product_word(t.Q, b - 1, w.d, w.dn) || (c.F.kind == recipe::common && !product_word(t.R, b - 1, w.u, w.un)))
        return false;
    limb p = 0;
    uint32_t sp = 0;
    if (!product_word(t.P, b - 1, p, sp)) return false;
    if (t.a_words < 2) {   // sum |a_i| k^i in binary64 rounded up (3 (deg + 1) roundings, as poly_log2_upper's)
        double am = 0, kk = 1;
        for (unsigned i = 0; i <= t.a_degree; ++i, kk *= double(b - 1)) {
            const int64_t ci = t.a[i];
            am += (ci < 0 ? double(uint64_t(-(ci + 1)) + 1) : double(ci)) * kk;
        }
        return am * (1 + 3 * double(t.a_degree + 2) * 0x1p-52) * double(p) < 1.8e19;
    }
    long double am = 0, kk = 1;   // sum |a_i| k^i
    for (unsigned i = 0; i <= t.a_degree; ++i, kk *= (long double)(b - 1)) am += a_magnitude(t, i) * kk;
    return am * (long double)p < 1.8e19L;
}
unsigned levels_of(const ctx &c, uint64_t a, uint64_t b, level *lv, bool slots, bool own, const series_small *from) noexcept {
    const uint64_t len = b - a;
    const bool first = c.F.term.first.present && a == c.F.term.begin, common = c.F.kind == recipe::common;
    const bool shared = (c.F.kind == recipe::hyper || common) && c.opt.shared;
    unsigned n = 0;
    for (;;) {
        level &L = *new (&lv[n]) level;   // (constructed here: the callers' tables are storage, level_table)
        const uint64_t hi = level_hi(len, n), lo = level_lo(len, n);
        if (from) {   // the query's record (series_small): the same values, no bounds
            for (unsigned x = 0; x < 3; ++x) L.room[x] = from->room[n][x], L.work[x] = from->work[n][x];
            L.hi = hi, L.merges = hi > c.leaf, L.batches = lo <= c.leaf, L.words = from->words >> n & 1;
            ++n;
            if (!L.merges) break;
            SBN4_INVARIANT(n < from->levels, "series: a recorded subtree's levels");
            continue;
        }
        // the level's bits of each part once (level_room's, store_room's and the batches' are the same bound: the
        // rightmost node of the longer length, the leftmost with the first leaf; the root's [a, b) itself)
        uint64_t bits[3] = {0, 0, 0};
        for (unsigned x = 0; x < 3; ++x) {
            if (x == 2 && !common) continue;
            bits[x] = series_bits(c.F, part(x), b - hi, b, c.memo);
            if (first && n) bits[x] = sbn4::algo::max(bits[x], series_bits(c.F, part(x), a, a + hi, c.memo));
        }
        // the rooms as level_room / store_room give them (the root's: the caller's, exact; own: a fork's, store_room's)
        for (unsigned x = 0; x < 3; ++x) {
            if (x == 2 && !common) {
                L.room[x] = 1;
                continue;
            }
            const uint64_t tw = n == 0 ? series_twos(c.F, part(x), a, b, c.memo)
                                       : sbn4::algo::min(bits[x], series_twos_min(c.F, part(x), first ? lo - 1 : lo));
            L.room[x] = (bits[x] - tw) / 64 + 4;
        }
        if (shared && (n || own)) {
            const uint64_t td = sbn4::algo::max(L.room[0], L.room[1]);
            L.room[0] = L.room[1] = td;
        }
        L.hi = hi, L.merges = hi > c.leaf, L.batches = lo <= c.leaf, L.words = 0;
        for (unsigned x = 0; x < 3; ++x)   // the exact batches' integers: the level's longest batch at its end bounds
            L.work[x] = !L.batches || (x == 2 && !common) ? 1 : bits[x] / 64 + 3;   // every node there
        if (L.batches && c.F.kind != recipe::binary && words_fit(c, b)) {
            const uint64_t twd = series_twos_min(c.F, part::d, lo), twu = series_twos_min(c.F, part::u, lo);
            L.words = twd <= 128 && twu <= 128;   // the rooms' slack (4 limbs) holds the working limbs and the twos
        }
        ++n;
        if (!L.merges) break;
        SBN4_INVARIANT(n < max_levels, "series: a serial subtree's levels");
    }
    if (slots)
        for (unsigned l = 0; l < n; ++l) {
            level &L = lv[l];
            if (L.merges) {
                const merge_slots m = slots_of(c, lv[l + 1].room, lv[l + 1].room);
                for (unsigned q = 0; q < 4; ++q) L.merge[q] = m.s[q].need;
            }
            if (L.batches) {
                uint64_t accr[3], oner[3];
                batch_rooms(c, L.room, accr, oner);
                const merge_slots m = slots_of(c, accr, oner);
                for (unsigned q = 0; q < 4; ++q) L.leaf[q] = m.s[q].need;
            }
        }
    return n;
}
// The account visits one node per (level, need, length) and replays the rest: a node's subtree is a function of its
// length, and every node of a level takes the same (its rooms, its children's, its products' slots: all its level's).
// The fused routes size their transforms by each merge's own bounds, so with a forced one the account visits every
// node.
// With the tree's cancellation (c.feed at a run, c.cp at the account), a node of at most span terms writes its vectors
// into vec (2 primes entries); a merge of two such children cancels g = min(U_L, D_R) first.
// With the serial subtree's cancellation, a node of at most cp->rows terms not inside such a node cancels: at a run its
// rows come from the feed and its tree is simulated first (its g's recorded); inside it each leaf divides its values by
// its chain's G, each merge U_L and D_R by its g, as the records say in post-order (series/cancel.hpp).
// ---- Upper-tree factored cancellation (SieveDivExact, series/cancel/factored.hpp) ----
namespace {

void sum_cancel_rec(const cancel_plan &cp, const uint8_t *rec, uint32_t count, uint32_t *g_lane) noexcept {
    std::memset(g_lane, 0, size_t(cp.lanes) * sizeof(uint32_t));
    const size_t V = cp.vec_bytes;
    const size_t o = 2 * size_t(cp.w16);
    for (uint32_t r = 0; r < count; ++r) {
        const uint8_t *g = rec + uint64_t(r) * V;
        for (uint32_t i = 0; i < cp.w16; ++i) {
            uint16_t v;
            std::memcpy(&v, g + 2 * i, 2);
            g_lane[i] += v;
        }
        for (uint32_t i = 0; i < cp.w8; ++i) g_lane[cp.w16 + i] += g[o + i];
    }
}

}  // namespace

void snode(ctx &c, const level *lv, unsigned l, uint64_t a, uint64_t b, unsigned need, node_value &out,
           uint64_t *memo, cancel_cursor *cc) noexcept;

// ---- SieveDivExact: exact sieved g + subquadratic divexact pair + full merge_shared ----
void dnode_run(ctx &c, const level *lv, unsigned l, uint64_t a, uint64_t b, uint64_t block_A, uint64_t block_B,
               uint64_t block_max_cp, unsigned need, uint64_t fac_leaf, node_value &out,
               fac_pe *fu_buf, uint32_t fu_cap, fac_list &out_fu,
               fac_pe *fd_buf, uint32_t fd_cap, fac_list &out_fd, uint64_t *dmemo) noexcept {
    const level &L = lv[l];
    const bool want_d = (need & need_d) != 0;
    const bool want_u = (need & need_u) != 0;
    uint64_t *mk_memo = nullptr, at0 = 0, peak0 = 0;
    if (dmemo) {
        const uint64_t idx = ((((uint64_t(l) * 4 + ((need >> 1) & 3u)) * 2 + (a == block_A)) * 2 + (b == block_B)) * 2) +
                             (b - a == L.hi);
        mk_memo = &dmemo[idx];
        if (*mk_memo != UINT64_MAX) {
            c.peak = sbn4::algo::max(c.peak, c.at + *mk_memo);
            return;
        }
        at0 = c.at, peak0 = c.peak, c.peak = c.at;
    }

    if (b - a <= fac_leaf) {
        c.rec_count = 0;
        const bool fac0 = c.fac_on;
        c.fac_on = false;
        snode(c, lv, l, a, b, need, out, nullptr, nullptr);
        c.fac_on = fac0;

        const bool want_fu = want_u && b < block_B;
        const bool want_fd = want_d && a > block_A;
        if (!c.e) {
            c.need_scratch(fac_prog_leaf_scratch_bytes(*c.ff, c.fac_nsmall, b - a));
            out_fu = {fu_buf, 0}, out_fd = {fd_buf, 0};
        } else {
            uint32_t g_lane[cancel_lanes];
            const uint32_t *gp = nullptr;
            if (c.cancel_on && c.cp && c.rec_count) {
                sum_cancel_rec(*c.cp, c.rec, c.rec_count, g_lane);
                gp = g_lane;
            }
            fac_sieve_leaf_prog(c.F, *c.ff, *c.fpt, *c.fpcur, block_B, block_max_cp,
                                a, b, want_fu, want_fd, c.cancel_on ? c.cp : nullptr, gp, *c.e,
                                fu_buf, fu_cap, out_fu, fd_buf, fd_cap, out_fd);
        }
        if (mk_memo) *mk_memo = c.peak - at0, c.peak = sbn4::algo::max(peak0, c.peak);
        return;
    }

    const uint64_t m = a + (b - a) / 2;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    const level &C = lv[l + 1];
    const auto mk = c.save();

    node_value Lv{}, Rv{};
    value *lp[3] = {&Lv.t, &Lv.d, &Lv.u}, *rp[3] = {&Rv.t, &Rv.d, &Rv.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (nl >> x & 1) lp[x]->p = c.take(C.room[x]), lp[x]->n = c.e ? 0 : C.room[x];
        if (nr >> x & 1) rp[x]->p = c.take(C.room[x]), rp[x]->n = c.e ? 0 : C.room[x];
    }

    auto take_pe = [&](uint32_t cap) -> fac_pe * {
        return cap ? reinterpret_cast<fac_pe *>(c.take((uint64_t(cap) * sizeof(fac_pe) + 7) / 8)) : nullptr;
    };
    const uint32_t l_fu_cap = fac_prog_list_cap(*c.ff, c.fac_nprimes, c.fac_max_cancel, false);
    const uint32_t l_fd_cap = (want_d && a > block_A) ? fac_prog_list_cap(*c.ff, c.fac_nprimes, c.fac_max_cancel, true) : 0;
    const uint32_t r_fu_cap = (want_u && b < block_B) ? fac_prog_list_cap(*c.ff, c.fac_nprimes, c.fac_max_cancel, false) : 0;
    const uint32_t r_fd_cap = fac_prog_list_cap(*c.ff, c.fac_nprimes, c.fac_max_cancel, true);
    fac_pe *l_fu_buf = take_pe(l_fu_cap);
    fac_pe *l_fd_buf = take_pe(l_fd_cap);
    fac_pe *r_fu_buf = take_pe(r_fu_cap);
    fac_pe *r_fd_buf = take_pe(r_fd_cap);
    fac_list l_fu{}, l_fd{}, r_fu{}, r_fd{};

    dnode_run(c, lv, l + 1, a, m, block_A, block_B, block_max_cp, nl, fac_leaf, Lv,
              l_fu_buf, l_fu_cap, l_fu, l_fd_buf, l_fd_cap, l_fd, dmemo);
    dnode_run(c, lv, l + 1, m, b, block_A, block_B, block_max_cp, nr, fac_leaf, Rv,
              r_fu_buf, r_fu_cap, r_fu, r_fd_buf, r_fd_cap, r_fd, dmemo);

    // Cancel common primes between Lv.u and Rv.d if ROI > 1 (scoped so divexact scratch never overlaps merge scratch!)
    {
        const auto mk_div = c.save();
        const uint64_t g_room = sbn4::algo::min(C.room[1], C.room[2]);
        const uint64_t max_n = sbn4::algo::max(C.room[1], C.room[2]);
        const uint32_t g_cap = sbn4::algo::min(l_fu_cap, r_fd_cap);
        if (!c.e) {
            (void)take_pe(g_cap + 1);
            (void)c.take(g_room + 4);
            c.need_scratch(sbn4::algo::max(fac_expand_scratch_bytes(g_cap, g_room, c.rule),
                                           fac_divexact_bytes(max_n, g_room, c.rule)));
            if (c.width > 1) c.stack = sbn4::algo::max<uint64_t>(c.stack, plan::mul_worker_stack_max());
        } else if (l_fu.n && r_fd.n && Lv.u.n && Rv.d.n) {
            fac_pe *g_buf = take_pe(sbn4::algo::min(l_fu.n, r_fd.n) + 1);
            uint32_t ng = 0;
            const uint64_t g_bits = fac_cancel_extract(l_fu, r_fd, g_buf, ng);
            const uint64_t ratio = c.tree_len / (b - a);
            const unsigned K = ratio > 1 ? unsigned(63 - __builtin_clzll(ratio)) : 0u;
            const uint64_t g_limbs = (g_bits + 63) / 64;
            const uint64_t n_limbs = (Lv.u.n + Rv.d.n + 1) / 2;
            bool do_div = false;
            if (ng > 0 && g_bits >= 64) {
                if (g_limbs <= 8) do_div = g_bits * (K + 1) * 3 >= n_limbs * (4 * g_limbs + 8);
                else if (g_limbs <= 32) do_div = g_limbs * (K + 1) * 10 >= n_limbs * 2;
                else do_div = g_limbs * (K + 1) * 10 >= n_limbs * 3;
            }
            if (do_div) {
                limb *g_limbs_buf = c.take(g_room + 4);
                const uint64_t gn = fac_expand(*c.e, g_limbs_buf, g_room, {g_buf, ng}, c.rule);
                if (gn > 1 && fac_divexact_pair(*c.e, Lv.u, Rv.d, g_limbs_buf, gn, c.rule)) {
                    fac_subtract(l_fu, {g_buf, ng});
                    fac_subtract(r_fd, {g_buf, ng});
                }
            }
        }
        c.restore(mk_div);
    }

    // Standard merge with full merge_shared (D_R and U_L shared spectra!)
    merge(c, Lv, Rv, a, m, b, need, out, L.room, slots_at(c, C.room, C.room, L.merge), true, l || c.own_root);

    if (c.e) {
        if (want_u && b < block_B) {
            out_fu = fac_merge_add(fu_buf, l_fu, r_fu);
            SBN4_INVARIANT(out_fu.n <= fu_cap, "factored divexact: parent fu_cap");
        } else {
            out_fu = {nullptr, 0};
        }
        if (want_d && a > block_A) {
            out_fd = fac_merge_add(fd_buf, l_fd, r_fd);
            SBN4_INVARIANT(out_fd.n <= fd_cap, "factored divexact: parent fd_cap");
        } else {
            out_fd = {nullptr, 0};
        }
    } else {
        out_fu = {fu_buf, 0}, out_fd = {fd_buf, 0};
    }

    c.restore(mk);
    if (mk_memo) *mk_memo = c.peak - at0, c.peak = sbn4::algo::max(peak0, c.peak);
}

[[gnu::noinline]] void dnode_entry(ctx &c, const level *lv, unsigned l, uint64_t a, uint64_t b, uint64_t bmax,
                                   unsigned need, uint64_t fac_leaf, node_value &out) noexcept {
    fac_list dummy_fu{}, dummy_fd{};
    if (!c.e) {
        uint64_t dmemo_buf[max_levels * 32];
        sbn4::algo::fill(dmemo_buf, dmemo_buf + max_levels * 32, UINT64_MAX);
        dnode_run(c, lv, l, a, b, a, b, bmax, need, fac_leaf, out, nullptr, 0, dummy_fu, nullptr, 0, dummy_fd, dmemo_buf);
    } else {
        dnode_run(c, lv, l, a, b, a, b, bmax, need, fac_leaf, out, nullptr, 0, dummy_fu, nullptr, 0, dummy_fd, nullptr);
    }
}

void snode(ctx &c, const level *lv, unsigned l, uint64_t a, uint64_t b, unsigned need, node_value &out,
           uint64_t *memo, cancel_cursor *cc) noexcept {
    const level &L = lv[l];
    const bool leafy = b - a <= c.leaf;
    uint64_t *k = nullptr, at0 = 0, peak0 = 0;
    if (memo) {
        k = &memo[(uint64_t(l) * 8 + need) * 2 + (b - a == L.hi)];
        if (*k != UINT64_MAX) {
            c.peak = sbn4::algo::max(c.peak, c.at + *k);
            return;
        }
        at0 = c.at, peak0 = c.peak, c.peak = c.at;
    }
    const uint64_t fac_leaf = c.cp ? uint64_t(c.cp->rows) : uint64_t(512);
    if (c.fac_on && !cc && b - a > fac_leaf && b - a <= c.fac_span) {
        const uint64_t bmax = fac_block_cancel_bound(c.F, *c.ff, a, b);
        dnode_entry(c, lv, l, a, b, bmax, need, fac_leaf, out);
        if (memo) *k = c.peak - at0, c.peak = sbn4::algo::max(peak0, c.peak);
        return;
    }
    cancel_cursor root{nullptr, 0};
    if (c.cancel_on && !cc && b - a <= c.cp->rows) {   // a cancelling node
        if (c.e) {
            const uint32_t Ln = c.cp->lanes;
            const uint64_t f0 = sbn4::algo::min(sbn4::algo::max(a, c.F.factored), b), z = f0 - a;
            std::memset(c.rows_q, 0, z * Ln), std::memset(c.rows_r, 0, z * Ln);
            if (b > f0) cancel_rows(c.feed, uint32_t(b - f0), c.rows_q + z * Ln, c.rows_r + z * Ln);
            alignas(64) uint8_t u[cancel_vec_bytes], d[cancel_vec_bytes];
            uint32_t at = 0;
            simulate(c, a, b, a, c.rows_q, c.rows_r, u, d, c.rec, at);
            c.rec_count = at;
            root.rec = c.rec;
        }
        cc = &root;
    }
    if (leafy) {
        if (L.words && c.opt.words && (c.opt.words < 2 || (c.opt.words == 2 && positive_hyper(c.F))))
            word_batch(c, L.room, a, b, need, out);
        else if (c.opt.words >= 2) exact_batch(c, L.work, a, b, need, out);
        else {
            uint64_t accr[3], oner[3];
            batch_rooms(c, L.room, accr, oner);
            batch(c, L.room, slots_at(c, accr, oner, L.leaf), a, b, need, out);
        }
        if (cc) {   // the chain's G (it divides the leaf's D: the room of D's limbs)
            const auto mk = c.save();
            limb *gl = c.take(L.room[1] + 2 + cancel_max_chunks);   // (G divides the leaf's D; its factors' tops)
            if (c.e) {
                value *v[3] = {&out.t, &out.d, &out.u};
                value *sel[3];
                unsigned n = 0;
                for (unsigned x = 0; x < 3; ++x)
                    if (need >> x & 1) sel[n++] = v[x];
                divide_by(c, cc->rec + uint64_t(cc->at++) * c.cp->vec_bytes, gl, sel, n);
            }
            c.restore(mk);
        }
    } else {
        const uint64_t m = a + (b - a) / 2;
        const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
        const level &C = lv[l + 1];
        const auto mk = c.save();
        node_value Lv{}, Rv{};
        value *lp[3] = {&Lv.t, &Lv.d, &Lv.u}, *rp[3] = {&Rv.t, &Rv.d, &Rv.u};
        for (unsigned x = 0; x < 3; ++x) {
            if (nl >> x & 1) lp[x]->p = c.take(C.room[x]), lp[x]->n = c.e ? 0 : C.room[x];
            if (nr >> x & 1) rp[x]->p = c.take(C.room[x]), rp[x]->n = c.e ? 0 : C.room[x];
        }
        limb *gl = cc ? c.take(C.room[1] + 2 + cancel_max_chunks) : nullptr;   // g's factors (g divides D_R)
        snode(c, lv, l + 1, a, m, nl, Lv, memo, cc);
        snode(c, lv, l + 1, m, b, nr, Rv, memo, cc);
        if (cc && c.e) {
            value *sel[2] = {&Lv.u, &Rv.d};
            divide_by(c, cc->rec + uint64_t(cc->at++) * c.cp->vec_bytes, gl, sel, 2);
        }
        merge(c, Lv, Rv, a, m, b, need, out, L.room, slots_at(c, C.room, C.room, L.merge), true, l || c.own_root);
        c.restore(mk);
    }
    if (memo) *k = c.peak - at0, c.peak = sbn4::algo::max(peak0, c.peak);
}
// With the tree's cancellation, the subtree's feed (its factored terms in order, as its leaves come) and the scratch
// of its cancelling nodes (their rows and records).
void serial_root(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out, bool own) noexcept {
    level_table tab;
    level *const lv = tab.data();
    const bool small = !own && c.small_root(a, b);   // the block's root (series_small)
    const unsigned nlv = levels_of(c, a, b, lv, true, own, small && c.use ? c.use : nullptr);
    if (small && c.record) {   // the account: the levels into the record, where they fit it
        series_small &r = *c.record;
        bool fits = nlv <= series_small_levels;
        for (unsigned l = 0; l < nlv && fits; ++l)
            for (unsigned x = 0; x < 3; ++x) fits = fits && lv[l].room[x] < (uint64_t(1) << 32) && lv[l].work[x] < (uint64_t(1) << 32);
        if (fits) {
            r.levels = uint8_t(nlv), r.words = 0;
            for (unsigned l = 0; l < nlv; ++l) {
                for (unsigned x = 0; x < 3; ++x) r.room[l][x] = uint32_t(lv[l].room[x]), r.work[l][x] = uint32_t(lv[l].work[x]);
                r.words |= uint32_t(lv[l].words) << l;
            }
            r.on |= 2;   // (the levels recorded; the plan sets on once the chain's are too)
        }
    }
    const bool own0 = c.own_root;
    c.own_root = own;
    const auto mk = c.save();
    diff_gen dg;   // exact_batch's leaf parts by differences (their tables for this subtree's leaves)
    diff_gen *const gen0 = c.gen;
    c.gen = nullptr;
    if (c.opt.diffs && c.opt.words >= 2 && !(c.opt.words == 2 && positive_hyper(c.F))) {
        diff_open(c, a, b, dg);
        if (dg.parts && c.e) c.gen = &dg;
    }
    const bool on0 = c.cancel_on;
    cancel_feed *const feed0 = c.feed;
    uint8_t *const q0 = c.rows_q, *const r0 = c.rows_r;
    uint8_t *const rec0 = c.rec;
    const bool fac_on0 = c.fac_on;
    fac_prog_cursor *const fpcur0 = c.fpcur;
    c.cancel_on = false, c.feed = nullptr;
    c.fac_on = false, c.fpcur = nullptr;
    const uint64_t from = sbn4::algo::max(a, c.F.factored);
    if (c.cp && from < b) {
        const uint64_t rows = uint64_t(c.cp->rows) * c.cp->lanes;
        limb *fs = c.take(c.cp->feed_bytes / 8), *rq = c.take((rows + 7) / 8), *rr = c.take((rows + 7) / 8);
        limb *rc = c.take((cancel_records(c.cp->rows, c.leaf) * c.cp->vec_bytes + 7) / 8);
        c.cancel_on = true;
        if (c.e) {
            c.feed = cancel_open(*c.cp, c.ct, from, fs);
            c.rows_q = reinterpret_cast<uint8_t *>(rq), c.rows_r = reinterpret_cast<uint8_t *>(rr);
            c.rec = reinterpret_cast<uint8_t *>(rc);
        }
    }
    fac_prog_cursor fpcur_local{};
    const uint64_t fac_leaf = c.cp ? uint64_t(c.cp->rows) : uint64_t(512);
    if (c.ff && from < b && b - a > fac_leaf) {
        const uint64_t cur_bytes = fac_prog_cursor_bytes(*c.ff, c.fpc);
        limb *cur_mem = c.take(cur_bytes / 8);
        c.fac_on = true;
        if (c.e) {
            frame cur_fr(reinterpret_cast<uint8_t *>(cur_mem), cur_bytes);
            fac_prog_cursor_init(*c.fpt, from, cur_fr, fpcur_local);
            c.fpcur = &fpcur_local;
        }
    }
    const bool replay = !c.e && (c.route == merge_route::automatic || c.route == merge_route::products);
    if (!replay) snode(c, lv, 0, a, b, need, out, nullptr, nullptr);
    else {
        uint64_t memo[max_levels * 16];   // (indexed (level 8 + need) 2 + longer: the table's levels only)
        sbn4::algo::fill(memo, memo + nlv * 16, UINT64_MAX);
        snode(c, lv, 0, a, b, need, out, memo, nullptr);
    }
    c.cancel_on = on0, c.feed = feed0, c.rows_q = q0, c.rows_r = r0, c.rec = rec0;
    c.fac_on = fac_on0, c.fpcur = fpcur0;
    c.gen = gen0;
    c.restore(mk);
    c.own_root = own0;
}

}  // namespace sbn4::series::engine
