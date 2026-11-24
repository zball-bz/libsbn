// SPDX-License-Identifier: LGPL-3.0-or-later
// The limited chain (bits instead of exact nodes): the resident backend of series/ops.hpp and its entries.
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

// The resident backend (series/ops.hpp): handles are slots of frame storage taken in LIFO order (an account when the
// context has no exec: sizes only, the bounds it is given).
struct resident {
    ctx &c;
    struct slot {
        value v;
        limb *base;
        uint64_t room;
        ctx::mark mk;
        bool borrowed;
    };
    slot s[32];
    unsigned count = 0;

    explicit resident(ctx &cc) noexcept : c(cc), s{} {}
    static resident &of(void *p) noexcept { return *static_cast<resident *>(p); }
    series_handle bind(limb *base, uint64_t room) noexcept {
        SBN4_INVARIANT(count < 32, "series: the resident backend's handles");
        slot &k = s[count];
        k.mk = {};
        k.base = base, k.room = room, k.borrowed = true;
        k.v = value{base, c.e ? 0 : room, 0, 0, 0};
        return {count++};
    }
    static series_handle make(void *p, uint64_t room) noexcept {
        resident &r = of(p);
        SBN4_INVARIANT(r.count < 32, "series: the resident backend's handles");
        slot &k = r.s[r.count];
        k.mk = r.c.save();
        k.base = r.c.take(room), k.room = room, k.borrowed = false;
        k.v = value{k.base, r.c.e ? 0 : room, 0, 0, 0};
        return {r.count++};
    }
    static void release(void *p, series_handle h) noexcept {
        resident &r = of(p);
        SBN4_INVARIANT(h.id + 1 == r.count, "series: handles released in the reverse order of their making");
        if (!r.s[h.id].borrowed) r.c.restore(r.s[h.id].mk);
        --r.count;
    }
    static series_meta meta(void *p, series_handle h) noexcept {
        const value &v = of(p).s[h.id].v;
        series_meta m{v.n, v.e2, v.neg, 0, 0};
        if (of(p).c.e && v.n) m.top = top_bit(v);
        return m;
    }
    value &fresh(series_handle h) noexcept {   // an output: written from its room's base
        slot &k = s[h.id];
        k.v.p = k.base;
        return k.v;
    }
    static void node(void *p, uint64_t a, uint64_t b, unsigned need, series_handle t, series_handle d, series_handle u) noexcept {
        resident &r = of(p);
        node_value nv{};
        if (need & need_t) nv.t = r.fresh(t);
        if (need & need_d) nv.d = r.fresh(d);
        if (need & need_u) nv.u = r.fresh(u);
        tree(r.c, a, b, need, nv);
        if (!r.c.e) {   // the account: the bounds
            if (need & need_t) nv.t.n = r.s[t.id].room;
            if (need & need_d) nv.d.n = r.s[d.id].room;
            if (need & need_u) nv.u.n = r.s[u.id].room;
        }
        if (need & need_t) r.s[t.id].v = nv.t;
        if (need & need_d) r.s[d.id].v = nv.d;
        if (need & need_u) r.s[u.id].v = nv.u;
    }
    // the product at the slot of the generic code's bounds xb, yb (the operands' rooms from their windows hold them)
    static void mul(void *p, series_handle out, series_handle x, series_handle y, uint64_t xb, uint64_t yb) noexcept {
        resident &r = of(p);
        const value a = r.s[x.id].v, b = r.s[y.id].v;
        if (r.c.e)
            SBN4_INVARIANT(a.n <= xb && b.n <= yb && r.s[x.id].base + r.s[x.id].room >= a.p + xb &&
                               r.s[y.id].base + r.s[y.id].room >= b.p + yb,
                           "series: a product's operands within their bounds and rooms");
        const plan::slot sl = site(r.c, xb, yb);
        if (!r.c.e) r.c.ns += product_ns(*r.c.tu, xb, yb, r.c.width);
        product(r.c, r.fresh(out), r.s[out.id].room, a, b, sl);
    }
    static void add(void *p, series_handle out, series_handle x, series_handle y) noexcept {
        resident &r = of(p);
        const value a = r.s[x.id].v, b = r.s[y.id].v;
        value &o = r.fresh(out);
        if (r.c.e) sbn4::series::engine::add(o, a, b, r.c.e);
        else o.n = sbn4::algo::max(a.n, b.n) + 2;
    }
    static void scale(void *p, series_handle h, int64_t e) noexcept {
        value &v = of(p).s[h.id].v;
        if (of(p).c.e && v.n) v.e2 += e;
    }
    static void window(void *p, series_handle h, int64_t cut) noexcept {
        if (of(p).c.e) window_from(of(p).s[h.id].v, cut);
    }
    static void truncate(void *p, series_handle h, uint64_t keep) noexcept {
        value &v = of(p).s[h.id].v;
        if (of(p).c.e) series_truncate(v, keep);
        else v.n = sbn4::algo::min(v.n, keep);
    }
    static void assign(void *p, series_handle r, series_handle h, uint64_t keep) noexcept {
        resident &x = of(p);
        value v = x.s[h.id].v;
        value &o = x.fresh(r);
        if (!x.c.e) {
            o.n = sbn4::algo::min(v.n, keep);
            return;
        }
        series_truncate(v, keep);
        SBN4_INVARIANT(v.n <= x.s[r.id].room, "series: an assignment within its room");
        if (v.n >= exec_copy_min) exec_copy(*x.c.e, o.p, v.p, v.n);
        else std::memcpy(o.p, v.p, v.n * 8);
        o.n = v.n, o.e2 = v.e2, o.neg = v.neg;
    }
    static void compact(void *p, series_handle h, uint64_t keep) noexcept {
        resident &x = of(p);
        SBN4_INVARIANT(h.id + 1 == x.count, "series: the last handle made compacts");
        slot &k = x.s[h.id];
        SBN4_INVARIANT(!k.borrowed, "series: borrowed handles are never compacted");
        value v = k.v;
        if (x.c.e) {
            series_truncate(v, keep);
            std::memmove(k.base, v.p, v.n * 8);
        }
        limb *const base = k.base;
        x.c.restore(k.mk);   // the room again from the same mark: the same base, keep limbs
        k.base = x.c.take(keep), k.room = keep;
        SBN4_INVARIANT(!x.c.e || k.base == base, "series: a compacted handle keeps its base");
        k.v = x.c.e ? value{k.base, v.n, v.e2, v.neg, 0} : value{nullptr, sbn4::algo::min(v.n, keep), 0, 0, 0};
    }
    static void read(void *p, series_handle h, value &out) noexcept {
        if (!of(p).c.e) return;
        const slot &k = of(p).s[h.id];
        if (out.p == k.base) {
            if (k.v.n && k.v.p != out.p) std::memmove(out.p, k.v.p, k.v.n * 8);
            out.n = k.v.n, out.e2 = k.v.e2, out.neg = k.v.neg;
        } else {
            copy(out, k.v);
        }
    }
    series_backend backend() noexcept {
        return {this, make, release, meta, node, mul, add, scale, window, truncate, assign, compact, read};
    }
};
// the chain on the resident backend into out.t, out.d (bound directly to caller rooms: zero duplicate N/D buffers)
void chain(ctx &c, const uint64_t *cut, unsigned m, double bits, node_value &out) noexcept {
    resident r{c};
    const series_backend B = r.backend();
    if (m == 1 && c.use) {   // one recorded block (series_small): series_chain's one node and truncation
        const series_handle n = r.bind(out.t.p, c.use->chain_room), d = r.bind(out.d.p, c.use->chain_room);
        B.node(&r, cut[0], cut[1], need_t | need_d, n, d, n);
        B.truncate(&r, n, c.use->chain_words), B.truncate(&r, d, c.use->chain_words_d);
        B.read(&r, n, out.t), B.read(&r, d, out.d);
        B.release(&r, d), B.release(&r, n);
        return;
    }
    // Prepare factored cancellation table ONCE across multi-block chains (m == 1 lets tree() open it directly
    // so query and series_small execute take identical paths).
    fac_scope_state fst_scope{};
    if (m > 1) {
        uint64_t max_blk = 0;
        for (unsigned i = 0; i < m; ++i) max_blk = sbn4::algo::max(max_blk, cut[i + 1] - cut[i]);
        const bool by_rule = !c.opt.gcd_rule || series_exact_room(c.F, part::d, cut[0], cut[m], c.memo) >= cancel_min_limbs;
        fac_scope_open(c, cut[0], cut[m], max_blk, by_rule, fst_scope);
    }

    const uint64_t room = series_chain_room(c.F, cut, m, bits, c.memo);
    const series_handle n = r.bind(out.t.p, room), d = r.bind(out.d.p, room);
    series_chain(c.F, B, cut, m, bits, n, d, c.memo);
    B.read(&r, n, out.t), B.read(&r, d, out.d);
    B.release(&r, d), B.release(&r, n);
    fac_scope_close(c, fst_scope);
}

}  // namespace sbn4::series::engine

namespace sbn4::series {

using namespace engine;

void series_truncate(value &v, uint64_t w) noexcept {
    if (v.n <= w) return;
    const uint64_t d = v.n - w;
    v.p += d, v.n = w, v.e2 += int64_t(64 * d);
}
uint64_t series_limited_room(const series_facts &F, const uint64_t *cut, unsigned m, double bits, bounds_memo *mm) noexcept {
    return series_chain_room(F, cut, m, bits, mm);
}
// the value operations of the resident engine, for other backends (the gate's test backend)
void series_value_mul(const exec &e, value &r, const value &x, const value &y) noexcept {
    if (!x.n || !y.n) {
        r.n = 0, r.neg = 0, r.e2 = 0;
        return;
    }
    const status st = sbn4::mul(e, r.p, x.p, x.n, y.p, y.n);
    SBN4_INVARIANT(st.ok(), "series: a product within its frame");
    r.n = x.n + y.n, r.e2 = x.e2 + y.e2, r.neg = x.neg ^ y.neg;
    trim(r);
}
void series_value_add(value &r, const value &x, const value &y) noexcept { add(r, x, y); }
void series_window(value &v, int64_t cut) noexcept { window_from(v, cut); }
int64_t series_top(const value &v) noexcept { return v.n ? top_bit(v) : 0; }
uint64_t series_limited_bytes(const series_facts &F, const uint64_t *cut, unsigned m, double bits, const series_tree &t,
                              unsigned threads, uint64_t *worker_stack, double *ns, bounds_memo *mm,
                              series_small *record, status *beyond) noexcept {
    ctx c(F, t, nullptr, threads);
    c.rule.beyond = beyond;
    need_cache cache;
    c.cache = &cache;
    bounds_memo own;
    c.memo = mm ? mm : &own;   // (the query's, on its thread)
    if (record && m == 1) *record = series_small{}, c.record = record, c.small_a = cut[0], c.small_b = cut[1];
    node_value out{};
    chain(c, cut, m, bits, out);
    if (worker_stack) *worker_stack = c.stack;
    if (ns) *ns = c.ns;
    return c.peak + 64;
}
void series_limited(const series_facts &F, const uint64_t *cut, unsigned m, double bits, const series_tree &t,
                    const exec &e, node_value &out, const series_small *use) noexcept {
    ctx c(F, t, &e, e.team.t ? e.team.width : 1);
    bounds_memo memo;
    c.memo = &memo;
    if (use && use->on == 1 && m == 1) c.use = use, c.small_a = cut[0], c.small_b = cut[1];
    frame_scope scope(e.stack);
    chain(c, cut, m, bits, out);
}

}  // namespace sbn4::series
