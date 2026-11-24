// SPDX-License-Identifier: LGPL-3.0-or-later
// The tree: forks decided by the cost estimate, top nodes on parts of the team, the exact node's entries.
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

void tree_body(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out, bool own = false, unsigned depth = 0) noexcept;

// Top-level fork deferral threshold (limbs of node D): above this size, a single merge's NTT48 Bailey multiply already
// saturates the whole team, so sequential L then R on full W avoids stacking parallel fork subframes (-3.5..4.7 GiB at 1e9).
inline uint64_t fork_defer_limbs(uint8_t forks) noexcept {
    if (forks == 1) return uint64_t(1) << 24;   // 16M limbs default (defers only top nodes where NTT48 saturates W)
    if (forks >= 10 && forks <= 30) return uint64_t(1) << forks;
    return 0;   // 0: no forks at all; 2: eager fork from root
}
inline bool defer_fork_here(const ctx &c, uint64_t a, uint64_t b, unsigned threads, unsigned depth) noexcept {
    if (!c.opt.forks || threads < 2 || b - a < 4 * c.leaf || depth >= 5) return false;
    const uint64_t thr = fork_defer_limbs(c.opt.forks);
    return thr != 0 && store_room(c, part::d, a, b, 0, 0, true) >= thr;
}

// A fork's own cost (two regions on the team, the parts' accounts) and the least serial estimate worth a fork
// (2026-11-02, W8 pinned, forks against the serial subtree on the whole team: from an estimate of 50 us, about 0.17 ms
// measured, every fork won: Chudnovsky 1000 terms 0.23 -> 0.17 ms, 2000 0.49 -> 0.24, e 10^4 0.54 -> 0.22, log 2 10^4
// 0.68 -> 0.19, zeta(3) 3000 0.67 -> 0.21; from 10 us the smaller ones lost: Chudnovsky 600 terms 0.13 -> 0.16 ms).
constexpr double fork_ns = 20000, fork_min_ns = 50000;
// The stack a fork part's leader runs on (a worker's): the recursion, the level tables, the products' leader code.
constexpr uint64_t part_stack = 128 << 10;
// The cut of [a, b) for a fork of parts in the ratio theta : 1 - theta (bsplit.md 3.5)
uint64_t split_point(const ctx &c, uint64_t a, uint64_t b, double theta) noexcept {
    if (c.opt.split == tree_split::midpoint) return a + uint64_t(double(b - a) * theta);
    auto mass = [&](uint64_t x, uint64_t y) {
        double s = double(series_bits(c.F, part::t, x, y, c.memo)) + double(series_bits(c.F, part::d, x, y, c.memo));
        if (c.F.kind == recipe::common) s += double(series_bits(c.F, part::u, x, y, c.memo));
        return s;
    };
    const double target = theta * mass(a, b);
    uint64_t lo = a + 1, hi = b - 1;   // the least m with mass(a, m) >= target
    while (lo < hi) {
        const uint64_t m = lo + (hi - lo) / 2;
        if (mass(a, m) >= target) hi = m;
        else lo = m + 1;
    }
    return lo;
}
// The forks of a tree, decided once at its root and accounted once (each part's frame and workers' stack): nodes in
// preorder, a fork's two parts after it; a part that does not fork is a serial subtree.
constexpr unsigned max_fork_nodes = 2 * team_max_width;
struct fork_node {
    uint64_t a, b, mid;
    uint64_t bytes[2], stack[2];   // a fork's parts' accounts
    unsigned need, width, w0;
    int child[2];
    bool fork;
};
struct fork_plan {
    fork_node n[max_fork_nodes];
    unsigned count = 0;
};
// The least estimate of [a, b) on `threads` ranks over the serial subtree and the forks (each part again either);
// with a plan, the decisions of the least into it (node *idx, the parts after it).
double best_ns(const ctx &c, uint64_t a, uint64_t b, unsigned need, unsigned threads, fork_plan *fp, int *idx,
               unsigned depth = 0) noexcept {
    if (fp) {
        SBN4_INVARIANT(fp->count < max_fork_nodes, "series: a tree's fork nodes");
        *idx = int(fp->count);
        fp->n[fp->count++] = fork_node{a, b, 0, {0, 0}, {0, 0}, need, threads, 0, {-1, -1}, false};
    }
    if (!fp && defer_fork_here(c, a, b, threads, depth)) {
        const uint64_t m = split_point(c, a, b, 0.5);
        if (m > a && m < b) {
            const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
            uint64_t lr[3], rr[3];
            for (unsigned x = 0; x < 3; ++x)
                lr[x] = store_room(c, part(x), a, m, 0, 0, true), rr[x] = store_room(c, part(x), m, b, 0, 0, true);
            return best_ns(c, m, b, nr, threads, nullptr, nullptr, depth + 1) +
                   best_ns(c, a, m, nl, threads, nullptr, nullptr, depth + 1) +
                   merge_ns(c, lr, rr, need, threads);
        }
    }
    const bool can_fork = c.opt.forks && threads >= 2 && b - a >= 4 * c.leaf;
    if (!can_fork && c.e && depth == 0) return 0;   // root cannot fork: no parent reads its estimate (bsplit.md 9.2 D)
    const double ser = serial_ns(c, a, b, need, threads);
    if (!can_fork || ser < fork_min_ns) return ser;
    const unsigned w0 = threads / 2, w1 = threads - w0;
    const uint64_t m = split_point(c, a, b, double(w0) / double(threads));
    if (m <= a || m >= b) return ser;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    uint64_t lr[3], rr[3];
    for (unsigned x = 0; x < 3; ++x) lr[x] = store_room(c, part(x), a, m, 0, 0, true), rr[x] = store_room(c, part(x), m, b, 0, 0, true);
    const unsigned mark = fp ? fp->count : 0;
    int i0 = -1, i1 = -1;
    // the right part first: its levels' nodes (the rightmost of each length, ending at b) are this node's below its
    // root, whose bounds serial_ns just asked for (the bounds memo still has them; bsplit.md 9.2 D)
    const double fr = best_ns(c, m, b, nr, w1, fp, &i1, depth + 1);
    const double fl = best_ns(c, a, m, nl, w0, fp, &i0, depth + 1);
    const double f = merge_ns(c, lr, rr, need, threads) + fork_ns + sbn4::algo::max(fl, fr);
    if (f >= ser) {
        if (fp) fp->count = mark;
        return ser;
    }
    if (fp) {
        fork_node &N = fp->n[*idx];
        N.fork = true, N.mid = m, N.w0 = w0, N.child[0] = i0, N.child[1] = i1;
    }
    return f;
}
void top(ctx &c, fork_plan &fp, int idx, node_value &out, bool root_own = false) noexcept;
struct fork_job {
    const ctx *parent;
    fork_plan *fp;
    int child[2];
    node_value *out[2];
};
void fork_part_run(const fork_job &j, unsigned part, const exec &pe, bounds_memo *memo) noexcept {
    const ctx &P = *j.parent;
    ctx c(P.F, P.opt, &pe, pe.team.t ? pe.team.width : 1, *P.tu);
    c.memo = memo;
    c.rule.loaded = P.opt.loaded != 0;   // the other part runs at once (bsplit.md 3.10)
    c.cp = P.cp, c.ct = P.ct;
    c.ff = P.ff, c.fpt = P.fpt, c.fpc = P.fpc;
    c.fac_nprimes = P.fac_nprimes, c.fac_nsmall = P.fac_nsmall;
    c.fac_max_cancel = P.fac_max_cancel, c.fac_span = P.fac_span, c.fac_min_terms = P.fac_min_terms, c.tree_len = P.tree_len;
    top(c, *j.fp, j.child[part], *j.out[part]);
}
[[gnu::noinline]] void fork_part_new_memo(const fork_job &j, unsigned part, const exec &pe) noexcept {
    bounds_memo memo;   // part 1 runs on a worker thread: its own memo (noinline so part 0 never reserves it)
    fork_part_run(j, part, pe, &memo);
}
void fork_part(void *p, unsigned part, const exec &pe) {
    const fork_job &j = *static_cast<const fork_job *>(p);
    if (!part) fork_part_run(j, part, pe, j.parent->memo);   // part 0 runs on the parent's own thread
    else fork_part_new_memo(j, part, pe);
}
// A top node (out's rooms: series_exact_room): a serial subtree, or a fork: the two parts at once on parts of the team
// (exec_fork; each part's frame its account, into the plan by the account), then the merge on the whole of it.
void top(ctx &c, fork_plan &fp, int idx, node_value &out, bool root_own) noexcept {
    const fork_node &N = fp.n[idx];
    const bool own = root_own || idx != 0;   // out's rooms: a parent fork/seq_split's (store_room), else the caller's
    if (!N.fork) return serial_root(c, N.a, N.b, N.need, out, own);
    const uint64_t a = N.a, m = N.mid, b = N.b;
    const unsigned need = N.need, w0 = N.w0, w1 = c.width - w0;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    uint64_t lr[3], rr[3], orr[3];
    for (unsigned x = 0; x < 3; ++x)
        lr[x] = store_room(c, part(x), a, m, 0, 0, true), rr[x] = store_room(c, part(x), m, b, 0, 0, true),
        orr[x] = own ? store_room(c, part(x), a, b, 0, 0, true) : level_room(c, part(x), a, b, 0, 0, true);
    const auto mk = c.save();
    node_value L{}, R{};
    value *lp[3] = {&L.t, &L.d, &L.u}, *rp[3] = {&R.t, &R.d, &R.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (nl >> x & 1) lp[x]->p = c.take(lr[x]), lp[x]->n = c.e ? 0 : lr[x];
        if (nr >> x & 1) rp[x]->p = c.take(rr[x]), rp[x]->n = c.e ? 0 : rr[x];
    }
    if (!c.e) {   // the parts' accounts on their widths, into the plan
        ctx c0(c.F, c.opt, nullptr, w0, *c.tu), c1(c.F, c.opt, nullptr, w1, *c.tu);
        c0.rule.loaded = c1.rule.loaded = c.opt.loaded != 0;   // as fork_part runs them
        c0.rule.beyond = c1.rule.beyond = c.rule.beyond;     // (a query's account)
        c0.cp = c1.cp = c.cp;
        c0.ff = c1.ff = c.ff, c0.fpt = c1.fpt = c.fpt, c0.fpc = c1.fpc = c.fpc;
        c0.fac_nprimes = c1.fac_nprimes = c.fac_nprimes, c0.fac_nsmall = c1.fac_nsmall = c.fac_nsmall;
        c0.fac_max_cancel = c1.fac_max_cancel = c.fac_max_cancel, c0.fac_span = c1.fac_span = c.fac_span;
        c0.fac_min_terms = c1.fac_min_terms = c.fac_min_terms, c0.tree_len = c1.tree_len = c.tree_len;
        c0.cache = c1.cache = c.cache;
        c0.memo = c1.memo = c.memo;   // (the account: one thread)
        node_value t0{}, t1{};
        top(c0, fp, N.child[0], t0);
        top(c1, fp, N.child[1], t1);
        fork_node &W = fp.n[idx];
        W.bytes[0] = c0.peak + 64, W.bytes[1] = c1.peak + 64, W.stack[0] = c0.stack, W.stack[1] = c1.stack;
        c.need_scratch(W.bytes[0] + W.bytes[1] + 128);
        c.stack = sbn4::algo::max({c.stack, c0.stack, c1.stack, part_stack});
    } else {
        fork_job j{&c, &fp, {N.child[0], N.child[1]}, {&L, &R}};
        exec_fork(*c.e, w0, N.bytes[0], N.bytes[1], fork_part, &j);
    }
    merge(c, L, R, a, m, b, need, out, orr, slots_of(c, lr, rr), true, own);
    c.restore(mk);
}
void fac_scope_open(ctx &c, uint64_t a, uint64_t b, uint64_t max_block_len, bool by_rule, fac_scope_state &st) noexcept {
    st.active = false;
    const uint8_t gf = c.opt.gcd_factored;
    if (!gf || !by_rule || c.ff) return;

    uint64_t span = 0, min_terms = 0;
    if (gf == 1) {
        if (max_block_len < fac_auto_min_terms) return;
        if (series_exact_room(c.F, part::d, a, a + max_block_len, c.memo) < fac_auto_min_limbs) return;
        span = uint64_t(1) << 24;
        min_terms = fac_auto_min_terms;
    } else if (gf >= 10 && gf < 32) {
        if (max_block_len < fac_forced_min_terms) return;
        span = uint64_t(1) << gf;
        min_terms = fac_forced_min_terms;
    } else {
        return;
    }

    const uint64_t f0 = sbn4::algo::max(a, c.F.factored);
    if (b <= f0) return;
    const uint8_t eff_gcd = c.opt.gcd == 8 ? uint8_t(9) : c.opt.gcd;
    if (eff_gcd >= 13) return;
    uint64_t max_val = 0, max_cp = 0;
    if (!fac_forms_query(c.F, f0, b, max_val, max_cp, st.ff_local)) return;
    const uint64_t leaf_rows = eff_gcd ? (uint64_t(2) << eff_gcd) : uint64_t(512);
    if (leaf_rows > fac_prog_sb_cap(st.ff_local.nforms)) return;

    st.mk = c.save();
    st.ff0 = c.ff, st.fpt0 = c.fpt, st.fpc0 = c.fpc;
    st.fnp0 = c.fac_nprimes, st.fns0 = c.fac_nsmall;
    st.fmc0 = c.fac_max_cancel, st.fsp0 = c.fac_span, st.fmt0 = c.fac_min_terms;

    // Scale prime cap with per-worker serial subtree length: lean at smaller sizes, up to 262K at 1e9+ digits.
    const uint64_t per_worker = max_block_len / sbn4::algo::max(c.width, 1u);
    uint32_t p_cap = 32768;
    if (per_worker >= (1ull << 21)) p_cap = fac_prog_pmax;
    else if (per_worker >= (1ull << 19)) p_cap = 131072;
    else if (per_worker >= (1ull << 17)) p_cap = 65536;

    fac_prog_counts pc{};
    const uint64_t pt_bytes = fac_prog_table_bytes(st.ff_local, max_val, max_cp, p_cap, pc);
    if (!pc.nprimes) {
        c.restore(st.mk);
        return;
    }
    limb *pt_mem = c.take(pt_bytes / 8);
    if (c.e) {
        frame pt_fr(reinterpret_cast<uint8_t *>(pt_mem), pt_bytes);
        fac_prog_table_build(st.ff_local, max_val, max_cp, p_cap, pt_fr, st.fpt_local);
        c.fpt = &st.fpt_local;
    } else {
        c.fpt = nullptr;
    }
    c.fpc = pc;
    c.fac_nprimes = pc.nprimes;
    c.fac_nsmall = pc.nsmall_primes;
    c.ff = &st.ff_local;
    c.fac_max_cancel = max_cp;
    c.fac_span = span;
    c.fac_min_terms = min_terms;
    st.active = true;
}

void fac_scope_close(ctx &c, const fac_scope_state &st) noexcept {
    if (!st.active) return;
    c.ff = st.ff0, c.fpt = st.fpt0, c.fpc = st.fpc0;
    c.fac_nprimes = st.fnp0, c.fac_nsmall = st.fns0;
    c.fac_max_cancel = st.fmc0, c.fac_span = st.fsp0, c.fac_min_terms = st.fmt0;
    c.restore(st.mk);
}

// The tree of [a, b) on c's width: its forks decided, the parts accounted (the account of a run's), then run or
// accounted.
void tree(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    need &= c.F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;   // the recipe's outputs (U = 1)
    // the leaf chains' cancellation: the plan over the tree's factored terms, its root tables before the forks (their
    // parts read them), each serial subtree's feed in its own frame (serial_root), the vectors in snode
    cancel_plan cpl;
    const auto mk = c.save();
    const cancel_plan *const cp0 = c.cp;
    const cancel_prog *const ct0 = c.ct;
    const uint64_t tl0 = c.tree_len;
    c.tree_len = b - a;
    const bool small = c.small_root(a, b);
    const bool by_rule = small && c.use ? c.use->cancel != 0
                                        : !c.opt.gcd_rule || series_exact_room(c.F, part::d, a, b, c.memo) >= cancel_min_limbs;
    if (small && c.record) c.record->cancel = by_rule;

    fac_scope_state fst_scope{};
    fac_scope_open(c, a, b, b - a, by_rule, fst_scope);
    const bool fac_here = c.ff != nullptr && (b - a) >= c.fac_min_terms;
    // When SieveDivExact activates on a block with the default gcd=8 (512-row leaves), bump cancel_plan to gcd=9
    // (1024-row leaves) to halve leaf sieve calls and skip unprofitable 512+512 divexact merges.
    const uint8_t eff_gcd = (fac_here && c.opt.gcd == 8) ? uint8_t(9) : c.opt.gcd;
    const uint64_t f0 = sbn4::algo::max(a, c.F.factored);
    if (eff_gcd && eff_gcd < 32 && by_rule && !c.cp &&
        cancel_query(c.F, f0, b, uint32_t(1) << eff_gcd, c.opt.gcd_vectors, cpl)) {
        limb *st = c.take(cpl.table_bytes / 8);
        c.ct = c.e ? cancel_prepare(cpl, st) : nullptr;
        c.cp = &cpl;
    }
    const fac_forms *const ff_saved = c.ff;
    if (!fac_here) c.ff = nullptr;
    tree_body(c, a, b, need, out);
    c.ff = ff_saved;
    fac_scope_close(c, fst_scope);
    c.cp = cp0, c.ct = ct0, c.tree_len = tl0;
    c.restore(mk);
}
[[gnu::noinline]] void tree_fork_acc(ctx &c, fork_plan &fp, bool own) noexcept {
    ctx acc(c.F, c.opt, nullptr, c.width, *c.tu);
    need_cache cache;
    acc.cache = &cache;
    acc.cp = c.cp;
    acc.ff = c.ff, acc.fpt = c.fpt, acc.fpc = c.fpc;
    acc.fac_nprimes = c.fac_nprimes, acc.fac_nsmall = c.fac_nsmall;
    acc.fac_max_cancel = c.fac_max_cancel, acc.fac_span = c.fac_span, acc.fac_min_terms = c.fac_min_terms, acc.tree_len = c.tree_len;
    acc.memo = c.memo;   // (the leader's thread, before the forks)
    node_value t{};
    top(acc, fp, 0, t, own);
}
[[gnu::noinline]] void tree_fork_leaf(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out, bool own) noexcept {
    fork_plan fp;
    int root = 0;
    const double est = best_ns(c, a, b, need, c.width, &fp, &root);
    if (!c.e) c.ns += est;
    if (c.e && fp.n[0].fork) tree_fork_acc(c, fp, own);
    top(c, fp, 0, out, own);
}
void tree_body(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out, bool own, unsigned depth) noexcept {
    if (c.use && c.small_root(a, b)) {   // recorded: one serial subtree (series_small), no fork to decide
        serial_root(c, a, b, need, out, own);
        return;
    }
    if (!c.opt.forks || c.width < 2 || b - a < 4 * c.leaf) {
        if (!c.e) c.ns += serial_ns(c, a, b, need, c.width);
        serial_root(c, a, b, need, out, own);
        return;
    }
    if (defer_fork_here(c, a, b, c.width, depth)) {
        const uint64_t m = split_point(c, a, b, 0.5);
        if (m > a && m < b) {
            const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
            uint64_t lr[3], rr[3], orr[3];
            for (unsigned x = 0; x < 3; ++x)
                lr[x] = store_room(c, part(x), a, m, 0, 0, true), rr[x] = store_room(c, part(x), m, b, 0, 0, true),
                orr[x] = own ? store_room(c, part(x), a, b, 0, 0, true) : level_room(c, part(x), a, b, 0, 0, true);
            const auto mk = c.save();
            node_value L{}, R{};
            value *lp[3] = {&L.t, &L.d, &L.u}, *rp[3] = {&R.t, &R.d, &R.u};
            for (unsigned x = 0; x < 3; ++x)
                if (nl >> x & 1) lp[x]->p = c.take(lr[x]), lp[x]->n = c.e ? 0 : lr[x];
            tree_body(c, a, m, nl, L, true, depth + 1);
            for (unsigned x = 0; x < 3; ++x)
                if (nr >> x & 1) rp[x]->p = c.take(rr[x]), rp[x]->n = c.e ? 0 : rr[x];
            tree_body(c, m, b, nr, R, true, depth + 1);
            merge(c, L, R, a, m, b, need, out, orr, slots_of(c, lr, rr), true, own);
            if (!c.e) c.ns += merge_ns(c, lr, rr, need, c.width);
            c.restore(mk);
            return;
        }
    }
    tree_fork_leaf(c, a, b, need, out, own);
}

}  // namespace sbn4::series::engine

namespace sbn4::series {

using namespace engine;

uint64_t series_exact_room(const series_facts &F, part x, uint64_t a, uint64_t b) noexcept {
    return (series_bits(F, x, a, b) - series_twos(F, x, a, b)) / 64 + 4;
}
uint64_t series_exact_room(const series_facts &F, part x, uint64_t a, uint64_t b, bounds_memo *m) noexcept {
    return (series_bits(F, x, a, b, m) - series_twos(F, x, a, b, m)) / 64 + 4;
}
uint64_t series_exact_bytes(const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &t,
                            unsigned threads, uint64_t *worker_stack) noexcept {
    ctx c(F, t, nullptr, threads);
    need_cache cache;
    c.cache = &cache;
    bounds_memo memo;
    c.memo = &memo;
    node_value out{};
    tree(c, a, b, need, out);
    if (worker_stack) *worker_stack = c.stack;
    return c.peak + 64;
}
void series_exact(const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &t, const exec &e,
                  node_value &out) noexcept {
    ctx c(F, t, &e, e.team.t ? e.team.width : 1);
    bounds_memo memo;
    c.memo = &memo;
    frame_scope scope(e.stack);
    tree(c, a, b, need, out);
}
bool series_positive_hyper(const series_facts &F) noexcept { return positive_hyper(F); }
uint32_t series_auto_leaf(const series_facts &F, uint64_t b, uint8_t words, double precision, uint8_t rule) noexcept {
    const bool fit = words && series_words_fit(F, b);
    if (fit && series_positive_hyper(F)) return rule ? 128 : 64;
    if (words < 2) return fit ? 32 : 8;
    const uint64_t k = sbn4::algo::max(b, F.factored + 1) - 1;   // the last term's parts (factored)
    uint64_t bits = 0;
    for (unsigned x = 0; x < 3; ++x) bits = sbn4::algo::max(bits, series_bits(F, part(x), k, k + 1));
    const uint64_t w = sbn4::algo::max<uint64_t>((bits + 63) / 64, 1);
    if (rule) {   // by the precision (engine.hpp)
        const double p = precision / 64;
        const uint64_t K = p <= 128 ? 192 : p <= 1024 ? 128 : 64;
        uint32_t leaf = 128;
        while (leaf > 8 && uint64_t(leaf) * w > K) leaf /= 2;
        return leaf;
    }
    uint32_t leaf = 32;
    while (leaf > 8 && uint64_t(leaf) * w > 64) leaf /= 2;
    return leaf;
}
double series_tree_ns(const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &t,
                      unsigned threads) noexcept {
    ctx c(F, t, nullptr, threads);
    bounds_memo memo;
    c.memo = &memo;
    need &= F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    return best_ns(c, a, b, need, c.width, nullptr, nullptr);
}

}  // namespace sbn4::series
