// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts exp, log and trig share (plan/fexp_parts.hpp), part 4 of 4: the chunks' choices on a team (a part runs
// its chunks one after the other, its one chunk's tree, or splits in two; exp's tasks among them: pplan, pctx,
// part_plan, chunks_part, the quotes' tie, run_parts). Before it: plan/fexp_parts_tree.hpp; the real ring's calls
// that use it: plan/fexp_parts.hpp.
#pragma once
#include "common/algo.hpp"
#include "plan/fexp_parts_tree.hpp"

namespace sbn4::plan {

namespace fparts {

// ---- the chunks' choices on a team (docs/design/fp-team-tree.md 3a): a part of w >= 2 ranks runs its chunks one after
// the other on all its ranks (each chunk's tree by tree_state), or its one chunk (the table alone kept while the tree
// forks), or splits into two parts (chunk_split) at once on w0 and w - w0 ranks; a part of one rank runs its chunks on
// lean's buffers. Decided once at the run's top by the predicted times, each part within its frame ----
enum class pkind : uint8_t { leaf, serial, one, split, tasks };
struct pnode {
    int lo, hi;        // its chunks cs[lo .. hi)
    unsigned w, w0;
    pkind kind;
    int child[2];
    uint64_t bytes;    // a forked part: its frame (fork_child's takes and its own); the top: past the run's buffers
    double ns;         // its predicted time
};
struct pplan {
    pnode n[TREE_NODES];
    unsigned count = 0;
};
// a task's predicted time on w ranks (choices only; docs/design/fp-team-tree.md 3f), each product with its copy (a
// pass on one rank): e^n = e's series by the chunks' tree (sm given: its forks; dyn what they take) + its division
// (TASK_DIV_M products at the cap) + the squarings and products of the power + its factor's product; the rest's series
// = series_rect's power and block products on their windows, its three products at Wd, the square root (TASK_SQRT_M
// products), the factor's product, and the blocks' scalar steps on one rank (TASK_TERM_NS per term and window limb).
// serial: e's series unforked
constexpr double TASK_DIV_M = 2.5, TASK_SQRT_M = 2.0, TASK_TERM_NS = 0.5;
// past 4 ranks the series' measured time over the model's: 1.03-1.30 on 8 ranks, 1.26-1.47 on 16 (its passes, copies
// and square root on one rank); e^n's on 16: 1.05-1.15 (20000-1830000 limbs, 2026-11-09, bench/runs/2026-11-08_balance)
constexpr double TASK_S_WIDE = 0.2, TASK_E_WIDE = 1.08;
// a square on w ranks: past 8 ranks squares gain later than products (16 / 8 ranks at totals 0.37-0.52M 0.99, 0.74M
// 0.82, 1.05M 0.63, from 1.48M 0.57; products 0.90, 0.86, 0.72, 0.58, 0.55: bench/runs/2026-11-08_balance sq)
inline double task_sqr_ns(const tuning &tu, int64_t n, unsigned w, unsigned bz) noexcept {
    double s = SQR_COST * part_mul_ns(tu, n, n, w, bz);
    if (w > 8) {
        const double x = sbn4::algo::clamp((std::log2(2.0 * double(n)) - 19.0) / 1.5, 0.0, 1.0);
        s = sbn4::algo::max(s, SQR_COST * part_mul_ns(tu, n, n, 8, bz) * (1.0 - 0.43 * x));
    }
    return s;
}
template <class R>
double task_time(const geo &g, const tuning &tu, const task_args &a, unsigned w, bool ld, unsigned busy, slot_memo *sm,
                 p2pool *pool, int id, double &serial, uint64_t &dyn) noexcept {
    const unsigned bz = ld ? busy : 0;
    auto mul = [&](int64_t n) { return part_mul_ns(tu, n, n, w, bz) + part_pass_ns(n, bz); };
    auto sqr = [&](int64_t n) { return task_sqr_ns(tu, n, w, bz) + part_pass_ns(n, bz); };
    dyn = 0;
    if (a.kind == 1) {
        const uint64_t N0 = terms_for(0, a.Wd);
        tcost<R> C{&tu, tshape{N0, 0, 0, g.cap, 3, 0}, {}, 0, busy};
        C.pool = pool, C.id = id;
        serial = C.serial_ns(N0, w, ld);
        double best = serial;
        if (w > 1 && sm) {
            const tframe<R> F{C.s, &tu, sm};
            tplan P;
            const int root = tree_plan<R>(C, F, N0, w, EXP_TREE_LW, true, ld, P);
            best = P.n[root].ns;
            if (P.n[root].kind != tkind::serial) dyn = P.n[root].dyn;
        }
        const int nsq = 63 - __builtin_clzll(a.n), nmul = __builtin_popcountll(a.n) - 1;
        const double rest = TASK_DIV_M * part_mul_ns(tu, g.cap, g.cap, w, bz) + nsq * sqr(g.cap) + (nmul + 1) * mul(g.cap);
        const double f = w > 8 ? TASK_E_WIDE : 1.0;
        serial = f * (serial + rest);
        return f * (best + rest);
    }
    const int64_t W = a.Wd;
    const int N = a.sN, m = a.sm;
    auto zl = [&](int64_t i) { const int64_t z = (i * a.sR) >> 6; return z < W - 1 ? z : W - 1; };
    double t = 0, sc = 0;
    for (int i = 2; i <= m; ++i) {   // (the powers)
        const int ia = i % 2 == 0 ? i / 2 : i - 1, ib = i - ia;
        const int64_t n1 = W - zl(ia) - zl(ib);
        if (n1 >= 1) t += ia == ib ? sqr(n1) : mul(n1);
    }
    const int nb = (N + 1 + m - 1) / m;
    for (int b = nb - 1; b >= 0; --b) {   // (the blocks: a product each but the first, the terms' scalar steps)
        const int64_t drop = (int64_t(b) * m * a.sR) / 64, Wb = W - drop > 1 ? W - drop : 1;
        if (b < nb - 1) t += mul(Wb - sbn4::algo::min(zl(m), Wb - 1));
        for (int i = 0; i < m; ++i) sc += double(Wb - sbn4::algo::min(zl(i), Wb - 1));
    }
    t += 2 * sqr(W) + mul(W) + TASK_SQRT_M * part_mul_ns(tu, W, W, w, bz) + mul(g.cap);
    const double f = busy > 1 && ld ? std::sqrt(team_load_factor(uint64_t(W), 1, busy)) : 1.0;
    serial = (t + TASK_TERM_NS * f * sc) * (w > 4 ? 1 + TASK_S_WIDE * (std::log2(double(w)) - 2) : 1.0);
    return serial;
}
// the chunks' predicted times by width (choices only): each chunk's table squares and tree (tree_state), memoized per
// chunk and width; what the trees' forks take
template <class R>
struct pctx {
    const geo &g;
    const tuning &tu;
    cspec *cs;
    part_quote<R> q;
    unsigned busy;   // the call's team width
    slot_memo *sm;
    p2pool pool;
    struct cres {   // chunk j on w ranks (unconstrained): the tree's best, what its forks take, the serial time
        int j;
        unsigned w;
        bool loaded, froot;   // froot: the tree forks at its top (a one-chunk part returns the arena past the table)
        double best, serial, table;
        uint64_t need, need_u;   // (need_u: a task's unforked: its division's or square root's frame)
    } cr[256];
    unsigned ncr = 0;
    uint64_t fq[2][team_max_width + 1] = {};   // (the frames of e's division and the rest's square root by width, + 1)
    double tie = EXP_TIE;   // (the top's tie; 0 for the rest of the tasks apart: weighed against the tasks in the parts)
    // a task's frame on w ranks past the part's buffers, its tree unforked: e^n's quotient room and the larger of its
    // division's frame and the slot (the room held through the squarings); the series' square root's or the slot
    uint64_t task_need(const task_args &a, unsigned w) noexcept {
        uint64_t &f = fq[a.kind == 1 ? 0 : 1][w];
        if (!f) {
            fp_plan d{};
            const status st = a.kind == 1 ? fp_div_query(g.cap + 1, g.cap, mul_limits{0, w}, d, tu)
                                          : fp_sqrt_query(g.Wd + 1, g.Wd + 1, mul_limits{0, w}, d, tu);
            f = (st.ok() ? d.frame_bytes : UINT64_MAX / 16) + 1;
        }
        const uint64_t slot = q.slot_at(w, EXP_LOADED), fr = sbn4::algo::max(f - 1, slot);
        return a.kind == 1 ? take_bytes(uint64_t(g.cap + 8) * 8) + fr : fr;
    }
    tshape shape(const cspec &x) const noexcept {
        bctx B{nullptr, x.u, x.sb, false, x.N, nullptr, nullptr, nullptr, x.tx, {}};
        const int64_t ub = x.u.n ? bits_of(x.u) : bitw(x.w);   // (a word chunk: its limb w)
        return tshape{x.N, x.sb, x.u.n ? x.u.n : 1, g.cap, R::tl_extra(B), ub};
    }
    double table_ns(int j, unsigned w, bool ld) noexcept {
        const tshape s = shape(cs[j]);
        double ns = 0;
        for (int np = 1; (uint64_t(1) << np) < s.N && s.L; ++np) {
            const int64_t l = s.pw(uint64_t(1) << (np - 1));
            ns += SQR_COST * part_mul_ns(tu, l, l, w, ld ? busy : 0);
        }
        return ns;
    }
    double fold_ns(unsigned w, bool ld) const noexcept {   // a factor into an acc: NO products at the cap
        return R::NO * part_mul_ns(tu, g.cap, g.cap, w, ld ? busy : 0);
    }
    // chunk j on w ranks: its time (table, tree); need: what its tree's forks take past the part's buffers, within
    // room_fork where the tree forks at its top (the arena past the table returned), room where not (else unforked: 0);
    // froot: the top forks. (j: a position in cs; the memos by its id: chunk_split moves the chunks)
    double chunk_ns(int j, unsigned w, bool ld, uint64_t room_fork, uint64_t room, uint64_t &need, bool &froot) noexcept {
        const cres *e = nullptr;
        const int id = cs[j].id;
        for (unsigned i = 0; i < ncr && !e; ++i)
            if (cr[i].j == id && cr[i].w == w && cr[i].loaded == ld) e = &cr[i];
        cres t{id, w, ld, false, 0, 0, 0, 0, 0};
#ifdef EXP_PLAN_COUNT
        ++pcount.chunk_ns_calls;
        if (!e) ++pcount.dps;
#endif
        if (!e && cs[j].ta) {   // (a task: unforked it still takes its frame)
            t.need_u = task_need(*cs[j].ta, w);
            uint64_t dyn = 0;
            t.best = task_time<R>(g, tu, *cs[j].ta, w, ld, busy, sm, &pool, id, t.serial, dyn);
            t.need = sbn4::algo::max(dyn, t.need_u);
            if (ncr < 256) cr[ncr++] = t;
            e = &t;
        } else if (!e) {
            tcost<R> C{&tu, shape(cs[j]), {}, 0, busy};
            C.pool = &pool, C.id = id;
            t.table = table_ns(j, w, ld);
            t.serial = C.serial_ns(C.s.N, w, ld);
            t.best = t.serial;
            if (w > 1) {
                const tframe<R> F{C.s, &tu, sm};
                tplan P;
                const int root = tree_plan<R>(C, F, C.s.N, w, EXP_TREE_LW, true, ld, P);
                const tnode &top = P.n[root];
                t.best = top.ns;
                if (top.kind != tkind::serial) t.need = top.dyn, t.froot = top.kind == tkind::fork;
            }
            if (ncr < 256) cr[ncr++] = t;
            e = &t;
        }
        const bool fits = e->need <= (e->froot ? room_fork : room);
        need = fits ? e->need : e->need_u, froot = fits && e->froot;
        return e->table + (fits ? e->best : e->serial);
    }
    double chunk_ns(int j, unsigned w, bool ld, uint64_t room, uint64_t &need) noexcept {
        bool froot = false;
        return chunk_ns(j, w, ld, room, room, need, froot);
    }
    double chunk_serial_ns(int j, unsigned w, bool ld) noexcept {   // its tree on its w ranks without forks
        uint64_t need = 0;
        chunk_ns(j, w, ld, 0, need);
        const int id = cs[j].id;
        for (unsigned i = 0; i < ncr; ++i)
            if (cr[i].j == id && cr[i].w == w && cr[i].loaded == ld) return cr[i].table + cr[i].serial;
        return chunk_ns(j, w, ld, 0, need);   // (the memo full: the same value recomputed)
    }
};
// the least predicted time of cs[lo .. hi) on w ranks within room, its choices into P (node *idx); top: the run's own
// buffers (bytes past them; a forked part's: its whole frame). Infinity: nothing fits.
// a power of two of ranks into halves (owner 2026-11-08: each split splits the team in two): cs[lo .. hi) into two
// groups of the least larger predicted time on w / 2 ranks (the largest first into the lighter), the first group first;
// returns its size
template <class R>
int chunk_halves(pctx<R> &X, int lo, int hi, unsigned w0) noexcept {
    const int n = hi - lo;
    int ord[CHUNK_SPECS];
    double t[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) {
        uint64_t need = 0;
        ord[i] = i, t[i] = X.chunk_ns(lo + i, w0, true, 0, need);
    }
    sbn4::algo::stable_sort(ord, ord + n, [&](int a, int b) { return t[a] > t[b]; });
    double load[2] = {0, 0};
    bool in0[CHUNK_SPECS];
    int n0 = 0;
    for (int k = 0; k < n; ++k) {
        const int s = load[0] <= load[1] ? 0 : 1;
        load[s] += t[ord[k]], in0[ord[k]] = s == 0, n0 += s == 0;
    }
    if (n0 == 0 || n0 == n) {   // (one chunk: a group of its own; then the rest)
        n0 = 1;
        for (int i = 0; i < n; ++i) in0[i] = i == ord[0];
    }
    cspec tmp[CHUNK_SPECS];
    bool word[CHUNK_SPECS];
    int a = 0, b = n0;
    for (int i = 0; i < n; ++i) {
        const int at = in0[i] ? a++ : b++;
        tmp[at] = X.cs[lo + i], word[at] = X.cs[lo + i].u.p == &X.cs[lo + i].w;
    }
    for (int i = 0; i < n; ++i) {
        X.cs[lo + i] = tmp[i];
        if (word[i]) X.cs[lo + i].u.p = &X.cs[lo + i].w;
    }
    return n0;
}
// a power of two of ranks into halves by the leaves' groups: cs[lo .. hi) packed into groups of power-of-two ranks
// within the least T (largest first: one that fits T on one rank into the fullest one-rank group it fits, else a new
// one; a larger one its own group of the fewest ranks), spare ranks to the slowest group while it gains; the groups
// into the halves (most ranks first, into the half with room and the least load per free rank). Returns the first
// half's size (the first half first), -1 where one half is empty
template <class R>
int chunk_flat(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room) noexcept {
    const int n = hi - lo;
    unsigned rs[6];
    int nr = 0;
    for (unsigned r = 1; r <= w / 2 && nr < 6; r *= 2) rs[nr++] = r;   // (a group within a half)
    double t[CHUNK_SPECS][6], fold[6];
    for (int k = 0; k < nr; ++k) fold[k] = X.fold_ns(rs[k], true);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < nr; ++k) {
            uint64_t need = 0;
            bool fr = false;
            t[i][k] = X.chunk_ns(lo + i, rs[k], true, room, room, need, fr);
        }
    int ord[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) ord[i] = i;
    sbn4::algo::stable_sort(ord, ord + n, [&](int a, int b) { return t[a][0] > t[b][0]; });
    struct grp { int k; double load; int m; int at[CHUNK_SPECS]; };
    grp g[CHUNK_SPECS];
    auto pack = [&](double T) -> int {   // (the groups within T, or -1)
        int ng = 0;
        unsigned used = 0;
        for (int q = 0; q < n; ++q) {
            const int i = ord[q];
            if (t[i][0] <= T) {
                int b = -1;
                for (int j = 0; j < ng; ++j)
                    if (g[j].k == 0 && g[j].load + t[i][0] + fold[0] <= T && (b < 0 || g[j].load > g[b].load)) b = j;
                if (b < 0) b = ng++, g[b].k = 0, g[b].load = 0, g[b].m = 0, ++used;
                g[b].load += t[i][0] + fold[0], g[b].at[g[b].m++] = i;
            } else {
                int k = 1;
                while (k < nr && t[i][k] + fold[k] > T) ++k;
                if (k == nr) return -1;
                g[ng].k = k, g[ng].load = t[i][k] + fold[k], g[ng].m = 1, g[ng].at[0] = i, ++ng, used += rs[k];
            }
            if (used > w) return -1;
        }
        return ng;
    };
    double lo_t = 0, hi_t = 0;
    for (int i = 0; i < n; ++i) hi_t += t[i][0] + fold[0];
    for (int it = 0; it < 48 && hi_t - lo_t > 1e-4 * hi_t; ++it) {
        const double mid = 0.5 * (lo_t + hi_t);
        (pack(mid) >= 0 ? hi_t : lo_t) = mid;
    }
    const int ng = pack(hi_t);
    if (ng < 2) return -1;
    unsigned used = 0;
    for (int j = 0; j < ng; ++j) used += rs[g[j].k];
    while (used < w) {   // (the slowest group doubles its ranks while that is faster and they are spare)
        int s = 0;
        for (int j = 1; j < ng; ++j)
            if (g[j].load > g[s].load) s = j;
        const int k = g[s].k + 1;
        if (k >= nr || used + rs[g[s].k] > w) break;
        double ld = 0;
        for (int q = 0; q < g[s].m; ++q) ld += t[g[s].at[q]][k] + fold[k];
        if (ld >= g[s].load) break;
        used += rs[g[s].k], g[s].k = k, g[s].load = ld;
    }
    int gi[CHUNK_SPECS];
    for (int j = 0; j < ng; ++j) gi[j] = j;
    sbn4::algo::stable_sort(gi, gi + ng, [&](int a, int b) { return g[a].k != g[b].k ? g[a].k > g[b].k : g[a].load > g[b].load; });
    const unsigned w0 = w / 2;
    unsigned hr[2] = {0, 0};
    double hl[2] = {0, 0};
    bool in0[CHUNK_SPECS];
    int n0 = 0;
    for (int q = 0; q < ng; ++q) {
        const grp &x = g[gi[q]];
        const unsigned r = rs[x.k];
        auto score = [&](int h) { return hr[h] + r <= w0 ? hl[h] / double(w0 - hr[h]) : 1e300; };
        const int h = score(0) <= score(1) ? 0 : 1;
        hr[h] += r, hl[h] += x.load;
        for (int m = 0; m < x.m; ++m) in0[x.at[m]] = h == 0;
        if (h == 0) n0 += x.m;
    }
    if (n0 == 0 || n0 == n) return -1;
    cspec tmp[CHUNK_SPECS];
    bool word[CHUNK_SPECS];
    int a = 0, b = n0;
    for (int i = 0; i < n; ++i) {
        const int at = in0[i] ? a++ : b++;
        tmp[at] = X.cs[lo + i], word[at] = X.cs[lo + i].u.p == &X.cs[lo + i].w;
    }
    for (int i = 0; i < n; ++i) {
        X.cs[lo + i] = tmp[i];
        if (word[i]) X.cs[lo + i].u.p = &X.cs[lo + i].w;
    }
    return n0;
}
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)
inline unsigned exp_how() noexcept { static const unsigned v = std::getenv("EXP_HOW") ? unsigned(std::atoi(std::getenv("EXP_HOW"))) : 3u; return v; }
#define EXP_HOW (exp_how())   // the part splits' groupings tried (bit 0 halves by times, 1 section 25's, 2 the leaves' groups)
#else
// (the leaves' groups off: W4 1-2 % faster, W8/W16 at 182K-1.83M limbs 0-3 % faster on 17-24 % more memory, the planner
// choosing by time alone; bench/runs/2026-11-08_balance)
#define EXP_HOW 3u
#endif
template <class R>
double part_plan_(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P, int &idx, double dl) noexcept;
// the tasks in the parts only where predicted at least 1.5 % ahead of the tasks apart (the model's errors there 2-5 %:
// 1.83M limbs W4 0.4 % ahead predicted, 1.7 % behind measured; W8 2.6 % ahead, 2.7 % measured; 2026-11-09)
constexpr double TASKS_MARGIN = 0.985;
template <class R>
double part_plan(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P, int &idx, double dl = 0) noexcept {
    const double t = part_plan_<R>(X, lo, hi, w, room, top, P, idx, dl);
    P.n[idx].ns = t;
    return t;
}
template <class R>
double part_plan_(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P, int &idx, double dl) noexcept {
    constexpr double inf = 1e300;
    SBN4_INVARIANT(P.count < TREE_NODES, "fp burst: the parts within the plan");
    idx = int(P.count);
    P.n[P.count++] = pnode{lo, hi, w, 0, pkind::leaf, {-1, -1}, 0, 0};
    const int n = hi - lo;
    const uint64_t out = X.q.out(), slot = X.q.slot_at(w, !top && EXP_LOADED);
    if (w <= 1) {   // (lean's buffers, its chunks one after the other)
        double ns = 0;
        uint64_t need = 0, most = slot;   // (a task's frame past the buffers)
        for (int j = lo; j < hi; ++j) ns += X.chunk_ns(j, 1, true, 0, need) + X.fold_ns(1, true), most = sbn4::algo::max(most, need);
#ifdef EXP_PLAN_DEBUG
        for (int j = lo; j < hi; ++j)
            std::fprintf(stderr, "dbg leaf [%d,%d) j %d: chunk %.3f fold %.3f wt %.3f\n", lo, hi, j, X.chunk_ns(j, 1, true, 0, need) / 1e6,
                         X.fold_ns(1, true) / 1e6, X.cs[j].wt / 1e6);
#endif
        P.n[idx].bytes = top ? most : X.q.bufs_leaf() + most;
        return P.n[idx].bytes <= room ? ns : inf;
    }
    // the options (time, frame): the least frame among those done by the deadline dl (a sibling's slack: the larger of
    // the two parts' times past this part's merge; 0 none) or within the tie of the least time; a split's grouping
    // planned again once chosen, each part with its sibling's time (and this one's deadline past the merge) as its own
    // (docs/design/fp-team-tree.md 3g)
    const double tie = top ? X.tie : 0;
    struct cand {
        double ns;
        uint64_t b;
        pkind k;
        int how, child;
    } cd[8];
    int nc = 0;
    // serial (or one): its buffers, then each chunk's tree on all its ranks (its top's fork within the rest)
    {
        const bool one = n == 1 && !top && X.g.table && !X.cs[lo].ta;
        const uint64_t tail = X.q.arena() + R::NW_TAIL * X.q.lw(), own = top ? 0 : X.q.bufs();
        const uint64_t keep = one ? own - tail + take_bytes(uint64_t(X.g.table) * 8) : own;   // (one: the table alone)
        if (own + slot <= room) {
            double ns = 0;
            uint64_t most = 0;
            bool froot = false;   // (one: its tree forks at its top, the arena past the table returned)
            for (int j = lo; j < hi; ++j) {
                uint64_t need = 0;
                bool fr = false;
                ns += X.chunk_ns(j, w, !top, one && room > keep ? room - keep : room > own ? room - own : 0,
                                 room > own ? room - own : 0, need, fr) +
                      (n == 1 ? 0 : X.fold_ns(w, !top));
                most = sbn4::algo::max(most, need), froot = fr;
            }
            const uint64_t b = one && froot ? sbn4::algo::max(own + slot, keep + sbn4::algo::max(slot, most)) : own + sbn4::algo::max(slot, most);
            if (b <= room) cd[nc++] = cand{ns, b, one ? pkind::one : pkind::serial, -1, -1};
        }
        // leaf (the real ring's): its chunks one after the other, their trees unforked on all its ranks, on lean's
        // buffers (as a part of one rank: right first, the merges in place); no slower than serial where no tree
        // forks, and smaller
        if (R::LEAN_MERGE && !top) {
            double ns = 0;
            uint64_t most = slot;
            for (int j = lo; j < hi; ++j) {
                ns += X.chunk_serial_ns(j, w, true) + X.fold_ns(w, true);
                if (X.cs[j].ta) most = sbn4::algo::max(most, X.task_need(*X.cs[j].ta, w));
            }
            const uint64_t b = X.q.bufs_leaf() + most;
            if (b <= room) cd[nc++] = cand{ns, b, pkind::leaf, -1, -1};
        }
    }
    // tasks apart (the run's top; docs/design/fp-team-tree.md 3f): the rest's plan, then the tasks its list ends with one
    // after the other on all its ranks into the same acc (the order without tasks in the parts)
    double tasks_ns = inf;
    if (top) {
        int nt = 0;
        while (nt < n && X.cs[hi - 1 - nt].ta) ++nt;
        const uint64_t accs = R::NO * out;
        if (nt >= 1 && hi - nt > lo && accs < room) {
            double ns = 0;   // (each task's time has its factor's product)
            uint64_t most = slot;
            for (int j = hi - nt; j < hi; ++j) {
                uint64_t need = 0;
                bool fr = false;
                ns += X.chunk_ns(j, w, false, room - accs, room - accs, need, fr);
                most = sbn4::algo::max(most, need);
            }
            const unsigned mark = P.count;
            int ci = -1;
            const double tie0 = X.tie;
            X.tie = 0;
            const double tr = part_plan<R>(X, lo, hi - nt, w, room - accs, true, P, ci);
            X.tie = tie0;
            const uint64_t b = accs + sbn4::algo::max(tr < inf ? P.n[ci].bytes : room, most);
#ifdef EXP_PLAN_TRACE
            std::fprintf(stderr, "tasks apart [%d,%d) w %u: %.3f ms (tasks %.3f + rest %.3f), %.1f MB\n", lo, hi, w, (ns + tr) / 1e6,
                         ns / 1e6, tr / 1e6, double(b) / 1e6);
#endif
            if (tr < inf && b <= room) tasks_ns = ns + tr, cd[nc++] = cand{ns + tr, b, pkind::tasks, -1, ci};
            else P.count = mark;
        }
    }
    // split: two parts at once, their factors' merge on all its ranks
    const int pf = EXP_PART_FORCE;
    if (pf >= 2 && w > unsigned(pf - 1) && n >= 2) nc = 0;   // (forced: split while wider than the leaves)
    const unsigned mark = P.count;
    cspec save[CHUNK_SPECS];   // (each grouping from the same order; u.p of a word chunk: its position's w)
    for (int i = 0; i < n; ++i) save[i] = X.cs[lo + i];
    const uint64_t accs = (top ? R::NO * out : 0) + 2 * R::NO * out;
    const uint64_t merge = top ? slot : X.q.prod() + R::merge_bytes(X.q.lw(), out) + slot;
    const uint64_t rest = room > accs ? room - accs : 0;
    // a grouping (0: halves of a power of two of ranks by their predicted times; 1: chunk_split's, section 25; 2: the
    // leaves' groups), its parts planned (each within its share where both do not fit): the time, or inf
    double gt[3][2] = {};   // (each grouping's parts' times, as first planned: the final run's deadlines)
    auto group = [&](int how, int &i0, int &i1, unsigned &w0, uint64_t &b0, uint64_t &b1, double d0 = 0, double d1 = 0) -> double {
        for (int i = 0; i < n; ++i) X.cs[lo + i] = save[i];
        const int n0 = how == 0   ? (w0 = w / 2, chunk_halves<R>(X, lo, hi, w / 2))
                       : how == 1 ? chunk_split(X.cs + lo, n, w, w0)
                                  : (w0 = w / 2, chunk_flat<R>(X, lo, hi, w, rest));
        if (n0 < 0) return inf;
        double t0 = part_plan<R>(X, lo, lo + n0, w0, rest, false, P, i0, d0);
        double t1 = part_plan<R>(X, lo + n0, hi, w - w0, rest, false, P, i1, d1);
        b0 = t0 < inf ? take_bytes(P.n[i0].bytes) : rest, b1 = t1 < inf ? take_bytes(P.n[i1].bytes) : rest;
        if (b0 + b1 > rest) {   // (the rest shared by their wants, each part planned again within its share)
            P.count = mark;
            const uint64_t r0 = uint64_t(double(rest) * double(b0) / double(b0 + b1)) & ~uint64_t(63);
            t0 = part_plan<R>(X, lo, lo + n0, w0, r0, false, P, i0, d0);
            t1 = part_plan<R>(X, lo + n0, hi, w - w0, rest - r0, false, P, i1, d1);
            b0 = take_bytes(P.n[i0].bytes), b1 = take_bytes(P.n[i1].bytes);
        }
        gt[how][0] = t0, gt[how][1] = t1;
        return t0 < inf && t1 < inf && b0 + b1 <= rest ? sbn4::algo::max(t0, t1) : inf;
    };
    if (n >= 2 && pf != 1 && accs + merge <= room) {
        const bool p2 = (w & (w - 1)) == 0;
        for (int how = 0; how < 3; ++how) {
            if (!(EXP_HOW >> how & 1) || (how != 1 && !p2)) continue;
            int i0, i1;
            unsigned w0;
            uint64_t b0, b1;
            const double t = group(how, i0, i1, w0, b0, b1);
            P.count = mark;
            const double ns = t + X.fold_ns(w, !top) + EXP_FORK_NS;
#ifdef EXP_PLAN_TRACE
            if (top) std::fprintf(stderr, "split %d [%d,%d) w %u: %.3f ms, %.1f MB\n", how, lo, hi, w, ns / 1e6,
                                  double(accs + sbn4::algo::max(b0 + b1, merge)) / 1e6);
#endif
            // (the tasks in the parts only where TASKS_MARGIN ahead of them apart)
            if (t < inf && ns < TASKS_MARGIN * tasks_ns) cd[nc++] = cand{ns, accs + sbn4::algo::max(b0 + b1, merge), pkind::split, how, -1};
        }
    }
    for (int i = 0; i < n; ++i) X.cs[lo + i] = save[i];
    // (the tasks apart against the rest by time alone, a split TASKS_MARGIN ahead: the tie among the rest only)
    double tmin = inf, tother = inf;
    bool split_in = false;
    for (int i = 0; i < nc; ++i) {
        tmin = sbn4::algo::min(tmin, cd[i].ns);
        if (cd[i].k != pkind::tasks) tother = sbn4::algo::min(tother, cd[i].ns);
        split_in = split_in || cd[i].k == pkind::split;
    }
    const bool apart = tasks_ns < inf && !split_in && tasks_ns <= tother;
    if (!apart) tmin = tother;
    int s = -1;
    for (int i = 0; i < nc; ++i) {
        if ((cd[i].k == pkind::tasks) != apart) continue;
        if (cd[i].ns <= sbn4::algo::max((1 + tie) * tmin, dl) && (s < 0 || cd[i].b < cd[s].b || (cd[i].b == cd[s].b && cd[i].ns < cd[s].ns))) s = i;
    }
    if (s < 0) {
        P.count = mark;
        P.n[idx].kind = pkind::serial, P.n[idx].bytes = 0;
        return inf;
    }
    const cand &C = cd[s];
    if (C.k == pkind::split) {
        int i0, i1;
        unsigned w0;
        uint64_t b0, b1;
        const double over = X.fold_ns(w, !top) + EXP_FORK_NS, dn = dl > over ? dl - over : 0;
        const double t0 = gt[C.how][0], t1 = gt[C.how][1];
        const double t = EXP_SLACK ? group(C.how, i0, i1, w0, b0, b1, sbn4::algo::max(t1, dn), sbn4::algo::max(t0, dn))
                                   : group(C.how, i0, i1, w0, b0, b1);   // (again: its nodes and its order)
        pnode &N = P.n[idx];
        N.kind = pkind::split, N.w0 = w0, N.child[0] = i0, N.child[1] = i1;
        N.bytes = accs + sbn4::algo::max(b0 + b1, merge);
        return t < inf ? t + over : C.ns;
    }
    P.count = mark;   // (the tasks' rest plan, if chosen, lies below mark)
    P.n[idx].kind = C.k, P.n[idx].bytes = C.b;
    if (C.k == pkind::tasks) P.n[idx].child[0] = C.child;
    return C.ns;
}
template <class R>
void chunks_part(typename R::cx &rc, cspec *cs, const pplan &P, int idx, typename R::acc &o) noexcept;
template <class R>
struct chunk_fork {
    const typename R::cx *parent;
    cspec *cs;
    const pplan *P;
    int idx[2];
    typename R::acc *o[2];
#ifdef EXP_FORK_TRACE
    double took[2] = {0, 0};
#endif
};
template <class R>
void chunk_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<chunk_fork<R> *>(p);
#ifdef EXP_FORK_TRACE
    const double f0 = fork_now();
#endif
    typename R::cx rc = R::fork_child(*j.parent, pe, j.P->n[j.idx[part]].kind);
    chunks_part<R>(rc, j.cs, *j.P, j.idx[part], *j.o[part]);
#ifdef EXP_FORK_TRACE
    j.took[part] = fork_now() - f0;
#endif
}
// o (NO values of cap + 2 limbs) = the product of the node's chunks' factors on rc's ranks
template <class R>
void chunks_part(typename R::cx &rc, cspec *cs, const pplan &P, int idx, typename R::acc &o) noexcept {
    ctx &c = R::base(rc);
    const pnode &N = P.n[idx];
#ifdef EXP_PLAN_TRACE
    static const char *const kn[] = {"leaf", "serial", "one", "split", "tasks"};
    const auto t0 = std::chrono::steady_clock::now();
    struct done {
        const pnode &N;
        std::chrono::steady_clock::time_point t0;
        int idx;
        ~done() {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "part %d [%d,%d) w %u %s: pred %.3f ms took %.3f ms\n", idx, N.lo, N.hi, N.w, kn[int(N.kind)],
                         N.ns / 1e6, ms);
        }
    } dn{N, t0, idx};
#endif
    if (N.kind == pkind::one) {   // (a position the run's chunks do not reach: no factor)
        if (cs[N.lo].N) return R::team_one(rc, cs[N.lo], o);
        return R::identity(o);
    }
    if (N.kind == pkind::tasks) {   // (the rest's plan, then its last tasks on all its ranks into the same acc)
        chunks_part<R>(rc, cs, P, N.child[0], o);
        for (int i = P.n[N.child[0]].hi; i < N.hi; ++i)
            if (cs[i].N) R::fold(rc, cs[i], o, i);
        return;
    }
    if (N.kind != pkind::split) {   // (its chunks one after the other on its ranks: lean's on one, the trees on more)
        R::identity(o);
        for (int i = N.lo; i < N.hi; ++i) {
#ifdef EXP_PLAN_TRACE
            const auto f0 = std::chrono::steady_clock::now();
#endif
            if (cs[i].N) R::fold(rc, cs[i], o, i);
#ifdef EXP_PLAN_TRACE
            const double fm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
            std::fprintf(stderr, "  chunk %d (part %d w %u) N %llu sb %lld L %lld: w1 pred %.3f ms, fold took %.3f ms\n", i, idx,
                         N.w, (unsigned long long)cs[i].N, (long long)cs[i].sb, (long long)cs[i].u.n, cs[i].wt / 1e6, fm);
#endif
        }
        return;
    }
    frame_scope scope(c.e->stack);
    typename R::acc o0 = R::take_acc(c), o1 = R::take_acc(c);
    chunk_fork<R> j{&rc, cs, &P, {N.child[0], N.child[1]}, {&o0, &o1}};
#ifdef EXP_FORK_TRACE
    const double f0 = fork_now();
#endif
    exec_fork(*c.e, N.w0, size_t(P.n[N.child[0]].bytes), size_t(P.n[N.child[1]].bytes), chunk_fork_part<R>, &j);
#ifdef EXP_FORK_TRACE
    {
        const double tot = fork_now() - f0, pl = P.n[N.child[0]].ns, pr = P.n[N.child[1]].ns, pm = sbn4::algo::max(pl, pr);
        const unsigned w = N.w, w0 = N.w0, w1 = w - w0;
        const double idle = (tot - j.took[0]) * w0 + (tot - j.took[1]) * w1, pidle = (pm - pl) * w0 + (pm - pr) * w1;
        ++facc.part_n, facc.part_in += uint64_t(tot * w), facc.part_idle += uint64_t(sbn4::algo::max(idle, 0.0)),
            facc.part_pidle += uint64_t(pidle);
        if (fork_lines())
            std::fprintf(stderr, "  pfork [%d,%d) w %u (%u+%u) chunks %d+%d: took %.3f ms, parts %.3f / %.3f (pred %.3f / %.3f), idle %.1f%%\n",
                         N.lo, N.hi, w, w0, w1, P.n[N.child[0]].hi - P.n[N.child[0]].lo, P.n[N.child[1]].hi - P.n[N.child[1]].lo,
                         tot / 1e6, j.took[0] / 1e6, j.took[1] / 1e6, pl / 1e6, pr / 1e6, 100 * idle / (tot * w));
    }
#endif
    typename R::cx mc = rc;   // (a forked part's merge buffers now, where its children's frames were)
    R::merge_take(mc);
    R::combine(mc, o, o0, o1);
}
// the parts without predicted times (a burst too short to repay the planner): split by chunk_cost's weights
// (chunk_split, section 25) down to one rank (lean's leaves) or one chunk (its tree unforked unless the frame has room
// as it runs); a part whose split does not fit runs its chunks one after the other. -1: nothing fits
template <class R>
int cheap_part(part_quote<R> &q, cspec *cs, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P) noexcept {
    if (P.count == TREE_NODES) return -1;
    const int idx = int(P.count);
    P.n[P.count++] = pnode{lo, hi, w, 0, pkind::leaf, {-1, -1}, 0, 0};
    const int n = hi - lo;
    const uint64_t slot = q.slot_at(w, !top && EXP_LOADED), own = top ? 0 : q.bufs();
    if (w <= 1) {
        P.n[idx].bytes = top ? slot : q.bufs_leaf() + slot;
        return P.n[idx].bytes <= room ? idx : -1;
    }
    if (n >= 2) {
        unsigned w0 = 0;
        const int n0 = chunk_split(cs + lo, n, w, w0);
        const uint64_t out = q.out(), accs = (top ? R::NO * out : 0) + 2 * R::NO * out;
        const uint64_t merge = top ? slot : q.prod() + R::merge_bytes(q.lw(), out) + slot;
        if (accs + merge <= room) {
            const unsigned mark = P.count;
            const uint64_t rest = room - accs;
            const int i0 = cheap_part<R>(q, cs, lo, lo + n0, w0, rest, false, P);
            const int i1 = i0 < 0 ? -1 : cheap_part<R>(q, cs, lo + n0, hi, w - w0, rest - take_bytes(P.n[i0].bytes), false, P);
            if (i1 >= 0) {
                pnode &N = P.n[idx];
                N.kind = pkind::split, N.w0 = w0, N.child[0] = i0, N.child[1] = i1;
                N.bytes = accs + sbn4::algo::max(take_bytes(P.n[i0].bytes) + take_bytes(P.n[i1].bytes), merge);
                return idx;
            }
            P.count = mark;
        }
    }
    P.n[idx].kind = n == 1 && !top && q.g.table ? pkind::one : pkind::serial, P.n[idx].bytes = own + slot;
    if (n == 1 && !top) {   // (one chunk on w ranks: its tree's forks as chunk_tq plans them, where they fit)
        const cspec &x = cs[lo];
        bctx B{nullptr, x.u, x.sb, false, x.N, nullptr, nullptr, nullptr, x.tx, {}};
        const int64_t ub = x.u.n ? bits_of(x.u) : bitw(x.w);
        tcost<R> C{&q.tu, tshape{x.N, x.sb, x.u.n ? x.u.n : 1, q.g.cap, R::tl_extra(B), ub}, {}, 0, w};
        slot_store<128> sm;
        const tframe<R> F{C.s, &q.tu, &sm};
        tplan T;
        const tnode &root = T.n[tree_plan<R>(C, F, x.N, w, EXP_TREE_LW, true, true, T)];
        if (root.kind != tkind::serial) {
            const uint64_t tail = q.arena() + R::NW_TAIL * q.lw(), keep = own - tail + take_bytes(uint64_t(q.g.table) * 8);
            const uint64_t b = root.kind == tkind::fork && q.g.table ? sbn4::algo::max(own + slot, keep + sbn4::algo::max(slot, root.dyn))
                                                                    : own + sbn4::algo::max(slot, root.dyn);
            if (b <= room) P.n[idx].bytes = b;
        }
    }
    return P.n[idx].bytes <= room ? idx : -1;
}
// the planner's own time per tree plan (a chunk at a width; measured 3-16 us, 4200-182000 limbs, 2026-11-08), and the
// least multiple of it a burst repays: below it the parts by cheap_part
constexpr double EXP_PLAN_NS = 4000;
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)
inline double exp_plan_repay() noexcept { static const double v = std::getenv("EXP_REPAY") ? std::atof(std::getenv("EXP_REPAY")) : 100; return v; }
#define EXP_PLAN_REPAY (exp_plan_repay())   // EXP_REPAY=0: always planned, 1e9: always cheap
#else
constexpr double EXP_PLAN_REPAY = 100;
#endif
// the chunks' plan on w ranks within room (the top: the run's buffers): per-chunk memos on the caller's stack
template <class R>
double chunks_plan(const geo &g, const tuning &tu, cspec *cs, int n, unsigned w, uint64_t room, pplan &P,
                   slot_memo *slots = nullptr) noexcept {
    bool tasks = false;
    for (int i = 0; i < n; ++i) cs[i].id = i, tasks = tasks || cs[i].ta;
    if (!tasks) {   // (the burst's time by chunk_cost's units, products at the cap, against the planner's: cheap_part's
                    //  below; tasks have no such units: planned)
        double units = 0;
        for (int i = 0; i < n; ++i) units += chunk_cost(cs[i].N, cs[i].sb, g.cap);
        const double burst = units * mul_cost_ns(tu, uint64_t(g.cap), uint64_t(g.cap), 1) / double(w);
        const double plan = double(n) * (std::log2(double(w)) + 1) * EXP_PLAN_NS;
#ifdef EXP_PLAN_TRACE
        std::fprintf(stderr, "plan gate: burst %.3f ms (%.1f units), planner %.3f ms: %s\n", burst / 1e6, units, plan / 1e6,
                     burst < EXP_PLAN_REPAY * plan ? "cheap" : "planned");
#endif
        if (burst < EXP_PLAN_REPAY * plan && EXP_PART_FORCE == 0) {
            for (int i = 0; i < n; ++i) cs[i].wt = chunk_cost(cs[i].N, cs[i].sb, g.cap);
            part_quote<R> q{g, tu, 1};
            return cheap_part<R>(q, cs, 0, n, w, room, true, P) >= 0 ? 1 : 1e300;
        }
    }
    slot_store<1024> own;
    pctx<R> X{g, tu, cs, part_quote<R>{g, tu, 1}, w, slots ? slots : &own, {}, {}, 0};
    for (int i = 0; i < n; ++i) {   // (the groups' weights: each chunk's time on one rank)
        uint64_t need = 0;
        cs[i].wt = X.chunk_ns(i, 1, true, 0, need);
    }
#ifdef EXP_DUMP
    {   // (measurement builds: each chunk's predicted ms on r = 1 .. w ranks, loaded; the folds; for offline groupings)
        std::fprintf(stderr, "dump w %u cap %lld n %d fork_ns %.4f\n", w, (long long)g.cap, n, EXP_FORK_NS / 1e6);
        std::fprintf(stderr, "fold");
        for (unsigned r = 1; r <= w; ++r) std::fprintf(stderr, " %.4f", X.fold_ns(r, true) / 1e6);
        std::fprintf(stderr, "\n");
        for (int i = 0; i < n; ++i) {
            std::fprintf(stderr, "chunk %d N %llu sb %lld L %lld:", i, (unsigned long long)cs[i].N, (long long)cs[i].sb,
                         (long long)cs[i].u.n);
            for (unsigned r = 1; r <= w; ++r) {
                uint64_t need = 0;
                bool fr = false;
                std::fprintf(stderr, " %.4f", X.chunk_ns(i, r, true, UINT64_MAX / 4, UINT64_MAX / 4, need, fr) / 1e6);
            }
            std::fprintf(stderr, "\n");
        }
    }
#endif
    int root = 0;
    const double est = part_plan<R>(X, 0, n, w, room, true, P, root);
#ifdef EXP_PLAN_TRACE
    static const char *const kn[] = {"leaf", "serial", "one", "split", "tasks"};
    std::fprintf(stderr, "plan: %d chunks w %u room %.1f MB: est %.3f ms, top bytes %.1f MB\n", n, w, double(room) / 1e6, est / 1e6,
                 double(P.n[0].bytes) / 1e6);
    for (unsigned i = 0; i < P.count && est < 1e300; ++i) {
        const pnode &N = P.n[i];
        std::fprintf(stderr, "  node %u [%d,%d) w %u %s bytes %.1f MB ns %.3f\n", i, N.lo, N.hi, N.w, kn[int(N.kind)],
                     double(N.bytes) / 1e6, N.ns / 1e6);
    }
#endif
    return est;
}
// the bound family's plan, the quote's and the run's alike (one pure rule; docs/design/fp-team-tree.md 3g): the least
// frame among its plans within shrinking rooms (0.85^k of the unbounded one's, k = 1 .. 14: the time is not monotone in
// the room) whose predicted time is within EXP_MEM_TIE of the unbounded plan's; only where the burst repays the scan
// (EXP_MEM_REPAY times the planner's estimate for the 15 plans). cs reordered as the chosen plan's (its ids: positions)
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)
inline double exp_mem_tie() noexcept { static const double v = std::getenv("EXP_MEM_TIE") ? std::atof(std::getenv("EXP_MEM_TIE")) : 0.03; return v; }
#define EXP_MEM_TIE (exp_mem_tie())   // EXP_MEM_TIE=0: the fastest plan's frame
#else
// (3 %: p(10^15) W8 -18 % memory at +1.5 % time, p(10^16) W4 -44 % at +2.1 %, W8 -18 % at +0.2 %; 5 % took 1.83M limbs
// W16 to +8 % against its predicted 5 %; bench/runs/2026-11-08_balance 10)
#define EXP_MEM_TIE 0.03
#endif
constexpr double EXP_MEM_REPAY = 100;
constexpr int TIE_STEPS[] = {1, 2, 3, 4, 6, 9, 13};   // (the rooms 0.85^k of the unbounded frame tried)
inline double tie_room(uint64_t B, int k) noexcept {
    double room = double(B);
    for (int i = 0; i < k; ++i) room *= 0.85;
    return room;
}
// kfix >= 0: the step the quote chose (its plan stores it: two plans here, not the scan); kout: the step chosen
template <class R>
double tied_plan(const geo &g, const tuning &tu, cspec *cs, int n, unsigned w, pplan &P, slot_memo *slots, int kfix = -1,
                 int *kout = nullptr) noexcept {
    cspec keep[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) {
        keep[i] = cs[i];
        if (cs[i].u.p == &cs[i].w) keep[i].u.p = &keep[i].w;
    }
    auto restore = [&] {
        for (int i = 0; i < n; ++i) {
            cs[i] = keep[i];
            if (keep[i].u.p == &keep[i].w) cs[i].u.p = &cs[i].w;
        }
    };
    if (kout) *kout = 0;
    const double est = chunks_plan<R>(g, tu, cs, n, w, UINT64_MAX / 4, P, slots);
    const double plan_ns = double(n) * (std::log2(double(w)) + 1) * EXP_PLAN_NS;
    const int steps = int(sizeof(TIE_STEPS) / sizeof(TIE_STEPS[0]));
    if (est >= 1e300 || kfix == 0) return est;
    const uint64_t B = P.n[0].bytes;
    int at = kfix;
    if (at < 0) {   // (the scan: where the burst repays its plans)
        if (EXP_MEM_TIE <= 0 || est < EXP_MEM_REPAY * (steps + 1) * plan_ns) return est;
        uint64_t best = B;
        for (int i = 0; i < steps; ++i) {
            restore();
            pplan Q;
            const double e = chunks_plan<R>(g, tu, cs, n, w, uint64_t(tie_room(B, TIE_STEPS[i])), Q, slots);
            if (e <= (1 + EXP_MEM_TIE) * est && Q.n[0].bytes < best) best = Q.n[0].bytes, at = TIE_STEPS[i];
        }
        if (at < 0) {
            restore();
            P.count = 0;
            return chunks_plan<R>(g, tu, cs, n, w, UINT64_MAX / 4, P, slots);
        }
    }
    if (kout) *kout = at;
    restore();
    P.count = 0;
    return chunks_plan<R>(g, tu, cs, n, w, uint64_t(tie_room(B, at)), P, slots);
}
// o *= the chunks' factors: one after the other on one rank; on a team by the quote's plan: the bound family's bf (nbf
// chunks: the chunks_frame of the run's sizes, recomputed, so within the frame), the run's chunks in its positions (each
// no larger than the bound's at its position: fewer terms, its trees' forks checked against the room as they run); bf
// null: planned on the run's chunks within the frame's room
template <class R>
void run_chunks(typename R::cx &rc, cspec *cs, int n, typename R::acc &o, const cspec *bf = nullptr, int nbf = 0,
                bool *apart = nullptr) noexcept {
    ctx &c = R::base(rc);
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || c.serial || n < 1 || c.g.Wd < EXP_CHUNKS_PAR_MIN) {
        for (int i = 0; i < n; ++i) R::fold(rc, cs[i], o, i);
        return;
    }
    pplan P;
#ifdef EXP_PLAN_TRACE
    const auto p0 = std::chrono::steady_clock::now();
#endif
    cspec rp[CHUNK_SPECS];
    cspec *run = cs;
    double est = 1e300;
    const uint64_t room = c.e->stack.room(64);
    slot_store<1024> slots;   // (filled while planning; its parts' chunk trees read it)
    bool planned = false, tasks = false;
    for (int i = 0; i < n; ++i) tasks = tasks || cs[i].ta;
    if (bf && nbf >= n && tasks && EXP_RUNFIRST) {   // (the run's own chunks first, unbounded: their plan where it fits the frame,
        cspec keep[CHUNK_SPECS];            //  their times the run's own, not the bound family's larger chunks')
        for (int i = 0; i < n; ++i) {
            keep[i] = cs[i];
            if (cs[i].u.p == &cs[i].w) keep[i].u.p = &keep[i].w;
        }
        est = chunks_plan<R>(c.g, *c.tu, cs, n, w, UINT64_MAX / 4, P, &slots);
        // (a plan with its tasks apart, after the chunks on all ranks: the bound family's, the plan of the order without
        //  tasks in the parts; measured 2026-11-09: the run's own chunk plan at W4 2 % slower, bench/runs/2026-11-08_balance)
        planned = est < 1e300 && P.n[0].bytes <= room && P.n[0].kind != pkind::tasks;
        if (est < 1e300 && P.n[0].kind == pkind::tasks && apart) {   // (the caller runs the order without tasks)
            for (int i = 0; i < n; ++i) {
                cs[i] = keep[i];
                if (keep[i].u.p == &keep[i].w) cs[i].u.p = &cs[i].w;
            }
            *apart = true;
            return;
        }
        if (!planned) {   // (the run's order again: the bound family's plan maps its chunks by position)
            for (int i = 0; i < n; ++i) {
                cs[i] = keep[i];
                if (keep[i].u.p == &keep[i].w) cs[i].u.p = &cs[i].w;
            }
            est = 1e300, P.count = 0;
        }
    }
    if (!planned && bf && nbf >= n) {
        cspec bc[CHUNK_SPECS];
        for (int i = 0; i < nbf; ++i) {
            bc[i] = bf[i];
            if (bf[i].u.p == &bf[i].w) bc[i].u.p = &bc[i].w;
        }
        est = tied_plan<R>(c.g, *c.tu, bc, nbf, w, P, &slots, c.tie_k);
        if (est < 1e300 && P.n[0].bytes <= room) {
            for (int i = 0; i < nbf; ++i) {
                const int id = bc[i].id;
                rp[i] = id < n ? cs[id] : cspec{};   // (N 0: a position the run's chunks do not reach)
            }
            run = rp;
        } else {   // (a smaller frame, a budget step: planned within it)
            est = 1e300, P.count = 0;
        }
    }
    if (run == cs && !planned) est = chunks_plan<R>(c.g, *c.tu, cs, n, w, room, P, &slots);
    const pnode &top = P.n[0];
#ifdef EXP_PLAN_TRACE
    std::fprintf(stderr, "run_chunks: %d chunks (bound %d) w %u Wd %lld: plan %.3f ms, est %.3f ms, %u parts, top %d%s\n", n,
                 nbf, w, (long long)c.g.Wd,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count(), est / 1e6, P.count,
                 int(top.kind), run == rp ? " (the bound's plan)" : planned ? " (the run's own, unbounded)" : "");
#endif
    c.slots = &slots;
#ifdef EXP_FORK_TRACE
    const double r0 = fork_now();
#endif
    if (est >= 1e300 || top.kind == pkind::serial || top.kind == pkind::leaf) {   // (on all ranks, into o)
        for (int i = 0; i < n; ++i)
            if (cs[i].N) R::fold(rc, cs[i], o, i);
    } else {
        frame_scope scope(c.e->stack);
        typename R::acc p = R::take_acc(c);
        chunks_part<R>(rc, run, P, 0, p);
        R::apply(rc, o, p);
    }
#ifdef EXP_FORK_TRACE
    {
        const double tot = (fork_now() - r0) * w;
        auto pc = [&](const std::atomic<uint64_t> &v) { return 100.0 * double(v.load()) / tot; };
        std::fprintf(stderr, "forks: burst %.3f ms x %u ranks; parts %llu forks: in %.1f%%, idle %.1f%% (pred %.1f%%); "
                     "trees %llu forks: in %.1f%%, idle %.1f%% (pred %.1f%%)\n", tot / w / 1e6, w,
                     (unsigned long long)facc.part_n.load(), pc(facc.part_in), pc(facc.part_idle), pc(facc.part_pidle),
                     (unsigned long long)facc.tree_n.load(), pc(facc.tree_in), pc(facc.tree_idle), pc(facc.tree_pidle));
        facc.tree_n = 0, facc.tree_in = 0, facc.tree_idle = 0, facc.tree_pidle = 0;
        facc.part_n = 0, facc.part_in = 0, facc.part_idle = 0, facc.part_pidle = 0;
    }
#endif
    c.slots = nullptr;
}

}  // namespace fparts

}  // namespace sbn4::plan
