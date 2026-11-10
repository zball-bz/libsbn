// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). A block on a team: its top nodes
// forked onto halves of the team (gamma.md 13.4 items 2 and 3). Before it: series/harmonic_merge.inc; after it:
// series/harmonic_chain.inc.

// ---- a block on a team (gamma.md 13.4 items 2 and 3) ----
// The block's top nodes fork onto halves of the team down to single ranks while a node has fork_min_terms: the fork
// tree, whose leaves (parts) run the serial tree on their ranks. Each node's output lies in the region of its depth's
// parity, in its leaves' columns: two nodes of one parity overlap only where one holds the other, and the inner one is
// consumed (by its parent, of the other parity) before the outer one is written. The parts' frames and the fork
// nodes' merges lie in the work region, a node's area holding its children's areas or its merge's frame (its children
// are done by then). No level's L and R rooms are held while the parts run (13.3).
// The cuts: a node's two subtrees take equal predicted times, the cost of [x, y) (its root's T and E bits by the
// bounds, times log2 of its terms) over the summed speeds of each half's ranks (each part's cost per second and rank
// on the blocks before; equal at first and in the query's account), within [0.35, 0.65] of the node (13.2: on this
// host's balanced power mode the second CCD ran at 0.80 of the first's clock under sustained load).
constexpr unsigned fork_depths = 8;
constexpr uint64_t fork_min_terms = 2048;
constexpr uint64_t part_stack = 128 << 10;   // a part's leader on a worker's stack: the recursion, leaf batches
constexpr unsigned fork_max_nodes = 2 * team_max_width;
struct fork_node {
    uint64_t x, y, mid;
    unsigned base, width, depth;
    int child[2];             // -1: a part
    rooms5 rooms;             // its output's
    uint64_t out_off;         // its output in its parity's region (limbs)
    uint64_t col[2];          // a part: its columns' limbs in the two regions
    uint64_t own;             // a part: its tree's frame; a fork: its merge's (bytes)
    uint64_t work_off, work;  // its area in the work region (bytes)
};
struct fork_plan {
    fork_node node[fork_max_nodes];
    unsigned count;
    uint64_t region[2];       // limbs
    uint64_t work;            // bytes
    uint64_t stack;           // a worker's stack need
    // at equal speeds the cuts are the midpoints: the block's level rooms and odd powers serve every node (the parts'
    // trees are the block's own subtrees); null: the parts' own, from their ranges
    const struct level_rooms *lv;
    const upow_table *up;
};
uint64_t round8(uint64_t x) noexcept { return (x + 7) & ~uint64_t(7); }
uint64_t out_limbs(const rooms5 &r) noexcept {
    return round8(r.d) + round8(r.t) + round8(r.c) + round8(r.e) + round8(r.m);
}
hval out_at(limb *p, const rooms5 &r) noexcept {
    hval h{};
    const uint64_t rr[5] = {r.d, r.t, r.c, r.e, r.m};
    for (unsigned i = 0; i < 5; ++i) h.room[i] = rr[i], h.v[i] = value{rr[i] ? p : nullptr, 0, 0, 0, 0}, p += round8(rr[i]);
    return h;
}
double fork_cost(uint64_t n, uint64_t x, uint64_t y) noexcept {
    const bits5 b = node_bits(n, x, y);
    return (b.t + b.e) * std::log2(double(y - x) + 1);
}
// the cut of [x, y) between halves of speeds s0 and s1: the least m in the clamp with cost(x, m) s1 >= cost(m, y) s0
uint64_t fork_cut(uint64_t n, uint64_t x, uint64_t y, double s0, double s1) noexcept {
    const uint64_t len = y - x;
    uint64_t lo = x + std::max<uint64_t>(1, uint64_t(0.35 * double(len))), hi = x + uint64_t(0.65 * double(len));
    auto f = [&](uint64_t m) { return fork_cost(n, x, m) * s1 - fork_cost(n, m, y) * s0; };   // increasing in m
    if (f(lo) >= 0) return lo;
    if (f(hi) <= 0) return hi;
    while (hi - lo > 1) {
        const uint64_t m = lo + (hi - lo) / 2;
        (f(m) >= 0 ? hi : lo) = m;
    }
    return hi;
}
int fork_build(fork_plan &P, uint64_t n, uint64_t lcm, const double *speed, uint64_t x, uint64_t y, unsigned base,
               unsigned width, unsigned depth) noexcept {
    const unsigned i = P.count++;
    fork_node &N = P.node[i];
    N = fork_node{};
    N.x = x, N.y = y, N.base = base, N.width = width, N.depth = depth, N.child[0] = N.child[1] = -1;
    N.rooms = P.lv ? P.lv->r[depth] : rooms_of(n, x, y, lcm);
    if (width >= 2 && y - x >= fork_min_terms && depth + 1 < fork_depths && P.count + 2 <= fork_max_nodes) {
        const unsigned w0 = width / 2;
        double s0 = 0, s1 = 0;
        if (speed)
            for (unsigned r = 0; r < width; ++r) (r < w0 ? s0 : s1) += speed[base + r];
        const uint64_t mid = speed ? fork_cut(n, x, y, s0, s1) : (x + y) / 2;
        const int c0 = fork_build(P, n, lcm, speed, x, mid, base, w0, depth + 1);
        const int c1 = fork_build(P, n, lcm, speed, mid, y, base + w0, width - w0, depth + 1);
        P.node[i].mid = mid, P.node[i].child[0] = c0, P.node[i].child[1] = c1;
    }
    return int(i);
}
// the columns (dens: the most limbs per term over the ancestors of each parity), the regions' offsets and sizes
void fork_columns(fork_plan &P, unsigned i, double d0, double d1) noexcept {
    fork_node &N = P.node[i];
    const double dn = double(out_limbs(N.rooms)) / double(N.y - N.x);
    (N.depth % 2 ? d1 : d0) = std::max(N.depth % 2 ? d1 : d0, dn);
    N.out_off = P.region[N.depth % 2];   // its first leaf's column (filled below, left to right)
    if (N.child[0] < 0) {
        const double t = double(N.y - N.x);
        N.col[0] = d0 > 0 ? round8(uint64_t(std::ceil(d0 * t)) + 8) : 0;
        N.col[1] = d1 > 0 ? round8(uint64_t(std::ceil(d1 * t)) + 8) : 0;
        P.region[0] += N.col[0], P.region[1] += N.col[1];
        return;
    }
    fork_columns(P, unsigned(N.child[0]), d0, d1);
    fork_columns(P, unsigned(N.child[1]), d0, d1);
}
uint64_t round64(uint64_t x) noexcept { return (x + 63) & ~uint64_t(63); }
// the frames: a part's tree, a fork's merge (with U_L's odd power), each an account at its width (loaded products below
// the root: other parts run at once); the work areas bottom-up, their offsets top-down
void fork_accounts(fork_plan &P, const hctx &c, unsigned leaf, unsigned i) noexcept {
    fork_node &N = P.node[i];
    hctx ac{nullptr, plan::mul_rule{c.rule.tu, N.width, false, N.depth > 0, c.rule.beyond}, c.n, c.odd, c.m};
    ac.cache = c.cache, ac.lcm = c.lcm, ac.shared = c.shared;
    if (N.child[0] < 0) {
        hval out = out_at(nullptr, N.rooms);
        if (P.lv) {
            ac.up = P.up;
            tree(ac, N.x, N.y, leaf, *P.lv, N.depth, out);
        } else {
            const level_rooms lv = block_levels(ac, N.x, N.y, leaf);
            upow_table ut;
            if (c.odd > 1) upow_build(ac, N.x, N.y, lv.depth, ut), ac.up = &ut;
            tree(ac, N.x, N.y, leaf, lv, 0, out);
        }
        N.own = ac.peak + 64;
        N.work = round64(N.own);
        P.stack = std::max({P.stack, ac.stack, part_stack});
        return;
    }
    fork_accounts(P, c, leaf, unsigned(N.child[0]));
    fork_accounts(P, c, leaf, unsigned(N.child[1]));
    const fork_node &C0 = P.node[N.child[0]], &C1 = P.node[N.child[1]];
    hval L = out_at(nullptr, C0.rooms), R = out_at(nullptr, C1.rooms), out = out_at(nullptr, N.rooms);
    value none{};
    uint64_t ur = 0;
    value *u = &none;
    if (c.odd > 1 && P.lv) ac.up = P.up, u = &upow_of(ac, N.depth, N.mid - N.x, ur);
    else if (c.odd > 1) {
        ur = u_room(c.odd, N.mid - N.x), none = make(ac, ur);
        odd_power(ac, none, ur, c.odd, N.mid - N.x);
    }
    merge_node(ac, N.x, N.mid, N.y, L, R, out, *u, ur);
    N.own = ac.peak + 64;
    N.work = std::max(C0.work + C1.work, round64(N.own));
    P.stack = std::max(P.stack, ac.stack);
}
void fork_offsets(fork_plan &P, unsigned i, uint64_t off) noexcept {
    fork_node &N = P.node[i];
    N.work_off = off;
    if (N.child[0] < 0) return;
    fork_offsets(P, unsigned(N.child[0]), off);
    fork_offsets(P, unsigned(N.child[1]), off + P.node[N.child[0]].work);
}
// speed null: the midpoints, with the block's level rooms lv and odd powers up
void fork_plan_of(fork_plan &P, const hctx &c, uint64_t a, uint64_t b, unsigned leaf, const double *speed,
                  const level_rooms *lv, const upow_table *up) noexcept {
    P.count = 0, P.region[0] = P.region[1] = 0, P.stack = 0;
    P.lv = speed ? nullptr : lv, P.up = speed ? nullptr : up;
    fork_build(P, c.n, c.lcm, speed, a, b, 0, c.rule.threads, 0);
    fork_columns(P, 0, 0, 0);
    fork_accounts(P, c, leaf, 0);
    fork_offsets(P, 0, 0);
    P.work = P.node[0].work;
}
struct fork_exec {
    const fork_plan *P;
    const hctx *root;
    unsigned leaf;
    limb *region[2];
    uint8_t *work;
    double *seconds;   // per node: a part's time
    hval *outs;        // per node: its output (each written by its node's leader, read by its parent's after the fork)
};
double seconds_now() noexcept {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9 * double(t.tv_nsec);
}
void fork_node_run(const fork_exec &X, unsigned i, team_view tv) noexcept;
struct fork_pair {
    const fork_exec *X;
    int child[2];
};
void fork_pair_part(void *p, unsigned part, team_view v) {
    const fork_pair &j = *static_cast<const fork_pair *>(p);
    fork_node_run(*j.X, unsigned(j.child[part]), v);
}
void fork_node_run(const fork_exec &X, unsigned i, team_view tv) noexcept {
    const fork_node &N = X.P->node[i];
    frame f(X.work + N.work_off, N.work);
    const exec e{f, tv};
    const hctx &P = *X.root;
    hctx c{&e, plan::mul_rule{P.rule.tu, tv.t ? tv.width : 1, false, N.depth > 0}, P.n, P.odd, P.m};
    c.lcm = P.lcm, c.shared = P.shared;
    hval &out = X.outs[i];
    out = out_at(X.region[N.depth % 2] + N.out_off, N.rooms);
    if (N.child[0] < 0) {
        const double t0 = seconds_now();
        if (X.P->lv) {
            c.up = X.P->up;
            tree(c, N.x, N.y, X.leaf, *X.P->lv, N.depth, out);
        } else {
            const level_rooms lv = block_levels(c, N.x, N.y, X.leaf);
            upow_table ut;
            if (c.odd > 1) upow_build(c, N.x, N.y, lv.depth, ut), c.up = &ut;
            tree(c, N.x, N.y, X.leaf, lv, 0, out);
        }
        X.seconds[i] = seconds_now() - t0;
        SBN4_FRAME_RETIRED(f);
        return;
    }
    fork_pair j{&X, {N.child[0], N.child[1]}};
    team_fork(tv, X.P->node[N.child[0]].width, fork_pair_part, &j);
    hval &L = X.outs[N.child[0]], &R = X.outs[N.child[1]];
    value none{};
    uint64_t ur = 0;
    value *u = &none;
    if (c.odd > 1 && X.P->lv) c.up = X.P->up, u = &upow_of(c, N.depth, N.mid - N.x, ur);
    else if (c.odd > 1) {
        ur = u_room(c.odd, N.mid - N.x), none = make(c, ur);
        odd_power(c, none, ur, c.odd, N.mid - N.x);
    }
    merge_node(c, N.x, N.mid, N.y, L, R, out, *u, ur);
    SBN4_FRAME_RETIRED(f);
}
