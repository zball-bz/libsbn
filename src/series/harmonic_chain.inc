// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). The chain: blocks from the tail, the
// tail truncated (gamma.md 3.3), with and without the lcm. Before it: series/harmonic_fork.inc; after it: the blocks'
// tree over the team, its plan and the entries in series/harmonic.cpp.

// ---- the chain: blocks from the tail, the tail (D, T, E) truncated (gamma.md 3.3) ----

// tail = block o tail, truncated to w limbs each, in the tail's own rooms (tr limbs): the block's exact values (rooms
// B.room), each of the tail's values overwritten after its last use (E_t, then D_t, then T_t). Every product's operands
// and the powers of D_t cut to their top w + 2 limbs first (positive values: relative errors below 2^-64(w + 1) each,
// against the window's 2^-64(w - 1)), so no product is longer than (w + 2) + (w + 2). Each product runs into a transient
// room and keeps its top limbs only (w + 3 of a window's operand: a superset of the window's, the same sums as cutting
// the whole product), so at most four kept values and one product live at once (gamma.md 13.4 item 1).
// need_c (a left operand's chain, gamma.md 14): the tail carries C too, tl[3]: C = C_b D_t + D_b C_t (C_b D_t the E
// part's CD; C_t's last use there)
void merge_chain(hctx &c, uint64_t a, uint64_t mid, hval &B, value *tl, uint64_t tr, uint64_t w, value &u,
                 uint64_t ur, bool need_c = false) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a, ush = 2 * uint64_t(c.m) * lenL, wk = w + 2, wr = w + 5;
    if (c.odd > 1 && ur > wk) keep_top(u, wk), ur = wk;   // U_b: the same cut
    value &Dt = tl[0], &Tt = tl[1], &Et = tl[2];
    if (need_c) keep_top(tl[3], wk);
    // the block's values cut (D_b and C_b multiply the tail's values only: the same cut)
    const uint64_t bd = sbn4::algo::min(B.room[D], wk), bt = sbn4::algo::min(B.room[T], wk), bc = sbn4::algo::min(B.room[C], wk),
                   be = sbn4::algo::min(B.room[E], wk);
    for (unsigned x : {D, T, C, E}) keep_top(B.v[x], wk);
    const uint64_t dt = sbn4::algo::min(tr, wk);
    keep_top(Dt, wk), keep_top(Tt, wk), keep_top(Et, wk);
    // dst = the top `keep` limbs of x y (x, y in rooms xr, yr; &x == &y: the square), through a transient room
    auto kept = [&](value &dst, value &x, uint64_t xr, value &y, uint64_t yr, uint64_t keep) {
        const auto kt = c.save();
        value t = make(c, xr + yr);
        product(c, t, xr + yr, x, xr, y, yr);
        if (c.e) {
            const uint64_t drop = t.n > keep ? t.n - keep : 0;
            std::memcpy(dst.p, t.p + drop, (t.n - drop) * 8);
            dst.n = t.n - drop, dst.e2 = t.e2 + int64_t(64 * drop), dst.neg = 0;
            trim(dst);
        }
        c.restore(kt);
    };
    // x and y cut below the top w + 2 limbs of their larger top
    auto window = [&](value &x, value &y) {
        if (!c.e) return;
        const int64_t top = sbn4::algo::max(top_of(x), top_of(y)), floor = top - int64_t(64 * (w + 2));
        cut_below(x, floor), cut_below(y, floor);
    };
    // dst = x + y within the window, then w (x and y destroyed; y may be dst's own value; x's room holds the sum)
    auto windowed = [&](value &x, value &y, value &dst) {
        window(x, y);
        add_into(c, x, y);
        keep_top(x, w);
        if (c.e) std::memcpy(dst.p, x.p, x.n * 8), dst.n = x.n, dst.e2 = x.e2;
    };
    // S = D_t^2 (until T)
    value S = make(c, wr);
    kept(S, Dt, dt, Dt, dt, wk);
    const auto ks = c.save();
    // E = E_b S D_t + U_b (C_b D_t T_t + D_b E_t): E_t's last use
    {
        value Y = make(c, wr);
        {
            const auto kc = c.save();
            value CD = make(c, wr), Z = make(c, wr);
            kept(CD, B.v[C], bc, Dt, dt, wk);
            kept(Y, CD, wk, Tt, dt, w + 3);
            if (need_c) {   // C = CD + D_b C_t (CD's last use)
                value c2 = make(c, wr);
                kept(c2, B.v[D], bd, tl[3], dt, w + 3);
                windowed(CD, c2, tl[3]);
            }
            kept(Z, B.v[D], bd, Et, dt, w + 3);
            window(Y, Z);
            add_into(c, Y, Z);
            c.restore(kc);
        }
        value *y = &Y, Yu{};
        if (c.odd > 1) {
            Yu = make(c, wr + ur);
            product(c, Yu, wr + ur, Y, wr, u, ur);
            y = &Yu;
        }
        y->e2 += int64_t(ush);
        value x = make(c, wr);
        {
            const auto kx = c.save();
            value X = make(c, wr);
            kept(X, S, wk, Dt, dt, wk);
            kept(x, B.v[E], be, X, wk, w + 3);
            c.restore(kx);
        }
        windowed(x, *y, Et);
    }
    c.restore(ks);
    // D = D_b D_t: D_t's last use
    kept(Dt, B.v[D], bd, Dt, dt, w);
    // T = T_b S + U_b T_t: T_t's last use (T_t itself the second term: in its room, tr >= w + 4)
    {
        value x = make(c, wr);
        kept(x, B.v[T], bt, S, wk, w + 3);
        if (c.odd > 1) {
            const uint64_t yr = dt + ur + 4;
            value y = make(c, yr);
            product(c, y, yr, Tt, dt, u, ur);
            y.e2 += int64_t(ush);
            windowed(x, y, Tt);
        } else {
            value y = Tt;
            y.e2 += int64_t(ush);
            windowed(x, y, Tt);
        }
    }
    c.restore(k);
}

// The same with the lcm (gamma.md 13.4 item 5): the tail (D, T, E, M) with E normalized by M; across the chain no common
// factor taken out (M = M_b M_t, so M / M_b = M_t and M / M_t = M_b):
//   D = D_b D_t   T = T_b D_t^2 + U_b T_t   M = M_b M_t   E = E_b D_t^2 M_t + U_b (C_b M_t T_t + M_b E_t)
// each tail value overwritten after its last use (E_t, then M_t, D_t, T_t)
void merge_chain_lcm(hctx &c, uint64_t a, uint64_t mid, hval &B, value *tl, uint64_t tr, uint64_t w, value &u,
                     uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a, ush = 2 * uint64_t(c.m) * lenL, wk = w + 2, wr = w + 5;
    if (c.odd > 1 && ur > wk) keep_top(u, wk), ur = wk;
    value &Dt = tl[0], &Tt = tl[1], &Et = tl[2], &Mt = tl[3];
    const uint64_t bd = sbn4::algo::min(B.room[D], wk), bt = sbn4::algo::min(B.room[T], wk), bc = sbn4::algo::min(B.room[C], wk),
                   be = sbn4::algo::min(B.room[E], wk), bm = sbn4::algo::min(B.room[M], wk);
    for (unsigned x : {D, T, C, E, M}) keep_top(B.v[x], wk);
    const uint64_t dt = sbn4::algo::min(tr, wk);
    keep_top(Dt, wk), keep_top(Tt, wk), keep_top(Et, wk), keep_top(Mt, wk);
    auto kept = [&](value &dst, value &x, uint64_t xr, value &y, uint64_t yr, uint64_t keep) {
        const auto kt = c.save();
        value t = make(c, xr + yr);
        product(c, t, xr + yr, x, xr, y, yr);
        if (c.e) {
            const uint64_t drop = t.n > keep ? t.n - keep : 0;
            std::memcpy(dst.p, t.p + drop, (t.n - drop) * 8);
            dst.n = t.n - drop, dst.e2 = t.e2 + int64_t(64 * drop), dst.neg = 0;
            trim(dst);
        }
        c.restore(kt);
    };
    auto window = [&](value &x, value &y) {
        if (!c.e) return;
        const int64_t top = sbn4::algo::max(top_of(x), top_of(y)), floor = top - int64_t(64 * (w + 2));
        cut_below(x, floor), cut_below(y, floor);
    };
    auto windowed = [&](value &x, value &y, value &dst) {
        window(x, y);
        add_into(c, x, y);
        keep_top(x, w);
        if (c.e) std::memcpy(dst.p, x.p, x.n * 8), dst.n = x.n, dst.e2 = x.e2;
    };
    value S = make(c, wr);
    kept(S, Dt, dt, Dt, dt, wk);
    const auto ks = c.save();
    // E: E_t's last use
    {
        value Y = make(c, wr);
        {
            const auto kc = c.save();
            value CA = make(c, wr), Z = make(c, wr);
            kept(CA, B.v[C], bc, Mt, dt, wk);
            kept(Y, CA, wk, Tt, dt, w + 3);
            kept(Z, B.v[M], bm, Et, dt, w + 3);
            window(Y, Z);
            add_into(c, Y, Z);
            c.restore(kc);
        }
        value *y = &Y, Yu{};
        if (c.odd > 1) {
            Yu = make(c, wr + ur);
            product(c, Yu, wr + ur, Y, wr, u, ur);
            y = &Yu;
        }
        y->e2 += int64_t(ush);
        value x = make(c, wr);
        {
            const auto kx = c.save();
            value X = make(c, wr);
            kept(X, S, wk, Mt, dt, wk);
            kept(x, B.v[E], be, X, wk, w + 3);
            c.restore(kx);
        }
        windowed(x, *y, Et);
    }
    c.restore(ks);
    kept(Mt, B.v[M], bm, Mt, dt, w);   // M_t's last use
    kept(Dt, B.v[D], bd, Dt, dt, w);   // D_t's
    {
        value x = make(c, wr);
        kept(x, B.v[T], bt, S, wk, w + 3);
        if (c.odd > 1) {
            const uint64_t yr = dt + ur + 4;
            value y = make(c, yr);
            product(c, y, yr, Tt, dt, u, ur);
            y.e2 += int64_t(ush);
            windowed(x, y, Tt);
        } else {
            value y = Tt;
            y.e2 += int64_t(ush);
            windowed(x, y, Tt);
        }
    }
    c.restore(k);
}

// the frame a forked block takes: the regions and the work area, then (after the work area and the second region are
// released) the chain merge's
uint64_t fork_block_bytes(const fork_plan &P, uint64_t chain) noexcept {
    const uint64_t r0 = plan::take_bytes(P.region[0] * 8);
    return sbn4::algo::max(r0 + plan::take_bytes(P.region[1] * 8) + plan::take_bytes(P.work), r0 + chain);
}

// The blocks [i0, j0) as a chain from j0 - 1 (gamma.md 3.3) into the tail tl (rooms tr; D, T, E, then M with the lcm or
// C where need_c): each block's exact tree (one rank: serial; more: forked), merged into the tail. On a team the
// forks' plan, the cache of its accounts and the parts' measured speeds lie in the frame.
void chain_range(hctx &c, const harmonic_plan &p, unsigned i0, unsigned j0, value *tails, uint64_t tr, bool need_c) noexcept {
    const unsigned nt = c.lcm || need_c ? 4 : 3;
    const bool forked = c.rule.threads >= 2;
    slot_cache *cache = c.cache;
    fork_plan *Pp = nullptr;
    hval *outs = nullptr;
    double *speed = nullptr, *seconds = nullptr;
    if (forked) {
        limb *cp = c.take((sizeof(slot_cache) + 7) / 8);
        limb *pp = c.take((sizeof(fork_plan) + 7) / 8), *op = c.take((sizeof(hval) * fork_max_nodes + 7) / 8);
        limb *sp = c.take(team_max_width + fork_max_nodes);
        if (c.e) {
            cache = reinterpret_cast<slot_cache *>(cp);
            for (auto &x : cache->e) x = slot_cache::entry{};
            Pp = reinterpret_cast<fork_plan *>(pp), outs = reinterpret_cast<hval *>(op);
            speed = reinterpret_cast<double *>(sp), seconds = speed + team_max_width;
            for (unsigned r = 0; r < team_max_width; ++r) speed[r] = 1;
        }
    }
    fork_plan &P = c.e && forked ? *Pp : *c.pscratch;
    bool measured = false;
    for (unsigned i = j0; i-- > i0;) {
        const uint64_t a = p.cut[i], b = p.cut[i + 1];
        const auto k = c.save();
        const level_rooms lv = block_levels(c, a, b, p.leaf);
        // the chain's U_b = odd^(2 (b - a)); the serial tree's odd powers per level
        upow_table ut;
        value ub{};
        uint64_t ubr = 0;
        if (c.odd > 1 && i + 1 < j0) {
            ubr = u_room(c.odd, b - a), ub = make(c, ubr);
            odd_power(c, ub, ubr, c.odd, b - a);
        }
        hval B;
        if (!forked) {
            B = make4(c, lv.r[0]);
            if (c.odd > 1) upow_build(c, a, b, lv.depth, ut), c.up = &ut;
            tree(c, a, b, p.leaf, lv, 0, B);
        } else {
            if (c.odd > 1) upow_build(c, a, b, lv.depth, ut), c.up = &ut;   // (the midpoints' plan's)
            // the plan at the measured speeds where its frame fits, else at equal ones (the query's: it fits)
            hctx ac{nullptr, c.rule, c.n, c.odd, c.m};
            ac.cache = cache, ac.lcm = c.lcm, ac.shared = c.shared;
            uint64_t chain = 0;
            const bool balance = c.e && p.balance && measured;
            if (balance && i + 1 < j0) {   // the chain merge's frame (after the regions' work): the fit's check
                hctx cc{nullptr, c.rule, c.n, c.odd, c.m};
                cc.cache = cache, cc.lcm = c.lcm, cc.shared = c.shared;
                hval Bx = out_at(nullptr, lv.r[0]);
                value tx[4] = {};
                value ux{};
                if (c.lcm) merge_chain_lcm(cc, a, b, Bx, tx, tr, p.keep[i], ux, ubr);
                else merge_chain(cc, a, b, Bx, tx, tr, p.keep[i], ux, ubr, need_c);
                chain = cc.peak;
                c.stack = sbn4::algo::max(c.stack, cc.stack);
            }
            fork_plan_of(P, ac, a, b, p.leaf, balance ? speed : nullptr, &lv, c.up);
            if (balance && fork_block_bytes(P, chain) > c.e->stack.room()) fork_plan_of(P, ac, a, b, p.leaf, nullptr, &lv, c.up);
            c.stack = sbn4::algo::max(c.stack, P.stack);
            limb *r0 = c.take(P.region[0]);
            const auto k1 = c.save();
            limb *r1 = c.take(P.region[1]);
            uint8_t *w = reinterpret_cast<uint8_t *>(c.take((P.work + 7) / 8));
            if (c.e) {
                for (unsigned x = 0; x < P.count; ++x) seconds[x] = 0;
                const fork_exec X{&P, &c, p.leaf, {r0, r1}, w, seconds, outs};
                fork_node_run(X, 0, c.e->team);
                // the parts' speeds (cost per second and rank), averaged with the blocks' before
                for (unsigned x = 0; x < P.count; ++x) {
                    const fork_node &N = P.node[x];
                    if (N.child[0] >= 0 || !(seconds[x] > 0)) continue;
                    const double v = fork_cost(c.n, N.x, N.y) / seconds[x] / double(N.width);
                    for (unsigned r = N.base; r < N.base + N.width; ++r) speed[r] = measured ? 0.5 * speed[r] + 0.5 * v : v;
                }
                measured = measured || P.count > 1;
            }
            c.restore(k1);
            B = c.e ? outs[0] : out_at(r0, lv.r[0]);   // the root's output: the block's values, at region 0's start
        }
        if (i + 1 == j0) {   // the last block: its values, truncated
            for (unsigned x = 0; x < nt; ++x) {
                value &src = B.v[x == 0 ? D : x == 1 ? T : x == 2 ? E : c.lcm ? M : C];
                keep_top(src, p.keep[i]);
                if (c.e) std::memcpy(tails[x].p, src.p, src.n * 8), tails[x].n = src.n, tails[x].e2 = src.e2;
            }
        } else if (c.lcm) {
            merge_chain_lcm(c, a, b, B, tails, tr, p.keep[i], ub, ubr);
        } else {
            merge_chain(c, a, b, B, tails, tr, p.keep[i], ub, ubr, need_c);
        }
        c.up = nullptr;
        c.restore(k);
    }
}
