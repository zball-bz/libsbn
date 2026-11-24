// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). The merges and the exact tree of a
// block. Before it: series/harmonic_leaf.inc; after it: series/harmonic_fork.inc.

// ---- merges ----

// out = L o R exact (gamma.md 2.2), [a, mid) o [mid, b); out's rooms; the temporaries in the frame, each released
// after its last use (gamma.md 13.4: D; S and X, then T and E_L X; CD, then C and U_L's terms of E)
// u: U_L's odd part odd^(2 (mid - a)) in a room of ur limbs (n's odd part above 1)
void merge_exact(hctx &c, uint64_t a, uint64_t mid, hval &L, hval &R, hval &out, value &u, uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a;
    const uint64_t ush = 2 * uint64_t(c.m) * lenL;   // U_L's power of two
    const uint64_t rd = R.room[D], ld = L.room[D];
    // X = D_R^3 and S = D_R^2 (S taken last: released after T)
    value X = make(c, 3 * rd);
    const auto ks = c.save();
    value S = make(c, 2 * rd);
    product(c, S, 2 * rd, R.v[D], rd, R.v[D], rd);
    // X = D_R S and T = T_L S (a pair on S's spectrum where it runs) + U_L T_R
    if (!shared_pair(c, X, 3 * rd, R.v[D], rd, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd)) {
        product(c, X, 3 * rd, S, 2 * rd, R.v[D], rd);
        product(c, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd);
    }
    if (c.odd > 1) {
        const uint64_t yr = R.room[T] + ur;
        value y = make(c, yr);
        product(c, y, yr, R.v[T], R.room[T], u, ur);
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    } else {
        value y = R.v[T];   // T_R itself at U_L's exponent
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    }
    c.restore(ks);
    // E = E_L X + ...
    product(c, out.v[E], out.room[E], L.v[E], L.room[E], X, 3 * rd);
    c.restore(k);
    // D = D_L D_R and CD = C_L D_R (a pair on D_R's spectrum where it runs); C = CD + D_L C_R
    const uint64_t cdr = L.room[C] + rd;
    value CD = make(c, cdr);
    if (!shared_pair(c, out.v[D], out.room[D], L.v[D], ld, CD, cdr, L.v[C], L.room[C], R.v[D], rd)) {
        product(c, out.v[D], out.room[D], L.v[D], ld, R.v[D], rd);
        product(c, CD, cdr, L.v[C], L.room[C], R.v[D], rd);
    }
    if (c.e) std::memcpy(out.v[C].p, CD.p, CD.n * 8), out.v[C].n = CD.n, out.v[C].e2 = CD.e2;
    {
        const auto ky = c.save();
        const uint64_t yr = ld + R.room[C];
        value y = make(c, yr);
        product(c, y, yr, L.v[D], ld, R.v[C], R.room[C]);
        add_at(c, out.v[C], y);
        c.restore(ky);
    }
    // E += U_L (CD T_R + D_L E_R): with U_L's odd part their sum times u, else each at U_L's exponent
    if (c.odd > 1) {
        const uint64_t yr = sbn4::algo::max(cdr + R.room[T], ld + R.room[E]) + 1;
        value y = make(c, yr), z = make(c, ld + R.room[E]);
        product(c, y, yr, CD, cdr, R.v[T], R.room[T]);
        product(c, z, ld + R.room[E], L.v[D], ld, R.v[E], R.room[E]);
        add_at(c, y, z);
        value w = make(c, yr + ur);
        product(c, w, yr + ur, y, yr, u, ur);
        w.e2 += int64_t(ush);
        add_at(c, out.v[E], w);
    } else {
        {
            const auto ky = c.save();
            const uint64_t yr = cdr + R.room[T];
            value y = make(c, yr);
            product(c, y, yr, CD, cdr, R.v[T], R.room[T]);
            y.e2 += int64_t(ush);
            add_at(c, out.v[E], y);
            c.restore(ky);
        }
        const uint64_t zr = ld + R.room[E];
        value z = make(c, zr);
        product(c, z, zr, L.v[D], ld, R.v[E], R.room[E]);
        z.e2 += int64_t(ush);
        add_at(c, out.v[E], z);
    }
    c.restore(k);
}

// v /= g in place (room vr; v dead as itself after: a child's M): nothing where g = 1; to 32 limbs the cancellation's
// kernels (series/cancel.hpp: a 64-bit schoolbook in registers to 8 limbs, IFMA's to 32); longer g by blocks into a
// copy (div_exact). gr: g's room (the account's length).
void div_in_place(hctx &c, value &v, uint64_t vr, const limb *g, uint64_t gn, uint64_t gr) noexcept {
    if (!c.e) {   // the account: the block path's frame at g's room (the run's g at most that)
        if (gr > core::bdiv_u52_bn) {
            const auto k = c.save();
            value q = make(c, vr);
            div_exact(c, q, vr, v, vr, g, gr);
            c.restore(k);
        }
        return;
    }
    if ((gn == 1 && g[0] == 1) || !v.n) return;
    if (gn <= core::bdiv_u52_bn) {
        v.n = cancel_div(v.p, v.n, g, gn);
        trim(v);
        return;
    }
    const auto k = c.save();
    value q = make(c, vr);
    div_exact(c, q, vr, v, vr, g, gn);
    std::memcpy(v.p, q.p, q.n * 8), v.n = q.n;
    c.restore(k);
}

// out = L o R exact with the lcm (gamma.md 13.4 item 5): g from the halves' lcm exponents, A_R = M_R / g, A_L = M_L / g,
//   D = D_L D_R   T = T_L D_R^2 + U_L T_R   M = M_L A_R   C = C_L A_R + C_R A_L
//   E = E_L D_R^2 A_R + U_L (C_L A_R T_R + A_L E_R)
// (M = M_L M_R / g, and M / M_L = A_R, M / M_R = A_L carry each half's normalization over); the temporaries released after
// their last use as merge_exact's
void merge_lcm(hctx &c, uint64_t a, uint64_t mid, uint64_t b, hval &L, hval &R, hval &out, value &u, uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a;
    const uint64_t ush = 2 * uint64_t(c.m) * lenL;   // U_L's power of two
    const uint64_t rd = R.room[D], ld = L.room[D], rm = R.room[M], lm = L.room[M];
    // g, then A_R = M_R / g in M_R's room (M_R's last use); A_L = M_L / g in M_L's after M = M_L A_R
    const uint64_t gr = limbs_of(gbits_hi(b - a, b, c.lcm));
    limb *gp = c.take(gr);
    const uint64_t gn = lcm_g(c, gp, gr, a, mid, b);
    value &AR = R.v[M], &AL = L.v[M];
    div_in_place(c, AR, rm, gp, gn, gr);
    const auto ka = c.save();
    // D = D_L D_R
    product(c, out.v[D], out.room[D], L.v[D], ld, R.v[D], rd);
    // X = D_R^2 A_R and S = D_R^2 (S taken last: released after T)
    const uint64_t xr = 2 * rd + rm;
    value X = make(c, xr);
    const auto ks = c.save();
    value S = make(c, 2 * rd);
    product(c, S, 2 * rd, R.v[D], rd, R.v[D], rd);
    if (!shared_pair(c, X, xr, AR, rm, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd)) {
        product(c, X, xr, S, 2 * rd, AR, rm);
        // T = T_L S + U_L T_R
        product(c, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd);
    }
    if (c.odd > 1) {
        const uint64_t yr = R.room[T] + ur;
        value y = make(c, yr);
        product(c, y, yr, R.v[T], R.room[T], u, ur);
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    } else {
        value y = R.v[T];
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    }
    c.restore(ks);
    // E = E_L X + ...
    product(c, out.v[E], out.room[E], L.v[E], L.room[E], X, xr);
    c.restore(ka);
    // M = M_L A_R and CA = C_L A_R (a pair on A_R's spectrum where it runs), then A_L; C = CA + C_R A_L
    const uint64_t car = L.room[C] + rm;
    value CA = make(c, car);
    if (!shared_pair(c, out.v[M], out.room[M], L.v[M], lm, CA, car, L.v[C], L.room[C], AR, rm)) {
        product(c, out.v[M], out.room[M], L.v[M], lm, AR, rm);
        product(c, CA, car, L.v[C], L.room[C], AR, rm);
    }
    div_in_place(c, AL, lm, gp, gn, gr);
    if (c.e) std::memcpy(out.v[C].p, CA.p, CA.n * 8), out.v[C].n = CA.n, out.v[C].e2 = CA.e2;
    {
        const auto ky = c.save();
        const uint64_t yr = lm + R.room[C];
        value y = make(c, yr);
        product(c, y, yr, AL, lm, R.v[C], R.room[C]);
        add_at(c, out.v[C], y);
        c.restore(ky);
    }
    // E += U_L (CA T_R + A_L E_R): with U_L's odd part their sum times u, else each at U_L's exponent
    if (c.odd > 1) {
        const uint64_t yr = sbn4::algo::max(car + R.room[T], lm + R.room[E]) + 1;
        value y = make(c, yr), z = make(c, lm + R.room[E]);
        product(c, y, yr, CA, car, R.v[T], R.room[T]);
        product(c, z, lm + R.room[E], AL, lm, R.v[E], R.room[E]);
        add_at(c, y, z);
        value w = make(c, yr + ur);
        product(c, w, yr + ur, y, yr, u, ur);
        w.e2 += int64_t(ush);
        add_at(c, out.v[E], w);
    } else {
        {
            const auto ky = c.save();
            const uint64_t yr = car + R.room[T];
            value y = make(c, yr);
            product(c, y, yr, CA, car, R.v[T], R.room[T]);
            y.e2 += int64_t(ush);
            add_at(c, out.v[E], y);
            c.restore(ky);
        }
        const uint64_t zr = lm + R.room[E];
        value z = make(c, zr);
        product(c, z, zr, AL, lm, R.v[E], R.room[E]);
        z.e2 += int64_t(ush);
        add_at(c, out.v[E], z);
    }
    c.restore(k);
}
// the merge of the context's normalization
void merge_node(hctx &c, uint64_t a, uint64_t mid, uint64_t b, hval &L, hval &R, hval &out, value &u, uint64_t ur) noexcept {
    if (c.lcm) merge_lcm(c, a, mid, b, L, R, out, u, ur);
    else merge_exact(c, a, mid, L, R, out, u, ur);
}

// ---- the exact tree of a block ----

struct level_rooms {
    rooms5 r[max_depth];
    unsigned depth;   // levels below the root to the leaf batches
};
// the rooms per level of [a, b)'s tree (midpoint cuts): the rightmost node of each level (the largest)
level_rooms block_levels(const hctx &c, uint64_t a, uint64_t b, unsigned leaf) noexcept {
    level_rooms L{};
    uint64_t x = a, y = b;
    unsigned d = 0;
    for (;;) {
        L.r[d] = rooms_of(c.n, x, y, c.lcm);
        if (y - x <= leaf || d + 1 == max_depth) break;
        x = (x + y) / 2, ++d;
    }
    L.depth = d;
    return L;
}

void tree(hctx &c, uint64_t a, uint64_t b, unsigned leaf, const level_rooms &lv, unsigned d, hval &out) noexcept {
    if (b - a <= leaf || d == lv.depth) {
        leaf_batch(c, a, b, out);
        return;
    }
    const uint64_t mid = (a + b) / 2;
    const auto k = c.save();
    hval L = make4(c, lv.r[d + 1]), R = make4(c, lv.r[d + 1]);
    if (c.e) tree(c, a, mid, leaf, lv, d + 1, L);
    tree(c, mid, b, leaf, lv, d + 1, R);   // (the account: the right child, the larger)
    value none{};
    uint64_t ur = 0;
    value &u = c.odd > 1 ? upow_of(c, d, mid - a, ur) : none;
    merge_node(c, a, mid, b, L, R, out, u, ur);
    c.restore(k);
}
