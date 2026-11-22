// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp,
// docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own:
// it uses what the file and the parts before it define). atan's angle read from V / U, the vector rotated back by each
// chunk (sections 14, 15), on one rank and on a team. Before it: plan/ftrig_ring.inc; after it: plan/ftrig_burst.inc.

// ---- atan (sections 14, 15): out (Wd + 2 limbs, two's complement, the units at Wd) = atan2(Y, X), 0 <= Y <= X (not both
// zero), the angle below B^-D0 (D0 >= 0). U + i V = X + i Y; the estimate's top 64 bits at depth D0 rotated back first
// (exp's split of a limb), then readings at depths D0 + 1, 2 (D0 + 1), ...: q = V / U, u = round(|q| B^(D + L)), the
// vector rotated by exp(-+ i u B^-(D + L)) (its scale cancels in V / U), the angle summed exactly in A; t = V / U at the
// end, atan t by the alternating odd series ----
status read_angle(run_ctx &r, const sval &U, const sval &V, int64_t D, int64_t L, limb *ub, int64_t &un) noexcept {
    ctx &c = r.c;
    const int64_t F = D + L + 2, mq = F + 3;
    un = 0;
    if (!V.v.n) return ok_status();
    const int64_t nu = sbn4::algo::min(U.v.n, mq), nv = sbn4::algo::min(V.v.n, mq);
    const val A{V.v.p + (V.v.n - nv), nv, V.v.e + V.v.n - nv};
    val Bc{c.b.lx, nu, U.v.e + U.v.n - nu};
    std::memcpy(Bc.p, U.v.p + (U.v.n - nu), size_t(nu) * 8);
    fxr rq;
    const status st = divide(c, rq, A, Bc, (A.e + A.n) - (Bc.e + Bc.n) + 1 + F + 1, c.g.Wd + 4);
    if (!st.ok()) return st;
    // d (F + 1 limbs) = floor(|q| B^F) + B^2 / 2 (rounding at B^-(D + L)); u = its limbs 2 .. L + 1
    limb *d = c.b.lt;
    const int64_t nq = fp::len(rq.ns), g0 = rq.e - nq;
    for (int64_t i = 0; i <= F; ++i) {
        const int64_t j = (i - F) - g0;
        d[i] = j >= 0 && j < nq ? c.b.div[j] : 0;
    }
    const limb half = limb(1) << 63;
    fix_add(d, F + 1, 1, &half, 1, false);
    for (int64_t i = 0; i < L; ++i) ub[i] = d[i + 2];
    un = L;
    while (un && !ub[un - 1]) --un;
    return ok_status();
}
// the vector's rotation by exp(-+ i u 2^-sb) (back: the angle decreases) through a chunk
void rotate_by(run_ctx &r, sval &U, sval &V, const val &u, int64_t sb, uint64_t N, bool back) noexcept {
    sval C{}, S{};
    val Dd{};
    TPROF(1, cchunk(r, u, sb, N, C, S, Dd));
    TPROF(2, cmul(r, U, V, C, S, back));
}
// the top chunk: w 2^-64 B^-D (w a word, exp's split of a limb) rotated out (neg: the angle below zero, rotated in),
// A (Wd + 2 limbs) +-= w at depth D
void atan_top(run_ctx &r, sval &U, sval &V, limb *A, int64_t Wd, int64_t D, limb w, bool neg) noexcept {
    top_pieces(w, 0, D, TSPLIT, nsplit(TSPLIT), [&](limb u, int64_t sb, int64_t db, bool) {
        rotate_by(r, U, V, val{&u, 1, 0}, sb, terms_bits(db, Wd), !neg);
    });
    fix_add(A, Wd + 2, Wd - D - 1, &w, 1, neg);
}
// the rest of the angle below B^-D0 (|theta_rest| < 3/4 B^-D0): readings from D0 to astop, then t = V / U and atan t;
// out (Wd + 2 limbs, two's complement, the units at Wd) = A + atan t
status atan_rest(run_ctx &r, sval &U, sval &V, limb *A, int64_t Wd, int64_t D0, limb *out) noexcept {
    ctx &c = r.c;
    const int64_t na = Wd + 2;
    for (int64_t i = 0; i < na; ++i) out[i] = 0;
    const int64_t Dend = astop(Wd);
    int64_t D = D0;
    int jc = 0;
    const status rst = readings(
        D, jc, INT_MAX, Dend, Wd, [&](int64_t, int64_t) { return r.x.v; },
        [&](int64_t Dr, int64_t L, limb *ub, int64_t &un, bool &neg) {
            neg = V.neg;
            status st;
            TPROF(6, st = read_angle(r, U, V, Dr, L, ub, un));
            return st;
        },
        [&](const val &u, int64_t Dr, int64_t L, bool neg) {
            rotate_by(r, U, V, u, 64 * (Dr + L), terms_for(Dr, Wd), !neg);
            fix_add(A, na, Wd - Dr - L, u.p, u.n, neg);
        });
    if (!rst.ok()) return rst;
    // t = V / U on grid -Wd, atan t = t H
    if (V.v.n) {
        fxr rt;
        const int64_t kq = (V.v.e + V.v.n) - (U.v.e + U.v.n) + 1 + Wd;
        val Uc{c.b.lx, U.v.n, U.v.e};
        std::memcpy(Uc.p, U.v.p, size_t(U.v.n) * 8);
        status st;
        TPROF(5, st = divide(c, rt, V.v, Uc, kq, c.g.Wd + 4));
        if (!st.ok()) return st;
        const int64_t nt = fp::len(rt.ns);
        limb *t = r.x.sh, *u = r.x.s, *H = r.x.q, *p = r.x.t0;
        for (int64_t i = 0; i <= Wd; ++i) t[i] = 0;
        const int64_t g0 = rt.e - nt;
        for (int64_t i = 0; i < nt; ++i) {
            const int64_t j = g0 + i + Wd;
            if (j >= 0 && j < Wd) t[j] = c.b.div[i];
        }
        int64_t lz = 0, i = Wd - 1;
        while (i >= 0 && !t[i]) --i, lz += 64;
        if (i >= 0) {
            lz += __builtin_clzll(t[i]);
            hmul(c, u, t, t, Wd);
            const int64_t Ru = 2 * lz;
            const int N = atan_terms(Wd, Ru), m = blocks_even(N, (c.g.ws - 8) / (Wd + 3) - 4);
            TPROF(3, xp::series_odd<true>(u, Wd, int(Ru > 0x7fffffff ? 0x7fffffff : Ru), N, m, H, c.b.ws,
                                 [&](limb *rr, const limb *a, const limb *b, int64_t nn) { hmul(c, rr, a, b, nn); }));
            hmul(c, p, t, H, Wd);
            p[Wd] = 0;
            if (H[Wd]) (void)core::add_n(p, p, t, size_t(Wd));
            fix_add(out, na, 0, p, Wd + 1, V.neg);
        }
    }
    fix_add(out, na, 0, A, na, false);
    return ok_status();
}
// U, V: the operands' top cut limbs
void load_uv(run_ctx &r, sval &U, sval &V, const fx &Y, const fx &X) noexcept {
    auto load = [&](sval &T, const fx &f) {
        const int64_t nf = fp::len(f.ns), nn = sbn4::algo::min(nf, r.c.cut);
        std::memcpy(T.v.p, f.d + (nf - nn), size_t(nn) * 8);
        T.v.n = nn, T.v.e = f.e - nn, T.neg = false;
    };
    load(U, X), load(V, Y);
}
// atan on a team (section 24): the readings from a low-precision copy, the full-precision factors at once in parts
status atan_team(run_ctx &r, sval &U, sval &V, limb *A, int64_t Wd, int64_t Dt, limb wt, limb nf, bool tneg, int64_t D0,
                 limb *out) noexcept;
bool on_team(const run_ctx &r) noexcept { return r.c.e->team.t && r.c.e->team.width >= 2; }
status atan_core(run_ctx &r, const fx &Y, const fx &X, int64_t Wd, int64_t D0, limb *out) noexcept {
    const int64_t na = Wd + 2;
    for (int64_t i = 0; i < na; ++i) out[i] = 0;
    if (!fp::len(Y.ns)) return ok_status();
    sval U{val{r.x.Ur, 0, 0}, false}, V{val{r.x.Ui, 0, 0}, false};
    load_uv(r, U, V, Y, X);
    limb *A = r.x.A;
    for (int64_t i = 0; i < na; ++i) A[i] = 0;
    // the estimate within 4 B^-(D0 + WT) (the S kernel's atan2), its limb at depth D0 rounded at 2^-64 B^-D0
    const fxr re = sbn4_fp_atan2(r.x.E, &Y, &X, -64 * (D0 + WT) + 2);
    const fx E{r.x.E, re.e, re.ns};
    auto at = [&](int64_t p) -> limb {
        const int64_t n = fp::len(E.ns), i = p - (E.e - n);
        return i >= 0 && i < n ? E.d[i] : 0;
    };
    const u128 v = ((u128(at(-D0)) << 64) | at(-D0 - 1)) + (at(-D0 - 2) >> 63);
    SBN4_CHECKED_INVARIANT(!(v >> 64), "fp trig: atan's estimate below B^-D0");
    if (on_team(r)) return atan_team(r, U, V, A, Wd, D0, limb(v), 0, false, D0 + 1, out);
    atan_top(r, U, V, A, Wd, D0, limb(v), false);
    return atan_rest(r, U, V, A, Wd, D0 + 1, out);
}

// out (Wd + 2 limbs, units at Wd) = atan2(Y, X) in [0, pi] for Y >= 0 (not both zero) without pi / 2 (section 22): the
// estimate's units and top word rotated out together (the units folded into the first piece as exp's integer part: the
// angle below 4, terms_bits(-bitw(nf))), then the readings from depth 1
#ifndef TRIG_WIDE
#define TRIG_WIDE 1
#endif
status atan_wide(run_ctx &r, const fx &Y, const fx &X, int64_t Wd, limb *out) noexcept {
    const int64_t na = Wd + 2;
    for (int64_t i = 0; i < na; ++i) out[i] = 0;
    sval U{val{r.x.Ur, 0, 0}, false}, V{val{r.x.Ui, 0, 0}, false};
    load_uv(r, U, V, Y, X);
    U.neg = U.v.n && (X.ns & fp::sign_bit);
    limb *A = r.x.A;
    for (int64_t i = 0; i < na; ++i) A[i] = 0;
    const fxr re = sbn4_fp_atan2(r.x.E, &Y, &X, -64 * WT + 2);
    const fx E{r.x.E, re.e, re.ns};
    auto at = [&](int64_t p) -> limb {
        const int64_t n = fp::len(E.ns), i = p - (E.e - n);
        return i >= 0 && i < n ? E.d[i] : 0;
    };
    const u128 v = ((u128(at(0)) << 64) | at(-1)) + (at(-2) >> 63);
    const limb nf = limb(v >> 64), w = limb(v);
    SBN4_CHECKED_INVARIANT(nf <= 3, "fp trig: an angle below 4");
    if (on_team(r)) return atan_team(r, U, V, A, Wd, 0, w, nf, false, 1, out);
    if (!nf) {
        atan_top(r, U, V, A, Wd, 0, w, false);
    } else {   // nf + w's top 32 bits at 2^-32 (x < nf + 1), w's low 32 bits at 2^-64
        top_pieces(w, nf, 0, WIDE_SPLIT, nsplit(WIDE_SPLIT), [&](limb u, int64_t sb, int64_t db, bool) {
            rotate_by(r, U, V, val{&u, 1, 0}, sb, terms_bits(db, Wd), true);
        });
        A[Wd] = nf;
        fix_add(A, na, Wd - 1, &w, 1, false);
    }
    return atan_rest(r, U, V, A, Wd, 1, out);
}

// pi / 2 at WR fraction limbs into P2 (WR + 1 limbs, the units on top): 2 floor(pi / 4 B^WR) from the table within it,
// else 2 atan(1) on atan_core at WR limbs (the run's buffers sized for WR; within 4 + 2 atan_core's units)
status half_pi(run_ctx &r, int64_t WR, limb *P2) noexcept {
    if (WR > tb::pi_limbs && r.bs && WR + 1 <= r.bs->v.head->L) {   // the basis's theta_0 = pi / 2 (within 2 units of B^-L)
        const int64_t L = r.bs->v.head->L;
        std::memcpy(P2, r.bs->v.logs + (L - WR), size_t(WR + 1) * 8);
        return ok_status();
    }
    if (WR <= tb::pi_limbs) {
        const limb *p4 = tb::pi4 + (tb::pi_limbs - WR);
        limb hb = 0;
        for (int64_t i = 0; i < WR; ++i) {
            P2[i] = (p4[i] << 1) | hb;
            hb = p4[i] >> 63;
        }
        P2[WR] = hb;
        return ok_status();
    }
    static const limb one = 1;
    const fx f1{&one, 1, 1};
    limb *o = r.x.acc;
    const int64_t save = r.c.cut;
    r.c.cut = WR + 3;
    const status st = atan_core(r, f1, f1, WR, 0, o);
    r.c.cut = save;
    if (!st.ok()) return st;
    limb hb = 0;
    for (int64_t i = 0; i <= WR; ++i) {
        P2[i] = (o[i] << 1) | hb;
        hb = o[i] >> 63;
    }
    return ok_status();
}
