// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp,
// docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own:
// it uses what the file and the parts before it define). The reduction mod pi / 2 (section 12), the chunks on a team
// (section 24), exp(i t) by the bit-burst (section 11) and the result on grid L2. Before it: plan/ftrig_atan.inc; after
// it: plan/ftrig_sct.inc.

// ---- the reduction mod pi / 2 (section 12): |x| = q pi / 2 + t, t in [0, pi / 2), on Wd fraction limbs into v (Wd + 1
// limbs, the units on top), a = q mod 4. q = 0 without pi where |x| < 3/2; else pi / 2 at WR = Wd + m + 2 (m = x.e), q
// from 2 / pi's top m + 2 limbs (at most 3 low), X -= q pi / 2, corrections (the S kernel's reduce_pi2 without the fold:
// the burst takes t up to 2) ----
bool below_three_halves(const fx &x) noexcept {
    const int64_t n = fp::len(x.ns);
    if (x.e <= 0) return true;
    if (x.e > 1 || x.d[n - 1] != 1) return false;
    return n < 2 || x.d[n - 2] < (limb(1) << 63);
}
status reduce(run_ctx &r, const fx &x, int64_t Wd, limb *v, int &a) noexcept {
    ctx &c = r.c;
    const int64_t n = fp::len(x.ns);
    a = 0;
    for (int64_t j = 0; j <= Wd; ++j) v[j] = 0;
    if (below_three_halves(x)) {
        for (int64_t i = 0; i < n; ++i) {
            const int64_t j = x.e - n + i + Wd;
            if (j >= 0 && j <= Wd) v[j] = x.d[i];
        }
        return ok_status();
    }
    const int64_t m = x.e, WR = Wd + m + 2;
    limb *X = r.x.X, *P2 = r.x.PI;
    const status st = half_pi(r, WR, P2);
    if (!st.ok()) return st;
    for (int64_t i = 0; i < WR + m + 2; ++i) X[i] = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t j = x.e - n + i + WR;
        if (j >= 0 && j < WR + m) X[j] = x.d[i];
    }
    const int64_t nt = m + 2;
    limb *pr = P2 + (WR + 1);   // (PI's room past pi / 2: 2 nt limbs)
    core::mul_basecase(pr, X + (WR + m - nt), size_t(nt), tb::twopi + (tb::pi_limbs - nt), size_t(nt));
    const limb *q = pr + (2 * nt - m);
    limb *qp = c.b.prod;
    mulx(c, qp, q, m, P2, WR + 1);
    const limb br = core::sub_n(X, X, qp, size_t(WR + 1 + m));
    X[WR + m + 1] -= br;
    limb qlow = q[0];
    SBN4_CHECKED_INVARIANT(!(X[WR + m + 1] >> 63), "fp trig: the quotient's estimate not above q");
    for (int it = 0; it < 8; ++it) {
        bool ge = false;
        for (int64_t i = WR + m + 1; i > WR; --i)
            if (X[i]) ge = true;
        if (!ge) {
            int cmp = 0;
            for (int64_t i = WR; !cmp && i >= 0; --i)
                if (X[i] != P2[i]) cmp = X[i] < P2[i] ? -1 : 1;
            ge = cmp >= 0;
        }
        if (!ge) break;
        if (core::sub_n(X, X, P2, size_t(WR + 1))) core::sub_1(X + WR + 1, size_t(m + 1), 1);
        ++qlow;
    }
    a = int(qlow & 3);
    std::memcpy(v, X + (WR - Wd), size_t(Wd + 1) * 8);
    return ok_status();
}

// ---- the chunks on a team (section 24): fexp_parts_chunks.hpp's parts (chunks_part; run_chunks: fexp_parts.hpp)
// over the rotation ring ----
#ifndef TRIG_TEAM_SPLIT
#define TRIG_TEAM_SPLIT 16, 16, 32   // (the top limb's pieces on a team: exp's choice)
#endif
constexpr int TRIG_TSPLIT[] = {TRIG_TEAM_SPLIT};
// the run's frame for its chunks on w ranks (fexp_parts.hpp's chunks_bytes; the run's own buffers and slot: its own quote)
uint64_t tchunks_bytes(const tgeo &t, const tuning &tu, unsigned w) noexcept {
    return chunks_frame<rot_ring>(t.g, tu, w, team_stop(tstop(t.g.Wd), t.g.Wd, w, TRIG_TEAM_STOP), TRIG_TSPLIT,
                                  nsplit(TRIG_TSPLIT), 1, 0);
}
// (Ur + i Ui) / Dn *= the chunks' factors: one after the other on one rank, in parts on a team (eit's: by the quote's
// plan, tchunks_bytes' bound family; atan's: within the frame's room)
void run_tchunks(run_ctx &r, cspec *cs, int n, sval &Ur, sval &Ui, val &Dn, bool quoted = false) noexcept {
    tparts_out o{Ur, Ui, Dn};
    cspec bf[CHUNK_SPECS];
    const int64_t Wd = r.c.g.Wd;
    const int nbf = quoted && r.c.e->team.t && r.c.e->team.width >= 2
                        ? bound_specs(Wd, team_stop(tstop(Wd), Wd, *r.c.e, TRIG_TEAM_STOP), TRIG_TSPLIT, nsplit(TRIG_TSPLIT), 1, 0, bf)
                        : 0;
    run_chunks<rot_ring>(r, cs, n, o, nbf ? bf : nullptr, nbf);
    Ur = o.Ur, Ui = o.Ui, Dn = o.Dn;
}

// atan on a team (section 24): the top word w 2^-64 B^-Dt (Dt >= 0; with units nf for Dt = 0: atan_wide's) and the
// readings from D0 to astop taken from a copy of (U, V) at P = 2 max(astop, D0) + 8 limbs (rotated by each chunk at P:
// the readings need D + L + 5 <= P limbs, and they are speed only, section 14), their full-precision factors then at
// once in parts and (U + i V) multiplied by their product; A takes the angles exactly; then atan_rest from astop (no
// readings left: t = V / U and the series)
status atan_team(run_ctx &r, sval &U, sval &V, limb *A, int64_t Wd, int64_t Dt, limb wt, limb nf, bool tneg, int64_t D0,
                 limb *out) noexcept {
    ctx &c = r.c;
    // (P: the copies' limbs below their tops, cut P + 3 <= Wd + 3 = the run's cut: room in s and sh)
    const int64_t na = Wd + 2, Dend = team_stop(astop(Wd), Wd, *c.e, ATAN_TEAM_STOP), P = sbn4::algo::min<int64_t>(Wd, 2 * sbn4::algo::max(Dend, D0) + 8),
                  saved = c.cut;
    cspec cs[CHUNK_SPECS];
    int n = 0;
    // the low copy (the series' s, sh: free until atan_rest's series)
    sval UL{val{r.x.s, 0, 0}, U.neg}, VL{val{r.x.sh, 0, 0}, V.neg};
    auto low = [&](sval &L, const sval &F) {
        const int64_t m = sbn4::algo::min<int64_t>(F.v.n, P + 3);
        std::memcpy(L.v.p, F.v.p + (F.v.n - m), size_t(m) * 8);
        L.v.n = m, L.v.e = F.v.e + (F.v.n - m), L.neg = F.neg && m;
    };
    low(UL, U), low(VL, V);
    auto spin = [&](const val &u, int64_t sb, uint64_t N, uint64_t Nl, bool back) {   // a chunk: spec + low rotation
        cs[n] = cspec{u.n == 1 && u.p != nullptr ? u.p[0] : 0, u, sb, N, 0, chunk_cost(N, sb, c.g.cap), back};
        if (u.n == 1) cs[n].u = val{nullptr, 1, 0};
        ++n;
        c.cut = P + 3;
        rotate_by(r, UL, VL, u, sb, Nl, back);
        c.cut = saved;
        SBN4_CHECKED_INVARIANT(UL.v.n <= Wd + 4 && VL.v.n <= Wd + 4, "fp trig: atan's copies within s and sh");
    };
    if (Dt >= 0) {   // the top word's pieces (atan_top's, atan_wide's with units)
        if (nf) {
            top_pieces(wt, nf, 0, WIDE_SPLIT, nsplit(WIDE_SPLIT), [&](limb u, int64_t sb, int64_t db, bool) {
                spin(val{&u, 1, 0}, sb, terms_bits(db, Wd), terms_bits(db, P), !tneg);
            });
            A[Wd] = nf;
            fix_add(A, na, Wd - 1, &wt, 1, false);
        } else {
            top_pieces(wt, 0, Dt, TRIG_TSPLIT, nsplit(TRIG_TSPLIT), [&](limb u, int64_t sb, int64_t db, bool) {   // (the
                spin(val{&u, 1, 0}, sb, terms_bits(db, Wd), terms_bits(db, P), !tneg);                          // team's split)
            });
            fix_add(A, na, Wd - Dt - 1, &wt, 1, tneg);
        }
    }
    limb *us = r.x.v;   // (the readings' u, each kept for its spec)
    int64_t uo = 0, D = D0;
    int jc = 0;
    const status rst = readings(
        D, jc, INT_MAX, Dend, Wd, [&](int64_t, int64_t) { return us + uo; },
        [&](int64_t Dr, int64_t L, limb *ub, int64_t &un, bool &neg) {
            neg = VL.neg;
            return read_angle(r, UL, VL, Dr, L, ub, un);
        },
        [&](const val &u, int64_t Dr, int64_t L, bool neg) {
            spin(u, 64 * (Dr + L), terms_for(Dr, Wd), terms_for(Dr, P), !neg);
            fix_add(A, na, Wd - Dr - L, u.p, u.n, neg);
            uo += u.n;
        });
    if (!rst.ok()) return rst;
    for (int i = 0; i < n; ++i)
        if (!cs[i].u.p) cs[i].u = val{&cs[i].w, 1, 0};
    val Dn{r.x.Dn, 0, 0};   // (the factors' scale: it cancels in V / U)
    Dn.p[0] = 1, Dn.n = 1;
    run_tchunks(r, cs, n, U, V, Dn);
    return atan_rest(r, U, V, A, Wd, sbn4::algo::max(D0, Dend), out);
}

// ---- exp(i t), t in [0, 2) on Wd fraction limbs (v: Wd + 1 limbs, the units on top; consumed): the bit-burst (section 11)
// from the top (the units folded into exp's split of the top limb), chunks doubling below, to B^-Dend; the rest r by
// sin r and 1 - cos r (section 13). exp(i (t - r)) = (Ur + i Ui) / Dn; sr, cr: sin r, cos r (Wd + 1 limbs). With init the
// chunks multiply the start (Ur + i Ui) / Dn; back: exp(-i (t - r)) (section 18) ----
void eit(run_ctx &r, limb *v, int64_t Wd, sval &Ur, sval &Ui, val &Dn, limb *sr, limb *cr, bool init = false,
         bool back = false) noexcept {
    ctx &c = r.c;
    if (!init) {   // (init: Ur, Ui, Dn hold a start the chunks multiply; back: exp(-i t)'s chunks, sin r for -sin r)
        Ur.v.p[0] = 1, Ur.v.n = 1, Ur.v.e = 0, Ur.neg = false;
        Ui.v.n = 0, Ui.v.e = 0, Ui.neg = false;
        Dn.p[0] = 1, Dn.n = 1, Dn.e = 0;
    }
    const int64_t Dend = team_stop(tstop(Wd), Wd, *c.e, TRIG_TEAM_STOP);
    cspec cs[CHUNK_SPECS];   // (the chunks first, then run: one after the other, or in parts of the team, section 24)
    int n = 0;
    int64_t z0 = Wd;         // (v's limbs from z0 up are consumed: zeroed after the run; t < 2: the units 1 folded)
    const bool team = c.e->team.t && c.e->team.width >= 2;
    (void)burst_specs(v, Wd, v[Wd], 0, 64, Dend, team ? TRIG_TSPLIT : TSPLIT, team ? nsplit(TRIG_TSPLIT) : nsplit(TSPLIT), 0,
                      back, c.g.cap, cs, n, z0);
    SBN4_INVARIANT(n <= CHUNK_SPECS, "fp trig: the chunks within their array");
    run_tchunks(r, cs, n, Ur, Ui, Dn, true);
    for (int64_t i = z0; i <= Wd; ++i) v[i] = 0;
    // the rest r = v: sin r = r S1, 1 - cos r = u G1 / 2, u = r^2 (series_rect2's alternating sums)
    for (int64_t i = 0; i <= Wd; ++i) sr[i] = cr[i] = 0;
    cr[Wd] = 1;
    int64_t lz = 0, i = Wd - 1;
    while (i >= 0 && !v[i]) --i, lz += 64;
    if (i < 0) return;
    lz += __builtin_clzll(v[i]);
    limb *u = r.x.s, *S1 = r.x.sh, *G1 = r.x.q, *p = r.x.t0;
    hmul(c, u, v, v, Wd);
    const int64_t Ru = 2 * lz;
    const int N = sc_terms(Wd, Ru), m = blocks_even(N, (c.g.ws - 8) / (Wd + 3) - 4);
    TPROF(3, xp::series_rect2<true>(u, Wd, int(Ru > 0x7fffffff ? 0x7fffffff : Ru), N, N, m, S1, G1, c.b.ws,
                           [&](limb *rr, const limb *x, const limb *y, int64_t nn) { hmul(c, rr, x, y, nn); },
                           [](int j) { return limb(2 * j + 2) * limb(2 * j + 3); },
                           [](int j) { return limb(2 * j + 3) * limb(2 * j + 4); }));
    hmul(c, p, v, S1, Wd);   // sin r = r + r frac(S1) (S1 within (1/2, 1]: its units 1 or a fraction)
    if (S1[Wd]) sr[Wd] = core::add_n(sr, p, v, size_t(Wd));
    else std::memcpy(sr, p, size_t(Wd) * 8);
    hmul(c, p, u, G1, Wd);   // u G1 (G1 below 1 + its units)
    if (G1[Wd]) (void)core::add_n(p, p, u, size_t(Wd));
    limb hb = 0;   // cos r = 1 - u G1 / 2
    for (int64_t j = Wd - 1; j >= 0; --j) {
        const limb w = p[j];
        p[j] = (w >> 1) | hb;
        hb = w << 63;
    }
    if (core::sub_n(cr, cr, p, size_t(Wd))) cr[Wd] -= 1;
}

// ---- the result on grid L2: z = M / den at the run's grid -Wd, the guard limb dropped, at most k limbs ----
status quotient_cut(run_ctx &r, limb *z, const val &M, val &den, int64_t Wd, int64_t L2, int64_t k, bool neg,
                    fxr &out) noexcept {
    ctx &c = r.c;
    out = fxr{0, 0};
    if (!M.n) return ok_status();
    const int64_t kq = (M.e + M.n) - (den.e + den.n) + 1 + Wd;
    fxr rq;
    status st;
    TPROF(5, st = divide(c, rq, M, den, kq, c.g.Wd + 4));
    if (!st.ok()) return st;
    const int64_t nq = fp::len(rq.ns), g0 = rq.e - nq;
    int64_t mm = rq.e - L2;
    if (mm <= 0) return ok_status();
    const uint64_t sg = neg ? fp::sign_bit : 0;
    if (mm > k) {   // (within a unit of B^top: B^k - 1)
        for (int64_t j = 0; j < k; ++j) z[j] = ~limb(0);
        out = fxr{L2 + k, uint64_t(k) | sg};
        return ok_status();
    }
    for (int64_t j = 0; j < mm; ++j) {
        const int64_t idx = L2 + j - g0;
        z[j] = idx >= 0 && idx < nq ? c.b.div[idx] : 0;
    }
    while (mm && !z[mm - 1]) --mm;
    if (mm) out = fxr{L2 + mm, uint64_t(mm) | sg};
    return ok_status();
}
// the fixed value y (n limbs, units B^-W) as a val
val vof(limb *y, int64_t n, int64_t W) noexcept {
    val v{y, n, -W};
    trim(v);
    return v;
}
