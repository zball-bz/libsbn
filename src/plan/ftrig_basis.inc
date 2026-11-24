// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp,
// docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own:
// it uses what the file and the parts before it define). The paths with a basis (sections 17-19): the Gaussian primes'
// power, Babai on the angle, sin / cos / tan and atan. Before it: plan/ftrig_sct.inc; after it: plan/ftrig_inverse.inc.

// ---- with a basis (sections 17-19) ----
double basis_maxw(int64_t Wd) noexcept { return double(sbn4::algo::min<int64_t>(fp_trig_basis_wfac * 64 * Wd, fp_exp_basis_wcap)); }
// dst = a (val) times the signed word w (cut)
void smul_word(ctx &c, sval &dst, const sval &a, int64_t w) noexcept {
    if (!a.v.n || !w) {
        dst.v.n = 0, dst.v.e = 0, dst.neg = false;
        return;
    }
    const limb m = limb(w < 0 ? -w : w);
    const limb hi = core::mul_1(c.b.prod, a.v.p, size_t(a.v.n), m);
    int64_t n = a.v.n;
    c.b.prod[n] = hi;
    if (hi) ++n;
    const int64_t d = n > c.cut ? n - c.cut : 0;
    std::memcpy(dst.v.p, c.b.prod + d, size_t(n - d) * 8);
    dst.v.n = n - d, dst.v.e = a.v.e + d, dst.neg = a.neg != (w < 0);
}
// (Dr + i Di) = (Xr + i Xi)(Yr + i Yi): four products on t0 .. t3 (D distinct from X and Y)
void cprod(run_ctx &r, sval &Dr, sval &Di, const sval &Xr, const sval &Xi, const sval &Yr, const sval &Yi) noexcept {
    ctx &c = r.c;
    sval a{val{r.x.t0, 0, 0}, Xr.neg != Yr.neg}, b{val{r.x.t1, 0, 0}, !(Xi.neg != Yi.neg)};
    sval e{val{r.x.t2, 0, 0}, Xr.neg != Yi.neg}, f{val{r.x.t3, 0, 0}, Xi.neg != Yr.neg};
    vmul(c, a.v, Xr.v, Yr.v), vmul(c, b.v, Xi.v, Yi.v), vmul(c, e.v, Xr.v, Yi.v), vmul(c, f.v, Xi.v, Yr.v);
    for (sval *p : {&a, &b, &e, &f})
        if (!p->v.n) p->neg = false;
    sadd(c, Dr, a, b);
    sadd(c, Di, e, f);
}
// A = prod_(j >= 1) (a_j + i sgn(c_j) b_j)^|c_j| (section 17): the exponents' bits from the top, A <- A^2 (two products:
// (x + y)(x - y), 2 x y), then the factors with the bit set gathered into a word pair while it fits (|.| < 2^62)
void gauss_power(run_ctx &r, const fp_trig_basis &B, const int64_t *cc, sval &Ar, sval &Ai) noexcept {
    ctx &c = r.c;
    const int n = int(B.v.head->n);
    int64_t mx = 0;
    for (int j = 1; j < n; ++j) mx = sbn4::algo::max<int64_t>(mx, cc[j] < 0 ? -cc[j] : cc[j]);
    Ar.v.p[0] = 1, Ar.v.n = 1, Ar.v.e = 0, Ar.neg = false;
    Ai.v.n = 0, Ai.v.e = 0, Ai.neg = false;
    if (!mx) return;
    sval G1{val{r.x.G1, 0, 0}, false}, G2{val{r.x.G2, 0, 0}, false};
    bool one = true;
    for (int bit = 63 - __builtin_clzll(uint64_t(mx)); bit >= 0; --bit) {
        if (!one) {   // A <- A^2
            sadd(c, G1, Ar, Ai);
            sval mAi{Ai.v, !Ai.neg && Ai.v.n};
            sadd(c, G2, Ar, mAi);
            sval P{val{r.x.t0, 0, 0}, G1.neg != G2.neg}, Q{val{r.x.t1, 0, 0}, Ar.neg != Ai.neg};
            vmul(c, P.v, G1.v, G2.v);
            vmul(c, Q.v, Ar.v, Ai.v);
            shift_up(Q.v, 1);
            if (!P.v.n) P.neg = false;
            if (!Q.v.n) Q.neg = false;
            std::memcpy(Ar.v.p, P.v.p, size_t(P.v.n) * 8), Ar.v.n = P.v.n, Ar.v.e = P.v.e, Ar.neg = P.neg;
            std::memcpy(Ai.v.p, Q.v.p, size_t(Q.v.n) * 8), Ai.v.n = Q.v.n, Ai.v.e = Q.v.e, Ai.neg = Q.neg;
        }
        int64_t fr = 1, fi = 0;   // the word pair's product so far
        auto flush = [&] {
            if (fr == 1 && fi == 0) return;
            // A <- A (fr + i fi): (Ar fr - Ai fi) + i (Ar fi + Ai fr)
            sval p1{val{r.x.t0, 0, 0}, false}, p2{val{r.x.t1, 0, 0}, false}, p3{val{r.x.t2, 0, 0}, false}, p4{val{r.x.t3, 0, 0}, false};
            smul_word(c, p1, Ar, fr), smul_word(c, p2, Ai, -fi), smul_word(c, p3, Ar, fi), smul_word(c, p4, Ai, fr);
            sadd(c, Ar, p1, p2);
            sadd(c, Ai, p3, p4);
            fr = 1, fi = 0;
            one = false;
        };
        for (int j = 1; j < n; ++j) {
            const int64_t e = cc[j] < 0 ? -cc[j] : cc[j];
            if (!(e >> bit & 1)) continue;
            const int64_t a = int64_t(B.ga[j]), b = cc[j] < 0 ? -int64_t(B.gb[j]) : int64_t(B.gb[j]);
            const __int128 nr = __int128(fr) * a - __int128(fi) * b, ni = __int128(fr) * b + __int128(fi) * a;
            const __int128 lim = __int128(1) << 62;
            if (nr >= lim || nr <= -lim || ni >= lim || ni <= -lim) {
                flush();
                fr = a, fi = b;
            } else {
                fr = int64_t(nr), fi = int64_t(ni);
            }
        }
        flush();
    }
}
// A^2 = (Ar^2 - Ai^2) + 2 i Ar Ai (conj: its conjugate) into (Sr, Si), N = Ar^2 + Ai^2 into Nv (if given): three products
void gauss_square(run_ctx &r, const sval &Ar, const sval &Ai, sval &Sr, sval &Si, val *Nv, bool conj) noexcept {
    ctx &c = r.c;
    sval a2{val{r.x.t0, 0, 0}, false}, b2{val{r.x.t1, 0, 0}, true}, ab{val{r.x.t2, 0, 0}, (Ar.neg != Ai.neg) != conj};
    vmul(c, a2.v, Ar.v, Ar.v);
    vmul(c, b2.v, Ai.v, Ai.v);
    vmul(c, ab.v, Ar.v, Ai.v);
    if (!b2.v.n) b2.neg = false;
    if (!ab.v.n) ab.neg = false;
    sadd(c, Sr, a2, b2);
    shift_up(ab.v, 1);
    std::memcpy(Si.v.p, ab.v.p, size_t(ab.v.n) * 8), Si.v.n = ab.v.n, Si.v.e = ab.v.e, Si.neg = ab.neg;
    if (Nv) {
        b2.neg = false;
        sval Ns{*Nv, false};
        sadd(c, Ns, a2, b2);
        *Nv = Ns.v;
    }
}
// sin, cos, tan with a basis (section 18): t from the reduction, folded to v in [0, pi / 4] (flip: v = pi / 2 - t); c by
// Babai on v, r = v - sum c_j theta_j exact (dot); the burst on |r| from the start i^c_0 A^2 / N (back for r < 0):
// exp(i v) = (Ur + i Ui)(cos r' + i sin r') / Dn, then sct_finish
status sct_basis(run_ctx &r, limb *z, const fx &x, int fn, int64_t L2, int64_t k, int64_t Wd, fxr &out) noexcept {
    ctx &c = r.c;
    const fp_trig_basis &B = *r.bs;
    c.cut = Wd + 3;
    limb *v = r.x.v;
    int a = 0;
    status st;
    TPROF(0, st = reduce(r, x, Wd, v, a));
    if (!st.ok()) return st;
    bool flip = false;
    {   // t > pi / 4: v = pi / 2 - t, a + 1 (pi / 2 from the table or theta_0: Wd + 3 <= L)
        limb *P2 = r.x.PI;
        st = half_pi(r, Wd, P2);
        if (!st.ok()) return st;
        int cmp = 0;   // t against P2 / 2
        for (int64_t j = Wd; !cmp && j >= 0; --j) {
            const limb h = (P2[j] >> 1) | (j < Wd ? P2[j + 1] << 63 : 0);
            if (v[j] != h) cmp = v[j] > h ? 1 : -1;
        }
        if (cmp > 0) {
            (void)core::sub_n(v, P2, v, size_t(Wd + 1));
            flip = true;
            a = (a + 1) & 3;
        }
    }
    c.cut = Wd + 3;
    int64_t cc[PMAX] = {};
    babai(B.v, v, Wd, basis_maxw(Wd), cc);
    limb *acc = r.x.acc;
    dot(acc, v, Wd, cc, basis_src(B.v));
    const bool rneg = negate_if(acc, Wd);
    sval Ur{val{r.x.Ur, 0, 0}, false}, Ui{val{r.x.Ui, 0, 0}, false};
    val Dn{r.x.Dn, 0, 0};
    {   // the start: (Ur + i Ui) = i^c_0 A^2, Dn = N
        sval Ar{val{r.x.Ar, 0, 0}, false}, Ai{val{r.x.Ai, 0, 0}, false};
        gauss_power(r, B, cc, Ar, Ai);
        gauss_square(r, Ar, Ai, Ur, Ui, &Dn, false);
        const int q0 = int(cc[0] & 3);   // i W = -Wi + i Wr, -W, -i W = Wi - i Wr
        if (q0 & 1) std::swap(Ur, Ui);
        if (q0 == 1 || q0 == 2) Ur.neg = Ur.v.n && !Ur.neg;
        if (q0 == 2 || q0 == 3) Ui.neg = Ui.v.n && !Ui.neg;
    }
    limb *sr = r.x.A, *cr = r.x.v;
    acc[Wd] = 0;   // (|r| < 1: Babai's levels accept |r| < 1/2 only, none accepted: r = v <= pi / 4 by the fold)
    eit(r, acc, Wd, Ur, Ui, Dn, sr, cr, true, rneg);
    return sct_finish(r, z, x, fn, L2, k, Wd, Ur, Ui, Dn, sr, cr, rneg, a, flip, out);
}
// atan with a basis (section 19): the estimate E at WTB limbs, c by Babai, the vector (U + i V) rotated by conj(A)^2
// i^-c_0, the residual rho = E - sum c_j theta_j: |rho| < B^-D (D its zero limbs; one less at 3/4 of the limb). D = 0: its
// top word rotated out, then the rest from 1; else the rest from D. out = A + atan t + sum c_j theta_j
status atan_basis(run_ctx &r, const fx &Y, const fx &X, int64_t Wd, limb *out) noexcept {
    const fp_trig_basis &B = *r.bs;
    const logsrc src = basis_src(B.v);
    const int64_t na = Wd + 2;
    for (int64_t i = 0; i < na; ++i) out[i] = 0;
    if (!fp::len(Y.ns)) return ok_status();
    limb *E = r.x.E, *rho = r.x.rho;
    for (int64_t i = 0; i < WTB + 2; ++i) E[i] = 0;
    {   // within 4 B^-WTB (the S kernel's atan2), cut to WTB fraction limbs
        const fxr re = sbn4_fp_atan2(rho, &Y, &X, -64 * WTB + 2);
        const int64_t ne = fp::len(re.ns), g0 = re.e - ne;
        for (int64_t i = 0; i < ne; ++i) {
            const int64_t at = g0 + i + WTB;
            if (at >= 0 && at < WTB) E[at] = rho[i];
        }
    }
    int64_t cc[PMAX] = {};
    babai(B.v, E, WTB, basis_maxw(Wd), cc);
    dot(rho, E, WTB, cc, src);
    const bool rneg = negate_if(rho, WTB);
    sval U{val{r.x.Ur, 0, 0}, false}, V{val{r.x.Ui, 0, 0}, false};
    load_uv(r, U, V, Y, X);
    {   // (U + i V) conj(A)^2 (-i)^c_0
        sval Ar{val{r.x.Ar, 0, 0}, false}, Ai{val{r.x.Ai, 0, 0}, false};
        gauss_power(r, B, cc, Ar, Ai);
        sval Sr{val{r.x.G1, 0, 0}, false}, Si{val{r.x.G2, 0, 0}, false};
        gauss_square(r, Ar, Ai, Sr, Si, nullptr, true);
        sval Wr{val{r.x.Ar, 0, 0}, false}, Wi{val{r.x.Ai, 0, 0}, false};   // (A consumed)
        cprod(r, Wr, Wi, U, V, Sr, Si);
        const int q0 = int(cc[0] & 3);   // -i W = Wi - i Wr, -W, i W = -Wi + i Wr
        if (q0 & 1) std::swap(Wr, Wi);
        if (q0 == 2 || q0 == 3) Wr.neg = Wr.v.n && !Wr.neg;
        if (q0 == 1 || q0 == 2) Wi.neg = Wi.v.n && !Wi.neg;
        std::memcpy(U.v.p, Wr.v.p, size_t(Wr.v.n) * 8), U.v.n = Wr.v.n, U.v.e = Wr.v.e, U.neg = Wr.neg;
        std::memcpy(V.v.p, Wi.v.p, size_t(Wi.v.n) * 8), V.v.n = Wi.v.n, V.v.e = Wi.v.e, V.neg = Wi.neg;
        SBN4_CHECKED_INVARIANT(!U.neg && U.v.n, "fp trig: the rotated vector in the right half plane");
    }
    limb *A = r.x.A;
    for (int64_t i = 0; i < na; ++i) A[i] = 0;
    int64_t D = 0;   // rho[WTB] (the units) is zero: |rho| < 1/2 (Babai) or the estimate below pi / 4
    while (D < WTB - 3 && !rho[WTB - 1 - D]) ++D;
    if (D > 0 && (rho[WTB - 1 - D] >> 62) == 3) --D;
    status st;
    if (D == 0) {   // the top word at depth 0 rounded (the rest below 2^-65 + rho's error)
        const u128 w = ((u128(rho[WTB]) << 64) | rho[WTB - 1]) + (rho[WTB - 2] >> 63);
        SBN4_CHECKED_INVARIANT(!(w >> 64), "fp trig: the residual below 1");
        if (on_team(r)) {
            st = atan_team(r, U, V, A, Wd, 0, limb(w), 0, rneg, 1, out);
        } else {
            atan_top(r, U, V, A, Wd, 0, limb(w), rneg);
            st = atan_rest(r, U, V, A, Wd, 1, out);
        }
    } else {
        st = on_team(r) ? atan_team(r, U, V, A, Wd, -1, 0, 0, false, D, out) : atan_rest(r, U, V, A, Wd, D, out);
    }
    if (!st.ok()) return st;
    {   // out += sum c_j theta_j (dot of 0 with -c, Wd fraction limbs and two integer limbs)
        int64_t nc[PMAX];
        for (int j = 0; j < int(B.v.head->n); ++j) nc[j] = -cc[j];
        limb *s = r.x.G1;
        for (int64_t i = 0; i < Wd; ++i) s[i] = 0;
        dot(s, s, Wd, nc, src);
        (void)core::add_n(out, out, s, size_t(na));
    }
    return ok_status();
}
// atan on grid L2 with a basis: |x| < 1: atan2(|x|, 1); |x| >= 1: pi / 2 - atan2(1, |x|) (pi / 2: the table or theta_0)
status atan_general_b(run_ctx &r, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out) noexcept {
    ctx &c = r.c;
    const int64_t Wd = 1 - L2, na = Wd + 2;
    c.cut = Wd + 3;
    const fx ax{x.d, x.e, x.ns & ~fp::sign_bit};
    static const limb one_l = 1;
    const fx f1{&one_l, 1, 1};
    const bool big = x.e > 0;
    limb *P2 = r.x.X, *o = r.x.acc;
    if (big) {
        const status st = half_pi(r, Wd, P2);
        if (!st.ok()) return st;
        c.cut = Wd + 3;
    }
    const status st = big ? atan_basis(r, f1, ax, Wd, o) : atan_basis(r, ax, f1, Wd, o);
    if (!st.ok()) return st;
    if (big) {
        (void)core::sub_n(o, P2, o, size_t(Wd + 1));
        o[Wd + 1] = 0;
    }
    int64_t m = na - 1;
    const limb *w = o + 1;
    while (m && !w[m - 1]) --m;
    out = fxr{0, 0};
    if (!m) return ok_status();
    const uint64_t sg = x.ns & fp::sign_bit;
    if (m > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        out = fxr{L2 + k, uint64_t(k) | sg};
        return ok_status();
    }
    std::memcpy(z, w, size_t(m) * 8);
    out = fxr{L2 + m, uint64_t(m) | sg};
    return ok_status();
}
