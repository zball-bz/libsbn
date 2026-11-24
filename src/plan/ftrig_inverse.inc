// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp,
// docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own:
// it uses what the file and the parts before it define). asin, acos and atan2 (sections 21, 22). Before it:
// plan/ftrig_basis.inc; after it: the run's dispatch and the entries in plan/ftrig.cpp.

// ---- asin, acos, atan2 (sections 21, 22) ----
// |a| > |b| (zero below every nonzero)
bool mag_gt(const fx &a, const fx &b) noexcept {
    const int64_t na = fp::len(a.ns), nb = fp::len(b.ns);
    if (!na) return false;
    if (!nb) return true;
    if (a.e != b.e) return a.e > b.e;
    for (int64_t i = 1; i <= sbn4::algo::max(na, nb); ++i) {
        const limb x = i <= na ? a.d[na - i] : 0, y = i <= nb ? b.d[nb - i] : 0;
        if (x != y) return x > y;
    }
    return false;
}
// 2^p <= |a| < 2^(p + 1) (a nonzero)
int64_t top_bit(const fx &a) noexcept { return 64 * (a.e - 1) + 63 - __builtin_clzll(a.d[fp::len(a.ns) - 1]); }
fx mag(const fx &a) noexcept { return fx{a.d, a.e, a.ns & ~fp::sign_bit}; }
// c = sqrt(1 - x^2) for 0 < |x| < 1 within relative B^-(Wd + 2) (section 21): x's fraction limbs to 2 Wd + 4 (the rest
// moves c^2 by less than B^-(2 Wd + 4), c by less than B^-(Wd + 3) where c >= B^-(Wd + 1)), t = 1 - |x| and s = 1 + |x|
// exact on that grid (X, PI), their top cut limbs multiplied on the slot, the root on the fp route into cb (Wd + 6 limbs)
status sqrt_one_minus(run_ctx &r, const fx &x, int64_t Wd, limb *cb, fx &cout) noexcept {
    ctx &c = r.c;
    const int64_t nx = fp::len(x.ns), F = sbn4::algo::min<int64_t>(2 * Wd + 4, nx - x.e);
    limb *t = r.x.X, *s = r.x.PI;   // (F + 1 <= 2 Wd + 5 limbs)
    for (int64_t j = 0; j <= F; ++j) s[j] = 0;
    for (int64_t i = 0; i < nx; ++i) {
        const int64_t j = x.e - nx + i + F;
        if (j >= 0 && j < F) s[j] = x.d[i];
    }
    unsigned long long br = 0;   // t = B^F - s (s < B^F)
    for (int64_t j = 0; j <= F; ++j) t[j] = __builtin_subcll(j == F ? 1 : 0, s[j], br, &br);
    s[F] = 1;
    val T{t, F + 1, -F}, S{s, F + 1, -F};
    trim(T), trim(S);
    cut_to(T, c.cut), cut_to(S, c.cut);
    val G{r.x.t0, 0, 0};
    vmul(c, G, T, S);
    const fx g{G.p, G.e + G.n, uint64_t(G.n)};
    fxr rs;
    const status st = fp_sqrt_call(*c.e, rs, c.b.div, g, 64 * (((g.e + 1) >> 1) - (Wd + 3)) + 2, *c.tu);
    if (!st.ok()) return st;
    std::memcpy(cb, c.b.div, size_t(fp::len(rs.ns)) * 8);
    cout = fx{cb, rs.e, rs.ns};
    return ok_status();
}
// z on grid L2 from the angle o (Wd + 2 limbs, units at Wd; the guard limb dropped), at most k limbs, the sign sneg
status cut_angle(limb *z, const limb *o, int64_t Wd, int64_t L2, int64_t k, bool sneg, fxr &out) noexcept {
    int64_t m = Wd + 1;
    const limb *w = o + 1;
    while (m && !w[m - 1]) --m;
    out = fxr{0, 0};
    if (!m) return ok_status();
    const uint64_t sg = sneg ? fp::sign_bit : 0;
    if (m > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        out = fxr{L2 + k, uint64_t(k) | sg};
        return ok_status();
    }
    std::memcpy(z, w, size_t(m) * 8);
    out = fxr{L2 + m, uint64_t(m) | sg};
    return ok_status();
}
// theta = atan2(b, a) for magnitudes a, b (not both zero), pi - theta where xneg, on grid L2 with the sign sneg (section
// 22): (Y, X) = (b, a), swapped (and pi / 2 minus the angle) where b > a; the angle of Y <= X below B^-D0, D0 = X.e - Y.e -
// 1 (zero where D0 >= Wd: below a unit), by the basis (D0 = 0) or atan_core from its depth
status inverse_general(run_ctx &r, limb *z, const fx &bv, const fx &av, bool xneg, bool sneg, int64_t L2, int64_t k,
                       fxr &out) noexcept {
    ctx &c = r.c;
    const int64_t Wd = 1 - L2, na = Wd + 2;
    SBN4_INVARIANT(Wd <= c.g.Wd, "fp trig: the working limbs within the plan's (atan2's tiny bound, section 22)");
    c.cut = Wd + 3;
    const bool zb = !fp::len(bv.ns), za = !fp::len(av.ns);
    const bool swap = !zb && (za || mag_gt(bv, av));
    limb *P2 = r.x.X, *o = r.x.acc;
    // pi / 2 beyond the table and the basis: the angle of (-+a, b) in [0, pi] by atan_wide instead (one atan, not two)
    const bool hp = TRIG_WIDE != 2 && (Wd <= tb::pi_limbs || (r.bs && Wd + 1 <= r.bs->v.head->L));   // (2: always wide, a probe's)
    if ((swap || xneg) && !hp && TRIG_WIDE) {
        const fx Xs{av.d, av.e, (av.ns & ~fp::sign_bit) | (xneg ? fp::sign_bit : 0)};
        const status st = atan_wide(r, mag(bv), Xs, Wd, o);
        if (!st.ok()) return st;
        return cut_angle(z, o, Wd, L2, k, sneg, out);
    }
    if (swap || xneg) {   // pi / 2 first (its computed form takes acc and the run's other buffers)
        const status st = half_pi(r, Wd, P2);
        if (!st.ok()) return st;
        c.cut = Wd + 3;
        P2[Wd + 1] = 0;
    }
    for (int64_t i = 0; i < na; ++i) o[i] = 0;
    if (!zb && !za) {
        const fx Y = mag(swap ? av : bv), X = mag(swap ? bv : av);
        const int64_t D0 = sbn4::algo::max<int64_t>(0, X.e - Y.e - 1);
        if (D0 < Wd) {
            const bool use_b = r.bs && D0 == 0 && Wd + 3 <= r.bs->v.head->L;
            const status st = use_b ? atan_basis(r, Y, X, Wd, o) : atan_core(r, Y, X, Wd, D0, o);
            if (!st.ok()) return st;
        }
    }
    if (swap) (void)core::sub_n(o, P2, o, size_t(na));   // pi / 2 - the angle
    if (xneg) {   // pi - theta = 2 (pi / 2) - theta
        (void)core::sub_n(o, P2, o, size_t(na));
        (void)core::add_n(o, o, P2, size_t(na));
    }
    return cut_angle(z, o, Wd, L2, k, sneg, out);
}
// asin x = atan2(x, c), acos x = atan2(c, x) (x < 0: pi - acos |x|), c = sqrt(1 - x^2); |x| = 1: c = 0
status asin_general(run_ctx &r, limb *z, const fx &x, bool acos_, int64_t L2, int64_t k, fxr &out) noexcept {
    const int64_t Wd = 1 - L2;
    r.c.cut = Wd + 3;
    const fx ax = mag(x);
    const bool neg = x.ns & fp::sign_bit;
    fx cv{r.x.PI, 0, 0};
    if (x.e <= 0) {   // (|x| < 1; asin_domain: x.e = 1 only for |x| = 1)
        const status st = sqrt_one_minus(r, ax, Wd, r.x.PI, cv);
        if (!st.ok()) return st;
    }
    return acos_ ? inverse_general(r, z, cv, ax, neg, false, L2, k, out) : inverse_general(r, z, ax, cv, false, neg, L2, k, out);
}
// atan2(y, x): x > 0 with |y / x| < 2^-z, 5 z >= -64 L2 + 8 (sin's tiny bound): q = y / x on grid L2 - 2, then q - q^3 / 3
// (tiny3); else inverse_general on (|y|, |x|)
status atan2_general(run_ctx &r, limb *z, const fx &y, const fx &x, int64_t L2, int64_t k, fxr &out) noexcept {
    ctx &c = r.c;
    const int64_t Wd = 1 - L2;
    c.cut = Wd + 3;
    const bool xneg = fp::len(x.ns) && (x.ns & fp::sign_bit), yneg = y.ns & fp::sign_bit;
    if (fp::len(x.ns) && !xneg && mag_gt(x, y)) {
        const int64_t zb = top_bit(x) - top_bit(y) - 1;
        if (5 * zb >= -64 * L2 + 8) {
            sval U{val{r.x.Ur, 0, 0}, false}, V{val{r.x.Ui, 0, 0}, false};
            load_uv(r, U, V, mag(y), x);
            val Uc{c.b.lx, U.v.n, U.v.e};
            std::memcpy(Uc.p, U.v.p, size_t(U.v.n) * 8);
            fxr rq;
            const int64_t kq = (V.v.e + V.v.n) - (Uc.e + Uc.n) + 1 - (L2 - 2);
            const status st = divide(c, rq, V.v, Uc, kq, c.g.Wd + 4);
            if (!st.ok()) return st;
            const int64_t nq = fp::len(rq.ns);
            if (!nq) {
                out = fxr{0, 0};
                return ok_status();
            }
            out = tiny3(r, z, fx{c.b.div, rq.e, uint64_t(nq) | (yneg ? fp::sign_bit : 0)}, L2, k, 3, false);
            return ok_status();
        }
    }
    return inverse_general(r, z, mag(y), mag(x), xneg, yneg, L2, k, out);
}
