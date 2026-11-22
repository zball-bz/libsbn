// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp,
// docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own:
// it uses what the file and the parts before it define). sin, cos and tan on grid L2 (sections 10-13), the tiny
// arguments, atan on grid L2. Before it: plan/ftrig_burst.inc; after it: plan/ftrig_basis.inc.

// ---- sin, cos, tan on grid L2 at k limbs on Wd fraction limbs (sections 10-13) ----
// z on grid L2 from the fixed value y (n + 1 limbs, units at index n = Wh; grid B^-Wh): the limbs from L2 up (the ones
// below dropped), at most k (above: B^k - 1), the sign neg
[[maybe_unused]] fxr fixed_cut(limb *z, const limb *y, int64_t Wh, int64_t L2, int64_t k, bool neg) noexcept {
    const int64_t lo = L2 + Wh;   // y's index of grid L2
    int64_t m = Wh + 1 - lo;
    const limb *w = y + lo;
    while (m > 0 && !w[m - 1]) --m;
    if (m <= 0) return fxr{0, 0};
    const uint64_t sg = neg ? fp::sign_bit : 0;
    if (m > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    std::memcpy(z, w, size_t(m) * 8);
    return fxr{L2 + m, uint64_t(m) | sg};
}
// sin, cos, tan with t halved (TRIG_HALVE): theta = t 2^-h on Wh = Wd + ceil(2 HALVE / 64) fraction limbs, exp(i theta) by the burst,
// g = 1 - cos theta (one division), g <- 2 (2 g - g^2) h times (the absolute error at most 4 times a step: 2h <= 2 HALVE
// + 2 bits within the two limbs), cos t = 1 - g, sin t = sqrt(2 g - g^2) (FLINT's notab: sin_cos_notab.c)
[[maybe_unused]] status sct_halved(run_ctx &r, limb *z, const fx &x, int fn, int64_t L2, int64_t k, int64_t Wd, const limb *v, int a,
                                    int64_t h,
                  fxr &out) noexcept {
    ctx &c = r.c;
    const int64_t Wh = Wd + (2 * TRIG_HALVE + 63) / 64;   // (2h guard bits: the doublings' 4^h; Wd's own guard limb the rest)
    c.cut = Wh + 3;
    limb *vh = r.x.X;   // (the reduction's room, free now) t 2^-h: t's limbs Wh - Wd lower, shifted right by h bits
    for (int64_t j = 0; j <= Wh; ++j) vh[j] = 0;
    {
        const int64_t q = h >> 6;
        const unsigned rb = unsigned(h & 63);
        for (int64_t j = 0; j <= Wd; ++j) {   // v[j] at index j + (Wh - Wd) - q, shifted down by rb
            const int64_t at = j + (Wh - Wd) - q;
            if (at >= 0 && at <= Wh) vh[at] |= v[j] >> rb;
            if (rb && at - 1 >= 0 && at - 1 <= Wh) vh[at - 1] |= v[j] << (64 - rb);
        }
    }
    sval Ur{val{r.x.Ur, 0, 0}, false}, Ui{val{r.x.Ui, 0, 0}, false};
    val Dn{r.x.Dn, 0, 0};
    limb *sr = r.x.A, *cr = r.x.acc;
    eit(r, vh, Wh, Ur, Ui, Dn, sr, cr);
    // cos theta = (Ur cos r - Ui sin r) / Dn on grid -Wh
    const val Sr = vof(sr, Wh + 1, Wh), Cr = vof(cr, Wh + 1, Wh);
    sval ps{val{r.x.t0, 0, 0}, false}, pr{val{r.x.t1, 0, 0}, false}, Cn{val{r.x.t3, 0, 0}, false};
    vmul(c, ps.v, Ur.v, Cr);
    vmul(c, pr.v, Ui.v, Sr);
    ps.neg = ps.v.n && Ur.neg, pr.neg = pr.v.n && !Ui.neg;
    sadd(c, Cn, ps, pr);
    limb *g = r.x.s, *sq = r.x.sh, *w = r.x.q;   // (Wh + 1 limbs each, the units on top)
    for (int64_t j = 0; j <= Wh; ++j) g[j] = 0;
    {
        fxr rq;
        const int64_t kq = (Cn.v.e + Cn.v.n) - (Dn.e + Dn.n) + 1 + Wh;
        const status st = divide(c, rq, Cn.v, Dn, kq, c.g.Wd + 4);
        if (!st.ok()) return st;
        const int64_t nq = fp::len(rq.ns), g0 = rq.e - nq;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t at = g0 + i + Wh;
            if (at >= 0 && at <= Wh) g[at] = c.b.div[i];
        }
        // g = 1 - cos theta (cos theta in (0, 1]: the units limb 0 or 1)
        limb one[1] = {1};
        unsigned long long bw = 0;
        for (int64_t j = 0; j <= Wh; ++j) g[j] = __builtin_subcll(j == Wh ? one[0] : 0, g[j], bw, &bw);
    }
    auto two_g_minus_sq = [&](limb *dst) {   // dst = 2 g - g^2 (g below 1, the result below 1)
        hmul(c, sq, g, g, Wh);
        sq[Wh] = 0;
        unsigned long long cy = 0, bw = 0;
        limb hi = 0;
        for (int64_t j = 0; j <= Wh; ++j) {
            const limb d2 = (g[j] << 1) | hi;
            hi = g[j] >> 63;
            dst[j] = __builtin_subcll(d2, sq[j], bw, &bw);
        }
        (void)cy;
    };
    for (int64_t i = 0; i < h; ++i) {   // g <- 2 (2 g - g^2)
        two_g_minus_sq(w);
        limb hi = 0;
        for (int64_t j = 0; j <= Wh; ++j) {
            const limb wj = w[j];
            g[j] = (wj << 1) | hi;
            hi = wj >> 63;
        }
    }
    const bool xneg = x.ns & fp::sign_bit;
    auto cos_fixed = [&](limb *dst) {   // 1 - g
        unsigned long long bw = 0;
        for (int64_t j = 0; j <= Wh; ++j) dst[j] = __builtin_subcll(j == Wh ? limb(1) : 0, g[j], bw, &bw);
    };
    auto sin_fx = [&](fxr &rs) -> status {   // sqrt(2 g - g^2) into c.b.div at grid -Wh
        two_g_minus_sq(w);
        int64_t n = Wh + 1;
        while (n && !w[n - 1]) --n;
        if (!n) {
            rs = fxr{0, 0};
            return ok_status();
        }
        const fx wf{w, n - Wh, uint64_t(n)};
        return fp_sqrt_call(*c.e, rs, c.b.div, wf, -64 * Wh + 2, *c.tu);
    };
    auto place = [&](const fxr &rs, limb *dst) {   // the root's limbs on grid -Wh (Wh + 1 limbs)
        for (int64_t j = 0; j <= Wh; ++j) dst[j] = 0;
        const int64_t n = fp::len(rs.ns), g0 = rs.e - n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = g0 + i + Wh;
            if (at >= 0 && at <= Wh) dst[at] = c.b.div[i];
        }
    };
    limb *cs = r.x.t0, *sn = r.x.t1;   // (Wh + 1 <= cap + 2)
    if (fn == int(fp_trig_fn::tan)) {   // tan |x| = tan t (a even), -cot t (a odd)
        fxr rs;
        const status st = sin_fx(rs);
        if (!st.ok()) return st;
        place(rs, sn);
        cos_fixed(cs);
        const bool odd = a & 1;
        val Nm = vof(odd ? cs : sn, Wh + 1, Wh), Dv = vof(odd ? sn : cs, Wh + 1, Wh);
        SBN4_INVARIANT(Dv.n, "fp trig: tan's denominator nonzero");
        std::memcpy(r.x.t2, Dv.p, size_t(Dv.n) * 8);   // (divide may pad the divisor below: its room)
        Dv.p = r.x.t2;
        return quotient_cut(r, z, Nm, Dv, Wh, L2, k, xneg != odd, out);
    }
    bool use_sin, neg;
    if (fn == int(fp_trig_fn::sin)) {
        use_sin = !(a & 1);
        neg = (a >= 2) != xneg;
    } else {
        use_sin = a & 1;
        neg = a == 1 || a == 2;
    }
    if (use_sin) {
        fxr rs;
        const status st = sin_fx(rs);
        if (!st.ok()) return st;
        place(rs, sn);
        out = fixed_cut(z, sn, Wh, L2, k, neg);
    } else {
        cos_fixed(cs);
        out = fixed_cut(z, cs, Wh, L2, k, neg);
    }
    return ok_status();
}

// the result from exp(i t) = (Ur + i Ui)(cos r + i s sin r) / Dn (s = -1: sneg), |x| = q pi / 2 + t (flip: q pi / 2 - t),
// a = q mod 4: sin t = (Ui cos r + s Ur sin r) / Dn, cos t = (Ur cos r - s Ui sin r) / Dn
status sct_finish(run_ctx &r, limb *z, const fx &x, int fn, int64_t L2, int64_t k, int64_t Wd, const sval &Ur,
                  const sval &Ui, val &Dn, const limb *sr, const limb *cr, bool sneg, int a, bool flip, fxr &out) noexcept {
    ctx &c = r.c;
    const val Sr = vof(const_cast<limb *>(sr), Wd + 1, Wd), Cr = vof(const_cast<limb *>(cr), Wd + 1, Wd);
    sval ps{val{r.x.t0, 0, 0}, false}, pr{val{r.x.t1, 0, 0}, false};
    sval Sn{val{r.x.t2, 0, 0}, false}, Cn{val{r.x.t3, 0, 0}, false};
    auto sin_num = [&] {
        vmul(c, ps.v, Ui.v, Cr);
        vmul(c, pr.v, Ur.v, Sr);
        ps.neg = ps.v.n && Ui.neg, pr.neg = pr.v.n && (Ur.neg != sneg);
        sadd(c, Sn, ps, pr);
    };
    auto cos_num = [&] {
        vmul(c, ps.v, Ur.v, Cr);
        vmul(c, pr.v, Ui.v, Sr);
        ps.neg = ps.v.n && Ur.neg, pr.neg = pr.v.n && (Ui.neg == sneg);
        sadd(c, Cn, ps, pr);
    };
    const bool xneg = x.ns & fp::sign_bit;
    if (fn == int(fp_trig_fn::tan)) {   // tan |x| = tan t (a even), -cot t (a odd); flip negates, x < 0 flips
        sin_num();
        cos_num();
        const bool odd = a & 1;
        val &Nm = odd ? Cn.v : Sn.v;
        val &Dv = odd ? Sn.v : Cn.v;
        SBN4_INVARIANT(Dv.n, "fp trig: tan's denominator nonzero");
        return quotient_cut(r, z, Nm, Dv, Wd, L2, k, xneg != (odd != flip), out);
    }
    // sin |x| = [sin t, cos t, -sin t, -cos t][a], cos |x| = [cos t, -sin t, -cos t, sin t][a] (flip: [-sin t, cos t, sin t,
    // -cos t][a], [cos t, sin t, -cos t, -sin t][a]); sin of x < 0 flips
    bool use_sin, neg;
    if (fn == int(fp_trig_fn::sin)) {
        use_sin = !(a & 1);
        neg = (a == 0 ? flip : a == 2 ? !flip : a == 3) != xneg;
    } else {
        use_sin = a & 1;
        neg = a == 1 ? !flip : a == 3 ? flip : a == 2;
    }
    TPROF(4, if (use_sin) sin_num(); else cos_num());
    return quotient_cut(r, z, use_sin ? Sn.v : Cn.v, Dn, Wd, L2, k, neg, out);
}

status sct_general(run_ctx &r, limb *z, const fx &x, int fn, int64_t L2, int64_t k, int64_t Wd, fxr &out) noexcept {
    ctx &c = r.c;
    c.cut = Wd + 3;
    limb *v = r.x.v;
    int a = 0;
    status st;
    TPROF(0, st = reduce(r, x, Wd, v, a));
    if (!st.ok()) return st;
    if constexpr (TRIG_HALVE > 0) {   // h = HALVE - (t's leading zero bits below the units), one more for t >= 1
        int64_t zf = 0, i = Wd - 1;
        while (i >= 0 && !v[i]) --i, zf += 64;
        if (i >= 0) zf += __builtin_clzll(v[i]);
        const int64_t h = v[Wd] ? TRIG_HALVE + 1 : sbn4::algo::max<int64_t>(0, TRIG_HALVE - zf);
        if (h > 0 && i >= 0) return sct_halved(r, z, x, fn, L2, k, Wd, v, a, h, out);
    }
    c.cut = Wd + 3;
    sval Ur{val{r.x.Ur, 0, 0}, false}, Ui{val{r.x.Ui, 0, 0}, false};
    val Dn{r.x.Dn, 0, 0};
    limb *sr = r.x.A, *cr = r.x.acc;
    eit(r, v, Wd, Ur, Ui, Dn, sr, cr);
    return sct_finish(r, z, x, fn, L2, k, Wd, Ur, Ui, Dn, sr, cr, false, a, false, out);
}

// ---- tiny arguments (trig_tiny: |x| < 2^-z, 5 z >= -64 L2 + 8): x -+ x^3 / d3 on grid G = L2 - 1 by integers
// (fexp_parts' tiny_cubic without the square: acc on the run's acc (n + 2 <= Wd + 4 limbs), x^2's top limbs on lx, x^3 / d3
// on lt), then cut to L2 ----
fxr tiny3(run_ctx &r, limb *z, const fx &x, int64_t L2, int64_t k, limb d3, bool plus) noexcept {
    return tiny_cubic(r.c, z, x, L2, k, 0, d3, plus, r.x.acc, r.c.b.lx, r.c.b.lt);
}

// ---- atan on grid L2 at k limbs: |x| < 1: atan2(|x|, 1), the angle below B^x.e; |x| >= 1: pi / 2 - atan2(1, |x|) ----
status atan_general(run_ctx &r, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out) noexcept {
    ctx &c = r.c;
    const int64_t Wd = 1 - L2, na = Wd + 2;
    c.cut = Wd + 3;
    const fx ax{x.d, x.e, x.ns & ~fp::sign_bit};
    static const limb one_l = 1;
    const fx f1{&one_l, 1, 1};
    const bool big = x.e > 0, wide = big && TRIG_WIDE && (Wd > tb::pi_limbs || TRIG_WIDE == 2);   // (wide: atan2(|x|, 1) without pi / 2)
    limb *P2 = r.x.X, *o = r.x.acc;
    if (big && !wide) {   // pi / 2 first (its computed form takes acc and the run's other buffers)
        const status st = half_pi(r, Wd, P2);
        if (!st.ok()) return st;
        c.cut = Wd + 3;
    }
    const status st = wide ? atan_wide(r, ax, f1, Wd, o) : big ? atan_core(r, f1, ax, Wd, 0, o) : atan_core(r, ax, f1, Wd, -x.e, o);
    if (!st.ok()) return st;
    if (big && !wide) {   // o = pi / 2 - o (both below 2: Wd + 1 limbs, o's top limb zero)
        (void)core::sub_n(o, P2, o, size_t(Wd + 1));
        o[Wd + 1] = 0;
    }
    // z on grid L2: o's limbs 1 .. (the guard limb dropped), at most k (above: B^k - 1), the sign of x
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
