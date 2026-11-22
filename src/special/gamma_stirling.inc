// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of special/gamma.cpp's translation unit, included there at its place inside the file's anonymous namespace (not
// a header of its own: it uses what the file and the parts before it define). It ends outside that namespace, with
// gamma_ctx_query and gamma_ctx_execute in sbn4::special. Stirling's series: the context's build (build_ctx), a call's
// shape and run (the rising factorial rf_rect, psi, Gamma, 1/Gamma, log Gamma) and the context's plan (ctx_query).
// Before it: special/gamma_factorial.inc; after it: the reflection in special/gamma.cpp, then special/gamma_table.inc.

template <bool M> bool build_ctx(mem<M> &m, const exec &e, const ctx_shape &s, unsigned threads, limb *store_limbs,
                                 gamma_coef *coef, gamma_coef &ls, gamma_coef &pis, gamma_coef &egs) noexcept {
    ops o{e};
    uint64_t at = 0;
    // pi, 2 pi, (2 pi)^2 at max(p, Q) + 128 bits
    const int64_t P = sbn4::algo::max<int64_t>(s.p, s.Q) + 160;
    series::series_limits sl;
    limb *pz = nullptr, *tpz = nullptr, *t2z = nullptr, *wz = nullptr;
    fx pi{nullptr, 1, 0}, two_pi{nullptr, 0, 0}, t2{nullptr, 0, 0};
    {   // narrow scope so pi's 62.5 KB constant_plan shares stack with gamma's below
        series::constant_plan cp;
        if (!series::constant_query(series::constant_id::pi, -P, sl, series::series_switches{}, cp).ok()) return false;
        if constexpr (M) m.const_frame += cp.frame_bytes;
        pz = m.take(size_t(cp.limbs) + 2);
        // (a product's room: up to the sum of its operands' windows, each at most the shape's k)
        tpz = m.take(size_t(cp.limbs) + 6);
        t2z = m.take(2 * size_t(cp.limbs) + 12);
        wz = m.take(1);
        pi = fx{pz, 1, 0};
        if constexpr (!M) {
            const fxr rp = series::constant_execute(cp, e, pz);
            pi = fx{pz, rp.e, rp.ns};
        }
    }
    if constexpr (!M) {
        const fx two = word_fx(wz, 2);
        two_pi = o.mul(tpz, pi, two, -P + 4);
        t2 = o.mul(t2z, two_pi, two_pi, -P + 8);
    }
    // log sqrt(2 pi) on the grid 2^-(p + 16)
    {
        limb *lz = m.take(s.Lp), *hz = m.take(s.Lp + 4);
        if constexpr (!M) {
            const fx l = o.log(lz, two_pi, -s.p - 24);
            limb hw = limb(1) << 63;
            const fx half{&hw, 0, 1};
            const fx h = o.mul(hz, l, half, -s.p - 20);
            ls = store(store_limbs, at, h);
        }
    }
    // pi on the grid 2^-(p + 24)
    if constexpr (!M) pis = store(store_limbs, at, trunc_view(pi, -s.p - 24));
    // Euler's constant within 2^-(p + 24) (psi's integer points, docs/proofs/gamma-fn.md 15; its plan's frame above the
    // takes: ctx_query)
    if (!s.once) {
        series::constant_plan cp;
        if (!series::constant_query(series::constant_id::gamma, -s.p - 24, sl, series::series_switches{}, cp).ok()) return false;
        if constexpr (M) m.const_frame += cp.frame_bytes;
        limb *gz = m.take(size_t(cp.limbs));
        if constexpr (!M) {
            const fxr rg = series::constant_execute(cp, e, gz);
            egs = store(store_limbs, at, trunc_view(fx{gz, rg.e, rg.ns}, -s.p - 24));
        }
    }
    // k < K0: exact Bernoulli numbers, c_k = (-1)^(k+1) N_2k / (D_2k 2k (2k - 1))
    if (s.K0 > 2) {
        special::bernoulli_limits bl;
        bl.threads = threads;
        special::bernoulli_plan bp;
        if (!special::bernoulli_query(2, 2 * (s.K0 - 1), bl, bp).ok()) return false;
        limb *bt = m.take(size_t(bp.table_bytes / 8) + 1);
        limb *den = m.take(64), *cz = m.take(s.Lp + 4);
        if constexpr (!M) {
            special::bernoulli_table tab;
            {
                frame_scope sc(e.stack);
                if (!special::bernoulli_execute(bp, e, bt, tab).ok()) return false;
            }
            for (uint64_t k = 1; k < s.K0; ++k) {
                const special::bernoulli_entry &en = tab.entry[(2 * k - tab.lo) / 2];
                const fx num = int_fx(tab.limbs + en.num_off, en.num_len, k % 2 == 0);
                SBN4_REQUIRE(en.den_len + 1 <= 64, "gamma: a denominator within its room");
                std::memcpy(den, tab.limbs + en.num_off + en.num_len, en.den_len * 8);
                const limb c = core::mul_1(den, den, en.den_len, limb(2 * k) * limb(2 * k - 1));
                size_t dn = en.den_len;
                if (c) den[dn++] = c;
                const fx ck = o.div(cz, num, int_fx(den, dn), ifloor(lk_of(k, s.p, s.lz, s.N)) - 2);
                coef[k] = store(store_limbs, at, ck);
            }
        }
    }
    // k >= K0: the float stream (docs/proofs/gamma-fn.md 3)
    if (s.K0 < s.N) {
        const uint64_t k1 = s.N - 1;
        auto lF = [&](uint64_t k) {   // log2 F_k, F_k = 2 (2k - 2)! / (2 pi)^2k
            int sg = 0;
            return 1.0 + (::lgamma_r(2.0 * double(k) - 1, &sg) - 2.0 * double(k) * ln2pi) / ln2;
        };
        const size_t Lq = s.Lq;
        // F_k1 = 2 (2k1 - 2)! / (2 pi)^(2 k1)
        limb *Fa = m.take(Lq), *Fb = m.take(Lq), *pa = m.take(2 * Lq), *pb = m.take(2 * Lq), *pt = m.take(2 * Lq + 4);
        fshape ft;   // (2 k1 - 2)! to relative Q + 64 bits by prime swing (proof 15), its frame above the takes
        fact_shape(ft, 2 * k1 - 2, s.Q + 64, true);
        limb *fz = m.take(ft.total), *w2 = m.take(1);
        fx F{Fa, 0, 0};
        {
            if constexpr (M) {
                m.used += ft.need;
            } else {
                frame_scope sc(e.stack);
                const fx f0 = fact_run(ft, e.stack, fz);
                const fx fac = trunc_view(f0, f0.e * 64 - s.Q - 64);
                // (2 pi)^(2 k1) = t2^k1, left to right, relative Q + 32
                fx R = copy_to(pa, trunc_view(t2, -s.Q - 64));
                const int hb = 63 - __builtin_clzll(k1);
                double lr = std::log2(39.47841760435743);
                limb *bufs[2] = {pa, pb};
                int cur = 0;
                for (int b = hb - 1; b >= 0; --b) {
                    lr *= 2;
                    R = o.mul(bufs[cur ^ 1], R, R, ifloor(lr) - s.Q - 32);
                    cur ^= 1;
                    if ((k1 >> b) & 1) {
                        lr += std::log2(39.47841760435743);
                        R = o.mul(bufs[cur ^ 1], R, t2, ifloor(lr) - s.Q - 32);
                        cur ^= 1;
                    }
                }
                const fx two = word_fx(w2, 2);
                const fx f2 = o.mul(pt, fac, two, ifloor(lF(k1) + std::log2(39.47841760435743) * double(k1)) - s.Q - 24);
                F = o.div(Fa, f2, R, ifloor(lF(k1)) - s.Q - 16);
            }
        }
        // the powers j^-2k (2 <= j <= jmax): mantissas of Rl limbs, entering where they first matter
        const uint64_t J = uint64_t(s.jmax) + 1;
        zpow *zp = reinterpret_cast<zpow *>(m.take((J + 2) * sizeof(zpow) / 8 + 1));
        size_t zroom = 0;
        for (uint64_t j = 2; j <= J; ++j) zroom += size_t(sbn4::algo::max(64.0, double(s.Q) - 2.0 * double(s.K0) * std::log2(double(j)) + 64) / 64) + 4;
        limb *zl = m.take(zroom);
        limb *pw1 = m.take(Lq + 2), *pw2 = m.take(Lq + 2), *pw3 = m.take(Lq + 4), *zs1 = m.take(Lq + 4), *zs2 = m.take(Lq + 4),
             *fzp = m.take(2 * Lq + 8), *ckz = m.take(Lq + 4), *dvz = m.take(1);
        if constexpr (!M) {
            size_t zat = 0, na = 0;
            uint64_t jn = 2;
            limb *Fbuf[2] = {Fa, Fb};
            int fc = 0;
            for (uint64_t k = k1;; --k) {
                // entering powers: 2k log2 j <= qbits(k) + 32
                while (jn <= J && 2.0 * double(k) * std::log2(double(jn)) <= qbits(s, k) + 32) {
                    const double Rb = sbn4::algo::max(64.0, double(s.Q) - 2.0 * double(s.K0) * std::log2(double(jn)) + 64);
                    const size_t Rl = size_t(Rb / 64) + 1;
                    // j^2k exactly (below 2^(Q + 32)), then its inverse on Rl limbs
                    limb *pw = pw1, *tmp = pw2;
                    size_t pn = 1;
                    pw[0] = 1;
                    {   // left to right: pw = j^(2k)
                        const uint64_t ex = 2 * k;
                        const int hb = 63 - __builtin_clzll(ex);
                        pw[0] = jn;
                        pn = 1;
                        for (int b = hb - 1; b >= 0; --b) {
                            (void)sbn4::mul(exec{e.stack}, pw3, pw, pn, pw, pn);
                            pn *= 2;
                            while (pn && !pw3[pn - 1]) --pn;
                            std::memcpy(pw, pw3, pn * 8);
                            if ((ex >> b) & 1) {
                                const limb c = core::mul_1(pw, pw, pn, jn);
                                if (c) pw[pn++] = c;
                            }
                        }
                        (void)tmp;
                    }
                    const fx pwf = int_fx(pw, pn);
                    limb ow = 1;
                    const fx one{&ow, 1, 1};
                    const int64_t top = -int64_t(std::floor(2.0 * double(k) * std::log2(double(jn))));   // 2^top >= j^-2k
                    const fx inv = o.div(pw3, one, pwf, top - int64_t(64 * Rl) - 8);
                    zpow &z = zp[na++];
                    z.j = jn, z.m = zl + zat, z.Rl = Rl;
                    z.n = size_t(fp::len(inv.ns));
                    std::memcpy(z.m, inv.d, z.n * 8);
                    z.e = 64 * (inv.e - int64_t(z.n));
                    if (z.n > Rl) {
                        const size_t d = z.n - Rl;
                        std::memmove(z.m, z.m + d, Rl * 8);
                        z.n = Rl, z.e += 64 * int64_t(d);
                    }
                    zat += Rl + 3;
                    ++jn;
                }
                // c_k = (-1)^(k+1) (F + F (zeta(2k) - 1)) on its grid
                const int64_t gk = ifloor(lk_of(k, s.p, s.lz, s.N)) - 2;
                fx ck = F;
                if (na) {
                    fx Z{nullptr, 0, 0};
                    limb *zb[2] = {zs1, zs2};
                    int zc = 0;
                    for (size_t i = 0; i < na; ++i) {
                        const zpow &z = zp[i];
                        const fx v{z.m, z.e / 64 + int64_t(z.n), uint64_t(z.n)};
                        if (!i) Z = v;
                        else {
                            Z = ops::add(zb[zc], Z, v, -int64_t(qbits(s, k)) - 24);
                            zc ^= 1;
                        }
                    }
                    const fx FZ = o.mul(fzp, F, Z, gk - 2);
                    ck = ops::add(ckz, F, FZ, gk - 1);
                }
                if (k % 2 == 0) ck.ns ^= fp::sign_bit;
                // (F itself rounded to the grid: the stored value)
                const fx cks = trunc_view(ck, gk);
                coef[k] = store(store_limbs, at, cks);
                if (k == s.K0) break;
                // next k: powers times j^2 (back to Rl limbs); F times (2 pi)^2 / ((2k - 2)(2k - 3))
                for (size_t i = 0; i < na; ++i) {
                    zpow &z = zp[i];
                    const limb c = core::mul_1(z.m, z.m, z.n, z.j * z.j);
                    if (c) z.m[z.n++] = c;
                    if (z.n > z.Rl) {
                        const size_t d = z.n - z.Rl;
                        std::memmove(z.m, z.m + d, z.Rl * 8);
                        z.n = z.Rl, z.e += 64 * int64_t(d);
                    }
                }
                const fx FT = o.mul(pt, F, t2, ifloor(lF(k) + 5.3) - s.Q - 8);
                const fx dv = word_fx(dvz, (2 * k - 2) * (2 * k - 3));
                F = o.div(Fbuf[fc ^ 1], FT, dv, ifloor(lF(k - 1)) - s.Q - 8);
                fc ^= 1;
            }
        }
    }
    (void)at;
    return o.ok;
}

// ---------------------------------------------------------------------------------------------------------------
// A call

struct call_shape {
    gamma_fn fn;
    double xv, lx, lres;   // x, log2 x, log2 |f(x)| (an estimate; the bound below adds a margin)
    int64_t pw;         // S's absolute bits (and rf's relative)
    uint64_t r, m, N;   // the shift, the block length, the terms
    double lz;
    size_t Lw;          // a working value's limbs
    bool zero;          // |f(x)| below 2^leps: z = 0
};

call_shape call_shape_of(const fx &x, int64_t leps, gamma_fn fn, uint64_t zmin) noexcept {
    call_shape c{};
    c.fn = fn;
    c.xv = xval(x);
    c.lx = l2fx(x);
    c.lres = fn == gamma_fn::digamma ? lres_psi_fx(x) : lres_of(fn, lg_pos(x));
    if (c.lres + 2 < double(leps)) {
        c.zero = true;
        return c;
    }
    c.pw = fn == gamma_fn::lgamma || fn == gamma_fn::digamma ? -leps + 12 : int64_t(std::ceil(c.lres - double(leps))) + 12;
    c.pw = sbn4::algo::max<int64_t>(c.pw, 16);
    c.r = c.xv < double(zmin) ? uint64_t(std::ceil(double(zmin) - c.xv)) : 0;
    const double zv = c.xv + double(c.r);
    c.lz = std::log2(zv);
    c.N = n_for(c.pw, c.lz);
    c.m = c.r ? sbn4::algo::max<uint64_t>(1, sbn4::algo::min<uint64_t>(48, uint64_t(std::sqrt(double(c.r))))) : 0;
    // (a working value's limbs: its relative bits plus the integer bits of S ~ log Gamma, not Gamma's exponent)
    c.Lw = size_t((double(c.pw) + 64 + sbn4::algo::max(0.0, c.lz) + std::log2(std::fabs(c.lres) * ln2 + c.lz + 2)) / 64) + 6;
    return c;
}

// rf block coefficients: prod_{t < mm} (x + c0 + t) = sum a_i x^i, a_i of cl limbs
size_t block_limbs(uint64_t mm, uint64_t c0) noexcept { return size_t(double(mm) * std::log2(double(c0 + mm + 1)) / 64) + 2; }

// rf(x~, r) = x~ (x~ + 1) ... (x~ + r - 1) by rectangular splitting (docs/proofs/gamma-fn.md 7): relative error below
// 2^-(pw + 15.2); blocks of mm = min(48, floor(sqrt r)) factors, each block's integer polynomial against x^0 .. x^mm (the
// powers on relative rb = pw + 16 + log2(blocks + 1) bits), every term positive; lrf: log2 of the product's upper bound.
// xv, lx: x~ as a double and log2 x~ (x~ > 0); Lw: a working value's limbs (the products' outputs take 2 Lw + 8)
template <bool M> fx rf_rect(mem<M> &m, ops &o, const fx &xt, double xv, double lx, uint64_t r, int64_t pw, size_t Lw0,
                             double &lrf) noexcept {
    fx RF{nullptr, 0, 0};
    lrf = 0;
    const size_t Lw = 2 * Lw0 + 8;
    const uint64_t mm = sbn4::algo::max<uint64_t>(1, sbn4::algo::min<uint64_t>(48, uint64_t(std::sqrt(double(r))))), nb = (r + mm - 1) / mm;
    const double rb = double(pw) + 16 + std::log2(double(nb) + 1);   // relative bits of every value here
    limb *pows = m.take(size_t(mm + 1) * Lw);
    const size_t cl = block_limbs(mm, r);
    limb *ac = m.take(size_t(mm + 1) * (cl + 1)), *tmpc = m.take(cl + 1);
    const size_t Lb = Lw + cl + 8;   // (a term a_i x^i: the short operand exact, cl + Lw limbs)
    limb *bs1 = m.take(Lb), *bs2 = m.take(Lb), *bt = m.take(Lb), *rf1 = m.take(Lb), *rf2 = m.take(Lb);
    if constexpr (!M) {
        fx P[49];
        limb ow = 1;
        P[0] = fx{&ow, 1, 1};
        P[1] = trunc_view(xt, ifloor(lx - rb) - 8);
        for (uint64_t i = 2; i <= mm; ++i) P[i] = o.mul(pows + i * Lw, P[i - 1], P[1], ifloor(double(i) * lx - rb) - 8);
        limb *rb2[2] = {rf1, rf2};
        int rc = 0;
        bool first = true;
        for (uint64_t j0 = 0; j0 < r; j0 += mm) {
            const uint64_t mb = sbn4::algo::min<uint64_t>(mm, r - j0);
            std::memset(ac, 0, size_t(mm + 1) * (cl + 1) * 8);
            ac[0] = 1;
            for (uint64_t t = 0; t < mb; ++t) {   // a(x) *= (x + j0 + t)
                const limb cc = j0 + t;
                for (uint64_t i = t + 1; i >= 1; --i) {
                    limb *ai = ac + i * (cl + 1), *aj = ac + (i - 1) * (cl + 1);
                    core::mul_1(tmpc, ai, cl + 1, cc);
                    core::add_n(ai, tmpc, aj, cl + 1);
                }
                core::mul_1(ac, ac, cl + 1, cc);
            }
            // the block's value: sum a_i x^i (every term positive), relative rb
            double lb = 0;   // log2 of the block's value (its grid's reference: a lower estimate would cost bits)
            for (uint64_t t = 0; t < mb; ++t) lb += j0 + t ? std::log2(xv + double(j0 + t)) : lx;
            lb += 1e-9 * double(mb) + 1e-6;   // (an upper bound: the per-block margins add up in lrf)
            fx sum{nullptr, 0, 0};
            limb *sb[2] = {bs1, bs2};
            int sc = 0;
            for (uint64_t i = 0; i <= mb; ++i) {
                const fx ai = int_fx(ac + i * (cl + 1), cl + 1);
                if (!fp::len(ai.ns)) continue;
                const fx tv = o.mul(bt, ai, P[i], ifloor(lb - rb) - 8);
                if (!fp::len(sum.ns)) sum = copy_to(sb[sc], tv), sc ^= 1;
                else {
                    sum = ops::add(sb[sc], sum, tv, ifloor(lb - rb) - 6);
                    sc ^= 1;
                }
            }
            lrf += lb;
            if (first) RF = copy_to(rb2[rc], sum), rc ^= 1, first = false;
            else {
                RF = o.mul(rb2[rc], RF, sum, ifloor(lrf - rb) - 4);
                rc ^= 1;
            }
        }
    }
    return RF;
}

// rf(x~, r) and its derivative by rectangular splitting (psi's shift, proof 14.3): each block B = sum a_i x^i and B' = sum
// i a_i x^(i-1) (every term positive) against the same powers; RF' <- RF' B + RF B', RF <- RF B. Relative bits rb = pw +
// 16 + log2(blocks + 1) + log2 H (H = RF' / RF = sum 1/(x + k) <= 2^lh). RF, RFd into the caller's names.
template <bool M> void rf_rect_jet(mem<M> &m, ops &o, const fx &xt, double xv, double lx, uint64_t r, int64_t pw, size_t Lw0,
                                   double lh, fx &RF, fx &RFd) noexcept {
    RF = RFd = fx{nullptr, 0, 0};
    const size_t Lw = 2 * Lw0 + 8;
    const uint64_t mm = sbn4::algo::max<uint64_t>(1, sbn4::algo::min<uint64_t>(48, uint64_t(std::sqrt(double(r))))), nb = (r + mm - 1) / mm;
    const double rb = double(pw) + 16 + std::log2(double(nb) + 1) + sbn4::algo::max(0.0, lh);
    limb *pows = m.take(size_t(mm + 1) * Lw);
    const size_t cl = block_limbs(mm, r);
    limb *ac = m.take(size_t(mm + 1) * (cl + 1)), *tmpc = m.take(cl + 1), *ic = m.take(cl + 2);
    const size_t Lb = Lw + cl + 8;
    limb *bs1 = m.take(Lb), *bs2 = m.take(Lb), *bt = m.take(Lb), *ds1 = m.take(Lb), *ds2 = m.take(Lb);
    limb *rf1 = m.take(Lb), *rf2 = m.take(Lb), *rd1 = m.take(Lb), *rd2 = m.take(Lb), *t1 = m.take(Lb), *t2 = m.take(Lb);
    if constexpr (!M) {
        fx P[49];
        limb ow = 1;
        P[0] = fx{&ow, 1, 1};
        P[1] = trunc_view(xt, ifloor(lx - rb) - 8);
        for (uint64_t i = 2; i <= mm; ++i) P[i] = o.mul(pows + i * Lw, P[i - 1], P[1], ifloor(double(i) * lx - rb) - 8);
        limb *rb2[2] = {rf1, rf2}, *rd2b[2] = {rd1, rd2};
        int rc = 0;
        bool first = true;
        double lrf = 0, lrfd = 0;
        for (uint64_t j0 = 0; j0 < r; j0 += mm) {
            const uint64_t mb = sbn4::algo::min<uint64_t>(mm, r - j0);
            std::memset(ac, 0, size_t(mm + 1) * (cl + 1) * 8);
            ac[0] = 1;
            for (uint64_t t = 0; t < mb; ++t) {
                const limb cc = j0 + t;
                for (uint64_t i = t + 1; i >= 1; --i) {
                    limb *ai = ac + i * (cl + 1), *aj = ac + (i - 1) * (cl + 1);
                    core::mul_1(tmpc, ai, cl + 1, cc);
                    core::add_n(ai, tmpc, aj, cl + 1);
                }
                core::mul_1(ac, ac, cl + 1, cc);
            }
            double lb = 0, hb = 0;   // log2 B (upper), B' / B = sum 1/(x + j0 + t)
            for (uint64_t t = 0; t < mb; ++t) {
                lb += j0 + t ? std::log2(xv + double(j0 + t)) : lx;
                hb += j0 + t ? 1.0 / (xv + double(j0 + t)) : std::exp2(sbn4::algo::min(-lx, 1000.0));
            }
            lb += 1e-9 * double(mb) + 1e-6;
            const double lbd = lb + std::log2(hb) + 1e-6;
            fx sum{nullptr, 0, 0}, sumd{nullptr, 0, 0};
            limb *sb[2] = {bs1, bs2}, *sd[2] = {ds1, ds2};
            int sc = 0, scd = 0;
            for (uint64_t i = 0; i <= mb; ++i) {
                const fx ai = int_fx(ac + i * (cl + 1), cl + 1);
                if (!fp::len(ai.ns)) continue;
                const fx tv = o.mul(bt, ai, P[i], ifloor(lb - rb) - 8);
                sum = fp::len(sum.ns) ? ops::add(sb[sc], sum, tv, ifloor(lb - rb) - 6) : copy_to(sb[sc], tv);
                sc ^= 1;
                if (i) {   // i a_i x^(i-1)
                    ic[cl + 1] = core::mul_1(ic, ac + i * (cl + 1), cl + 1, limb(i));
                    const fx tvd = o.mul(bt, int_fx(ic, cl + 2), P[i - 1], ifloor(lbd - rb) - 8);
                    sumd = fp::len(sumd.ns) ? ops::add(sd[scd], sumd, tvd, ifloor(lbd - rb) - 6) : copy_to(sd[scd], tvd);
                    scd ^= 1;
                }
            }
            if (first) {
                RF = copy_to(rb2[rc], sum), RFd = copy_to(rd2b[rc], sumd), rc ^= 1, first = false;
                lrf = lb, lrfd = lbd;
                continue;
            }
            const double lnew = lrf + lb, ldnew = std::log2(std::exp2(lrfd + lb - lnew) + std::exp2(lrf + lbd - lnew)) + lnew + 1e-6;
            const fx a1 = o.mul(t1, RFd, sum, ifloor(lrfd + lb - rb) - 6);
            const fx a2 = o.mul(t2, RF, sumd, ifloor(lrf + lbd - rb) - 6);
            RFd = ops::add(rd2b[rc], a1, a2, ifloor(ldnew - rb) - 4);
            RF = o.mul(rb2[rc], RF, sum, ifloor(lnew - rb) - 4);
            rc ^= 1;
            lrf = lnew, lrfd = ldnew;
        }
    }
}

// psi by Stirling (proof 14.3): z = x~ + r, psi(z) = log z - 1/(2z) - sum_{k=1}^{N-1} (2k - 1) c_k z^(-2k) (the remainder
// below (2N - 1) |c_N| z^-2N <= (2N / z) 2^-(pw + 8)), the sum by Horner in w = 1/z^2 on the coefficients (2k - 1) c_k
// (each step's grid lk + log2 z: its term's), psi(x) = psi(z) - sum_{k<r} 1/(x~ + k) (rf_rect_jet). Absolute: pw = -leps + 12.
template <bool M> bool run_psi(mem<M> &m, const exec &e, const call_shape &c, const gamma_ctx &g, const fx &x, int64_t leps,
                               fxr &out, limb *z) noexcept {
    ops o{e};
    o.kq = int64_t(c.Lw) + 4, o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const int64_t pw = c.pw;
    // x~: |psi'(x)| <= 1/x^2 + 2 (x > 0), so |x - x~| <= x 2^-keep with keep = pw + 8 + log2(1/x + 2x + 2)
    const double lt = c.lx < -500 ? -c.lx : std::log2(std::exp2(-c.lx) + 2 * std::exp2(sbn4::algo::min(c.lx, 500.0)) + 2);
    const int64_t xl = ifloor(c.lx - (double(pw) + 8 + lt));
    fx xt = M ? fx{nullptr, 0, 0} : trunc_view(x, xl);
    const size_t Lw = 2 * c.Lw + 8;
    limb *zz = m.take(Lw + 2), *rw = m.take(1), *wv = m.take(Lw), *z2 = m.take(Lw);
    limb *acc1 = m.take(Lw), *acc2 = m.take(Lw), *tm = m.take(Lw), *dk = m.take(Lw + 2), *tl = m.take(Lw);
    limb *lzv = m.take(Lw), *hz = m.take(Lw), *s1 = m.take(Lw + 2), *s2 = m.take(Lw + 2);
    fx Z{nullptr, 0, 0}, PZ{nullptr, 0, 0};
    if constexpr (!M) {
        Z = c.r ? ops::add(zz, xt, word_fx(rw, c.r), xl - 64) : xt;
        const uint64_t N = c.N;
        const fx Z2 = o.mul(z2, Z, Z, ifloor(2 * c.lz - double(pw)) - 16);
        limb ow = 1;
        const fx one{&ow, 1, 1};
        const fx W = o.div(wv, one, Z2, ifloor(lk_of(1, pw, c.lz, N) - 2 * c.lz) - 8);
        SBN4_REQUIRE(N <= g.n, "gamma: the context's terms cover the call");
        auto dcoef = [&](uint64_t k, int64_t grid) {   // (2k - 1) c_k on the grid (c_k cut 2 + log2(2k) bits finer)
            const fx ck = trunc_view(coef_fx(g, g.coef[k]), grid - 2 - int64_t(std::bit_width(2 * k)));
            const int64_t n = fp::len(ck.ns);
            dk[n] = core::mul_1(dk, ck.d, size_t(n), limb(2 * k - 1));
            int64_t nn = n + 1, ee = ck.e + 1;
            while (nn && !dk[nn - 1]) --nn, --ee;
            return fx{dk, ee, uint64_t(nn) | (ck.ns & fp::sign_bit)};
        };
        limb *ab[2] = {acc1, acc2};
        int ac = 0;
        fx acc = dcoef(N - 1, ifloor(lk_of(N - 1, pw, c.lz, N) + c.lz));
        acc = copy_to(ab[ac], acc), ac ^= 1;
        for (uint64_t k = N - 2; k >= 1; --k) {
            const int64_t lk = ifloor(lk_of(k, pw, c.lz, N) + c.lz);
            const fx t = o.mul(tm, W, acc, lk - 2);
            acc = ops::add(ab[ac], dcoef(k, lk), t, lk - 1);
            ac ^= 1;
            if (k == 1) break;
        }
        const fx T = o.mul(tl, W, acc, -pw - 10);
        const fx LZ = o.log(lzv, Z, -pw - 10);
        limb hw = limb(1) << 63;
        const fx half{&hw, 0, 1};
        const fx h = o.div(hz, half, Z, -pw - 10);
        PZ = ops::add(s1, LZ, h, -pw - 8, true);
        PZ = ops::add(s2, PZ, T, -pw - 8, true);
    }
    fx RF{nullptr, 0, 0}, RFd{nullptr, 0, 0};
    if (c.r) {
        const double hx = std::log(sbn4::algo::max(1.0, (c.xv + double(c.r)) / sbn4::algo::max(c.xv, 1e-300))) + std::exp2(sbn4::algo::min(-c.lx, 1000.0)) + 1;
        rf_rect_jet(m, o, xt, c.xv, c.lx, c.r, pw, c.Lw, std::log2(hx) + 1, RF, RFd);
    }
    limb *hk = m.take(2 * Lw + 8), *ez = m.take(2 * Lw + 8);
    if constexpr (!M) {
        fx res = PZ;
        if (c.r) {
            const fx H = o.div(hk, RFd, RF, -pw - 8);
            res = ops::add(ez, PZ, H, leps - 2, true);
        }
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

template <bool M> bool run_call(mem<M> &m, const exec &e, const call_shape &c, const gamma_ctx &g, const fx &x, int64_t leps,
                                fxr &out, limb *z) noexcept {
    ops o{e};
    o.kq = int64_t(c.Lw) + 4, o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const int64_t pw = c.pw;
    // x~ = x on the grid that keeps psi(x) dx within 2^-(pw + 6): relative pw + log2(x (1 + log2 x)) + 8
    const double keep = double(pw) + 8 + sbn4::algo::max(0.0, std::log2(sbn4::algo::max(c.xv, 1.0) * (1 + std::log2(sbn4::algo::max(c.xv, 2.0)))));
    const int64_t xl = ifloor(c.lx - keep);
    fx xt = M ? fx{nullptr, 0, 0} : trunc_view(x, xl);
    const size_t Lw = 2 * c.Lw + 8;   // (a product of two working values: up to the sum of their limbs)
    limb *zz = m.take(Lw + 2), *rw = m.take(1), *wv = m.take(Lw), *z2 = m.take(Lw);
    fx Z{nullptr, 0, 0};
    if constexpr (!M) {
        Z = c.r ? ops::add(zz, xt, word_fx(rw, c.r), xl - 64) : xt;   // exact (x~'s grid is above xl)
    }
    // the tail: Horner in w = 1/z^2, acc_k on 2^lk(k)
    limb *acc1 = m.take(Lw), *acc2 = m.take(Lw), *tm = m.take(Lw), *tl = m.take(Lw);
    fx tail{nullptr, 0, 0};
    if constexpr (!M) {
        const uint64_t N = c.N;
        const fx Z2 = o.mul(z2, Z, Z, ifloor(2 * c.lz - double(pw)) - 16);
        limb ow = 1;
        const fx one{&ow, 1, 1};
        const fx W = o.div(wv, one, Z2, ifloor(lk_of(1, pw, c.lz, N) - 2 * c.lz) - 8);
        SBN4_REQUIRE(N <= g.n, "gamma: the context's terms cover the call");
        limb *ab[2] = {acc1, acc2};
        int ac = 0;
        fx acc = coef_fx(g, g.coef[N - 1]);
        for (uint64_t k = N - 2; k >= 1; --k) {
            const int64_t lk = ifloor(lk_of(k, pw, c.lz, N));
            const fx t = o.mul(tm, W, acc, lk - 2);
            acc = ops::add(ab[ac], trunc_view(coef_fx(g, g.coef[k]), lk - 2), t, lk - 1);
            ac ^= 1;
            if (k == 1) break;
        }
        tail = o.div(tl, acc, Z, -pw - 10);
    }
    // S = (z - 1/2) log z - z + log sqrt(2 pi) + tail
    limb *lzv = m.take(Lw), *zh = m.take(Lw + 2), *t1 = m.take(Lw + 2), *s1 = m.take(Lw + 2), *s2 = m.take(Lw + 2), *s3 = m.take(Lw + 2);
    fx S{nullptr, 0, 0};
    if constexpr (!M) {
        const fx LZ = o.log(lzv, Z, ifloor(-double(pw) - c.lz) - 10);
        limb hw = limb(1) << 63;
        const fx half{&hw, 0, 1};
        const fx ZH = ops::add(zh, Z, half, xl - 64, true);
        const fx T1 = o.mul(t1, ZH, LZ, -pw - 8);
        S = ops::add(s1, T1, Z, -pw - 8, true);
        S = ops::add(s2, S, trunc_view(coef_fx(g, g.ls), -pw - 12), -pw - 8);
        S = ops::add(s3, S, tail, -pw - 8);
    }
    // rf(x~, r) by rectangular splitting
    fx RF{nullptr, 0, 0};
    double lrf = 0;
    if (c.r) RF = rf_rect(m, o, xt, c.xv, c.lx, c.r, pw, c.Lw, lrf);
    // the result
    limb *ez = m.take(2 * Lw + 8), *lrz = m.take(2 * Lw + 8);
    if constexpr (!M) {
        fx res{nullptr, 0, 0};
        if (c.fn == gamma_fn::lgamma) {
            if (c.r) {
                const fx LR = o.log(lrz, RF, leps - 4);
                res = ops::add(ez, S, LR, leps - 2, true);
            } else {
                res = trunc_view(S, leps - 1);
            }
            const fx t = trunc_view(res, leps - 1);
            std::memcpy(z, t.d, size_t(fp::len(t.ns)) * 8);
            out = fxr{t.e, t.ns};
        } else {   // Gamma = exp(S) / rf, 1 / Gamma = rf exp(-S): into ez on leps - 2, then cut to the grid of leps - 1
            fx Sx = trunc_view(S, -pw - 6);
            const bool inv = c.fn == gamma_fn::rgamma;
            if (inv) Sx.ns ^= fp::sign_bit;
            fx res2{nullptr, 0, 0};
            if (c.r) {
                const fx Y = o.exp(lrz, Sx, ifloor(c.lres + (inv ? -lrf : lrf)) - pw - 6);
                res2 = inv ? o.mul(ez, Y, RF, leps - 2) : o.div(ez, Y, RF, leps - 2);
            } else {
                res2 = o.exp(ez, Sx, leps - 2);
            }
            const fx t = trunc_view(res2, leps - 1);
            std::memcpy(z, t.d, size_t(fp::len(t.ns)) * 8);
            out = fxr{t.e, t.ns};
        }
    }
    (void)lrz;
    return o.ok;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

namespace {
// the context's plan; once: for one call (its own shift, plan.reserved bit 0)
status ctx_query(int64_t p, const gamma_limits &lim, gamma_ctx_plan &pl, bool once) noexcept {
    std::memset(&pl, 0, sizeof pl);
    if (p < 1 || p > gamma_max_p) return status{code::unsupported, subject::size_limit, gamma_limit_p, 0};
    const unsigned threads = sbn4::algo::max(1u, lim.threads);
    const ctx_shape s = ctx_shape_of(p, threads, once);
    pl.p = p, pl.zmin = s.zmin, pl.n = s.N, pl.k0 = s.K0, pl.threads = threads, pl.reserved = once ? 1 : 0;
    pl.limbs = s.coef_limbs;
    pl.storage_bytes = (s.N + 1) * sizeof(gamma_coef) + pl.limbs * 8;
    mem<true> m;
    frame df;
    exec dummy{df};
    gamma_coef ls{}, pis{}, egs{};
    if (!build_ctx(m, dummy, s, threads, nullptr, nullptr, ls, pis, egs))
        return status{code::unsupported, subject::size_limit, gamma_limit_p, 0};
    pl.frame_bytes = m.used + m.const_frame + sbn4::algo::max<uint64_t>(sub_frame(int64_t(s.Lq) + 4, threads), s.bern_frame) +
                     sub_frame(int64_t(s.Lp) + 4, threads);
    if (lim.memory_bytes && pl.frame_bytes > lim.memory_bytes) return status{code::insufficient, subject::memory_bytes, 0, pl.frame_bytes};
    return status{};
}
}  // namespace

status gamma_ctx_query(int64_t p, const gamma_limits &lim, gamma_ctx_plan &pl) noexcept { return ctx_query(p, lim, pl, false); }

status gamma_ctx_execute(const gamma_ctx_plan &pl, const exec &e, void *storage, gamma_ctx &out) noexcept {
    gamma_coef *coef = static_cast<gamma_coef *>(storage);
    limb *limbs = reinterpret_cast<limb *>(coef + pl.n + 1);
    const ctx_shape s = ctx_shape_of(pl.p, pl.threads, (pl.reserved & 1) != 0);
    std::memset(coef, 0, (pl.n + 1) * sizeof(gamma_coef));
    frame_scope sc(e.stack);
    mem<false> m{e.stack};
    gamma_coef ls{}, pis{}, egs{};
    if (!build_ctx(m, e, s, pl.threads, limbs, coef, ls, pis, egs)) return status{code::insufficient, subject::memory_bytes, 0, pl.frame_bytes};
    out = gamma_ctx{pl.p, pl.zmin, pl.n, coef, limbs, ls, pis, egs};
    return status{};
}
