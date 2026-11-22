// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of special/gamma.cpp's translation unit, included there at its place inside the file's anonymous namespace (not
// a header of its own: it uses what the file and the parts before it define). The low-memory route (no Bernoulli
// numbers; docs/proofs/gamma-fn.md 12). Before it: special/gamma_table.inc; after it: special/gamma_int.inc.

// ---------------------------------------------------------------------------------------------------------------
// The low-memory route (docs/proofs/gamma-fn.md 12; bench/runs/2026-11-09_lowmem): no Bernoulli numbers, O(m p) bits.
// Gamma(x) = gamma(x, N) + Gamma(x, N) with Gamma(x, N) below 2^-(pw + 6) Gamma(x); gamma(x, N) = N^x e^-N S, S = sum_{k<K}
// N^k / (x (x + 1) ... (x + k)) = U_1 / x, U_j = 1 + N U_(j+1) / (x + j) as P_j / Q_j, m steps a block: (P, Q) <- [[N^m,
// A(x)], [0, B(x)]] (P, Q), B = prod (x + j0 + i), A = sum_i N^i prod_{l >= i} (x + j0 + l) (exact integers, every term
// positive), evaluated against fixed-point powers of x.

inline constexpr int ig_m = 8;   // the block length (the probe: 4 .. 8 best; the block polynomials cost O(m^2) a block)

struct ig_shape {
    bool use = false, zero = false;
    double xv = 0, lx = 0, lres = 0;
    int64_t pw = 0, wp = 0;   // the result's relative bits; P's and Q's
    uint64_t N = 0, K = 0;
    int64_t F = 0;            // the powers' fraction bits (a multiple of 64)
    size_t lv = 0, cl = 0;    // a power's limbs (fraction and integer); a coefficient's
    size_t Lw = 0;            // a working value's limbs
    int64_t xl = 0;           // x~'s grid
};

// x > 0 within the route's range (x <= max(4 pw, 4096): N >= 2x + 2 sets the cost)
ig_shape ig_shape_of(const fx &x, int64_t leps, gamma_fn fn) noexcept {
    ig_shape c;
    if (fn == gamma_fn::digamma) return c;   // (no low-memory route for psi yet)
    c.xv = xval(x);
    c.lx = l2fx(x);
    c.lres = lres_of(fn, lg_pos(x));
    if (c.lres + 2 < double(leps)) return c.use = true, c.zero = true, c;
    c.pw = sbn4::algo::max<int64_t>(16, fn == gamma_fn::lgamma ? -leps + 12 : int64_t(std::ceil(c.lres - double(leps))) + 12);
    if (c.xv > sbn4::algo::max(4.0 * double(c.pw), 4096.0)) return c;
    const double xv = c.xv, lgx = (c.lx < -60 ? -c.lx * ln2 : ::lgamma(sbn4::algo::max(xv, 1e-300))) - 0.01;   // ln Gamma(x), lower
    // N: Gamma(x, N) <= N^(x-1) e^-N max(1, 1 / (1 - (x-1)/N)) below 2^-(pw + 6) Gamma(x)
    auto tail_n = [&](double N) {
        const double t = (xv - 1) * std::log(N) - N - (xv > 1 ? std::log1p(-(xv - 1) / N) : 0.0);
        return t - lgx <= -(double(c.pw) + 6) * ln2 - 1.0;
    };
    double N = sbn4::algo::max(std::ceil(2 * xv) + 2, std::floor(double(c.pw) * ln2));
    while (!tail_n(N)) N += 1 + std::floor(N / 64);
    c.N = uint64_t(N);
    // K: sum_{k >= K} t_k <= t_K / (1 - N / (x + K + 1)) below 2^-(pw + 6) S, S >= Gamma(x) e^N N^-x / 2, ln t_K = K ln N -
    // ln Gamma(x + K + 1) + ln Gamma(x)
    const double lS = lgx + N - xv * std::log(N) - ln2;
    auto tail_k = [&](double K) {
        const double lt = K * std::log(N) - ::lgamma(xv + K + 1) + (lgx + 0.02) - std::log1p(-N / (xv + K + 1));
        return lt <= lS - (double(c.pw) + 6) * ln2 - 1.0;
    };
    double lo = N + 1, hi = 2 * N + 64;
    while (!tail_k(hi)) hi *= 2;
    while (hi - lo > 1) {
        const double mid = std::floor((lo + hi) / 2);
        (tail_k(mid) ? hi : lo) = mid;
    }
    c.K = uint64_t(hi);
    c.wp = c.pw + int64_t(std::ceil(std::log2(double(c.K) / ig_m + 2))) + 16;
    c.F = 64 * ((c.wp + 64 + 63) / 64);
    c.lv = size_t(c.F / 64) + size_t(sbn4::algo::max(0.0, double(ig_m) * std::log2(xv + 1)) / 64) + 2;
    c.cl = size_t((double(ig_m) * std::log2(2.0 * (N + double(c.K) + ig_m)) + 8) / 64) + 2;
    c.Lw = size_t((double(c.wp) + 64 + std::log2(N + 2) + 32) / 64) + 6;
    // x~ = x on the grid keeping psi(x) dx within 2^-(pw + 8) (relative): keep = pw + 8 + log2(max(x, 1) (1 + log2 max(x, 2)))
    const double keep = double(c.pw) + 8 + sbn4::algo::max(0.0, std::log2(sbn4::algo::max(xv, 1.0) * (1 + std::log2(sbn4::algo::max(xv, 2.0)))));
    c.xl = ifloor(c.lx - keep);
    c.use = true;
    return c;
}

template <bool M> bool run_ig(mem<M> &m, const exec &e, const ig_shape &c, const fx &x, int64_t leps, gamma_fn fn,
                              fxr &out, limb *z) noexcept {
    ops o{e};
    o.kq = int64_t(c.Lw) + 4, o.pa = m.take(size_t(o.kq) + 2), o.pb = m.take(size_t(o.kq) + 2);
    const size_t Lw = 2 * c.Lw + 8, lv = c.lv, cl = c.cl, FL = size_t(c.F / 64);
    const fx xt = M ? fx{nullptr, 0, 0} : trunc_view(x, c.xl);
    // the powers V_i = floor(x~^i 2^F), i <= m (lv limbs each), the block's integers, the sums
    limb *V = m.take(size_t(ig_m + 1) * lv), *pr = m.take(2 * lv + 2);
    limb *ca = m.take(cl), *cA = m.take(size_t(ig_m + 2) * cl), *cB = m.take(size_t(ig_m + 2) * cl), *ct = m.take(cl + 1);
    limb *acc = m.take(lv + cl + 2), *tp = m.take(lv + cl + 2);
    limb *Ab = m.take(lv + cl + 2), *Bb = m.take(lv + cl + 2);
    limb *P1 = m.take(Lw), *P2 = m.take(Lw), *Q1 = m.take(Lw), *Q2 = m.take(Lw), *T1 = m.take(Lw), *T2 = m.take(Lw);
    limb *aw = m.take(cl + 1);
    if constexpr (!M) {
        std::memset(V, 0, size_t(ig_m + 1) * lv * 8);
        V[FL] = 1;   // 2^F
        {   // floor(x~ 2^F): x~'s limbs at positions >= -FL
            const int64_t n = fp::len(xt.ns), lo = xt.e - n;   // its lowest limb's position
            for (int64_t i = 0; i < n; ++i) {
                const int64_t pos = lo + i;
                if (pos >= -int64_t(FL) && pos < int64_t(lv) - int64_t(FL)) V[lv + size_t(pos + int64_t(FL))] = xt.d[i];
            }
        }
        for (int i = 2; i <= ig_m; ++i) {   // V_i = floor(V_(i-1) V_1 / 2^F)
            core::mul_basecase(pr, V + size_t(i - 1) * lv, lv, V + lv, lv);
            std::memcpy(V + size_t(i) * lv, pr + FL, lv * 8);
        }
    }
    fx P{nullptr, 0, 0}, Q{nullptr, 0, 0};
    limb one_l = 1;
    if constexpr (!M) P = fx{&one_l, 1, 1}, Q = fx{&one_l, 1, 1};
    // a coefficient vector's value against the powers: sum c_i V_i (on 2^-F) as an fx in dst
    auto eval = [&](limb *dst, const limb *cv, int deg) -> fx {
        std::memset(acc, 0, (lv + cl + 2) * 8);
        for (int i = 0; i <= deg; ++i) {
            const limb *ci = cv + size_t(i) * cl;
            size_t n = cl;
            while (n && !ci[n - 1]) --n;
            if (!n) continue;
            core::mul_basecase(tp, V + size_t(i) * lv, lv, ci, n);
            const limb cy = core::add_n(acc, acc, tp, lv + n);
            core::add_1(acc + lv + n, cl + 2 - n, cy);
        }
        size_t n = lv + cl + 2;
        while (n && !acc[n - 1]) --n;
        std::memcpy(dst, acc, n * 8);
        return fx{dst, int64_t(n) - int64_t(FL), uint64_t(n)};
    };
    if constexpr (!M) {
        limb *pb[2] = {P1, P2}, *qb[2] = {Q1, Q2};
        int pc = 0;
        const int64_t wp = c.wp;
        auto top = [](const fx &v) { const int64_t n = fp::len(v.ns); return 64 * v.e - __builtin_clzll(v.d[n - 1]); };
        for (uint64_t jtop = c.K - 1; jtop >= 1;) {
            const uint64_t j0 = jtop >= uint64_t(ig_m) ? jtop - ig_m + 1 : 1;
            const int mb = int(jtop - j0 + 1);
            std::memset(ca, 0, cl * 8), std::memset(cA, 0, size_t(ig_m + 2) * cl * 8), std::memset(cB, 0, size_t(ig_m + 2) * cl * 8);
            ca[0] = 1, cB[0] = 1;
            for (int t = 0; t < mb; ++t) {   // A <- (a + A) (y + j), B <- B (y + j), a <- a N
                const limb j = limb(j0) + limb(t);
                core::add_n(cA, cA, ca, cl);
                for (int i = t + 1; i >= 1; --i) {
                    limb *ai = cA + size_t(i) * cl, *aj = cA + size_t(i - 1) * cl;
                    core::mul_1(ct, ai, cl, j);
                    core::add_n(ai, ct, aj, cl);
                    limb *bi = cB + size_t(i) * cl, *bj = cB + size_t(i - 1) * cl;
                    core::mul_1(ct, bi, cl, j);
                    core::add_n(bi, ct, bj, cl);
                }
                core::mul_1(cA, cA, cl, j);
                core::mul_1(cB, cB, cl, j);
                core::mul_1(ca, ca, cl, limb(c.N));
            }
            const fx Av = eval(Ab, cA, mb), Bv = eval(Bb, cB, mb);
            std::memcpy(aw, ca, cl * 8);
            const fx af = int_fx(aw, cl);
            const fx t1 = o.mul(T1, Av, Q, top(Av) + top(Q) - wp);
            const fx t2 = o.mul(T2, af, P, top(af) + top(P) - wp);
            P = ops::add(pb[pc], t1, t2, sbn4::algo::max(top(t1), top(t2)) - wp);
            Q = o.mul(qb[pc], Bv, Q, top(Bv) + top(Q) - wp);
            pc ^= 1;
            jtop = j0 - 1;
            if (!jtop) break;
        }
    }
    // U = P / Q, S = U / x~, E = x~ ln N - N; Gamma = exp(E) S, 1/Gamma = exp(-E) / S, log Gamma = E + log S
    limb *Ub = m.take(Lw), *Sb = m.take(Lw), *Lb = m.take(Lw), *Xb = m.take(Lw), *Eb = m.take(Lw + 2), *Yb = m.take(Lw), *nw = m.take(1);
    limb *ez = m.take(2 * Lw + 8);
    if constexpr (!M) {
        const int64_t wp = c.wp;
        auto top = [](const fx &v) { const int64_t n = fp::len(v.ns); return 64 * v.e - __builtin_clzll(v.d[n - 1]); };
        const fx U = o.div(Ub, P, Q, top(P) - top(Q) + 1 - wp);
        const fx S = o.div(Sb, U, xt, top(U) - top(xt) + 1 - wp);
        const fx Nf = word_fx(nw, c.N);
        const int64_t lgrid = -wp - 8 - int64_t(std::ceil(std::log2(c.xv + 2)));
        const fx lnN = o.log(Lb, Nf, lgrid);
        const fx xln = o.mul(Xb, xt, lnN, -wp - 8);
        const fx E = ops::add(Eb, xln, Nf, -wp - 8, true);
        const double le = (c.xv * std::log(double(c.N)) - double(c.N)) / ln2;   // E / ln 2 (an estimate)
        fx res{nullptr, 0, 0};
        if (fn == gamma_fn::lgamma) {
            const fx LS = o.log(Yb, S, leps - 4);
            res = ops::add(ez, trunc_view(E, leps - 4), LS, leps - 2);
        } else if (fn == gamma_fn::gamma) {
            const fx Y = o.exp(Yb, E, ifloor(le) - wp - 4);
            res = o.mul(ez, Y, S, leps - 2);
        } else {
            fx En = E;
            if (fp::len(En.ns)) En.ns ^= fp::sign_bit;
            const fx Y = o.exp(Yb, En, ifloor(-le) - wp - 4);
            res = o.div(ez, Y, S, leps - 2);
        }
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

uint64_t ig_frame(const ig_shape &c, const fx &x, int64_t leps, gamma_fn fn) noexcept {
    if (!c.use) return UINT64_MAX / 4;
    if (c.zero) return 0;
    mem<true> m;
    frame df;
    exec dummy{df};
    fxr o{0, 0};
    run_ig(m, dummy, c, x, leps, fn, o, nullptr);
    return m.used + sub_frame(int64_t(c.Lw) + 4, 1);
}
