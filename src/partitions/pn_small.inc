// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of partitions/pn.cpp's translation unit (p(n) by the Hardy-Ramanujan-Rademacher series; partitions/pn.hpp,
// docs/design/partitions.md, docs/proofs/partitions.md), included there at its place inside the file's anonymous
// namespace (not a header of its own: it uses what the file and the parts before it define). Phase C, one small term in
// fp with the kernels inline (proofs 4), and the ranks' phase C. Before it: partitions/pn_big.inc; after it: the run
// and its meter in partitions/pn.cpp.

// ---------------------------------------------------------------------------------------------------------------
// Phase C: one small term in fp with the kernels inline (proofs 4: every call at most fp_inline_max limbs, no frame)

// The fp operations take nonzero inputs; a value rounded to zero (|value| < 2^leps of its own call) makes the product
// zero and the sum the other term, with the errors the analysis already counts
constexpr bool zero(const fx &x) noexcept { return !fp::len(x.ns); }
struct small_ctx {
    const exec &e;
    size_t cap;   // a take's limbs at most (the rank frame's bound)
    limb *take(int64_t n) const noexcept {
        SBN4_REQUIRE(n >= 0 && size_t(n) <= cap, "pn: a phase C value within the bound");
        return e.stack.take<limb>(size_t(n));
    }
};
inline void inline_only(int64_t k) noexcept {
    SBN4_REQUIRE(k <= plan::fp_inline_max, "pn: a phase C call inline");
    (void)k;
}
fx mul0(const small_ctx &s, const fx &a, const fx &b, int64_t leps) noexcept {
    if (zero(a) || zero(b)) return fx{a.d, 0, 0};
    const int64_t k = fp::mul_need(a, b, leps);
    inline_only(fp::mul_shape(a, b, leps).k);
    limb *z = s.take(k + 1);
    fxr r;
    must(fp::mul(s.e, r, z, a, b, leps));
    return fx{z, r.e, r.ns};
}
fx add0(const small_ctx &s, const fx &a, const fx &b, int64_t leps, bool subtract) noexcept {
    if (zero(b)) return a;
    if (zero(a)) return subtract ? fx{b.d, b.e, b.ns ^ (fp::len(b.ns) ? fp::sign_bit : 0)} : b;
    limb *z = s.take(fp::addsub_need(a, b, leps) + 1);
    const fxr r = subtract ? core::fp::sub(z, a, b, leps) : core::fp::add(z, a, b, leps);
    return fx{z, r.e, r.ns};
}

void small_term(const shared &S, const exec &ex, size_t cap, uint64_t k, const nt::hrr_value &hv, limb *pos, limb *neg,
                uint64_t acc_limbs) noexcept {
    frame &st = ex.stack;
    frame_scope scope(st);
    const small_ctx sc{ex, cap};
    const double xd = S.v.Cd / double(k);
    const double L2 = log2_bound(S.v, k, hv.twos, hv.r3, hv.r2);
    const double lm2 = double(hv.twos) + S.v.log2g[hv.r3][hv.r2] + 1.0;   // log2 M, rounded up
    const int64_t T = S.T, L = int64_t(std::ceil(L2)), lm = int64_t(std::ceil(lm2));
    const int64_t lx = T - L - 1, lE = T - lm - 2, ly = T - L - 1;
    const int64_t lk = 64 - __builtin_clzll(k);   // 2^(lk - 1) <= k < 2^lk
    limb kw = k;
    const fx kf{&kw, 1, 1};
    // x = C / k within 2^lx
    const fx Ct = trunc(S.C_fx(), lx - 2 + lk);
    inline_only(fp::div_need(Ct, kf, lx - 1));
    limb *zx = sc.take(fp::div_need(Ct, kf, lx - 1) + 1);
    fxr rx;
    must(fp::div(ex, rx, zx, Ct, kf, lx - 1));
    const fx x{zx, rx.e, rx.ns};
    // E = exp(x) within 2^lE
    inline_only(fp::exp_need(x, lE));
    limb *zE = sc.take(fp::exp_need(x, lE) + 1);
    fxr rE;
    must(fp::exp(ex, rE, zE, x, lE));
    const fx E{zE, rE.e, rE.ns};
    // y = k (1 / C) within 2^(ly - 1); w = 1 - y within 2^ly
    const fx Cit = trunc(S.Ci_fx(), ly - 2 - lk);
    const fx y = mul0(sc, Cit, kf, ly - 2);
    static const limb one_w = 1;
    const fx one{&one_w, 1, 1};
    const fx w = add0(sc, one, y, ly - 1, true);
    // V = E w (+ exp(-x) (1 + y) where it matters) within 2^lE each: V = 2 U
    fx V = mul0(sc, E, w, lE);
    if (lm2 - xd / ln2 + std::log2(1.0 + 1.0 / xd) + 1.0 > double(T - 3)) {
        const fx xn{x.d, x.e, x.ns ^ fp::sign_bit};
        inline_only(fp::exp_need(xn, lE));
        limb *zF = sc.take(fp::exp_need(xn, lE) + 1);
        fxr rF;
        must(fp::exp(ex, rF, zF, xn, lE));
        const fx F{zF, rF.e, rF.ns};
        const fx w2 = add0(sc, one, y, ly - 1, false);
        const fx F2 = mul0(sc, F, w2, lE);
        V = add0(sc, V, F2, lE, false);
    }
    // P = prod cos(pi a / b) within 2^(lc + ceil(log2 (count + 1)))
    fx Z = V;
    if (hv.count) {
        int64_t lc = T - L - 1;
        for (unsigned c = hv.count + 1; c > 1; c = (c + 1) / 2) --lc;
        const fx pit = trunc(S.pi_fx(), lc - 4);
        fx P{nullptr, 0, 0};
        for (unsigned i = 0; i < hv.count; ++i) {
            const uint64_t a = hv.angle[i].num, b = hv.angle[i].den;
            fx cv;
            const int64_t fz = (2 - (lc - 1) + 63) / 64;   // cospi within 2 B^-fz <= 2^(lc - 1)
            if (fz >= cospi_min_limbs(b) && b < (uint64_t(1) << 40)) {
                limb *zc = sc.take(fz);
                ctx<false> cc{ex, 1};
                cospi_run<false>(cc, zc, size_t(fz), S.pi_fx(), a, b);
                cv = view(zc, size_t(fz), 0);
            } else {
                const bool use_cos = 4 * a <= b;   // else cos(pi a / b) = sin(pi (b - 2a) / 2b)
                limb nw = use_cos ? a : b - 2 * a, dw = use_cos ? b : 2 * b;
                const fx nf{&nw, 1, 1}, df{&dw, 1, 1};
                const int64_t ld = 64 - __builtin_clzll(dw);
                const fx t1 = mul0(sc, pit, nf, lc - 4 + ld);
                fx th{t1.d, 0, 0};
                if (!zero(t1)) {
                    inline_only(fp::div_need(t1, df, lc - 4));
                    limb *zth = sc.take(fp::div_need(t1, df, lc - 4) + 1);
                    fxr rth;
                    must(fp::div(ex, rth, zth, t1, df, lc - 4));
                    th = fx{zth, rth.e, rth.ns};
                }
                if (zero(th)) {   // theta < 2^(lc - 3): sin theta within 2^(lc - 3) of 0, cos theta within theta^2 / 2 of 1
                    static const limb one_c = 1;
                    cv = use_cos ? fx{&one_c, 1, 1} : fx{th.d, 0, 0};
                } else {
                    const int64_t kc = use_cos ? fp::cos_need(th, lc - 2) : fp::sin_need(th, lc - 2);
                    inline_only(kc);
                    limb *zc = sc.take(kc + 1);
                    fxr rc;
                    must(use_cos ? fp::cos(ex, rc, zc, th, lc - 2) : fp::sin(ex, rc, zc, th, lc - 2));
                    cv = fx{zc, rc.e, rc.ns};
                }
            }
            P = i ? mul0(sc, P, cv, lc - 1) : cv;
        }
        Z = mul0(sc, P, V, lE);
    }
    // t' = q R Z within 2^(T - 1 - twos + r2); t = sign 2^(twos - r2 - 1) t' (V = 2 U)
    const fx G = view(S.Gs[hv.r3][hv.r2], S.fqs, 0);
    const int64_t lt = T - 1 - int64_t(hv.twos) + int64_t(hv.r2);
    const fx t = mul0(sc, G, Z, lt);
    if (zero(t)) return;
    const int64_t s = S.e + int64_t(hv.twos) - int64_t(hv.r2) - 1;
    limb *r = sc.take(fp::len(t.ns) + (s > 0 ? s / 64 : 0) + 3);
    const uint64_t rn = round_scaled(r, t, s);
    const bool negative = (hv.sign < 0) != bool(t.ns & fp::sign_bit);
    acc_add(negative ? neg : pos, acc_limbs, r, rn);
}

// phase C's rank frame: 80 takes of at most wc + 8 limbs (the small term's), cospi's frame for fz <= wc + 2
constexpr size_t small_cap(int64_t wc) noexcept { return size_t(wc + 8); }
uint64_t rank_frame_of(int64_t wc) noexcept {
    return 80 * (small_cap(wc) * 8 + 63) + cospi_frame_bound(size_t(wc + 2), 1);
}

// phase C: the ranks' shared state
struct phase_c {
    const shared *S;
    const pn_plan *P;
    mid_mode mid;               // the mid terms' slot
    const nt::poly_sieve_plan *sp;
    nt::poly_roots roots;
    uint8_t *rank_mem;          // per rank: frame, accumulators, cursor
    uint64_t rank_stride;
    std::atomic<uint64_t> next;
    std::atomic<uint64_t> nonzero;
    nt::hrr_roots rt;           // sqrt(1 - 24 n) mod the primes to rt.pmax (hrr_roots_fill)
    pn_dconst dc;               // the double terms' shared values
    double dmax;                // a small term with its bound lambda <= dmax (T + pn_double_bits) in doubles
};
#if defined(PN_SWITCHES)   // (measurement builds: PN_DOUBLE_BITS=-10000 turns the double terms off)
inline int64_t pn_dbits() noexcept {
    static const int64_t v = std::getenv("PN_DOUBLE_BITS") ? std::atoll(std::getenv("PN_DOUBLE_BITS")) : pn_double_bits;
    return v;
}
#define PN_DOUBLE_BITS (pn_dbits())
#else
#define PN_DOUBLE_BITS pn_double_bits
#endif
// the double terms' values of one n (docs/proofs/partitions.md 4d): C's top two limbs, q R's top two
pn_dconst dconst_of(const shared &S) noexcept {
    pn_dconst D;
    pn_split(S.C[S.fc], S.fc ? S.C[S.fc - 1] : 0, -64, D.Ch, D.Cl);
    for (int r3 = 0; r3 < 2; ++r3)
        for (int r2 = 0; r2 < 2; ++r2) {
            const limb *g = S.Gs[r3][r2];
            int64_t h = int64_t(S.fqs) - 1;
            while (h > 0 && !g[h]) --h;
            double lo;
            pn_split(g[h], h ? g[h - 1] : 0, 64 * (h - 1 - int64_t(S.fqs)), D.G[r3][r2], lo);
        }
    return D;
}
// the double terms' sums (each round(t 2^e) < 2^40), into the rank's accumulators at a chunk's end
struct dsums {
    unsigned __int128 pos = 0, neg = 0;
    void flush(limb *P, limb *N, uint64_t acc_limbs) noexcept {
        const limb a[2] = {limb(pos), limb(pos >> 64)}, b[2] = {limb(neg), limb(neg >> 64)};
        acc_add(P, acc_limbs, a, 2);
        acc_add(N, acc_limbs, b, 2);
        pos = neg = 0;
    }
};
// a small term: in doubles where its bound allows (round(t' 2^s) exactly: < 2^40), else small_term
inline void small_any(const phase_c &C, const exec &ex, size_t cap, uint64_t k, const nt::hrr_value &hv, limb *pos,
                      limb *neg, uint64_t acc_limbs, dsums &ds) noexcept {
    const shared &S = *C.S;
    if (log2_bound(S.v, k, hv.twos, hv.r3, hv.r2) <= C.dmax) {
        const double t = pn_double_term(C.dc, k, hv);
        const uint64_t r = uint64_t(std::llrint(t * pn_pow2(S.e + int64_t(hv.twos) - int64_t(hv.r2) - 1)));
        (hv.sign < 0 ? ds.neg : ds.pos) += r;
        return;
    }
    small_term(S, ex, cap, k, hv, pos, neg, acc_limbs);
}
// the roots' table: the primes to min(N, pn_root_max), filled in slices on the ranks before phase C (docs/design/
// partitions.md 4.6); a larger prime's root (at most one per k past sqrt N) by sqrtmod as before
constexpr uint64_t pn_root_max = uint64_t(1) << 22;
constexpr uint64_t root_entries(uint64_t N) noexcept { return std::min(N, pn_root_max) / 2 + 1; }
struct roots_job {
    uint32_t *root;
    uint64_t entries;
    u128 n;
};
void roots_rank(void *ctx_, unsigned rank, unsigned width) {
    const roots_job &J = *static_cast<const roots_job *>(ctx_);
    nt::hrr_roots_fill(J.root, J.entries * rank / width, J.entries * (rank + 1) / width, J.n);
}

uint64_t rank_stride_of(const pn_plan &p) noexcept {
    return (p.rank_frame + 2 * 8 * p.rank_acc_limbs + p.cursor_bytes + 63) & ~uint64_t(63);
}

void phase_c_rank(void *ctx_, unsigned rank, unsigned) {
    phase_c &C = *static_cast<phase_c *>(ctx_);
    const pn_plan &P = *C.P;
    uint8_t *mem = C.rank_mem + uint64_t(rank) * C.rank_stride;
    frame fr(mem, P.rank_frame);
    limb *pos = reinterpret_cast<limb *>(mem + P.rank_frame), *neg = pos + P.rank_acc_limbs;
    void *cursor_mem = neg + P.rank_acc_limbs;
    const exec ex{fr, team_view{}};
    const size_t cap = small_cap(P.wc);
    ctx<false> mc{ex, 1};   // the mid terms: fixed point on this rank, products through the slot
    mc.mid = &C.mid;
    uint64_t nonzero = 0;
    for (;;) {
        uint64_t a = C.next.load(std::memory_order_relaxed), b;
        do {
            if (a > P.N) {
                C.nonzero.fetch_add(nonzero, std::memory_order_relaxed);
                SBN4_FRAME_RETIRED(fr);
                return;
            }
            // (mid terms in chunks of about a / 256, never past the last; small ones of a / 32, at least 256)
            const uint64_t size = a <= P.kb ? std::max<uint64_t>(a / 256, 4) : std::max<uint64_t>(a / 32, 256);
            b = a + size > P.N + 1 ? P.N + 1 : a + size;
            if (a <= P.kb && b > P.kb + 1) b = P.kb + 1;
        } while (!C.next.compare_exchange_weak(a, b, std::memory_order_relaxed));
        if (a <= P.kb) {   // mid terms (k factored by trial division)
            for (uint64_t k = a; k < b; ++k) {
                const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), C.S->n, C.rt);
                if (!hv.sign) continue;
                ++nonzero;
                const bool ok = big_term<false>(mc, *C.S, P, k, hv, pos, neg, P.rank_acc_limbs);
                SBN4_REQUIRE(ok, "pn: a mid term as planned");
                (void)ok;
            }
            continue;
        }
        dsums ds;
        if (!C.sp) {   // a short range: k factored by trial division (the sieve's table costs more)
            for (uint64_t k = a; k < b; ++k) {
                const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), C.S->n, C.rt);
                if (!hv.sign) continue;
                ++nonzero;
                small_any(C, ex, cap, k, hv, pos, neg, P.rank_acc_limbs, ds);
            }
            ds.flush(pos, neg, P.rank_acc_limbs);
            continue;
        }
        nt::poly_cursor *cur = nt::poly_cursor_open(*C.sp, C.roots, a, b, cursor_mem);
        nt::poly_chunk ch;
        while (nt::poly_cursor_next(cur, ch))
            for (uint32_t j = 0; j < ch.terms; ++j) {
                const uint64_t k = ch.k + j;
                nt::hrr_factors f;
                const unsigned cnt = nt::poly_count(ch, j, 0);
                for (unsigned s = 0; s < cnt; ++s) f.p[s] = nt::poly_prime(ch, j, 0, s), f.e[s] = uint8_t(nt::poly_exponent(ch, j, 0, s));
                f.count = cnt;
                const uint64_t cof = nt::poly_cofactor(ch, j, 0);
                if (cof > 1) f.p[f.count] = cof, f.e[f.count++] = 1;
                for (unsigned s = 1; s < f.count; ++s)   // ascending (2 and 3 first)
                    for (unsigned t = s; t > 0 && f.p[t - 1] > f.p[t]; --t) {
                        std::swap(f.p[t - 1], f.p[t]);
                        std::swap(f.e[t - 1], f.e[t]);
                    }
                const nt::hrr_value hv = nt::hrr_eval(k, f, C.S->n, C.rt);
                if (!hv.sign) continue;
                ++nonzero;
                small_any(C, ex, cap, k, hv, pos, neg, P.rank_acc_limbs, ds);
            }
        ds.flush(pos, neg, P.rank_acc_limbs);
    }
}
