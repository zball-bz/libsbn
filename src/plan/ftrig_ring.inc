// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/ftrig.cpp's translation unit (sin, cos, tan, atan, asin, acos, atan2 above the S tier; plan/ftrig.hpp,
// docs/proofs/fp-trig.md), included there at its place inside the file's anonymous namespace (not a header of its own:
// it uses what the file and the parts before it define). The rotation ring: exp's binary splitting with u replaced by i
// u (sections 11, 24), one chunk's factor. Before it: the sizes, the run's context and the signed values in
// plan/ftrig.cpp; after it: plan/ftrig_atan.inc.

// ---- the rotation ring (sections 11, 24; fexp_parts_bsplit.hpp's engine): exp's binary splitting with u replaced by
// i u, T = Tr + i Ti (signed): T = T_L Q_R 2^(sb (b - m)) + (i u)^(m - a) T_R, (i u)^n T_R = u^n (i^n T_R), i^n by the
// parts' swap and signs (n = 2^j: i, -1, then 1); a chunk's factor (C -+ i S) / D into an acc (Ur + i Ui) / Dn ----
struct tparts_out {
    sval Ur, Ui;
    val Dn;
};
void cchunk(run_ctx &r, const val &u, int64_t sb, uint64_t N, sval &C, sval &S, val &D) noexcept;
struct rot_ring {
    static constexpr bool LEAN_MERGE = false;   // (no lean step for the trig functions)
    struct T {
        sval r, i;
    };
    static constexpr int NT = 2, NW = 4, NW_TAIL = 2, JMIN = 2;   // (a forked node splits at 2^j, j >= 2: no rotation in its merge)
    static int64_t tl_extra(const bctx &) noexcept { return 4; }
    static T rooms(limb *p, int64_t n) noexcept { return T{{val{p, 0, 0}, false}, {val{p + n, 0, 0}, false}}; }
    template <class F>
    static T rooms(F &&take) noexcept {
        limb *a = take();
        limb *b = take();
        return T{{val{a, 0, 0}, false}, {val{b, 0, 0}, false}};
    }
    static T at(const bctx &B, int k) noexcept { return T{{val{B.w[k], 0, 0}, false}, {val{B.w[k + 1], 0, 0}, false}}; }
    // [a, b), u of at most LEAF_L limbs: Horner, T_i = i u (Q_(i+1) 2^(sb len) + T_(i+1)), Q_i = (i + 1) Q_(i+1) (exact;
    // T's parts R + i I with their signs), then cut
    static void leaf(bctx &B, T &Tv, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
        ctx &c = *B.c;
        limb *R = B.w[0], *I = B.w[1], *X = B.w[2], *Y = B.w[3];
        int64_t rn = 0, in = 0, qn = 1;
        bool rneg = false, ineg = false;
        Q.p[0] = 1;
        uint64_t len = 0;
        limb qs[26];
        for (uint64_t i = b; i-- > a;) {
            const int64_t ob = B.sb * int64_t(len), o = ob >> 6;
            const unsigned r = unsigned(ob & 63);
            const limb *qp = Q.p;
            int64_t qm = qn;
            if (r) {
                limb hi = 0;
                for (int64_t j = 0; j < qn; ++j) {
                    qs[j] = (Q.p[j] << r) | hi;
                    hi = Q.p[j] >> (64 - r);
                }
                qs[qn] = hi;
                qp = qs, qm = qn + 1;
            }
            // X = Q 2^ob + (-1)^rneg R: its magnitude, xneg
            const int64_t xn0 = sbn4::algo::max(qm + o, rn) + 1;
            SBN4_CHECKED_INVARIANT(xn0 + B.u.n <= leaf_limbs(c.g) && qn < qroom && qm <= 26, "fp trig: a leaf within its rooms");
            bool xneg = false;
            for (int64_t j = 0; j < xn0; ++j) X[j] = 0;
            std::memcpy(X + o, qp, size_t(qm) * 8);
            if (rn && !rneg) {
                const limb cy = core::add_n(X, X, R, size_t(rn));
                if (cy) core::add_1(X + rn, size_t(xn0 - rn), cy);
            } else if (rn) {
                const int64_t pl = mlen(X, xn0);
                int cmp = pl != rn ? (pl < rn ? -1 : 1) : 0;
                for (int64_t j = rn - 1; !cmp && j >= 0; --j)
                    if (X[j] != R[j]) cmp = X[j] < R[j] ? -1 : 1;
                if (cmp >= 0) {
                    if (core::sub_n(X, X, R, size_t(rn))) core::sub_1(X + rn, size_t(xn0 - rn), 1);
                } else {   // R - Q 2^ob (X's limbs above rn are zero then)
                    (void)core::sub_n(X, R, X, size_t(rn));
                    xneg = true;
                }
            }
            const int64_t xn = mlen(X, xn0);
            // the new R = -u I (sign !ineg), the new I = u X (sign xneg)
            const int64_t nr = mul_u(Y, I, in, B.u);
            const int64_t ni = mul_u(R, X, xn, B.u);
            limb *oi = I;
            I = R, R = Y, Y = oi;
            rn = nr, in = ni;
            rneg = nr ? !ineg : false;
            ineg = ni ? xneg : false;
            const limb qh = core::mul_1(Q.p, Q.p, size_t(qn), limb(i + 1));
            if (qh) Q.p[qn++] = qh;
            ++len;
        }
        auto out = [&](sval &T, const limb *M, int64_t n, bool ng) {
            const int64_t d = n > c.cut ? n - c.cut : 0;
            SBN4_CHECKED_INVARIANT(n - d <= troom, "fp trig: a leaf's T within its room");
            std::memcpy(T.v.p, M + d, size_t(n - d) * 8);
            T.v.n = n - d, T.v.e = d, T.neg = ng;
            trim(T.v);
            if (!T.v.n) T.neg = false;
        };
        out(Tv.r, R, rn, rneg);
        out(Tv.i, I, in, ineg);
        Q.n = qn, Q.e = 0;
        cut_to(Q, c.cut);
    }
    static void single(bctx &B, T &Tv, val &Q, uint64_t a) noexcept {   // T = i u, Q = a + 1
        Tv.r.v.n = 0, Tv.r.v.e = 0, Tv.r.neg = false;
        std::memcpy(Tv.i.v.p, B.u.p, size_t(B.u.n) * 8);
        Tv.i.v.n = B.u.n, Tv.i.v.e = B.u.e, Tv.i.neg = false;
        Q.p[0] = limb(a + 1), Q.n = 1, Q.e = 0;
    }
    // out = A + P: A = T_L Q_R 2^(sb nr) (both parts), P = u^(2^i) T_R rotated by i^nl; out distinct from A and P (it may
    // be T_R)
    static void merge(bctx &B, T &out, const T &TL, const T &TR, const val &QR, T &A, T &P, unsigned i, uint64_t nl,
                      uint64_t nr, int64_t troom) noexcept {
        ctx &c = *B.c;
        A.r.neg = TL.r.neg, A.i.neg = TL.i.neg;
        vmul(c, A.r.v, TL.r.v, QR);
        shift_up(A.r.v, B.sb * int64_t(nr));
        vmul(c, A.i.v, TL.i.v, QR);
        shift_up(A.i.v, B.sb * int64_t(nr));
        P.r.neg = TR.r.neg, P.i.neg = TR.i.neg;
        vmul(c, P.r.v, B.pw[i], TR.r.v);
        vmul(c, P.i.v, B.pw[i], TR.i.v);
        sval *br = &P.r, *bi = &P.i;
        if (nl == 1) {   // i (Pr + i Pi) = -Pi + i Pr
            std::swap(br, bi);
            br->neg = !br->neg;
        } else if (nl == 2) {   // -(Pr + i Pi)
            P.r.neg = !P.r.neg, P.i.neg = !P.i.neg;
        }
        for (sval *p : {&A.r, &A.i, &P.r, &P.i})
            if (!p->v.n) p->neg = false;
        sadd(c, out.r, A.r, *br);
        sadd(c, out.i, A.i, *bi);
        SBN4_CHECKED_INVARIANT(out.r.v.n <= troom && out.i.v.n <= troom, "fp trig: T within its room");
    }
    // the chunks in parts
    using cx = run_ctx;
    using acc = tparts_out;
    static constexpr int NO = 3, NBUF = 7;   // (cr, ci, cq; t0 .. t3)
    static uint64_t merge_bytes(uint64_t lw, uint64_t out) noexcept { return 4 * out + 2 * lw; }   // (cmul's t0 .. t3, w[2], w[3])
    static ctx &base(run_ctx &r) noexcept { return r.c; }
    static acc take_acc(ctx &c) noexcept {
        auto take = [&] { return c.e->stack.take<limb>(size_t(c.g.cap + 2)); };
        limb *a = take();
        limb *b = take();
        limb *d = take();
        return acc{{val{a, 0, 0}, false}, {val{b, 0, 0}, false}, val{d, 0, 0}};
    }
    static void identity(acc &o) noexcept {
        o.Ur.v.p[0] = 1, o.Ur.v.n = 1, o.Ur.v.e = 0, o.Ur.neg = false;
        o.Ui.v.n = 0, o.Ui.v.e = 0, o.Ui.neg = false;
        o.Dn.p[0] = 1, o.Dn.n = 1, o.Dn.e = 0;
    }
    static void fold(run_ctx &r, const cspec &s, acc &o, int idx) noexcept {
        sval C{}, S{};
        val D{};
        TPROF(idx ? 1 : 7, cchunk(r, s.u, s.sb, s.N, C, S, D));   // (7: the first piece's splitting)
        TPROF(2, cmul(r, o.Ur, o.Ui, C, S, s.swap); vmul(r.c, o.Dn, o.Dn, D));
    }
    // o = one chunk's factor (C -+ i S) / D on r's ranks (r: a part's leaf buffers or the run's)
    static void team_one(run_ctx &r, const cspec &s, acc &o) noexcept {
        ctx &c = r.c;
        T t{{val{r.x.t0, 0, 0}, false}, {val{r.x.ci, 0, 0}, false}};
        val D{r.x.cq, 0, 0};
        chunk_tq<rot_ring, true>(c, r.w, s.u, s.sb, s.N, 0, t, D);
        sadd(c, o.Ur, sval{D, false}, t.r);
        std::memcpy(o.Ui.v.p, t.i.v.p, size_t(t.i.v.n) * 8);
        o.Ui.v.n = t.i.v.n, o.Ui.v.e = t.i.v.e, o.Ui.neg = t.i.v.n && (t.i.neg != s.swap);
        std::memcpy(o.Dn.p, D.p, size_t(D.n) * 8);
        o.Dn.n = D.n, o.Dn.e = D.e;
    }
    static void merge_take(run_ctx &r) noexcept {   // (prod, cmul's t0 .. t3, w[2], w[3])
        if (r.c.b.prod) return;
        const int64_t cap = r.c.g.cap;
        auto take = [&](int64_t n) { return r.c.e->stack.take<limb>(size_t(n)); };
        r.c.b.prod = take(2 * cap + 2);
        r.x.t0 = take(cap + 2), r.x.t1 = take(cap + 2), r.x.t2 = take(cap + 2), r.x.t3 = take(cap + 2);
        r.w[2] = take(leaf_limbs(r.c.g)), r.w[3] = take(leaf_limbs(r.c.g));
    }
    static void combine(run_ctx &r, acc &o, acc &o0, acc &o1) noexcept {   // (the merge's products on r's ranks)
        std::memcpy(o.Ur.v.p, o0.Ur.v.p, size_t(o0.Ur.v.n) * 8), o.Ur.v.n = o0.Ur.v.n, o.Ur.v.e = o0.Ur.v.e, o.Ur.neg = o0.Ur.neg;
        std::memcpy(o.Ui.v.p, o0.Ui.v.p, size_t(o0.Ui.v.n) * 8), o.Ui.v.n = o0.Ui.v.n, o.Ui.v.e = o0.Ui.v.e, o.Ui.neg = o0.Ui.neg;
        cmul(r, o.Ur, o.Ui, o1.Ur, o1.Ui, false);
        vmul(r.c, o.Dn, o0.Dn, o1.Dn);
    }
    static void apply(run_ctx &r, acc &o, acc &p) noexcept {
        cmul(r, o.Ur, o.Ui, p.Ur, p.Ui, false);
        vmul(r.c, o.Dn, o.Dn, p.Dn);
    }
    static run_ctx fork_child(const run_ctx &pr, const exec &pe, pkind kind) noexcept {   // (no lean leaves)
        const bool leafbufs = kind != pkind::split;
        const unsigned w = pe.team.t ? pe.team.width : 1u;
        run_ctx r = pr;
        const int64_t cap = pr.c.g.cap;
        r.c.e = &pe;
        r.c.rule = mul_rule{pr.c.tu, w, false, true};   // (the other ranks busy: the loaded rule, bsplit.md 3.10)
        r.c.S = slot_of(size_t(cap), size_t(cap), r.c.rule);
        r.c.b = bufs{};
        r.x.t0 = r.x.t1 = r.x.t2 = r.x.t3 = nullptr, r.w[2] = r.w[3] = nullptr;
        r.c.arena_tail = false;
        if (leafbufs) {   // (a leaf, or one chunk: the chunks' own buffers, the arena and w[0], w[1] last; else
                          // merge_take's after its children)
            merge_take(r);
            auto take = [&](int64_t n) { return pe.stack.take<limb>(size_t(n)); };
            r.x.cr = take(cap + 2), r.x.ci = take(cap + 2), r.x.cq = take(cap + 2);
            r.c.b.ar = take(pr.c.g.arena);
            r.w[0] = take(leaf_limbs(pr.c.g)), r.w[1] = take(leaf_limbs(pr.c.g));
            r.c.arena_tail = kind == pkind::one;
        }
        return r;
    }
};
// One chunk: exp(i u 2^-sb) = (C + i S) / D to N terms: D = Q 2^(sb N), C = D + Tr, S = Ti (signed; cut), in the run's
// chunk buffers cr, ci, cq
void cchunk(run_ctx &r, const val &u, int64_t sb, uint64_t N, sval &C, sval &S, val &D) noexcept {
    ctx &c = r.c;
    rot_ring::T t{{val{r.x.t0, 0, 0}, false}, {val{r.x.ci, 0, 0}, false}};
    D = val{r.x.cq, 0, 0};
    if (!c.serial && c.e->team.t && c.e->team.width >= 2) chunk_tq<rot_ring, true>(c, r.w, u, sb, N, 0, t, D);
    else chunk_tq<rot_ring, false>(c, r.w, u, sb, N, 0, t, D);
    S = t.i;
    C = sval{val{r.x.cr, 0, 0}, false};
    sadd(c, C, sval{D, false}, t.r);
}
