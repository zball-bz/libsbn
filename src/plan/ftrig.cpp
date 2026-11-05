// SPDX-License-Identifier: LGPL-3.0-or-later
// sin, cos, tan, atan above the S tier (plan/ftrig.hpp; docs/proofs/fp-trig.md sections 10-16): exp(i t) by exp's
// bit-burst on a complex binary splitting (sin, cos, tan), its dual for atan (the angle read from V / U, the vector
// rotated back by each chunk), pi / 2 from the table or as 2 atan(1) beyond it. Every integer product on the run's slot,
// the divisions on their fp routes (plan/fexp_parts.hpp).
#include "plan/ftrig.hpp"
#include "common/machine.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "plan/fexp_parts.hpp"
#pragma clang diagnostic pop
#include "core/fp/gen/trig_tables.hpp"

namespace sbn4::plan {

namespace {

// ---- sizes (limbs; docs/proofs/fp-trig.md 10) ----
// The working grid G = L2 - 1 (one guard limb), Wd = 1 - L2 = k + 1 - top fraction limbs: sin and atan off the tiny
// path have x.e > -k / 4 - 2 (trig_tiny), so Wd <= 5 k / 4 + 3; tan near a pole adds 2 lz + 2 (lz <= k / 2 + 1). The
// buffers take Wd + MX + 2 more for pi / 2 at the reduction's WR = Wd + m + 2 (m = x.e <= MX) beyond the table.
constexpr int64_t MX = core::fp::trig_max_exp;
int64_t twork(int64_t k, int fn) noexcept { return fn == int(fp_trig_fn::tan) ? 2 * k + 6 : (5 * k) / 4 + 3; }
constexpr int64_t WT = 3;   // atan's estimate below its depth (the top chunk rounded to 2^-64 from 3 limbs)
constexpr int64_t WTB = 24;   // with a basis: Babai's levels read up to 24 limbs (plan/fexp_parts.hpp babai)
// The chunks' end: the rest below B^-tstop, then the series (measured 2026-11-06 against Wd >> 5 .. 12, README 8: sin,
// cos, tan Wd >> 7 (exp's burst_stop; >> 8 within 1 %, deeper or shallower 2-20 % slower), atan Wd >> 9 (5-7 % ahead of 7))
#ifndef TRIG_STOP_SHIFT
#define TRIG_STOP_SHIFT 7
#endif
#ifndef TRIG_ATAN_STOP_SHIFT
#define TRIG_ATAN_STOP_SHIFT 9
#endif
int64_t tstop(int64_t Wd) noexcept { return std::max<int64_t>(1, Wd >> TRIG_STOP_SHIFT); }
// the top limb's pieces (exp's TOP_SPLIT {32, 32} to start; measured below)
#ifndef TRIG_TOP_SPLIT
#define TRIG_TOP_SPLIT 32, 32
#endif
constexpr int TSPLIT[] = {TRIG_TOP_SPLIT};
int64_t astop(int64_t Wd) noexcept { return std::max<int64_t>(1, Wd >> TRIG_ATAN_STOP_SHIFT); }
// sin, cos, tan: t halved to below 2^-TRIG_HALVE first (FLINT notab's trick: the costly top chunk shrinks), then
// 1 - cos doubled back (one square each) and sin by one root, on ceil(2 HALVE / 64) more limbs (0: off). Measured
// 2026-11-06 (README 9) against 8 .. 96: 32 best, 14-20 % faster than none at 505 .. 16384 (36 1 %, 24, 28, 40 2-7 % behind
// 32: then the top limb's first 32-bit piece is zero)
#ifndef TRIG_HALVE
#define TRIG_HALVE 32
#endif
// the complex products by three multiplications (Gauss) instead of four (0: four): 1-2.5 % (README 9)
#ifndef TRIG_CMUL3
#define TRIG_CMUL3 1
#endif
#ifdef TRIG_PROFILE   // (a probe's phase counters: 0 reduce, 1 chunks, 2 complex products, 3 series, 4 final products,
                      // 5 final division, 6 readings, 7 sin / cos / tan's first chunk)
}  // namespace
}  // namespace sbn4::plan
extern "C" uint64_t trig_prof[8];
uint64_t trig_prof[8];
namespace sbn4::plan {
namespace {
#define TPROF(i, ...) do { const uint64_t t0_ = sbn4::machine::cycles(); __VA_ARGS__; trig_prof[i] += sbn4::machine::cycles() - t0_; } while (0)
#else
#define TPROF(i, ...) do { (void)sizeof(i); __VA_ARGS__; } while (0)
#endif

// the series' terms to the result's need 2^-(64 (W - 1) + 16) (core/fp/trig.cpp's, docs/proofs/fp-trig.md 3): sin r and
// 1 - cos r in u = r^2 < 2^-Ru; atan t / t in u = t^2 < 2^-Ru ((2N + 3) Ru / 2 >= 64 (W - 1) + 16)
int sc_terms(int64_t W, int64_t Ru) noexcept {
    double lf = 1;
    for (int N = 0;; ++N) {
        if (double(N + 1) * double(Ru) + lf >= 64.0 * double(W - 1) + 16) return N;
        lf += std::log2(double(2 * N + 3)) + std::log2(double(2 * N + 4));
    }
}
int atan_terms(int64_t W, int64_t Ru) noexcept {
    int N = 0;
    while (double(2 * N + 3) * double(Ru) / 2 < 64.0 * double(W - 1) + 16) ++N;
    return N;
}
int blocks_even(int N, int64_t room) noexcept {   // the alternating series' even block length within the workspace
    int m = 2;
    while ((m + 2) * (m + 2) * 3 <= 2 * N && m + 2 <= MMAX && m + 2 <= room) m += 2;
    return m;
}

struct tgeo {
    geo g;
    int64_t px;   // the reduction's buffers (sin, cos, tan)
    bool basis;   // a plan with a basis: its buffers too
};
tgeo tgeo_of(int64_t k, int fn, bool basis = false) noexcept {
    tgeo t;
    t.basis = basis;
    geo &g = t.g;
    g.k = k;
    g.method = fn;
    const bool red = fn <= int(fp_trig_fn::tan);
    g.Wd = twork(k, fn) + (red ? MX + 2 : 0);   // (the largest Wd a run takes: pi / 2 at WR)
    g.cap = g.Wd + 3;
    g.WF = (basis ? WTB : WT) + 8;   // (with a basis: its estimate at WTB limbs)
    g.pm = 0;
    // the series' workspace (m + 4)(W + 3) + 8: r and t below B^-burst_stop (at most 2 + 64 (W - 1) / (64 burst_stop)
    // terms in u < B^-2 burst_stop)
    const int64_t Rs = 128 * std::min(tstop(g.Wd), astop(g.Wd));
    const int mb = blocks_even(std::max(sc_terms(g.Wd, Rs), atan_terms(g.Wd, Rs)) + 2, MMAX);
    g.ws = int64_t(mb + 4) * (g.Wd + 3) + 8;
    g.arena = 2 * arena_of(g.Wd, g.cap) + 64;   // (the complex splitting: two T rooms a level; exp's bound twice)
    const bool c1 = fn == int(fp_trig_fn::asin) || fn == int(fp_trig_fn::acos);
    t.px = red ? twork(k, fn) + 3 * MX + 12 : c1 ? 2 * g.Wd + 8 : g.Wd + 4;   // (atan: pi / 2 in X; asin, acos: 1 -+ |x|)
    return t;
}
struct tbufs {
    limb *v, *A, *acc, *s, *sh, *q, *cr, *ci, *cq, *Ur, *Ui, *Dn, *t0, *t1, *t2, *t3, *X, *PI, *E;
    limb *Ar, *Ai, *G1, *G2, *rho;   // with a basis: A, its square's temporaries (atan: A^2); atan's residual
};
template <class F>
void layout(const tgeo &t, F &&take) noexcept {   // every buffer once, in order (the quote sums the same takes)
    const geo &g = t.g;
    take(g.ws);                                   // ws: the series
    take(2 * g.cap + 2);                          // prod: the slot's output room
    take(g.cap + 8);                              // div: the quotients
    take(g.arena);                                // ar: the power table and the pending left values
    take(leaf_limbs(g)), take(leaf_limbs(g));     // lx, lt: a leaf's work, a node's temporaries
    take(leaf_limbs(g)), take(leaf_limbs(g));     // the complex leaf's two more
    take(g.Wd + 4);                               // v: the reduced argument (the burst's rest); atan: a reading
    take(g.Wd + 4), take(g.Wd + 4);               // A, acc: sin r, cos r; atan's chunks' sum and result
    take(g.Wd + 4), take(g.Wd + 4), take(g.Wd + 4);   // s, sh, q: the series' u, H, products
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // cr, ci, cq: a chunk's C, S, D
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // Ur, Ui, Dn: the accumulated exp(i a) (atan: U, V)
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // t0 .. t3: the products
    take(t.px), take(t.px);                       // X, PI: the reduction
    take(g.WF);                                   // E: atan's estimate
    if (t.basis) {
        for (int i = 0; i < 4; ++i) take(g.cap + 2);   // Ar, Ai, G1, G2: the Gaussian values
        take(g.WF);                                    // rho: atan's residual
    }
}
uint64_t own_bytes(const tgeo &t) noexcept {
    uint64_t b = 0;
    layout(t, [&](int64_t n) { b += take_bytes(uint64_t(n) * 8); });
    return b;
}
struct run_ctx {
    ctx c;
    tbufs x;
    limb *w[4];                          // the leaf's buffers
    const fp_trig_basis *bs = nullptr;   // a caller's basis (pi / 2 from its theta_0 beyond the table)
};
void take_all(const exec &e, const tgeo &t, run_ctx &r) noexcept {
    limb *p[32] = {};
    int i = 0;
    layout(t, [&](int64_t n) { p[i++] = e.stack.take<limb>(size_t(n)); });
    bufs &b = r.c.b;
    b = bufs{};
    b.ws = p[0], b.prod = p[1], b.div = p[2], b.ar = p[3], b.lx = p[4], b.lt = p[5];
    r.w[0] = p[4], r.w[1] = p[5], r.w[2] = p[6], r.w[3] = p[7];
    r.x = tbufs{p[8],  p[9],  p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18], p[19],
                p[20], p[21], p[22], p[23], p[24], p[25], p[26], p[27], p[28], p[29], p[30], p[31]};
    b.s = r.x.s, b.sh = r.x.sh, b.q = r.x.q, b.v = r.x.v;
}
// the products' and the divisions' needs past the own buffers: the slot (cap x cap), a division at Wd + 4 quotient
// limbs over cap
uint64_t tchunks_bytes(const tgeo &t, const tuning &tu, unsigned w) noexcept;
status needs(const tgeo &t, const mul_limits &rest, const tuning &tu, slot &S, mul_rule &rule, uint64_t &bytes) noexcept {
    const geo &g = t.g;
    rule = mul_rule{&tu, rest.threads ? rest.threads : 1u, false};
    S = slot_of(size_t(g.cap), size_t(g.cap), rule);
    uint64_t b = slot_bytes(S);
    fp_plan d{};
    status st = fp_div_query(g.Wd + 4, g.cap, rest, d, tu);
    if (!st.ok()) return st;
    b = std::max(b, d.frame_bytes);
    if constexpr (TRIG_HALVE > 0) {   // (the halved path's root)
        st = fp_sqrt_query(g.Wd + 4, g.Wd + 4, rest, d, tu);
        if (!st.ok()) return st;
        b = std::max(b, d.frame_bytes);
    }
    b = std::max(b, tchunks_bytes(t, tu, rule.threads));   // (the chunks' parts on a team, section 24)
    bytes = b;
    return ok_status();
}

// ---- signed values (cut to the run's limbs) ----
struct sval {
    val v;
    bool neg;
};
// dst = |a - b| (a, b >= 0) cut, returns a < b; dst room cut + 2, distinct from a and b
bool vdiff(ctx &c, val &dst, const val &a, const val &b) noexcept {
    const int64_t top = std::max(a.e + a.n, b.e + b.n), lo = std::max(std::min(a.e, b.e), top - c.cut - 1);
    const int64_t n = top - lo;
    auto at = [](const val &v, int64_t p) -> limb {
        const int64_t i = p - v.e;
        return i >= 0 && i < v.n ? v.p[i] : 0;
    };
    unsigned long long br = 0;
    for (int64_t i = 0; i < n; ++i) dst.p[i] = __builtin_subcll(at(a, lo + i), at(b, lo + i), br, &br);
    const bool neg = br;
    if (neg) xp::negate_window(dst.p, n);
    dst.n = n, dst.e = lo;
    trim(dst);
    cut_to(dst, c.cut);
    return neg;
}
// dst = a + b (signed), distinct from both
void sadd(ctx &c, sval &dst, const sval &a, const sval &b) noexcept {
    if (a.neg == b.neg || !a.v.n || !b.v.n) {
        vadd(c, dst.v, a.v, b.v);
        dst.neg = a.v.n ? a.neg : b.neg;
    } else {
        dst.neg = vdiff(c, dst.v, a.v, b.v) ? b.neg : a.neg;
    }
    if (!dst.v.n) dst.neg = false;
}

// ---- the complex binary splitting of exp(i u 2^-sb) - 1 = (Tr + i Ti) / (Q 2^(sb N)) (section 11): exp's (fexp_parts.hpp
// bs) with u replaced by i u: T = T_L Q_R 2^(sb (b - m)) + (i u)^(m - a) T_R, (i u)^n T_R = u^n (i^n T_R), i^n by the parts'
// swap and signs (n = 2^j: i, -1, then 1) ----
struct cbctx {
    ctx *c;
    val u;
    int64_t sb;
    uint64_t N;
    const val *pw;
    limb *top;
    const limb *end;
    limb *w[4];
};
int64_t mlen(const limb *a, int64_t n) noexcept {
    while (n && !a[n - 1]) --n;
    return n;
}
// r = a u (an limbs; u: L limbs; r distinct from a), r's limbs trimmed
int64_t mul_u(limb *r, const limb *a, int64_t an, const val &u) noexcept {
    if (!an) return 0;
    if (u.n == 1) {
        r[an] = core::mul_1(r, a, size_t(an), u.p[0]);
        return mlen(r, an + 1);
    }
    core::mul_basecase(r, a, size_t(an), u.p, size_t(u.n));
    return mlen(r, an + u.n);
}
// [a, b), u of at most LEAF_L limbs: Horner, T_i = i u (Q_(i+1) 2^(sb len) + T_(i+1)), Q_i = (i + 1) Q_(i+1) (exact; T's
// parts R + i I with their signs), then cut
void cleaf(cbctx &B, sval &Tr, sval &Ti, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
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
        const int64_t xn0 = std::max(qm + o, rn) + 1;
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
    out(Tr, R, rn, rneg);
    out(Ti, I, in, ineg);
    Q.n = qn, Q.e = 0;
    cut_to(Q, c.cut);
}
bool cis_leaf(const cbctx &B, uint64_t n) noexcept {
    const int64_t L = B.u.n;
    return L <= LEAF_L && n <= leaf_len(L) && int64_t(n) * (limbs_of_bits(B.sb) + L + 1) + 16 <= B.c->g.cap + 64;
}
void cbs(cbctx &B, sval &Tr, sval &Ti, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    if (cis_leaf(B, b - a)) return cleaf(B, Tr, Ti, Q, a, b, troom, qroom);
    if (b - a == 1) {   // T = i u, Q = a + 1
        Tr.v.n = 0, Tr.v.e = 0, Tr.neg = false;
        std::memcpy(Ti.v.p, B.u.p, size_t(B.u.n) * 8);
        Ti.v.n = B.u.n, Ti.v.e = B.u.e, Ti.neg = false;
        Q.p[0] = limb(a + 1), Q.n = 1, Q.e = 0;
        return;
    }
    const unsigned j = 63 - unsigned(__builtin_clzll(b - a - 1));
    const uint64_t m = a + (uint64_t(1) << j), nl = m - a;
    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + 4);
    const int64_t ql = std::min(c.g.cap + 2, q + 1);
    sval TLr{val{B.top, 0, 0}, false}, TLi{val{B.top + tl, 0, 0}, false};
    val QL{B.top + 2 * tl, 0, 0};
    B.top += 2 * tl + ql;
    SBN4_CHECKED_INVARIANT(B.top <= B.end, "fp trig: the complex arena within its bound");
    cbs(B, TLr, TLi, QL, a, m, tl, ql);
    cbs(B, Tr, Ti, Q, m, b, troom, qroom);   // the right part
    // A = T_L Q_R 2^(sb (b - m)) (both parts), P = u^nl T_R rotated by i^nl, T = A + P
    sval Ar{val{B.w[0], 0, 0}, TLr.neg}, Ai{val{B.w[1], 0, 0}, TLi.neg};
    vmul(c, Ar.v, TLr.v, Q);
    shift_up(Ar.v, B.sb * int64_t(b - m));
    vmul(c, Ai.v, TLi.v, Q);
    shift_up(Ai.v, B.sb * int64_t(b - m));
    sval Pr{val{B.w[2], 0, 0}, Tr.neg}, Pi{val{B.w[3], 0, 0}, Ti.neg};
    vmul(c, Pr.v, B.pw[j], Tr.v);
    vmul(c, Pi.v, B.pw[j], Ti.v);
    sval *br = &Pr, *bi = &Pi;
    if (nl == 1) {   // i (Pr + i Pi) = -Pi + i Pr
        std::swap(br, bi);
        br->neg = !br->neg;
    } else if (nl == 2) {   // -(Pr + i Pi)
        Pr.neg = !Pr.neg, Pi.neg = !Pi.neg;
    }
    for (sval *p : {&Ar, &Ai, &Pr, &Pi})
        if (!p->v.n) p->neg = false;
    sadd(c, Tr, Ar, *br);
    sadd(c, Ti, Ai, *bi);
    SBN4_CHECKED_INVARIANT(Tr.v.n <= troom && Ti.v.n <= troom, "fp trig: T within its room");
    vmul(c, Q, QL, Q);
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp trig: Q within its room");
    B.top -= 2 * tl + ql;
}
// One chunk: exp(i u 2^-sb) = (C + i S) / D to N terms: D = Q 2^(sb N), C = D + Tr, S = Ti (signed; cut), in the run's
// chunk buffers cr, ci, cq
void cchunk(run_ctx &r, const val &u, int64_t sb, uint64_t N, sval &C, sval &S, val &D) noexcept {
    ctx &c = r.c;
    val pw[DEPTH];
    limb *a = c.b.ar;
    const int64_t L = u.n;
    pw[0] = val{a, L, 0};
    std::memcpy(a, u.p, size_t(L) * 8);
    a += std::min(c.g.cap + 1, L + 1);
    int np = 1;
    while ((uint64_t(1) << np) < N) {
        pw[np] = val{a, 0, 0};
        vmul(c, pw[np], pw[np - 1], pw[np - 1]);
        a += std::min(c.g.cap + 1, (int64_t(1) << np) * L + 1);
        ++np;
    }
    cbctx B{&c, u, sb, N, pw, a, c.b.ar + c.g.arena, {r.w[0], r.w[1], r.w[2], r.w[3]}};
    SBN4_CHECKED_INVARIANT(a <= B.end, "fp trig: the power table within the arena");
    sval Tr{val{r.x.t0, 0, 0}, false};
    S = sval{val{r.x.ci, 0, 0}, false};
    D = val{r.x.cq, 0, 0};
    cbs(B, Tr, S, D, 0, N, c.g.cap + 2, c.g.cap + 2);
    shift_up(D, sb * int64_t(N));
    cut_to(D, c.cut);
    C = sval{val{r.x.cr, 0, 0}, false};
    sadd(c, C, sval{D, false}, Tr);
}
// (Ur + i Ui) <- (Ur + i Ui) (C + i S), or (C - i S) for back (four products, signed)
void cmul(run_ctx &r, sval &Ur, sval &Ui, const sval &C, const sval &S, bool back) noexcept {
    ctx &c = r.c;
    if constexpr (TRIG_CMUL3 != 0) {   // k1 = C (Ur + Ui), k2 = Ur (S' - C), k3 = Ui (C + S'), S' = -+ S: real k1 - k3, imag k1 + k2
        const sval Sp{S.v, S.neg != back};
        sval su{val{r.x.t0, 0, 0}, false}, d{val{r.x.t1, 0, 0}, false}, e{val{r.x.t2, 0, 0}, false};
        sadd(c, su, Ur, Ui);
        sadd(c, d, Sp, sval{C.v, !C.neg});
        sadd(c, e, C, Sp);
        sval k1{val{r.x.t3, 0, 0}, su.neg != C.neg}, k2{val{r.w[2], 0, 0}, Ur.neg != d.neg}, k3{val{r.w[3], 0, 0}, Ui.neg != e.neg};
        vmul(c, k1.v, su.v, C.v);
        vmul(c, k2.v, Ur.v, d.v);
        vmul(c, k3.v, Ui.v, e.v);
        for (sval *p : {&k1, &k2, &k3})
            if (!p->v.n) p->neg = false;
        k3.neg = k3.v.n && !k3.neg;
        sadd(c, Ur, k1, k3);
        sadd(c, Ui, k1, k2);
        return;
    }
    sval a{val{r.x.t0, 0, 0}, Ur.neg != C.neg}, b2{val{r.x.t1, 0, 0}, Ui.neg != S.neg};
    sval e{val{r.x.t2, 0, 0}, Ur.neg != S.neg}, f{val{r.x.t3, 0, 0}, Ui.neg != C.neg};
    vmul(c, a.v, Ur.v, C.v);    // Ur C
    vmul(c, b2.v, Ui.v, S.v);   // Ui S
    vmul(c, e.v, Ur.v, S.v);    // Ur S
    vmul(c, f.v, Ui.v, C.v);    // Ui C
    if (!back) b2.neg = !b2.neg;   // real: Ur C -+ Ui S
    else e.neg = !e.neg;           // imaginary: Ui C +- Ur S
    for (sval *p : {&a, &b2, &e, &f})
        if (!p->v.n) p->neg = false;
    sadd(c, Ur, a, b2);
    sadd(c, Ui, f, e);
}

// A += (-1)^neg v B^at (A: n limbs, two's complement; v: nv limbs)
void fix_add(limb *A, int64_t n, int64_t at, const limb *v, int64_t nv, bool neg) noexcept {
    unsigned long long cy = 0;
    for (int64_t i = at; i < n; ++i) {
        const limb w = i - at < nv ? v[i - at] : 0;
        A[i] = neg ? __builtin_subcll(A[i], w, cy, &cy) : __builtin_addcll(A[i], w, cy, &cy);
        if (i - at >= nv && !cy) break;
    }
}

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
    const int64_t nu = std::min(U.v.n, mq), nv = std::min(V.v.n, mq);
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
    int64_t d = w ? __builtin_clzll(w) : 64;
    for (int w0 : TSPLIT) {
        const int wb = int(std::min<int64_t>(w0, 64 - d));
        if (wb <= 0) break;
        limb ui = (w >> (64 - d - wb)) & (wb == 64 ? ~limb(0) : (limb(1) << wb) - 1);
        if (ui) rotate_by(r, U, V, val{&ui, 1, 0}, 64 * D + d + wb, terms_bits(64 * D + d, Wd), !neg);
        d += wb;
    }
    fix_add(A, Wd + 2, Wd - D - 1, &w, 1, neg);
}
// the rest of the angle below B^-D0 (|theta_rest| < 3/4 B^-D0): readings from D0 to astop, then t = V / U and atan t;
// out (Wd + 2 limbs, two's complement, the units at Wd) = A + atan t
status atan_rest(run_ctx &r, sval &U, sval &V, limb *A, int64_t Wd, int64_t D0, limb *out) noexcept {
    ctx &c = r.c;
    const int64_t na = Wd + 2;
    for (int64_t i = 0; i < na; ++i) out[i] = 0;
    const int64_t Dend = astop(Wd);
    limb *ub = r.x.v;
    for (int64_t D = D0; D < Dend;) {
        const int64_t L = std::min(D, Wd - 2 - D);
        if (L <= 0) break;
        int64_t un = 0;
        const bool qneg = V.neg;
        status st;
        TPROF(6, st = read_angle(r, U, V, D, L, ub, un));
        if (!st.ok()) return st;
        if (un) {
            rotate_by(r, U, V, val{ub, un, 0}, 64 * (D + L), terms_for(D, Wd), !qneg);
            fix_add(A, na, Wd - D - L, ub, un, qneg);
        }
        D += L;
    }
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
        const int64_t nf = fp::len(f.ns), nn = std::min(nf, r.c.cut);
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
        limb u1 = (nf << 32) | (w >> 32), u2 = w & 0xffffffffu;
        rotate_by(r, U, V, val{&u1, 1, 0}, 32, terms_bits(-bitw(nf), Wd), true);
        if (u2) rotate_by(r, U, V, val{&u2, 1, 0}, 64, terms_bits(32, Wd), true);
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

// ---- the chunks on a team (section 24; fexp_parts.hpp's parts for exp, here with complex factors): on w >= 2 ranks
// the chunks run in parts (chunk_split's groups of ranks by their costs, recursively; a part of one rank runs its chunks
// one after the other on its own buffers and slot from its share of the frame, a part of one chunk on w >= 2 ranks forks
// that chunk's binary splitting: cbs_team), each part's (Ur + i Ui) / Dn multiplied into its parent's on the parent's
// ranks ----
struct tspec {
    limb w;      // a word chunk's limb (u.p = &w)
    val u;
    int64_t sb;
    uint64_t N;
    double wt;   // its cost for the parts (fexp_parts.hpp's chunk_cost)
    bool back;   // its factor exp(-i u 2^-sb) (the angle decreases)
};
constexpr int TSPECS = 48;
static_assert(TSPECS <= CHUNK_SPECS, "fp trig: the chunks within chunk_split's");
#ifndef TRIG_TEAM_SPLIT
#define TRIG_TEAM_SPLIT 16, 16, 32   // (the top limb's pieces on a team: exp's choice)
#endif
constexpr int TRIG_TSPLIT[] = {TRIG_TEAM_SPLIT};
struct tpart_quote {
    const tgeo &t;
    const tuning &tu;
    uint64_t slotb[team_max_width + 1] = {}, partb[team_max_width + 1] = {}, nodeb[team_max_width + 1] = {},
             childb[team_max_width + 1] = {};
    uint64_t slot_at(unsigned w) noexcept {
        if (!slotb[w]) {
            const mul_rule rl{&tu, w, false};
            slotb[w] = slot_bytes(slot_of(size_t(t.g.cap), size_t(t.g.cap), rl)) + 1;
        }
        return slotb[w] - 1;
    }
    uint64_t out() const noexcept { return take_bytes(uint64_t(t.g.cap + 2) * 8); }
    uint64_t prod() const noexcept { return take_bytes(uint64_t(2 * t.g.cap + 2) * 8); }
    uint64_t lw() const noexcept { return take_bytes(uint64_t(leaf_limbs(t.g)) * 8); }
    uint64_t arena() const noexcept { return take_bytes(uint64_t(t.g.arena) * 8); }
    uint64_t bufs() const noexcept { return prod() + arena() + 4 * lw() + 7 * out(); }   // prod, ar, w[4], cr ci cq t0 .. t3
    uint64_t leaf(unsigned w) noexcept { return bufs() + slot_at(w); }
    // a complex binary-splitting node on w ranks (its context's buffers apart): one rank's cbs on the slot, or its six
    // outputs, then both children at once (any split) or its slot for the merges; a forked child: prod, w[4], its arena
    uint64_t child(unsigned w) noexcept {
        if (!childb[w]) childb[w] = prod() + 4 * lw() + arena() + node(w) + 1;
        return childb[w] - 1;
    }
    uint64_t node(unsigned w) noexcept {
        if (w <= 1) return slot_at(1);
        if (nodeb[w]) return nodeb[w] - 1;
        uint64_t pr = 0;
        for (unsigned a = 1; a < w; ++a) pr = std::max(pr, child(a) + child(w - a));
        nodeb[w] = std::max(slot_at(w), 6 * out() + std::max(pr, slot_at(w))) + 1;
        return nodeb[w] - 1;
    }
    // a part of w ranks (any chunks, any split): a leaf, a part of one chunk (the leaf's buffers and the chunk's node), or
    // its prod and t0 .. t3 and w[2], w[3] (the merge's products), its children's six outputs, then both children at once
    // or its slot for the merges
    uint64_t part(unsigned w) noexcept {
        if (w <= 1) return leaf(1);
        if (partb[w]) return partb[w] - 1;
        uint64_t pr = 0;
        for (unsigned a = 1; a < w; ++a) pr = std::max(pr, part(a) + part(w - a));
        partb[w] = std::max(bufs() + node(w), prod() + 4 * out() + 2 * lw() + 6 * out() + std::max(pr, slot_at(w))) + 1;
        return partb[w] - 1;
    }
};
// the run's frame for its chunks on w ranks: the root's three outputs, then one chunk's node on the run's buffers, or
// its children's six outputs and both children at once or the run's slot for the merges (the run's own buffers and slot:
// its own quote)
uint64_t tchunks_bytes(const tgeo &t, const tuning &tu, unsigned w) noexcept {
    if (w <= 1) return 0;
    tpart_quote q{t, tu};
    uint64_t pr = 0;
    for (unsigned a = 1; a < w; ++a) pr = std::max(pr, q.part(a) + q.part(w - a));
    return 3 * q.out() + std::max(q.node(w), 6 * q.out() + std::max(pr, q.slot_at(w)));
}
// ---- one chunk on w >= 2 ranks (fexp_parts.hpp's bs_team with complex T): a node of at least EXP_BS_TEAM_MIN terms
// splits at a + 2^j (j >= 2: i^(2^j) = 1, no rotation in the merge) for the j and the ranks w0 that balance the terms
// per rank best, each child on its own buffers and arena (the power table shared, read only), the merges on the node's
// ranks; the bounds of section 11 hold for any such tree ----
void cbs_team(cbctx &B, sval &Tr, sval &Ti, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept;
struct cbs_fork {
    const cbctx *B;
    uint64_t a[2], b[2];
    int64_t troom[2], qroom[2];
    sval *Tr[2], *Ti[2];
    val *Q[2];
};
void cbs_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<cbs_fork *>(p);
    const ctx &pc = *j.B->c;
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    ctx c = pc;
    c.e = &pe;
    c.rule = mul_rule{pc.tu, w, false};
    c.S = slot_of(size_t(pc.g.cap), size_t(pc.g.cap), c.rule);
    c.b = bufs{};
    c.b.prod = pe.stack.take<limb>(size_t(2 * pc.g.cap + 2));
    cbctx B = *j.B;
    B.c = &c;
    for (limb *&x : B.w) x = pe.stack.take<limb>(size_t(leaf_limbs(pc.g)));
    B.top = pe.stack.take<limb>(size_t(pc.g.arena)), B.end = B.top + pc.g.arena;
    cbs_team(B, *j.Tr[part], *j.Ti[part], *j.Q[part], j.a[part], j.b[part], j.troom[part], j.qroom[part]);
}
void cbs_team(cbctx &B, sval &Tr, sval &Ti, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || b - a < EXP_BS_TEAM_MIN || cis_leaf(B, b - a)) return cbs(B, Tr, Ti, Q, a, b, troom, qroom);
    const unsigned i0 = 63 - unsigned(__builtin_clzll(b - a - 1));
    unsigned i = i0, w0 = 1;
    double best = 0;
    for (unsigned j = i0 + 1; j-- > 2 && j + 6 >= i0;) {   // (the left's share s on w0 ranks: the larger per-rank share least)
        const double s = std::ldexp(1.0, int(j)) / double(b - a);
        const unsigned v = std::clamp(unsigned(std::lround(double(w) * s)), 1u, w - 1);
        const double m = std::max(s / double(v), (1 - s) / double(w - v));
        if (j == i0 || m < best * (1 - 1e-9)) best = m, i = j, w0 = v;
    }
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a;
    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + 4);
    const int64_t ql = std::min(c.g.cap + 2, q + 1);
    frame_scope scope(c.e->stack);
    auto out = [&] { return val{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0}; };
    sval TLr{out(), false}, TLi{out(), false}, TRr{out(), false}, TRi{out(), false};
    val QL = out(), QR = out();
    cbs_fork j{&B, {a, m}, {m, b}, {tl, troom}, {ql, qroom}, {&TLr, &TRr}, {&TLi, &TRi}, {&QL, &QR}};
    const tgeo tg{c.g, 0, false};
    tpart_quote pq{tg, *c.tu};
    exec_fork(*c.e, w0, size_t(pq.child(w0)), size_t(pq.child(w - w0)), cbs_fork_part, &j);
    // T = T_L Q_R 2^(sb (b - m)) + u^(2^i) T_R (i^(2^i) = 1), Q = Q_L Q_R (as cbs)
    for (sval *x : {&TLr, &TLi}) {
        vmul(c, x->v, x->v, QR);
        shift_up(x->v, B.sb * int64_t(b - m));
    }
    for (sval *x : {&TRr, &TRi}) vmul(c, x->v, B.pw[i], x->v);
    for (sval *x : {&TLr, &TLi, &TRr, &TRi})
        if (!x->v.n) x->neg = false;
    sadd(c, Tr, TLr, TRr);
    sadd(c, Ti, TLi, TRi);
    SBN4_CHECKED_INVARIANT(Tr.v.n <= troom && Ti.v.n <= troom, "fp trig: T within its room");
    vmul(c, Q, QL, QR);
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp trig: Q within its room");
}
struct tparts_out {
    sval Ur, Ui;
    val Dn;
};
// o = one chunk's factor (C -+ i S) / D on r's ranks (r: a part's leaf buffers or the run's; cchunk's with cbs_team)
void cchunk_team(run_ctx &r, const tspec &s, tparts_out &o) noexcept {
    ctx &c = r.c;
    val pw[DEPTH];
    limb *a = c.b.ar;
    const int64_t L = s.u.n;
    pw[0] = val{a, L, 0};
    std::memcpy(a, s.u.p, size_t(L) * 8);
    a += std::min(c.g.cap + 1, L + 1);
    for (int np = 1; (uint64_t(1) << np) < s.N; ++np) {
        pw[np] = val{a, 0, 0};
        vmul(c, pw[np], pw[np - 1], pw[np - 1]);
        a += std::min(c.g.cap + 1, (int64_t(1) << np) * L + 1);
    }
    cbctx B{&c, s.u, s.sb, s.N, pw, a, c.b.ar + c.g.arena, {r.w[0], r.w[1], r.w[2], r.w[3]}};
    SBN4_CHECKED_INVARIANT(a <= B.end, "fp trig: the power table within the arena");
    sval Tr{val{r.x.t0, 0, 0}, false}, S{val{r.x.ci, 0, 0}, false};
    val D{r.x.cq, 0, 0};
    cbs_team(B, Tr, S, D, 0, s.N, c.g.cap + 2, c.g.cap + 2);
    shift_up(D, s.sb * int64_t(s.N));
    cut_to(D, c.cut);
    sadd(c, o.Ur, sval{D, false}, Tr);
    std::memcpy(o.Ui.v.p, S.v.p, size_t(S.v.n) * 8);
    o.Ui.v.n = S.v.n, o.Ui.v.e = S.v.e, o.Ui.neg = S.v.n && (S.neg != s.back);
    std::memcpy(o.Dn.p, D.p, size_t(D.n) * 8);
    o.Dn.n = D.n, o.Dn.e = D.e;
}
void tchunks_part(run_ctx &r, tspec *cs, int n, tparts_out &o) noexcept;
struct tchunk_fork {
    const run_ctx *parent;
    tspec *cs[2];
    int n[2];
    tparts_out *o[2];
};
void tchunk_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<tchunk_fork *>(p);
    const run_ctx &pr = *j.parent;
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    run_ctx r = pr;
    const int64_t cap = pr.c.g.cap;
    r.c.e = &pe;
    r.c.rule = mul_rule{pr.c.tu, w, false};
    r.c.S = slot_of(size_t(cap), size_t(cap), r.c.rule);
    r.c.b = bufs{};
    r.c.b.prod = pe.stack.take<limb>(size_t(2 * cap + 2));
    auto take = [&](int64_t n) { return pe.stack.take<limb>(size_t(n)); };
    r.x.t0 = take(cap + 2), r.x.t1 = take(cap + 2), r.x.t2 = take(cap + 2), r.x.t3 = take(cap + 2);
    r.w[2] = take(leaf_limbs(pr.c.g)), r.w[3] = take(leaf_limbs(pr.c.g));
    if (w <= 1 || j.n[part] <= 1) {   // (a leaf, or one chunk: the chunks' own buffers)
        r.c.b.ar = take(pr.c.g.arena);
        r.w[0] = take(leaf_limbs(pr.c.g)), r.w[1] = take(leaf_limbs(pr.c.g));
        r.x.cr = take(cap + 2), r.x.ci = take(cap + 2), r.x.cq = take(cap + 2);
    }
    tchunks_part(r, j.cs[part], j.n[part], *j.o[part]);
}
// o = the product of the chunks' factors (C -+ i S) / D on r's ranks in parts
void tchunks_part(run_ctx &r, tspec *cs, int n, tparts_out &o) noexcept {
    ctx &c = r.c;
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w >= 2 && n == 1) return cchunk_team(r, cs[0], o);
    if (w <= 1 || n <= 1) {
        o.Ur.v.p[0] = 1, o.Ur.v.n = 1, o.Ur.v.e = 0, o.Ur.neg = false;
        o.Ui.v.n = 0, o.Ui.v.e = 0, o.Ui.neg = false;
        o.Dn.p[0] = 1, o.Dn.n = 1, o.Dn.e = 0;
        sval C{}, S{};
        val D{};
        for (int i = 0; i < n; ++i) {
            cchunk(r, cs[i].u, cs[i].sb, cs[i].N, C, S, D);
            cmul(r, o.Ur, o.Ui, C, S, cs[i].back);
            vmul(c, o.Dn, o.Dn, D);
        }
        return;
    }
    unsigned w0 = 0;
    const int n0 = chunk_split(cs, n, w, w0);
    frame_scope scope(c.e->stack);
    const int64_t cap = c.g.cap;
    auto take = [&] { return c.e->stack.take<limb>(size_t(cap + 2)); };
    tparts_out o0{{val{take(), 0, 0}, false}, {val{take(), 0, 0}, false}, val{take(), 0, 0}};
    tparts_out o1{{val{take(), 0, 0}, false}, {val{take(), 0, 0}, false}, val{take(), 0, 0}};
    tchunk_fork j{&r, {cs, cs + n0}, {n0, n - n0}, {&o0, &o1}};
    const tgeo tg{c.g, 0, false};
    tpart_quote q{tg, *c.tu};
    exec_fork(*c.e, w0, size_t(q.part(w0)), size_t(q.part(w - w0)), tchunk_fork_part, &j);
    // o = o0 o1 (the merge's products on r's ranks)
    std::memcpy(o.Ur.v.p, o0.Ur.v.p, size_t(o0.Ur.v.n) * 8), o.Ur.v.n = o0.Ur.v.n, o.Ur.v.e = o0.Ur.v.e, o.Ur.neg = o0.Ur.neg;
    std::memcpy(o.Ui.v.p, o0.Ui.v.p, size_t(o0.Ui.v.n) * 8), o.Ui.v.n = o0.Ui.v.n, o.Ui.v.e = o0.Ui.v.e, o.Ui.neg = o0.Ui.neg;
    cmul(r, o.Ur, o.Ui, o1.Ur, o1.Ui, false);
    vmul(c, o.Dn, o0.Dn, o1.Dn);
}
// (Ur + i Ui) / Dn *= the chunks' factors: one after the other on one rank, in parts on a team
void run_tchunks(run_ctx &r, tspec *cs, int n, sval &Ur, sval &Ui, val &Dn) noexcept {
    ctx &c = r.c;
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || n < 1) {
        sval C{}, S{};
        val D{};
        for (int i = 0; i < n; ++i) {
            TPROF(i ? 1 : 7, cchunk(r, cs[i].u, cs[i].sb, cs[i].N, C, S, D));   // (7: the first piece's splitting)
            TPROF(2, cmul(r, Ur, Ui, C, S, cs[i].back); vmul(c, Dn, Dn, D));
        }
        return;
    }
    frame_scope scope(c.e->stack);
    const int64_t cap = c.g.cap;
    auto take = [&] { return c.e->stack.take<limb>(size_t(cap + 2)); };
    tparts_out o{{val{take(), 0, 0}, false}, {val{take(), 0, 0}, false}, val{take(), 0, 0}};
    tchunks_part(r, cs, n, o);
    cmul(r, Ur, Ui, o.Ur, o.Ui, false);
    vmul(c, Dn, Dn, o.Dn);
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
    const int64_t na = Wd + 2, Dend = team_stop(astop(Wd), Wd, *c.e, ATAN_TEAM_STOP), P = std::min<int64_t>(Wd, 2 * std::max(Dend, D0) + 8),
                  saved = c.cut;
    tspec cs[TSPECS];
    int n = 0;
    // the low copy (the series' s, sh: free until atan_rest's series)
    sval UL{val{r.x.s, 0, 0}, U.neg}, VL{val{r.x.sh, 0, 0}, V.neg};
    auto low = [&](sval &L, const sval &F) {
        const int64_t m = std::min<int64_t>(F.v.n, P + 3);
        std::memcpy(L.v.p, F.v.p + (F.v.n - m), size_t(m) * 8);
        L.v.n = m, L.v.e = F.v.e + (F.v.n - m), L.neg = F.neg && m;
    };
    low(UL, U), low(VL, V);
    auto spin = [&](const val &u, int64_t sb, uint64_t N, uint64_t Nl, bool back) {   // a chunk: spec + low rotation
        cs[n] = tspec{u.n == 1 && u.p != nullptr ? u.p[0] : 0, u, sb, N, chunk_cost(N, sb, c.g.cap), back};
        if (u.n == 1) cs[n].u = val{nullptr, 1, 0};
        ++n;
        c.cut = P + 3;
        rotate_by(r, UL, VL, u, sb, Nl, back);
        c.cut = saved;
        SBN4_CHECKED_INVARIANT(UL.v.n <= Wd + 4 && VL.v.n <= Wd + 4, "fp trig: atan's copies within s and sh");
    };
    if (Dt >= 0) {   // the top word's pieces (atan_top's, atan_wide's with units)
        if (nf) {
            limb u1 = (nf << 32) | (wt >> 32), u2 = wt & 0xffffffffu;
            spin(val{&u1, 1, 0}, 32, terms_bits(-bitw(nf), Wd), terms_bits(-bitw(nf), P), !tneg);
            if (u2) spin(val{&u2, 1, 0}, 64, terms_bits(32, Wd), terms_bits(32, P), !tneg);
            A[Wd] = nf;
            fix_add(A, na, Wd - 1, &wt, 1, false);
        } else {
            int64_t d = wt ? __builtin_clzll(wt) : 64;
            for (int w0 : TRIG_TSPLIT) {   // (the team's split)
                const int wb = int(std::min<int64_t>(w0, 64 - d));
                if (wb <= 0) break;
                limb ui = (wt >> (64 - d - wb)) & (wb == 64 ? ~limb(0) : (limb(1) << wb) - 1);
                if (ui)
                    spin(val{&ui, 1, 0}, 64 * Dt + d + wb, terms_bits(64 * Dt + d, Wd), terms_bits(64 * Dt + d, P), !tneg);
                d += wb;
            }
            fix_add(A, na, Wd - Dt - 1, &wt, 1, tneg);
        }
    }
    limb *us = r.x.v;   // (the readings' u, each kept for its spec)
    int64_t uo = 0;
    for (int64_t D = D0; D < Dend;) {
        const int64_t L = std::min(D, Wd - 2 - D);
        if (L <= 0) break;
        int64_t un = 0;
        const bool qneg = VL.neg;
        const status st = read_angle(r, UL, VL, D, L, us + uo, un);
        if (!st.ok()) return st;
        if (un) {
            spin(val{us + uo, un, 0}, 64 * (D + L), terms_for(D, Wd), terms_for(D, P), !qneg);
            fix_add(A, na, Wd - D - L, us + uo, un, qneg);
            uo += un;
        }
        D += L;
    }
    for (int i = 0; i < n; ++i)
        if (!cs[i].u.p) cs[i].u = val{&cs[i].w, 1, 0};
    val Dn{r.x.Dn, 0, 0};   // (the factors' scale: it cancels in V / U)
    Dn.p[0] = 1, Dn.n = 1;
    run_tchunks(r, cs, n, U, V, Dn);
    return atan_rest(r, U, V, A, Wd, std::max(D0, Dend), out);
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
    tspec cs[TSPECS];   // (the chunks first, then run: one after the other, or in parts of the team, section 24)
    int n = 0;
    int64_t z0 = Wd;    // (v's limbs from z0 up are consumed: zeroed after the run)
    {
        const limb nf = v[Wd], t = v[Wd - 1];
        int64_t d = nf || !t ? 0 : __builtin_clzll(t);
        const bool team = c.e->team.t && c.e->team.width >= 2;
        const int *sp = team ? TRIG_TSPLIT : TSPLIT;
        const int nsp = team ? int(sizeof TRIG_TSPLIT / sizeof *TRIG_TSPLIT) : int(sizeof TSPLIT / sizeof *TSPLIT);
        for (int si = 0; si < nsp; ++si) {
            const int w = int(std::min<int64_t>(sp[si], 64 - d));
            if (w <= 0) break;
            limb ui = (t >> (64 - d - w)) & (w == 64 ? ~limb(0) : (limb(1) << w) - 1);
            if (d == 0 && nf) {   // (t < 2: the units 1 folded, x < 2)
                ui |= nf << w;
                cs[n] = tspec{ui, {}, w, terms_bits(-1, Wd), chunk_cost(terms_bits(-1, Wd), w, c.g.cap), back}, ++n;
            } else if (ui) {
                cs[n] = tspec{ui, {}, d + w, terms_bits(d, Wd), chunk_cost(terms_bits(d, Wd), d + w, c.g.cap), back}, ++n;
            }
            d += w;
        }
        z0 = Wd - 1;
    }
    for (int64_t D0 = 1, L = 1; D0 < Wd && D0 < Dend; D0 += L, L = D0) {
        if (D0 + L > Wd) L = Wd - D0;
        val u{v + (Wd - D0 - L), L, 0};
        trim(u);
        if (u.n) cs[n] = tspec{0, u, 64 * (D0 + L), terms_for(D0, Wd), chunk_cost(terms_for(D0, Wd), 64 * (D0 + L), c.g.cap), back}, ++n;
        z0 = Wd - D0 - L;
    }
    for (int i = 0; i < n; ++i)
        if (!cs[i].u.p) cs[i].u = val{&cs[i].w, 1, 0};
    SBN4_INVARIANT(n <= TSPECS, "fp trig: the chunks within their array");
    run_tchunks(r, cs, n, Ur, Ui, Dn);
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
        const int64_t h = v[Wd] ? TRIG_HALVE + 1 : std::max<int64_t>(0, TRIG_HALVE - zf);
        if (h > 0 && i >= 0) return sct_halved(r, z, x, fn, L2, k, Wd, v, a, h, out);
    }
    c.cut = Wd + 3;
    sval Ur{val{r.x.Ur, 0, 0}, false}, Ui{val{r.x.Ui, 0, 0}, false};
    val Dn{r.x.Dn, 0, 0};
    limb *sr = r.x.A, *cr = r.x.acc;
    eit(r, v, Wd, Ur, Ui, Dn, sr, cr);
    return sct_finish(r, z, x, fn, L2, k, Wd, Ur, Ui, Dn, sr, cr, false, a, false, out);
}

// ---- tiny arguments (trig_tiny: |x| < 2^-z, 5 z >= -64 L2 + 8): x -+ x^3 / d3 on grid G = L2 - 1 by integers (core/fp's
// tiny3 on the run's products), then cut to L2 ----
fxr tiny3(run_ctx &r, limb *z, const fx &x, int64_t L2, int64_t k, limb d3, bool plus) noexcept {
    ctx &c = r.c;
    const int64_t G = L2 - 1, nx = fp::len(x.ns), n = x.e - G + 1;   // grid G's limbs [0, n) and a spare
    limb *acc = r.x.acc;   // (n + 2 <= Wd + 4)
    for (int64_t i = 0; i < n + 2; ++i) acc[i] = 0;
    auto add_at = [&](const limb *v, int64_t vn, int64_t ve, bool sub) {   // acc +-= v B^ve on grid G (floored)
        unsigned long long cy = 0;
        for (int64_t j = 0; j < n + 1; ++j) {
            const int64_t i = G + j - ve;
            const limb w = i >= 0 && i < vn ? v[i] : 0;
            acc[j] = sub ? __builtin_subcll(acc[j], w, cy, &cy) : __builtin_addcll(acc[j], w, cy, &cy);
        }
    };
    add_at(x.d, nx, x.e - nx, false);
    // x^3: x cut to its top k + 3 limbs (x^3 < B^(3 x.e) <= B^(G + 2 x.e - ...): relative B^-(k + 2) of a term below the grid)
    const int64_t nt = std::min(nx, k + 3), et = x.e - nt;
    const limb *xt = x.d + (nx - nt);
    limb *X2 = c.b.lx, *X3 = c.b.lt;
    // x^2's top m2 limbs (its lower ones cost below B^(2 x.e - m2) |x| <= B^(G - 1): m2 = 3 x.e - G + 1 <= k / 2 + 2)
    const int64_t m2 = std::min<int64_t>(2 * nt, std::max<int64_t>(1, 3 * x.e - G + 1));
    mulx(c, c.b.prod, xt, nt, xt, nt);
    std::memcpy(X2, c.b.prod + (2 * nt - m2), size_t(m2) * 8);
    mulx(c, c.b.prod, X2, m2, xt, nt);
    const int64_t e3 = 3 * et + (2 * nt - m2), n3 = m2 + nt;
    for (int64_t j = 0; j < n + 1; ++j) {
        const int64_t i = G + j - e3;
        X3[j] = i >= 0 && i < n3 ? c.b.prod[i] : 0;
    }
    xp::div1(X3, X3, n + 1, d3);
    add_at(X3, n + 1, G, !plus);
    int64_t m = n;
    while (m && !acc[m]) --m;
    if (!m) return fxr{0, 0};
    if (m > k) m = k;
    for (int64_t i = 0; i < m; ++i) z[i] = acc[i + 1];
    while (m && !z[m - 1]) --m;
    return m ? fxr{L2 + m, uint64_t(m) | (x.ns & fp::sign_bit)} : fxr{0, 0};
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

// ---- with a basis (sections 17-19) ----
double basis_maxw(int64_t Wd) noexcept { return double(std::min<int64_t>(fp_trig_basis_wfac * 64 * Wd, fp_exp_basis_wcap)); }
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
    for (int j = 1; j < n; ++j) mx = std::max<int64_t>(mx, cc[j] < 0 ? -cc[j] : cc[j]);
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

// ---- asin, acos, atan2 (sections 21, 22) ----
// |a| > |b| (zero below every nonzero)
bool mag_gt(const fx &a, const fx &b) noexcept {
    const int64_t na = fp::len(a.ns), nb = fp::len(b.ns);
    if (!na) return false;
    if (!nb) return true;
    if (a.e != b.e) return a.e > b.e;
    for (int64_t i = 1; i <= std::max(na, nb); ++i) {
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
    const int64_t nx = fp::len(x.ns), F = std::min<int64_t>(2 * Wd + 4, nx - x.e);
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
        const int64_t D0 = std::max<int64_t>(0, X.e - Y.e - 1);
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

int64_t top_of(const fx &x, int fn, int64_t *lz) noexcept {
    switch (fp_trig_fn(fn)) {
    case fp_trig_fn::sin: return fp::sin_top(x);
    case fp_trig_fn::cos: return fp::cos_top(x);
    case fp_trig_fn::tan: return sbn4_fp_tan_top(&x, lz);
    case fp_trig_fn::asin: return fp::asin_top(x);
    case fp_trig_fn::acos: return fp::acos_top(x);
    default: return fp::atan_top(x);
    }
}

// the plan's k (the need) and function; x within the plan (tan: its pole's zero limbs lz <= k)
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, int fn, const tuning &tu,
           const fp_trig_basis *bs = nullptr, const fx *y = nullptr) noexcept {
    const tgeo t = tgeo_of(k, fn, bs != nullptr);
    if (e.stack.room(1) < own_bytes(t)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    run_ctx r{};
    r.c = ctx{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, {}, t.g, t.g.cap};
    take_all(e, t, r);
    r.bs = bs;
    uint64_t pb = 0;
    const status nq = needs(t, mul_limits{0, r.c.rule.threads}, tu, r.c.S, r.c.rule, pb);
    if (!nq.ok()) return nq;
    int64_t lz = 0;
    const bool a2 = fn == int(fp_trig_fn::atan2);
    const int64_t top = a2 ? fp::atan2_top(*y, x) : top_of(x, fn, &lz), L2 = top - k;
    if (a2) return atan2_general(r, z, *y, x, L2, k, out);
    if (fn != int(fp_trig_fn::cos) && fn != int(fp_trig_fn::acos) && fp::trig_tiny(x, 64 * L2 + 2)) {
        const bool s6 = fn == int(fp_trig_fn::sin) || fn == int(fp_trig_fn::asin);
        out = tiny3(r, z, x, L2, k, s6 ? 6 : 3, fn == int(fp_trig_fn::tan) || fn == int(fp_trig_fn::asin));
        return ok_status();
    }
    if (fn == int(fp_trig_fn::asin) || fn == int(fp_trig_fn::acos))
        return asin_general(r, z, x, fn == int(fp_trig_fn::acos), L2, k, out);
    // a basis where the working limbs are within its rows (L - 3) and the angle is not below B^-1 (smaller ones: the
    // burst from their depth)
    const bool use_b = bs && x.e >= 0 && (1 - L2) + 3 <= bs->v.head->L;
    if (fn == int(fp_trig_fn::atan)) return use_b ? atan_general_b(r, z, x, L2, k, out) : atan_general(r, z, x, L2, k, out);
    const int64_t Wd = (1 - L2) + (fn == int(fp_trig_fn::tan) && lz ? 2 * lz + 2 : 0);
    SBN4_INVARIANT(Wd <= twork(k, fn), "fp trig: the working limbs within the plan's");
    if (use_b && Wd + 3 <= bs->v.head->L) return sct_basis(r, z, x, fn, L2, k, Wd, out);
    return sct_general(r, z, x, fn, L2, k, Wd, out);
}

}  // namespace

int64_t fp_trig_kmax() noexcept { return BURST_MAX / 2 - 8; }

status fp_trig_query(int64_t k, fp_trig_fn fn, const mul_limits &lim, fp_trig_plan &p, const tuning &tu,
                     const fp_trig_basis *basis) noexcept {
    fp_trig_plan q{};
    q.k = k;
    q.fn = uint8_t(fn);
    q.nb = basis && basis->v.head ? uint8_t(basis->v.head->n) : 0;
    q.threads = lim.threads ? lim.threads : 1;
    if (k <= core::fp::trig_max_limbs && fn != fp_trig_fn::tan) {
        q.s_kernel = 1;
        p = q;
        return ok_status();
    }
    if (k > fp_trig_kmax()) return trig_detail::size_limit(k, fp_trig_kmax());
    const tgeo t = tgeo_of(k, int(fn), q.nb != 0);
    const uint64_t own = own_bytes(t);
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    slot S;
    mul_rule rule;
    uint64_t bytes = 0;
    const status r = needs(t, rest, tu, S, rule, bytes);
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok() || (lim.memory_bytes && lim.memory_bytes < own + bytes)) {
        // (needed: the quote without a limit; the products' and the divisions' needs past a failed one too)
        if ((short_room || !r.ok()) && !needs(t, mul_limits{0, lim.threads}, tu, S, rule, bytes).ok()) bytes = 0;
        return insufficient(own + bytes, lim.memory_bytes);
    }
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

fxr fp_trig_execute(const fp_trig_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                    const fp_trig_basis *basis) noexcept {
    SBN4_REQUIRE(p.fn != uint8_t(fp_trig_fn::atan2), "fp trig: atan2's plan runs on fp_atan2_execute");
    if (p.k <= 0) return {0, 0};
    const int fn = int(p.fn);
    int64_t lz = 0;
    const int64_t leps = 64 * (top_of(x, fn, &lz) - p.k) + 2;
    if (p.s_kernel || (fp_trig_fn(fn) == fp_trig_fn::tan && core::fp::tan_s_tier(x, leps))) {
        switch (fp_trig_fn(fn)) {
        case fp_trig_fn::sin: return sbn4_fp_sin(z, &x, leps);
        case fp_trig_fn::cos: return sbn4_fp_cos(z, &x, leps);
        case fp_trig_fn::tan: return sbn4_fp_tan(z, &x, leps);
        case fp_trig_fn::asin: return sbn4_fp_asin(z, &x, leps);
        case fp_trig_fn::acos: return sbn4_fp_acos(z, &x, leps);
        default: return sbn4_fp_atan(z, &x, leps);
        }
    }
    fxr out{};
    SBN4_REQUIRE(!p.nb || (basis && basis->v.head && basis->v.head->n == p.nb), "fp trig: the plan's basis");
    const status st = run(e, out, z, x, p.k, fn, tu, p.nb ? basis : nullptr);
    SBN4_INVARIANT(st.ok(), "fp trig: a plan's frame runs it");
    return out;
}

status fp_trig_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, fp_trig_fn fn, const tuning &tu,
                     const fp_trig_basis *basis) noexcept {
    SBN4_REQUIRE(fn != fp_trig_fn::atan2, "fp trig: atan2 on fp_atan2_fresh");
    const int f = int(fn);
    if (fn <= fp_trig_fn::tan && x.e > core::fp::trig_max_exp) return trig_detail::size_limit(x.e, core::fp::trig_max_exp);
    int64_t lz = 0;
    const int64_t k = top_of(x, f, &lz) - ((leps - 2) >> 6);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    const bool s = fn == fp_trig_fn::tan ? core::fp::tan_s_tier(x, leps) : k <= core::fp::trig_max_limbs;
    if (s) {
        switch (fn) {
        case fp_trig_fn::sin: out = sbn4_fp_sin(z, &x, leps); break;
        case fp_trig_fn::cos: out = sbn4_fp_cos(z, &x, leps); break;
        case fp_trig_fn::tan: out = sbn4_fp_tan(z, &x, leps); break;
        case fp_trig_fn::asin: out = sbn4_fp_asin(z, &x, leps); break;
        case fp_trig_fn::acos: out = sbn4_fp_acos(z, &x, leps); break;
        default: out = sbn4_fp_atan(z, &x, leps); break;
        }
        return ok_status();
    }
    if (fn == fp_trig_fn::tan && lz > k) return trig_detail::size_limit(lz, k);   // (or the pole's distance unknown)
    fp_trig_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_trig_query(k, fn, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_trig_execute(p, e, z, x, tu, basis);
    return ok_status();
}

fxr fp_atan2_execute(const fp_trig_plan &p, const exec &e, limb *z, const fx &y, const fx &x, const tuning &tu,
                     const fp_trig_basis *basis) noexcept {
    SBN4_REQUIRE(p.fn == uint8_t(fp_trig_fn::atan2), "fp atan2: an atan2 plan");
    if (p.k <= 0) return {0, 0};
    const int64_t leps = 64 * (fp::atan2_top(y, x) - p.k) + 2;
    if (p.s_kernel) return sbn4_fp_atan2(z, &y, &x, leps);
    SBN4_REQUIRE(!p.nb || (basis && basis->v.head && basis->v.head->n == p.nb), "fp trig: the plan's basis");
    fxr out{};
    const status st = run(e, out, z, x, p.k, int(fp_trig_fn::atan2), tu, p.nb ? basis : nullptr, &y);
    SBN4_INVARIANT(st.ok(), "fp trig: a plan's frame runs it");
    return out;
}
status fp_atan2_fresh(const exec &e, fxr &out, limb *z, const fx &y, const fx &x, int64_t leps, const tuning &tu,
                      const fp_trig_basis *basis) noexcept {
    const int64_t k = fp::atan2_need(y, x, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (k <= core::fp::trig_max_limbs) {
        out = sbn4_fp_atan2(z, &y, &x, leps);
        return ok_status();
    }
    fp_trig_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_trig_query(k, fp_trig_fn::atan2, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_atan2_execute(p, e, z, y, x, tu, basis);
    return ok_status();
}

// ---- the basis's view and the build's angles ----
status fp_trig_basis_open(const void *data, uint64_t bytes, fp_trig_basis &out) noexcept {
    status bad;
    bad.c = code::integrity;
    if (!data || (reinterpret_cast<uintptr_t>(data) & 7) || bytes < sizeof(fp_exp_basis_head) || bytes % 8) return bad;
    const auto *h = static_cast<const fp_exp_basis_head *>(data);
    if (h->magic != fp_trig_basis_magic || h->version != fp_trig_basis_version || h->n < 1 ||
        h->n > fp_exp_basis_primes_max || h->k < 1 || h->k > BURST_MAX || h->L < h->k + 8 || h->L > BURST_MAX + 64 ||
        h->levels > 4096 || h->bytes != bytes || bytes != fp_exp_basis_bytes(h->n, h->L, h->levels) ||
        h->check != fp_exp_basis_hash(data, bytes))
        return bad;
    const uint64_t *w = static_cast<const uint64_t *>(data) + sizeof(fp_exp_basis_head) / 8;
    // the norms: 2, then increasing primes 1 mod 4 below 2^20, each a^2 + b^2 (a > b > 0); the weights positive
    if (w[0] != 2) return bad;
    fp_trig_basis v{};
    v.ga[0] = v.gb[0] = 1;
    for (unsigned j = 1; j < h->n; ++j) {
        if (w[j] <= w[j - 1] || (w[j] & 3) != 1 || w[j] >= (uint64_t(1) << 20)) return bad;
        uint32_t a = 0, b = 1;
        for (; 2 * uint64_t(b) * b < w[j]; ++b) {
            const uint64_t a2 = w[j] - uint64_t(b) * b;
            uint64_t s = uint64_t(std::sqrt(double(a2)));
            while (s * s > a2) --s;
            while ((s + 1) * (s + 1) <= a2) ++s;
            if (s * s == a2) {
                a = uint32_t(s);
                break;
            }
        }
        if (!a) return bad;
        v.ga[j] = a, v.gb[j] = b;
    }
    for (unsigned j = 0; j < h->n; ++j)
        if (int64_t(w[h->n + j]) < 1 || int64_t(w[h->n + j]) > (1 << 20)) return bad;
    v.v.head = h;
    v.v.primes = w;
    v.v.omega = reinterpret_cast<const int64_t *>(w + h->n);
    v.v.logs = w + 2 * uint64_t(h->n);
    v.v.levels = w + 2 * uint64_t(h->n) + uint64_t(h->n) * uint64_t(h->L + 1);
    out = v;
    return ok_status();
}
uint64_t fp_trig_angle_bytes(int64_t L, uint32_t threads, const tuning &tu) noexcept {
    const tgeo t = tgeo_of(L + 1, int(fp_trig_fn::atan));
    slot S;
    mul_rule rule;
    uint64_t b = 0;
    if (!needs(t, mul_limits{0, threads ? threads : 1u}, tu, S, rule, b).ok()) return ~uint64_t(0);
    return own_bytes(t) + b;
}
void fp_trig_angle(const exec &e, limb *out, uint64_t a, uint64_t b, int64_t L, const tuning &tu) noexcept {
    SBN4_REQUIRE(a >= b && b > 0 && a < (uint64_t(1) << 32) && L >= 1, "fp trig: an angle's integers");
    const tgeo t = tgeo_of(L + 1, int(fp_trig_fn::atan));
    frame_scope scope(e.stack);
    run_ctx r{};
    r.c = ctx{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, {}, t.g, t.g.cap};
    take_all(e, t, r);
    uint64_t pb = 0;
    const status nq = needs(t, mul_limits{0, r.c.rule.threads}, tu, r.c.S, r.c.rule, pb);
    SBN4_INVARIANT(nq.ok(), "fp trig: an angle's frame");
    const int64_t Wd = L + 1;
    r.c.cut = Wd + 3;
    const limb ya = b, xa = a;
    const fx Y{&ya, 1, 1}, X{&xa, 1, 1};
    limb *o = r.x.acc;
    const status st = atan_core(r, Y, X, Wd, 0, o);
    SBN4_INVARIANT(st.ok(), "fp trig: an angle");
    // out = 2 o / B (the lowest limb dropped): L + 1 limbs, the units on top
    for (int64_t i = 0; i <= L; ++i) out[i] = (o[i + 1] << 1) | (o[i] >> 63);
}

}  // namespace sbn4::plan
