// SPDX-License-Identifier: LGPL-3.0-or-later
// exp and expm1 above the S tier (plan/fexp.hpp; docs/proofs/fp-exp.md sections 10-17).
#include "plan/fexp.hpp"
#include "core/fp/exp_parts.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "plan/slot.hpp"
#include <cmath>

namespace sbn4::plan {

namespace {

namespace xp = core::fp::xp;
namespace tb = core::fp::gen;
using core::limb;
using fp::fx;
using fp::fxr;
using u128 = unsigned __int128;
constexpr int NP = tb::plog_count;
status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}
constexpr int MMAX = 32;      // the series' blocks at most
constexpr int DEPTH = 26;     // the binary splitting's levels at most (N < 2^25 terms)
constexpr int JMAX = 6;       // bit-burst chunks before the series at most

// ---- sizes (limbs) from k: the working fraction limbs W + 1 <= k + 2 (W <= k + 1, docs/proofs/fp-exp.md 1) ----
struct geo {
    int64_t WF, Wd, cap, pm;
};
geo geo_of(int64_t k) noexcept {
    geo g;
    g.WF = k + 3;        // x's fraction limbs (t's top Wd + 1 of them)
    g.Wd = k + 2;        // the working limbs W + 1 (one guard limb)
    g.cap = g.Wd + 3;    // a cut value's limbs (the bit-burst's values, the products' accumulators)
    g.pm = g.Wd + 2;     // P and Q: below 2^(64 Wd) together (the weight bound)
    return g;
}
struct bufs {
    limb *T, *t, *acc, *y, *ws, *s, *sh, *q, *root, *prod, *P, *Q, *pw, *stk, *lx, *lt, *num, *den, *NUM, *DEN, *div, *v;
};
// the burst arena: the power table (DEPTH values), the recursion's pending left results (two per level), the leaf's
// two growing integers
constexpr int64_t pw_limbs(const geo &g) noexcept { return int64_t(DEPTH) * (g.cap + 1); }
constexpr int64_t stk_limbs(const geo &g) noexcept { return int64_t(DEPTH) * 2 * (g.cap + 2); }
constexpr int64_t leaf_limbs(const geo &g) noexcept { return g.cap + 80; }
template <class F>
void layout(const geo &g, F &&take) noexcept {   // every buffer once, in order (the quote sums the same takes)
    take(g.WF + 1);                               // T
    take(g.WF);                                   // t
    take(g.Wd + 2);                               // acc
    take(g.Wd + 3);                               // y
    take(int64_t(MMAX + 5) * (g.Wd + 3) + 8);     // ws (series_rect)
    take(g.Wd + 4), take(g.Wd + 4), take(g.Wd + 4);   // s, sh, q
    take(g.Wd + 8);                               // root
    take(2 * g.cap + 2);                          // prod: the slot's output room
    take(g.pm), take(g.pm);                       // P, Q
    take(pw_limbs(g)), take(stk_limbs(g)), take(leaf_limbs(g)), take(leaf_limbs(g));   // pw, stk, lx, lt
    take(int64_t(JMAX) * (g.cap + 2)), take(int64_t(JMAX) * (g.cap + 2));   // num, den (the chunks')
    take(g.cap + 2), take(g.cap + 2);             // NUM, DEN
    take(g.cap + 8);                              // div: the quotient
    take(3 * g.cap + 16);                         // v: expm1's exp (w), the tiny path's x^2 and x^3
}
uint64_t own_bytes(const geo &g) noexcept {
    uint64_t b = 0;
    layout(g, [&](int64_t n) { b += take_bytes(uint64_t(n) * 8); });
    return b;
}
bufs take_bufs(const exec &e, const geo &g) noexcept {
    limb *p[22];
    int i = 0;
    layout(g, [&](int64_t n) { p[i++] = e.stack.take<limb>(size_t(n)); });
    return bufs{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14],
                p[15], p[16], p[17], p[18], p[19], p[20], p[21]};
}

// ---- the run's context: the exec, the product slot, the buffers ----
struct ctx {
    const exec *e;
    mul_rule rule;
    slot S;
    const tuning *tu;
    bufs b;
    geo g;
};
// r (an + bn limbs) = a b exactly on the slot (a, b at most cap limbs each)
void mulx(ctx &c, limb *r, const limb *a, int64_t an, const limb *b, int64_t bn) noexcept {
    slot_product(*c.e, r, a, size_t(an), b, size_t(bn), c.S, c.rule);
}
// r (n limbs) = floor(a b / B^n) for n-limb fractions a, b: the exact product's top n limbs (the series' high product)
void hmul(ctx &c, limb *r, const limb *a, const limb *b, int64_t n) noexcept {
    int64_t na = n, nb = n;
    while (na && !a[na - 1]) --na;
    while (nb && !b[nb - 1]) --nb;
    for (int64_t i = 0; i < n; ++i) r[i] = 0;
    if (!na || !nb) return;
    mulx(c, c.b.prod, a, na, b, nb);
    for (int64_t i = n; i < na + nb; ++i) r[i - n] = c.b.prod[i];
}

// ---- the multi-prime reduction (docs/proofs/fp-exp.md 11) ----
// acc (w fraction limbs, two integer limbs; two's complement) = base (w fraction limbs) - sum_j c_j L_j, L_j the top w
// fraction limbs of plog[j] and its integer limb
void dot(limb *acc, const limb *base, int64_t w, const int64_t *c) noexcept {
    for (int64_t i = 0; i < w; ++i) acc[i] = base[i];
    acc[w] = acc[w + 1] = 0;
    for (int j = 0; j < NP; ++j) {
        if (!c[j]) continue;
        const limb *L = tb::plog[j] + (tb::plog_limbs - w);
        const limb a = limb(c[j] < 0 ? -c[j] : c[j]);
        unsigned long long cy = 0;
        limb hi = 0;
        for (int64_t i = 0; i <= w; ++i) {
            const u128 p = u128(L[i]) * a + hi;
            hi = limb(p >> 64);
            acc[i] = c[j] > 0 ? __builtin_subcll(acc[i], limb(p), cy, &cy) : __builtin_addcll(acc[i], limb(p), cy, &cy);
        }
        acc[w + 1] = c[j] > 0 ? __builtin_subcll(acc[w + 1], hi, cy, &cy) : __builtin_addcll(acc[w + 1], hi, cy, &cy);
    }
}
double to_double(const limb *acc, int64_t w) noexcept {   // acc's value (approximately)
    const bool neg = acc[w + 1] >> 63;
    double d = 0;
    for (int64_t i = w + 1; i >= (w > 3 ? w - 3 : 0); --i) {
        const limb v = neg ? ~acc[i] : acc[i];
        d += std::ldexp(double(v), int(64 * (i - w)));
    }
    return neg ? -d : d;
}
// The greedy descent through the relations (arb's _arb_log_reduce_fixed, written anew): t (Wd limbs) - sum c_j log p_j
// tracked in double, resynchronized every 8 rows from a 6-limb dot; each row subtracts the nearest multiple of its eps
// while the weight sum_{j > 0} |c_j| log2 p_j stays within maxw bits (P and Q below 2^maxw). The residual exact into
// acc, its magnitude (a negative one negated: returns true; exp(t') = 1 / exp(|t'|), no lift: a row's coefficients
// would leave the weight bound)
bool reduce_primes(const limb *tw, int64_t Wd, int64_t *c, limb *acc) noexcept {
    for (int j = 0; j < NP; ++j) c[j] = 0;
    const int64_t w6 = Wd < 6 ? Wd : 6;
    limb a6[8];
    dot(a6, tw + (Wd - w6), w6, c);
    double dx = to_double(a6, w6);
    const double maxw = 64.0 * double(Wd);
    double lg[NP];
    for (int j = 0; j < NP; ++j) lg[j] = std::log2(double(tb::plog_primes[j]));
    for (int i = 0; i < tb::exp_rel_count; ++i) {
        const double e = tb::exp_rel_eps[i], k = std::floor(dx / e + 0.5);
        if (k != 0) {
            int64_t nc[NP];
            double w = 0;
            for (int j = 0; j < NP; ++j) {
                nc[j] = c[j] + int64_t(k) * tb::exp_rel[i][j];
                if (j) w += double(nc[j] < 0 ? -nc[j] : nc[j]) * lg[j];
            }
            if (w > maxw) break;
            for (int j = 0; j < NP; ++j) c[j] = nc[j];
            dx -= k * e;
        }
        if (i % 8 == 7) {
            dot(a6, tw + (Wd - w6), w6, c);
            dx = to_double(a6, w6);
        }
    }
    dot(acc, tw, Wd, c);
    if (!(acc[Wd + 1] >> 63)) return false;
    unsigned long long cy = 1;
    for (int64_t i = 0; i < Wd + 2; ++i) acc[i] = __builtin_addcll(~acc[i], 0, cy, &cy);
    return true;
}
// P = prod_{j >= 1} p_j^e_j (e_j >= 0) into P (returns its limbs): one squaring per exponent bit, the odd-subset
// product a word (FLINT's vector exponentiation)
int64_t prime_power(ctx &c, limb *P, const int64_t *e) noexcept {
    int64_t mx = 0;
    for (int j = 1; j < NP; ++j) mx = e[j] > mx ? e[j] : mx;
    P[0] = 1;
    int64_t n = 1;
    if (!mx) return 1;
    for (int b = 63 - __builtin_clzll(uint64_t(mx)); b >= 0; --b) {
        if (n > 1 || P[0] > 1) {
            mulx(c, c.b.prod, P, n, P, n);
            n *= 2;
            while (n > 1 && !c.b.prod[n - 1]) --n;
            std::memcpy(P, c.b.prod, size_t(n) * 8);
        }
        limb m = 1;
        for (int j = 1; j < NP; ++j)
            if (e[j] >> b & 1) m *= tb::plog_primes[j];
        if (m > 1) {
            const limb cy = core::mul_1(P, P, size_t(n), m);
            if (cy) P[n++] = cy;
        }
    }
    return n;
}

// ---- values m B^e cut to cap limbs (the bit-burst's) ----
struct val {
    limb *p;
    int64_t n, e;   // p[0 .. n) B^e, p[n - 1] != 0 (n = 0: zero)
};
void trim(val &x) noexcept {
    while (x.n && !x.p[x.n - 1]) --x.n;
}
void cut_to(val &x, int64_t cap) noexcept {
    if (x.n > cap) {
        const int64_t d = x.n - cap;
        std::memmove(x.p, x.p + d, size_t(cap) * 8);
        x.n = cap, x.e += d;
    }
}
// dst = a b cut to cap (dst room cap + 1; dst may be a or b)
void vmul(ctx &c, val &dst, const val &a, const val &b) noexcept {
    if (!a.n || !b.n) {
        dst.n = 0, dst.e = 0;
        return;
    }
    mulx(c, c.b.prod, a.p, a.n, b.p, b.n);
    int64_t n = a.n + b.n, e = a.e + b.e;
    while (n && !c.b.prod[n - 1]) --n;
    const int64_t d = n > c.g.cap ? n - c.g.cap : 0;
    std::memcpy(dst.p, c.b.prod + d, size_t(n - d) * 8);
    dst.n = n - d, dst.e = e + d;
}
// dst = a + b cut to cap (both nonnegative; the smaller's limbs below dst's window dropped; dst room cap + 2, distinct)
void vadd(ctx &c, val &dst, const val &a, const val &b) noexcept {
    if (!a.n || !b.n) {
        const val &s = a.n ? a : b;
        std::memmove(dst.p, s.p, size_t(s.n) * 8);
        dst.n = s.n, dst.e = s.e;
        return;
    }
    const int64_t top = std::max(a.e + a.n, b.e + b.n), lo = std::max(std::min(a.e, b.e), top - c.g.cap - 1);
    const int64_t n = top - lo + 1;
    for (int64_t i = 0; i < n; ++i) dst.p[i] = 0;
    for (const val *x : {&a, &b}) {
        unsigned long long cy = 0;
        int64_t i = 0;
        for (; i < x->n; ++i) {
            const int64_t at = x->e + i - lo;
            if (at < 0) continue;
            dst.p[at] = __builtin_addcll(dst.p[at], x->p[i], cy, &cy);
        }
        for (int64_t at = x->e + x->n - lo; cy && at < n; ++at) dst.p[at] = __builtin_addcll(dst.p[at], 0, cy, &cy);
    }
    dst.n = n, dst.e = lo;
    trim(dst);
    cut_to(dst, c.g.cap);
}

// ---- the binary splitting of exp(u / B^s) - 1 = T / (Q B^(s N)) (docs/proofs/fp-exp.md 12) ----
struct bctx {
    ctx *c;
    val u;
    int64_t s;          // the per-term shift in limbs
    val *pw;            // pw[i] = u^(2^i) (cut)
    limb *stk;          // the pending left values: two per level
};
// [a, b), u one limb: Horner, T_i = u (Q_(i+1) B^(s len) + T_(i+1)), Q_i = (i + 1) Q_(i+1) (exact, then cut)
void leaf(bctx &B, val &T, val &Q, uint64_t a, uint64_t b) noexcept {
    ctx &c = *B.c;
    limb *X = c.b.lx, *Y = c.b.lt;
    const limb u = B.u.p[0];
    int64_t tn = 0, qn = 1;
    limb *Tp = Y;
    Q.p[0] = 1;
    uint64_t len = 0;
    for (uint64_t i = b; i-- > a;) {
        const int64_t off = B.s * int64_t(len), xn = std::max(tn, qn + off) + 1;
        for (int64_t j = 0; j < xn; ++j) X[j] = 0;
        std::memcpy(X + off, Q.p, size_t(qn) * 8);
        unsigned long long cy = 0;
        for (int64_t j = 0; j < tn; ++j) X[j] = __builtin_addcll(X[j], Tp[j], cy, &cy);
        for (int64_t j = tn; cy && j < xn; ++j) X[j] = __builtin_addcll(X[j], 0, cy, &cy);
        int64_t nn = xn;
        const limb hi = core::mul_1(X, X, size_t(nn), u);
        if (hi) X[nn++] = hi;
        while (nn && !X[nn - 1]) --nn;
        std::swap(X, Tp);
        tn = nn;
        const limb qh = core::mul_1(Q.p, Q.p, size_t(qn), limb(i + 1));
        if (qh) Q.p[qn++] = qh;
        ++len;
    }
    // T into its room (cut)
    const int64_t d = tn > c.g.cap ? tn - c.g.cap : 0;
    std::memcpy(T.p, Tp + d, size_t(tn - d) * 8);
    T.n = tn - d, T.e = d;
    Q.n = qn, Q.e = 0;
    trim(T);
    cut_to(Q, c.g.cap);
}
// [a, b): T, Q (rooms cap + 2 each) at stack level lv
void bs(bctx &B, val &T, val &Q, uint64_t a, uint64_t b, int lv) noexcept {
    ctx &c = *B.c;
    if (B.u.n == 1 && b - a <= 32 && 33 * B.s <= c.g.cap) return leaf(B, T, Q, a, b);   // (the leaf's X within cap + 80)
    if (b - a == 1) {   // T = u, Q = a + 1
        std::memcpy(T.p, B.u.p, size_t(B.u.n) * 8);
        T.n = B.u.n, T.e = B.u.e;
        Q.p[0] = limb(a + 1), Q.n = 1, Q.e = 0;
        return;
    }
    const unsigned i = 63 - unsigned(__builtin_clzll(b - a - 1));
    const uint64_t m = a + (uint64_t(1) << i);
    val TL{B.stk + int64_t(lv) * 2 * (c.g.cap + 2), 0, 0}, QL{TL.p + (c.g.cap + 2), 0, 0};
    bs(B, TL, QL, a, m, lv + 1);
    bs(B, T, Q, m, b, lv + 1);   // T, Q: the right part
    // T = T_L Q_R B^(s (b - m)) + u^(m - a) T_R ; Q = Q_L Q_R
    val A{c.b.lx, 0, 0}, Bv{c.b.lt, 0, 0};
    vmul(c, A, TL, Q);
    A.e += B.s * int64_t(b - m);
    vmul(c, Bv, B.pw[i], T);
    vadd(c, T, A, Bv);
    vmul(c, Q, QL, Q);
}
// the terms N of exp(x), x < B^-D (x < 1 for D = 0): sum_{k > N} x^k / k! < B^-(Wd + 1)
uint64_t burst_terms(int64_t D, int64_t Wd) noexcept {
    uint64_t N = 1;
    double lf = 0;
    for (;; ++N) {
        lf += std::log2(double(N + 1));
        if (double(N + 1) * 64.0 * double(D) + lf >= 64.0 * double(Wd + 1) + 4) return N;
    }
}
// J chunks of f (Wd limbs, f < B^-D0): (D, L) = (D0, D0), (2 D0, 2 D0), ... their numerators Q B^(sN) + T and
// denominators Q B^(sN) into num[j], den[j]; returns the depth reached (f's limbs above it are consumed: zeroed)
int64_t burst(ctx &c, limb *f, int64_t Wd, int64_t D0, int J, val *num, val *den, int &nj) noexcept {
    int64_t D = D0, L = D0 > 0 ? D0 : 1;
    nj = 0;
    for (int jc = 0; D < Wd && jc < J; ++jc) {
        if (D + L > Wd) L = Wd - D;
        val u{f + (Wd - D - L), L, 0};
        trim(u);
        if (u.n) {
            const uint64_t N = burst_terms(D, Wd);
            val pw[DEPTH];
            pw[0] = val{c.b.pw, u.n, 0};
            std::memcpy(c.b.pw, u.p, size_t(u.n) * 8);
            int np = 1;
            while ((uint64_t(1) << np) < N) {
                pw[np] = val{c.b.pw + int64_t(np) * (c.g.cap + 1), 0, 0};
                vmul(c, pw[np], pw[np - 1], pw[np - 1]);
                ++np;
            }
            bctx B{&c, u, D + L, pw, c.b.stk};
            val T{num[nj].p, 0, 0}, Q{den[nj].p, 0, 0};
            bs(B, T, Q, 0, N, 0);
            // den = Q B^(s N), num = den + T
            Q.e += B.s * int64_t(N);
            val S{c.b.NUM, 0, 0};
            vadd(c, S, Q, T);
            std::memcpy(num[nj].p, S.p, size_t(S.n) * 8);
            num[nj].n = S.n, num[nj].e = S.e;
            den[nj] = Q;
            ++nj;
        }
        for (int64_t i = Wd - D - L; i < Wd - D; ++i) f[i] = 0;
        D += L, L = D;
    }
    return D;
}

// ---- the series on the rest: sinh, then exp = sinh + sqrt(1 + sinh^2) (docs/proofs/fp-exp.md 13) ----
int lead_zeros(const limb *f, int64_t Wd) noexcept {   // f's leading zero bits (Wd limbs; 64 Wd for zero)
    int64_t z = 0, i = Wd - 1;
    while (i >= 0 && !f[i]) --i, z += 64;
    if (i >= 0) z += __builtin_clzll(f[i]);
    return int(z < 64 * Wd ? z : 64 * Wd);
}
// y (Wd + 1 limbs) = exp(f), f (Wd limbs) < 2^-R, R >= 64 ... (f's top limb zero)
status exp_sinh(ctx &c, const limb *f, int64_t Wd, limb *y) noexcept {
    const int R = lead_zeros(f, Wd);
    for (int64_t i = 0; i <= Wd; ++i) y[i] = 0;
    y[Wd] = 1;
    if (R >= 64 * Wd) return ok_status();
    limb *s = c.b.s, *sh = c.b.sh, *q = c.b.q;
    hmul(c, s, f, f, Wd);   // s = f^2 < 2^-2R
    int N = 1;
    {
        double lf = 0;
        for (;; ++N) {
            lf += std::log2(double(2 * N)) + std::log2(double(2 * N + 1));
            if (double(N + 1) * 2.0 * R + lf >= 64.0 * double(Wd) + 3) break;
        }
    }
    int m = 1;
    while ((m + 1) * (m + 1) * 3 <= 2 * N) ++m;
    m = m < 4 ? 4 : m > MMAX ? MMAX : m;
    if (m > N + 1) m = N + 1;
    limb *Sg = c.b.root;   // (the root's buffer first holds the series)
    xp::series_rect(s, Wd, 2 * R, N, m, Sg, c.b.ws, [&](limb *r, const limb *a, const limb *b, int64_t n) {
        hmul(c, r, a, b, n); }, [](int k) { return limb(2 * k + 2) * limb(2 * k + 3); });
    // sinh = f S = f + f (S - 1)
    hmul(c, sh, f, Sg, Wd);
    {
        unsigned long long cy = 0;
        for (int64_t i = 0; i < Wd; ++i) sh[i] = __builtin_addcll(sh[i], f[i], cy, &cy);
        // (sinh < 1: no carry out)
    }
    // q = 1 + sinh^2 (Wd + 1 limbs), root = sqrt(q) at Wd fraction limbs: as it is where the frame has its room, else
    // at the plan's shape (q padded below to c.g.Wd + 1 limbs, root at c.g.Wd fraction limbs; quoted, section 15: the
    // fp routes' needs are not monotone in the shape)
    hmul(c, q, sh, sh, Wd);
    q[Wd] = 1;
    fxr rs;
    status st = fp_sqrt_call(*c.e, rs, c.b.root, fx{q, 1, uint64_t(Wd + 1)}, -64 * Wd + 2, *c.tu);
    if (st.c == code::insufficient && Wd < c.g.Wd) {   // (a failed call took nothing and wrote nothing)
        const int64_t d = c.g.Wd - Wd;
        std::memmove(q + d, q, size_t(Wd + 1) * 8);
        for (int64_t i = 0; i < d; ++i) q[i] = 0;
        st = fp_sqrt_call(*c.e, rs, c.b.root, fx{q, 1, uint64_t(c.g.Wd + 1)}, -64 * c.g.Wd + 2, *c.tu);
    }
    if (!st.ok()) return st;
    // y = root + sinh (root in [1, 2) on grid -Wd, or -c.g.Wd padded: its limbs below -Wd dropped)
    const int64_t nr = fp::len(rs.ns), gr = rs.e - nr;
    for (int64_t i = 0; i <= Wd; ++i) y[i] = 0;
    for (int64_t i = 0; i < nr; ++i) {
        const int64_t at = gr + Wd + i;
        if (at >= 0 && at <= Wd) y[at] = c.b.root[i];
    }
    unsigned long long cy = 0;
    for (int64_t i = 0; i < Wd; ++i) y[i] = __builtin_addcll(y[i], sh[i], cy, &cy);
    y[Wd] += cy;
    return ok_status();
}

// The bit-burst chunks before the series, by W (measured on this code 2026-11-04, bench/runs/2026-11-04_exp_large
// README 3: none to 1120 limbs, 2 to 1360, then 3; 4 never ahead to 4000)
int chunks_of(int64_t W) noexcept { return W <= 1120 ? 0 : W <= 1360 ? 2 : 3; }

// ---- exp(x) on grid L2 at k limbs by the dioph method into z (docs/proofs/fp-exp.md 10) ----
status dioph_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out) noexcept {
    const geo &g = c.g;
    const bool neg = x.ns & fp::sign_bit;
    const int64_t WF = k + 3;
    xp::scaled(c.b.T, x, WF);
    const int64_t q = xp::reduce_log2(c.b.T, c.b.t, tb::plog[0] + (tb::plog_limbs - WF), WF, neg);
    const int64_t s = q - 64 * L2;
    if (s < -1) {
        out = fxr{0, 0};
        return ok_status();
    }
    const int64_t W = (s + 12 + 63) / 64, Wd = W + 1;
    SBN4_INVARIANT(Wd <= g.Wd, "fp exp: W within the plan's");
    const int J = chunks_of(W);   // (W below the plan's: expm1 at exp's limbs, exp_top one or more limbs high)
    const limb *tw = c.b.t + (WF - Wd);
    int64_t cr[NP];
    const bool tneg = reduce_primes(tw, Wd, cr, c.b.acc);   // t' = -acc (exp(t') = 1 / exp(acc))
    // exp(t') = (prod num_j / prod den_j) exp(rest)
    val num[JMAX], den[JMAX];
    for (int j = 0; j < JMAX; ++j)
        num[j] = val{c.b.num + int64_t(j) * (g.cap + 2), 0, 0}, den[j] = val{c.b.den + int64_t(j) * (g.cap + 2), 0, 0};
    int nj = 0;
    if (J > 0) (void)burst(c, c.b.acc, Wd, lead_zeros(c.b.acc, Wd) / 64, J, num, den, nj);
    status st = exp_sinh(c, c.b.acc, Wd, c.b.y);
    if (!st.ok()) return st;
    // NUM = y P prod num_j, DEN = Q prod den_j
    int64_t ep[NP] = {}, eq[NP] = {};
    for (int j = 1; j < NP; ++j) (cr[j] > 0 ? ep : eq)[j] = cr[j] > 0 ? cr[j] : -cr[j];
    const int64_t pn = prime_power(c, c.b.P, ep), qn = prime_power(c, c.b.Q, eq);
    val NUM{c.b.NUM, 0, 0}, DEN{c.b.DEN, 0, 0};
    {   // exp(|t'|)'s parts on NUM's side, or on DEN's for a negative t'
        val Y{c.b.y, Wd + 1, -Wd};
        trim(Y);
        std::memcpy(NUM.p, c.b.P, size_t(pn) * 8);
        NUM.n = pn, NUM.e = 0;
        std::memcpy(DEN.p, c.b.Q, size_t(qn) * 8);
        DEN.n = qn, DEN.e = 0;
        val &up = tneg ? DEN : NUM, &dn = tneg ? NUM : DEN;
        vmul(c, up, up, Y);
        for (int j = 0; j < nj; ++j) vmul(c, up, up, num[j]), vmul(c, dn, dn, den[j]);
    }
    // Yq = NUM / DEN within B^(top - Wd - 2) relative; DEN padded to cap limbs below (the quoted shape)
    if (DEN.n < g.cap) {
        const int64_t d = g.cap - DEN.n;
        std::memmove(DEN.p + d, DEN.p, size_t(DEN.n) * 8);
        for (int64_t i = 0; i < d; ++i) DEN.p[i] = 0;
        DEN.n = g.cap, DEN.e -= d;
    }
    // (as it is where the frame has its room, else at the plan's quotient limbs g.Wd + 2: quoted, section 15)
    const fx A{NUM.p, NUM.e + NUM.n, uint64_t(NUM.n)}, Bd{DEN.p, DEN.e + DEN.n, uint64_t(DEN.n)};
    fxr rq;
    st = fp_div_call(*c.e, rq, c.b.div, A, Bd, 64 * (A.e - Bd.e + 1 - (Wd + 2)) + 2, *c.tu);
    if (st.c == code::insufficient && Wd < g.Wd)
        st = fp_div_call(*c.e, rq, c.b.div, A, Bd, 64 * (A.e - Bd.e + 1 - (g.Wd + 2)) + 2, *c.tu);
    if (!st.ok()) return st;
    // y (W + 1 limbs) = floor(Yq 2^(q... c_0) B^W): Yq = div B^(rq.e - n), shifted by 64 (rq.e - n + W) + c_0 bits
    const int64_t nq = fp::len(rq.ns);
    const int64_t shb = 64 * (rq.e - nq + W) + cr[0];
    limb *y = c.b.y;
    for (int64_t i = 0; i <= W; ++i) {   // y[i] = bits [64 i, 64 i + 64) of div 2^shb
        const int64_t lo = 64 * i - shb;   // div's bit position of y[i]'s bit 0
        const int64_t li = lo >= 0 ? lo >> 6 : -((-lo + 63) >> 6);
        const unsigned bb = unsigned(lo - 64 * li);
        const limb a0 = li >= 0 && li < nq ? c.b.div[li] : 0, a1 = li + 1 >= 0 && li + 1 < nq ? c.b.div[li + 1] : 0;
        y[i] = bb ? (a0 >> bb) | (a1 << (64 - bb)) : a0;
    }
    out = xp::exp_cut(z, y, W, s, L2, k);
    return ok_status();
}

// expm1 from exp on grid L2 (ke limbs; w its value): w B^L2 - 1, cut to k limbs (core/fp/exp.cpp's tail)
fxr minus_one(limb *z, const limb *w, const fxr &r, int64_t L2, int64_t k, limb *v) noexcept {
    const int64_t nw = fp::len(r.ns), p1 = -L2;
    if (p1 < 0) {
        std::memcpy(z, w, size_t(nw) * 8);
        return fxr{r.e, uint64_t(nw)};
    }
    const int64_t nb = (nw > p1 + 1 ? nw : p1 + 1) + 1;
    for (int64_t i = 0; i < nb; ++i) v[i] = i < nw ? w[i] : 0;
    core::sub_1(v + p1, size_t(nb - p1), 1);
    const bool negv = v[nb - 1] >> 63;
    if (negv) {
        limb cc = 1;
        for (int64_t i = 0; i < nb; ++i) {
            const u128 d = u128(~v[i]) + cc;
            v[i] = limb(d);
            cc = limb(d >> 64);
        }
    }
    int64_t n = nb;
    while (n && !v[n - 1]) --n;
    if (!n) return fxr{0, 0};
    if (n > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | (negv ? fp::sign_bit : 0)};
    }
    std::memcpy(z, v, size_t(n) * 8);
    return fxr{L2 + n, uint64_t(n) | (negv ? fp::sign_bit : 0)};
}

// the products' and the fp routes' needs past the own buffers
status needs(const geo &g, const mul_limits &rest, const tuning &tu, slot &S, mul_rule &rule,
             uint64_t &bytes) noexcept {
    rule = mul_rule{&tu, rest.threads ? rest.threads : 1u, false};
    S = slot_of(size_t(g.cap), size_t(g.cap), rule);
    uint64_t b = slot_bytes(S);
    for (int64_t kk : {g.Wd, g.Wd + 1}) {   // (W = k or k + 1: the run's sqrt at Wd + 1, the division at Wd + 2 limbs)
        fp_plan a{}, d{};
        status st = fp_sqrt_query(kk, kk, rest, a, tu);
        if (!st.ok()) return st;
        b = std::max(b, a.frame_bytes);
        st = fp_div_query(kk + 1, g.cap, rest, d, tu);
        if (!st.ok()) return st;
        b = std::max(b, d.frame_bytes);
    }
    bytes = b;
    return ok_status();
}

// expm1 for tiny x (core::fp::expm1_tiny on grid L2: |x| < 2^-z, 4 z >= -64 L2 + 8): x + x^2 / 2 + x^3 / 6 on grid G = L2
// - 1 by integers (x cut to its top k + 3 limbs in the products: relative B^-(k + 2) of terms below |x|^2), then cut
// to L2 (docs/proofs/fp-exp.md 5, 14)
fxr tiny_expm1(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k) noexcept {
    const int64_t G = L2 - 1, nx = fp::len(x.ns), nt = nx < k + 3 ? nx : k + 3;
    const limb *xt = x.d + (nx - nt);
    const int64_t et = x.e - nt;   // xt's value xt B^et
    // the terms on grid G as integers in limbs [0, n): x, X2 / 2, X3 / 6 (n = x.e - G + 1)
    const int64_t n = x.e - G + 1;
    limb *acc = c.b.v, *X2 = acc + (n + 2), *X3 = c.b.prod;
    for (int64_t i = 0; i < n + 2; ++i) acc[i] = 0;
    // acc +-= floor(v B^ve / 2^shr) on grid G (v's limb i at ve + i - G; shr bits right first)
    auto add_at = [&](const limb *v, int64_t vn, int64_t ve, int shr, bool sub) {
        unsigned long long cy = 0;
        for (int64_t j = 0; j < n + 1; ++j) {   // acc's limb j: bits of v 2^-shr at grid G + j
            const int64_t at = G + j - ve;   // v's limb index (before the shift)
            auto vl = [&](int64_t i) { return i >= 0 && i < vn ? v[i] : limb(0); };
            const limb w = shr ? (vl(at) >> shr) | (vl(at + 1) << (64 - shr)) : vl(at);
            acc[j] = sub ? __builtin_subcll(acc[j], w, cy, &cy) : __builtin_addcll(acc[j], w, cy, &cy);
        }
    };
    const bool neg = x.ns & fp::sign_bit;   // |expm1(x)| = |x| -+ x^2 / 2 + |x|^3 / 6 (x^2 / 2 < |x| / 2: no borrow out)
    add_at(x.d, nx, x.e - nx, 0, false);
    // X2 = xt^2 (2 nt limbs, value B^(2 et)), X2 / 2
    mulx(c, X3, xt, nt, xt, nt);
    std::memcpy(X2, X3, size_t(2 * nt) * 8);
    add_at(X2, 2 * nt, 2 * et, 1, neg);
    // X3 = (X2's top nt limbs) xt, / 6 on grid G: floor(X3 B^e3 / 6) by div1 on the grid-extended integer
    mulx(c, X3, X2 + nt, nt, xt, nt);
    const int64_t e3 = 3 * et + nt, n3 = 2 * nt;   // X3's value X3 B^e3
    // X3 / 6 at grid G: the limbs from G up (those below dropped: < 1 unit of G), then div1 by 6
    limb *X6 = X2;   // (X2 consumed)
    const int64_t m6 = n + 1;
    for (int64_t j = 0; j < m6; ++j) {
        const int64_t i = G + j - e3;
        X6[j] = i >= 0 && i < n3 ? X3[i] : 0;
    }
    xp::div1(X6, X6, m6, 6);
    add_at(X6, m6, G, 0, false);
    // the sign: x's; the magnitude acc on grid G, cut to L2 (floor), at most k limbs
    int64_t nz = n;
    while (nz > 1 && !acc[nz]) --nz;
    // z = acc / B (grid L2): limbs 1 .. n
    int64_t m = n;
    while (m && !acc[m]) --m;
    if (!m) return fxr{0, 0};
    if (m > k) m = k;
    for (int64_t i = 0; i < m; ++i) z[i] = acc[i + 1];
    while (m && !z[m - 1]) --m;
    (void)nz;
    return m ? fxr{L2 + m, uint64_t(m) | (x.ns & fp::sign_bit)} : fxr{0, 0};
}

// expm1's exp limbs on its grid: below 4 k / 3 + 3 where the tiny path does not apply (docs/proofs/fp-exp.md 14)
int64_t expm1_exp_limbs(int64_t k) noexcept { return (4 * k) / 3 + 3; }

status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, bool m1, const tuning &tu) noexcept {
    const int64_t top = m1 ? fp::expm1_top(x) : fp::exp_top(x), L2 = top - k;
    const bool tiny = m1 && fp::expm1_tiny(x, 64 * L2 + 2);
    const int64_t ke = m1 && !tiny ? fp::exp_top(x) - L2 : k;   // exp's limbs on the grid (expm1: may exceed k)
    SBN4_INVARIANT(!m1 || tiny || ke <= expm1_exp_limbs(k), "fp expm1: exp's limbs within the plan's");
    const geo g = geo_of(m1 ? expm1_exp_limbs(k) : k);
    if (e.stack.room(1) < own_bytes(g)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    ctx c{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, take_bufs(e, g), g};
    uint64_t pb = 0;
    const status nq = needs(g, mul_limits{0, c.rule.threads}, tu, c.S, c.rule, pb);
    if (!nq.ok()) return nq;
    if (!m1) return dioph_exp(c, z, x, L2, k, out);
    if (tiny) {
        out = tiny_expm1(c, z, x, L2, k);
        return ok_status();
    }
    limb *w = c.b.v;
    fxr r{0, 0};
    if (ke > 0) {
        const status st = dioph_exp(c, w, x, L2, ke, r);
        if (!st.ok()) return st;
    }
    out = minus_one(z, w, r, L2, k, c.b.div);
    return ok_status();
}

}  // namespace

int64_t fp_exp_dioph_max() noexcept { return tb::plog_limbs - 3; }
int64_t fp_exp_kmax(bool m1) noexcept {
    if (!m1) return fp_exp_dioph_max();
    int64_t k = (3 * fp_exp_dioph_max()) / 4;
    while (expm1_exp_limbs(k) > fp_exp_dioph_max()) --k;
    return k;
}

status fp_exp_query(int64_t k, bool m1, const mul_limits &lim, fp_exp_plan &p, const tuning &tu) noexcept {
    fp_exp_plan q{};
    q.k = k;
    q.m1 = m1;
    q.threads = lim.threads ? lim.threads : 1;
    if (k <= core::fp::exp_max_limbs) {
        q.method = uint8_t(fp_exp_method::s_kernel);
        p = q;
        return ok_status();
    }
    // expm1 runs exp at exp's own limbs on its grid (or the tiny path)
    if (k > fp_exp_kmax(m1)) {
        status r;
        r.c = code::unsupported;
        r.about = subject::size_limit;
        r.needed = uint64_t(k);
        r.limit = uint64_t(fp_exp_kmax(m1));
        return r;
    }
    const int64_t kk = m1 ? expm1_exp_limbs(k) : k;
    q.method = uint8_t(fp_exp_method::dioph);
    const geo g = geo_of(kk);
    q.J = uint8_t(chunks_of(g.Wd - 1));
    const uint64_t own = own_bytes(g);
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                                lim.threads};
    slot S;
    mul_rule rule;
    uint64_t bytes = 0;
    const status r = needs(g, rest, tu, S, rule, bytes);
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok() || (lim.memory_bytes && lim.memory_bytes < own + bytes))
        return insufficient(own + bytes, lim.memory_bytes);
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

fxr fp_exp_execute(const fp_exp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_exp_method(p.method) == fp_exp_method::s_kernel) {
        const int64_t top = p.m1 ? fp::expm1_top(x) : fp::exp_top(x), leps = 64 * (top - p.k) + 2;
        return p.m1 ? sbn4_fp_expm1(z, &x, leps) : sbn4_fp_exp(z, &x, leps);
    }
    fxr out{};
    const status st = run(e, out, z, x, p.k, p.m1, tu);
    SBN4_INVARIANT(st.ok(), "fp exp: a plan's frame runs it");
    return out;
}

status fp_exp_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, bool m1, const tuning &tu) noexcept {
    const int64_t k = m1 ? fp::expm1_need(x, leps) : fp::exp_need(x, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (k <= core::fp::exp_max_limbs && fp::exp_need(x, leps) <= core::fp::exp_max_limbs) {
        out = m1 ? sbn4_fp_expm1(z, &x, leps) : sbn4_fp_exp(z, &x, leps);
        return ok_status();
    }
    fp_exp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_exp_query(k, m1, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    if (!q.ok()) return q;
    out = fp_exp_execute(p, e, z, x, tu);
    return ok_status();
}

}  // namespace sbn4::plan
