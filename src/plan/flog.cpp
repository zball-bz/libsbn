// SPDX-License-Identifier: LGPL-3.0-or-later
// log and log1p above the S tier (plan/flog.hpp; docs/proofs/fp-log.md sections 10-16).
#include "plan/flog.hpp"
#include "plan/fexp_parts.hpp"

namespace sbn4::plan {

using namespace fparts;   // (plan/fexp_parts.hpp)

namespace {

// ---- sizes (limbs; docs/proofs/fp-log.md 10) ----
// The run's working grid is G = L2 - 1 (one guard limb), its fraction limbs Wd = 1 - L2 = k + 1 - top: k or k + 1 for
// top 1 or 0, k + 1 + D0 within B^-D0 of 1 (top = -D0), where the tiny path leaves D0 <= k / 3: at most 4 k / 3 + 3
int64_t work_limbs(int64_t k) noexcept { return (4 * k) / 3 + 3; }
// The estimate's fraction limbs below its depth: dioph's reduction reads 6 (its doubles resynchronize from 6), Babai's
// levels up to 24 (fexp.cpp's WL), burst's top chunks 3 (64 bits rounded, the error far below 2^-66)
constexpr int64_t WT_DIOPH = 6, WT_BASIS = 24, WT_BURST = 3, WT_MAX = 24;
// The terms N of atanh(t) / t in u = t^2 < 2^-Ru at W fraction limbs: (N + 1) Ru >= 64 (W - 1) + 16 (core/fp/log.cpp's
// terms_of; the tail within the guard limb, section 3)
int atanh_terms(int64_t W, int64_t Ru) noexcept {
    const int64_t N = (64 * (W - 1) + 16 + Ru - 1) / Ru - 1;
    return int(N < 0 ? 0 : N);
}
// The dioph method's chunks after the reduction, by the working limbs (measured 2026-11-05, bench/runs/2026-11-05_log_large
// README 2: none to 880, then 3; 1 never ahead, 2 and 4 within 1-3 % of 3)
int log_chunks_of(int64_t W) noexcept { return W <= 880 ? 0 : 3; }
// The reduction's weight bound: sum_(j >= 1) |c_j| log2 p_j within wfac 64 Wd bits (P and Q are cut to the run's limbs:
// the bound sizes no buffer, only the exponents' squarings; measured 2026-11-05, README 2: twice to 2304 limbs, 3-7.5 %
// faster at 1024 .. 2048, 1-2 % slower from 2560; a cap at 64 4096 bits no better)
double wfac(int64_t W) noexcept { return W <= 2304 ? 2.0 : 1.0; }

geo lgeo_of(int64_t k, int method) noexcept {
    geo g;
    g.k = k;
    g.method = method;
    g.Wd = work_limbs(k);
    g.cap = g.Wd + 3;    // a cut value's limbs at most (U, V, the chunks' values, the products' accumulators)
    g.WF = WT_MAX + 4;   // the estimate's buffers
    g.pm = method == M_BURST ? 1 : g.cap + 2;   // (P and Q cut to the run's limbs)
    // the series' workspace (m + 3)(W + 3) + 8 for its blocks m: dioph's any (a run caps m to the quote), burst's and the
    // basis's from t < B^-burst_stop (W - 128 < 128 burst_stop: at most 66 terms from W 4096 on)
    const int mb = method == M_DIOPH ? MMAX : blocks_of(atanh_terms(g.Wd, 128 * burst_stop(g.Wd)) + 2);
    g.ws = int64_t(mb + 3) * (g.Wd + 3) + 8;
    g.arena = arena_of(g.Wd, g.cap);
    return g;
}
template <class F>
void layout(const geo &g, F &&take) noexcept {   // every buffer once, in order (the quote sums the same takes)
    take(g.WF);                                   // T: the estimate
    take(g.WF);                                   // t: its value mod log 2
    take(g.Wd + 4);                               // acc: the result (two's complement, Wd fraction limbs)
    take(g.Wd + 4);                               // y: the chunks' sum A (the same)
    take(g.ws);                                   // ws (series_odd)
    take(g.Wd + 4), take(g.Wd + 4), take(g.Wd + 4);   // s (u = t^2), sh (H), q (the high products)
    take(g.cap + 2);                              // root: U - V, then 2 atanh(t)
    take(2 * g.cap + 2);                          // prod: the slot's output room
    take(g.pm), take(g.pm);                       // P, Q
    take(g.arena);                                // ar: the power table and the pending left values
    take(leaf_limbs(g)), take(leaf_limbs(g));     // lx, lt
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // cn, cd, cs: a chunk's T, Q, S; U + V
    take(g.cap + 2), take(g.cap + 2);             // NUM, DEN: U, V
    take(g.cap + 8);                              // div: the quotients
    take(3 * g.cap + 16);                         // v: y = 1 + x, a reading's limbs, the tiny path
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

// the products' and the divisions' needs past the own buffers: the slot (cap x cap), the final division and a
// reading's fallback at Wd + 4 quotient limbs over cap, e's at cap + 1 (burst)
status needs(const geo &g, const mul_limits &rest, const tuning &tu, slot &S, mul_rule &rule,
             uint64_t &bytes) noexcept {
    rule = mul_rule{&tu, rest.threads ? rest.threads : 1u, false};
    S = slot_of(size_t(g.cap), size_t(g.cap), rule);
    uint64_t b = slot_bytes(S);
    fp_plan d{};
    status st = fp_div_query(g.Wd + 4, g.cap, rest, d, tu);
    if (!st.ok()) return st;
    b = std::max(b, d.frame_bytes);
    if (g.method == M_BURST) {
        st = fp_div_query(g.cap + 1, g.cap, rest, d, tu);
        if (!st.ok()) return st;
        b = std::max(b, d.frame_bytes);
    }
    b = std::max(b, chunks_bytes(g, tu, rule.threads, chunk_specs_max(g.Wd)));   // (the chunks' parts on a team, section 17)
    bytes = b;
    return ok_status();
}

// ---- fixed point: two's complement, n limbs ----
// a += (-1)^neg v B^at (v: nv limbs, at + nv <= n)
void fix_add(limb *a, int64_t n, int64_t at, const limb *v, int64_t nv, bool neg) noexcept {
    if (nv <= 0) return;
    const limb cy = neg ? core::sub_n(a + at, a + at, v, size_t(nv)) : core::add_n(a + at, a + at, v, size_t(nv));
    if (cy && at + nv < n) {
        if (neg) core::sub_1(a + at + nv, size_t(n - at - nv), 1);
        else core::add_1(a + at + nv, size_t(n - at - nv), 1);
    }
}
void negate(limb *a, int64_t n) noexcept {
    unsigned long long cy = 1;
    for (int64_t i = 0; i < n; ++i) a[i] = __builtin_addcll(~a[i], 0, cy, &cy);
}
// x's limb at position B^p (zero outside)
limb limb_at(const fx &x, int64_t p) noexcept {
    const int64_t n = fp::len(x.ns), i = p - (x.e - n);
    return i >= 0 && i < n ? x.d[i] : 0;
}

// P = prod_(j >= 1) p_j^e_j (e_j >= 0) cut to the run's limbs (room cut + 2): fexp_parts.hpp's prime_power on cut values
// (one squaring per exponent bit, the odd-subset product by words; each step within B^-(cut - 1) relative)
void prime_power_cut(ctx &c, val &P, const int64_t *e, const logsrc &src) noexcept {
    int64_t mx = 0;
    for (int j = 1; j < src.n; ++j) mx = e[j] > mx ? e[j] : mx;
    P.p[0] = 1, P.n = 1, P.e = 0;
    if (!mx) return;
    for (int b = 63 - __builtin_clzll(uint64_t(mx)); b >= 0; --b) {
        if (P.n > 1 || P.p[0] > 1) vmul(c, P, P, P);
        limb m = 1;
        auto flush = [&] {
            if (m > 1) {
                const limb cy = core::mul_1(P.p, P.p, size_t(P.n), m);
                if (cy) P.p[P.n++] = cy;
                cut_to(P, c.cut);
            }
            m = 1;
        };
        for (int j = 1; j < src.n; ++j)
            if (e[j] >> b & 1) {
                if (u128(m) * src.primes[j] >> 64) flush();
                m *= src.primes[j];
            }
        flush();
    }
}

// ---- the depth (section 11): the largest D <= Dmax with |l| < 3/4 B^-D for |l| <= mag + 2^-eb, mag a double ----
int64_t depth_of(double mag, int64_t eb, int64_t Dmax) noexcept {
    const double bound = mag * (1 + 0x1p-40) + std::ldexp(1.0, int(-eb));
    if (!(bound < 0.75)) return 0;
    int64_t D = int64_t(std::floor((std::log2(0.75) - std::log2(bound)) / 64));
    D = D < 0 ? 0 : D > Dmax ? Dmax : D;
    while (D > 0 && !(bound < std::ldexp(0.75, int(-64 * D)))) --D;
    return D;
}

// ---- values: U - V (section 13) ----
// dst = |a - b| cut to the run's cut limbs (a, b > 0), returns a < b; dst room cut + 2
bool vsub(ctx &c, val &dst, const val &a, const val &b) noexcept {
    const int64_t top = std::max(a.e + a.n, b.e + b.n), lo = std::max(std::min(a.e, b.e), top - c.cut - 1);
    const int64_t n = top - lo;
    auto at = [](const val &v, int64_t p) -> limb {
        const int64_t i = p - v.e;
        return i >= 0 && i < v.n ? v.p[i] : 0;
    };
    unsigned long long br = 0;
    for (int64_t i = 0; i < n; ++i) dst.p[i] = __builtin_subcll(at(a, lo + i), at(b, lo + i), br, &br);
    const bool neg = br;
    if (neg) negate(dst.p, n);
    dst.n = n, dst.e = lo;
    trim(dst);
    cut_to(dst, c.cut);
    return neg;
}

// ---- a reading (section 11): l = log(U / V) at depth D >= 1 (|l| < 3/4 B^-D) for a chunk of L <= D limbs ----
// q = U / V within B^-(F + 1) (F = D + L + 2) from the tops of U and V (F + 3 limbs), delta = q - 1 floored on grid
// B^-F, l ~ delta - delta^2 / 2 (delta^2 from |delta|'s top three limbs), u = round(|l| B^(D + L)) < B^L into ub (un
// limbs, trimmed), neg: l < 0. The division as it is where the frame has its room, else at the plan's kq_plan quotient
// limbs over cap (V's top copied to cs: quoted, section 15)
status read_chunk(ctx &c, const val &U, const val &V, int64_t D, int64_t L, int64_t kq_plan, limb *ub, int64_t &un,
                  bool &neg) noexcept {
    const int64_t F = D + L + 2, m = F + 3;
    const int64_t nu = std::min(U.n, m), nv = std::min(V.n, m);
    const fx a{U.p + (U.n - nu), U.e + U.n, uint64_t(nu)}, b{V.p + (V.n - nv), V.e + V.n, uint64_t(nv)};
    fxr rq;
    status st = fp_div_call(*c.e, rq, c.b.div, a, b, -64 * (F + 1) + 2, *c.tu);
    if (st.c == code::insufficient) {   // (a failed call took nothing and wrote nothing)
        const val A{U.p + (U.n - nu), nu, U.e + U.n - nu};
        val Bc{c.b.cs, nv, V.e + V.n - nv};
        std::memcpy(Bc.p, b.d, size_t(nv) * 8);
        st = divide(c, rq, A, Bc, a.e - b.e + 1 + F + 1, kq_plan);
    }
    if (!st.ok()) return st;
    // d (F + 1 limbs) = floor(q B^F) - B^F, two's complement; then |delta| B^F
    limb *d = c.b.v;
    const int64_t nq = fp::len(rq.ns), g0 = rq.e - nq;
    for (int64_t i = 0; i <= F; ++i) {
        const int64_t j = (i - F) - g0;
        d[i] = j >= 0 && j < nq ? c.b.div[j] : 0;
    }
    d[F] -= 1;
    neg = d[F] >> 63;
    if (neg) negate(d, F + 1);
    auto zero_above = [&] {   // |delta| < B^-D, |l| rounded < B^-(D + L) B^L: limbs F - D .. F zero
        for (int64_t i = F - D; i <= F; ++i)
            if (d[i]) return false;
        return true;
    };
    SBN4_CHECKED_INVARIANT(zero_above(), "fp log: a reading below its depth");
    int64_t h = F - D - 1;
    while (h >= 0 && !d[h]) --h;
    un = 0;
    if (h < 0) return ok_status();
    // delta^2 B^F / 2 ~ t3^2 B^(2 (h - 2) - F) / 2, t3 = |delta|'s limbs h - 2 .. h (s = F - 2 (h - 2) >= D - L + 4)
    const limb t3[3] = {h >= 2 ? d[h - 2] : 0, h >= 1 ? d[h - 1] : 0, d[h]};
    limb sq[6];
    core::mul_basecase(sq, t3, 3, t3, 3);
    const int64_t s = F - 2 * (h - 2);
    limb e2[2] = {s >= 0 && s < 6 ? sq[s] : 0, s >= -1 && s + 1 < 6 ? sq[s + 1] : 0};
    e2[0] = (e2[0] >> 1) | (e2[1] << 63), e2[1] >>= 1;
    fix_add(d, F + 1, 0, e2, 2, !neg);   // |l| = |delta| -+ delta^2 / 2
    const limb half[2] = {0, limb(1) << 63};
    fix_add(d, F + 1, 0, half, 2, false);   // + B^2 / 2: round to grid B^-(D + L)
    SBN4_CHECKED_INVARIANT(zero_above(), "fp log: a chunk within its limbs");
    for (int64_t i = 0; i < L; ++i) ub[i] = d[i + 2];
    un = L;
    while (un && !ub[un - 1]) --un;
    return ok_status();
}

// The top chunks (section 12): v = nf B^64 + w = round(|l| 2^64) (nf <= NFOLD) in exp's top split (TOP_SPLIT from w's
// leading zeros, nf folded into the first piece); A += (-1)^neg v 2^-64 (A: Wd + 2 limbs)
void top_chunks(ctx &c, int64_t Wd, limb nf, limb w, bool neg, val &U, val &V, limb *A) noexcept {
    val &up = neg ? U : V, &dn = neg ? V : U;
    int64_t d = nf || !w ? 0 : __builtin_clzll(w);
    for (int w0 : TOP_SPLIT) {
        const int wb = int(std::min<int64_t>(w0, 64 - d));
        if (wb <= 0) break;
        limb ui = (w >> (64 - d - wb)) & (wb == 64 ? ~limb(0) : (limb(1) << wb) - 1);
        if (d == 0 && nf) {
            ui |= nf << wb;
            chunk(c, val{&ui, 1, 0}, wb, terms_bits(-bitw(nf), Wd), up, dn, NFOLD_EXTRA);
        } else if (ui) {
            chunk(c, val{&ui, 1, 0}, d + wb, terms_bits(d, Wd), up, dn);
        }
        d += wb;
    }
    const limb add[2] = {w, nf};
    fix_add(A, Wd + 2, Wd - 1, add, 2, neg);
}

// a (nt + 2 limbs) = 2 atanh(t) in units of B^(et - nt) for t = t.d B^(et - nt) (nt limbs, 0 < t < 1/2): H = atanh(t) / t
// at nt fraction limbs by series_odd in u = t^2 (the high product shifted by t's leading zero limbs), a = 2 (t +
// floor(t H_frac / B^nt)) (core/fp/log.cpp's atanh2 on the run's exact high products; section 13)
int64_t atanh2(ctx &c, limb *a, const limb *t, int64_t nt, int64_t et) noexcept {
    if (!nt) return 0;
    const int64_t Wr = nt;
    const int64_t lzb = -64 * et + __builtin_clzll(t[nt - 1]);   // |t| < 2^-lzb
    const int64_t Ru = 2 * lzb;
    limb *H = c.b.sh;
    const int N = atanh_terms(Wr, Ru);
    const int64_t sh = -2 * et;   // u = hi >> sh limbs
    if (N == 0 || sh >= Wr) {
        for (int64_t i = 0; i < Wr; ++i) H[i] = 0;
        H[Wr] = 1;
    } else {
        limb *hi = c.b.q, *u = c.b.s;
        hmul(c, hi, t, t, Wr);
        for (int64_t i = 0; i < Wr; ++i) u[i] = i + sh < Wr ? hi[i + sh] : 0;
        const int64_t mfit = (c.g.ws - 8) / (Wr + 3) - 3;
        const int m = int(std::max<int64_t>(1, std::min<int64_t>(blocks_of(N), mfit)));
        xp::series_odd(u, Wr, int(Ru > 0x7fffffff ? 0x7fffffff : Ru), N, m, H, c.b.ws,
                       [&](limb *r, const limb *x, const limb *y, int64_t n) { hmul(c, r, x, y, n); });
    }
    limb *q = c.b.q;
    hmul(c, q, t, H, Wr);
    limb cy = 0;
    if (H[Wr]) cy = core::add_n(a, t, q, size_t(Wr));
    else std::memcpy(a, q, size_t(Wr) * 8);
    a[Wr] = cy;
    a[Wr + 1] = 0;
    for (int64_t i = Wr + 1; i > 0; --i) a[i] = (a[i] << 1) | (a[i - 1] >> 63);
    a[0] <<= 1;
    int64_t na = Wr + 2;
    while (na && !a[na - 1]) --na;
    return na;
}

// z on grid L2 from y (n limbs, two's complement, units B^(L2 - 1)): the magnitude floored by dropping the guard limb,
// at most k limbs (above: B^k - 1, the value then within one unit of B^top), normalized (core/fp/log.cpp's cut)
fxr cut_result(limb *z, limb *y, int64_t n, int64_t L2, int64_t k) noexcept {
    const bool neg = y[n - 1] >> 63;
    if (neg) negate(y, n);
    int64_t m = n - 1;
    const limb *v = y + 1;
    while (m && !v[m - 1]) --m;
    if (!m) return fxr{0, 0};
    const uint64_t sg = neg ? fp::sign_bit : 0;
    if (m > k) {
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    std::memcpy(z, v, size_t(m) * 8);
    return fxr{L2 + m, uint64_t(m) | sg};
}

// v = round(|E| 2^64) from the fixed value's units limb and its two fraction limbs below (|E| < 2^62)
u128 round64(limb units, limb f1, limb f0) noexcept { return ((u128(units) << 64) | f1) + (f0 >> 63); }

// ---- log y on grid L2 at k limbs (sections 10-14): y = x (log) or 1 + x formed on Wd + 4 limbs (log1p); top the
// result's limb exponent; method dioph / basis (the reduction where y is not within B^-1 of 1) or burst ----
status log_general(ctx &c, limb *z, const fx &x, bool m1, int64_t top, int64_t L2, int64_t k, fxr &out,
                   const fp_exp_basis *bs) noexcept {
    const int method = c.g.method;
    const int64_t Wd = 1 - L2, D0 = top < 0 ? -top : 0;
    SBN4_INVARIANT(Wd <= c.g.Wd, "fp log: the working limbs within the plan's");
    c.cut = Wd + 3;
    const int64_t kq_plan = c.g.Wd + 4;
    // y's top cut limbs into U, V = 1
    val U{c.b.NUM, 0, 0}, V{c.b.DEN, 1, 0};
    V.p[0] = 1;
    {
        fx y = x;
        if (m1) {   // y = 1 + x on Ly = Wd + 4 limbs from its top (core/fp/log.cpp's log1p)
            const int64_t Ly = Wd + 4, nx = fp::len(x.ns);
            limb *yb = c.b.v;
            if (!(x.ns & fp::sign_bit)) {
                const int64_t T = x.e > 1 ? x.e : 1;
                for (int64_t j = 0; j < Ly; ++j) yb[j] = limb_at(x, T - Ly + j);
                yb[Ly] = 0;
                if (T - Ly <= 0) core::add_1(yb + (0 - (T - Ly)), size_t(Ly + 1 - (0 - (T - Ly))), 1);
                int64_t m = Ly + 1;
                while (!yb[m - 1]) --m;
                y = fx{yb, T + 1 - (Ly + 1) + m, uint64_t(m)};
            } else {   // |x| < 1: q leading all-ones limbs (x.e = 0), then ~|x| + 1 below them
                int64_t q = 0;
                if (x.e == 0)
                    while (q < nx && x.d[nx - 1 - q] == ~limb(0)) ++q;
                unsigned long long cy = 1;
                for (int64_t j = 0; j < Ly; ++j) yb[j] = __builtin_addcll(~limb_at(x, -(q + Ly - j)), 0, cy, &cy);
                yb[Ly] = cy;
                int64_t m = Ly + 1;
                while (m && !yb[m - 1]) --m;
                y = fx{yb, -q + 1 - (Ly + 1) + m, uint64_t(m)};
            }
        }
        const int64_t ny = fp::len(y.ns), nu = std::min(ny, c.cut);
        std::memcpy(U.p, y.d + (ny - nu), size_t(nu) * 8);
        U.n = nu, U.e = y.e - nu;
    }
    // A (the chunks' sum) and acc (the result) on Wd fraction limbs and two integer limbs
    limb *A = c.b.y, *acc = c.b.acc;
    const int64_t na = Wd + 2;
    for (int64_t i = 0; i < na; ++i) A[i] = acc[i] = 0;
    // the estimate E of log y within 4 B^-(D0 + WT) (the S kernel)
    const int64_t WT = method == M_DIOPH ? WT_DIOPH : method == M_BASIS ? WT_BASIS : WT_BURST;
    const int64_t leps_e = -64 * (D0 + WT) + 2;
    fxr re = m1 ? sbn4_fp_log1p(c.b.T, &x, leps_e) : sbn4_fp_log(c.b.T, &x, leps_e);
    const fx E{c.b.T, re.e, re.ns};
    const bool eneg = E.ns & fp::sign_bit;
    int64_t D;                   // the chunks' start: |l| < 3/4 B^-D (0: the top chunks)
    limb tw[3] = {0, 0, 0};      // the top chunks' |l| (units, two fraction limbs), its sign
    bool tneg = eneg;
    const bool reduce = method != M_BURST && D0 == 0;
    if (reduce) {
        // ---- the reduction (section 10): E mod log 2 at WT limbs, then the primes (greedy, or Babai over the basis) ----
        const logsrc src = bs ? basis_src(*bs) : table_src();
        limb Tm[WT_MAX + 2], tr[WT_MAX + 2], rho[WT_MAX + 4];
        xp::scaled(Tm, E, WT);
        const int64_t q = xp::reduce_log2(Tm, tr, src.row(0) + (src.L - WT), WT, eneg);
        int64_t cr[PMAX] = {};
        const double maxw = wfac(Wd) * 64.0 * double(Wd);
        bool rneg;
        if (bs) {
            babai(*bs, tr, WT, std::min(maxw, double(fp_exp_basis_wcap)), cr);
            dot(rho, tr, WT, cr, src);
            rneg = negate_if(rho, WT);
        } else {
            rneg = reduce_primes(tr, WT, cr, rho, maxw);
        }
        cr[0] += q;
        // the primes' sum at Wd limbs into acc: 0 - sum (-c_j) L_j
        {
            int64_t nc[PMAX];
            for (int j = 0; j < src.n; ++j) nc[j] = -cr[j];
            dot(acc, acc, Wd, nc, src);
        }
        // U = y Q, V = P (2^c_0 as a shift of the other side)
        int64_t ep[PMAX] = {}, eq[PMAX] = {};
        for (int j = 1; j < src.n; ++j) (cr[j] > 0 ? ep : eq)[j] = cr[j] > 0 ? cr[j] : -cr[j];
        val P{c.b.P, 0, 0}, Q{c.b.Q, 0, 0};
        prime_power_cut(c, P, ep, src);
        prime_power_cut(c, Q, eq, src);
        if (Q.n > 1 || Q.p[0] > 1 || Q.e) vmul(c, U, U, Q);
        std::memcpy(V.p, P.p, size_t(P.n) * 8);
        V.n = P.n, V.e = P.e;
        if (cr[0] > 0) shift_up(V, cr[0]);
        else if (cr[0] < 0) shift_up(U, -cr[0]);
        // the residual's estimate rho (WT fraction limbs; within (4 + q + sum |c_j|) B^-WT < 2^62 B^-WT)
        double mag = 0;
        for (int64_t i = WT; i >= WT - 3 && i >= 0; --i) mag += std::ldexp(double(rho[i]), int(64 * (i - WT)));
        D = depth_of(mag, 64 * WT - 62, Wd - 3);
        tw[0] = rho[WT], tw[1] = rho[WT - 1], tw[2] = rho[WT - 2];
        tneg = rneg;
    } else {
        // ---- the estimate as it is (burst, or y within B^-D0 of 1): within 4 B^-(D0 + WT) ----
        const int64_t ne = fp::len(E.ns);
        double mag = 0;
        if (ne) mag = std::ldexp(double(E.d[ne - 1]), int(64 * (E.e - 1))) +
                      (ne > 1 ? std::ldexp(double(E.d[ne - 2]), int(64 * (E.e - 2))) : 0.0);
        D = depth_of(mag, 64 * (D0 + WT) - 3, Wd - 3);
        tw[0] = limb_at(E, 0), tw[1] = limb_at(E, -1), tw[2] = limb_at(E, -2);
    }
    // ---- the chunks (sections 11, 12) ----
    const int J = method == M_DIOPH ? log_chunks_of(Wd) : 64;
    const int64_t Dend = method == M_DIOPH ? Wd : team_stop(burst_stop(Wd), Wd, *c.e, LOG_TEAM_STOP);
    int jc = 0;
    if (c.e->team.t && c.e->team.width >= 2) {
        // ---- on a team (section 17): the readings from copies of U and V at P limbs (the readings take D + L + 5 <= P
        // of them; speed only), the chunks' full-precision factors at once in parts (fexp_parts.hpp run_chunks) ----
        cspec cs[CHUNK_SPECS];
        int n = 0;
        const bool top = D == 0 && jc < J;
        limb nf = 0, w = 0;   // (the top chunks' v = nf B^64 + w, as below)
        if (top) {
            const u128 v = round64(tw[0], tw[1], tw[2]);
            nf = limb(v >> 64), w = limb(v);
            if (nf > NFOLD) {   // e^n beyond NFOLD at full precision first (as below)
                const status st = epow(c, Wd, nf, tneg ? U : V);
                if (!st.ok()) return st;
                fix_add(A, na, Wd, &nf, 1, tneg);
                nf = 0;
            }
        }
        int64_t Dmax = std::max<int64_t>(D, 1);   // (the readings' last depth)
        for (int j = jc + (D == 0); j < J && Dmax < Dend; ++j) Dmax *= 2;
        // P: the copies' limbs below their tops (cut P + 3 <= Wd + 3 = the run's cut: room in s and sh); the readings take
        // at most D + L + 5 <= Dmax + 5 of them, their error stays below B^-(Dmax + 6) (section 17)
        const int64_t P = std::min<int64_t>(Wd, 2 * std::min(Dmax, Dend) + 8), saved = c.cut;
        val UL{c.b.s, 0, 0}, VL{c.b.sh, 0, 0};
        auto low = [&](val &dst, const val &F) {
            const int64_t m = std::min<int64_t>(F.n, P + 3);
            std::memcpy(dst.p, F.p + (F.n - m), size_t(m) * 8);
            dst.n = m, dst.e = F.e + (F.n - m);
        };
        low(UL, U), low(VL, V);
        auto spin = [&](const val &u, int64_t sb, uint64_t N, uint64_t Nl, bool neg, int64_t tx) {
            SBN4_INVARIANT(n < chunk_specs_max(Wd), "fp log: the chunks within the quote's");
            cs[n] = cspec{u.n == 1 ? u.p[0] : 0, u.n == 1 ? val{} : u, sb, N, tx, chunk_cost(N, sb, c.g.cap), neg};
            ++n;
            c.cut = P + 3;
            chunk(c, u, sb, Nl, neg ? UL : VL, neg ? VL : UL, tx);
            c.cut = saved;
            SBN4_CHECKED_INVARIANT(UL.n <= Wd + 4 && VL.n <= Wd + 4, "fp log: the copies within s and sh");
        };
        if (top) {   // the top chunks (top_chunks' pieces in the team split)
            int64_t d = nf || !w ? 0 : __builtin_clzll(w);
            for (int w0 : TEAM_SPLIT) {
                const int wb = int(std::min<int64_t>(w0, 64 - d));
                if (wb <= 0) break;
                limb ui = (w >> (64 - d - wb)) & (wb == 64 ? ~limb(0) : (limb(1) << wb) - 1);
                if (d == 0 && nf) {
                    ui |= nf << wb;
                    spin(val{&ui, 1, 0}, wb, terms_bits(-bitw(nf), Wd), terms_bits(-bitw(nf), P), tneg, NFOLD_EXTRA);
                } else if (ui) {
                    spin(val{&ui, 1, 0}, d + wb, terms_bits(d, Wd), terms_bits(d, P), tneg, 0);
                }
                d += wb;
            }
            const limb add[2] = {w, nf};
            fix_add(A, Wd + 2, Wd - 1, add, 2, tneg);
            D = 1, ++jc;
        }
        if (D == 0) D = 1;
        limb *us = c.b.q;   // (the readings' u, each kept for its spec)
        int64_t uo = 0;
        for (; jc < J && D < Dend; ++jc) {
            const int64_t L = std::min(D, Wd - 2 - D);
            if (L <= 0) break;
            int64_t un = 0;
            bool lneg = false;
            const status st = read_chunk(c, UL, VL, D, L, kq_plan, us + uo, un, lneg);
            if (!st.ok()) return st;
            if (un) {
                spin(val{us + uo, un, 0}, 64 * (D + L), terms_for(D, Wd), terms_for(D, P), lneg, 0);
                fix_add(A, na, Wd - D - L, us + uo, un, lneg);
                uo += un;
            }
            D += L;
        }
        for (int i = 0; i < n; ++i)
            if (!cs[i].u.p) cs[i].u = val{&cs[i].w, 1, 0};
        run_chunks(c, cs, n, V, U);   // (V: the numerators' side for a positive chunk)
    } else {
    if (D == 0 && jc < J) {   // the top chunks from |l| rounded to 2^-64 (and e^n beyond NFOLD)
        const u128 v = round64(tw[0], tw[1], tw[2]);
        limb nf = limb(v >> 64);
        const limb w = limb(v);
        if (nf > NFOLD) {   // log y = n + log(y e^-n): e^n on V's side (U's for l < 0)
            const status st = epow(c, Wd, nf, tneg ? U : V);
            if (!st.ok()) return st;
            fix_add(A, na, Wd, &nf, 1, tneg);
            nf = 0;
        }
        top_chunks(c, Wd, nf, w, tneg, U, V, A);
        D = 1, ++jc;
    }
    if (D == 0) D = 1;   // (no chunk at all: t below directly)
    for (; jc < J && D < Dend; ++jc) {
        const int64_t L = std::min(D, Wd - 2 - D);
        if (L <= 0) break;
        limb *ub = c.b.v + (D + L + 4);
        int64_t un = 0;
        bool lneg = false;
        const status st = read_chunk(c, U, V, D, L, kq_plan, ub, un, lneg);
        if (!st.ok()) return st;
        if (un) {   // r <- r exp(-a): num on V's side for l > 0
            chunk(c, val{ub, un, 0}, 64 * (D + L), terms_for(D, Wd), lneg ? U : V, lneg ? V : U);
            fix_add(A, na, Wd - D - L, ub, un, lneg);
        }
        D += L;
    }
    }
    // ---- t = (U - V) / (U + V) on grid -Wd, 2 atanh(t) (section 13) ----
    {
        val Dv{c.b.root, 0, 0}, S{c.b.cs, 0, 0};
        const bool dneg = vsub(c, Dv, U, V);
        vadd(c, S, U, V);
        if (Dv.n) {
            fxr rt;
            const int64_t kq = (Dv.e + Dv.n) - (S.e + S.n) + 1 + Wd;
            const status st = divide(c, rt, Dv, S, kq, kq_plan);
            if (!st.ok()) return st;
            const int64_t nt = fp::len(rt.ns);
            if (nt) {
                limb *a2 = c.b.root;   // (U - V consumed)
                const int64_t n2 = atanh2(c, a2, c.b.div, nt, rt.e);
                const int64_t at = rt.e - nt + Wd;   // t's grid in acc's units
                SBN4_INVARIANT(at >= 0 && at + n2 <= na, "fp log: 2 atanh(t) within the accumulator");
                fix_add(acc, na, at, a2, n2, dneg);
            }
        }
    }
    // acc += A, then cut to L2
    {
        const limb cy = core::add_n(acc, acc, A, size_t(na));
        (void)cy;   // (two's complement over na limbs)
    }
    out = cut_result(z, acc, na, L2, k);
    return ok_status();
}

// the plan's k and method; bk the plan's basis limbs (0: none), bs the basis then
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, bool m1, const tuning &tu, const fp_exp_basis *bs,
           int method) noexcept {
    const int64_t top = m1 ? fp::log1p_top(x) : fp::log_top(x), L2 = top - k;
    const geo g = lgeo_of(k, method);
    if (e.stack.room(1) < own_bytes(g)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    ctx c{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, take_bufs(e, g), g, g.cap};
    uint64_t pb = 0;
    const status nq = needs(g, mul_limits{0, c.rule.threads}, tu, c.S, c.rule, pb);
    if (!nq.ok()) return nq;
    // the tiny path (section 14): log1p(f) = f - f^2 / 2 + f^3 / 3 for f = x (log1p), f = x - 1 (log within B^-1 of 1)
    if (m1) {
        if (fp::log1p_tiny(x, 64 * L2 + 2)) {
            out = tiny_series<true>(c, z, x, L2, k);
            return ok_status();
        }
    } else if (top < 0) {
        const int64_t n = fp::len(x.ns);
        fx f;
        if (x.e == 1) {   // x = 1 + f: the limbs below the units (exact)
            int64_t i = n - 2;
            while (i >= 0 && !x.d[i]) --i;
            f = fx{x.d, i + 2 - n, uint64_t(i + 1)};
        } else {   // x = 1 - g: q all-ones limbs, g = ~x + 1 on positions B^-(q + 1) .. B^-(Wd + 3) (x cut there)
            const int64_t Wd = 1 - L2;
            int64_t q = 0;
            while (q < n && x.d[n - 1 - q] == ~limb(0)) ++q;
            const int64_t ng = Wd + 3 - q;
            limb *gb = c.b.root;   // (the tiny path's own buffers are v and prod)
            unsigned long long cy = 1;
            for (int64_t j = 0; j < ng; ++j) gb[j] = __builtin_addcll(~limb_at(x, -(Wd + 3 - j)), 0, cy, &cy);
            gb[ng] = cy;   // (at B^-q)
            int64_t m = ng + 1;
            while (m && !gb[m - 1]) --m;
            f = fx{gb, m - (Wd + 3), uint64_t(m) | fp::sign_bit};
        }
        if (fp::log1p_tiny(f, 64 * L2 + 2)) {
            out = tiny_series<true>(c, z, f, L2, k);
            return ok_status();
        }
    }
    return log_general(c, z, x, m1, top, L2, k, out, bs);
}

int method_of(int64_t k, int64_t bk) noexcept {
    return k <= fp_log_dioph_max() ? M_DIOPH : bk && k <= bk ? M_BASIS : M_BURST;
}

}  // namespace

int64_t fp_log_dioph_max() noexcept { return tb::plog_limbs - 3; }
int64_t fp_log_kmax() noexcept {
    int64_t k = (3 * BURST_MAX) / 4;
    while (work_limbs(k) > BURST_MAX) --k;
    return k;
}

status fp_log_query(int64_t k, bool m1, const mul_limits &lim, fp_log_plan &p, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    fp_log_plan q{};
    q.k = k;
    q.m1 = m1;
    q.threads = lim.threads ? lim.threads : 1;
    if (k <= core::fp::log_max_limbs) {
        q.method = uint8_t(fp_log_method::s_kernel);
        p = q;
        return ok_status();
    }
    if (k > fp_log_kmax()) {
        status r;
        r.c = code::unsupported;
        r.about = subject::size_limit;
        r.needed = uint64_t(k);
        r.limit = uint64_t(fp_log_kmax());
        return r;
    }
    const int64_t bk = basis && basis->head->k > fp_log_dioph_max() ? basis->head->k : 0;
    const int method = method_of(k, bk);
    q.method = uint8_t(method == M_DIOPH ? fp_log_method::dioph : method == M_BASIS ? fp_log_method::basis
                                                                                   : fp_log_method::burst);
    if (method == M_BASIS) q.bk = bk, q.nb = uint8_t(basis->head->n);
    q.J = uint8_t(method == M_DIOPH ? log_chunks_of(k + 1) : 0);
    const geo g = lgeo_of(k, method);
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

fxr fp_log_execute(const fp_log_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                   const fp_exp_basis *basis) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_log_method(p.method) == fp_log_method::s_kernel) {
        const int64_t top = p.m1 ? fp::log1p_top(x) : fp::log_top(x), leps = 64 * (top - p.k) + 2;
        return p.m1 ? sbn4_fp_log1p(z, &x, leps) : sbn4_fp_log(z, &x, leps);
    }
    SBN4_REQUIRE(!p.bk || (basis && basis->head && basis->head->k >= p.bk), "fp log: the plan's basis");
    const int method = fp_log_method(p.method) == fp_log_method::dioph   ? M_DIOPH
                       : fp_log_method(p.method) == fp_log_method::basis ? M_BASIS
                                                                         : M_BURST;
    fxr out{};
    const status st = run(e, out, z, x, p.k, p.m1, tu, p.bk ? basis : nullptr, method);
    SBN4_INVARIANT(st.ok(), "fp log: a plan's frame runs it");
    return out;
}

status fp_log_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, bool m1, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    const int64_t k = m1 ? fp::log1p_need(x, leps) : fp::log_need(x, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (k <= core::fp::log_max_limbs) {
        out = m1 ? sbn4_fp_log1p(z, &x, leps) : sbn4_fp_log(z, &x, leps);
        return ok_status();
    }
    fp_log_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_log_query(k, m1, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_log_execute(p, e, z, x, tu, basis);
    return ok_status();
}

}  // namespace sbn4::plan
