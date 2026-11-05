// SPDX-License-Identifier: LGPL-3.0-or-later
// exp and expm1 above the S tier (plan/fexp.hpp; docs/proofs/fp-exp.md sections 10-24).
#include "plan/fexp.hpp"
#include "core/fp/exp_parts.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "plan/slot.hpp"
#include <climits>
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
constexpr int PMAX = int(fp_exp_basis_primes_max);   // a reduction's primes at most (the table's or a basis's)
static_assert(PMAX >= NP);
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
constexpr int LEAF_L = 8;     // a word leaf's u at most this many limbs
constexpr int64_t BURST_MAX = int64_t(1) << 22;   // the burst method's k at most (the fp operations' range)
constexpr limb NFOLD = 15;    // burst: an integer part n <= NFOLD folded into the top limb's first chunk (else e^n;
                              // measured 2026-11-05: 1 -9 %, 3 -8 %, 8 -3 %, 12 -4 %, 16 -0.7 / +1.3 % at 8192 / 4102)
constexpr int NFOLD_BITS = 4; // ceil(log2(NFOLD + 1)): the folded chunk's x < 2^NFOLD_BITS
constexpr int64_t NFOLD_EXTRA = 1;   // its T's extra limbs: e^x < 2^((NFOLD + 1) log2 e) = 2^23.1
enum method_id : int { M_DIOPH = 1, M_BURST = 2, M_BASIS = 3 };

int bitw(uint64_t v) noexcept { return 64 - __builtin_clzll(v | 1); }
// lg(m!) from below: Stirling's m! >= sqrt(2 pi m) (m / e)^m, less a rounding margin (m >= 1)
double lgfact_lb(double m) noexcept {
    return (m * std::log(m) - m + 0.5 * std::log(6.283185307179586 * m)) * 1.4426950408889634 * (1 - 1e-12) - 1;
}
// The terms N of exp(x), x < 2^-db (x < 1 for db = 0): the smallest N with (N + 1) db + lg((N + 1)!) >= 64 (Wd + 1) + 4,
// so sum_{j > N} x^j / j! < 2^(-64 (Wd + 1) - 4) (1 + 1/N) relative to exp(x) >= 1 (docs/proofs/fp-exp.md 12)
uint64_t terms_bits(int64_t db, int64_t Wd) noexcept {
    const double need = 64.0 * double(Wd + 1) + 4;
    auto ok = [&](uint64_t N) { return double(N + 1) * double(db) + lgfact_lb(double(N + 1)) >= need; };
    uint64_t lo = 1, hi = 1;
    while (!ok(hi)) hi *= 2;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (ok(mid)) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
uint64_t terms_for(int64_t D, int64_t Wd) noexcept { return terms_bits(64 * D, Wd); }   // x < B^-D
// Q of n consecutive factors at most N: below N^n (limbs)
int64_t qb(uint64_t n, uint64_t N) noexcept { return int64_t((n * uint64_t(bitw(N)) + 63) / 64) + 1; }
// The sinh series' terms for f < 2^-R at Wd limbs: the smallest N with (N + 1) 2R + lg((2N + 1)!) >= 64 Wd + 3
int sinh_terms(int64_t R, int64_t Wd) noexcept {
    int N = 1;
    double lf = 0;
    for (;; ++N) {
        lf += std::log2(double(2 * N)) + std::log2(double(2 * N + 1));
        if (double(N + 1) * 2.0 * double(R) + lf >= 64.0 * double(Wd) + 3) return N;
    }
}
// The rectangular splitting's block length for N terms (sqrt(2N / 3), within [4, MMAX] and N + 1)
int blocks_of(int N) noexcept {
    int m = 1;
    while ((m + 1) * (m + 1) * 3 <= 2 * N) ++m;
    m = m < 4 ? 4 : m > MMAX ? MMAX : m;
    return m > N + 1 ? N + 1 : m;
}
// The burst method's chunks: from depth 0 until the rest is below B^-burst_stop(Wd), then the sinh series (measured
// 2026-11-05 on this code, bench/runs/2026-11-05_exp_burst README 2: Wd / 128 ahead of Wd / 256 by 0.4-1.2 % and of
// Wd / 64 by 1-2 % at 4102..32768)
int64_t burst_stop(int64_t Wd) noexcept { return std::max<int64_t>(1, Wd >> 7); }

// The burst arena (limbs, docs/proofs/fp-exp.md 12): the power table u^(2^i) (entry i at most 2^i L limbs, cap + 1) and
// the recursion's pending left values T_L, Q_L (one pair per level on a stack), for any chunk a run takes. A node at
// depth d >= 1 has at most 2N / 2^d terms; over n terms Q < N^n, T < 2 Q B^(s n). Chunk 0 (D = 0, one limb, s = 1; e
// with s = 0 and no table) at N(0); a deeper chunk (D >= 1, L <= D: D N(D) < Wd + 2, so s n <= 2 (Wd + 2) n / N(D) and
// entry i at most (Wd + 2) / 2^(np - 1 - i)) at N(1), the largest of theirs.
int64_t arena_of(int64_t Wd, int64_t cap) noexcept {
    auto stack = [&](uint64_t N, auto &&sn) {
        int64_t sum = 0;
        for (int d = 0; d < DEPTH; ++d) {
            const uint64_t n = d == 0 ? N : std::min<uint64_t>(N, (2 * N) >> d);
            if (n <= 1) break;
            const int64_t q = qb(n, N);
            sum += std::min(cap + 2, q + sn(n, d) + 3) + std::min(cap + 2, q + 1);
        }
        return sum;
    };
    const uint64_t N0 = terms_bits(-NFOLD_BITS, Wd), N1 = terms_for(1, Wd);   // (N0: the folded chunk's, the largest)
    int64_t a0 = stack(N0, [](uint64_t n, int) { return int64_t(n) + NFOLD_EXTRA; });
    for (int i = 0; (uint64_t(1) << i) < N0; ++i) a0 += std::min(cap + 1, (int64_t(1) << i) + 1);
    int64_t a1 = stack(N1, [&](uint64_t, int d) { return d == 0 ? 2 * (Wd + 2) : (4 * (Wd + 2)) >> d; });
    for (int j = 0; (uint64_t(1) << j) < N1; ++j) a1 += std::min(cap + 1, ((Wd + 2) >> j) + 1);
    return std::max(a0, a1);
}

// ---- sizes (limbs) from the plan's exp limbs k: the working limbs Wd = k + 2 (dioph, basis: W + 1 <= k + 2, one guard
// limb, docs/proofs/fp-exp.md 1, 10, 21; burst: k + 2 relative, 18) ----
struct geo {
    int64_t k, WF, Wd, cap, pm, arena, ws;
    int method;
};
geo geo_of(int64_t k, int method) noexcept {
    geo g;
    g.k = k;
    g.method = method;
    g.Wd = k + 2;
    g.cap = g.Wd + 3;    // a cut value's limbs at most (the bit-burst's values, the products' accumulators)
    if (method == M_DIOPH) {
        g.WF = k + 3;    // x's fraction limbs (t's top Wd + 1 of them)
        g.pm = g.Wd + 2;   // P and Q: below 2^(64 Wd) together (the weight bound)
        g.ws = int64_t(MMAX + 5) * (g.Wd + 3) + 8;
    } else if (method == M_BASIS) {   // (the reduction's as dioph's, P Q within the weight cap; the series' as burst's)
        g.WF = k + 3;
        g.pm = std::min<int64_t>(g.Wd, fp_exp_basis_wcap / 64) + 2;
        const int64_t Ds = burst_stop(g.Wd);
        g.ws = Ds >= g.Wd ? 1 : int64_t(blocks_of(sinh_terms(64 * Ds, g.Wd)) + 5) * (g.Wd + 3) + 8;
    } else {
        g.WF = g.Wd;     // f = frac(|x|) at Wd limbs
        g.pm = 1;
        const int64_t Ds = burst_stop(g.Wd);   // (the rest below B^-Ds: its series' blocks)
        g.ws = Ds >= g.Wd ? 1 : int64_t(blocks_of(sinh_terms(64 * Ds, g.Wd)) + 5) * (g.Wd + 3) + 8;
    }
    g.arena = arena_of(g.Wd, g.cap);
    return g;
}
struct bufs {
    limb *T, *t, *acc, *y, *ws, *s, *sh, *q, *root, *prod, *P, *Q, *ar, *lx, *lt, *cn, *cd, *cs, *NUM, *DEN, *div, *v;
};
constexpr int64_t leaf_limbs(const geo &g) noexcept { return g.cap + 80; }
template <class F>
void layout(const geo &g, F &&take) noexcept {   // every buffer once, in order (the quote sums the same takes)
    const bool d = g.method != M_BURST;   // (dioph, basis: the reduction's buffers)
    take(g.WF + 1);                               // T: |x| B^WF (one integer limb)
    take(d ? g.WF : 1);                           // t: dioph's reduced argument
    take(d ? g.Wd + 2 : 1);                       // acc: its residual
    take(g.Wd + 3);                               // y
    take(g.ws);                                   // ws (series_rect)
    take(g.Wd + 4), take(g.Wd + 4), take(g.Wd + 4);   // s, sh, q
    take(g.Wd + 8);                               // root
    take(2 * g.cap + 2);                          // prod: the slot's output room
    take(g.pm), take(g.pm);                       // P, Q
    take(g.arena);                                // ar: the power table and the pending left values
    take(leaf_limbs(g)), take(leaf_limbs(g));     // lx, lt
    take(g.cap + 2), take(g.cap + 2), take(g.cap + 2);   // cn, cd, cs: a chunk's T and Q, its numerator (e's)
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

// ---- the run's context: the exec, the product slot, the buffers, the cut (the run's cap: values at most cut limbs) ----
struct ctx {
    const exec *e;
    mul_rule rule;
    slot S;
    const tuning *tu;
    bufs b;
    geo g;
    int64_t cut;
};
// r (an + bn limbs) = a b exactly on the slot (a, b at most cap limbs each); a square (the same operand) on the square
// route where its need is within the slot's or the frame's room (squares are 0.69-0.72 of products at 2048-65536 limbs,
// 2026-11-05), else on the slot as a product
void mulx(ctx &c, limb *r, const limb *a, int64_t an, const limb *b, int64_t bn) noexcept {
    if (a == b && an == bn && an > 0) {
        const mul_need need = mul_need_of(size_t(an), size_t(an), true, c.rule);
        if (need.stack <= c.S.need.stack && (need.frame <= c.S.need.frame || need.frame <= c.e->stack.room(1)))
            return mul_by_rule(*c.e, r, a, size_t(an), a, size_t(an), true, c.rule);
    }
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

// ---- the multi-prime reduction (docs/proofs/fp-exp.md 11, 22) ----
// the primes' logs a reduction reads: the table's 13 (plog, to 4104 fraction limbs) or a basis's n
struct logsrc {
    int n;
    const uint64_t *primes;
    const limb *logs;    // row j at logs + j stride: L fraction limbs, the integer limb on top
    int64_t stride, L;
    const limb *row(int j) const noexcept { return logs + int64_t(j) * stride; }
};
logsrc table_src() noexcept { return logsrc{NP, tb::plog_primes, &tb::plog[0][0], tb::plog_limbs + 1, tb::plog_limbs}; }
logsrc basis_src(const fp_exp_basis &b) noexcept {
    return logsrc{int(b.head->n), b.primes, b.logs, b.head->L + 1, b.head->L};
}
// acc (w fraction limbs, two integer limbs; two's complement) = base (w fraction limbs) - sum_j c_j L_j, L_j the top w
// fraction limbs of the source's row j and its integer limb
void dot(limb *acc, const limb *base, int64_t w, const int64_t *c, const logsrc &src) noexcept {
    for (int64_t i = 0; i < w; ++i) acc[i] = base[i];
    acc[w] = acc[w + 1] = 0;
    for (int j = 0; j < src.n; ++j) {
        if (!c[j]) continue;
        const limb *L = src.row(j) + (src.L - w);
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
// acc (w fraction limbs, two integer limbs) = |acc|: true if it was negative
bool negate_if(limb *acc, int64_t w) noexcept {
    if (!(acc[w + 1] >> 63)) return false;
    unsigned long long cy = 1;
    for (int64_t i = 0; i < w + 2; ++i) acc[i] = __builtin_addcll(~acc[i], 0, cy, &cy);
    return true;
}
// The greedy descent through the relations (arb's _arb_log_reduce_fixed, written anew): t (Wd limbs) - sum c_j log p_j
// tracked in double, resynchronized every 8 rows from a 6-limb dot; each row subtracts the nearest multiple of its eps
// while the weight sum_{j > 0} |c_j| log2 p_j stays within maxw bits (P and Q below 2^maxw). The residual exact into
// acc, its magnitude (a negative one negated: returns true; exp(t') = 1 / exp(|t'|), no lift: a row's coefficients
// would leave the weight bound)
bool reduce_primes(const limb *tw, int64_t Wd, int64_t *c, limb *acc) noexcept {
    const logsrc src = table_src();
    for (int j = 0; j < NP; ++j) c[j] = 0;
    const int64_t w6 = Wd < 6 ? Wd : 6;
    limb a6[8];
    dot(a6, tw + (Wd - w6), w6, c, src);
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
            dot(a6, tw + (Wd - w6), w6, c, src);
            dx = to_double(a6, w6);
        }
    }
    dot(acc, tw, Wd, c, src);
    return negate_if(acc, Wd);
}
// P = prod_{j >= 1} p_j^e_j (e_j >= 0) into P (returns its limbs): one squaring per exponent bit, then the odd-subset
// product by words (FLINT's vector exponentiation; the table's 3 .. 41 within one word, a basis's primes in words of
// as many as fit)
int64_t prime_power(ctx &c, limb *P, const int64_t *e, const logsrc &src) noexcept {
    int64_t mx = 0;
    for (int j = 1; j < src.n; ++j) mx = e[j] > mx ? e[j] : mx;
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
        auto flush = [&] {
            if (m > 1) {
                const limb cy = core::mul_1(P, P, size_t(n), m);
                if (cy) P[n++] = cy;
            }
            m = 1;
        };
        for (int j = 1; j < src.n; ++j)
            if (e[j] >> b & 1) {
                const u128 mp = u128(m) * src.primes[j];
                if (mp >> 64) flush();
                m *= src.primes[j];
            }
        flush();
    }
    return n;
}

// ---- Babai's nearest plane over a basis's levels (docs/proofs/fp-exp.md 22) ----
struct level_view {
    int64_t sigma;
    const int32_t *U;
    const double *Q, *vl;
};
level_view level_of(const fp_exp_basis &b, uint32_t i) noexcept {
    const unsigned n = b.head->n;
    const uint64_t *w = b.levels + uint64_t(i) * fp_exp_basis_level_words(n);
    const uint64_t uw = (uint64_t(n) * n + 1) / 2;
    return level_view{int64_t(w[0]), reinterpret_cast<const int32_t *>(w + 1), reinterpret_cast<const double *>(w + 1 + uw),
                      reinterpret_cast<const double *>(w + 1 + uw + uint64_t(n) * (n + 1))};
}
// acc's value 2^sigma (two's complement, w fraction limbs and two integer limbs) from its two leading limbs
double scaled_value(const limb *acc, int64_t w, int64_t sigma) noexcept {
    const bool neg = acc[w + 1] >> 63;
    auto at = [&](int64_t j) { return neg ? ~acc[j] : acc[j]; };   // (|acc| less an ulp for a negative one)
    int64_t i = w + 1;
    while (i > 0 && !at(i)) --i;
    double d = 0;
    for (int64_t j = i; j >= 0 && j >= i - 1; --j) d += std::ldexp(double(at(j)), int(64 * (j - w) + sigma));
    return neg ? -d : d;
}
// c (the source's n) = Babai's vector level by level, each from the last one's (the target relative to it: the products
// of the rounding stay small), up to the first whose weight sum_(j >= 1) |c_j| log2 p_j passes maxw or whose residual
// t - sum_j c_j log p_j is not below 1/2 (t: tw's value, Wd fraction limbs, t < 0.7): the last that held; 0 if none.
// Doubles choose c only: the residual is computed exactly from it (docs/proofs/fp-exp.md 22).
void babai(const fp_exp_basis &b, const limb *tw, int64_t Wd, double maxw, int64_t *c) noexcept {
    const logsrc src = basis_src(b);
    const int n = src.n;
    int64_t cur[PMAX];
    double lg[PMAX], tau[PMAX + 1];
    for (int j = 0; j < n; ++j) cur[j] = c[j] = 0, lg[j] = std::log2(double(src.primes[j]));
    constexpr int64_t WL = 24;   // the residual's limbs at most (sigma below 64 (WL - 2) - 127)
    limb a[WL + 2];
    for (uint32_t li = 0; li < b.head->levels; ++li) {
        const level_view lv = level_of(b, li);
        if (!lv.sigma || lv.sigma + 127 >= 64 * (WL - 2)) break;
        const int64_t wl = std::min<int64_t>(Wd, (lv.sigma + 127) / 64 + 2);
        dot(a, tw + (Wd - wl), wl, cur, src);
        for (int j = 0; j < n; ++j) tau[j] = -double(b.omega[j]) * double(cur[j]);
        tau[n] = scaled_value(a, wl, lv.sigma);
        bool bad = false;
        for (int r = n - 1; r >= 0; --r) {
            const double *q = lv.Q + int64_t(r) * (n + 1);
            double sum = 0;
            for (int j = 0; j <= n; ++j) sum += tau[j] * q[j];
            const double m = std::nearbyint(sum);
            if (m == 0) continue;
            if (!(std::fabs(m) < 0x1p24)) {   // (|U| < 2^31: the products within 2^55)
                bad = true;
                break;
            }
            const int32_t *u = lv.U + int64_t(r) * n;
            for (int j = 0; j < n; ++j) {
                cur[j] += int64_t(m) * u[j];
                tau[j] -= m * double(b.omega[j]) * double(u[j]);
            }
            tau[n] -= m * lv.vl[r];
        }
        double w = 0;
        for (int j = 1; j < n; ++j) {
            if (cur[j] > (int64_t(1) << 40) || cur[j] < -(int64_t(1) << 40)) bad = true;
            w += double(cur[j] < 0 ? -cur[j] : cur[j]) * lg[j];
        }
        if (bad || w > maxw || cur[0] > (int64_t(1) << 40) || cur[0] < -(int64_t(1) << 40)) break;
        dot(a, tw + (Wd - wl), wl, cur, src);
        if (!(std::fabs(scaled_value(a, wl, 0)) < 0.5)) break;
        for (int j = 0; j < n; ++j) c[j] = cur[j];
    }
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
// v = v 2^bits (bits >= 0): the whole limbs into the exponent, the rest by one shift of the limbs (room v.n + 1)
void shift_up(val &v, int64_t bits) noexcept {
    v.e += bits >> 6;
    const unsigned r = unsigned(bits & 63);
    if (!r || !v.n) return;
    limb hi = 0;
    for (int64_t i = 0; i < v.n; ++i) {
        const limb w = v.p[i];
        v.p[i] = (w << r) | hi;
        hi = w >> (64 - r);
    }
    if (hi) v.p[v.n++] = hi;
}
// dst = a b cut to the run's cut limbs (dst room cut + 1; dst may be a or b)
void vmul(ctx &c, val &dst, const val &a, const val &b) noexcept {
    if (!a.n || !b.n) {
        dst.n = 0, dst.e = 0;
        return;
    }
    mulx(c, c.b.prod, a.p, a.n, b.p, b.n);
    int64_t n = a.n + b.n, e = a.e + b.e;
    while (n && !c.b.prod[n - 1]) --n;
    const int64_t d = n > c.cut ? n - c.cut : 0;
    std::memcpy(dst.p, c.b.prod + d, size_t(n - d) * 8);
    dst.n = n - d, dst.e = e + d;
}
// dst = a + b cut to cut limbs (both nonnegative; limbs below dst's window dropped; dst room min(exact, cut) + 2, distinct)
void vadd(ctx &c, val &dst, const val &a, const val &b, int64_t room = INT64_MAX) noexcept {
    if (!a.n || !b.n) {
        const val &s = a.n ? a : b;
        std::memmove(dst.p, s.p, size_t(s.n) * 8);
        dst.n = s.n, dst.e = s.e;
        return;
    }
    const int64_t top = std::max(a.e + a.n, b.e + b.n), lo = std::max(std::min(a.e, b.e), top - c.cut - 1);
    const int64_t n = top - lo + 1;
    SBN4_CHECKED_INVARIANT(n <= room, "fp exp: a sum within its room");
    // dst = x's limbs from lo (x: the operand reaching top), then + y's from lo, the carry up to dst's spare top limb
    const bool ax = a.e + a.n >= b.e + b.n;
    const val &x = ax ? a : b, &y = ax ? b : a;
    const int64_t xs = std::max<int64_t>(0, lo - x.e), xo = x.e + xs - lo;
    for (int64_t i = 0; i < xo; ++i) dst.p[i] = 0;
    std::memcpy(dst.p + xo, x.p + xs, size_t(x.n - xs) * 8);
    dst.p[n - 1] = 0;
    const int64_t ys = std::max<int64_t>(0, lo - y.e), yo = y.e + ys - lo, yc = y.n - ys;
    if (yc > 0) {
        const limb cy = core::add_n(dst.p + yo, dst.p + yo, y.p + ys, size_t(yc));
        if (cy) core::add_1(dst.p + yo + yc, size_t(n - yo - yc), cy);
    }
    dst.n = n, dst.e = lo;
    trim(dst);
    cut_to(dst, c.cut);
}

// ---- the binary splitting of exp(u 2^-sb) - 1 = T / (Q 2^(sb N)) (docs/proofs/fp-exp.md 12) ----
struct bctx {
    ctx *c;
    val u;
    int64_t sb;         // the per-term shift in bits (a chunk of limbs: 64 (D + L))
    bool unit;          // u = 1, sb = 0: e's series (no power table)
    uint64_t N;         // the chunk's terms (Q's factors at most N)
    const val *pw;      // pw[i] = u^(2^i) (cut)
    limb *top;          // the arena's free end: the pending left values
    const limb *end;    // the arena's end (checked builds: the bound of section 12 holds)
    int64_t tx;         // T's extra limbs for x >= 1 (the folded chunk: T < Q 2^(sb n) e^x)
};
constexpr int64_t limbs_of_bits(int64_t b) noexcept { return (b + 63) >> 6; }
// a word leaf's terms at most, by u's limbs
uint64_t leaf_len(int64_t L) noexcept { return L == 1 ? 32 : L == 2 ? 16 : L <= 4 ? 8 : 4; }
bool is_leaf(const bctx &B, uint64_t n) noexcept {   // (the leaf's integers within cap + 80 limbs)
    const int64_t L = B.u.n;
    return L <= LEAF_L && n <= leaf_len(L) && int64_t(n) * (limbs_of_bits(B.sb) + L + 1) + 16 <= B.c->g.cap + 64;
}
// [a, b), u of at most LEAF_L limbs: Horner in place, T_i = u (Q_(i+1) 2^(sb len) + T_(i+1)), Q_i = (i + 1) Q_(i+1)
// (exact, then cut)
void leaf(bctx &B, val &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    limb *X = c.b.lx, *Tp = c.b.lt;
    const int64_t L = B.u.n;
    int64_t tn = 0, qn = 1;
    Q.p[0] = 1;
    uint64_t len = 0;
    limb qs[24];   // Q 2^r (Q of at most 32 factors below 2^25: 13 limbs)
    for (uint64_t i = b; i-- > a;) {
        const int64_t ob = B.sb * int64_t(len), o = ob >> 6;
        const unsigned r = unsigned(ob & 63);
        const int64_t qm = qn + (r ? 1 : 0), xn = std::max(tn, qm + o) + 1;
        SBN4_CHECKED_INVARIANT(xn + L <= leaf_limbs(c.g) && qn < qroom && qm <= 24, "fp exp: a leaf within its rooms");
        // T += Q 2^ob (xn limbs: one spare)
        for (int64_t j = tn; j < xn; ++j) Tp[j] = 0;
        const limb *qp = Q.p;
        if (r) {
            limb hi = 0;
            for (int64_t j = 0; j < qn; ++j) {
                qs[j] = (Q.p[j] << r) | hi;
                hi = Q.p[j] >> (64 - r);
            }
            qs[qn] = hi;
            qp = qs;
        }
        const limb cq = core::add_n(Tp + o, Tp + o, qp, size_t(qm));
        if (cq) core::add_1(Tp + o + qm, size_t(xn - o - qm), cq);
        int64_t nn = xn;
        while (nn && !Tp[nn - 1]) --nn;
        if (B.unit) {
        } else if (L == 1) {
            const limb hi = core::mul_1(Tp, Tp, size_t(nn), B.u.p[0]);
            if (hi) Tp[nn++] = hi;
        } else {
            core::mul_basecase(X, Tp, size_t(nn), B.u.p, size_t(L));
            std::swap(X, Tp);
            nn += L;
        }
        while (nn && !Tp[nn - 1]) --nn;
        tn = nn;
        const limb qh = core::mul_1(Q.p, Q.p, size_t(qn), limb(i + 1));
        if (qh) Q.p[qn++] = qh;
        ++len;
    }
    // T into its room (cut)
    const int64_t d = tn > c.cut ? tn - c.cut : 0;
    SBN4_CHECKED_INVARIANT(tn - d <= troom, "fp exp: a leaf's T within its room");
    std::memcpy(T.p, Tp + d, size_t(tn - d) * 8);
    T.n = tn - d, T.e = d;
    Q.n = qn, Q.e = 0;
    trim(T);
    cut_to(Q, c.cut);
}
// [a, b): T, Q into the caller's rooms (min(cap + 2, the bounds of section 12)); the left part's on the arena's stack
void bs(bctx &B, val &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    if (is_leaf(B, b - a)) return leaf(B, T, Q, a, b, troom, qroom);
    if (b - a == 1) {   // T = u, Q = a + 1
        std::memcpy(T.p, B.u.p, size_t(B.u.n) * 8);
        T.n = B.u.n, T.e = B.u.e;
        Q.p[0] = limb(a + 1), Q.n = 1, Q.e = 0;
        return;
    }
    const unsigned i = 63 - unsigned(__builtin_clzll(b - a - 1));
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a;
    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + 3 + B.tx);
    const int64_t ql = std::min(c.g.cap + 2, q + 1);
    val TL{B.top, 0, 0}, QL{B.top + tl, 0, 0};
    B.top += tl + ql;
    SBN4_CHECKED_INVARIANT(B.top <= B.end, "fp exp: the burst arena within its bound");
    bs(B, TL, QL, a, m, tl, ql);
    bs(B, T, Q, m, b, troom, qroom);   // T, Q: the right part
    // T = T_L Q_R 2^(sb (b - m)) + u^(m - a) T_R ; Q = Q_L Q_R
    val A{c.b.lx, 0, 0}, Bv{c.b.lt, 0, 0};
    vmul(c, A, TL, Q);
    shift_up(A, B.sb * int64_t(b - m));
    if (B.unit) {
        std::memcpy(Bv.p, T.p, size_t(T.n) * 8);
        Bv.n = T.n, Bv.e = T.e;
    } else {
        vmul(c, Bv, B.pw[i], T);
    }
    vadd(c, T, A, Bv, troom);
    vmul(c, Q, QL, Q);
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp exp: Q within its room");
    B.top -= tl + ql;
}
// One chunk: exp(u 2^-sb) = num / den to N terms (den = Q 2^(sb N), num = den + T) multiplied into up and dn (cut)
void chunk(ctx &c, const val &u, int64_t sb, uint64_t N, val &up, val &dn, int64_t tx = 0) noexcept {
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
    bctx B{&c, u, sb, false, N, pw, a, c.b.ar + c.g.arena, tx};
    SBN4_CHECKED_INVARIANT(a <= B.end, "fp exp: the power table within the arena");
    val T{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};
    bs(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    shift_up(Q, sb * int64_t(N));
    cut_to(Q, c.cut);   // (a shift by sb N bits may add a limb: within the slot's shape again)
    val S{c.b.cs, 0, 0};
    vadd(c, S, Q, T);
    vmul(c, up, up, S);
    vmul(c, dn, dn, Q);
}
// The top limb's chunks when f has no zero top limb (D0 = 0), by bit widths from its leading zeros z (0 when an integer
// part is folded in): piece i is u_i 2^-(d_i + w_i), u_i < 2^w_i, x_i < 2^-d_i, d_0 = z, the widths cut at the limb's
// end (measured from z = 0 2026-11-05, bench/runs/2026-11-05_exp_burst)
constexpr int TOP_SPLIT[] = {32, 32};
static_assert(TOP_SPLIT[0] + NFOLD_BITS <= 64 && (NFOLD >> NFOLD_BITS) == 0 && (NFOLD + 1) * 1.4427 < 64 * NFOLD_EXTRA,
              "fp exp: the folded integer part within the first chunk's word, its bounds");
// Chunks of f (Wd limbs, f < B^-D0): (D, L) = (D0, max(D0, 1)) (D0 = 0: the top limb by TOP_SPLIT), then L = D
// (doubling), while D < Dend and fewer than J; each exp(u B^-(D + L)) = num / den multiplied into up and dn; f's
// consumed limbs zeroed; returns the depth reached (the rest below B^-D). nf (<= NFOLD): an integer part folded into
// the top limb's first chunk (u = nf 2^w + its bits, x < nf + 1; D0 is then 0)
int64_t burst(ctx &c, limb *f, int64_t Wd, int64_t D0, int J, int64_t Dend, val &up, val &dn, limb nf = 0) noexcept {
    if (nf) D0 = 0;
    int64_t D = D0, L = D0 > 0 ? D0 : 1;
    for (int jc = 0; D < Wd && D < Dend && jc < J; ++jc) {
        if (D + L > Wd) L = Wd - D;
        if (D == 0) {   // L = 1: the top limb by bits
            const limb t = f[Wd - 1];
            int64_t d = nf || !t ? 0 : __builtin_clzll(t);
            for (int w0 : TOP_SPLIT) {
                const int w = int(std::min<int64_t>(w0, 64 - d));
                if (w <= 0) break;
                limb ui = (t >> (64 - d - w)) & (w == 64 ? ~limb(0) : (limb(1) << w) - 1);
                if (d == 0 && nf) {   // (x < nf + 1 <= 2^bitw(nf) <= 2^NFOLD_BITS)
                    ui |= nf << w;
                    chunk(c, val{&ui, 1, 0}, w, terms_bits(-bitw(nf), Wd), up, dn, NFOLD_EXTRA);
                } else if (ui) {
                    chunk(c, val{&ui, 1, 0}, d + w, terms_bits(d, Wd), up, dn);
                }
                d += w;
            }
        } else {
            val u{f + (Wd - D - L), L, 0};
            trim(u);
            if (u.n) chunk(c, u, 64 * (D + L), terms_for(D, Wd), up, dn);
        }
        for (int64_t i = Wd - D - L; i < Wd - D; ++i) f[i] = 0;
        D += L, L = D;
    }
    return D;
}
// e = (Q + T) / Q, the series of exp(1) to N(0) terms at Wd: num into cs, den into cd
void econst(ctx &c, int64_t Wd, val &num, val &den) noexcept {
    const uint64_t N = terms_for(0, Wd);
    limb one = 1;
    bctx B{&c, val{&one, 1, 0}, 0, true, N, nullptr, c.b.ar, c.b.ar + c.g.arena, 0};   // (sb = 0)
    val T{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};
    bs(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    num = val{c.b.cs, 0, 0};
    vadd(c, num, Q, T);
    den = Q;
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
    const int N = sinh_terms(R, Wd), m = blocks_of(N);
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

// ---- exp(x) on grid L2 at k limbs by the dioph method into z (docs/proofs/fp-exp.md 10; with a basis, 21-23: its
// logs, Babai's reduction, the chunks from the residual's depth to burst_stop) ----
status dioph_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out, const fp_exp_basis *bs) noexcept {
    const geo &g = c.g;
    const logsrc src = bs ? basis_src(*bs) : table_src();
    const bool neg = x.ns & fp::sign_bit;
    const int64_t WF = k + 3;
    xp::scaled(c.b.T, x, WF);
    const int64_t q = xp::reduce_log2(c.b.T, c.b.t, src.row(0) + (src.L - WF), WF, neg);
    const int64_t s = q - 64 * L2;
    if (s < -1) {
        out = fxr{0, 0};
        return ok_status();
    }
    const int64_t W = (s + 12 + 63) / 64, Wd = W + 1;
    SBN4_INVARIANT(Wd <= g.Wd, "fp exp: W within the plan's");
    // (W below the plan's: expm1 at exp's limbs, exp_top one or more limbs high)
    const int J = bs ? 64 : chunks_of(W);
    c.cut = Wd + 3;
    const limb *tw = c.b.t + (WF - Wd);
    int64_t cr[PMAX] = {};
    bool tneg;   // t' = -acc (exp(t') = 1 / exp(acc))
    if (bs) {
        babai(*bs, tw, Wd, double(std::min<int64_t>(64 * Wd, fp_exp_basis_wcap)), cr);
        dot(c.b.acc, tw, Wd, cr, src);
        tneg = negate_if(c.b.acc, Wd);
    } else {
        tneg = reduce_primes(tw, Wd, cr, c.b.acc);
    }
    // NUM = P prod num_j y, DEN = Q prod den_j: exp(|t'|)'s parts on DEN's side for a negative t'
    int64_t ep[PMAX] = {}, eq[PMAX] = {};
    for (int j = 1; j < src.n; ++j) (cr[j] > 0 ? ep : eq)[j] = cr[j] > 0 ? cr[j] : -cr[j];
    const int64_t pn = prime_power(c, c.b.P, ep, src), qn = prime_power(c, c.b.Q, eq, src);
    val NUM{c.b.NUM, pn, 0}, DEN{c.b.DEN, qn, 0};
    std::memcpy(NUM.p, c.b.P, size_t(pn) * 8);
    std::memcpy(DEN.p, c.b.Q, size_t(qn) * 8);
    val &up = tneg ? DEN : NUM, &dn = tneg ? NUM : DEN;
    if (J > 0) (void)burst(c, c.b.acc, Wd, lead_zeros(c.b.acc, Wd) / 64, J, bs ? burst_stop(Wd) : Wd, up, dn);
    status st = exp_sinh(c, c.b.acc, Wd, c.b.y);
    if (!st.ok()) return st;
    {
        val Y{c.b.y, Wd + 1, -Wd};
        trim(Y);
        vmul(c, up, up, Y);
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

// rq, c.b.div = A / Bd within B^(A.e - Bd.e + 1 - kq) (kq quotient limbs; A.e, Bd.e the tops) on the fp route: as it is
// where the frame has its room, else at the plan's kq_plan >= kq with Bd padded below to g.cap limbs (quoted: section 15)
status divide(ctx &c, fxr &rq, const val &A, val &Bd, int64_t kq, int64_t kq_plan) noexcept {
    if (kq <= 0 || !A.n) {
        rq = fxr{0, 0};
        return ok_status();
    }
    const fx a{A.p, A.e + A.n, uint64_t(A.n)};
    const int64_t be = Bd.e + Bd.n;
    status st = fp_div_call(*c.e, rq, c.b.div, a, fx{Bd.p, be, uint64_t(Bd.n)}, 64 * (a.e - be + 1 - kq) + 2, *c.tu);
    if (st.c != code::insufficient) return st;   // (a failed call took nothing and wrote nothing)
    SBN4_INVARIANT(kq <= kq_plan, "fp exp: a quotient within the plan's");
    if (Bd.n < c.g.cap) {
        const int64_t d = c.g.cap - Bd.n;
        std::memmove(Bd.p + d, Bd.p, size_t(Bd.n) * 8);
        for (int64_t i = 0; i < d; ++i) Bd.p[i] = 0;
        Bd.n = c.g.cap, Bd.e -= d;
    }
    return fp_div_call(*c.e, rq, c.b.div, a, fx{Bd.p, be, uint64_t(Bd.n)}, 64 * (a.e - be + 1 - kq_plan) + 2, *c.tu);
}

// ---- exp(x) on grid L2 at k limbs above the prime logs: e^n exp(f), n = floor(|x|), f = |x| - n, exp(-|x|) =
// 1 / exp(|x|); exp(f) by chunks from depth 0 and the sinh series of the rest (docs/proofs/fp-exp.md 18, 19) ----
status burst_exp(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k, fxr &out) noexcept {
    const int64_t Wd = k + 2;
    SBN4_INVARIANT(Wd <= c.g.Wd, "fp exp: the limbs within the plan's");
    c.cut = Wd + 3;
    const bool neg = x.ns & fp::sign_bit;
    limb *f = c.b.T;
    xp::scaled(f, x, Wd);   // |x| B^Wd: f its Wd fraction limbs, n the integer limb
    const limb n = f[Wd];
    val NUM{c.b.NUM, 1, 0}, DEN{c.b.DEN, 1, 0};
    NUM.p[0] = DEN.p[0] = 1;
    val &up = neg ? DEN : NUM, &dn = neg ? NUM : DEN;
    if (n > NFOLD) {   // e^n, e = num / den: one division and its powers (n <= NFOLD: in the top chunk)
        val en, ed;
        econst(c, Wd, en, ed);
        {
            fxr re;
            const status st = divide(c, re, en, ed, c.cut + 1, c.g.cap + 1);
            if (!st.ok()) return st;
            const int64_t ne = fp::len(re.ns);
            val E{c.b.cn, ne, re.e - ne}, R{c.b.cs, ne, re.e - ne};
            std::memcpy(E.p, c.b.div, size_t(ne) * 8);
            std::memcpy(R.p, c.b.div, size_t(ne) * 8);
            cut_to(E, c.cut);
            cut_to(R, c.cut);
            for (int b = 62 - __builtin_clzll(n); b >= 0; --b) {   // left to right below the top bit
                vmul(c, R, R, R);
                if (n >> b & 1) vmul(c, R, R, E);
            }
            vmul(c, up, up, R);
        }
    }
    (void)burst(c, f, Wd, lead_zeros(f, Wd) / 64, 64, burst_stop(Wd), up, dn, n <= NFOLD ? n : 0);
    status st = exp_sinh(c, f, Wd, c.b.y);
    if (!st.ok()) return st;
    {
        val Y{c.b.y, Wd + 1, -Wd};
        trim(Y);
        vmul(c, up, up, Y);
    }
    // exp(x) = NUM / DEN within 4 B^(L2 - 1) (as it is: on grid L2 - 1; the plan's shape below it), then cut to L2
    fxr rq;
    st = divide(c, rq, NUM, DEN, NUM.e + NUM.n - (DEN.e + DEN.n) + 2 - L2, c.g.k + 3);
    if (!st.ok()) return st;
    const int64_t nq = fp::len(rq.ns), G = rq.e - nq, nz = rq.e - L2;
    if (!nq || nz <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (nz > k) {   // (exp(x) < B^(L2 + k): within the errors of B^(L2 + k))
        for (int64_t i = 0; i < k; ++i) z[i] = ~limb(0);
        out = fxr{L2 + k, uint64_t(k)};
        return ok_status();
    }
    std::memcpy(z, c.b.div + (L2 - G), size_t(nz) * 8);
    out = fxr{L2 + nz, uint64_t(nz)};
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
    auto take = [&](status st, const fp_plan &f) {
        if (st.ok()) b = std::max(b, f.frame_bytes);
        return st;
    };
    fp_plan a{}, d{};
    if (g.method != M_BURST) {   // (dioph, basis: the same run)
        for (int64_t kk : {g.Wd, g.Wd + 1}) {   // (W = k or k + 1: the run's sqrt at Wd + 1, the division at Wd + 2 limbs)
            status st = take(fp_sqrt_query(kk, kk, rest, a, tu), a);
            if (!st.ok()) return st;
            st = take(fp_div_query(kk + 1, g.cap, rest, d, tu), d);
            if (!st.ok()) return st;
        }
    } else {   // burst: the sqrt at Wd + 1, the result's quotient at k + 3, e's at cap + 1 (each over cap)
        status st = take(fp_sqrt_query(g.Wd + 1, g.Wd + 1, rest, a, tu), a);
        if (!st.ok()) return st;
        st = take(fp_div_query(g.k + 3, g.cap, rest, d, tu), d);
        if (!st.ok()) return st;
        st = take(fp_div_query(g.cap + 1, g.cap, rest, d, tu), d);
        if (!st.ok()) return st;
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

// bk: the plan's basis limbs (0: none); bs the basis then
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, bool m1, const tuning &tu, const fp_exp_basis *bs,
           int64_t bk) noexcept {
    const int64_t top = m1 ? fp::expm1_top(x) : fp::exp_top(x), L2 = top - k;
    const bool tiny = m1 && fp::expm1_tiny(x, 64 * L2 + 2);
    const int64_t ke = m1 && !tiny ? fp::exp_top(x) - L2 : k;   // exp's limbs on the grid (expm1: may exceed k)
    const int64_t kp = m1 ? expm1_exp_limbs(k) : k, dmax = fp_exp_dioph_max();   // the plan's exp limbs
    SBN4_INVARIANT(!m1 || tiny || ke <= kp, "fp expm1: exp's limbs within the plan's");
    // dioph where the run's exp is within the prime logs (an expm1 plan above them quotes both, section 15); above,
    // the basis where the run's exp is within the plan's basis limbs (section 23)
    const bool dio = kp <= dmax || (m1 && !tiny && ke <= dmax);
    const bool bas = !dio && bk > 0 && ke <= bk;
    const geo g = dio ? geo_of(std::min(kp, dmax), M_DIOPH)
                      : bas ? geo_of(std::min(kp, bk), M_BASIS) : geo_of(kp, M_BURST);
    if (e.stack.room(1) < own_bytes(g)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    ctx c{&e, mul_rule{&tu, e.team.t ? e.team.width : 1u, false}, {}, &tu, take_bufs(e, g), g, g.cap};
    uint64_t pb = 0;
    const status nq = needs(g, mul_limits{0, c.rule.threads}, tu, c.S, c.rule, pb);
    if (!nq.ok()) return nq;
    auto expo = [&](limb *zz, int64_t kk, fxr &r) {
        return dio ? dioph_exp(c, zz, x, L2, kk, r, nullptr)
                   : bas ? dioph_exp(c, zz, x, L2, kk, r, bs) : burst_exp(c, zz, x, L2, kk, r);
    };
    if (!m1) return expo(z, k, out);
    if (tiny) {
        out = tiny_expm1(c, z, x, L2, k);
        return ok_status();
    }
    limb *w = c.b.v;
    fxr r{0, 0};
    if (ke > 0) {
        const status st = expo(w, ke, r);
        if (!st.ok()) return st;
    }
    out = minus_one(z, w, r, L2, k, c.b.div);
    return ok_status();
}

}  // namespace

int64_t fp_exp_dioph_max() noexcept { return tb::plog_limbs - 3; }
int64_t fp_exp_kmax(bool m1) noexcept {
    if (!m1) return BURST_MAX;
    int64_t k = (3 * BURST_MAX) / 4;
    while (expm1_exp_limbs(k) > BURST_MAX) --k;
    return k;
}

status fp_exp_query(int64_t k, bool m1, const mul_limits &lim, fp_exp_plan &p, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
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
    const int64_t kk = m1 ? expm1_exp_limbs(k) : k, dmax = fp_exp_dioph_max();
    // the geometries a run may take: dioph within the prime logs; above them the basis within its limbs, else burst
    // (and dioph for an expm1 whose exp is within the prime logs on the grid, the basis for one within the basis)
    geo gs[3];
    int ng = 0;
    auto chunks_from_0 = [](int64_t Wd) {
        int J = 0;
        for (int64_t D = 0, L = 1, Ds = burst_stop(Wd); D < Wd && D < Ds; D += L, L = D) ++J;
        return uint8_t(J);
    };
    const int64_t bk = basis && basis->head->k > dmax ? basis->head->k : 0;
    if (kk <= dmax) {
        gs[ng++] = geo_of(kk, M_DIOPH);
        q.method = uint8_t(fp_exp_method::dioph);
        q.J = uint8_t(chunks_of(gs[0].Wd - 1));
    } else if (bk && kk <= bk) {
        gs[ng++] = geo_of(kk, M_BASIS);
        if (m1) gs[ng++] = geo_of(dmax, M_DIOPH);
        q.method = uint8_t(fp_exp_method::basis);
        q.J = chunks_from_0(gs[0].Wd);
        q.bk = kk, q.nb = uint8_t(basis->head->n);
    } else {
        gs[ng++] = geo_of(kk, M_BURST);
        if (m1) gs[ng++] = geo_of(dmax, M_DIOPH);
        if (m1 && bk) gs[ng++] = geo_of(bk, M_BASIS), q.bk = bk, q.nb = uint8_t(basis->head->n);
        q.method = uint8_t(fp_exp_method::burst);
        q.J = chunks_from_0(gs[0].Wd);
    }
    uint64_t own = 0;
    for (int i = 0; i < ng; ++i) own = std::max(own, own_bytes(gs[i]));
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                                lim.threads};
    slot S;
    mul_rule rule;
    uint64_t bytes = 0;
    status r = ok_status();
    for (int i = 0; i < ng && r.ok(); ++i) {
        uint64_t b = 0;
        r = needs(gs[i], rest, tu, S, rule, b);
        bytes = std::max(bytes, b);
    }
    if (!r.ok() && r.c != code::insufficient) return r;
    if (short_room || !r.ok() || (lim.memory_bytes && lim.memory_bytes < own + bytes))
        return insufficient(own + bytes, lim.memory_bytes);
    q.frame_bytes = own + bytes;
    p = q;
    return ok_status();
}

fxr fp_exp_execute(const fp_exp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                   const fp_exp_basis *basis) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_exp_method(p.method) == fp_exp_method::s_kernel) {
        const int64_t top = p.m1 ? fp::expm1_top(x) : fp::exp_top(x), leps = 64 * (top - p.k) + 2;
        return p.m1 ? sbn4_fp_expm1(z, &x, leps) : sbn4_fp_exp(z, &x, leps);
    }
    SBN4_REQUIRE(!p.bk || (basis && basis->head && basis->head->k >= p.bk), "fp exp: the plan's basis");
    fxr out{};
    const status st = run(e, out, z, x, p.k, p.m1, tu, p.bk ? basis : nullptr, p.bk);
    SBN4_INVARIANT(st.ok(), "fp exp: a plan's frame runs it");
    return out;
}

status fp_exp_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, bool m1, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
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
    const status q = fp_exp_query(k, m1, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_exp_execute(p, e, z, x, tu, basis);
    return ok_status();
}

// ---- the basis's block (fexp.hpp) ----
uint64_t fp_exp_basis_level_words(unsigned n) noexcept {
    const uint64_t m = n;
    return 1 + (m * m + 1) / 2 + m * (m + 1) + m;
}
uint64_t fp_exp_basis_bytes(unsigned n, int64_t L, uint32_t levels) noexcept {
    return sizeof(fp_exp_basis_head) + 8 * (2 * uint64_t(n) + uint64_t(n) * uint64_t(L + 1) +
                                            uint64_t(levels) * fp_exp_basis_level_words(n));
}
uint64_t fp_exp_basis_hash(const void *data, uint64_t bytes) noexcept {
    // four lanes of a multiply-xorshift over the words after the head, then folded (a check against damage, not an
    // adversary's)
    const uint64_t *w = static_cast<const uint64_t *>(data) + sizeof(fp_exp_basis_head) / 8;
    const uint64_t n = bytes / 8 - sizeof(fp_exp_basis_head) / 8;
    uint64_t h[4] = {0x243f6a8885a308d3ull, 0x13198a2e03707344ull, 0xa4093822299f31d0ull, 0x082efa98ec4e6c89ull};
    constexpr uint64_t M = 0x9e3779b97f4a7c15ull;
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4)
        for (int l = 0; l < 4; ++l) {
            const uint64_t v = (h[l] ^ w[i + l]) * M;
            h[l] = v ^ (v >> 29);
        }
    for (; i < n; ++i) {
        const uint64_t v = (h[0] ^ w[i]) * M;
        h[0] = v ^ (v >> 29);
    }
    uint64_t r = n * M;
    for (int l = 0; l < 4; ++l) {
        const uint64_t v = (r ^ h[l]) * M;
        r = v ^ (v >> 31);
    }
    return r;
}
status fp_exp_basis_open(const void *data, uint64_t bytes, fp_exp_basis &out) noexcept {
    status bad;
    bad.c = code::integrity;
    if (!data || (reinterpret_cast<uintptr_t>(data) & 7) || bytes < sizeof(fp_exp_basis_head) || bytes % 8) return bad;
    const auto *h = static_cast<const fp_exp_basis_head *>(data);
    if (h->magic != fp_exp_basis_magic || h->version != fp_exp_basis_version || h->n < 1 ||
        h->n > fp_exp_basis_primes_max || h->k < 1 || h->k > BURST_MAX || h->L < h->k + 5 || h->L > BURST_MAX + 64 ||
        h->levels > 4096 || h->bytes != bytes || bytes != fp_exp_basis_bytes(h->n, h->L, h->levels) ||
        h->check != fp_exp_basis_hash(data, bytes))
        return bad;
    const uint64_t *w = static_cast<const uint64_t *>(data) + sizeof(fp_exp_basis_head) / 8;
    // (the reduction takes 2 first, as a shift, and the others as odd factors in words; the weights positive)
    if (w[0] != 2) return bad;
    for (unsigned j = 1; j < h->n; ++j)
        if (w[j] <= w[j - 1] || !(w[j] & 1) || w[j] >> 32) return bad;
    for (unsigned j = 0; j < h->n; ++j)
        if (int64_t(w[h->n + j]) < 1 || int64_t(w[h->n + j]) > (1 << 20)) return bad;
    out.head = h;
    out.primes = w;
    out.omega = reinterpret_cast<const int64_t *>(w + h->n);
    out.logs = w + 2 * uint64_t(h->n);
    out.levels = w + 2 * uint64_t(h->n) + uint64_t(h->n) * uint64_t(h->L + 1);
    return ok_status();
}

}  // namespace sbn4::plan
