// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts of the planned exp (plan/fexp.cpp) and log (plan/flog.cpp) share (docs/proofs/fp-exp.md 10-24,
// docs/proofs/fp-log.md 10-): the reduction by prime logs (greedy over the relation table, Babai over a basis), the
// values cut to the run's limbs, the binary splitting of exp(u 2^-sb) and its chunks, e's series and powers, the
// routed division, the tiny series. Internal to the two translation units (one implementation each, contract 03).
#pragma once
#include "plan/fexp.hpp"
#include "core/fp/exp_parts.hpp"
#include "core/word.hpp"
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

// ---- a run's sizes (limbs; plan/fexp.cpp's geo_of, plan/flog.cpp's) and buffers ----
struct geo {
    int64_t k, WF, Wd, cap, pm, arena, ws;
    int method;
};
struct bufs {
    limb *T, *t, *acc, *y, *ws, *s, *sh, *q, *root, *prod, *P, *Q, *ar, *lx, *lt, *cn, *cd, *cs, *NUM, *DEN, *div, *v;
};
constexpr int64_t leaf_limbs(const geo &g) noexcept { return g.cap + 80; }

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
// fraction limbs of the source's row j and its integer limb: one submul_1 / addmul_1 per row (the top limb mod B; 1.7
// cycles per limb and row against 5.4 for a loop in C, bench/runs/2026-11-05_exp_basis README 7)
void dot(limb *acc, const limb *base, int64_t w, const int64_t *c, const logsrc &src) noexcept {
    for (int64_t i = 0; i < w; ++i) acc[i] = base[i];
    acc[w] = acc[w + 1] = 0;
    for (int j = 0; j < src.n; ++j) {
        if (!c[j]) continue;
        const limb *L = src.row(j) + (src.L - w);
        if (c[j] > 0) acc[w + 1] -= core::submul_1(acc, L, size_t(w + 1), limb(c[j]));
        else acc[w + 1] += core::addmul_1(acc, L, size_t(w + 1), limb(-c[j]));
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
bool reduce_primes(const limb *tw, int64_t Wd, int64_t *c, limb *acc, double maxw) noexcept {
    const logsrc src = table_src();
    for (int j = 0; j < NP; ++j) c[j] = 0;
    const int64_t w6 = Wd < 6 ? Wd : 6;
    limb a6[8];
    dot(a6, tw + (Wd - w6), w6, c, src);
    double dx = to_double(a6, w6);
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
// up = up e^n (n > NFOLD), e = num / den by its series at Wd: one division and its powers, left to right below the top
// bit (on the chunk buffers cn, cs; docs/proofs/fp-exp.md 18)
status epow(ctx &c, int64_t Wd, limb n, val &up) noexcept {
    val en, ed;
    econst(c, Wd, en, ed);
    fxr re;
    const status st = divide(c, re, en, ed, c.cut + 1, c.g.cap + 1);
    if (!st.ok()) return st;
    const int64_t ne = fp::len(re.ns);
    val E{c.b.cn, ne, re.e - ne}, R{c.b.cs, ne, re.e - ne};
    std::memcpy(E.p, c.b.div, size_t(ne) * 8);
    std::memcpy(R.p, c.b.div, size_t(ne) * 8);
    cut_to(E, c.cut);
    cut_to(R, c.cut);
    for (int b = 62 - __builtin_clzll(n); b >= 0; --b) {
        vmul(c, R, R, R);
        if (n >> b & 1) vmul(c, R, R, E);
    }
    vmul(c, up, up, R);
    return ok_status();
}

// expm1 (L1p false) and log1p (true) for tiny x (core::fp::expm1_tiny, fp::log1p_tiny on grid L2: |x| < 2^-z, 4 z >= -64
// L2 + 8): x + x^2 / 2 + x^3 / 6, resp. x - x^2 / 2 + x^3 / 3, on grid G = L2 - 1 by integers (x cut to its top k + 3 limbs in the products: relative B^-(k + 2) of terms below |x|^2), then cut
// to L2 (docs/proofs/fp-exp.md 5, 14)
template <bool L1p>
fxr tiny_series(ctx &c, limb *z, const fx &x, int64_t L2, int64_t k) noexcept {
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
    // |expm1(x)| = |x| -+ x^2 / 2 + |x|^3 / 6, |log1p(x)| = |x| +- x^2 / 2 + |x|^3 / 3 (x^2 / 2 < |x| / 2: no borrow out)
    const bool neg = x.ns & fp::sign_bit;
    add_at(x.d, nx, x.e - nx, 0, false);
    // X2 = xt^2 (2 nt limbs, value B^(2 et)), X2 / 2
    mulx(c, X3, xt, nt, xt, nt);
    std::memcpy(X2, X3, size_t(2 * nt) * 8);
    add_at(X2, 2 * nt, 2 * et, 1, L1p ? !neg : neg);
    // X3 = (X2's top m2 limbs) xt, / 6 (3) on grid G: floor(X3 B^e3 / d) by div1 on the grid-extended integer. X2's
    // dropped limbs cost below B^(2 x.e - m2) |x| < B^(3 x.e - m2) <= B^(G - 1): m2 = 3 x.e - G + 1, or all of X2 (a short
    // x with a small top limb has X2's top limbs zero: its top nt alone lost x^3, 2026-11-05); m2 <= 2 x.e + k + 2 <= k / 3
    // + 5 limbs (tiny: x.e <= -k / 3 + 4 / 3)
    const int64_t m2 = std::min<int64_t>(2 * nt, std::max<int64_t>(1, 3 * x.e - G + 1));
    mulx(c, X3, X2 + (2 * nt - m2), m2, xt, nt);
    const int64_t e3 = 3 * et + (2 * nt - m2), n3 = m2 + nt;   // X3's value X3 B^e3
    // X3 / 6 at grid G: the limbs from G up (those below dropped: < 1 unit of G), then div1 by 6
    limb *X6 = X2;   // (X2 consumed)
    const int64_t m6 = n + 1;
    for (int64_t j = 0; j < m6; ++j) {
        const int64_t i = G + j - e3;
        X6[j] = i >= 0 && i < n3 ? X3[i] : 0;
    }
    xp::div1(X6, X6, m6, L1p ? 3 : 6);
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

}  // namespace

}  // namespace sbn4::plan
