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
#include "team/exec.hpp"
#include <algorithm>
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
// The burst's stop on a team of w >= 2 ranks (section 25): Ds << shift within Wd. The chunks run in parts, the rest's
// series mostly on one rank (its scalar steps): deeper chunks pay there (the quote: a deeper stop only shortens the
// series, and the chunks' bounds hold for every depth). Shifts measured 0 .. 3 at 4200, 16384, 65536 limbs on 8 and 16
// ranks (2026-11-06): exp 2 (0.82-1.00 of 0), log 1 (0.93-1.00; its readings' copies grow with the stop), sin, cos, tan
// 1 (0.84-0.96), atan 2 (0.73-0.92)
#ifndef EXP_TEAM_STOP
#define EXP_TEAM_STOP 2
#endif
#ifndef LOG_TEAM_STOP
#define LOG_TEAM_STOP 1
#endif
#ifndef TRIG_TEAM_STOP
#define TRIG_TEAM_STOP 1
#endif
#ifndef ATAN_TEAM_STOP
#define ATAN_TEAM_STOP 2
#endif
int64_t team_stop(int64_t Ds, int64_t Wd, const exec &e, int shift) noexcept {
    return e.team.t && e.team.width >= 2 ? std::min(Wd, Ds << shift) : Ds;
}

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
// The power table pw[i] = u^(2^i) (cut) for N terms from the arena's start; returns the arena's free end
limb *powers(ctx &c, const val &u, uint64_t N, val *pw) noexcept {
    limb *a = c.b.ar;
    const int64_t L = u.n;
    pw[0] = val{a, L, 0};
    std::memcpy(a, u.p, size_t(L) * 8);
    a += std::min(c.g.cap + 1, L + 1);
    for (int np = 1; (uint64_t(1) << np) < N; ++np) {
        pw[np] = val{a, 0, 0};
        vmul(c, pw[np], pw[np - 1], pw[np - 1]);
        a += std::min(c.g.cap + 1, (int64_t(1) << np) * L + 1);
    }
    SBN4_CHECKED_INVARIANT(a <= c.b.ar + c.g.arena, "fp exp: the power table within the arena");
    return a;
}
// One chunk: exp(u 2^-sb) = num / den to N terms (den = Q 2^(sb N), num = den + T) multiplied into up and dn (cut)
void chunk(ctx &c, const val &u, int64_t sb, uint64_t N, val &up, val &dn, int64_t tx = 0) noexcept {
    val pw[DEPTH];
    bctx B{&c, u, sb, false, N, pw, powers(c, u, N, pw), c.b.ar + c.g.arena, tx};
    val T{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};
    bs(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    shift_up(Q, sb * int64_t(N));
    cut_to(Q, c.cut);   // (a shift by sb N bits may add a limb: within the slot's shape again)
    val S{c.b.cs, 0, 0};
    vadd(c, S, Q, T);
    vmul(c, up, up, S);
    vmul(c, dn, dn, Q);
}
// ---- a run's chunks on its team (docs/proofs/fp-exp.md 25): the chunks are independent factors; on w >= 2 ranks they
// run in parts (exec_fork into w0 and w - w0 ranks by their costs, recursively: a part of one rank runs its chunks one
// after the other on its own buffers and slot from its share of the frame, a part of one chunk on w >= 2 ranks forks that
// chunk's binary splitting), each part's numerator and denominator multiplied on the ranks of the part that forked it ----
struct cspec {
    limb w;           // a word chunk's limb (u.p = &w)
    val u;
    int64_t sb;
    uint64_t N;
    int64_t tx;
    double wt;        // its cost for the parts (chunk_cost)
    bool swap;        // its numerator on the dn side (log's chunks of either sign), its denominator on the up side
};
constexpr int CHUNK_SPECS = 48;
#ifndef EXP_CHUNKS_PAR_MIN
#define EXP_CHUNKS_PAR_MIN 1   // the working limbs from which a team's chunks run in parts (measured: section 25)
#endif
#ifndef EXP_BS_TEAM_MIN
#define EXP_BS_TEAM_MIN 64     // a binary-splitting node's terms from which it forks on a team (section 25)
#endif
// A chunk's cost for the parts (section 25): its binary splitting's levels, level j min(2^j, s) products at the cap (s =
// the full T and Q over the cap: N (sb + log2 N) bits), times 1 + 8 / sb (the leaves' share: the top limb's 16-bit
// pieces 1.45-1.5, 32 1.27-1.32, 64 1.13-1.15), plus the table's; within 10 % of the per-chunk times at 8192 and 32768
// limbs (2026-11-06)
double chunk_cost(uint64_t N, int64_t sb, int64_t cap) noexcept {
    if (N <= 1) return 0.05;
    const double l2 = std::log2(double(N)), s = double(N) * (double(sb) + l2) / (64.0 * double(cap));
    double t = 0;
    for (int j = 0; j < int(std::ceil(l2)); ++j) t += std::min(std::ldexp(1.0, j), s);
    return (1 + 8.0 / double(std::max<int64_t>(sb, 1))) * t + 0.5;
}
uint64_t chunk_out(const geo &g) noexcept { return take_bytes(uint64_t(g.cap + 2) * 8); }
// the part tree's frame sizes for one quote (slot bytes per width computed once): any chunks, any split of them
struct part_quote {
    const geo &g;
    const tuning &tu;
    uint64_t slotb[team_max_width + 1] = {};
    uint64_t slot_at(unsigned w) noexcept {
        if (!slotb[w]) {
            const mul_rule rl{&tu, w, false};
            slotb[w] = slot_bytes(slot_of(size_t(g.cap), size_t(g.cap), rl)) + 1;
        }
        return slotb[w] - 1;
    }
    uint64_t prod() const noexcept { return take_bytes(uint64_t(2 * g.cap + 2) * 8); }
    uint64_t lxlt() const noexcept { return 2 * take_bytes(uint64_t(leaf_limbs(g)) * 8); }
    uint64_t arena() const noexcept { return take_bytes(uint64_t(g.arena) * 8); }
    uint64_t bufs() const noexcept { return prod() + arena() + lxlt() + 3 * chunk_out(g); }   // prod, ar, lx, lt, cn, cd, cs
    uint64_t leaf(unsigned w) noexcept { return bufs() + slot_at(w); }
    // a binary-splitting node on w ranks (its context's buffers apart): one rank's (or a small node's) bs on the slot, or
    // its four outputs, then both children at once (any split) or its slot for the merges
    uint64_t bnodeb[team_max_width + 1] = {}, bchildb[team_max_width + 1] = {};
    uint64_t bchild(unsigned w) noexcept {   // a forked node: prod, lx, lt, its arena, the node
        if (!bchildb[w]) bchildb[w] = prod() + lxlt() + arena() + bnode(w) + 1;
        return bchildb[w] - 1;
    }
    uint64_t bnode(unsigned w) noexcept {
        if (w <= 1) return slot_at(1);
        if (bnodeb[w]) return bnodeb[w] - 1;
        uint64_t pr = 0;
        for (unsigned a = 1; a < w; ++a) pr = std::max(pr, bchild(a) + bchild(w - a));
        bnodeb[w] = std::max(slot_at(w), 4 * chunk_out(g) + std::max(pr, slot_at(w))) + 1;
        return bnodeb[w] - 1;
    }
    // a part of w ranks: a leaf (one rank, its chunks), a part of one chunk (the leaf's buffers and the chunk's node), or
    // its product room, its children's four outputs, then both children at once (any split) or its slot for the merges
    uint64_t partb[team_max_width + 1] = {};
    uint64_t part(unsigned w) noexcept {
        if (w <= 1) return leaf(1);
        if (partb[w]) return partb[w] - 1;
        uint64_t pr = 0;
        for (unsigned a = 1; a < w; ++a) pr = std::max(pr, part(a) + part(w - a));
        partb[w] = std::max(bufs() + bnode(w), prod() + 4 * chunk_out(g) + std::max(pr, slot_at(w))) + 1;
        return partb[w] - 1;
    }
};
// the run's frame for its chunks on w ranks (any of them, any split): the root's two outputs, then one chunk's node on the
// run's buffers, or its children's four outputs and both children at once or the run's slot for the merges (the run's
// own buffers and slot: its own quote)
[[maybe_unused]] uint64_t chunks_bytes(const geo &g, const tuning &tu, unsigned w, int) noexcept {
    if (w <= 1 || g.Wd < EXP_CHUNKS_PAR_MIN) return 0;
    part_quote q{g, tu};
    uint64_t pr = 0;
    for (unsigned a = 1; a < w; ++a) pr = std::max(pr, q.part(a) + q.part(w - a));
    return 2 * chunk_out(g) + std::max(q.bnode(w), 4 * chunk_out(g) + std::max(pr, q.slot_at(w)));
}
// ---- the parts' allocation (section 25): the chunks into groups of ranks, a chunk costlier than the makespan T alone on
// the fewest ranks within T (one chunk on r >= 2 ranks at PAR_EFF r times one rank's speed: 1.64-1.79 on 2 ranks,
// 2026-11-06), the rest first fit into one-rank bins within T, T the least that fits (bisection); ranks left over to the
// slowest group (a bin of several chunks split in two by cost) ----
constexpr double PAR_EFF = 0.85;
inline double par_time(double wt, unsigned r) noexcept { return r <= 1 ? wt : wt / (PAR_EFF * double(r)); }
struct pgroup {
    double load;
    unsigned r;
    int n;
    int at[CHUNK_SPECS];   // (its chunks' indices)
};
// wt[0 .. n) (heaviest first) into groups for w ranks; returns their count (sum of r = w)
int part_groups(const double *wt, int n, unsigned w, pgroup *g) noexcept {
    double total = 0;
    for (int i = 0; i < n; ++i) total += wt[i];
    auto fit = [&](double T, pgroup *out) -> int {   // the groups within T, or -1
        int k = 0;
        unsigned used = 0;
        for (int i = 0; i < n; ++i) {
            if (wt[i] > T) {
                unsigned r = 2;
                while (r <= w && par_time(wt[i], r) > T) ++r;
                if (r > w) return -1;
                out[k].load = wt[i], out[k].r = r, out[k].n = 1, out[k].at[0] = i, ++k;
                used += r;
                continue;
            }
            int b = -1;
            for (int j = 0; j < k && b < 0; ++j)
                if (out[j].r == 1 && out[j].load + wt[i] <= T) b = j;
            if (b < 0) {
                b = k++;
                out[b].load = 0, out[b].r = 1, out[b].n = 0;
                ++used;
            }
            out[b].load += wt[i], out[b].at[out[b].n++] = i;
        }
        return used <= w ? k : -1;
    };
    double lo = total / double(w), hi = total;
    for (int it = 0; it < 40 && hi - lo > 1e-6 * hi; ++it) {
        const double mid = 0.5 * (lo + hi);
        (fit(mid, g) >= 0 ? hi : lo) = mid;
    }
    int k = fit(hi, g);
    SBN4_INVARIANT(k >= 1, "fp exp: the parts' allocation fits");
    unsigned used = 0;
    for (int j = 0; j < k; ++j) used += g[j].r;
    for (; used < w; ++used) {   // (the slowest group gains a rank)
        int s = 0;
        for (int j = 1; j < k; ++j)
            if (par_time(g[j].load, g[j].r) > par_time(g[s].load, g[s].r)) s = j;
        if (g[s].n == 1) {
            ++g[s].r;
            continue;
        }
        pgroup a = g[s], &b = g[k++];   // (split in two by cost, the heaviest first)
        g[s].load = 0, g[s].n = 0, b.load = 0, b.r = 1, b.n = 0;
        for (int i = 0; i < a.n; ++i) {
            pgroup &d = g[s].load <= b.load ? g[s] : b;
            d.load += wt[a.at[i]], d.at[d.n++] = a.at[i];
        }
    }
    return k;
}
// cs[0 .. n) (n >= 2, w >= 2) reordered into the chunks of two sets of groups (part_groups; the groups by ranks, each to
// the set of fewer ranks): w0 the first set's ranks; returns its count of chunks (at least 1, at most n - 1)
template <class S>
int chunk_split(S *cs, int n, unsigned w, unsigned &w0) noexcept {
    int ord[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord, ord + n, [&](int a, int b) { return cs[a].wt > cs[b].wt; });
    double wt[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) wt[i] = cs[ord[i]].wt;
    pgroup g[CHUNK_SPECS];
    const int k = part_groups(wt, n, w, g);
    SBN4_INVARIANT(k >= 2, "fp exp: two groups of chunks at least");
    int gi[CHUNK_SPECS];
    for (int j = 0; j < k; ++j) gi[j] = j;
    std::stable_sort(gi, gi + k, [&](int a, int b) { return g[a].r > g[b].r; });
    bool in0[CHUNK_SPECS];
    unsigned r[2] = {0, 0};
    int n0 = 0;
    for (int j = 0; j < k; ++j) {
        const pgroup &q = g[gi[j]];
        const int s = r[0] <= r[1] ? 0 : 1;
        r[s] += q.r;
        for (int i = 0; i < q.n; ++i) in0[ord[q.at[i]]] = s == 0;
        if (s == 0) n0 += q.n;
    }
    w0 = r[0];
    S tmp[CHUNK_SPECS];
    int a = 0, b = n0;
    for (int i = 0; i < n; ++i) {
        S &d = tmp[in0[i] ? a++ : b++];
        d = cs[i];
        if (cs[i].u.p == &cs[i].w) d.u.p = nullptr;   // (a word chunk's limb: re-pointed after the move)
    }
    for (int i = 0; i < n; ++i) {
        cs[i] = tmp[i];
        if (!cs[i].u.p) cs[i].u.p = &cs[i].w;
    }
    return n0;
}
// ---- one chunk on w >= 2 ranks: its binary splitting's nodes of at least EXP_BS_TEAM_MIN terms fork, each child on its
// own buffers and arena (the power table shared, read only), the merges on the node's ranks. A merge needs only its left
// part's length a power of two (pw), so a forked node [a, b) splits at a + 2^j for the j (2^j < b - a, at most 6 below
// bs's) and the ranks w0 for it that balance the terms per rank best: bs's split alone leaves up to all but one of a
// node's terms on one side (N = 2^17 + 3420 for the top limb's chunk at 32768 limbs). The bounds of section 12 hold for
// any such tree (e_T(n) <= 5 n rho by the same induction; a child's stack within its arena) ----
void bs_team(bctx &B, val &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept;
struct bs_fork {
    const bctx *B;
    uint64_t a[2], b[2];
    int64_t troom[2], qroom[2];
    val *T[2], *Q[2];
};
void bs_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<bs_fork *>(p);
    const ctx &pc = *j.B->c;
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    ctx c = pc;
    c.e = &pe;
    c.rule = mul_rule{pc.tu, w, false};
    c.S = slot_of(size_t(pc.g.cap), size_t(pc.g.cap), c.rule);
    c.b = bufs{};
    c.b.prod = pe.stack.take<limb>(size_t(2 * pc.g.cap + 2));
    c.b.lx = pe.stack.take<limb>(size_t(leaf_limbs(pc.g)));
    c.b.lt = pe.stack.take<limb>(size_t(leaf_limbs(pc.g)));
    limb *ar = pe.stack.take<limb>(size_t(pc.g.arena));
    bctx B = *j.B;
    B.c = &c, B.top = ar, B.end = ar + pc.g.arena;
    bs_team(B, *j.T[part], *j.Q[part], j.a[part], j.b[part], j.troom[part], j.qroom[part]);
}
void bs_team(bctx &B, val &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || b - a < EXP_BS_TEAM_MIN || is_leaf(B, b - a)) return bs(B, T, Q, a, b, troom, qroom);
    const unsigned i0 = 63 - unsigned(__builtin_clzll(b - a - 1));
    unsigned i = i0, w0 = 1;
    double best = 0;
    for (unsigned j = i0 + 1; j-- > 0 && j + 6 >= i0;) {   // (the left's share s on w0 ranks: the larger per-rank share least)
        const double s = std::ldexp(1.0, int(j)) / double(b - a);
        const unsigned v = std::clamp(unsigned(std::lround(double(w) * s)), 1u, w - 1);
        const double m = std::max(s / double(v), (1 - s) / double(w - v));
        if (j == i0 || m < best * (1 - 1e-9)) best = m, i = j, w0 = v;
    }
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a;
    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + 3 + B.tx);
    const int64_t ql = std::min(c.g.cap + 2, q + 1);
    frame_scope scope(c.e->stack);
    auto out = [&] { return val{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0}; };
    val TL = out(), QL = out(), TR = out(), QR = out();
    bs_fork j{&B, {a, m}, {m, b}, {tl, troom}, {ql, qroom}, {&TL, &TR}, {&QL, &QR}};
    part_quote pq{c.g, *c.tu};
    exec_fork(*c.e, w0, size_t(pq.bchild(w0)), size_t(pq.bchild(w - w0)), bs_fork_part, &j);
    // T = T_L Q_R 2^(sb (b - m)) + u^(2^i) T_R ; Q = Q_L Q_R (as bs)
    vmul(c, TL, TL, QR);
    shift_up(TL, B.sb * int64_t(b - m));
    if (!B.unit) vmul(c, TR, B.pw[i], TR);
    vadd(c, T, TL, TR, troom);
    vmul(c, Q, QL, QR);
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp exp: Q within its room");
}
// one chunk on c's ranks (c: a part's leaf buffers or the run's): up = its numerator, dn = its denominator (as chunk on
// up = dn = 1), the power table's squares on the team
void chunk_team(ctx &c, const cspec &s, val &up, val &dn) noexcept {
    val pw[DEPTH];
    bctx B{&c, s.u, s.sb, false, s.N, pw, powers(c, s.u, s.N, pw), c.b.ar + c.g.arena, s.tx};
    val T{c.b.cn, 0, 0}, Q{c.b.cd, 0, 0};
    bs_team(B, T, Q, 0, s.N, c.g.cap + 2, c.g.cap + 2);
    shift_up(Q, s.sb * int64_t(s.N));
    cut_to(Q, c.cut);
    vadd(c, up, Q, T);
    std::memcpy(dn.p, Q.p, size_t(Q.n) * 8);
    dn.n = Q.n, dn.e = Q.e;
}
void chunks_part(ctx &c, cspec *cs, int n, val &U, val &D) noexcept;
struct chunk_fork {
    const ctx *parent;
    cspec *cs[2];
    int n[2];
    val *U[2], *D[2];
};
void chunk_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<chunk_fork *>(p);
    const ctx &pc = *j.parent;
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    ctx c = pc;
    c.e = &pe;
    c.rule = mul_rule{pc.tu, w, false};
    c.S = slot_of(size_t(pc.g.cap), size_t(pc.g.cap), c.rule);
    c.b = bufs{};
    c.b.prod = pe.stack.take<limb>(size_t(2 * pc.g.cap + 2));
    if (w <= 1 || j.n[part] <= 1) {   // (a leaf, or one chunk: the chunks' own buffers)
        c.b.ar = pe.stack.take<limb>(size_t(pc.g.arena));
        c.b.lx = pe.stack.take<limb>(size_t(leaf_limbs(pc.g)));
        c.b.lt = pe.stack.take<limb>(size_t(leaf_limbs(pc.g)));
        c.b.cn = pe.stack.take<limb>(size_t(pc.g.cap + 2));
        c.b.cd = pe.stack.take<limb>(size_t(pc.g.cap + 2));
        c.b.cs = pe.stack.take<limb>(size_t(pc.g.cap + 2));
    }
    chunks_part(c, j.cs[part], j.n[part], *j.U[part], *j.D[part]);
}
// U, D (cap + 2 limbs each) = the product of the chunks' numerators, denominators: on c's ranks in parts
void chunks_part(ctx &c, cspec *cs, int n, val &U, val &D) noexcept {
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w >= 2 && n == 1) return chunk_team(c, cs[0], cs[0].swap ? D : U, cs[0].swap ? U : D);
    if (w <= 1 || n <= 1) {
        U.p[0] = D.p[0] = 1, U.n = D.n = 1, U.e = D.e = 0;
        for (int i = 0; i < n; ++i) chunk(c, cs[i].u, cs[i].sb, cs[i].N, cs[i].swap ? D : U, cs[i].swap ? U : D, cs[i].tx);
        return;
    }
    unsigned w0 = 0;
    const int n0 = chunk_split(cs, n, w, w0);
    frame_scope scope(c.e->stack);
    val U0{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0}, D0{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0};
    val U1{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0}, D1{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0};
    chunk_fork j{&c, {cs, cs + n0}, {n0, n - n0}, {&U0, &U1}, {&D0, &D1}};
    part_quote q{c.g, *c.tu};
    exec_fork(*c.e, w0, size_t(q.part(w0)), size_t(q.part(w - w0)), chunk_fork_part, &j);
    vmul(c, U, U0, U1);
    vmul(c, D, D0, D1);
}
// up *= the chunks' numerators, dn *= their denominators: one after the other on one rank, in parts on a team
[[maybe_unused]] void run_chunks(ctx &c, cspec *cs, int n, val &up, val &dn) noexcept {
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || n < 1 || c.g.Wd < EXP_CHUNKS_PAR_MIN) {
        for (int i = 0; i < n; ++i) chunk(c, cs[i].u, cs[i].sb, cs[i].N, cs[i].swap ? dn : up, cs[i].swap ? up : dn, cs[i].tx);
        return;
    }
    frame_scope scope(c.e->stack);
    val U{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0}, D{c.e->stack.take<limb>(size_t(c.g.cap + 2)), 0, 0};
    chunks_part(c, cs, n, U, D);
    vmul(c, up, up, U);
    vmul(c, dn, dn, D);
}
// the chunks a burst takes at most (the top limb's pieces and the doubling depths below B^-1)
[[maybe_unused]] int chunk_specs_max(int64_t Wd) noexcept { return 6 + bitw(uint64_t(Wd)) + 1; }

// The top limb's chunks when f has no zero top limb (D0 = 0), by bit widths from its leading zeros z (0 when an integer
// part is folded in): piece i is u_i 2^-(d_i + w_i), u_i < 2^w_i, x_i < 2^-d_i, d_0 = z, the widths cut at the limb's
// end (measured from z = 0 2026-11-05, bench/runs/2026-11-05_exp_burst)
constexpr int TOP_SPLIT[] = {32, 32};
static_assert(TOP_SPLIT[0] + NFOLD_BITS <= 64 && (NFOLD >> NFOLD_BITS) == 0 && (NFOLD + 1) * 1.4427 < 64 * NFOLD_EXTRA,
              "fp exp: the folded integer part within the first chunk's word, its bounds");
#ifndef EXP_TEAM_SPLIT
#define EXP_TEAM_SPLIT 16, 16, 32   // (on a team: W8 -5 .. -8 %, W16 -10 .. -17 % against 32 + 32, 2026-11-06, fp-exp.md 25)
#endif
constexpr int TEAM_SPLIT[] = {EXP_TEAM_SPLIT};   // (the top limb's pieces on a team, exp's burst and log's top chunks)
static_assert(TEAM_SPLIT[0] + NFOLD_BITS <= 64, "fp exp: nf folds into the team split's first piece");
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
