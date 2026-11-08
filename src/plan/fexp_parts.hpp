// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts of the planned exp (plan/fexp.cpp), log (plan/flog.cpp) and trig (plan/ftrig.cpp) share (docs/proofs/fp-exp.md
// 10-25, docs/proofs/fp-log.md 10-17, docs/proofs/fp-trig.md 11, 24): the reduction by prime logs (greedy over the
// relation table, Babai over a basis), the values cut to the run's limbs, the binary splitting of exp(u 2^-sb) and its
// chunks on a team, e's series and powers, the routed division, the tiny series. Internal to the plan layer (namespace
// fparts); the bodies in plan/fexp_parts.cpp, one copy (contract 03), the small helpers and the templates here.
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

namespace fparts {

namespace xp = core::fp::xp;
namespace tb = core::fp::gen;
using core::limb;
using fp::fx;
using fp::fxr;
using u128 = unsigned __int128;
constexpr int NP = tb::plog_count;
constexpr int PMAX = int(fp_exp_basis_primes_max);   // a reduction's primes at most (the table's or a basis's)
static_assert(PMAX >= NP);
status insufficient(uint64_t needed, uint64_t limit) noexcept;
constexpr int MMAX = 32;      // the series' blocks at most
constexpr int DEPTH = 34;     // the binary splitting's levels at most (N < 2^33 terms: exp's chunks to EXP_MAX)
constexpr int LEAF_L = 8;     // a word leaf's u at most this many limbs
constexpr int64_t BURST_MAX = int64_t(1) << 22;   // the burst method's k at most (the fp operations' range)
constexpr int64_t EXP_MAX = int64_t(1) << 30;     // exp's k at most (2026-11-08: p(n)'s exp(C), the lean ladder steps;
                                                  // expm1, log, trig, the basis keep BURST_MAX)
constexpr limb NFOLD = 15;    // burst: an integer part n <= NFOLD folded into the top limb's first chunk (else e^n;
                              // measured 2026-11-05: 1 -9 %, 3 -8 %, 8 -3 %, 12 -4 %, 16 -0.7 / +1.3 % at 8192 / 4102)
constexpr int NFOLD_BITS = 4; // ceil(log2(NFOLD + 1)): the folded chunk's x < 2^NFOLD_BITS
constexpr int64_t NFOLD_EXTRA = 1;   // its T's extra limbs: e^x < 2^((NFOLD + 1) log2 e) = 2^23.1
// The parts' leaf width (2026-11-08, bench/runs/2026-11-08_mtmem): a part of fewer than 2 lw ranks runs its chunks (a
// forked node's child its subtree) one after the other with its products on its ranks, the real ring's on lean's buffers
// (right first, the table's top lazy, merges in place). 2 from 8 ranks and 2^20 working limbs: half the memory at the
// speed of 1 or better (fp exp, medians of 1: on 16 ranks 1.00 at 1.8M limbs, 0.85 at 5.8M; on 8 1.02, 0.96); below
// 2^20 limbs 1 (2: 1.13-1.16 at 578K), and on 4 ranks (2: 1.01-1.37). A probe build may force it (EXP_LEAF_W).
constexpr unsigned leaf_w_for(unsigned w, int64_t Wd) noexcept {
#ifdef EXP_LEAF_W
    (void)w, (void)Wd;
    return EXP_LEAF_W;
#else
    return w >= 8 && Wd >= (int64_t(1) << 20) ? 2 : 1;
#endif
}
enum method_id : int { M_DIOPH = 1, M_BURST = 2, M_BASIS = 3, M_LEAN = 4 };   // (lean: burst on its live buffers only)

inline int bitw(uint64_t v) noexcept { return 64 - __builtin_clzll(v | 1); }
// lg(m!) from below: Stirling's m! >= sqrt(2 pi m) (m / e)^m, less a rounding margin (m >= 1)
double lgfact_lb(double m) noexcept;
// The terms N of exp(x), x < 2^-db (x < 1 for db = 0): the smallest N with (N + 1) db + lg((N + 1)!) >= 64 (Wd + 1) + 4,
// so sum_{j > N} x^j / j! < 2^(-64 (Wd + 1) - 4) (1 + 1/N) relative to exp(x) >= 1 (docs/proofs/fp-exp.md 12)
uint64_t terms_bits(int64_t db, int64_t Wd) noexcept;
inline uint64_t terms_for(int64_t D, int64_t Wd) noexcept { return terms_bits(64 * D, Wd); }   // x < B^-D
// Q of n consecutive factors at most N: below N^n (limbs)
inline int64_t qb(uint64_t n, uint64_t N) noexcept { return int64_t((n * uint64_t(bitw(N)) + 63) / 64) + 1; }
// The rectangular splitting's block length for N terms (sqrt(2N / 3), within [4, MMAX] and N + 1)
int blocks_of(int N) noexcept;
// The burst method's chunks: from depth 0 until the rest is below B^-burst_stop(Wd), then the sinh series (measured
// 2026-11-05 on this code, bench/runs/2026-11-05_exp_burst README 2: Wd / 128 ahead of Wd / 256 by 0.4-1.2 % and of
// Wd / 64 by 1-2 % at 4102..32768)
inline int64_t burst_stop(int64_t Wd) noexcept { return std::max<int64_t>(1, Wd >> 7); }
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
inline int64_t team_stop(int64_t Ds, int64_t Wd, const exec &e, int shift) noexcept {
    return e.team.t && e.team.width >= 2 ? std::min(Wd, Ds << shift) : Ds;
}

// The burst arena (limbs, docs/proofs/fp-exp.md 12): the power table u^(2^i) (entry i at most 2^i L limbs, cap + 1) and
// the recursion's pending left values T_L, Q_L (one pair per level on a stack), for any chunk a run takes. A node at
// depth d >= 1 has at most 2N / 2^d terms; over n terms Q < N^n, T < 2 Q B^(s n). Chunk 0 (D = 0, one limb, s = 1; e
// with s = 0 and no table) at N(0); a deeper chunk (D >= 1, L <= D: D N(D) < Wd + 2, so s n <= 2 (Wd + 2) n / N(D) and
// entry i at most (Wd + 2) / 2^(np - 1 - i)) at N(1), the largest of theirs.
// lazy (lean): the table's entries over cap / 2 limbs not kept, squared up at a merge on the arena's top
// table: the chunk's own power table on it (false: a forked node's, the pending values alone, the table the chunk's)
int64_t arena_of(int64_t Wd, int64_t cap, bool right_first = false, bool lazy = false, bool table = true) noexcept;
// the power table's part of arena_of (left first, every entry kept): a chunk's table within it
int64_t arena_table_of(int64_t Wd, int64_t cap) noexcept;

// ---- a run's sizes (limbs; plan/fexp.cpp's geo_of, plan/flog.cpp's) and buffers ----
struct geo {
    int64_t k, WF, Wd, cap, pm, arena, ws;
    int method;          // (exp's and log's method_id; trig's geo holds its function here)
    bool lean = false;   // exp's lean step (leaf_limbs: LEAF_ROOM)
    int64_t arena_leaf = 0;   // the real ring's leaf parts on a team (lean's arena: right first, the table's top lazy)
    int64_t table = 0;        // the power table's bound (arena_table_of; 0: none): a part of one chunk on a team returns
                              // its arena past the table when the chunk's top node forks (chunk_tq)
    int64_t arena_fork = 0, arena_fork_leaf = 0;   // a forked binary-splitting child's arena: the pending values alone,
                                                   // left first / lean's right first (the table the chunk's, whole and
                                                   // read only; 0: arena / arena_leaf)
};
struct bufs {
    limb *T, *t, *acc, *y, *ws, *s, *sh, *q, *root, *prod, *P, *Q, *ar, *lx, *lt, *cn, *cd, *cs, *NUM, *DEN, *div, *v;
};
// a leaf's work buffers: cap + 80 limbs (a serial merge's products go there too); lean: LEAF_ROOM (its merges need none,
// docs/proofs/fp-exp.md 26; a leaf's integers, n (sb + L + 1) + 16 limbs with L <= LEAF_L and so D <= 8, stay below 370)
constexpr int64_t LEAF_ROOM = 640;
constexpr int64_t leaf_limbs(const geo &g) noexcept { return g.lean ? LEAF_ROOM : g.cap + 80; }

// ---- the run's context: the exec, the product slot, the buffers, the cut (the run's cap: values at most cut limbs) ----
struct ctx {
    const exec *e;
    mul_rule rule;
    slot S;
    const tuning *tu;
    bufs b;
    geo g;
    int64_t cut;
    bool serial = false;   // the chunks and their binary splitting on one rank, the products on the team (the lean
                           // method's: no part's own buffers)
    frame::mark chunk_at{};   // lean (docs/proofs/fp-exp.md 26): the chunks' region (prod, ar, lx, lt, cn) of
    uint64_t chunk_bytes = 0; // chunk_bytes at chunk_at, the last take of the run's buffers; divide releases it
    unsigned leaf_w = leaf_w_for(rule.threads, g.Wd);   // the run's parts' leaf width (by the run's width and limbs;
                                                         // children copy it)
    bool arena_tail = false;   // the arena, then the ring's NW_TAIL work buffers, are the frame's last takes (a part's
                               // fork_child): chunk_tq's forking top node returns them past the table
};
// r (an + bn limbs) = a b exactly on the slot (a, b at most cap limbs each); a square (the same operand) on the square
// route where its need is within the slot's or the frame's room (squares are 0.69-0.72 of products at 2048-65536 limbs,
// 2026-11-05), else on the slot as a product
void mulx(ctx &c, limb *r, const limb *a, int64_t an, const limb *b, int64_t bn) noexcept;
// r (n limbs) = floor(a b / B^n) for n-limb fractions a, b: the exact product's top n limbs (the series' high product)
void hmul(ctx &c, limb *r, const limb *a, const limb *b, int64_t n) noexcept;

// ---- the multi-prime reduction (docs/proofs/fp-exp.md 11, 22) ----
// the primes' logs a reduction reads: the table's 13 (plog, to 4104 fraction limbs) or a basis's n
struct logsrc {
    int n;
    const uint64_t *primes;
    const limb *logs;    // row j at logs + j stride: L fraction limbs, the integer limb on top
    int64_t stride, L;
    const limb *row(int j) const noexcept { return logs + int64_t(j) * stride; }
};
logsrc table_src() noexcept;
logsrc basis_src(const fp_exp_basis &b) noexcept;
// acc (w fraction limbs, two integer limbs; two's complement) = base (w fraction limbs) - sum_j c_j L_j, L_j the top w
// fraction limbs of the source's row j and its integer limb: one submul_1 / addmul_1 per row (the top limb mod B; 1.7
// cycles per limb and row against 5.4 for a loop in C, bench/runs/2026-11-05_exp_basis README 7)
void dot(limb *acc, const limb *base, int64_t w, const int64_t *c, const logsrc &src) noexcept;
double to_double(const limb *acc, int64_t w) noexcept;
// acc (w fraction limbs, two integer limbs) = |acc|: true if it was negative
bool negate_if(limb *acc, int64_t w) noexcept;
// The greedy descent through the relations (arb's _arb_log_reduce_fixed, written anew): t (Wd limbs) - sum c_j log p_j
// tracked in double, resynchronized every 8 rows from a 6-limb dot; each row subtracts the nearest multiple of its eps
// while the weight sum_{j > 0} |c_j| log2 p_j stays within maxw bits (P and Q below 2^maxw). The residual exact into
// acc, its magnitude (a negative one negated: returns true; exp(t') = 1 / exp(|t'|), no lift: a row's coefficients
// would leave the weight bound)
bool reduce_primes(const limb *tw, int64_t Wd, int64_t *c, limb *acc, double maxw) noexcept;

// ---- Babai's nearest plane over a basis's levels (docs/proofs/fp-exp.md 22) ----
struct level_view {
    int64_t sigma;
    const int32_t *U;
    const double *Q, *vl;
};
level_view level_of(const fp_exp_basis &b, uint32_t i) noexcept;
// acc's value 2^sigma (two's complement, w fraction limbs and two integer limbs) from its two leading limbs
double scaled_value(const limb *acc, int64_t w, int64_t sigma) noexcept;
// c (the source's n) = Babai's vector level by level, each from the last one's (the target relative to it: the products
// of the rounding stay small), up to the first whose weight sum_(j >= 1) |c_j| log2 p_j passes maxw or whose residual
// t - sum_j c_j log p_j is not below 1/2 (t: tw's value, Wd fraction limbs, t < 0.7): the last that held; 0 if none.
// Doubles choose c only: the residual is computed exactly from it (docs/proofs/fp-exp.md 22).
void babai(const fp_exp_basis &b, const limb *tw, int64_t Wd, double maxw, int64_t *c) noexcept;

// ---- values m B^e cut to cap limbs (the bit-burst's) ----
struct val {
    limb *p;
    int64_t n, e;   // p[0 .. n) B^e, p[n - 1] != 0 (n = 0: zero)
};
inline void trim(val &x) noexcept {
    while (x.n && !x.p[x.n - 1]) --x.n;
}
inline void cut_to(val &x, int64_t cap) noexcept {
    if (x.n > cap) {
        const int64_t d = x.n - cap;
        std::memmove(x.p, x.p + d, size_t(cap) * 8);
        x.n = cap, x.e += d;
    }
}
// v = v 2^bits (bits >= 0): the whole limbs into the exponent, the rest by one shift of the limbs (room v.n + 1)
void shift_up(val &v, int64_t bits) noexcept;
// the cut product a b left in the slot's output room (c.b.prod): a view of it, valid until the next product
val vmul_view(ctx &c, const val &a, const val &b) noexcept;
// a = a + b in a's rooms (b elsewhere), as vadd's sum: the same limbs, trimmed and cut
void vadd_in(ctx &c, val &a, const val &b, int64_t room) noexcept;
// dst = a b cut to the run's cut limbs (dst room cut + 1; dst may be a or b)
void vmul(ctx &c, val &dst, const val &a, const val &b) noexcept;
// dst = a + b cut to cut limbs (both nonnegative; limbs below dst's window dropped; dst room min(exact, cut) + 2, distinct)
void vadd(ctx &c, val &dst, const val &a, const val &b, int64_t room = INT64_MAX) noexcept;
// dst = |a - b| (a, b >= 0) cut to the run's cut limbs, returns a < b; dst room cut + 2, distinct from a and b (log's
// U - V, trig's signed sums)
bool vdiff(ctx &c, val &dst, const val &a, const val &b) noexcept;
// fixed point, two's complement on n limbs: a += (-1)^neg v B^at (v: nv limbs, at + nv <= n)
void fix_add(limb *a, int64_t n, int64_t at, const limb *v, int64_t nv, bool neg) noexcept;
// The readings (log: from U / V, fp-log.md 11; atan: from V / U, fp-trig.md 14): from depth D while D < Dend and fewer
// than J chunks (jc counts the run's): a reading at D takes L = min(D, Wd - 2 - D) limbs (none left: stop); room(D, L)
// its chunk's room, read(D, L, ub, un, neg) the chunk u (un limbs at ub, below B^L) and its sign, step(u, D, L, neg)
// takes it (the factor, the sum); D, jc past the last reading
template <class Room, class Read, class Step>
status readings(int64_t &D, int &jc, int J, int64_t Dend, int64_t Wd, Room &&room, Read &&read, Step &&step) noexcept {
    for (; jc < J && D < Dend; ++jc) {
        const int64_t L = std::min(D, Wd - 2 - D);
        if (L <= 0) break;
        limb *ub = room(D, L);
        int64_t un = 0;
        bool neg = false;
        const status st = read(D, L, ub, un, neg);
        if (!st.ok()) return st;
        if (un) step(val{ub, un, 0}, D, L, neg);
        D += L;
    }
    return ok_status();
}

// ---- the binary splitting of exp(u 2^-sb) (docs/proofs/fp-exp.md 12, 25; fp-trig.md 11, 24), one engine over a ring R:
// the real ring (exp, log: exp(u 2^-sb) - 1 = T / (Q 2^(sb N)), plan/fexp_parts.cpp) or the rotation ring (sin .. atan2:
// exp(i u 2^-sb) - 1 = (Tr + i Ti) / (Q 2^(sb N)), plan/ftrig.cpp). The ring gives the numerator's type and what
// differs: T (one value, or a signed pair), NT its values, NW the leaf's work buffers, JMIN a forked node's least split
// exponent (the rotation's merge has no i^n from n = 4 on), tl_extra a pending left T's room past q + sb n bits, rooms /
// at (T on consecutive rooms, on the work buffers), leaf, single (one term), merge (T = T_L Q_R 2^(sb n_R) + (i) u^n_L
// T_R into out, the products into A and P: the work buffers, or in place), NW_TAIL (w[0 .. NW_TAIL): a part's work
// buffers taken after its arena, chunk_tq); and for the chunks in parts: cx (the run's
// context) and base (its ctx), acc (a product of factors: num / den, or (Ur + i Ui) / Dn) and NO its values, NBUF and
// merge_bytes (a part's buffers past the common ones, for the quote), take_acc, identity, fold (one chunk into an acc on
// one rank), team_one (one chunk on c's ranks: the acc = its factor), combine (o = o0 o1), apply (o *= p), fork_child (a
// fork part's context: its slot, and for a leaf or a part of one chunk its product room and the chunks' buffers),
// merge_take (a context's product room and merge temporaries where it has none: a forked part's, after its children) ----
struct bctx {
    ctx *c;
    val u;
    int64_t sb;         // the per-term shift in bits (a chunk of limbs: 64 (D + L))
    bool unit;          // u = 1, sb = 0: e's series (no power table; the real ring's)
    uint64_t N;         // the chunk's terms (Q's factors at most N)
    const val *pw;      // pw[i] = u^(2^i) (cut)
    limb *top;          // the arena's free end: the pending left values
    const limb *end;    // the arena's end (checked builds: the bound of section 12 holds)
    int64_t tx;         // T's extra limbs for x >= 1 (the folded chunk: T < Q 2^(sb n) e^x)
    limb *w[4];         // the leaf's work buffers (NW of the ring's; a serial merge's products)
};
constexpr int64_t limbs_of_bits(int64_t b) noexcept { return (b + 63) >> 6; }
// a word leaf's terms at most, by u's limbs
inline uint64_t leaf_len(int64_t L) noexcept { return L == 1 ? 32 : L == 2 ? 16 : L <= 4 ? 8 : 4; }
bool is_leaf(const bctx &B, uint64_t n) noexcept;   // (the leaf's integers within cap + 80 limbs)
// The power table pw[i] = u^(2^i) (cut) for N terms from the arena's start; returns the arena's free end
limb *powers(ctx &c, const val &u, uint64_t N, val *pw) noexcept;
// [a, b): T, Q into the caller's rooms (min(cap + 2, the bounds of section 12)); the left part's on the arena's stack, a
// merge's products on the work buffers
// The lean method's order (c.serial): the right part first onto the arena, the left one into the caller's rooms, then
// the same merge (its products on the work buffers before out is written): the same values, the pending parts at most
// half a node's terms (arena_of's right-first bound)
template <class R>
void bs_rf(bctx &B, typename R::T &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    if (is_leaf(B, b - a)) return R::leaf(B, T, Q, a, b, troom, qroom);
    if (b - a == 1) return R::single(B, T, Q, a);
    const unsigned i = 63 - unsigned(__builtin_clzll(b - a - 1));
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a, nr = b - m;
    const int64_t q = qb(nr, B.N), tr = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nr)) + R::tl_extra(B));
    const int64_t qr = std::min(c.g.cap + 2, q + 1);
    typename R::T TR = R::rooms(B.top, tr);
    val QR{B.top + R::NT * tr, 0, 0};
    B.top += R::NT * tr + qr;
    SBN4_CHECKED_INVARIANT(B.top <= B.end, "fp burst: the arena within its bound (right first)");
    bs_rf<R>(B, TR, QR, m, b, tr, qr);
    bs_rf<R>(B, T, Q, a, m, troom, qroom);   // T, Q: the left part
    if constexpr (R::LEAN_MERGE) {   // (in T's rooms: no work buffers)
        R::merge_rf(B, T, TR, QR, i, nr, troom);
    } else {
        typename R::T A = R::at(B, 0), P = R::at(B, R::NT);
        R::merge(B, T, T, TR, QR, A, P, i, nl, nr, troom);
    }
    vmul(c, Q, Q, QR);
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp burst: Q within its room");
    B.top -= R::NT * tr + qr;
}
template <class R>
void bs(bctx &B, typename R::T &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    if (c.serial) return bs_rf<R>(B, T, Q, a, b, troom, qroom);
    if (is_leaf(B, b - a)) return R::leaf(B, T, Q, a, b, troom, qroom);
    if (b - a == 1) return R::single(B, T, Q, a);
    const unsigned i = 63 - unsigned(__builtin_clzll(b - a - 1));
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a;
    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + R::tl_extra(B));
    const int64_t ql = std::min(c.g.cap + 2, q + 1);
    typename R::T TL = R::rooms(B.top, tl);
    val QL{B.top + R::NT * tl, 0, 0};
    B.top += R::NT * tl + ql;
    SBN4_CHECKED_INVARIANT(B.top <= B.end, "fp burst: the arena within its bound");
    bs<R>(B, TL, QL, a, m, tl, ql);
    bs<R>(B, T, Q, m, b, troom, qroom);   // T, Q: the right part
    typename R::T A = R::at(B, 0), P = R::at(B, R::NT);
    R::merge(B, T, TL, T, Q, A, P, i, nl, b - m, troom);
    vmul(c, Q, QL, Q);
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp burst: Q within its room");
    B.top -= R::NT * tl + ql;
}
// ---- a run's chunks on its team (docs/proofs/fp-exp.md 25, fp-trig.md 24): the chunks are independent factors; on w >= 2
// ranks they run in parts (exec_fork into w0 and w - w0 ranks by their costs, recursively: a part of one rank runs its
// chunks one after the other on its own buffers and slot from its share of the frame, a part of one chunk on w >= 2 ranks
// forks that chunk's binary splitting), each part's product multiplied on the ranks of the part that forked it ----
struct cspec {
    limb w;           // a word chunk's limb (u.p = &w)
    val u;
    int64_t sb;
    uint64_t N;
    int64_t tx;
    double wt;        // its cost for the parts (chunk_cost)
    bool swap;        // its factor's inverse: the real ring's numerator on the dn side (log's chunks of either sign), its
                      // denominator on the up side; the rotation's exp(-i u 2^-sb) (the angle decreases)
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
double chunk_cost(uint64_t N, int64_t sb, int64_t cap) noexcept;
uint64_t chunk_out(const geo &g) noexcept;
// the part tree's frame sizes for one quote (slot bytes per width computed once): any chunks, any split of them
template <class R>
struct part_quote {
    const geo &g;
    const tuning &tu;
    unsigned lwid;   // the run's leaf width
    uint64_t slotb[team_max_width + 1] = {}, bnodeb[team_max_width + 1] = {}, bchildb[team_max_width + 1] = {},
             partb[team_max_width + 1] = {};
    uint64_t slot_at(unsigned w) noexcept {
        if (!slotb[w]) {
            const mul_rule rl{&tu, w, false};
            slotb[w] = slot_bytes(slot_of(size_t(g.cap), size_t(g.cap), rl)) + 1;
        }
        return slotb[w] - 1;
    }
    uint64_t out() const noexcept { return chunk_out(g); }
    uint64_t prod() const noexcept { return take_bytes(uint64_t(2 * g.cap + 2) * 8); }
    uint64_t lw() const noexcept { return take_bytes(uint64_t(leaf_limbs(g)) * 8); }
    uint64_t arena() const noexcept { return take_bytes(uint64_t(g.arena) * 8); }
    // a leaf's buffers: prod, ar, the NW work buffers, the ring's NBUF values (real: cn, cd, cs; rotation: cr, ci, cq and
    // the products' t0 .. t3)
    uint64_t bufs() const noexcept { return prod() + arena() + R::NW * lw() + R::NBUF * out(); }
    // a leaf part's buffers: the real ring's on lean's sizes (right first, the table's top lazy, merges in place)
    uint64_t bufs_leaf() const noexcept {
        if constexpr (R::LEAN_MERGE)
            return prod() + take_bytes(uint64_t(g.arena_leaf) * 8) + R::NW * take_bytes(uint64_t(LEAF_ROOM) * 8) +
                   R::NBUF * out();
        else
            return bufs();
    }
    uint64_t leaf(unsigned w) noexcept { return bufs_leaf() + slot_at(w); }
    // a binary-splitting node on w ranks (its context's buffers apart): one rank's (or a small node's) bs on the slot, or
    // its 2 (NT + 1) outputs, then both children at once (any split) or its slot for the merges. A forked child: one that
    // splits on its ranks: prod, the NW work buffers, its arena and the slot; one that forks again: its children's
    // outputs, then both children at once or prod and the slot for its merges (bs_fork_part: prod after its children)
    // (a leaf child, fewer than 2 leaf_w ranks: its subtree one node after the other, its products on its ranks; the real
    // ring's on lean's sizes)
    uint64_t bchild(unsigned w) noexcept {
        if (!bchildb[w]) {
            const bool leaf = w < 2 * lwid, lean_leaf = R::LEAN_MERGE && leaf;
            const int64_t ar = lean_leaf ? (g.arena_fork_leaf ? g.arena_fork_leaf : g.arena_leaf)
                                         : (g.arena_fork ? g.arena_fork : g.arena);
            const uint64_t on_ranks = prod() + R::NW * (lean_leaf ? take_bytes(uint64_t(LEAF_ROOM) * 8) : lw()) +
                                      take_bytes(uint64_t(ar) * 8) + slot_at(w);
            bchildb[w] = (leaf ? on_ranks : std::max(on_ranks, bfork(w, prod()))) + 1;
        }
        return bchildb[w] - 1;
    }
    // a node that forks (w >= 2 leaf_w): its children's 2 (NT + 1) outputs, then both children at once (any split) or
    // the merges on own (their product room, when not the caller's) and the slot
    uint64_t bfork(unsigned w, uint64_t own) noexcept {
        uint64_t pr = 0;
        for (unsigned a = lwid; a + lwid <= w; a += lwid) pr = std::max(pr, bchild(a) + bchild(w - a));
        return uint64_t(2 * (R::NT + 1)) * out() + std::max(pr, own + slot_at(w));
    }
    uint64_t bnode(unsigned w) noexcept {
        if (w < 2 * lwid) return slot_at(w);
        if (!bnodeb[w]) bnodeb[w] = std::max(slot_at(w), bfork(w, 0)) + 1;
        return bnodeb[w] - 1;
    }
    // a part of w ranks: a leaf (one rank, its chunks), a part of one chunk (the leaf's buffers and the chunk's node), or
    // its children's 2 NO outputs, then both children at once (any split) or its product room, the ring's merge
    // temporaries and its slot for the merges (chunks_part: those after its children)
    uint64_t part(unsigned w) noexcept {
        if (w < 2 * lwid) return leaf(w);
        if (partb[w]) return partb[w] - 1;
        uint64_t pr = 0;
        for (unsigned a = lwid; a + lwid <= w; a += lwid) pr = std::max(pr, part(a) + part(w - a));
        partb[w] = std::max(one(w), uint64_t(2 * R::NO) * out() +
                                        std::max(pr, prod() + R::merge_bytes(lw(), out()) + slot_at(w))) + 1;
        return partb[w] - 1;
    }
    // a part of one chunk on w >= 2 leaf_w ranks: the leaf's buffers, the arena and the NW_TAIL work buffers last: its
    // splitting on its ranks (the slot), or its top node forks (the table alone kept, chunk_tq)
    uint64_t one(unsigned w) noexcept {
        if (!g.table) return bufs() + bnode(w);
        const uint64_t tail = arena() + R::NW_TAIL * lw();
        return bufs() - tail + std::max(tail + slot_at(w), take_bytes(uint64_t(g.table) * 8) + bfork(w, 0));
    }
};
// the run's frame for its chunks on w ranks (any of them, any split): the root's NO outputs, then one chunk's node on
// the run's buffers, or its children's 2 NO outputs and both children at once or the run's slot for the merges (the
// run's own buffers and slot: its own quote)
template <class R>
uint64_t chunks_bytes(const geo &g, const tuning &tu, unsigned w, unsigned lw = 0) noexcept {
    if (w <= 1 || g.Wd < EXP_CHUNKS_PAR_MIN) return 0;
    part_quote<R> q{g, tu, lw ? lw : leaf_w_for(w, g.Wd)};
    if (w < 2 * q.lwid) return uint64_t(R::NO) * q.out() + q.slot_at(w);   // (the run's chunks one after the other)
    uint64_t pr = 0;
    for (unsigned a = q.lwid; a + q.lwid <= w; a += q.lwid) pr = std::max(pr, q.part(a) + q.part(w - a));
    return uint64_t(R::NO) * q.out() + std::max(q.bnode(w), uint64_t(2 * R::NO) * q.out() + std::max(pr, q.slot_at(w)));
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
int part_groups(const double *wt, int n, unsigned w, pgroup *g) noexcept;
// cs[0 .. n) (n >= 2, w >= 2) reordered into the chunks of two sets of groups (part_groups; the groups by ranks, each to
// the set of fewer ranks): w0 the first set's ranks; returns its count of chunks (at least 1, at most n - 1)
int chunk_split(cspec *cs, int n, unsigned w, unsigned &w0) noexcept;
// ---- one chunk on w >= 2 ranks: its binary splitting's nodes of at least EXP_BS_TEAM_MIN terms fork, each child on its
// own buffers and arena (the power table shared, read only), the merges on the node's ranks. A merge needs only its left
// part's length a power of two (pw), so a forked node [a, b) splits at a + 2^j for the j (2^j < b - a, at most 6 below
// bs's, at least JMIN) and the ranks w0 for it that balance the terms per rank best: bs's split alone leaves up to all
// but one of a node's terms on one side (N = 2^17 + 3420 for the top limb's chunk at 32768 limbs). The bounds of section
// 12 hold for any such tree (e_T(n) <= 5 n rho by the same induction; a child's stack within its arena) ----
template <class R>
void bs_team(bctx &B, typename R::T &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept;
// a node of n terms on B's ranks forks (else bs on its ranks)
inline bool bs_forks(const bctx &B, uint64_t n) noexcept {
    const ctx &c = *B.c;
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    return !(w < 2 * c.leaf_w || c.serial || n < EXP_BS_TEAM_MIN || is_leaf(B, n));
}
template <class R>
struct bs_fork {
    const bctx *B;
    uint64_t a[2], b[2];
    int64_t troom[2], qroom[2];
    typename R::T *T[2];
    val *Q[2];
};
template <class R>
void bs_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<bs_fork<R> *>(p);
    const ctx &pc = *j.B->c;
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    ctx c = pc;
    c.e = &pe;
    c.rule = mul_rule{pc.tu, w, false};
    c.S = slot_of(size_t(pc.g.cap), size_t(pc.g.cap), c.rule);
    c.b = bufs{};
    c.arena_tail = false;
    if (R::LEAN_MERGE && w < 2 * pc.leaf_w) {   // (a leaf child: lean's splitting on lean's sizes; the table is the chunk's)
        c.serial = true, c.g.lean = true, c.g.arena = pc.g.arena_fork_leaf ? pc.g.arena_fork_leaf : pc.g.arena_leaf;
        c.chunk_bytes = 0;
    } else if (pc.g.arena_fork) {
        c.g.arena = pc.g.arena_fork;
    }
    bctx B = *j.B;
    B.c = &c;
    // a child that forks again holds only its children's outputs while they run: its merges' product room taken after
    // them (bs_team); one that splits on its ranks: prod, the work buffers, its arena
    if (!bs_forks(B, j.b[part] - j.a[part])) {
        c.b.prod = pe.stack.take<limb>(size_t(2 * pc.g.cap + 2));
        for (int k = 0; k < R::NW; ++k) B.w[k] = pe.stack.take<limb>(size_t(leaf_limbs(c.g)));
        B.top = pe.stack.take<limb>(size_t(c.g.arena)), B.end = B.top + c.g.arena;
    } else {
        for (int k = 0; k < R::NW; ++k) B.w[k] = nullptr;
        B.top = nullptr, B.end = nullptr;
    }
    bs_team<R>(B, *j.T[part], *j.Q[part], j.a[part], j.b[part], j.troom[part], j.qroom[part]);
}
template <class R>
void bs_team(bctx &B, typename R::T &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom) noexcept {
    ctx &c = *B.c;
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    const unsigned lw = c.leaf_w;
    if (!bs_forks(B, b - a)) return bs<R>(B, T, Q, a, b, troom, qroom);
    const unsigned i0 = 63 - unsigned(__builtin_clzll(b - a - 1)), u = w / lw;   // (u groups of lw ranks)
    unsigned i = i0, w0 = lw;
    double best = 0;
    for (unsigned j = i0 + 1; j-- > unsigned(R::JMIN) && j + 6 >= i0;) {   // (the left's share s on w0 ranks: the
        const double s = std::ldexp(1.0, int(j)) / double(b - a);            // larger per-rank share least)
        const unsigned v = std::clamp(unsigned(std::lround(double(u) * s)), 1u, u - 1) * lw;
        const double m = std::max(s / double(v), (1 - s) / double(w - v));
        if (j == i0 || m < best * (1 - 1e-9)) best = m, i = j, w0 = v;
    }
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a;
    const int64_t q = qb(nl, B.N), tl = std::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + R::tl_extra(B));
    const int64_t ql = std::min(c.g.cap + 2, q + 1);
    frame_scope scope(c.e->stack);
    auto out = [&] { return c.e->stack.take<limb>(size_t(c.g.cap + 2)); };
    typename R::T TL = R::rooms(out), TR = R::rooms(out);
    val QL{out(), 0, 0}, QR{out(), 0, 0};
    bs_fork<R> j{&B, {a, m}, {m, b}, {tl, troom}, {ql, qroom}, {&TL, &TR}, {&QL, &QR}};
    part_quote<R> pq{c.g, *c.tu, lw};
    exec_fork(*c.e, w0, size_t(pq.bchild(w0)), size_t(pq.bchild(w - w0)), bs_fork_part<R>, &j);
    limb *const prod = c.b.prod;   // (a forked child's: its merges' product room now, where its children's frames were)
    if (!prod) c.b.prod = c.e->stack.take<limb>(size_t(2 * c.g.cap + 2));
    SBN4_INVARIANT(B.unit || B.pw[i].p, "fp burst: a forked node's power in the chunk's table");   // (no lean table here)
    R::merge(B, T, TL, TR, QR, TL, TR, i, nl, b - m, troom);   // (the products in place)
    vmul(c, Q, QL, QR);
    c.b.prod = prod;
    SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp burst: Q within its room");
}
// One chunk's T and Q: exp((i) u 2^-sb) - 1 = T / Q to N terms (Q = the splitting's Q 2^(sb N), cut), the power table on
// the arena, the leaf on ws (the ring's NW); its binary splitting on c's ranks (Team: the nodes fork) or on one
template <class R, bool Team>
void chunk_tq(ctx &c, limb *const *ws, const val &u, int64_t sb, uint64_t N, int64_t tx, typename R::T &T,
              val &Q) noexcept {
    val pw[DEPTH];
    bctx B{&c, u, sb, false, N, pw, powers(c, u, N, pw), c.b.ar + c.g.arena, tx, {ws[0], ws[1], ws[2], ws[3]}};
    if constexpr (Team) {
        if (c.arena_tail && c.g.table && bs_forks(B, N)) {   // (the top forks: the table alone stays; the forked
            SBN4_INVARIANT(B.top <= c.b.ar + c.g.table, "fp burst: the power table within its bound");   // children's
            c.e->stack.rewind(frame::mark{size_t(reinterpret_cast<uint8_t *>(B.top) - c.e->stack.base())});   // frames
            B.end = B.top;                                                                                  // from there)
            for (int k = 0; k < R::NW_TAIL; ++k) B.w[k] = nullptr;   // (the tail: w[0 .. NW_TAIL))
        }
        c.arena_tail = false;
        bs_team<R>(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    } else {
        bs<R>(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    }
    shift_up(Q, sb * int64_t(N));
    cut_to(Q, c.cut);   // (a shift by sb N bits may add a limb: within the slot's shape again)
}
template <class R>
void chunks_part(typename R::cx &rc, cspec *cs, int n, typename R::acc &o) noexcept;
template <class R>
struct chunk_fork {
    const typename R::cx *parent;
    cspec *cs[2];
    int n[2];
    typename R::acc *o[2];
    unsigned lw;   // the run's leaf width
};
template <class R>
void chunk_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<chunk_fork<R> *>(p);
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    const bool leaf = w < 2 * j.lw;
    typename R::cx rc = R::fork_child(*j.parent, pe, leaf || j.n[part] <= 1, leaf);
    chunks_part<R>(rc, j.cs[part], j.n[part], *j.o[part]);
}
// o (NO values of cap + 2 limbs) = the product of the chunks' factors: on rc's ranks in parts
template <class R>
void chunks_part(typename R::cx &rc, cspec *cs, int n, typename R::acc &o) noexcept {
    ctx &c = R::base(rc);
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    const unsigned lw = c.leaf_w;
    if (w >= 2 * lw && n == 1) return R::team_one(rc, cs[0], o);
    if (w < 2 * lw || n <= 1) {   // (a leaf: its chunks one after the other, their products on its ranks)
        R::identity(o);
        for (int i = 0; i < n; ++i) R::fold(rc, cs[i], o, i);
        return;
    }
    unsigned w0 = 0;   // (the split by groups of lw ranks; the rest of the ranks to the second part)
    const int n0 = chunk_split(cs, n, w / lw, w0);
    w0 *= lw;
    frame_scope scope(c.e->stack);
    typename R::acc o0 = R::take_acc(c), o1 = R::take_acc(c);
    chunk_fork<R> j{&rc, {cs, cs + n0}, {n0, n - n0}, {&o0, &o1}, lw};
    part_quote<R> q{c.g, *c.tu, lw};
    exec_fork(*c.e, w0, size_t(q.part(w0)), size_t(q.part(w - w0)), chunk_fork_part<R>, &j);
    typename R::cx mc = rc;   // (a forked part's merge buffers now, where its children's frames were)
    R::merge_take(mc);
    R::combine(mc, o, o0, o1);
}
// o *= the chunks' factors: one after the other on one rank, in parts on a team
template <class R>
void run_chunks(typename R::cx &rc, cspec *cs, int n, typename R::acc &o) noexcept {
    ctx &c = R::base(rc);
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || c.serial || n < 1 || c.g.Wd < EXP_CHUNKS_PAR_MIN) {
        for (int i = 0; i < n; ++i) R::fold(rc, cs[i], o, i);
        return;
    }
    frame_scope scope(c.e->stack);
    typename R::acc p = R::take_acc(c);
    chunks_part<R>(rc, cs, n, p);
    R::apply(rc, o, p);
}
// ---- the real ring's calls (plan/fexp_parts.cpp) ----
// One chunk: exp(u 2^-sb) = num / den to N terms (den = Q 2^(sb N), num = den + T) multiplied into up and dn (cut)
void chunk(ctx &c, const val &u, int64_t sb, uint64_t N, val &up, val &dn, int64_t tx = 0) noexcept;
// up *= the chunks' numerators, dn *= their denominators (a swapped chunk the other way): one after the other on one
// rank, in parts on a team
void run_chunks(ctx &c, cspec *cs, int n, val &up, val &dn) noexcept;
// the run's frame for its chunks on w ranks (chunks_bytes of the real ring); lw: the leaf width (0: leaf_w_for's)
uint64_t chunks_bytes(const geo &g, const tuning &tu, unsigned w, int, unsigned lw = 0) noexcept;
// the chunks a burst takes at most (the top limb's pieces and the doubling depths below B^-1)
int chunk_specs_max(int64_t Wd) noexcept;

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
template <size_t K>
constexpr int nsplit(const int (&)[K]) noexcept { return int(K); }
// The top word t 2^-64 B^-D in the pieces of the split sp[0 .. nsp) (bit widths from t's leading zeros, cut at the word's
// end; nf, an integer part (D = 0), folded into the first piece): emit(u, sb, db, folded) for each nonzero piece, the
// chunk's argument u 2^-sb below 2^-db (folded: below nf + 1, db = -bitw(nf)) (fp-exp.md 18, fp-log.md 12, fp-trig.md 11)
template <class F>
void top_pieces(limb t, limb nf, int64_t D, const int *sp, int nsp, F &&emit) noexcept {
    int64_t d = nf || !t ? 0 : __builtin_clzll(t);
    for (int si = 0; si < nsp; ++si) {
        const int w = int(std::min<int64_t>(sp[si], 64 - d));
        if (w <= 0) break;
        const limb ui = (t >> (64 - d - w)) & (w == 64 ? ~limb(0) : (limb(1) << w) - 1);
        if (d == 0 && nf) emit(ui | nf << w, int64_t(w), -int64_t(bitw(nf)), true);
        else if (ui) emit(ui, 64 * D + d + w, 64 * D + d, false);
        d += w;
    }
}
// The burst's chunks of f (Wd fraction limbs, f < B^-D0; nf an integer part folded into the top piece, D0 = 0 then):
// (D, L) = (D0, max(D0, 1)), the top limb (D = 0) in the split's pieces, then L = D (doubling), while D < Wd, D < Dend
// and fewer than J; appended to cs[n ..] (the folded piece's T tx_fold extra limbs; swap: the factors' inverse) with
// their costs at cap; z0: f's limbs from z0 up consumed; returns the depth reached (the rest below B^-D)
int64_t burst_specs(limb *f, int64_t Wd, limb nf, int64_t D0, int J, int64_t Dend, const int *sp, int nsp, int64_t tx_fold,
                    bool swap, int64_t cap, cspec *cs, int &n, int64_t &z0) noexcept;
// e = (Q + T) / Q, the series of exp(1) to N(0) terms at Wd: num into cs, den into cd
void econst(ctx &c, int64_t Wd, val &num, val &den) noexcept;


// rq, c.b.div = A / Bd within B^(A.e - Bd.e + 1 - kq) (kq quotient limbs; A.e, Bd.e the tops) on the fp route: as it is
// where the frame has its room, else at the plan's kq_plan >= kq with Bd padded below to g.cap limbs (quoted: section 15)
status divide(ctx &c, fxr &rq, const val &A, val &Bd, int64_t kq, int64_t kq_plan) noexcept;
// up = up e^n (n > NFOLD), e = num / den by its series at Wd: one division and its powers, left to right below the top
// bit (on the chunk buffers cn, cs; docs/proofs/fp-exp.md 18)
status epow(ctx &c, int64_t Wd, limb n, val &up) noexcept;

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

}  // namespace fparts

}  // namespace sbn4::plan
