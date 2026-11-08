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
#if defined(EXP_TREE_TRACE) || defined(EXP_PLAN_TRACE) || defined(EXP_PLAN_COUNT) || defined(EXP_FORK_TRACE) || defined(EXP_DUMP) || \
    defined(EXP_SWITCHES) || defined(EXP_ROOM_SCAN)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#endif
#include <climits>
#include <cmath>

namespace sbn4::plan {

namespace fparts {
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)   // (measurement builds: the choices forced by the environment)
inline int exp_force(const char *name) noexcept {
    const char *v = std::getenv(name);
    return v ? std::atoi(v) : 0;
}
inline int exp_force_tree() noexcept { static const int v = exp_force("EXP_FT"); return v; }
inline int exp_force_part() noexcept { static const int v = exp_force("EXP_FP"); return v; }
inline bool exp_loaded() noexcept { static const bool v = !exp_force("EXP_NOLOAD"); return v; }
inline unsigned exp_tree_lw() noexcept { static const unsigned v = exp_force("EXP_TLW") ? unsigned(exp_force("EXP_TLW")) : 1u; return v; }
#define EXP_TREE_LW (exp_tree_lw())   // the trees' fork leaves: forks stop below 2 lw ranks
#define EXP_LOADED (exp_loaded())   // EXP_NOLOAD=1: forked parts on the unloaded rule
#define EXP_TREE_FORCE (exp_force_tree())   // 1 never fork, 2 fork every node that may
#define EXP_PART_FORCE (exp_force_part())   // 1 never split, 2 split down to one rank, 3 down to two
inline bool exp_seq_below() noexcept { static const bool v = exp_force("EXP_SEQ_BELOW"); return v; }
#define EXP_SEQ_BELOW (exp_seq_below())   // EXP_SEQ_BELOW=1: a node below the forks may run seq too
inline bool exp_runplan() noexcept { static const bool v = exp_force("EXP_RUNPLAN"); return v; }
#define EXP_RUNPLAN (exp_runplan())   // EXP_RUNPLAN=1: the run's own chunks planned within the frame (no bound family's plan)
inline bool exp_runfirst() noexcept { static const bool v = !std::getenv("EXP_RUNFIRST") || exp_force("EXP_RUNFIRST"); return v; }
#define EXP_RUNFIRST (exp_runfirst())   // EXP_RUNFIRST=0: the bound family's plan first
inline double exp_tie() noexcept { static const double v = std::getenv("EXP_TIE") ? std::atof(std::getenv("EXP_TIE")) : 0.0; return v; }
#define EXP_TIE (exp_tie())   // the part plan's tie: the least frame within this share of the least time
inline bool exp_slack() noexcept { static const bool v = !std::getenv("EXP_SLACK") || exp_force("EXP_SLACK"); return v; }
#define EXP_SLACK (exp_slack())   // EXP_SLACK=0: a split's parts planned by time alone (no sibling's slack)
inline bool exp_tasks() noexcept { static const bool v = !std::getenv("EXP_TASKS") || exp_force("EXP_TASKS"); return v; }
#define EXP_TASKS (exp_tasks())   // EXP_TASKS=0: e^n before the chunks, the rest's series after them, on all ranks
#else
#define EXP_SEQ_BELOW false
#define EXP_RUNPLAN false
#define EXP_RUNFIRST true
#define EXP_TIE 0.0
#define EXP_SLACK true
#define EXP_TASKS true
#define EXP_TREE_FORCE 0
#define EXP_PART_FORCE 0
#define EXP_LOADED true
#define EXP_TREE_LW 1u
#endif
#ifdef EXP_PLAN_COUNT
struct plan_count {   // (measurement builds: the planner's work)
    uint64_t slot_miss, slot_ns, states, dps, chunk_ns_calls;
};
inline plan_count pcount{};
#endif
#ifdef EXP_FORK_TRACE
struct fork_acc {   // (measurement builds: the ranks' idle time at forks' joins, measured and predicted, rank-ns)
    std::atomic<uint64_t> tree_n{0}, tree_in{0}, tree_idle{0}, tree_pidle{0}, part_n{0}, part_in{0}, part_idle{0}, part_pidle{0};
};
inline fork_acc facc{};
inline double fork_now() noexcept {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool fork_lines() noexcept { static const bool v = std::getenv("EXP_FORK_LINES") != nullptr; return v; }
#endif
#ifdef EXP_CHUNK_TRACE
struct trace_acc {   // (per thread: products by half-octave of their total, measured and predicted ns; leaves)
    double meas[64], pred[64], leaf, sq[64];
    uint64_t cnt[64], leaves;
};
inline thread_local trace_acc tacc{};
#endif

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
inline int64_t team_stop(int64_t Ds, int64_t Wd, unsigned w, int shift) noexcept {
#ifdef EXP_FORK_TRACE
    if (std::getenv("EXP_STOP_ALL")) return std::min(Wd, Ds << shift);   // (measurement: a team's chunks on one rank too)
#endif
    return w >= 2 ? std::min(Wd, Ds << shift) : Ds;
}
inline int64_t team_stop(int64_t Ds, int64_t Wd, const exec &e, int shift) noexcept {
    return team_stop(Ds, Wd, e.team.t ? e.team.width : 1u, shift);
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
    bool arena_tail = false;   // the arena, then the ring's NW_TAIL work buffers, are the frame's last takes (a part's
                               // fork_child): chunk_tq's forking top node returns them past the table
    unsigned busy = 1;         // the call's team width: the ranks at work while a forked part runs (its choices' costs)
    const void *slots = nullptr;   // a run's slot memo (fexp_parts' slot_memo, read only while its parts run)
    int tie_k = -1;                // the plan's chunks' room step (tied_plan; -1: the run scans as its quote did)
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
    if (is_leaf(B, b - a)) {
#ifdef EXP_CHUNK_TRACE
        const auto l0 = std::chrono::steady_clock::now();
        R::leaf(B, T, Q, a, b, troom, qroom);
        tacc.leaf += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - l0).count(), ++tacc.leaves;
        return;
#else
        return R::leaf(B, T, Q, a, b, troom, qroom);
#endif
    }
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
    if (is_leaf(B, b - a)) {
#ifdef EXP_CHUNK_TRACE
        const auto l0 = std::chrono::steady_clock::now();
        R::leaf(B, T, Q, a, b, troom, qroom);
        tacc.leaf += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - l0).count(), ++tacc.leaves;
        return;
#else
        return R::leaf(B, T, Q, a, b, troom, qroom);
#endif
    }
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
struct task_args;
struct cspec {
    limb w;           // a word chunk's limb (u.p = &w)
    val u;
    int64_t sb;
    uint64_t N;
    int64_t tx;
    double wt;        // its cost for the parts (chunk_cost)
    bool swap;        // its factor's inverse: the real ring's numerator on the dn side (log's chunks of either sign), its
                      // denominator on the up side; the rotation's exp(-i u 2^-sb) (the angle decreases)
    int id = 0;       // its index before chunk_split moved it (the planner's memos)
    const task_args *ta = nullptr;   // a task of the run's (docs/design/fp-team-tree.md 3f), not a chunk: N 1
};
constexpr int CHUNK_SPECS = 48;
// exp's tasks besides the chunks (docs/design/fp-team-tree.md 3f), filled by plan/fexp.cpp: e^n (kind 1: e's series by
// the chunks' tree, its division, the squarings) and the rest's series (kind 2: exp_sinh on f, the burst's limbs zero);
// each a factor of up, in the parts' plan with the chunks (its times and frame by width, task_time / pctx::task_need)
struct task_args {
    int kind;
    limb n;              // e^n's n
    int64_t Wd;
    int sN, sm;          // the series' terms and blocks
    int64_t sR;          // its argument's leading zero bits
    const limb *f;       // the series' argument (Wd limbs)
    bufs run;            // the run's buffers (the series': s, sh, q, root, ws, y)
    status (*series)(ctx &, const limb *, int64_t, limb *) noexcept;
};

#ifndef EXP_CHUNKS_PAR_MIN
#define EXP_CHUNKS_PAR_MIN 1   // the working limbs from which a team's chunks run in parts (measured: section 25)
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
    unsigned lwid;   // (1: no leaf width since 2026-11-08's choices)
    uint64_t slotb[2][team_max_width + 1] = {};
    // loaded: a forked part's (the other ranks busy: mul_rule::loaded, docs/design/bsplit.md 3.10)
    uint64_t slot_at(unsigned w, bool loaded) noexcept {
        if (!slotb[loaded][w]) {
            const mul_rule rl{&tu, w, false, loaded};
            slotb[loaded][w] = slot_bytes(slot_of(size_t(g.cap), size_t(g.cap), rl)) + 1;
        }
        return slotb[loaded][w] - 1;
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
    uint64_t leaf(unsigned w) noexcept { return bufs_leaf() + slot_at(w, EXP_LOADED); }
};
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
// ---- one chunk on w >= 2 ranks: its binary splitting's nodes fork by the tree's choices below, each child on its own
// buffers and arena (the power table shared, read only), the merges on the node's ranks. A merge needs only its left
// part's length a power of two (pw), so a forked node [a, b) splits at a + 2^j for the j (2^j < b - a, at most 6 below
// bs's, at least JMIN) and the ranks w0 for it that balance the terms per rank best: bs's split alone leaves up to all
// but one of a node's terms on one side (N = 2^17 + 3420 for the top limb's chunk at 32768 limbs). The bounds of section
// 12 hold for any such tree (e_T(n) <= 5 n rho by the same induction; a child's stack within its arena) ----
// ---- the tree's choices on a team (docs/design/fp-team-tree.md; owner 2026-11-08: by each node's size, split the team
// or only run the products in parallel): a node on w >= 2 leaf_w ranks either forks (its parts at once on w0 and w - w0
// ranks, each on its subtree's sizes) or runs its subtree on all its ranks (bs, the products on the team), whichever the
// predicted times (plan::mul_cost_ns, the series engine's estimate) favour; choices only: the values are within section
// 25's bounds either way ----
// a fork's own cost and the least serial estimate worth one: the series engine's (bsplit.md, 2026-11-02, W8)
constexpr double EXP_FORK_NS = 20000, EXP_FORK_MIN_NS = 50000;
// a chunk's tree: its terms, shift, u's limbs (0: e's unit series), the cap, T's extra limbs
struct tshape {
    uint64_t N;
    int64_t sb, L, cap, extra;
    int64_t ub;   // u's bits (a word chunk's piece: its width, 16 or 32 of the limb's 64)
    int64_t tr(uint64_t n) const noexcept { return std::min(cap + 2, qb(n, N) + limbs_of_bits(sb * int64_t(n)) + extra); }
    int64_t qr(uint64_t n) const noexcept { return std::min(cap + 2, qb(n, N) + 1); }
    int64_t pw(uint64_t m) const noexcept { return L ? std::min(cap + 1, limbs_of_bits(int64_t(m) * ub) + 1) : 0; }   // u^m
    int64_t ul() const noexcept { return L ? L : 1; }
    bool leaf(uint64_t n) const noexcept {   // (is_leaf on lean's leaf room)
        return ul() <= LEAF_L && n <= leaf_len(ul()) && int64_t(n) * (limbs_of_bits(sb) + ul() + 1) + 16 <= LEAF_ROOM - 16;
    }
};
inline int64_t bits_of(const val &u) noexcept {   // (no limbs read: a bound family's u, every bit one)
    return u.p && u.n ? 64 * (u.n - 1) + bitw(u.p[u.n - 1]) : 64 * u.n;
}
template <class R>
tshape shape_of(const bctx &B) noexcept {
    return tshape{B.N, B.sb, B.unit ? 0 : B.u.n, B.c->g.cap, R::tl_extra(B), B.unit ? 0 : bits_of(B.u)};
}
// a square's predicted time over a product's of the same operands (squares are 0.69-0.72 of products at 2048-65536 limbs,
// 2026-11-05: mulx; the power tables' squares at 1.83M limbs on one rank 0.66, bench/runs/2026-11-08_teamtree)
constexpr double SQR_COST = 0.7;
#ifdef EXP_PLAN_TRACE
inline double exp_load_k() noexcept {
    static const double v = std::getenv("EXP_LOADK") ? std::atof(std::getenv("EXP_LOADK")) : 0.5;
    return v;
}
#define EXP_LOAD_K (exp_load_k())   // (measurement builds: the load factors' exponent)
#else
// the load factors' exponent: measured with every group running the same product at once, they overstate a part's mix
// (its ranks at different sizes and passes); the parts' times at 182000 and 1830000 limbs on 8 and 16 ranks fit the
// square root (bench/runs/2026-11-08_teamtree)
#define EXP_LOAD_K 0.5
#endif
// a product's predicted time in a part: alone, times the measured load factor while `busy` ranks work (0: alone)
inline double part_mul_ns(const tuning &tu, int64_t an, int64_t bn, unsigned w, unsigned busy) noexcept {
    const double a = mul_cost_ns(tu, uint64_t(an), uint64_t(bn), w);
    if (busy <= w || EXP_LOAD_K == 0) return a;
    const double f = team_load_factor(uint64_t(an + bn), team_width_for(uint64_t(an + bn), w), busy);
    return a * (EXP_LOAD_K == 0.5 ? std::sqrt(f) : std::pow(f, EXP_LOAD_K));
}
inline double part_pass_ns(int64_t n, unsigned busy) noexcept {   // a pass over n limbs on one rank
    const double f = busy > 1 ? team_load_factor(uint64_t(n), 1, busy) : 1.0;
    return 0.5 * double(n) * (EXP_LOAD_K == 0.5 ? std::sqrt(f) : std::pow(f, EXP_LOAD_K));
}
// predicted times of a chunk's subtrees (ns): a serial subtree by its levels (the left parts powers of two, memoized by
// width), a merge's NT + NT + 1 products at the children's rooms and its passes, a leaf's Horner steps as products
// the power-of-two subtrees' predicted times of a plan's chunks, shared by their trees at every width (by chunk id, width
// class, loaded)
struct p2pool {
    struct entry {
        int id;
        uint32_t key;
        float p[DEPTH];
    } e[96];
    unsigned n = 0;
    float *find(int id, uint32_t key) noexcept {
        for (unsigned k = 0; k < n; ++k)
            if (e[k].id == id && e[k].key == key) return e[k].p;
        return nullptr;
    }
    float *add(int id, uint32_t key) noexcept {
        if (n == sizeof(e) / sizeof(e[0])) return nullptr;
        e[n].id = id, e[n].key = key;
        return e[n++].p;
    }
};
template <class R>
struct tcost {
    const tuning *tu;
    tshape s;
    struct memo {
        unsigned w;
        bool loaded;
        float p2[DEPTH];
    } m[8];
    unsigned nm = 0;
    unsigned busy = 1;   // the call's team width
    p2pool *pool = nullptr;   // (shared by the chunk's trees: its id)
    int id = -1;
    // (loaded: a forked part's, the call's other ranks busy: the products' and passes' measured load factors)
    double mul(int64_t an, int64_t bn, unsigned w, bool ld) const noexcept {
        return part_mul_ns(*tu, an, bn, w, ld ? busy : 0);
    }
    double pass(int64_t n, bool ld) const noexcept {
        return part_pass_ns(n, ld ? busy : 0);
    }
    double leaf_ns(uint64_t n, bool ld) const noexcept {
        double ns = 0;
        const double per = (double(s.sb) + double(bitw(s.N))) / 64.0;
        for (uint64_t t = 1; t <= n; ++t) {
            const int64_t tl = 1 + int64_t(double(t) * per);
            ns += R::NT * (mul(tl, s.ul(), 1, ld) + pass(tl, ld)) + pass(qb(t, s.N), ld);
        }
        return ns;
    }
    double merge_ns(unsigned i, uint64_t nl, uint64_t nr, unsigned w, bool ld) const noexcept {
        double ns = R::NT * mul(s.tr(nl), s.qr(nr), w, ld) + mul(s.qr(nl), s.qr(nr), w, ld);
        if (s.L) ns += R::NT * mul(s.pw(uint64_t(1) << i), s.tr(nr), w, ld);
        return ns + pass(2 * R::NT * s.tr(nl + nr), ld);   // (the shift and the sum)
    }
    void fill(float *p, unsigned w, bool ld) const noexcept {   // p[i]: a subtree of 2^i terms, every i below DEPTH
        p[0] = 0;
        for (unsigned i = 1; i < DEPTH; ++i) {
            const uint64_t n = uint64_t(1) << i;
            p[i] = float(s.leaf(n) ? leaf_ns(n, ld) : merge_ns(i - 1, n / 2, n / 2, w, ld) + 2 * double(p[i - 1]));
            if (n >= 2 * s.N) {   // (no larger subtree in the chunk)
                for (unsigned k = i + 1; k < DEPTH; ++k) p[k] = p[i];
                break;
            }
        }
    }
    // (mul_cost_ns depends on the width through team_width_for alone up to 8 ranks: 2-3, 4-7, 8 cost alike)
    static unsigned wkey(unsigned w) noexcept { return w <= 1 ? 1 : w < 4 ? 2 : w < 8 ? 4 : w == 8 ? 8 : w; }
    double p2(unsigned i, unsigned w, bool ld) noexcept {   // a subtree of 2^i terms (memoized by width; a full memo
        w = wkey(w);                                         // recomputes)
        for (unsigned k = 0; k < nm; ++k)
            if (m[k].w == w && m[k].loaded == ld) return m[k].p2[i];
        if (pool) {
            const uint32_t key = w << 1 | unsigned(ld);
            if (const float *p = pool->find(id, key)) return p[i];
            if (float *p = pool->add(id, key)) {
                fill(p, w, ld);
                return p[i];
            }
        }
        if (nm == sizeof(m) / sizeof(m[0])) {
            float t[DEPTH];
            fill(t, w, ld);
            return t[i];
        }
        m[nm].w = w, m[nm].loaded = ld;
        fill(m[nm].p2, w, ld);
        return m[nm++].p2[i];
    }
    struct schain {   // (serial_ns along a remainder chain, direct mapped by (n, width class, loaded))
        uint64_t n;
        uint32_t w;
        float ns;
    } sc[64] = {};
    double serial_ns(uint64_t n, unsigned w, bool ld) noexcept {   // [a, a + n) on w ranks, the products on them
        if (n <= 1 || s.leaf(n)) return n > 1 ? leaf_ns(n, ld) : 0;
        const unsigned i = 63 - unsigned(__builtin_clzll(n - 1));
        const uint64_t mm = uint64_t(1) << i;
        if (mm == n - mm) return p2(i + 1, w, ld);   // (a power of two)
        const uint32_t key = wkey(w) << 1 | unsigned(ld);
        schain &e = sc[(n * 0x9E3779B97F4A7C15ull + key) >> 58];
        if (e.n == n && e.w == key) return e.ns;
        const double ns = merge_ns(i, mm, n - mm, w, ld) + p2(i, w, ld) + serial_ns(n - mm, w, ld);
        e = schain{n, key, float(ns)};
        return ns;
    }
};
// a tree's choices (owner 2026-11-08: "找到一个深度，在这个深度之下并行计算，在这个深度之上串行从后向前计算，之下并行计算的是每分出
//两半子树就把team分裂开"): above, a node on all the chunk's ranks, its right part then its left part (lean's order: the right
// one pending on the arena, the merge in T's rooms), each on all those ranks (seq); from some node down, each split splits
// the ranks (fork), down to parts that run their subtree on their ranks (serial). Decided by the predicted times at each
// node. A subtree's sizes and so its choice depend on its length alone: the plan holds states (n, ranks, loaded, above),
// the ones the root reaches; execution walks them with the offsets
enum class tkind : uint8_t { serial, fork, seq };
constexpr unsigned TREE_NODES = 192;
struct tnode {
    uint64_t n;
    uint64_t bytes;    // as a forked part: its frame (bs_fork_part's takes and its subtree's)
    uint64_t dyn;      // inside a frame that holds a serial subtree's buffers for its length: what its forks take
    float ns;          // its predicted time
    uint8_t w, w0, i;  // its ranks; a fork's: the left's ranks; fork, seq: the left's length 2^i
    tkind kind;
    bool ld, top;
    int16_t child[2];  // the left's and the right's states
    bool sized;        // bytes and dyn computed (tree_size: the states a plan uses)
};
struct tplan {
    tnode n[TREE_NODES];
    unsigned count = 0;
    int16_t at[256];   // (a hash of the states: -1 empty)
    tplan() noexcept {
        for (int16_t &x : at) x = -1;
    }
    static unsigned key(uint64_t n, unsigned w, bool ld, bool top) noexcept {
        return unsigned(((n * 0x9E3779B97F4A7C15ull) ^ (uint64_t(w) << 2 | unsigned(ld) << 1 | unsigned(top)) * 0xC2B2AE3D27D4EB4Full) >> 56);
    }
    int find(uint64_t n, unsigned w, bool ld, bool top) const noexcept {
        for (unsigned h = key(n, w, ld, top);; h = (h + 1) & 255) {
            const int k = at[h];
            if (k < 0) return -1;
            const tnode &x = this->n[k];
            if (x.n == n && x.w == w && x.ld == ld && x.top == top) return k;
        }
    }
    int add(const tnode &x) noexcept {   // (-1: full)
        if (count == TREE_NODES) return -1;
        unsigned h = key(x.n, x.w, x.ld, x.top);
        while (at[h] >= 0) h = (h + 1) & 255;
        at[h] = int16_t(count);
        n[count] = x;
        return int(count++);
    }
};
// a forked part's slot shape: its merges' product rooms rounded up to 1/2 octave (the slots' needs memoized by that
// shape and width class: slot_of envelopes many shapes, each NTT48's queries; an envelope, so no smaller for a larger
// shape)
inline int64_t slot_class(int64_t n) noexcept {
    if (n <= 64) return n;
    const int e = 63 - __builtin_clzll(uint64_t(n));   // 2^e <= n < 2^(e + 1): to 2^e (1.5) or 2^(e + 1)
    const int64_t lo = int64_t(1) << e, mid = lo + (lo >> 1);
    return n <= lo ? lo : n <= mid ? mid : 2 * lo;
}
// (the products of 2-3 ranks and of 4-7 run alike, team_width_for: their slots are the same, checked at 1024-4M limbs
// on the default tables, bench/runs/2026-11-08_teamtree; past 8 ranks they differ)
constexpr unsigned slot_width(unsigned w) noexcept { return w <= 1 ? 1 : w < 4 ? 2 : w < 8 ? 4 : w; }
struct slot_memo {   // (direct mapped: E entries of (shape class, width class) -> bytes; parent: read first, never
    uint64_t *key, *bytes;   //  written: a run's, shared across its ranks)
    unsigned E;
    const slot_memo *parent = nullptr;
    const uint64_t *find(uint64_t k, unsigned h) const noexcept { return key[h % E] == k ? &bytes[h % E] : nullptr; }
    uint64_t get(const tuning *tu, int64_t shape, unsigned w) noexcept {
        const unsigned width = slot_width(w);
        const uint64_t k = (uint64_t(shape) << 8 | width) + 1;
        const unsigned h = unsigned((k * 0x9E3779B97F4A7C15ull) >> 40);
        if (parent)
            if (const uint64_t *b = parent->find(k, h)) return *b;
        if (key[h % E] == k) return bytes[h % E];
        key[h % E] = k;
        uint64_t &out = bytes[h % E];
        const mul_rule rl{tu, width, false, EXP_LOADED};   // (a forked part's: loaded)
#ifdef EXP_PLAN_COUNT
        const auto t0 = std::chrono::steady_clock::now();
        out = slot_bytes(slot_of(size_t(shape), size_t(shape), rl));
        ++pcount.slot_miss, pcount.slot_ns += uint64_t(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count());
        return out;
#endif
        return out = slot_bytes(slot_of(size_t(shape), size_t(shape), rl));
    }
};
template <unsigned N>
struct slot_store : slot_memo {
    uint64_t k[N] = {}, b[N];
    slot_store() noexcept : slot_memo{k, b, N} {}
    slot_store(const slot_store &) = delete;
};
// a subtree's frames on its sizes: a node's rooms, the pending values of a serial subtree (right first for lean's real
// ring, left first for the rotation's), a forked part's takes
template <class R>
struct tframe {
    tshape s;
    const tuning *tu;
    slot_memo *sm;
    int64_t room(uint64_t n) const noexcept { return R::NT * s.tr(n) + s.qr(n); }
    mutable int64_t sp[DEPTH] = {};   // (stack_p2's values, filled at the first call: sp[0] < 0 once filled)
    int64_t stack_p2(unsigned i) const noexcept {   // 2^i terms (either order: halves of 2^(i - 1))
        if (sp[0] >= 0) {
            for (unsigned k = 0; k < DEPTH; ++k) {
                int64_t st = 0;
                for (unsigned j = k; j > 0 && !s.leaf(uint64_t(1) << j); --j) st += room(uint64_t(1) << (j - 1));
                sp[k] = k ? st : 0;
            }
            sp[0] = -1;
        }
        return i ? sp[i] : 0;
    }
    int64_t stack(uint64_t n) const noexcept {   // the most pending at once in a serial subtree of n terms
        int64_t st = 0, best = 0;
        while (n > 1 && !s.leaf(n)) {
            const unsigned i = 63 - unsigned(__builtin_clzll(n - 1));
            const uint64_t mm = uint64_t(1) << i, nr = n - mm;
            if (R::LEAN_MERGE) {   // (right first: the right part pending over either part's own)
                st += room(nr);
                best = std::max(best, st + stack_p2(i));
                n = nr;
            } else {               // (left first: the left part pending over the right part's own)
                st += room(mm);
                best = std::max(best, st + stack_p2(i));   // (the left part's own runs first, nothing pending yet:
                n = nr;                                     //  bounded the same)
            }
        }
        return std::max(best, st);
    }
    int64_t trm(uint64_t n) const noexcept { return std::min(s.cap + 2, s.tr(n) + 2); }   // a merge's product rooms
    int64_t wbuf(uint64_t n) const noexcept {   // a serial subtree's work buffers
        return R::LEAN_MERGE ? LEAF_ROOM : std::min(s.cap + 80, s.tr(n) + s.ul() + 80);
    }
    int64_t sshape(uint64_t n) const noexcept { return slot_class(trm(n)); }
    uint64_t slot(uint64_t n, unsigned w) const noexcept { return sm->get(tu, sshape(n), w); }
    uint64_t prod(uint64_t n) const noexcept { return take_bytes(uint64_t(2 * trm(n) + 2) * 8); }
    uint64_t serial(uint64_t n, unsigned w) const noexcept {   // bs_fork_part's takes for a serial part, its products
        return prod(n) + R::NW * take_bytes(uint64_t(wbuf(n)) * 8) + take_bytes(uint64_t(stack(n)) * 8) + slot(n, w);
    }
    uint64_t outs(uint64_t nl, uint64_t nr) const noexcept {   // a fork's children's outputs (bs_team)
        const uint64_t t = take_bytes(uint64_t(trm(nl + nr)) * 8);
        return 2 * R::NT * t + take_bytes(uint64_t(s.qr(nl)) * 8) + take_bytes(uint64_t(s.qr(nr)) * 8);
    }
};
// the split of [a, b) on w ranks (w >= 2 lw): the left part 2^i terms (i at most 6 below bs's, at least JMIN) on w0 ranks
// (a multiple of lw) that balance the terms per rank best (section 25); a power of two of ranks in halves (owner
// 2026-11-08: each split splits the team in two; the widths 16, 8, 4, 2, 1 alone)
template <class R>
void tree_split(uint64_t a, uint64_t b, unsigned w, unsigned lw, unsigned &i, unsigned &w0) noexcept {
    const unsigned i0 = 63 - unsigned(__builtin_clzll(b - a - 1)), u = w / lw;
    const bool halves = lw == 1 && (w & (w - 1)) == 0;
    i = i0, w0 = halves ? w / 2 : lw;
    double best = 0;
    for (unsigned j = i0 + 1; j-- > unsigned(R::JMIN) && j + 6 >= i0;) {
        const double sh = std::ldexp(1.0, int(j)) / double(b - a);
        const unsigned v = halves ? w / 2 : std::clamp(unsigned(std::lround(double(u) * sh)), 1u, u - 1) * lw;
        const double mm = std::max(sh / double(v), (1 - sh) / double(w - v));
        if (j == i0 || mm < best * (1 - 1e-9)) best = mm, i = j, w0 = v;
    }
}
// a state's frames (bytes as a forked part, dyn inside a frame with its serial buffers), its children's first
template <class R>
void tree_size(tplan &P, const tframe<R> &F, int idx) noexcept {
    tnode &N = P.n[idx];
    if (N.sized) return;
    const uint64_t n = N.n;
    const unsigned w = N.w;
    if (N.kind == tkind::serial) {
        N.bytes = F.serial(n, w), N.dyn = 0;
    } else {
        tree_size<R>(P, F, N.child[0]), tree_size<R>(P, F, N.child[1]);
        const tnode &l = P.n[N.child[0]], &r = P.n[N.child[1]];
        if (N.kind == tkind::seq) {
            N.dyn = std::max(l.dyn, r.dyn), N.bytes = F.serial(n, w) + N.dyn;
        } else {
            const uint64_t parts = take_bytes(l.bytes) + take_bytes(r.bytes), outs = F.outs(l.n, r.n);
            N.dyn = outs + std::max(parts, F.slot(n, w)) + 64;
            N.bytes = outs + std::max(parts, F.prod(n) + F.slot(n, w));
        }
    }
    N.sized = true;
}
// the state of n terms on w ranks (ld: loaded; top: above the forks, where a node may run seq): the least predicted time
// and its choice into P (its index; -1: the plan is full, the caller takes another choice); room: what the forks of the
// nodes above may take (each such fork's frames while it runs; one plan, one room; UINT64_MAX: unchecked). The frames
// by tree_size on the states chosen
template <class R>
int tree_state(tcost<R> &C, const tframe<R> &F, uint64_t n, unsigned w, unsigned lw, bool may_fork, bool ld, bool top,
               tplan &P, uint64_t room = UINT64_MAX) noexcept {
    if (const int k = P.find(n, w, ld, top); k >= 0) return k;
    const double ser = C.serial_ns(n, w, ld);
#ifdef EXP_PLAN_COUNT
    ++pcount.states;
#endif
    const int idx = P.add(tnode{n, 0, 0, float(ser), uint8_t(w), 0, 0, tkind::serial, ld, top, {-1, -1}, false});
    if (idx < 0) return -1;
    if (!may_fork || w < 2 * lw || n < 2 || F.s.leaf(n) || (EXP_TREE_FORCE != 2 && ser < EXP_FORK_MIN_NS) ||
        EXP_TREE_FORCE == 1)
        return idx;
    double best = ser;
    // seq (above; the real ring's: lean's right-first merge in T's rooms): both parts on all w ranks
    if ((top || EXP_SEQ_BELOW) && R::LEAN_MERGE && EXP_TREE_FORCE != 2) {
        const unsigned i = 63 - unsigned(__builtin_clzll(n - 1));
        const uint64_t m = uint64_t(1) << i;
        const int l = tree_state<R>(C, F, m, w, lw, true, ld, top, P, room);
        const int r = tree_state<R>(C, F, n - m, w, lw, true, ld, top, P, room);
        if (l >= 0 && r >= 0 && (P.n[l].kind != tkind::serial || P.n[r].kind != tkind::serial)) {   // (else: serial's)
            const double t = C.merge_ns(i, m, n - m, w, ld) + P.n[l].ns + P.n[r].ns;
            if (t < best) {
                tnode &N = P.n[idx];
                best = t, N.ns = float(t), N.kind = tkind::seq, N.i = uint8_t(i), N.child[0] = int16_t(l), N.child[1] = int16_t(r);
            }
        }
    }
    // fork: the parts at once on w0 and w - w0 ranks (loaded), each splitting again or running its subtree
    {
        unsigned i, w0;
        tree_split<R>(0, n, w, lw, i, w0);
        const uint64_t m = uint64_t(1) << i;
        const int l = tree_state<R>(C, F, m, w0, lw, true, true, false, P);
        const int r = tree_state<R>(C, F, n - m, w - w0, lw, true, true, false, P);
        if (l >= 0 && r >= 0) {
            const double t = C.merge_ns(i, m, n - m, w, ld) + EXP_FORK_NS + std::max(double(P.n[l].ns), double(P.n[r].ns));
            bool fits = true;
            if ((t < best || EXP_TREE_FORCE == 2) && top && room != UINT64_MAX) {   // (its frames while it runs)
                tree_size<R>(P, F, l), tree_size<R>(P, F, r);
                const uint64_t parts = take_bytes(P.n[l].bytes) + take_bytes(P.n[r].bytes);
                fits = F.outs(m, n - m) + std::max(parts, F.slot(n, w)) + 64 <= room;
            }
            if ((t < best || EXP_TREE_FORCE == 2) && fits) {
                tnode &N = P.n[idx];
                N.ns = float(t), N.kind = tkind::fork, N.w0 = uint8_t(w0), N.i = uint8_t(i);
                N.child[0] = int16_t(l), N.child[1] = int16_t(r);
            }
        }
    }
    return idx;
}
// the plan of n terms on w ranks from its root (its states sized)
template <class R>
int tree_plan(tcost<R> &C, const tframe<R> &F, uint64_t n, unsigned w, unsigned lw, bool may_fork, bool ld, tplan &P,
              uint64_t room = UINT64_MAX) noexcept {
    const int root = tree_state<R>(C, F, n, w, lw, may_fork, ld, true, P, room);
    tree_size<R>(P, F, root);
    return root;
}
template <class R>
struct bs_fork {
    const bctx *B;
    const tplan *P;
    const tframe<R> *F;
    int idx[2];
    uint64_t a[2], b[2];
    typename R::T *T[2];
    val *Q[2];
    int64_t troom[2], qroom[2];
#ifdef EXP_FORK_TRACE
    double took[2] = {0, 0};
#endif
};
template <class R>
void bs_team(bctx &B, typename R::T &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom, const tplan &P,
             const tframe<R> &F, int idx) noexcept;
// a forked part (its state P.n[idx]): its slot on its subtree's sizes; one that does not fork at its top takes prod, the
// work buffers and its arena on those sizes (the real ring's in lean's order: right first, the merges in T's rooms; its
// seq nodes' pending parts on that arena too); one that forks holds only its children's outputs while they run (its
// merges' room after them)
template <class R>
void bs_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<bs_fork<R> *>(p);
    const tnode &N = j.P->n[j.idx[part]];
    const ctx &pc = *j.B->c;
    const unsigned w = pe.team.t ? pe.team.width : 1u;
    const uint64_t n = N.n;
    ctx c = pc;
    c.e = &pe;
    c.rule = mul_rule{pc.tu, w, false, EXP_LOADED};   // (the other ranks busy: the loaded rule, bsplit.md 3.10)
    c.S = slot_of(size_t(j.F->sshape(n)), size_t(j.F->sshape(n)), c.rule);
    // (the plan's: its width class's slot, computed here: the chunk's memo is the planner's, its forked parts run at
    //  once and must not write it)
    SBN4_CHECKED_INVARIANT(slot_bytes(c.S) <= slot_bytes(slot_of(size_t(j.F->sshape(n)), size_t(j.F->sshape(n)),
                                                                 mul_rule{pc.tu, slot_width(w), false, EXP_LOADED})),
                           "fp burst: a forked part's slot within its plan's");
    c.b = bufs{};
    c.arena_tail = false;
    c.chunk_bytes = 0;
    bctx B = *j.B;
    B.c = &c;
    for (int k = 0; k < 4; ++k) B.w[k] = nullptr;
    B.top = nullptr, B.end = nullptr;
    if (N.kind != tkind::fork) {
        if (R::LEAN_MERGE) c.serial = true, c.g.lean = true;
        c.b.prod = pe.stack.take<limb>(size_t(2 * j.F->trm(n) + 2));
        for (int k = 0; k < R::NW; ++k) B.w[k] = pe.stack.take<limb>(size_t(j.F->wbuf(n)));
        const int64_t st = j.F->stack(n);
        B.top = pe.stack.take<limb>(size_t(st)), B.end = B.top + st;
    }
#ifdef EXP_FORK_TRACE
    const double f0 = fork_now();
#endif
    bs_team<R>(B, *j.T[part], *j.Q[part], j.a[part], j.b[part], j.troom[part], j.qroom[part], *j.P, *j.F, j.idx[part]);
#ifdef EXP_FORK_TRACE
    j.took[part] = fork_now() - f0;
#endif
}
template <class R>
void bs_team(bctx &B, typename R::T &T, val &Q, uint64_t a, uint64_t b, int64_t troom, int64_t qroom, const tplan &P,
             const tframe<R> &F, int idx) noexcept {
    ctx &c = *B.c;
    const tnode &N = P.n[idx];
    SBN4_INVARIANT(N.n == b - a, "fp burst: a tree's state of its length");
    if (N.kind == tkind::serial) return bs<R>(B, T, Q, a, b, troom, qroom);
    const unsigned i = N.i;
    const uint64_t m = a + (uint64_t(1) << i), nl = m - a, nr = b - m;
    if (N.kind == tkind::seq) {
        if constexpr (R::LEAN_MERGE) {   // (bs_rf's order and rooms: the right part pending on the arena)
            const int64_t tr = F.s.tr(nr), qr = F.s.qr(nr);
            typename R::T TR = R::rooms(B.top, tr);
            val QR{B.top + R::NT * tr, 0, 0};
            B.top += R::NT * tr + qr;
            SBN4_CHECKED_INVARIANT(B.top <= B.end, "fp burst: the arena within its bound (a seq node)");
            bs_team<R>(B, TR, QR, m, b, tr, qr, P, F, N.child[1]);
            bs_team<R>(B, T, Q, a, m, troom, qroom, P, F, N.child[0]);   // T, Q: the left part
            R::merge_rf(B, T, TR, QR, i, nr, troom);
            vmul(c, Q, Q, QR);
            SBN4_CHECKED_INVARIANT(Q.n <= qroom, "fp burst: Q within its room");
            B.top -= R::NT * tr + qr;
            return;
        }
    }
    frame_scope scope(c.e->stack);
    const int64_t tm = F.trm(b - a), ql = F.s.qr(nl), qr = F.s.qr(nr);
    auto out = [&] { return c.e->stack.take<limb>(size_t(tm)); };
    typename R::T TL = R::rooms(out), TR = R::rooms(out);
    val QL{c.e->stack.take<limb>(size_t(ql)), 0, 0}, QR{c.e->stack.take<limb>(size_t(qr)), 0, 0};
    bs_fork<R> j{&B, &P, &F, {N.child[0], N.child[1]}, {a, m}, {m, b}, {&TL, &TR}, {&QL, &QR}, {tm, tm}, {ql, qr}};
#ifdef EXP_FORK_TRACE
    const double f0 = fork_now();
#endif
    exec_fork(*c.e, N.w0, size_t(P.n[N.child[0]].bytes), size_t(P.n[N.child[1]].bytes), bs_fork_part<R>, &j);
#ifdef EXP_FORK_TRACE
    {
        const double tot = fork_now() - f0, pl = P.n[N.child[0]].ns, pr = P.n[N.child[1]].ns, pm = std::max(pl, pr);
        const unsigned w = N.w, w0 = N.w0, w1 = w - w0;
        const double idle = (tot - j.took[0]) * w0 + (tot - j.took[1]) * w1, pidle = (pm - pl) * w0 + (pm - pr) * w1;
        ++facc.tree_n, facc.tree_in += uint64_t(tot * w), facc.tree_idle += uint64_t(std::max(idle, 0.0)),
            facc.tree_pidle += uint64_t(pidle);
        if (fork_lines())
            std::fprintf(stderr, "  tfork n %llu w %u (%u+%u) nl %llu nr %llu: took %.3f ms, parts %.3f / %.3f (pred %.3f / %.3f), idle %.1f%%\n",
                         (unsigned long long)N.n, w, w0, w1, (unsigned long long)nl, (unsigned long long)nr, tot / 1e6,
                         j.took[0] / 1e6, j.took[1] / 1e6, pl / 1e6, pr / 1e6, 100 * idle / (tot * w));
    }
#endif
    limb *const prod = c.b.prod;   // (a forked part's: its merges' product room now, where its children's frames were)
    if (!prod) c.b.prod = c.e->stack.take<limb>(size_t(2 * tm + 2));
    SBN4_INVARIANT(B.unit || B.pw[i].p, "fp burst: a forked node's power in the chunk's table");   // (no lean table here)
    R::merge(B, T, TL, TR, QR, TL, TR, i, nl, nr, troom);   // (the products in place)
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
#ifdef EXP_CHUNK_TRACE
    const auto c0 = std::chrono::steady_clock::now();
#endif
    bctx B{&c, u, sb, false, N, pw, powers(c, u, N, pw), c.b.ar + c.g.arena, tx, {ws[0], ws[1], ws[2], ws[3]}};
#ifdef EXP_CHUNK_TRACE
    const auto c1 = std::chrono::steady_clock::now();
    struct ctrace {   // (one line per chunk: the table's and the tree's predicted and measured ms)
        ctx &c;
        const bctx &B;
        std::chrono::steady_clock::time_point c0, c1;
        ~ctrace() {
            const auto c2 = std::chrono::steady_clock::now();
            const unsigned w = c.e->team.t ? c.e->team.width : 1u;
            tcost<R> C{c.tu, shape_of<R>(B), {}, 0, c.busy};
            double tab = 0;
            for (int np = 1; (uint64_t(1) << np) < B.N && C.s.L; ++np) {
                const int64_t l = C.s.pw(uint64_t(1) << (np - 1));
                tab += SQR_COST * part_mul_ns(*c.tu, l, l, w, c.rule.loaded ? c.busy : 0);
            }
            auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
            std::fprintf(stderr, "ct w %u ld %d serial %d N %llu sb %lld L %lld: table pred %.3f took %.3f, tree pred(serial) %.3f "
                         "took %.3f\n", w, int(c.rule.loaded), int(c.serial), (unsigned long long)B.N, (long long)B.sb,
                         (long long)C.s.L, tab / 1e6, ms(c1 - c0), C.serial_ns(B.N, w, c.rule.loaded) / 1e6, ms(c2 - c1));
            const uint64_t ll = leaf_len(C.s.ul());
            std::fprintf(stderr, "   leaves %llu took %.3f ms, pred %.3f ms;", (unsigned long long)tacc.leaves, tacc.leaf / 1e6,
                         double(tacc.leaves) * C.leaf_ns(ll, c.rule.loaded) / 1e6);
            for (int k = 0; k < 64; ++k)
                if (tacc.cnt[k])
                    std::fprintf(stderr, " [2^%.1f] %llu: %.2f/%.2f", k / 2.0, (unsigned long long)tacc.cnt[k], tacc.meas[k] / 1e6,
                                 tacc.pred[k] / 1e6);
            std::fprintf(stderr, "\n");
            tacc = trace_acc{};
        }
    } ctr{c, B, c0, c1};
#endif
    if constexpr (Team) {
        // the tree's choices (docs/design/fp-team-tree.md 3d): the least predicted time; what its forks take within the
        // frame's room (a forking top: with the arena past the table, which it returns; else unforked)
        const unsigned w = c.e->team.t ? c.e->team.width : 1u;
        tcost<R> C{c.tu, shape_of<R>(B), {}, 0, c.busy};
        slot_store<128> sm;
        sm.parent = static_cast<const slot_memo *>(c.slots);
        const tframe<R> F{C.s, c.tu, &sm};
        tplan P;
        const bool tail = c.arena_tail && c.g.table;   // (a forking top returns the arena past the table)
        const uint64_t held = tail ? c.e->stack.used() - size_t(reinterpret_cast<uint8_t *>(B.top) - c.e->stack.base()) : 0;
        const uint64_t room = c.e->stack.room(64);
        int root = tree_plan<R>(C, F, N, w, EXP_TREE_LW, !c.serial, c.rule.loaded, P, room);
        if (P.n[root].kind == tkind::fork ? P.n[root].dyn > room + held : P.n[root].dyn > room) {
#ifdef EXP_TREE_TRACE
            std::fprintf(stderr, "tree refused: need %llu room %llu held %llu\n", (unsigned long long)P.n[root].dyn,
                         (unsigned long long)room, (unsigned long long)held);
#endif
            P = tplan{};
            root = tree_plan<R>(C, F, N, w, EXP_TREE_LW, false, c.rule.loaded, P);
        }
        (void)F.stack_p2(1);   // (its lazy table filled before the forked parts read it at once)
        const tnode &top = P.n[root];
        if (top.kind == tkind::fork && tail) {   // (the top forks: the table alone stays; the forked children's frames from there)
            SBN4_INVARIANT(B.top <= c.b.ar + c.g.table, "fp burst: the power table within its bound");
            c.e->stack.rewind(frame::mark{size_t(reinterpret_cast<uint8_t *>(B.top) - c.e->stack.base())});
            B.end = B.top;
            for (int k = 0; k < R::NW_TAIL; ++k) B.w[k] = nullptr;   // (the tail: w[0 .. NW_TAIL))
        }
        c.arena_tail = false;
#ifdef EXP_TREE_TRACE
        const auto t0 = std::chrono::steady_clock::now();
#endif
        bs_team<R>(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2, P, F, root);
#ifdef EXP_TREE_TRACE
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        static const char *const tk[] = {"serial", "fork", "seq"};
        int nseq = 0, nfork = 0;
        for (unsigned k = 0; k < P.count; ++k) nseq += P.n[k].kind == tkind::seq, nfork += P.n[k].kind == tkind::fork;
        std::fprintf(stderr, "tree nt %d w %u N %llu sb %lld L %lld cap %lld: serial %.3f ms, best %.3f ms (%s; %u states, %d seq, "
                     "%d fork), took %.3f ms\n", R::NT, w, (unsigned long long)N, (long long)sb, (long long)C.s.L,
                     (long long)C.s.cap, C.serial_ns(N, w, c.rule.loaded) / 1e6, double(top.ns) / 1e6, tk[int(top.kind)],
                     P.count, nseq, nfork, ms);
#endif
    } else {
        bs<R>(B, T, Q, 0, N, c.g.cap + 2, c.g.cap + 2);
    }
    shift_up(Q, sb * int64_t(N));
    cut_to(Q, c.cut);   // (a shift by sb N bits may add a limb: within the slot's shape again)
}
// ---- the chunks' choices on a team (docs/design/fp-team-tree.md 3a): a part of w >= 2 ranks runs its chunks one after
// the other on all its ranks (each chunk's tree by tree_state), or its one chunk (the table alone kept while the tree
// forks), or splits into two parts (chunk_split) at once on w0 and w - w0 ranks; a part of one rank runs its chunks on
// lean's buffers. Decided once at the run's top by the predicted times, each part within its frame ----
enum class pkind : uint8_t { leaf, serial, one, split, tasks };
struct pnode {
    int lo, hi;        // its chunks cs[lo .. hi)
    unsigned w, w0;
    pkind kind;
    int child[2];
    uint64_t bytes;    // a forked part: its frame (fork_child's takes and its own); the top: past the run's buffers
    double ns;         // its predicted time
};
struct pplan {
    pnode n[TREE_NODES];
    unsigned count = 0;
};
// a task's predicted time on w ranks (choices only; docs/design/fp-team-tree.md 3f), each product with its copy (a
// pass on one rank): e^n = e's series by the chunks' tree (sm given: its forks; dyn what they take) + its division
// (TASK_DIV_M products at the cap) + the squarings and products of the power + its factor's product; the rest's series
// = series_rect's power and block products on their windows, its three products at Wd, the square root (TASK_SQRT_M
// products), the factor's product, and the blocks' scalar steps on one rank (TASK_TERM_NS per term and window limb).
// serial: e's series unforked
constexpr double TASK_DIV_M = 2.5, TASK_SQRT_M = 2.0, TASK_TERM_NS = 0.5;
// past 4 ranks the series' measured time over the model's: 1.03-1.30 on 8 ranks, 1.26-1.47 on 16 (its passes, copies
// and square root on one rank); e^n's on 16: 1.05-1.15 (20000-1830000 limbs, 2026-11-09, bench/runs/2026-11-08_balance)
constexpr double TASK_S_WIDE = 0.2, TASK_E_WIDE = 1.08;
// a square on w ranks: past 8 ranks squares gain later than products (16 / 8 ranks at totals 0.37-0.52M 0.99, 0.74M
// 0.82, 1.05M 0.63, from 1.48M 0.57; products 0.90, 0.86, 0.72, 0.58, 0.55: bench/runs/2026-11-08_balance sq)
inline double task_sqr_ns(const tuning &tu, int64_t n, unsigned w, unsigned bz) noexcept {
    double s = SQR_COST * part_mul_ns(tu, n, n, w, bz);
    if (w > 8) {
        const double x = std::clamp((std::log2(2.0 * double(n)) - 19.0) / 1.5, 0.0, 1.0);
        s = std::max(s, SQR_COST * part_mul_ns(tu, n, n, 8, bz) * (1.0 - 0.43 * x));
    }
    return s;
}
template <class R>
double task_time(const geo &g, const tuning &tu, const task_args &a, unsigned w, bool ld, unsigned busy, slot_memo *sm,
                 p2pool *pool, int id, double &serial, uint64_t &dyn) noexcept {
    const unsigned bz = ld ? busy : 0;
    auto mul = [&](int64_t n) { return part_mul_ns(tu, n, n, w, bz) + part_pass_ns(n, bz); };
    auto sqr = [&](int64_t n) { return task_sqr_ns(tu, n, w, bz) + part_pass_ns(n, bz); };
    dyn = 0;
    if (a.kind == 1) {
        const uint64_t N0 = terms_for(0, a.Wd);
        tcost<R> C{&tu, tshape{N0, 0, 0, g.cap, 3, 0}, {}, 0, busy};
        C.pool = pool, C.id = id;
        serial = C.serial_ns(N0, w, ld);
        double best = serial;
        if (w > 1 && sm) {
            const tframe<R> F{C.s, &tu, sm};
            tplan P;
            const int root = tree_plan<R>(C, F, N0, w, EXP_TREE_LW, true, ld, P);
            best = P.n[root].ns;
            if (P.n[root].kind != tkind::serial) dyn = P.n[root].dyn;
        }
        const int nsq = 63 - __builtin_clzll(a.n), nmul = __builtin_popcountll(a.n) - 1;
        const double rest = TASK_DIV_M * part_mul_ns(tu, g.cap, g.cap, w, bz) + nsq * sqr(g.cap) + (nmul + 1) * mul(g.cap);
        const double f = w > 8 ? TASK_E_WIDE : 1.0;
        serial = f * (serial + rest);
        return f * (best + rest);
    }
    const int64_t W = a.Wd;
    const int N = a.sN, m = a.sm;
    auto zl = [&](int64_t i) { const int64_t z = (i * a.sR) >> 6; return z < W - 1 ? z : W - 1; };
    double t = 0, sc = 0;
    for (int i = 2; i <= m; ++i) {   // (the powers)
        const int ia = i % 2 == 0 ? i / 2 : i - 1, ib = i - ia;
        const int64_t n1 = W - zl(ia) - zl(ib);
        if (n1 >= 1) t += ia == ib ? sqr(n1) : mul(n1);
    }
    const int nb = (N + 1 + m - 1) / m;
    for (int b = nb - 1; b >= 0; --b) {   // (the blocks: a product each but the first, the terms' scalar steps)
        const int64_t drop = (int64_t(b) * m * a.sR) / 64, Wb = W - drop > 1 ? W - drop : 1;
        if (b < nb - 1) t += mul(Wb - std::min(zl(m), Wb - 1));
        for (int i = 0; i < m; ++i) sc += double(Wb - std::min(zl(i), Wb - 1));
    }
    t += 2 * sqr(W) + mul(W) + TASK_SQRT_M * part_mul_ns(tu, W, W, w, bz) + mul(g.cap);
    const double f = busy > 1 && ld ? std::sqrt(team_load_factor(uint64_t(W), 1, busy)) : 1.0;
    serial = (t + TASK_TERM_NS * f * sc) * (w > 4 ? 1 + TASK_S_WIDE * (std::log2(double(w)) - 2) : 1.0);
    return serial;
}
// the chunks' predicted times by width (choices only): each chunk's table squares and tree (tree_state), memoized per
// chunk and width; what the trees' forks take
template <class R>
struct pctx {
    const geo &g;
    const tuning &tu;
    cspec *cs;
    part_quote<R> q;
    unsigned busy;   // the call's team width
    slot_memo *sm;
    p2pool pool;
    struct cres {   // chunk j on w ranks (unconstrained): the tree's best, what its forks take, the serial time
        int j;
        unsigned w;
        bool loaded, froot;   // froot: the tree forks at its top (a one-chunk part returns the arena past the table)
        double best, serial, table;
        uint64_t need, need_u;   // (need_u: a task's unforked: its division's or square root's frame)
    } cr[256];
    unsigned ncr = 0;
    uint64_t fq[2][team_max_width + 1] = {};   // (the frames of e's division and the rest's square root by width, + 1)
    double tie = EXP_TIE;   // (the top's tie; 0 for the rest of the tasks apart: weighed against the tasks in the parts)
    // a task's frame on w ranks past the part's buffers, its tree unforked: e^n's quotient room and the larger of its
    // division's frame and the slot (the room held through the squarings); the series' square root's or the slot
    uint64_t task_need(const task_args &a, unsigned w) noexcept {
        uint64_t &f = fq[a.kind == 1 ? 0 : 1][w];
        if (!f) {
            fp_plan d{};
            const status st = a.kind == 1 ? fp_div_query(g.cap + 1, g.cap, mul_limits{0, w}, d, tu)
                                          : fp_sqrt_query(g.Wd + 1, g.Wd + 1, mul_limits{0, w}, d, tu);
            f = (st.ok() ? d.frame_bytes : UINT64_MAX / 16) + 1;
        }
        const uint64_t slot = q.slot_at(w, EXP_LOADED), fr = std::max(f - 1, slot);
        return a.kind == 1 ? take_bytes(uint64_t(g.cap + 8) * 8) + fr : fr;
    }
    tshape shape(const cspec &x) const noexcept {
        bctx B{nullptr, x.u, x.sb, false, x.N, nullptr, nullptr, nullptr, x.tx, {}};
        const int64_t ub = x.u.n ? bits_of(x.u) : bitw(x.w);   // (a word chunk: its limb w)
        return tshape{x.N, x.sb, x.u.n ? x.u.n : 1, g.cap, R::tl_extra(B), ub};
    }
    double table_ns(int j, unsigned w, bool ld) noexcept {
        const tshape s = shape(cs[j]);
        double ns = 0;
        for (int np = 1; (uint64_t(1) << np) < s.N && s.L; ++np) {
            const int64_t l = s.pw(uint64_t(1) << (np - 1));
            ns += SQR_COST * part_mul_ns(tu, l, l, w, ld ? busy : 0);
        }
        return ns;
    }
    double fold_ns(unsigned w, bool ld) const noexcept {   // a factor into an acc: NO products at the cap
        return R::NO * part_mul_ns(tu, g.cap, g.cap, w, ld ? busy : 0);
    }
    // chunk j on w ranks: its time (table, tree); need: what its tree's forks take past the part's buffers, within
    // room_fork where the tree forks at its top (the arena past the table returned), room where not (else unforked: 0);
    // froot: the top forks. (j: a position in cs; the memos by its id: chunk_split moves the chunks)
    double chunk_ns(int j, unsigned w, bool ld, uint64_t room_fork, uint64_t room, uint64_t &need, bool &froot) noexcept {
        const cres *e = nullptr;
        const int id = cs[j].id;
        for (unsigned i = 0; i < ncr && !e; ++i)
            if (cr[i].j == id && cr[i].w == w && cr[i].loaded == ld) e = &cr[i];
        cres t{id, w, ld, false, 0, 0, 0, 0, 0};
#ifdef EXP_PLAN_COUNT
        ++pcount.chunk_ns_calls;
        if (!e) ++pcount.dps;
#endif
        if (!e && cs[j].ta) {   // (a task: unforked it still takes its frame)
            t.need_u = task_need(*cs[j].ta, w);
            uint64_t dyn = 0;
            t.best = task_time<R>(g, tu, *cs[j].ta, w, ld, busy, sm, &pool, id, t.serial, dyn);
            t.need = std::max(dyn, t.need_u);
            if (ncr < 256) cr[ncr++] = t;
            e = &t;
        } else if (!e) {
            tcost<R> C{&tu, shape(cs[j]), {}, 0, busy};
            C.pool = &pool, C.id = id;
            t.table = table_ns(j, w, ld);
            t.serial = C.serial_ns(C.s.N, w, ld);
            t.best = t.serial;
            if (w > 1) {
                const tframe<R> F{C.s, &tu, sm};
                tplan P;
                const int root = tree_plan<R>(C, F, C.s.N, w, EXP_TREE_LW, true, ld, P);
                const tnode &top = P.n[root];
                t.best = top.ns;
                if (top.kind != tkind::serial) t.need = top.dyn, t.froot = top.kind == tkind::fork;
            }
            if (ncr < 256) cr[ncr++] = t;
            e = &t;
        }
        const bool fits = e->need <= (e->froot ? room_fork : room);
        need = fits ? e->need : e->need_u, froot = fits && e->froot;
        return e->table + (fits ? e->best : e->serial);
    }
    double chunk_ns(int j, unsigned w, bool ld, uint64_t room, uint64_t &need) noexcept {
        bool froot = false;
        return chunk_ns(j, w, ld, room, room, need, froot);
    }
    double chunk_serial_ns(int j, unsigned w, bool ld) noexcept {   // its tree on its w ranks without forks
        uint64_t need = 0;
        chunk_ns(j, w, ld, 0, need);
        const int id = cs[j].id;
        for (unsigned i = 0; i < ncr; ++i)
            if (cr[i].j == id && cr[i].w == w && cr[i].loaded == ld) return cr[i].table + cr[i].serial;
        return chunk_ns(j, w, ld, 0, need);   // (the memo full: the same value recomputed)
    }
};
// the least predicted time of cs[lo .. hi) on w ranks within room, its choices into P (node *idx); top: the run's own
// buffers (bytes past them; a forked part's: its whole frame). Infinity: nothing fits.
// a power of two of ranks into halves (owner 2026-11-08: each split splits the team in two): cs[lo .. hi) into two
// groups of the least larger predicted time on w / 2 ranks (the largest first into the lighter), the first group first;
// returns its size
template <class R>
int chunk_halves(pctx<R> &X, int lo, int hi, unsigned w0) noexcept {
    const int n = hi - lo;
    int ord[CHUNK_SPECS];
    double t[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) {
        uint64_t need = 0;
        ord[i] = i, t[i] = X.chunk_ns(lo + i, w0, true, 0, need);
    }
    std::stable_sort(ord, ord + n, [&](int a, int b) { return t[a] > t[b]; });
    double load[2] = {0, 0};
    bool in0[CHUNK_SPECS];
    int n0 = 0;
    for (int k = 0; k < n; ++k) {
        const int s = load[0] <= load[1] ? 0 : 1;
        load[s] += t[ord[k]], in0[ord[k]] = s == 0, n0 += s == 0;
    }
    if (n0 == 0 || n0 == n) {   // (one chunk: a group of its own; then the rest)
        n0 = 1;
        for (int i = 0; i < n; ++i) in0[i] = i == ord[0];
    }
    cspec tmp[CHUNK_SPECS];
    bool word[CHUNK_SPECS];
    int a = 0, b = n0;
    for (int i = 0; i < n; ++i) {
        const int at = in0[i] ? a++ : b++;
        tmp[at] = X.cs[lo + i], word[at] = X.cs[lo + i].u.p == &X.cs[lo + i].w;
    }
    for (int i = 0; i < n; ++i) {
        X.cs[lo + i] = tmp[i];
        if (word[i]) X.cs[lo + i].u.p = &X.cs[lo + i].w;
    }
    return n0;
}
// a power of two of ranks into halves by the leaves' groups: cs[lo .. hi) packed into groups of power-of-two ranks
// within the least T (largest first: one that fits T on one rank into the fullest one-rank group it fits, else a new
// one; a larger one its own group of the fewest ranks), spare ranks to the slowest group while it gains; the groups
// into the halves (most ranks first, into the half with room and the least load per free rank). Returns the first
// half's size (the first half first), -1 where one half is empty
template <class R>
int chunk_flat(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room) noexcept {
    const int n = hi - lo;
    unsigned rs[6];
    int nr = 0;
    for (unsigned r = 1; r <= w / 2 && nr < 6; r *= 2) rs[nr++] = r;   // (a group within a half)
    double t[CHUNK_SPECS][6], fold[6];
    for (int k = 0; k < nr; ++k) fold[k] = X.fold_ns(rs[k], true);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < nr; ++k) {
            uint64_t need = 0;
            bool fr = false;
            t[i][k] = X.chunk_ns(lo + i, rs[k], true, room, room, need, fr);
        }
    int ord[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord, ord + n, [&](int a, int b) { return t[a][0] > t[b][0]; });
    struct grp { int k; double load; int m; int at[CHUNK_SPECS]; };
    grp g[CHUNK_SPECS];
    auto pack = [&](double T) -> int {   // (the groups within T, or -1)
        int ng = 0;
        unsigned used = 0;
        for (int q = 0; q < n; ++q) {
            const int i = ord[q];
            if (t[i][0] <= T) {
                int b = -1;
                for (int j = 0; j < ng; ++j)
                    if (g[j].k == 0 && g[j].load + t[i][0] + fold[0] <= T && (b < 0 || g[j].load > g[b].load)) b = j;
                if (b < 0) b = ng++, g[b].k = 0, g[b].load = 0, g[b].m = 0, ++used;
                g[b].load += t[i][0] + fold[0], g[b].at[g[b].m++] = i;
            } else {
                int k = 1;
                while (k < nr && t[i][k] + fold[k] > T) ++k;
                if (k == nr) return -1;
                g[ng].k = k, g[ng].load = t[i][k] + fold[k], g[ng].m = 1, g[ng].at[0] = i, ++ng, used += rs[k];
            }
            if (used > w) return -1;
        }
        return ng;
    };
    double lo_t = 0, hi_t = 0;
    for (int i = 0; i < n; ++i) hi_t += t[i][0] + fold[0];
    for (int it = 0; it < 48 && hi_t - lo_t > 1e-4 * hi_t; ++it) {
        const double mid = 0.5 * (lo_t + hi_t);
        (pack(mid) >= 0 ? hi_t : lo_t) = mid;
    }
    const int ng = pack(hi_t);
    if (ng < 2) return -1;
    unsigned used = 0;
    for (int j = 0; j < ng; ++j) used += rs[g[j].k];
    while (used < w) {   // (the slowest group doubles its ranks while that is faster and they are spare)
        int s = 0;
        for (int j = 1; j < ng; ++j)
            if (g[j].load > g[s].load) s = j;
        const int k = g[s].k + 1;
        if (k >= nr || used + rs[g[s].k] > w) break;
        double ld = 0;
        for (int q = 0; q < g[s].m; ++q) ld += t[g[s].at[q]][k] + fold[k];
        if (ld >= g[s].load) break;
        used += rs[g[s].k], g[s].k = k, g[s].load = ld;
    }
    int gi[CHUNK_SPECS];
    for (int j = 0; j < ng; ++j) gi[j] = j;
    std::stable_sort(gi, gi + ng, [&](int a, int b) { return g[a].k != g[b].k ? g[a].k > g[b].k : g[a].load > g[b].load; });
    const unsigned w0 = w / 2;
    unsigned hr[2] = {0, 0};
    double hl[2] = {0, 0};
    bool in0[CHUNK_SPECS];
    int n0 = 0;
    for (int q = 0; q < ng; ++q) {
        const grp &x = g[gi[q]];
        const unsigned r = rs[x.k];
        auto score = [&](int h) { return hr[h] + r <= w0 ? hl[h] / double(w0 - hr[h]) : 1e300; };
        const int h = score(0) <= score(1) ? 0 : 1;
        hr[h] += r, hl[h] += x.load;
        for (int m = 0; m < x.m; ++m) in0[x.at[m]] = h == 0;
        if (h == 0) n0 += x.m;
    }
    if (n0 == 0 || n0 == n) return -1;
    cspec tmp[CHUNK_SPECS];
    bool word[CHUNK_SPECS];
    int a = 0, b = n0;
    for (int i = 0; i < n; ++i) {
        const int at = in0[i] ? a++ : b++;
        tmp[at] = X.cs[lo + i], word[at] = X.cs[lo + i].u.p == &X.cs[lo + i].w;
    }
    for (int i = 0; i < n; ++i) {
        X.cs[lo + i] = tmp[i];
        if (word[i]) X.cs[lo + i].u.p = &X.cs[lo + i].w;
    }
    return n0;
}
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)
inline unsigned exp_how() noexcept { static const unsigned v = std::getenv("EXP_HOW") ? unsigned(std::atoi(std::getenv("EXP_HOW"))) : 3u; return v; }
#define EXP_HOW (exp_how())   // the part splits' groupings tried (bit 0 halves by times, 1 section 25's, 2 the leaves' groups)
#else
// (the leaves' groups off: W4 1-2 % faster, W8/W16 at 182K-1.83M limbs 0-3 % faster on 17-24 % more memory, the planner
// choosing by time alone; bench/runs/2026-11-08_balance)
#define EXP_HOW 3u
#endif
template <class R>
double part_plan_(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P, int &idx, double dl) noexcept;
// the tasks in the parts only where predicted at least 1.5 % ahead of the tasks apart (the model's errors there 2-5 %:
// 1.83M limbs W4 0.4 % ahead predicted, 1.7 % behind measured; W8 2.6 % ahead, 2.7 % measured; 2026-11-09)
constexpr double TASKS_MARGIN = 0.985;
template <class R>
double part_plan(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P, int &idx, double dl = 0) noexcept {
    const double t = part_plan_<R>(X, lo, hi, w, room, top, P, idx, dl);
    P.n[idx].ns = t;
    return t;
}
template <class R>
double part_plan_(pctx<R> &X, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P, int &idx, double dl) noexcept {
    constexpr double inf = 1e300;
    SBN4_INVARIANT(P.count < TREE_NODES, "fp burst: the parts within the plan");
    idx = int(P.count);
    P.n[P.count++] = pnode{lo, hi, w, 0, pkind::leaf, {-1, -1}, 0, 0};
    const int n = hi - lo;
    const uint64_t out = X.q.out(), slot = X.q.slot_at(w, !top && EXP_LOADED);
    if (w <= 1) {   // (lean's buffers, its chunks one after the other)
        double ns = 0;
        uint64_t need = 0, most = slot;   // (a task's frame past the buffers)
        for (int j = lo; j < hi; ++j) ns += X.chunk_ns(j, 1, true, 0, need) + X.fold_ns(1, true), most = std::max(most, need);
#ifdef EXP_PLAN_DEBUG
        for (int j = lo; j < hi; ++j)
            std::fprintf(stderr, "dbg leaf [%d,%d) j %d: chunk %.3f fold %.3f wt %.3f\n", lo, hi, j, X.chunk_ns(j, 1, true, 0, need) / 1e6,
                         X.fold_ns(1, true) / 1e6, X.cs[j].wt / 1e6);
#endif
        P.n[idx].bytes = top ? most : X.q.bufs_leaf() + most;
        return P.n[idx].bytes <= room ? ns : inf;
    }
    // the options (time, frame): the least frame among those done by the deadline dl (a sibling's slack: the larger of
    // the two parts' times past this part's merge; 0 none) or within the tie of the least time; a split's grouping
    // planned again once chosen, each part with its sibling's time (and this one's deadline past the merge) as its own
    // (docs/design/fp-team-tree.md 3g)
    const double tie = top ? X.tie : 0;
    struct cand {
        double ns;
        uint64_t b;
        pkind k;
        int how, child;
    } cd[8];
    int nc = 0;
    // serial (or one): its buffers, then each chunk's tree on all its ranks (its top's fork within the rest)
    {
        const bool one = n == 1 && !top && X.g.table && !X.cs[lo].ta;
        const uint64_t tail = X.q.arena() + R::NW_TAIL * X.q.lw(), own = top ? 0 : X.q.bufs();
        const uint64_t keep = one ? own - tail + take_bytes(uint64_t(X.g.table) * 8) : own;   // (one: the table alone)
        if (own + slot <= room) {
            double ns = 0;
            uint64_t most = 0;
            bool froot = false;   // (one: its tree forks at its top, the arena past the table returned)
            for (int j = lo; j < hi; ++j) {
                uint64_t need = 0;
                bool fr = false;
                ns += X.chunk_ns(j, w, !top, one && room > keep ? room - keep : room > own ? room - own : 0,
                                 room > own ? room - own : 0, need, fr) +
                      (n == 1 ? 0 : X.fold_ns(w, !top));
                most = std::max(most, need), froot = fr;
            }
            const uint64_t b = one && froot ? std::max(own + slot, keep + std::max(slot, most)) : own + std::max(slot, most);
            if (b <= room) cd[nc++] = cand{ns, b, one ? pkind::one : pkind::serial, -1, -1};
        }
        // leaf (the real ring's): its chunks one after the other, their trees unforked on all its ranks, on lean's
        // buffers (as a part of one rank: right first, the merges in place); no slower than serial where no tree
        // forks, and smaller
        if (R::LEAN_MERGE && !top) {
            double ns = 0;
            uint64_t most = slot;
            for (int j = lo; j < hi; ++j) {
                ns += X.chunk_serial_ns(j, w, true) + X.fold_ns(w, true);
                if (X.cs[j].ta) most = std::max(most, X.task_need(*X.cs[j].ta, w));
            }
            const uint64_t b = X.q.bufs_leaf() + most;
            if (b <= room) cd[nc++] = cand{ns, b, pkind::leaf, -1, -1};
        }
    }
    // tasks apart (the run's top; docs/design/fp-team-tree.md 3f): the rest's plan, then the tasks its list ends with one
    // after the other on all its ranks into the same acc (the order without tasks in the parts)
    double tasks_ns = inf;
    if (top) {
        int nt = 0;
        while (nt < n && X.cs[hi - 1 - nt].ta) ++nt;
        const uint64_t accs = R::NO * out;
        if (nt >= 1 && hi - nt > lo && accs < room) {
            double ns = 0;   // (each task's time has its factor's product)
            uint64_t most = slot;
            for (int j = hi - nt; j < hi; ++j) {
                uint64_t need = 0;
                bool fr = false;
                ns += X.chunk_ns(j, w, false, room - accs, room - accs, need, fr);
                most = std::max(most, need);
            }
            const unsigned mark = P.count;
            int ci = -1;
            const double tie0 = X.tie;
            X.tie = 0;
            const double tr = part_plan<R>(X, lo, hi - nt, w, room - accs, true, P, ci);
            X.tie = tie0;
            const uint64_t b = accs + std::max(tr < inf ? P.n[ci].bytes : room, most);
#ifdef EXP_PLAN_TRACE
            std::fprintf(stderr, "tasks apart [%d,%d) w %u: %.3f ms (tasks %.3f + rest %.3f), %.1f MB\n", lo, hi, w, (ns + tr) / 1e6,
                         ns / 1e6, tr / 1e6, double(b) / 1e6);
#endif
            if (tr < inf && b <= room) tasks_ns = ns + tr, cd[nc++] = cand{ns + tr, b, pkind::tasks, -1, ci};
            else P.count = mark;
        }
    }
    // split: two parts at once, their factors' merge on all its ranks
    const int pf = EXP_PART_FORCE;
    if (pf >= 2 && w > unsigned(pf - 1) && n >= 2) nc = 0;   // (forced: split while wider than the leaves)
    const unsigned mark = P.count;
    cspec save[CHUNK_SPECS];   // (each grouping from the same order; u.p of a word chunk: its position's w)
    for (int i = 0; i < n; ++i) save[i] = X.cs[lo + i];
    const uint64_t accs = (top ? R::NO * out : 0) + 2 * R::NO * out;
    const uint64_t merge = top ? slot : X.q.prod() + R::merge_bytes(X.q.lw(), out) + slot;
    const uint64_t rest = room > accs ? room - accs : 0;
    // a grouping (0: halves of a power of two of ranks by their predicted times; 1: chunk_split's, section 25; 2: the
    // leaves' groups), its parts planned (each within its share where both do not fit): the time, or inf
    double gt[3][2] = {};   // (each grouping's parts' times, as first planned: the final run's deadlines)
    auto group = [&](int how, int &i0, int &i1, unsigned &w0, uint64_t &b0, uint64_t &b1, double d0 = 0, double d1 = 0) -> double {
        for (int i = 0; i < n; ++i) X.cs[lo + i] = save[i];
        const int n0 = how == 0   ? (w0 = w / 2, chunk_halves<R>(X, lo, hi, w / 2))
                       : how == 1 ? chunk_split(X.cs + lo, n, w, w0)
                                  : (w0 = w / 2, chunk_flat<R>(X, lo, hi, w, rest));
        if (n0 < 0) return inf;
        double t0 = part_plan<R>(X, lo, lo + n0, w0, rest, false, P, i0, d0);
        double t1 = part_plan<R>(X, lo + n0, hi, w - w0, rest, false, P, i1, d1);
        b0 = t0 < inf ? take_bytes(P.n[i0].bytes) : rest, b1 = t1 < inf ? take_bytes(P.n[i1].bytes) : rest;
        if (b0 + b1 > rest) {   // (the rest shared by their wants, each part planned again within its share)
            P.count = mark;
            const uint64_t r0 = uint64_t(double(rest) * double(b0) / double(b0 + b1)) & ~uint64_t(63);
            t0 = part_plan<R>(X, lo, lo + n0, w0, r0, false, P, i0, d0);
            t1 = part_plan<R>(X, lo + n0, hi, w - w0, rest - r0, false, P, i1, d1);
            b0 = take_bytes(P.n[i0].bytes), b1 = take_bytes(P.n[i1].bytes);
        }
        gt[how][0] = t0, gt[how][1] = t1;
        return t0 < inf && t1 < inf && b0 + b1 <= rest ? std::max(t0, t1) : inf;
    };
    if (n >= 2 && pf != 1 && accs + merge <= room) {
        const bool p2 = (w & (w - 1)) == 0;
        for (int how = 0; how < 3; ++how) {
            if (!(EXP_HOW >> how & 1) || (how != 1 && !p2)) continue;
            int i0, i1;
            unsigned w0;
            uint64_t b0, b1;
            const double t = group(how, i0, i1, w0, b0, b1);
            P.count = mark;
            const double ns = t + X.fold_ns(w, !top) + EXP_FORK_NS;
#ifdef EXP_PLAN_TRACE
            if (top) std::fprintf(stderr, "split %d [%d,%d) w %u: %.3f ms, %.1f MB\n", how, lo, hi, w, ns / 1e6,
                                  double(accs + std::max(b0 + b1, merge)) / 1e6);
#endif
            // (the tasks in the parts only where TASKS_MARGIN ahead of them apart)
            if (t < inf && ns < TASKS_MARGIN * tasks_ns) cd[nc++] = cand{ns, accs + std::max(b0 + b1, merge), pkind::split, how, -1};
        }
    }
    for (int i = 0; i < n; ++i) X.cs[lo + i] = save[i];
    // (the tasks apart against the rest by time alone, a split TASKS_MARGIN ahead: the tie among the rest only)
    double tmin = inf, tother = inf;
    bool split_in = false;
    for (int i = 0; i < nc; ++i) {
        tmin = std::min(tmin, cd[i].ns);
        if (cd[i].k != pkind::tasks) tother = std::min(tother, cd[i].ns);
        split_in = split_in || cd[i].k == pkind::split;
    }
    const bool apart = tasks_ns < inf && !split_in && tasks_ns <= tother;
    if (!apart) tmin = tother;
    int s = -1;
    for (int i = 0; i < nc; ++i) {
        if ((cd[i].k == pkind::tasks) != apart) continue;
        if (cd[i].ns <= std::max((1 + tie) * tmin, dl) && (s < 0 || cd[i].b < cd[s].b || (cd[i].b == cd[s].b && cd[i].ns < cd[s].ns))) s = i;
    }
    if (s < 0) {
        P.count = mark;
        P.n[idx].kind = pkind::serial, P.n[idx].bytes = 0;
        return inf;
    }
    const cand &C = cd[s];
    if (C.k == pkind::split) {
        int i0, i1;
        unsigned w0;
        uint64_t b0, b1;
        const double over = X.fold_ns(w, !top) + EXP_FORK_NS, dn = dl > over ? dl - over : 0;
        const double t0 = gt[C.how][0], t1 = gt[C.how][1];
        const double t = EXP_SLACK ? group(C.how, i0, i1, w0, b0, b1, std::max(t1, dn), std::max(t0, dn))
                                   : group(C.how, i0, i1, w0, b0, b1);   // (again: its nodes and its order)
        pnode &N = P.n[idx];
        N.kind = pkind::split, N.w0 = w0, N.child[0] = i0, N.child[1] = i1;
        N.bytes = accs + std::max(b0 + b1, merge);
        return t < inf ? t + over : C.ns;
    }
    P.count = mark;   // (the tasks' rest plan, if chosen, lies below mark)
    P.n[idx].kind = C.k, P.n[idx].bytes = C.b;
    if (C.k == pkind::tasks) P.n[idx].child[0] = C.child;
    return C.ns;
}
template <class R>
void chunks_part(typename R::cx &rc, cspec *cs, const pplan &P, int idx, typename R::acc &o) noexcept;
template <class R>
struct chunk_fork {
    const typename R::cx *parent;
    cspec *cs;
    const pplan *P;
    int idx[2];
    typename R::acc *o[2];
#ifdef EXP_FORK_TRACE
    double took[2] = {0, 0};
#endif
};
template <class R>
void chunk_fork_part(void *p, unsigned part, const exec &pe) {
    auto &j = *static_cast<chunk_fork<R> *>(p);
#ifdef EXP_FORK_TRACE
    const double f0 = fork_now();
#endif
    typename R::cx rc = R::fork_child(*j.parent, pe, j.P->n[j.idx[part]].kind);
    chunks_part<R>(rc, j.cs, *j.P, j.idx[part], *j.o[part]);
#ifdef EXP_FORK_TRACE
    j.took[part] = fork_now() - f0;
#endif
}
// o (NO values of cap + 2 limbs) = the product of the node's chunks' factors on rc's ranks
template <class R>
void chunks_part(typename R::cx &rc, cspec *cs, const pplan &P, int idx, typename R::acc &o) noexcept {
    ctx &c = R::base(rc);
    const pnode &N = P.n[idx];
#ifdef EXP_PLAN_TRACE
    static const char *const kn[] = {"leaf", "serial", "one", "split", "tasks"};
    const auto t0 = std::chrono::steady_clock::now();
    struct done {
        const pnode &N;
        std::chrono::steady_clock::time_point t0;
        int idx;
        ~done() {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "part %d [%d,%d) w %u %s: pred %.3f ms took %.3f ms\n", idx, N.lo, N.hi, N.w, kn[int(N.kind)],
                         N.ns / 1e6, ms);
        }
    } dn{N, t0, idx};
#endif
    if (N.kind == pkind::one) {   // (a position the run's chunks do not reach: no factor)
        if (cs[N.lo].N) return R::team_one(rc, cs[N.lo], o);
        return R::identity(o);
    }
    if (N.kind == pkind::tasks) {   // (the rest's plan, then its last tasks on all its ranks into the same acc)
        chunks_part<R>(rc, cs, P, N.child[0], o);
        for (int i = P.n[N.child[0]].hi; i < N.hi; ++i)
            if (cs[i].N) R::fold(rc, cs[i], o, i);
        return;
    }
    if (N.kind != pkind::split) {   // (its chunks one after the other on its ranks: lean's on one, the trees on more)
        R::identity(o);
        for (int i = N.lo; i < N.hi; ++i) {
#ifdef EXP_PLAN_TRACE
            const auto f0 = std::chrono::steady_clock::now();
#endif
            if (cs[i].N) R::fold(rc, cs[i], o, i);
#ifdef EXP_PLAN_TRACE
            const double fm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
            std::fprintf(stderr, "  chunk %d (part %d w %u) N %llu sb %lld L %lld: w1 pred %.3f ms, fold took %.3f ms\n", i, idx,
                         N.w, (unsigned long long)cs[i].N, (long long)cs[i].sb, (long long)cs[i].u.n, cs[i].wt / 1e6, fm);
#endif
        }
        return;
    }
    frame_scope scope(c.e->stack);
    typename R::acc o0 = R::take_acc(c), o1 = R::take_acc(c);
    chunk_fork<R> j{&rc, cs, &P, {N.child[0], N.child[1]}, {&o0, &o1}};
#ifdef EXP_FORK_TRACE
    const double f0 = fork_now();
#endif
    exec_fork(*c.e, N.w0, size_t(P.n[N.child[0]].bytes), size_t(P.n[N.child[1]].bytes), chunk_fork_part<R>, &j);
#ifdef EXP_FORK_TRACE
    {
        const double tot = fork_now() - f0, pl = P.n[N.child[0]].ns, pr = P.n[N.child[1]].ns, pm = std::max(pl, pr);
        const unsigned w = N.w, w0 = N.w0, w1 = w - w0;
        const double idle = (tot - j.took[0]) * w0 + (tot - j.took[1]) * w1, pidle = (pm - pl) * w0 + (pm - pr) * w1;
        ++facc.part_n, facc.part_in += uint64_t(tot * w), facc.part_idle += uint64_t(std::max(idle, 0.0)),
            facc.part_pidle += uint64_t(pidle);
        if (fork_lines())
            std::fprintf(stderr, "  pfork [%d,%d) w %u (%u+%u) chunks %d+%d: took %.3f ms, parts %.3f / %.3f (pred %.3f / %.3f), idle %.1f%%\n",
                         N.lo, N.hi, w, w0, w1, P.n[N.child[0]].hi - P.n[N.child[0]].lo, P.n[N.child[1]].hi - P.n[N.child[1]].lo,
                         tot / 1e6, j.took[0] / 1e6, j.took[1] / 1e6, pl / 1e6, pr / 1e6, 100 * idle / (tot * w));
    }
#endif
    typename R::cx mc = rc;   // (a forked part's merge buffers now, where its children's frames were)
    R::merge_take(mc);
    R::combine(mc, o, o0, o1);
}
// the parts without predicted times (a burst too short to repay the planner): split by chunk_cost's weights
// (chunk_split, section 25) down to one rank (lean's leaves) or one chunk (its tree unforked unless the frame has room
// as it runs); a part whose split does not fit runs its chunks one after the other. -1: nothing fits
template <class R>
int cheap_part(part_quote<R> &q, cspec *cs, int lo, int hi, unsigned w, uint64_t room, bool top, pplan &P) noexcept {
    if (P.count == TREE_NODES) return -1;
    const int idx = int(P.count);
    P.n[P.count++] = pnode{lo, hi, w, 0, pkind::leaf, {-1, -1}, 0, 0};
    const int n = hi - lo;
    const uint64_t slot = q.slot_at(w, !top && EXP_LOADED), own = top ? 0 : q.bufs();
    if (w <= 1) {
        P.n[idx].bytes = top ? slot : q.bufs_leaf() + slot;
        return P.n[idx].bytes <= room ? idx : -1;
    }
    if (n >= 2) {
        unsigned w0 = 0;
        const int n0 = chunk_split(cs + lo, n, w, w0);
        const uint64_t out = q.out(), accs = (top ? R::NO * out : 0) + 2 * R::NO * out;
        const uint64_t merge = top ? slot : q.prod() + R::merge_bytes(q.lw(), out) + slot;
        if (accs + merge <= room) {
            const unsigned mark = P.count;
            const uint64_t rest = room - accs;
            const int i0 = cheap_part<R>(q, cs, lo, lo + n0, w0, rest, false, P);
            const int i1 = i0 < 0 ? -1 : cheap_part<R>(q, cs, lo + n0, hi, w - w0, rest - take_bytes(P.n[i0].bytes), false, P);
            if (i1 >= 0) {
                pnode &N = P.n[idx];
                N.kind = pkind::split, N.w0 = w0, N.child[0] = i0, N.child[1] = i1;
                N.bytes = accs + std::max(take_bytes(P.n[i0].bytes) + take_bytes(P.n[i1].bytes), merge);
                return idx;
            }
            P.count = mark;
        }
    }
    P.n[idx].kind = n == 1 && !top && q.g.table ? pkind::one : pkind::serial, P.n[idx].bytes = own + slot;
    if (n == 1 && !top) {   // (one chunk on w ranks: its tree's forks as chunk_tq plans them, where they fit)
        const cspec &x = cs[lo];
        bctx B{nullptr, x.u, x.sb, false, x.N, nullptr, nullptr, nullptr, x.tx, {}};
        const int64_t ub = x.u.n ? bits_of(x.u) : bitw(x.w);
        tcost<R> C{&q.tu, tshape{x.N, x.sb, x.u.n ? x.u.n : 1, q.g.cap, R::tl_extra(B), ub}, {}, 0, w};
        slot_store<128> sm;
        const tframe<R> F{C.s, &q.tu, &sm};
        tplan T;
        const tnode &root = T.n[tree_plan<R>(C, F, x.N, w, EXP_TREE_LW, true, true, T)];
        if (root.kind != tkind::serial) {
            const uint64_t tail = q.arena() + R::NW_TAIL * q.lw(), keep = own - tail + take_bytes(uint64_t(q.g.table) * 8);
            const uint64_t b = root.kind == tkind::fork && q.g.table ? std::max(own + slot, keep + std::max(slot, root.dyn))
                                                                    : own + std::max(slot, root.dyn);
            if (b <= room) P.n[idx].bytes = b;
        }
    }
    return P.n[idx].bytes <= room ? idx : -1;
}
// the planner's own time per tree plan (a chunk at a width; measured 3-16 us, 4200-182000 limbs, 2026-11-08), and the
// least multiple of it a burst repays: below it the parts by cheap_part
constexpr double EXP_PLAN_NS = 4000;
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)
inline double exp_plan_repay() noexcept { static const double v = std::getenv("EXP_REPAY") ? std::atof(std::getenv("EXP_REPAY")) : 100; return v; }
#define EXP_PLAN_REPAY (exp_plan_repay())   // EXP_REPAY=0: always planned, 1e9: always cheap
#else
constexpr double EXP_PLAN_REPAY = 100;
#endif
// the chunks' plan on w ranks within room (the top: the run's buffers): per-chunk memos on the caller's stack
template <class R>
double chunks_plan(const geo &g, const tuning &tu, cspec *cs, int n, unsigned w, uint64_t room, pplan &P,
                   slot_memo *slots = nullptr) noexcept {
    bool tasks = false;
    for (int i = 0; i < n; ++i) cs[i].id = i, tasks = tasks || cs[i].ta;
    if (!tasks) {   // (the burst's time by chunk_cost's units, products at the cap, against the planner's: cheap_part's
                    //  below; tasks have no such units: planned)
        double units = 0;
        for (int i = 0; i < n; ++i) units += chunk_cost(cs[i].N, cs[i].sb, g.cap);
        const double burst = units * mul_cost_ns(tu, uint64_t(g.cap), uint64_t(g.cap), 1) / double(w);
        const double plan = double(n) * (std::log2(double(w)) + 1) * EXP_PLAN_NS;
#ifdef EXP_PLAN_TRACE
        std::fprintf(stderr, "plan gate: burst %.3f ms (%.1f units), planner %.3f ms: %s\n", burst / 1e6, units, plan / 1e6,
                     burst < EXP_PLAN_REPAY * plan ? "cheap" : "planned");
#endif
        if (burst < EXP_PLAN_REPAY * plan && EXP_PART_FORCE == 0) {
            for (int i = 0; i < n; ++i) cs[i].wt = chunk_cost(cs[i].N, cs[i].sb, g.cap);
            part_quote<R> q{g, tu, 1};
            return cheap_part<R>(q, cs, 0, n, w, room, true, P) >= 0 ? 1 : 1e300;
        }
    }
    slot_store<1024> own;
    pctx<R> X{g, tu, cs, part_quote<R>{g, tu, 1}, w, slots ? slots : &own, {}, {}, 0};
    for (int i = 0; i < n; ++i) {   // (the groups' weights: each chunk's time on one rank)
        uint64_t need = 0;
#ifdef EXP_PLAN_TRACE
        if (exp_force("EXP_OLDWT")) continue;
#endif
        cs[i].wt = X.chunk_ns(i, 1, true, 0, need);
    }
#ifdef EXP_DUMP
    {   // (measurement builds: each chunk's predicted ms on r = 1 .. w ranks, loaded; the folds; for offline groupings)
        std::fprintf(stderr, "dump w %u cap %lld n %d fork_ns %.4f\n", w, (long long)g.cap, n, EXP_FORK_NS / 1e6);
        std::fprintf(stderr, "fold");
        for (unsigned r = 1; r <= w; ++r) std::fprintf(stderr, " %.4f", X.fold_ns(r, true) / 1e6);
        std::fprintf(stderr, "\n");
        for (int i = 0; i < n; ++i) {
            std::fprintf(stderr, "chunk %d N %llu sb %lld L %lld:", i, (unsigned long long)cs[i].N, (long long)cs[i].sb,
                         (long long)cs[i].u.n);
            for (unsigned r = 1; r <= w; ++r) {
                uint64_t need = 0;
                bool fr = false;
                std::fprintf(stderr, " %.4f", X.chunk_ns(i, r, true, UINT64_MAX / 4, UINT64_MAX / 4, need, fr) / 1e6);
            }
            std::fprintf(stderr, "\n");
        }
    }
#endif
    int root = 0;
    const double est = part_plan<R>(X, 0, n, w, room, true, P, root);
#ifdef EXP_PLAN_TRACE
    static const char *const kn[] = {"leaf", "serial", "one", "split", "tasks"};
    std::fprintf(stderr, "plan: %d chunks w %u room %.1f MB: est %.3f ms, top bytes %.1f MB\n", n, w, double(room) / 1e6, est / 1e6,
                 double(P.n[0].bytes) / 1e6);
    for (unsigned i = 0; i < P.count && est < 1e300; ++i) {
        const pnode &N = P.n[i];
        std::fprintf(stderr, "  node %u [%d,%d) w %u %s bytes %.1f MB ns %.3f\n", i, N.lo, N.hi, N.w, kn[int(N.kind)],
                     double(N.bytes) / 1e6, N.ns / 1e6);
    }
#endif
    return est;
}
// the bound family's plan, the quote's and the run's alike (one pure rule; docs/design/fp-team-tree.md 3g): the least
// frame among its plans within shrinking rooms (0.85^k of the unbounded one's, k = 1 .. 14: the time is not monotone in
// the room) whose predicted time is within EXP_MEM_TIE of the unbounded plan's; only where the burst repays the scan
// (EXP_MEM_REPAY times the planner's estimate for the 15 plans). cs reordered as the chosen plan's (its ids: positions)
#if defined(EXP_PLAN_TRACE) || defined(EXP_SWITCHES)
inline double exp_mem_tie() noexcept { static const double v = std::getenv("EXP_MEM_TIE") ? std::atof(std::getenv("EXP_MEM_TIE")) : 0.03; return v; }
#define EXP_MEM_TIE (exp_mem_tie())   // EXP_MEM_TIE=0: the fastest plan's frame
#else
// (3 %: p(10^15) W8 -18 % memory at +1.5 % time, p(10^16) W4 -44 % at +2.1 %, W8 -18 % at +0.2 %; 5 % took 1.83M limbs
// W16 to +8 % against its predicted 5 %; bench/runs/2026-11-08_balance 10)
#define EXP_MEM_TIE 0.03
#endif
constexpr double EXP_MEM_REPAY = 100;
constexpr int TIE_STEPS[] = {1, 2, 3, 4, 6, 9, 13};   // (the rooms 0.85^k of the unbounded frame tried)
inline double tie_room(uint64_t B, int k) noexcept {
    double room = double(B);
    for (int i = 0; i < k; ++i) room *= 0.85;
    return room;
}
// kfix >= 0: the step the quote chose (its plan stores it: two plans here, not the scan); kout: the step chosen
template <class R>
double tied_plan(const geo &g, const tuning &tu, cspec *cs, int n, unsigned w, pplan &P, slot_memo *slots, int kfix = -1,
                 int *kout = nullptr) noexcept {
    cspec keep[CHUNK_SPECS];
    for (int i = 0; i < n; ++i) {
        keep[i] = cs[i];
        if (cs[i].u.p == &cs[i].w) keep[i].u.p = &keep[i].w;
    }
    auto restore = [&] {
        for (int i = 0; i < n; ++i) {
            cs[i] = keep[i];
            if (keep[i].u.p == &keep[i].w) cs[i].u.p = &cs[i].w;
        }
    };
    if (kout) *kout = 0;
    const double est = chunks_plan<R>(g, tu, cs, n, w, UINT64_MAX / 4, P, slots);
    const double plan_ns = double(n) * (std::log2(double(w)) + 1) * EXP_PLAN_NS;
    const int steps = int(sizeof(TIE_STEPS) / sizeof(TIE_STEPS[0]));
    if (est >= 1e300 || kfix == 0) return est;
    const uint64_t B = P.n[0].bytes;
    int at = kfix;
    if (at < 0) {   // (the scan: where the burst repays its plans)
        if (EXP_MEM_TIE <= 0 || est < EXP_MEM_REPAY * (steps + 1) * plan_ns) return est;
        uint64_t best = B;
        for (int i = 0; i < steps; ++i) {
            restore();
            pplan Q;
            const double e = chunks_plan<R>(g, tu, cs, n, w, uint64_t(tie_room(B, TIE_STEPS[i])), Q, slots);
            if (e <= (1 + EXP_MEM_TIE) * est && Q.n[0].bytes < best) best = Q.n[0].bytes, at = TIE_STEPS[i];
        }
        if (at < 0) {
            restore();
            P.count = 0;
            return chunks_plan<R>(g, tu, cs, n, w, UINT64_MAX / 4, P, slots);
        }
    }
    if (kout) *kout = at;
    restore();
    P.count = 0;
    return chunks_plan<R>(g, tu, cs, n, w, uint64_t(tie_room(B, at)), P, slots);
}
// o *= the chunks' factors: one after the other on one rank; on a team by the quote's plan: the bound family's bf (nbf
// chunks: the chunks_frame of the run's sizes, recomputed, so within the frame), the run's chunks in its positions (each
// no larger than the bound's at its position: fewer terms, its trees' forks checked against the room as they run); bf
// null: planned on the run's chunks within the frame's room
template <class R>
void run_chunks(typename R::cx &rc, cspec *cs, int n, typename R::acc &o, const cspec *bf = nullptr, int nbf = 0,
                bool *apart = nullptr) noexcept {
    ctx &c = R::base(rc);
    const unsigned w = c.e->team.t ? c.e->team.width : 1u;
    if (w <= 1 || c.serial || n < 1 || c.g.Wd < EXP_CHUNKS_PAR_MIN) {
        for (int i = 0; i < n; ++i) R::fold(rc, cs[i], o, i);
        return;
    }
    pplan P;
#ifdef EXP_PLAN_TRACE
    const auto p0 = std::chrono::steady_clock::now();
#endif
    cspec rp[CHUNK_SPECS];
    cspec *run = cs;
    double est = 1e300;
    const uint64_t room = c.e->stack.room(64);
    slot_store<1024> slots;   // (filled while planning; its parts' chunk trees read it)
    bool planned = false, tasks = false;
    for (int i = 0; i < n; ++i) tasks = tasks || cs[i].ta;
    if (bf && nbf >= n && tasks && EXP_RUNFIRST) {   // (the run's own chunks first, unbounded: their plan where it fits the frame,
        cspec keep[CHUNK_SPECS];            //  their times the run's own, not the bound family's larger chunks')
        for (int i = 0; i < n; ++i) {
            keep[i] = cs[i];
            if (cs[i].u.p == &cs[i].w) keep[i].u.p = &keep[i].w;
        }
        est = chunks_plan<R>(c.g, *c.tu, cs, n, w, UINT64_MAX / 4, P, &slots);
        // (a plan with its tasks apart, after the chunks on all ranks: the bound family's, the plan of the order without
        //  tasks in the parts; measured 2026-11-09: the run's own chunk plan at W4 2 % slower, bench/runs/2026-11-08_balance)
        planned = est < 1e300 && P.n[0].bytes <= room && P.n[0].kind != pkind::tasks;
        if (est < 1e300 && P.n[0].kind == pkind::tasks && apart) {   // (the caller runs the order without tasks)
            for (int i = 0; i < n; ++i) {
                cs[i] = keep[i];
                if (keep[i].u.p == &keep[i].w) cs[i].u.p = &cs[i].w;
            }
            *apart = true;
            return;
        }
        if (!planned) {   // (the run's order again: the bound family's plan maps its chunks by position)
            for (int i = 0; i < n; ++i) {
                cs[i] = keep[i];
                if (keep[i].u.p == &keep[i].w) cs[i].u.p = &cs[i].w;
            }
            est = 1e300, P.count = 0;
        }
    }
    if (!planned && bf && nbf >= n && !EXP_RUNPLAN) {
        cspec bc[CHUNK_SPECS];
        for (int i = 0; i < nbf; ++i) {
            bc[i] = bf[i];
            if (bf[i].u.p == &bf[i].w) bc[i].u.p = &bc[i].w;
        }
        est = tied_plan<R>(c.g, *c.tu, bc, nbf, w, P, &slots, c.tie_k);
        if (est < 1e300 && P.n[0].bytes <= room) {
            for (int i = 0; i < nbf; ++i) {
                const int id = bc[i].id;
                rp[i] = id < n ? cs[id] : cspec{};   // (N 0: a position the run's chunks do not reach)
            }
            run = rp;
        } else {   // (a smaller frame, a budget step: planned within it)
            est = 1e300, P.count = 0;
        }
    }
    if (run == cs && !planned) est = chunks_plan<R>(c.g, *c.tu, cs, n, w, room, P, &slots);
    const pnode &top = P.n[0];
#ifdef EXP_PLAN_TRACE
    std::fprintf(stderr, "run_chunks: %d chunks (bound %d) w %u Wd %lld: plan %.3f ms, est %.3f ms, %u parts, top %d%s\n", n,
                 nbf, w, (long long)c.g.Wd,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count(), est / 1e6, P.count,
                 int(top.kind), run == rp ? " (the bound's plan)" : planned ? " (the run's own, unbounded)" : "");
#endif
    c.slots = &slots;
#ifdef EXP_FORK_TRACE
    const double r0 = fork_now();
#endif
    if (est >= 1e300 || top.kind == pkind::serial || top.kind == pkind::leaf) {   // (on all ranks, into o)
        for (int i = 0; i < n; ++i)
            if (cs[i].N) R::fold(rc, cs[i], o, i);
    } else {
        frame_scope scope(c.e->stack);
        typename R::acc p = R::take_acc(c);
        chunks_part<R>(rc, run, P, 0, p);
        R::apply(rc, o, p);
    }
#ifdef EXP_FORK_TRACE
    {
        const double tot = (fork_now() - r0) * w;
        auto pc = [&](const std::atomic<uint64_t> &v) { return 100.0 * double(v.load()) / tot; };
        std::fprintf(stderr, "forks: burst %.3f ms x %u ranks; parts %llu forks: in %.1f%%, idle %.1f%% (pred %.1f%%); "
                     "trees %llu forks: in %.1f%%, idle %.1f%% (pred %.1f%%)\n", tot / w / 1e6, w,
                     (unsigned long long)facc.part_n.load(), pc(facc.part_in), pc(facc.part_idle), pc(facc.part_pidle),
                     (unsigned long long)facc.tree_n.load(), pc(facc.tree_in), pc(facc.tree_idle), pc(facc.tree_pidle));
        facc.tree_n = 0, facc.tree_in = 0, facc.tree_idle = 0, facc.tree_pidle = 0;
        facc.part_n = 0, facc.part_in = 0, facc.part_idle = 0, facc.part_pidle = 0;
    }
#endif
    c.slots = nullptr;
}
// ---- the real ring's calls (plan/fexp_parts.cpp) ----
// One chunk: exp(u 2^-sb) = num / den to N terms (den = Q 2^(sb N), num = den + T) multiplied into up and dn (cut)
void chunk(ctx &c, const val &u, int64_t sb, uint64_t N, val &up, val &dn, int64_t tx = 0) noexcept;
// up *= the chunks' numerators, dn *= their denominators (a swapped chunk the other way): one after the other on one
// rank, in parts on a team (by the bound family's plan to depth Dend: the quote's)
void run_chunks(ctx &c, cspec *cs, int n, val &up, val &dn, int64_t Dend, const task_args *const *ta = nullptr,
                const task_args *const *tb = nullptr, int nta = 0) noexcept;
// the bound family's chunks (the quotes', docs/design/fp-team-tree.md 2.2): the top limb all ones in the split's pieces
// (the first with nf folded, its T tx_fold extra limbs), then (D, L) = (1, 1), (2, 2), (4, 4), ... below Dend; their
// (N, sb, u's limbs) alone (a deeper chunk's u is not read)
int bound_specs(int64_t Wd, int64_t Dend, const int *sp, int nsp, limb nf, int64_t tx_fold, cspec *cs) noexcept;
// the chunks' frame on w ranks past the run's buffers: the bound family's plan within no limit (a run plans its own
// chunks within the frame it has: a smaller frame, fewer forks)
inline int add_tasks(cspec *cs, int n, const task_args *const *ta, int nta) noexcept {   // (each N 1: present)
    for (int t = 0; t < nta && n < CHUNK_SPECS; ++t) cs[n++] = cspec{0, val{}, 0, 1, 0, 0, false, 0, ta[t]};
    return n;
}
template <class R>
uint64_t chunks_frame(const geo &g, const tuning &tu, unsigned w, int64_t Dend, const int *sp, int nsp, limb nf,
                      int64_t tx_fold, const task_args *const *ta = nullptr, int nta = 0, int *tie_k = nullptr) noexcept {
    if (w <= 1 || g.Wd < EXP_CHUNKS_PAR_MIN) return 0;
    cspec cs[CHUNK_SPECS];
    const int n = add_tasks(cs, bound_specs(g.Wd, Dend, sp, nsp, nf, tx_fold, cs), ta, nta);
    pplan P;
    slot_store<1024> sm;   // (shared by the scan's plans)
    const double est = tied_plan<R>(g, tu, cs, n, w, P, &sm, -1, tie_k);
#ifdef EXP_ROOM_SCAN
    if (std::getenv("EXP_ROOM_SCAN") && est < 1e300) {   // (measurement: the plan's time within shrinking rooms)
        const uint64_t B = P.n[0].bytes;
        for (double f = 1.0; f > 0.05; f *= 0.85) {
            cspec c2[CHUNK_SPECS];
            const int n2 = add_tasks(c2, bound_specs(g.Wd, Dend, sp, nsp, nf, tx_fold, c2), ta, nta);
            pplan P2;
            const double e2 = chunks_plan<R>(g, tu, c2, n2, w, uint64_t(double(B) * f), P2);
            std::fprintf(stderr, "scan room %.3f: est %.3f ms (%.3f) bytes %.1f MB (%.3f) top kind %d\n", f, e2 / 1e6, e2 / est,
                         double(P2.n[0].bytes) / 1e6, double(P2.n[0].bytes) / double(B), int(P2.n[0].kind));
        }
    }
#endif
    return est < 1e300 ? P.n[0].bytes : 0;
}
// the real ring's (exp, log: the team split, NFOLD folded) to depth Dend
uint64_t chunks_frame(const geo &g, const tuning &tu, unsigned w, int64_t Dend, const task_args *const *ta = nullptr,
                      int nta = 0, int *tie_k = nullptr) noexcept;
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
status epow_value(ctx &c, int64_t Wd, limb n, val &R) noexcept;
// task_time on the real ring (its tree's forks where forks), for traces
double task_time_real(const geo &g, const tuning &tu, const task_args &a, unsigned w, bool ld, unsigned busy, bool forks) noexcept;   // R = e^n (in c.b.cs; cn, cd, ar, lx, lt, div used)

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
