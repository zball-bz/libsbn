// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts plan/fexp.cpp, plan/flog.cpp and plan/ftrig.cpp share (plan/fexp_parts.hpp includes them all), part 1 of 4:
// the measurement builds' switches, the run's numbers, sizes, buffers and context, the reduction by prime logs (greedy
// over the relation table, Babai over a basis), the values cut to the run's limbs and the readings' loop. The binary
// splitting and its chunks: plan/fexp_parts_bsplit.hpp; the tree's choices on a team: plan/fexp_parts_tree.hpp; the
// chunks' choices on a team: plan/fexp_parts_chunks.hpp; the real ring's calls: plan/fexp_parts.hpp; the bodies:
// plan/fexp_parts.cpp. Internal to the plan layer (namespace fparts).
#pragma once
#include "plan/fexp.hpp"
#include "core/fp/exp_parts.hpp"
#include "core/word.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "plan/slot.hpp"
#include "team/exec.hpp"
#include "common/algo.hpp"
#if defined(EXP_TREE_TRACE) || defined(EXP_PLAN_TRACE) || defined(EXP_PLAN_COUNT) || defined(EXP_FORK_TRACE) || defined(EXP_DUMP) || \
    defined(EXP_SWITCHES)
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
inline int64_t burst_stop(int64_t Wd) noexcept { return sbn4::algo::max<int64_t>(1, Wd >> 7); }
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
    if (std::getenv("EXP_STOP_ALL")) return sbn4::algo::min(Wd, Ds << shift);   // (measurement: a team's chunks on one rank too)
#endif
    return w >= 2 ? sbn4::algo::min(Wd, Ds << shift) : Ds;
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
// r (n limbs) = floor(a b / B^n) - {0, 1} for n-limb fractions a, b (never above floor; core::mulhigh for small n,
// leading-zero pruned top m + 1 limbs or full mulx above)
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
        const int64_t L = sbn4::algo::min(D, Wd - 2 - D);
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

}  // namespace fparts

}  // namespace sbn4::plan
