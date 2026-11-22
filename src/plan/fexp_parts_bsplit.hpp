// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts exp, log and trig share (plan/fexp_parts.hpp), part 2 of 4: the binary splitting of exp(u 2^-sb), one
// engine over a ring (bs, bs_rf), a run's chunks on its team (their specs, exp's tasks, the part tree's quotes) and
// the parts' allocation (part_groups, chunk_split). Before it: plan/fexp_parts_run.hpp; after it: the tree's choices
// (plan/fexp_parts_tree.hpp).
#pragma once
#include "common/algo.hpp"
#include "plan/fexp_parts_run.hpp"

namespace sbn4::plan {

namespace fparts {

// ---- the binary splitting of exp(u 2^-sb) (docs/proofs/fp-exp.md 12, 25; fp-trig.md 11, 24), one engine over a ring R:
// the real ring (exp, log: exp(u 2^-sb) - 1 = T / (Q 2^(sb N)), plan/fexp_parts.cpp) or the rotation ring (sin .. atan2:
// exp(i u 2^-sb) - 1 = (Tr + i Ti) / (Q 2^(sb N)), plan/ftrig_ring.inc). The ring gives the numerator's type and what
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
    const int64_t q = qb(nr, B.N), tr = sbn4::algo::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nr)) + R::tl_extra(B));
    const int64_t qr = sbn4::algo::min(c.g.cap + 2, q + 1);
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
    const int64_t q = qb(nl, B.N), tl = sbn4::algo::min(c.g.cap + 2, q + limbs_of_bits(B.sb * int64_t(nl)) + R::tl_extra(B));
    const int64_t ql = sbn4::algo::min(c.g.cap + 2, q + 1);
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

}  // namespace fparts

}  // namespace sbn4::plan
