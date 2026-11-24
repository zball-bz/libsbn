// SPDX-License-Identifier: LGPL-3.0-or-later
// The parts exp, log and trig share (plan/fexp_parts.hpp), part 3 of 4: one chunk on w >= 2 ranks, the tree's choices
// on a team (a node forks or runs its subtree with the products on the team, by predicted times: tcost, tplan,
// tframe, tree_state, the forked binary splitting). Before it: plan/fexp_parts_bsplit.hpp; after it: the chunks'
// choices (plan/fexp_parts_chunks.hpp).
#pragma once
#include "common/algo.hpp"
#include "plan/fexp_parts_bsplit.hpp"

namespace sbn4::plan {

namespace fparts {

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
    int64_t tr(uint64_t n) const noexcept { return sbn4::algo::min(cap + 2, qb(n, N) + limbs_of_bits(sb * int64_t(n)) + extra); }
    int64_t qr(uint64_t n) const noexcept { return sbn4::algo::min(cap + 2, qb(n, N) + 1); }
    int64_t pw(uint64_t m) const noexcept { return L ? sbn4::algo::min(cap + 1, limbs_of_bits(int64_t(m) * ub) + 1) : 0; }   // u^m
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
                best = sbn4::algo::max(best, st + stack_p2(i));
                n = nr;
            } else {               // (left first: the left part pending over the right part's own)
                st += room(mm);
                best = sbn4::algo::max(best, st + stack_p2(i));   // (the left part's own runs first, nothing pending yet:
                n = nr;                                     //  bounded the same)
            }
        }
        return sbn4::algo::max(best, st);
    }
    int64_t trm(uint64_t n) const noexcept { return sbn4::algo::min(s.cap + 2, s.tr(n) + 2); }   // a merge's product rooms
    int64_t wbuf(uint64_t n) const noexcept {   // a serial subtree's work buffers
        return R::LEAN_MERGE ? LEAF_ROOM : sbn4::algo::min(s.cap + 80, s.tr(n) + s.ul() + 80);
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
        const unsigned v = halves ? w / 2 : sbn4::algo::clamp(unsigned(std::lround(double(u) * sh)), 1u, u - 1) * lw;
        const double mm = sbn4::algo::max(sh / double(v), (1 - sh) / double(w - v));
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
            N.dyn = sbn4::algo::max(l.dyn, r.dyn), N.bytes = F.serial(n, w) + N.dyn;
        } else {
            const uint64_t parts = take_bytes(l.bytes) + take_bytes(r.bytes), outs = F.outs(l.n, r.n);
            N.dyn = outs + sbn4::algo::max(parts, F.slot(n, w)) + 64;
            N.bytes = outs + sbn4::algo::max(parts, F.prod(n) + F.slot(n, w));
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
            const double t = C.merge_ns(i, m, n - m, w, ld) + EXP_FORK_NS + sbn4::algo::max(double(P.n[l].ns), double(P.n[r].ns));
            bool fits = true;
            if ((t < best || EXP_TREE_FORCE == 2) && top && room != UINT64_MAX) {   // (its frames while it runs)
                tree_size<R>(P, F, l), tree_size<R>(P, F, r);
                const uint64_t parts = take_bytes(P.n[l].bytes) + take_bytes(P.n[r].bytes);
                fits = F.outs(m, n - m) + sbn4::algo::max(parts, F.slot(n, w)) + 64 <= room;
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
        const double tot = fork_now() - f0, pl = P.n[N.child[0]].ns, pr = P.n[N.child[1]].ns, pm = sbn4::algo::max(pl, pr);
        const unsigned w = N.w, w0 = N.w0, w1 = w - w0;
        const double idle = (tot - j.took[0]) * w0 + (tot - j.took[1]) * w1, pidle = (pm - pl) * w0 + (pm - pr) * w1;
        ++facc.tree_n, facc.tree_in += uint64_t(tot * w), facc.tree_idle += uint64_t(sbn4::algo::max(idle, 0.0)),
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

}  // namespace fparts

}  // namespace sbn4::plan
