// SPDX-License-Identifier: LGPL-3.0-or-later
// Brent-McMillan's A and B by the harmonic binary splitting (series/harmonic.hpp; docs/design/gamma.md 2-4). One
// translation unit in parts, included in this order at their places: series/harmonic_pair.inc (shared transforms),
// harmonic_lcm.inc (the lcm's exact divisions), harmonic_leaf.inc (U's odd parts, a leaf batch), harmonic_merge.inc
// (the merges, a block's exact tree), harmonic_fork.inc (a block on a team), harmonic_chain.inc (the chain); here the
// bounds, the context and the values, the blocks' tree over the team and its plan, the entries.
//
// Values are positive integers m 2^e2 (value: limbs of m, e2). Every partial product and sum of a merge is at most the
// merge's output (all terms positive), so the outputs' rooms, upper bounds of the nodes' integers, hold them; the
// rooms are per level of a block's tree (its largest node: the rightmost, since the sizes grow with k), so a level's
// products share one slot (plan/slot.hpp) and the account walks one path per block, as the engine's (bsplit.md 3.5).
#include "series/harmonic.hpp"
#include "common/query_count.hpp"
#include "common/machine.hpp"
#include "core/bdiv.hpp"
#include "plan/bdiv.hpp"
#include "plan/fold.hpp"
#include "plan/linear.hpp"
#include "plan/ntt48.hpp"
#include "plan/slot.hpp"
#include "plan/spectrum.hpp"
#include "series/cancel/cancel.hpp"
#include "series/facts.hpp"
#include "team/exec.hpp"
#include "common/algo.hpp"
#include <cmath>
#include <cstring>
#include <ctime>

namespace sbn4::series {
namespace {

using core::limb;
using u128 = unsigned __int128;
constexpr double log2e = 1.4426950408889634074;
constexpr unsigned max_depth = 64;

// ---- bounds (bits of the nodes' integers, rounded up) ----

double lgsum(uint64_t a, uint64_t b) noexcept {   // log2 prod_{j = a}^{b - 1} j, a >= 1: an upper bound
    return a >= b ? 0.0 : log2_linear_sum(1, 0, a, b).hi;
}
double lgsum_lo(uint64_t a, uint64_t b) noexcept {
    return a >= b ? 0.0 : log2_linear_sum(1, 0, a, b).lo;
}
// ---- the lcm of the harmonic numbers' denominators (gamma.md 2.4, 13.4 item 5) ----
// With series_switches::harmonic_lcm = P0 the nodes keep M besides D: D with its odd primes up to P0 at their exponents
// in lcm(a .. b - 1) (2's and the larger primes' as in D), and C = M H(a, b - 1), E = M D^2 sum_k tau_k H(a, k) (C, E
// normalized by M instead of D). The odd primes below 2^16 (6541):
constexpr unsigned odd_prime_count = 6541;
struct odd_prime_table {
    uint16_t p[odd_prime_count];
};
constexpr odd_prime_table make_odd_primes() noexcept {
    odd_prime_table t{};
    bool composite[1 << 16] = {};
    unsigned n = 0;
    for (uint32_t i = 3; i < (1u << 16); i += 2) {
        if (composite[i]) continue;
        t.p[n++] = uint16_t(i);
        for (uint32_t j = i * i; j < (1u << 16); j += 2 * i) composite[j] = true;
    }
    return t;
}
constexpr odd_prime_table odd_primes = make_odd_primes();
static_assert(odd_primes.p[0] == 3 && odd_primes.p[odd_prime_count - 1] == 65521);
// the odd primes up to x (x < 2^16 or all)
uint64_t odd_primes_upto(uint64_t x) noexcept {
    unsigned lo = 0, hi = odd_prime_count;
    while (lo < hi) {
        const unsigned m = (lo + hi) / 2;
        (odd_primes.p[m] <= x ? lo : hi) = m + (odd_primes.p[m] <= x ? 1 : 0);
    }
    return lo;
}
// log2 p from below: its bit length's and the chord of log2 on [1, 2] (log2 x >= x - 1 there; at most 0.09 low)
double log2_lo(uint64_t p) noexcept {
    const int k = 63 - __builtin_clzll(p);
    return double(k) + (double(p) / double(uint64_t(1) << k) - 1);
}
// A lower bound of log2 (D / M) over the nodes of at least len terms below y: sum over the odd primes p <= min(P0, len / 2)
// of (sum_j floor(len / p^j) - floor(log_p (y - 1))) log2 p (the first: the fewest multiples any len terms hold; the
// second: the most any exponent in lcm(.. y - 1) can be)
double excess_lo(uint64_t len, uint64_t y, uint64_t P0) noexcept {
    double s = 0;
    for (unsigned i = 0; i < odd_prime_count; ++i) {
        const uint64_t p = odd_primes.p[i];
        if (p > P0 || 2 * p > len) break;
        uint64_t cnt = len / p, emax = 1;
        for (uint64_t q = p * p; q <= len; q *= p) cnt += len / q;
        for (uint64_t q = p * p; q <= y - 1; q *= p) ++emax;
        if (cnt > emax) s += double(cnt - emax) * log2_lo(p);
    }
    return s;
}
// An upper bound of log2 g, g = prod over the odd primes p <= min(P0, len) of p^(an exponent in lcm(.. y - 1)): each
// power at most y - 1
double gbits_hi(uint64_t len, uint64_t y, uint64_t P0) noexcept {
    return double(odd_primes_upto(sbn4::algo::min(P0, len))) * (std::log2(double(y)) + 1e-9) + 1;
}

struct bits5 {
    double d, t, c, e, m;
};
// [a, b): D = prod j; T <= (b - a) max_k n^(2 (k - a + 1)) prod_{k+1}^{b-1} j^2 (concave in k: the top at k = n - 1
// clamped); C = D H(a, b - 1) <= D (1 + ln(b / a)); E <= C T (H(a, k) <= H(a, b - 1)). With the lcm (P0 > 0): M <= D
// over the excess's lower bound (nodes one term shorter too: a level's), and C, E by M in D's place.
bits5 node_bits(uint64_t n, uint64_t a, uint64_t b, uint64_t P0 = 0) noexcept {
    const double ln = std::log2(double(n)) + 1e-12;
    bits5 r;
    r.d = lgsum(a, b) + 1;
    double g = 0;
    const uint64_t top = sbn4::algo::min<uint64_t>(sbn4::algo::max<uint64_t>(n > 0 ? n - 1 : 0, a), b - 1);
    for (uint64_t k : {top > a ? top - 1 : top, top, top + 1 < b ? top + 1 : top})
        g = sbn4::algo::max(g, 2 * ln * double(k - a + 1) + 2 * lgsum(k + 1, b));
    r.t = std::log2(double(b - a)) + g + 2;
    r.m = P0 ? sbn4::algo::max(1.0, r.d - excess_lo(b - a - 1, b, P0)) : 0;
    r.c = (P0 ? r.m : r.d) + std::log2(1 + std::log(double(b) / double(a)) * (1 + 1e-12)) + 2;
    r.e = r.t + r.c + 1;
    return r;
}
uint64_t limbs_of(double bits) noexcept { return uint64_t(std::ceil(bits / 64)) + 2; }
// rooms rounded up to the grid round(2^(k / 8)) from 64 limbs (sites of similar shapes share their slots)
uint64_t grid_up(uint64_t x) noexcept {
    if (x <= 64) return x;
    const double l = std::ceil(std::log2(double(x)) * 8 - 1e-9);
    uint64_t g = uint64_t(std::exp2(l / 8) + 0.5);
    while (g < x) ++g;
    return g;
}
struct rooms5 {
    uint64_t d, t, c, e, m;   // m 0 without the lcm
};
rooms5 rooms_of(uint64_t n, uint64_t a, uint64_t b, uint64_t P0) noexcept {
    const bits5 x = node_bits(n, a, b, P0);
    return {grid_up(limbs_of(x.d)), grid_up(limbs_of(x.t)), grid_up(limbs_of(x.c)), grid_up(limbs_of(x.e)),
            P0 ? grid_up(limbs_of(x.m)) : 0};
}

// log2 t_k = 2 k log2 n - 2 log2 k!: bounds
double lt_upper(uint64_t n, uint64_t k) noexcept { return 2 * double(k) * (std::log2(double(n)) + 1e-12) - 2 * lgsum_lo(1, k + 1); }
double lt_lower(uint64_t n, uint64_t k) noexcept { return 2 * double(k) * (std::log2(double(n)) - 1e-12) - 2 * lgsum(1, k + 1); }
// an upper bound of log2 (sum_{k >= a} t_k / B): 0 to the peak, then t_a / (1 - n^2 / a^2) over B >= t_n
double share_log2(uint64_t n, uint64_t a) noexcept {
    if (a <= n + 1) return 0;
    const double r = double(n) / double(a);
    return sbn4::algo::min(0.0, lt_upper(n, a) - std::log2(1 - r * r) - lt_lower(n, n) + 1e-6);
}

// ---- the context: an execution, or its account (e null: the takes and the products' needs counted, nothing run) ----

struct slot_cache {
    static constexpr unsigned size = 512;
    struct entry {
        uint64_t an = 0, bn = 0;   // a square's envelope: bn = 0
        unsigned threads = 0;
        bool loaded = false;
        plan::slot s;              // a square's envelope: s.need
    } e[size];
};

struct fork_plan;
struct hctx {
    const exec *e;
    plan::mul_rule rule;
    uint64_t n, odd;
    unsigned m;
    slot_cache *cache = nullptr;   // the account's
    const struct upow_table *up = nullptr;   // the block's odd powers (n's odd part above 1), read-only
    uint64_t lcm = 0;                        // P0: C and E normalized by M (0: by D)
    bool shared = false;                     // pairs of products on one operand's spectrum (gamma.md 13.4 item 4)
    uint64_t *stack_max = nullptr;           // the query's worker stack (group accounts note theirs)
    void stack_note(uint64_t s) const noexcept {
        if (stack_max) *stack_max = sbn4::algo::max(*stack_max, s);
    }
    fork_plan *pscratch = nullptr;           // the account's forked blocks' plan (a run's in the frame)
    uint64_t at = 0, peak = 0, stack = 0;

    limb *take(uint64_t limbs) noexcept {
        if (!e) {
            at += plan::take_bytes(limbs * 8);
            peak = sbn4::algo::max(peak, at);
            return nullptr;
        }
        return e->stack.take<limb>(size_t(limbs));
    }
    struct mark {
        size_t f;
        uint64_t at;
    };
    mark save() noexcept { return e ? mark{e->stack.save().offset, 0} : mark{0, at}; }
    void restore(mark k) noexcept {
        if (e) e->stack.rewind(frame::mark{k.f});
        else at = k.at;
    }
    plan::slot slot(uint64_t an, uint64_t bn) noexcept {
        if (an < bn) std::swap(an, bn);
        if (e) {   // a run: the bound's need (the frame holds the envelope by the quote)
            plan::slot s;
            s.an = an, s.bn = bn, s.need = plan::mul_need_of(an, bn, false, rule);
            return s;
        }
        slot_cache::entry &x =
            cache->e[((an * 0x9e3779b97f4a7c15ull) ^ (bn * 0xc2b2ae3d27d4eb4full) ^ (uint64_t(rule.threads) << 40)) >> 55];
        if (x.an != an || x.bn != bn || x.threads != rule.threads || x.loaded != rule.loaded)
            x.an = an, x.bn = bn, x.threads = rule.threads, x.loaded = rule.loaded, x.s = plan::slot_of(an, bn, rule);
        return x.s;
    }
    // the account of a square at room xr: the most need of the room's square and of the shapes down to a quarter of it
    // by eighths (cached as bn = 0)
    plan::mul_need square_need(uint64_t xr) noexcept {
        auto envelope = [&] {
            plan::mul_need q = plan::mul_need_of(xr, xr, true, rule);
            for (double f = 0.25; f < 1; f *= 1.0905077326652577) {
                const uint64_t k = sbn4::algo::max<uint64_t>(1, uint64_t(double(xr) * f));
                const plan::mul_need r = plan::mul_need_of(k, k, true, rule);
                q.frame = sbn4::algo::max(q.frame, r.frame), q.stack = sbn4::algo::max(q.stack, r.stack);
            }
            return q;
        };
        if (!cache) return envelope();
        slot_cache::entry &x = cache->e[((xr * 0x9e3779b97f4a7c15ull) ^ (uint64_t(rule.threads) << 40) ^ 0x5bd1e995ull) >> 55];
        if (x.an != xr || x.bn != 0 || x.threads != rule.threads || x.loaded != rule.loaded)
            x.an = xr, x.bn = 0, x.threads = rule.threads, x.loaded = rule.loaded, x.s.need = envelope();
        return x.s.need;
    }
};

struct hval {
    value v[5];   // D T C E M (M: with the lcm)
    uint64_t room[5];
};
enum : unsigned { D = 0, T = 1, C = 2, E = 3, M = 4 };

void trim(value &v) noexcept {
    while (v.n && !v.p[v.n - 1]) --v.n;
    if (!v.n) v.e2 = 0;
}
value make(hctx &c, uint64_t room) noexcept {
    value v{c.take(room), 0, 0, 0, 0};
    return v;
}
hval make4(hctx &c, const rooms5 &r) noexcept {
    hval h{};
    const uint64_t rr[5] = {r.d, r.t, r.c, r.e, r.m};
    for (unsigned i = 0; i < 5; ++i) h.room[i] = rr[i], h.v[i] = rr[i] ? make(c, rr[i]) : value{};
    return h;
}

// dst = x y: dst's room dr limbs (x.n + y.n at most), x and y in rooms xr, yr (their slot's shape; a product at the
// shape zeroes their tops); &x == &y: the square
void product(hctx &c, value &dst, uint64_t dr, value &x, uint64_t xr, value &y, uint64_t yr) noexcept {
    const bool square = &x == &y;
    const uint64_t padded = xr + yr;
    if (xr <= 64 && yr <= 64) {   // the basecase, no frame
        if (!c.e) return;
        if (!x.n || !y.n) {
            dst.n = 0, dst.e2 = 0;
            return;
        }
        if (square) core::sqr_basecase(dst.p, x.p, x.n);
        else if (x.n >= y.n) core::mul_basecase(dst.p, x.p, x.n, y.p, y.n);
        else core::mul_basecase(dst.p, y.p, y.n, x.p, x.n);
        dst.n = x.n + y.n, dst.e2 = x.e2 + y.e2;
        trim(dst);
        return;
    }
    if (square) {
        // the account: the most need of the room's square and of the shapes down to a quarter of it by eighths; a run
        // as it is where its own need fits the frame, else at the room on the zero-padded operand
        if (!c.e) {
            const plan::mul_need q = c.square_need(xr);
            c.peak = sbn4::algo::max(c.peak, c.at + q.frame + (dr < padded ? plan::take_bytes(padded * 8) : 0));
            c.stack = sbn4::algo::max(c.stack, q.stack);
            return;
        }
        if (!x.n) {
            dst.n = 0, dst.e2 = 0;
            return;
        }
        SBN4_INVARIANT(x.n <= xr && 2 * x.n <= dr, "harmonic: a square within its rooms");
        const plan::mul_need q = plan::mul_need_of(x.n, x.n, true, c.rule);
        if (q.frame <= c.e->stack.room()) plan::mul_by_rule(*c.e, dst.p, x.p, x.n, x.p, x.n, true, c.rule);
        else {
            std::memset(x.p + x.n, 0, (xr - x.n) * 8);
            limb *r = dst.p;
            const auto k = c.save();
            if (dr < padded) r = c.take(padded);
            plan::mul_by_rule(*c.e, r, x.p, xr, x.p, xr, true, c.rule);
            if (r != dst.p) std::memcpy(dst.p, r, 2 * x.n * 8);
            c.restore(k);
        }
        dst.n = 2 * x.n, dst.e2 = 2 * x.e2;
        trim(dst);
        return;
    }
    plan::slot sl = c.slot(xr, yr);
    sl.an = xr, sl.bn = yr;   // (the need is the shape's either way round)
    if (!c.e) {
        c.peak = sbn4::algo::max(c.peak, c.at + plan::slot_room_bytes(sl) + (dr < padded ? plan::take_bytes(padded * 8) : 0));
        c.stack = sbn4::algo::max(c.stack, sl.need.stack);
        return;
    }
    if (!x.n || !y.n) {
        dst.n = 0, dst.e2 = 0;
        return;
    }
    SBN4_INVARIANT(x.n <= xr && y.n <= yr && x.n + y.n <= dr, "harmonic: a product within its rooms");
    if (dr >= padded || plan::slot_runs_as_is(*c.e, x.n, y.n, sl, c.rule)) {
        plan::slot_product_in_rooms(*c.e, dst.p, x.p, x.n, y.p, y.n, sl, c.rule);
    } else {
        const auto k = c.save();
        limb *t = c.take(padded);
        plan::slot_product_in_rooms(*c.e, t, x.p, x.n, y.p, y.n, sl, c.rule);
        std::memcpy(dst.p, t, (x.n + y.n) * 8);
        c.restore(k);
    }
    dst.n = x.n + y.n, dst.e2 = x.e2 + y.e2;
    trim(dst);
}

#include "series/harmonic_pair.inc"   // shared transforms

#include "series/harmonic_lcm.inc"   // the lcm's exact divisions

#include "series/harmonic_leaf.inc"   // U's odd parts, a leaf batch

#include "series/harmonic_merge.inc"   // the merges, a block's exact tree

#include "series/harmonic_fork.inc"   // a block on a team

#include "series/harmonic_chain.inc"   // the chain

// ---- the blocks' tree over the team (gamma.md 14) ----
// A group's output: D, T, E (and C where it needs it) in rooms of keep at its first block + 5 limbs.
uint64_t group_room(const harmonic_plan &p, const harmonic_group &G) noexcept { return p.keep[G.i] + 5; }
void group_node(hctx &c, const harmonic_plan &p, unsigned g, value *out) noexcept;
struct group_job {
    const hctx *parent;
    const harmonic_plan *p;
    unsigned child[2];
    value *out[2];
};
void group_part(void *q, unsigned part, const exec &pe) {
    const group_job &j = *static_cast<const group_job *>(q);
    const hctx &P = *j.parent;
    hctx c{&pe, plan::mul_rule{P.rule.tu, pe.team.t ? pe.team.width : 1, false, true}, P.n, P.odd, P.m};
    c.lcm = P.lcm, c.shared = P.shared, c.pscratch = P.pscratch;
    group_node(c, *j.p, j.child[part], j.out[part]);
}
// A group: a leaf's blocks as a chain on its ranks; a fork's halves at once on its two parts of the team (their frames
// the query's accounts, harmonic_group::part), then left o right truncated to keep at its first block: the right's
// values copied into the group's rooms (at least theirs), merged there as a chain's tail with the left as its block.
void group_node(hctx &c, const harmonic_plan &p, unsigned g, value *out) noexcept {
    const harmonic_group &G = p.group[g];
    const uint64_t tr = group_room(p, G);
    if (G.leaf) {
        chain_range(c, p, G.i, G.j, out, tr, G.need_c);
        return;
    }
    const harmonic_group &L = p.group[G.child[0]], &R = p.group[G.child[1]];
    const uint64_t lr = group_room(p, L), rr = group_room(p, R);
    const unsigned nr = R.need_c ? 4 : 3;
    value lv[4], rv[4] = {};
    for (unsigned x = 0; x < 4; ++x) lv[x] = make(c, lr);
    for (unsigned x = 0; x < nr; ++x) rv[x] = make(c, rr);
    if (!c.e) {   // the account: the parts' frames (the query's) at once
        c.peak = sbn4::algo::max(c.peak, c.at + plan::take_bytes(G.part[0]) + plan::take_bytes(G.part[1]));
    } else {
        group_job j{&c, &p, {unsigned(G.child[0]), unsigned(G.child[1])}, {lv, rv}};
        exec_fork(*c.e, L.width, G.part[0], G.part[1], group_part, &j);
    }
    // out = L o R: R's values into out, then the chain merge with L as the block
    const auto k = c.save();
    if (c.e)
        for (unsigned x = 0; x < nr; ++x) std::memcpy(out[x].p, rv[x].p, rv[x].n * 8), out[x].n = rv[x].n, out[x].e2 = rv[x].e2;
    hval B{};
    B.v[D] = lv[0], B.v[T] = lv[1], B.v[E] = lv[2], B.v[C] = lv[3];
    for (unsigned x : {D, T, C, E}) B.room[x] = lr;
    const uint64_t a = p.cut[G.i], mid = p.cut[G.k];
    value u{};
    uint64_t ur = 0;
    if (c.odd > 1) {
        ur = u_room(c.odd, mid - a), u = make(c, ur);
        odd_power(c, u, ur, c.odd, mid - a);
    }
    merge_chain(c, a, mid, B, out, tr, p.keep[G.i], u, ur, G.need_c);
    c.restore(k);
}

void run(hctx &c, const harmonic_plan &p, harmonic_value *res) noexcept {
    uint64_t wmax = 0;
    for (unsigned i = 0; i < p.blocks; ++i) wmax = sbn4::algo::max(wmax, p.keep[i]);
    const uint64_t tr = p.tree ? group_room(p, p.group[0]) : wmax + 4;
    // the root's (D, T, E and with the lcm M)
    const unsigned nt = c.lcm ? 4 : 3;
    value tails[4] = {};
    for (unsigned x = 0; x < nt; ++x) tails[x] = make(c, tr);
    if (p.tree) group_node(c, p, 0, tails);
    else chain_range(c, p, 0, p.blocks, tails, tr, false);
    if (res && c.e) {
        value *outs[4] = {&res->d, &res->t, &res->e, &res->m};
        for (unsigned x = 0; x < nt; ++x) {
            const value &v = tails[x];
            SBN4_INVARIANT(v.n <= p.room[x], "harmonic: the root within its rooms");
            std::memcpy(outs[x]->p, v.p, v.n * 8);
            outs[x]->n = v.n, outs[x]->e2 = v.e2, outs[x]->neg = 0;
        }
    }
}

// ---- the blocks' tree's plan (gamma.md 14) ----
// a block's cost for the cuts only: its exact tree 2.6 T log2 T a level, its chain merge 4.5 (2w) log2 (2w) (limbs)
double block_cost(const harmonic_plan &p, unsigned i) noexcept {
    const uint64_t a = p.cut[i], b = p.cut[i + 1];
    const double t = double(limbs_of(node_bits(p.n, a, b).t)), w = double(p.keep[i]);
    const double levels = sbn4::algo::max(1.0, std::log2(double(b - a) / 16));
    return 2.6 * t * std::log2(t + 2) * levels + 4.5 * 2 * w * std::log2(2 * w + 2);
}
// the group of blocks [i, j) on `width` ranks: halved where it has two blocks and two ranks, at the block and the ranks'
// split that least the larger of the halves' costs per rank (prefix sums S)
int group_build(harmonic_plan &p, const double *S, unsigned i, unsigned j, unsigned width, bool need_c, unsigned depth) noexcept {
    const unsigned g = p.groups++;
    harmonic_group G{};
    G.i = i, G.j = j, G.width = uint16_t(width), G.leaf = 1, G.need_c = need_c, G.child[0] = G.child[1] = -1, G.depth = depth;
    p.group[g] = G;
    if (width < 2 || j - i < 2 || p.groups + 2 > harmonic_max_groups) return int(g);
    const double total = S[j] - S[i];
    double best = 1e300;
    unsigned bk = i + 1, bw = width / 2;
    for (unsigned k = i + 1; k < j; ++k) {
        const double l = S[k] - S[i], r = S[j] - S[k];
        const unsigned w0 = sbn4::algo::clamp(unsigned(std::lround(double(width) * l / total)), 1u, width - 1);
        for (unsigned w : {w0, sbn4::algo::max(1u, w0 - 1), sbn4::algo::min(width - 1, w0 + 1)}) {
            const double t = sbn4::algo::max(l / double(w), r / double(width - w));
            if (t < best) best = t, bk = k, bw = w;
        }
    }
    const int c0 = group_build(p, S, i, bk, bw, true, depth + 1);
    const int c1 = group_build(p, S, bk, j, width - bw, need_c, depth + 1);
    harmonic_group &H = p.group[g];
    H.leaf = 0, H.k = bk, H.child[0] = int16_t(c0), H.child[1] = int16_t(c1);
    return int(g);
}
// each group's frame beyond its output's rooms (bottom-up: a fork's parts first), the account of the code that runs it
void group_account(harmonic_plan &p, unsigned g, const hctx &c0) noexcept {
    harmonic_group &G = p.group[g];
    if (!G.leaf) {
        group_account(p, unsigned(G.child[0]), c0), group_account(p, unsigned(G.child[1]), c0);
        G.part[0] = p.group[G.child[0]].bytes, G.part[1] = p.group[G.child[1]].bytes;
    }
    hctx ac{nullptr, plan::mul_rule{c0.rule.tu, G.width, false, G.depth > 0, c0.rule.beyond}, c0.n, c0.odd, c0.m};
    ac.cache = c0.cache, ac.lcm = c0.lcm, ac.shared = c0.shared, ac.pscratch = c0.pscratch;
    value out[4] = {};
    group_node(ac, p, g, out);
    G.bytes = ac.peak + 64;
    // a fork's parts lead their parts on worker stacks: the recursion, a chain's locals, a forked block's plan's
    c0.stack_note(sbn4::algo::max(ac.stack, part_stack + (G.width >= 2 ? (uint64_t(64) << 10) : 0)));
}

status unsupported(uint32_t limit) noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = limit;
    return s;
}

}  // namespace

uint64_t harmonic_terms(uint64_t n) noexcept {
    // lhs(N) = 1 + 2N log2 n + log2 H_N - 2 log2 N! (an upper bound); rhs = -6n log2 e - log2 sqrt(4 pi n) - log2(1 + H_N)
    auto H = [](uint64_t N) { return std::log(double(N)) + 1; };   // H_N <= ln N + 1
    auto holds = [&](uint64_t N) {
        const double lhs = 1 + 2 * double(N) * (std::log2(double(n)) + 1e-12) + std::log2(H(N)) - 2 * lgsum_lo(1, N + 1);
        const double rhs = -6 * double(n) * log2e - 0.5 * std::log2(4 * 3.14159265358979323846 * double(n)) - std::log2(1 + H(N));
        return lhs < rhs - 1 - 1e-9 * std::fabs(rhs);
    };
    uint64_t lo = 4 * n, hi = 4 * n;
    if (holds(lo)) return lo;
    while (!holds(hi)) lo = hi, hi *= 2;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        (holds(mid) ? hi : lo) = mid;
    }
    return hi;
}

uint64_t harmonic_terms(uint64_t n, double bits) noexcept {
    // A_N / B_N - A_M / B_M = sum_{k in [M, N)} t_k (H_k - A_M / B_M) / B_N, |H_k - A_M / B_M| <= H_N <= ln N + 1 (A_M / B_M
    // a mean of H_0..H_(M-1)); sum_{k >= M} t_k / B_M <= 2^share_log2(n, M) (B_M >= t_n for M > n)
    const uint64_t N = harmonic_terms(n);
    const double lh = std::log2(std::log(double(N)) + 1) + 1e-9;
    auto holds = [&](uint64_t M) { return lh + share_log2(n, M) <= -bits; };
    uint64_t lo = n + 1, hi = N;
    if (!holds(hi)) return N;
    while (hi - lo > 1) {   // share_log2 falls with M past n
        const uint64_t mid = lo + (hi - lo) / 2;
        (holds(mid) ? hi : lo) = mid;
    }
    return hi;
}

status harmonic_query(uint64_t n, uint64_t terms, double bits, const series_limits &lim, const series_switches &sw,
                      harmonic_plan &p) noexcept {
    SBN4_COUNT_QUERY(harmonic);
    reset_value(p);
    if (n < 1 || n >= (uint64_t(1) << 31)) return unsupported(harmonic_limit_n);
    if (terms < 2 || terms >= (uint64_t(1) << 32)) return unsupported(harmonic_limit_terms);   // k^2 a word (the leaves)
    if (!(bits >= 64)) return unsupported(harmonic_limit_bits);
    p.n = n, p.m = unsigned(__builtin_ctzll(n)), p.odd = n >> p.m, p.terms = terms, p.bits = bits;
    // n = odd 2^m: the odd part a word's square (the leaf batches' powers, upow)
    if (p.odd >= (uint64_t(1) << 16)) return unsupported(harmonic_limit_odd);
    p.threads = sbn4::algo::max(lim.threads, 1u);
    p.balance = sw.harmonic_balance ? 1 : 0;
    p.lcm = sbn4::algo::min<uint64_t>(sw.harmonic_lcm, 65535);   // the prime table's
    p.shared = sw.harmonic_shared ? 1 : 0;
    // the blocks' tree (the lcm's chain carries M, not C: chains only). Automatic: where the chain's blocks are 8-50 times
    // the precision (its floor per team) and enough W1-sized blocks share the ranks; pinned W16 (gamma.md 14.1) 131K
    // .. 524K digits 0.77-0.89 of the chain, 65K 1.05, 1M 1.00 at 2.5x the frame; W8 0.90-0.93; W4 0.95-1.06
    const uint64_t plimbs = uint64_t(std::ceil(bits / 64));
    p.tree = !p.lcm && p.threads >= 2 &&
             (sw.harmonic_tree == 1 || (sw.harmonic_tree == 2 && p.threads >= 8 && plimbs >= 6000 && plimbs <= 32768)) ? 1 : 0;
    p.leaf = 16;
    // the blocks from the tail: each the longest whose exact T stays within the limbs kept at its start, and at least
    // the switches' floor per rank (gamma.md 4.3)
    const double margin = 3 + std::log2(double(harmonic_max_blocks));
    auto keep_at = [&](uint64_t a) {
        const double need = bits + share_log2(n, a) + margin;
        return sbn4::algo::max<uint64_t>(2, uint64_t(std::ceil(sbn4::algo::max(need, 0.0) / 64)) + 2);
    };
    // the floor per rank of a chain on the whole team; the tree's blocks as one rank's (its ranks share the blocks)
    uint64_t floor_limbs = sbn4::algo::max<uint64_t>(sw.block_min_limbs, 1) * (p.tree ? 1 : p.threads);
    uint64_t cuts[harmonic_max_blocks + 1];
    unsigned nb = 0;
    uint64_t b = terms;
    while (b > 1) {
        if (nb == harmonic_max_blocks) {   // too many blocks: a floor twice as high
            floor_limbs *= 2, nb = 0, b = terms;
            continue;
        }
        // the least a with T(a, b) within max(keep(a), the floor): T grows as a falls
        auto fits = [&](uint64_t a) {
            const uint64_t tl = limbs_of(node_bits(n, a, b).t);
            return tl <= sbn4::algo::max(keep_at(a), floor_limbs);
        };
        uint64_t a;
        if (fits(1)) a = 1;
        else {
            uint64_t lo = 1, hi = b - 1;   // fits(hi): one term always fits the floor (>= 2 limbs)
            while (hi - lo > 1) {
                const uint64_t mid = lo + (hi - lo) / 2;
                (fits(mid) ? hi : lo) = mid;
            }
            a = hi;
        }
        cuts[nb++] = b;
        b = a;
    }
    p.blocks = nb;
    p.cut[0] = 1;
    for (unsigned i = 0; i < nb; ++i) p.cut[i + 1] = cuts[nb - 1 - i];
    for (unsigned i = 0; i < nb; ++i) p.keep[i] = keep_at(p.cut[i]);
    for (unsigned x = 0; x < 3; ++x) p.room[x] = p.keep[0] + 4;
    p.room[3] = p.lcm ? p.keep[0] + 4 : 0;
    // the account
    static_assert(sizeof(slot_cache) < 65536 && sizeof(fork_plan) < 32768, "the account's cache and plan on the stack");
    slot_cache cache;
    fork_plan scratch;
    status beyond = ok_status();   // a product past the L tier (plan::mul_rule)
    hctx c{nullptr, plan::mul_rule{&plan::default_tuning(), p.threads, false, false, &beyond}, n, p.odd, p.m};
    c.cache = &cache, c.lcm = p.lcm, c.shared = p.shared != 0, c.pscratch = &scratch;
    uint64_t stack = 0;
    if (p.tree) {   // the blocks' tree: its cuts by the blocks' costs, its groups' frames bottom-up
        double S[harmonic_max_blocks + 1];
        S[0] = 0;
        for (unsigned i = 0; i < nb; ++i) S[i + 1] = S[i] + block_cost(p, i);
        p.groups = 0;
        group_build(p, S, 0, nb, p.threads, false, 0);
        c.stack_max = &stack;
        group_account(p, 0, c);
        c.stack_max = nullptr;
    }
    run(c, p, nullptr);
    if (!beyond.ok()) return beyond;
    p.frame_bytes = c.peak + 4096;
    p.worker_stack_bytes = sbn4::algo::max(c.stack, stack);
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) {
        status s;
        s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = p.frame_bytes, s.limit = lim.memory_bytes;
        return s;
    }
    return ok_status();
}

void harmonic_execute(const harmonic_plan &p, const exec &e, harmonic_value &out) noexcept {
    SBN4_EXECUTION_SCOPE();
    frame_scope scope(e.stack);
    hctx c{&e, plan::mul_rule{&plan::default_tuning(), p.threads, false}, p.n, p.odd, p.m};
    c.lcm = p.lcm, c.shared = p.shared != 0;
    run(c, p, &out);
}

}  // namespace sbn4::series
