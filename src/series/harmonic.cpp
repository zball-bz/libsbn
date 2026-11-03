// SPDX-License-Identifier: LGPL-3.0-or-later
// Brent-McMillan's A and B by the harmonic binary splitting (series/harmonic.hpp; docs/design/gamma.md 2-4).
//
// Values are positive integers m 2^e2 (value: limbs of m, e2). Every partial product and sum of a merge is at most the
// merge's output (all terms positive), so the outputs' rooms, upper bounds of the nodes' integers, hold them; the
// rooms are per level of a block's tree (its largest node: the rightmost, since the sizes grow with k), so a level's
// products share one slot (plan/slot.hpp) and the account walks one path per block, as the engine's (bsplit.md 3.5).
#include "series/harmonic.hpp"
#include "common/machine.hpp"
#include "plan/slot.hpp"
#include "series/facts.hpp"
#include "team/exec.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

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
struct bits4 {
    double d, t, c, e;
};
// [a, b): D = prod j; T <= (b - a) max_k n^(2 (k - a + 1)) prod_{k+1}^{b-1} j^2 (concave in k: the top at k = n - 1
// clamped); C = D H(a, b - 1) <= D (1 + ln(b / a)); E <= C T (H(a, k) <= H(a, b - 1))
bits4 node_bits(uint64_t n, uint64_t a, uint64_t b) noexcept {
    const double ln = std::log2(double(n)) + 1e-12;
    bits4 r;
    r.d = lgsum(a, b) + 1;
    double g = 0;
    const uint64_t top = std::min<uint64_t>(std::max<uint64_t>(n > 0 ? n - 1 : 0, a), b - 1);
    for (uint64_t k : {top > a ? top - 1 : top, top, top + 1 < b ? top + 1 : top})
        g = std::max(g, 2 * ln * double(k - a + 1) + 2 * lgsum(k + 1, b));
    r.t = std::log2(double(b - a)) + g + 2;
    r.c = r.d + std::log2(1 + std::log(double(b) / double(a)) * (1 + 1e-12)) + 2;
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
struct rooms4 {
    uint64_t d, t, c, e;
};
rooms4 rooms_of(uint64_t n, uint64_t a, uint64_t b) noexcept {
    const bits4 x = node_bits(n, a, b);
    return {grid_up(limbs_of(x.d)), grid_up(limbs_of(x.t)), grid_up(limbs_of(x.c)), grid_up(limbs_of(x.e))};
}

// log2 t_k = 2 k log2 n - 2 log2 k!: bounds
double lt_upper(uint64_t n, uint64_t k) noexcept { return 2 * double(k) * (std::log2(double(n)) + 1e-12) - 2 * lgsum_lo(1, k + 1); }
double lt_lower(uint64_t n, uint64_t k) noexcept { return 2 * double(k) * (std::log2(double(n)) - 1e-12) - 2 * lgsum(1, k + 1); }
// an upper bound of log2 (sum_{k >= a} t_k / B): 0 to the peak, then t_a / (1 - n^2 / a^2) over B >= t_n
double share_log2(uint64_t n, uint64_t a) noexcept {
    if (a <= n + 1) return 0;
    const double r = double(n) / double(a);
    return std::min(0.0, lt_upper(n, a) - std::log2(1 - r * r) - lt_lower(n, n) + 1e-6);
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
// A block's forks (gamma.md 4.2): the top nodes of its tree halved at the term midpoint onto halves of the team down to
// single ranks, while a node has fork_min_terms; part_bytes[d][w]: the frame a part rooted at depth d on w ranks takes
// (the most over the block's parts: the account of the block at its width, before it runs)
constexpr unsigned fork_depths = 8;
constexpr uint64_t fork_min_terms = 2048;
constexpr uint64_t part_stack = 128 << 10;   // a part's leader on a worker's stack: the recursion, leaf batches
struct fork_table {
    uint64_t part_bytes[fork_depths][team_max_width + 1];
};

struct hctx {
    const exec *e;
    plan::mul_rule rule;
    uint64_t n, odd;
    unsigned m;
    slot_cache *cache = nullptr;   // the account's
    fork_table *forks = nullptr;   // the block's: written by its account, read by its run
    const struct upow_table *up = nullptr;   // the block's odd powers (n's odd part above 1), read-only
    uint64_t at = 0, peak = 0, stack = 0;

    limb *take(uint64_t limbs) noexcept {
        if (!e) {
            at += plan::take_bytes(limbs * 8);
            peak = std::max(peak, at);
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
                const uint64_t k = std::max<uint64_t>(1, uint64_t(double(xr) * f));
                const plan::mul_need r = plan::mul_need_of(k, k, true, rule);
                q.frame = std::max(q.frame, r.frame), q.stack = std::max(q.stack, r.stack);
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
    value v[4];   // D T C E
    uint64_t room[4];
};
enum : unsigned { D = 0, T = 1, C = 2, E = 3 };

void trim(value &v) noexcept {
    while (v.n && !v.p[v.n - 1]) --v.n;
    if (!v.n) v.e2 = 0;
}
value make(hctx &c, uint64_t room) noexcept {
    value v{c.take(room), 0, 0, 0, 0};
    return v;
}
hval make4(hctx &c, const rooms4 &r) noexcept {
    hval h;
    const uint64_t rr[4] = {r.d, r.t, r.c, r.e};
    for (unsigned i = 0; i < 4; ++i) h.room[i] = rr[i], h.v[i] = make(c, rr[i]);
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
            c.peak = std::max(c.peak, c.at + q.frame + (dr < padded ? plan::take_bytes(padded * 8) : 0));
            c.stack = std::max(c.stack, q.stack);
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
        c.peak = std::max(c.peak, c.at + plan::slot_room_bytes(sl) + (dr < padded ? plan::take_bytes(padded * 8) : 0));
        c.stack = std::max(c.stack, sl.need.stack);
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

// r <<= s bits in place (r's room holds the result)
void shift_up(value &r, uint64_t s) noexcept {
    if (!s || !r.n) return;
    const uint64_t q = s / 64, b = s % 64;
    if (b) {
        limb carry = 0;
        for (uint64_t i = 0; i < r.n; ++i) {
            const limb x = r.p[i];
            r.p[i] = x << b | carry;
            carry = x >> (64 - b);
        }
        if (carry) r.p[r.n++] = carry;
    }
    if (q) {
        std::memmove(r.p + q, r.p, r.n * 8);
        std::memset(r.p, 0, q * 8);
        r.n += q;
    }
}
int64_t top_of(const value &v) noexcept {   // the bit above the top: e2 + bit length
    return v.n ? v.e2 + int64_t(64 * (v.n - 1)) + (64 - __builtin_clzll(v.p[v.n - 1])) : INT64_MIN;
}
// drop v's limbs below the bit `floor` (the value's own grid: e2 moves up)
void cut_below(value &v, int64_t floor) noexcept {
    if (!v.n || floor <= v.e2) return;
    const uint64_t drop = std::min<uint64_t>(v.n, uint64_t((floor - v.e2) / 64));
    if (!drop) return;
    std::memmove(v.p, v.p + drop, (v.n - drop) * 8);
    v.n -= drop, v.e2 += int64_t(64 * drop);
    trim(v);
}
// r += y aligned by the exponents (r's room holds the sum); y is destroyed (shifted in place: its room holds it)
void add_into(hctx &c, value &r, value &y) noexcept {
    if (!c.e || !y.n) return;
    if (!r.n) {
        std::memcpy(r.p, y.p, y.n * 8);
        r.n = y.n, r.e2 = y.e2;
        return;
    }
    if (r.e2 > y.e2) {
        shift_up(r, uint64_t(r.e2 - y.e2));
        r.e2 = y.e2;
    } else if (y.e2 > r.e2) {
        shift_up(y, uint64_t(y.e2 - r.e2));
        y.e2 = r.e2;
    }
    if (r.n < y.n) {
        std::memset(r.p + r.n, 0, (y.n - r.n) * 8);
        r.n = y.n;
    }
    const limb carry = core::add_n(r.p, r.p, y.p, y.n);
    if (carry && core::add_1(r.p + y.n, r.n - y.n, carry)) r.p[r.n++] = 1;
}
// r += y aligned by the exponents, y read only: where y's exponent is the larger, y enters r at its offset (r's limbs
// above r.n zeroed first), else r is shifted up in place first. Rooms bound the full integers and every exponent is
// >= 0, so r's room (a bound of the sum) holds either: no temporary carries U_L's power of two as limbs.
void addshift_into(value &r, const limb *y, uint64_t yn, uint64_t s) noexcept;
void add_at(hctx &c, value &r, const value &y) noexcept {
    if (!c.e || !y.n) return;
    if (!r.n) {
        std::memcpy(r.p, y.p, y.n * 8);
        r.n = y.n, r.e2 = y.e2;
        return;
    }
    if (r.e2 > y.e2) {
        shift_up(r, uint64_t(r.e2 - y.e2));
        r.e2 = y.e2;
    }
    addshift_into(r, y.p, y.n, uint64_t(y.e2 - r.e2));
}
// the top `w` limbs of v (w 0: all)
void keep_top(value &v, uint64_t w) noexcept {
    if (w && v.n > w) cut_below(v, v.e2 + int64_t(64 * (v.n - w)));
}

// ---- U's odd parts (gamma.md 2.3): u(len) = odd^(2 len) for n = odd 2^m ----

// the room of u(len): its bits rounded up
uint64_t u_room(uint64_t odd, uint64_t len) noexcept {
    return limbs_of(2.0 * double(len) * std::log2(double(odd)) * (1 + 1e-12));
}
// u = (odd^2)^len exact into u (room limbs, zero-padded to all of them: n = room, so a product reads it in place and
// never pads it, and a fork's parts share it): squarings from the top bit of len, odd^2 a word (odd < 2^16)
void odd_power(hctx &c, value &u, uint64_t room, uint64_t odd, uint64_t len) noexcept {
    const auto k = c.save();
    const uint64_t half = grid_up(room / 2 + 2);   // the base of the last squaring at most (on the rooms' grid)
    const uint64_t br = std::max(room, 2 * half) + 8;
    value x = make(c, br), y = make(c, br);
    if (!c.e) {
        product(c, y, br, x, half, x, half);   // the squares' account (the envelope from a quarter of it)
        c.restore(k);
        return;
    }
    const limb o2 = limb(odd * odd);
    x.p[0] = 1, x.n = 1, x.e2 = 0;
    for (int bit = 63 - __builtin_clzll(len); bit >= 0; --bit) {
        if (x.n > 1 || x.p[0] > 1) {
            product(c, y, br, x, half, x, half);
            std::swap(x, y);
        }
        if (len >> bit & 1) {
            const limb cy = core::mul_1(x.p, x.p, x.n, o2);
            if (cy) x.p[x.n++] = cy;
        }
    }
    SBN4_INVARIANT(x.n <= room, "harmonic: u within its room");
    std::memcpy(u.p, x.p, x.n * 8);
    std::memset(u.p + x.n, 0, (room - x.n) * 8);
    u.n = room, u.e2 = 0;
    c.restore(k);
}
// The odd powers a block's merges take: a merge at depth d has a left child of floor(len / 2) terms, len in
// {q, q + 1}, q = floor((b - a) / 2^d) (midpoint halving): two lengths a level at most, built before the block's tree
struct upow_level {
    uint64_t len[2], room[2];
    value v[2];
    unsigned count;
};
struct upow_table {
    upow_level l[max_depth];
};
void upow_build(hctx &c, uint64_t a, uint64_t b, unsigned depth, upow_table &t) noexcept {
    for (unsigned d = 0; d < depth; ++d) {
        upow_level &L = t.l[d];
        L.count = 0;
        const uint64_t q = (b - a) >> d;
        for (uint64_t len : {q / 2, (q + 1) / 2}) {
            if (!len || (L.count && L.len[0] == len)) continue;
            L.len[L.count] = len, L.room[L.count] = u_room(c.odd, len), L.v[L.count] = make(c, L.room[L.count]);
            odd_power(c, L.v[L.count], L.room[L.count], c.odd, len);
            ++L.count;
        }
    }
}
const upow_level *upow_at(const hctx &c, unsigned d) noexcept { return &c.up->l[d]; }
value &upow_of(const hctx &c, unsigned d, uint64_t len, uint64_t &room) noexcept {
    const upow_level *L = upow_at(c, d);
    for (unsigned i = 0; i + 1 < L->count; ++i)
        if (L->len[i] == len) return room = L->room[i], const_cast<value &>(L->v[i]);
    SBN4_INVARIANT(L->count && L->len[L->count - 1] == len, "harmonic: a merge's odd power in the block's table");
    return room = L->room[L->count - 1], const_cast<value &>(L->v[L->count - 1]);
}

// ---- a leaf batch: [a, b) term by term from the left (the merge with a one-term right child (n^2, k, n^2, 1, n^2)):
//   T' = T k^2 + U n^2,  C' = C k + D,  E' = E k^3 + U n^2 C',  D' = D k,  U' = U n^2,
// with U n^2 = odd^(2 (len + 1)) 2^(2m (len + 1)): plain integers, the powers of two added where they fall ----
void addshift_into(value &r, const limb *y, uint64_t yn, uint64_t s) noexcept {   // r += y 2^s (plain integers)
    if (!yn) return;
    const uint64_t q = s / 64, b = s % 64, top = q + yn + 1;
    if (r.n < top) {
        std::memset(r.p + r.n, 0, (top - r.n) * 8);
        r.n = top;
    }
    limb cy = 0, hi = 0;
    if (!b) cy = core::add_n(r.p + q, r.p + q, y, yn);
    else {   // y's chunks shifted into a buffer (no carried dependency: vectorized), each added with the carry
        constexpr uint64_t chunk = 256;
        limb buf[chunk];
        for (uint64_t i = 0; i < yn; i += chunk) {
            const uint64_t m = std::min(chunk, yn - i);
            buf[0] = y[i] << b | (i ? y[i - 1] >> (64 - b) : 0);
            for (uint64_t j = 1; j < m; ++j) buf[j] = y[i + j] << b | y[i + j - 1] >> (64 - b);
            cy = core::add_n(r.p + q + i, r.p + q + i, buf, m, cy);
        }
        hi = y[yn - 1] >> (64 - b);
    }
    // the top limb (q + yn): the shifted-out bits and the carry, then upwards
    const unsigned char c1 = machine::addc(0, r.p[q + yn], hi, r.p[q + yn]);
    const unsigned char c2 = machine::addc(0, r.p[q + yn], cy, r.p[q + yn]);
    if ((c1 | c2) && core::add_1(r.p + top, r.n - top, 1)) r.p[r.n++] = 1;
    trim(r);
}
void leaf_batch(hctx &c, uint64_t a, uint64_t b, hval &out) noexcept {
    if (!c.e) {   // the account: the odd power's word and nothing else (the outputs are the caller's)
        return;
    }
    value &d = out.v[D], &t = out.v[T], &cc = out.v[C], &e = out.v[E];
    const uint64_t n2 = c.n * c.n;   // n < 2^32 (gamma.md 8: n about 0.29 digits)
    const uint64_t odd2 = c.odd * c.odd;
    // the first term: (U, D, T, C, E) = (n^2, a, n^2, 1, n^2)
    d.p[0] = a, d.n = 1, d.e2 = 0;
    t.p[0] = n2, t.n = 1, t.e2 = 0;
    cc.p[0] = 1, cc.n = 1, cc.e2 = 0;
    e.p[0] = n2, e.n = 1, e.e2 = 0;
    // U's odd part (odd^(2 len)): a few limbs (a batch of at most 16 terms, odd below 2^16)
    limb uo[66];
    uint64_t un = 1;
    uo[0] = odd2;
    uint64_t len = 1;
    limb tmp[512];
    for (uint64_t k = a + 1; k < b; ++k, ++len) {
        const uint64_t sh = 2 * uint64_t(c.m) * (len + 1);   // U n^2's power of two
        // u2 = U n^2's odd part: uo * odd^2
        limb u2[66];
        uint64_t u2n = un;
        std::memcpy(u2, uo, un * 8);
        if (c.odd > 1) {
            const limb cy = core::mul_1(u2, u2, u2n, odd2);
            if (cy) u2[u2n++] = cy;
        }
        // C' = C k + D
        {
            const limb cy = core::mul_1(cc.p, cc.p, cc.n, k);
            if (cy) cc.p[cc.n++] = cy;
            if (cc.n < d.n) std::memset(cc.p + cc.n, 0, (d.n - cc.n) * 8), cc.n = d.n;
            const limb c2 = core::add_n(cc.p, cc.p, d.p, d.n);
            if (c2 && core::add_1(cc.p + d.n, cc.n - d.n, c2)) cc.p[cc.n++] = 1;
            trim(cc);
        }
        // T' = T k^2 + u2 2^sh (k < 2^32: k^2 a word)
        {
            const limb cy = core::mul_1(t.p, t.p, t.n, limb(k * k));
            if (cy) t.p[t.n++] = cy;
            addshift_into(t, u2, u2n, sh);
        }
        // E' = E k^3 + u2 C' 2^sh
        {
            limb cy = core::mul_1(e.p, e.p, e.n, k);
            if (cy) e.p[e.n++] = cy;
            cy = core::mul_1(e.p, e.p, e.n, limb(u128(k) * k));
            if (cy) e.p[e.n++] = cy;
            // u2 C' (u2 a few limbs)
            uint64_t pn = cc.n + u2n;
            if (u2n == 1) {
                tmp[cc.n] = core::mul_1(tmp, cc.p, cc.n, u2[0]);
                pn = cc.n + 1;
            } else
                core::mul_basecase(tmp, cc.n >= u2n ? cc.p : u2, std::max(cc.n, u2n), cc.n >= u2n ? u2 : cc.p, std::min(cc.n, u2n));
            while (pn && !tmp[pn - 1]) --pn;
            addshift_into(e, tmp, pn, sh);
        }
        // D' = D k; U' = U n^2
        {
            const limb cy = core::mul_1(d.p, d.p, d.n, k);
            if (cy) d.p[d.n++] = cy;
        }
        std::memcpy(uo, u2, u2n * 8), un = u2n;
    }
    // the powers of two of the first term's U (the products' U = n^2 per term: 2^(2m) each) are in T and E already:
    // T and E carry U's twos where they fall; strip the trailing zeros of all four into e2
    for (value *v : {&d, &t, &cc, &e}) {
        uint64_t z = 0;
        while (z < v->n && !v->p[z]) ++z;
        cut_below(*v, v->e2 + int64_t(64 * z));
        if (!v->n) continue;
        const unsigned s = unsigned(__builtin_ctzll(v->p[0]));
        if (s) {
            for (uint64_t i = 0; i + 1 < v->n; ++i) v->p[i] = v->p[i] >> s | v->p[i + 1] << (64 - s);
            v->p[v->n - 1] >>= s;
            v->e2 += s;
            trim(*v);
        }
    }
}

// ---- merges ----

// out = L o R exact (gamma.md 2.2), [a, mid) o [mid, b); out's rooms; the temporaries in the frame, each released
// after its last use (gamma.md 13.4: D; S and X, then T and E_L X; CD, then C and U_L's terms of E)
void merge_exact(hctx &c, uint64_t a, uint64_t mid, hval &L, hval &R, hval &out, unsigned d) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a;
    const uint64_t ush = 2 * uint64_t(c.m) * lenL;   // U_L's power of two
    const uint64_t rd = R.room[D], ld = L.room[D];
    // U_L's odd part: the block's table (depth d)
    value none{};
    uint64_t ur = 0;
    value &u = c.odd > 1 ? upow_of(c, d, lenL, ur) : none;
    // D = D_L D_R
    product(c, out.v[D], out.room[D], L.v[D], ld, R.v[D], rd);
    // X = D_R^3 and S = D_R^2 (S taken last: released after T)
    value X = make(c, 3 * rd);
    const auto ks = c.save();
    value S = make(c, 2 * rd);
    product(c, S, 2 * rd, R.v[D], rd, R.v[D], rd);
    product(c, X, 3 * rd, S, 2 * rd, R.v[D], rd);
    // T = T_L S + U_L T_R
    product(c, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd);
    if (c.odd > 1) {
        const uint64_t yr = R.room[T] + ur;
        value y = make(c, yr);
        product(c, y, yr, R.v[T], R.room[T], u, ur);
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    } else {
        value y = R.v[T];   // T_R itself at U_L's exponent
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    }
    c.restore(ks);
    // E = E_L X + ...
    product(c, out.v[E], out.room[E], L.v[E], L.room[E], X, 3 * rd);
    c.restore(k);
    // CD = C_L D_R; C = CD + D_L C_R
    const uint64_t cdr = L.room[C] + rd;
    value CD = make(c, cdr);
    product(c, CD, cdr, L.v[C], L.room[C], R.v[D], rd);
    if (c.e) std::memcpy(out.v[C].p, CD.p, CD.n * 8), out.v[C].n = CD.n, out.v[C].e2 = CD.e2;
    {
        const auto ky = c.save();
        const uint64_t yr = ld + R.room[C];
        value y = make(c, yr);
        product(c, y, yr, L.v[D], ld, R.v[C], R.room[C]);
        add_at(c, out.v[C], y);
        c.restore(ky);
    }
    // E += U_L (CD T_R + D_L E_R): with U_L's odd part their sum times u, else each at U_L's exponent
    if (c.odd > 1) {
        const uint64_t yr = std::max(cdr + R.room[T], ld + R.room[E]) + 1;
        value y = make(c, yr), z = make(c, ld + R.room[E]);
        product(c, y, yr, CD, cdr, R.v[T], R.room[T]);
        product(c, z, ld + R.room[E], L.v[D], ld, R.v[E], R.room[E]);
        add_at(c, y, z);
        value w = make(c, yr + ur);
        product(c, w, yr + ur, y, yr, u, ur);
        w.e2 += int64_t(ush);
        add_at(c, out.v[E], w);
    } else {
        {
            const auto ky = c.save();
            const uint64_t yr = cdr + R.room[T];
            value y = make(c, yr);
            product(c, y, yr, CD, cdr, R.v[T], R.room[T]);
            y.e2 += int64_t(ush);
            add_at(c, out.v[E], y);
            c.restore(ky);
        }
        const uint64_t zr = ld + R.room[E];
        value z = make(c, zr);
        product(c, z, zr, L.v[D], ld, R.v[E], R.room[E]);
        z.e2 += int64_t(ush);
        add_at(c, out.v[E], z);
    }
    c.restore(k);
}

// ---- the exact tree of a block ----

struct level_rooms {
    rooms4 r[max_depth];
    unsigned depth;   // levels below the root to the leaf batches
};
// the rooms per level of [a, b)'s tree (midpoint cuts): the rightmost node of each level (the largest)
level_rooms block_levels(const hctx &c, uint64_t a, uint64_t b, unsigned leaf) noexcept {
    level_rooms L{};
    uint64_t x = a, y = b;
    unsigned d = 0;
    for (;;) {
        L.r[d] = rooms_of(c.n, x, y);
        if (y - x <= leaf || d + 1 == max_depth) break;
        x = (x + y) / 2, ++d;
    }
    L.depth = d;
    return L;
}

void tree(hctx &c, uint64_t a, uint64_t b, unsigned leaf, const level_rooms &lv, unsigned d, hval &out) noexcept;
struct fork_job {
    const hctx *parent;
    uint64_t x[3];   // a, mid, b
    unsigned leaf, d;
    const level_rooms *lv;
    hval *out[2];
};
void fork_part(void *p, unsigned part, const exec &pe) {
    const fork_job &j = *static_cast<const fork_job *>(p);
    const hctx &P = *j.parent;
    hctx c{&pe, plan::mul_rule{P.rule.tu, pe.team.t ? pe.team.width : 1, false, true}, P.n, P.odd, P.m};
    c.forks = P.forks, c.up = P.up;
    tree(c, j.x[part], j.x[part + 1], j.leaf, *j.lv, j.d + 1, *j.out[part]);
}
void tree(hctx &c, uint64_t a, uint64_t b, unsigned leaf, const level_rooms &lv, unsigned d, hval &out) noexcept {
    if (b - a <= leaf || d == lv.depth) {
        leaf_batch(c, a, b, out);
        return;
    }
    const uint64_t mid = (a + b) / 2;
    const auto k = c.save();
    hval L = make4(c, lv.r[d + 1]), R = make4(c, lv.r[d + 1]);
    const unsigned w = c.rule.threads;
    if (w >= 2 && b - a >= fork_min_terms && d + 1 < fork_depths && c.forks) {
        // a fork: the halves at once on [0, w0) and [w0, w) of the team, each in its own part of the frame
        const unsigned wp[2] = {w / 2, w - w / 2};
        const uint64_t x[3] = {a, mid, b};
        if (!c.e) {   // the parts' accounts on their widths (loaded products), the table's entries the most of them
            uint64_t bytes = 0;
            for (unsigned part = 0; part < 2; ++part) {
                hctx pc{nullptr, plan::mul_rule{c.rule.tu, wp[part], false, true}, c.n, c.odd, c.m};
                pc.cache = c.cache, pc.forks = c.forks, pc.up = c.up;
                hval t{};
                tree(pc, x[part], x[part + 1], leaf, lv, d + 1, t);
                uint64_t &e = c.forks->part_bytes[d + 1][wp[part]];
                e = std::max(e, pc.peak + 64);
                bytes += plan::take_bytes(e);
                c.stack = std::max({c.stack, pc.stack, part_stack});
            }
            c.peak = std::max(c.peak, c.at + bytes);
        } else {
            fork_job j{&c, {x[0], x[1], x[2]}, leaf, d, &lv, {&L, &R}};
            exec_fork(*c.e, wp[0], c.forks->part_bytes[d + 1][wp[0]], c.forks->part_bytes[d + 1][wp[1]], fork_part, &j);
        }
    } else {
        if (c.e) tree(c, a, mid, leaf, lv, d + 1, L);
        tree(c, mid, b, leaf, lv, d + 1, R);   // (the account: the right child, the larger)
    }
    merge_exact(c, a, mid, L, R, out, d);
    c.restore(k);
}

// ---- the chain: blocks from the tail, the tail (D, T, E) truncated (gamma.md 3.3) ----

// tail = block o tail, truncated to w limbs each, in the tail's own rooms (tr limbs): the block's exact values (rooms
// B.room), each of the tail's values overwritten after its last use (D_t after S, X, CD and D; E_t after D_b E_t; T_t
// last). Every product's operands and the powers of D_t cut to their top w + 2 limbs first (positive values: relative
// errors below 2^-64(w + 1) each, against the window's 2^-64(w - 1)), so no product is longer than (w + 2) + (w + 2).
void merge_chain(hctx &c, uint64_t a, uint64_t mid, hval &B, value *tl, uint64_t tr, uint64_t w, value &u,
                 uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a, ush = 2 * uint64_t(c.m) * lenL, wk = w + 2;
    if (c.odd > 1 && ur > wk) keep_top(u, wk), ur = wk;   // U_b: the same cut
    value &Dt = tl[0], &Tt = tl[1], &Et = tl[2];
    // the block's values cut (D_b and C_b multiply the tail's values only: the same cut)
    const uint64_t bd = std::min(B.room[D], wk), bt = std::min(B.room[T], wk), bc = std::min(B.room[C], wk),
                   be = std::min(B.room[E], wk);
    for (unsigned x : {D, T, C, E}) keep_top(B.v[x], wk);
    const uint64_t dt = std::min(tr, wk);
    keep_top(Dt, wk), keep_top(Tt, wk), keep_top(Et, wk);
    // dst = x + y within the top w + 2 limbs of their sum, then w (x and y destroyed; y may be dst's own value)
    auto windowed = [&](value &x, value &y, value &dst) {
        if (c.e) {
            const int64_t top = std::max(top_of(x), top_of(y)), floor = top - int64_t(64 * (w + 2));
            cut_below(x, floor), cut_below(y, floor);
        }
        add_into(c, x, y);
        keep_top(x, w);
        if (c.e) std::memcpy(dst.p, x.p, x.n * 8), dst.n = x.n, dst.e2 = x.e2;
    };
    // S = D_t^2 (until T), then X = S D_t and CD = C_b D_t (until E), each cut to w + 2
    value S = make(c, 2 * dt);
    product(c, S, 2 * dt, Dt, dt, Dt, dt);
    keep_top(S, wk);
    const auto ks = c.save();
    value X = make(c, wk + dt), CD = make(c, bc + dt);
    product(c, X, wk + dt, S, wk, Dt, dt);
    keep_top(X, wk);
    product(c, CD, bc + dt, B.v[C], bc, Dt, dt);
    keep_top(CD, wk);
    // D = D_b D_t: D_t's last use
    {
        const auto kp = c.save();
        const uint64_t r = bd + dt;
        value p = make(c, r);
        product(c, p, r, B.v[D], bd, Dt, dt);
        keep_top(p, w);
        if (c.e) std::memcpy(Dt.p, p.p, p.n * 8), Dt.n = p.n, Dt.e2 = p.e2;
        c.restore(kp);
    }
    // E = E_b X + U_b (C_b D_t T_t + D_b E_t): E_t's last use
    {
        const uint64_t yr = std::max(wk, bd) + dt + 4;
        value y = make(c, yr), z = make(c, yr);
        product(c, y, yr, CD, wk, Tt, dt);
        product(c, z, yr, B.v[D], bd, Et, dt);
        {   // y + z within the window of their own top (their sum's), then times U_b
            if (c.e) {
                const int64_t top = std::max(top_of(y), top_of(z)), floor = top - int64_t(64 * (w + 2));
                cut_below(y, floor), cut_below(z, floor);
            }
            add_into(c, y, z);
        }
        if (c.odd > 1) {
            value v = make(c, yr + ur);
            product(c, v, yr + ur, y, yr, u, ur);
            if (c.e) std::memcpy(y.p, v.p, v.n * 8), y.n = v.n, y.e2 = v.e2;
        }
        y.e2 += int64_t(ush);
        const uint64_t xr = be + wk + 4;
        value x = make(c, std::max(xr, w + 4));
        product(c, x, std::max(xr, w + 4), B.v[E], be, X, wk);
        windowed(x, y, Et);
    }
    c.restore(ks);
    // T = T_b S + U_b T_t: T_t's last use (T_t itself the second term: in its room, tr >= w + 4)
    {
        const uint64_t xr = bt + wk + 4;
        value x = make(c, std::max(xr, w + 4));
        product(c, x, std::max(xr, w + 4), B.v[T], bt, S, wk);
        if (c.odd > 1) {
            const uint64_t yr = dt + ur + 4;
            value y = make(c, yr);
            product(c, y, yr, Tt, dt, u, ur);
            y.e2 += int64_t(ush);
            windowed(x, y, Tt);
        } else {
            value y = Tt;
            y.e2 += int64_t(ush);
            windowed(x, y, Tt);
        }
    }
    c.restore(k);
}

void run(hctx &c, const harmonic_plan &p, harmonic_value *res) noexcept {
    uint64_t wmax = 0;
    for (unsigned i = 0; i < p.blocks; ++i) wmax = std::max(wmax, p.keep[i]);
    const uint64_t tr = wmax + 4;
    // the tail (D, T, E): each chain merge overwrites it in place
    value tails[3];
    for (value &v : tails) v = make(c, tr);
    // the forks' table and, for a run on a team, the cache of its accounts (in the frame)
    const bool forked = c.rule.threads >= 2;
    fork_table *ft = nullptr, account_table;
    slot_cache *cache = c.cache;
    if (forked) {
        ft = reinterpret_cast<fork_table *>(c.take((sizeof(fork_table) + 7) / 8));
        limb *cp = c.take((sizeof(slot_cache) + 7) / 8);
        if (c.e) {
            cache = reinterpret_cast<slot_cache *>(cp);
            for (auto &x : cache->e) x = slot_cache::entry{};
        } else {
            ft = &account_table;
        }
    }
    for (unsigned i = p.blocks; i-- > 0;) {
        const uint64_t a = p.cut[i], b = p.cut[i + 1];
        const auto k = c.save();
        const level_rooms lv = block_levels(c, a, b, p.leaf);
        hval B = make4(c, lv.r[0]);
        // the odd powers: the tree's per level, the chain's U_b = odd^(2 (b - a))
        upow_table ut;
        value ub{};
        uint64_t ubr = 0;
        if (c.odd > 1) {
            upow_build(c, a, b, lv.depth, ut);
            c.up = &ut;
            if (i + 1 < p.blocks) {
                ubr = u_room(c.odd, b - a), ub = make(c, ubr);
                odd_power(c, ub, ubr, c.odd, b - a);
            }
        }
        if (forked) {   // the block's forks: its account at the run's width fills the table (the account: its own)
            fork_table *t = ft;
            std::memset(t, 0, sizeof(fork_table));
            if (c.e) {
                hctx ac{nullptr, c.rule, c.n, c.odd, c.m};
                ac.cache = cache, ac.forks = t, ac.up = c.up;
                hval tmp{};
                tree(ac, a, b, p.leaf, lv, 0, tmp);
            }
            c.forks = t;
        }
        tree(c, a, b, p.leaf, lv, 0, B);
        c.forks = nullptr;
        if (i + 1 == p.blocks) {   // the last block: its values, truncated
            for (unsigned x = 0; x < 3; ++x) {
                value &src = B.v[x == 0 ? D : x == 1 ? T : E];
                keep_top(src, p.keep[i]);
                if (c.e) std::memcpy(tails[x].p, src.p, src.n * 8), tails[x].n = src.n, tails[x].e2 = src.e2;
            }
        } else {
            merge_chain(c, a, b, B, tails, tr, p.keep[i], ub, ubr);
        }
        c.up = nullptr;
        c.restore(k);
    }
    if (res && c.e) {
        value *outs[3] = {&res->d, &res->t, &res->e};
        for (unsigned x = 0; x < 3; ++x) {
            const value &v = tails[x];
            SBN4_INVARIANT(v.n <= p.room[x], "harmonic: the root within its rooms");
            std::memcpy(outs[x]->p, v.p, v.n * 8);
            outs[x]->n = v.n, outs[x]->e2 = v.e2, outs[x]->neg = 0;
        }
    }
}

status unsupported() noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = series_limit_terms;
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
    p = harmonic_plan{};
    if (n < 1 || n >= (uint64_t(1) << 31) || terms < 2 || terms >= (uint64_t(1) << 40) || !(bits >= 64)) return unsupported();
    p.n = n, p.m = unsigned(__builtin_ctzll(n)), p.odd = n >> p.m, p.terms = terms, p.bits = bits;
    // n = odd 2^m: the odd part a word's square (the leaf batches' powers, upow), k^2 a word (the leaves)
    if (p.odd >= (uint64_t(1) << 16) || terms >= (uint64_t(1) << 32)) return unsupported();
    p.threads = std::max(lim.threads, 1u);
    p.leaf = 16;
    // the blocks from the tail: each the longest whose exact T stays within the limbs kept at its start, and at least
    // the switches' floor per rank (gamma.md 4.3)
    const double margin = 3 + std::log2(double(harmonic_max_blocks));
    auto keep_at = [&](uint64_t a) {
        const double need = bits + share_log2(n, a) + margin;
        return std::max<uint64_t>(2, uint64_t(std::ceil(std::max(need, 0.0) / 64)) + 2);
    };
    uint64_t floor_limbs = std::max<uint64_t>(sw.block_min_limbs, 1) * p.threads;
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
            return tl <= std::max(keep_at(a), floor_limbs);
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
    // the account
    static_assert(sizeof(slot_cache) < 65536, "the account's cache on the stack");
    slot_cache cache;
    hctx c{nullptr, plan::mul_rule{&plan::default_tuning(), p.threads, false}, n, p.odd, p.m};
    c.cache = &cache;
    run(c, p, nullptr);
    p.frame_bytes = c.peak + 4096;
    p.worker_stack_bytes = c.stack;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) {
        status s;
        s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = p.frame_bytes, s.limit = lim.memory_bytes;
        return s;
    }
    return ok_status();
}

void harmonic_execute(const harmonic_plan &p, const exec &e, harmonic_value &out) noexcept {
    frame_scope scope(e.stack);
    hctx c{&e, plan::mul_rule{&plan::default_tuning(), p.threads, false}, p.n, p.odd, p.m};
    run(c, p, &out);
}

}  // namespace sbn4::series
