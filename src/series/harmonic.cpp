// SPDX-License-Identifier: LGPL-3.0-or-later
// Brent-McMillan's A and B by the harmonic binary splitting (series/harmonic.hpp; docs/design/gamma.md 2-4).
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
#include "plan/slot.hpp"
#include "plan/spectrum.hpp"
#include "series/cancel/cancel.hpp"
#include "series/facts.hpp"
#include "team/exec.hpp"
#include <algorithm>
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
    return double(odd_primes_upto(std::min(P0, len))) * (std::log2(double(y)) + 1e-9) + 1;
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
    const uint64_t top = std::min<uint64_t>(std::max<uint64_t>(n > 0 ? n - 1 : 0, a), b - 1);
    for (uint64_t k : {top > a ? top - 1 : top, top, top + 1 < b ? top + 1 : top})
        g = std::max(g, 2 * ln * double(k - a + 1) + 2 * lgsum(k + 1, b));
    r.t = std::log2(double(b - a)) + g + 2;
    r.m = P0 ? std::max(1.0, r.d - excess_lo(b - a - 1, b, P0)) : 0;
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
        if (stack_max) *stack_max = std::max(*stack_max, s);
    }
    fork_plan *pscratch = nullptr;           // the account's forked blocks' plan (a run's in the frame)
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

// ---- shared transforms (gamma.md 13.4 item 4) ----
// r0 = a0 b and r1 = a1 b with b's spectrum stored once: PQ16 on one rank (the route's shape of the longer product,
// each application on it; a fold on its ring as the route's), as the engine's hyper merge (bsplit.md, the stored
// spectra: alone on one rank 0.86 of the two products); NTT48 and teams run the products (bandwidth-bound there).
struct pair_plan {
    plan::spectrum_plan sp{};
    uint64_t bytes = 0;
};
bool pair_of(const hctx &c, uint64_t an0, uint64_t an1, uint64_t bn, pair_plan &s) noexcept {
    s = pair_plan{};
    if (c.rule.threads > 1) return false;
    const uint64_t an = std::max(an0, an1), hi = std::max(an, bn), lo = std::min({an0, an1, bn});
    if (lo <= 8 || plan::mul_inline_s(hi, std::min(an, bn), c.rule.tu == &plan::default_tuning())) return false;
    core::pq16_shape shape{};
    plan::ntt48_plan q{};
    const plan::mul_tier t = plan::mul_rule_route(hi, std::min(an, bn), c.rule, shape, q);
    if (t != plan::mul_tier::pq16 && t != plan::mul_tier::pq16_fold) return false;
    const plan::spectrum_use uses[2] = {{an0, bn, plan::spectrum_mode::linear}, {an1, bn, plan::spectrum_mode::linear}};
    if (!plan::spectrum_query_on(shape, uses, 2, s.sp, *c.rule.tu, 1).ok()) return false;
    s.bytes = (s.sp.table_bytes + 63) / 64 * 64 + (s.sp.spectrum_bytes + 63) / 64 * 64 +
              std::max(s.sp.forward_bytes, s.sp.apply_bytes) + 4 * 64;
    return true;
}
// The pair where it runs (true); the account (no exec) quotes it at the rooms and returns false (the products' account
// follows: a run takes either). A run takes it where the plan at its operands' sizes fits that quote and the outputs'
// rooms hold an + bn limbs.
bool shared_pair(hctx &c, value &r0, uint64_t r0r, value &a0, uint64_t a0r, value &r1, uint64_t r1r, value &a1,
                 uint64_t a1r, value &b, uint64_t br) noexcept {
    if (!c.shared) return false;
    pair_plan bound;
    if (!pair_of(c, a0r, a1r, br, bound)) return false;
    if (!c.e) {
        c.peak = std::max(c.peak, c.at + bound.bytes);
        return false;
    }
    if (!a0.n || !a1.n || !b.n || a0.n + b.n > r0r || a1.n + b.n > r1r) return false;
    pair_plan s;
    if (!pair_of(c, a0.n, a1.n, b.n, s) || s.bytes > bound.bytes || s.bytes > c.e->stack.room()) return false;
    const auto k = c.save();
    const void *tables = plan::spectrum_tables(s.sp, c.e->stack);
    void *spec = c.e->stack.take(size_t(s.sp.spectrum_bytes), 64);
    plan::spectrum_forward(s.sp, tables, *c.e, spec, b.p, b.n);
    plan::spectrum_apply(s.sp, tables, *c.e, r0.p, a0.p, a0.n, spec, b.p, b.n, plan::spectrum_mode::linear, *c.rule.tu);
    plan::spectrum_apply(s.sp, tables, *c.e, r1.p, a1.p, a1.n, spec, b.p, b.n, plan::spectrum_mode::linear, *c.rule.tu);
    r0.n = a0.n + b.n, r0.e2 = a0.e2 + b.e2, r0.neg = 0;
    r1.n = a1.n + b.n, r1.e2 = a1.e2 + b.e2, r1.neg = 0;
    trim(r0), trim(r1);
    c.restore(k);
    return true;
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

// ---- the lcm's exact divisions (gamma.md 13.4 item 5) ----

// q = a / g exactly (g odd, gn limbs, dividing a): q's room qr >= a's limbs; a unchanged. Hensel from the bottom: g of at
// most core::bdiv_u52_bn limbs by the u52 digit-serial kernel (linear in a), else by blocks of gn limbs, each the low
// limbs times g^-1 mod B^gn (a short product) and the block's product with g taken off the rest (linear in a too, against
// Newton's O(M(a)) of plan::bdiv_q whatever gn).
void div_exact(hctx &c, value &q, uint64_t qr, const value &a, uint64_t ar, const limb *g, uint64_t gn) noexcept {
    const auto k = c.save();
    const bool small = gn <= core::bdiv_u52_bn;
    limb *r = c.take(small ? 0 : ar);   // the running remainder (small: in q itself)
    if (!c.e) {
        if (!small) {
            c.take(gn);   // g^-1 mod B^gn
            const auto kb = c.save();
            const plan::mul_need bi{plan::binvert_bytes(gn, gn, c.rule), 1, 0};
            c.peak = std::max(c.peak, c.at + bi.frame);
            limb *pr = c.take(2 * gn);   // a block's product
            (void)pr;
            const plan::mul_need lo = plan::mullo_need(gn, gn, gn, false, c.rule), mu = plan::mul_need_of(gn, gn, false, c.rule);
            c.peak = std::max(c.peak, c.at + std::max(lo.frame, mu.frame));
            c.stack = std::max({c.stack, lo.stack, mu.stack});
            c.restore(kb);
        }
        c.restore(k);
        return;
    }
    SBN4_INVARIANT(a.n <= ar && a.n <= qr && gn >= 1 && (g[0] & 1), "harmonic: an exact division within its rooms");
    q.e2 = a.e2, q.neg = 0;
    if (!a.n) {
        q.n = 0, q.e2 = 0;
        c.restore(k);
        return;
    }
    const uint64_t an = a.n;
    if (small) {
        std::memcpy(q.p, a.p, an * 8);
        core::bdiv_q_u52(q.p, an, g, gn);
        q.n = an;
        trim(q);
        c.restore(k);
        return;
    }
    SBN4_INVARIANT(an >= gn, "harmonic: a dividend at least its divisor");
    const uint64_t qn = an - gn + 1;
    std::memcpy(r, a.p, an * 8);
    limb *ginv = c.take(gn);
    plan::binvert(*c.e, ginv, g, gn, gn, c.rule);
    limb *pr = c.take(2 * gn);
    for (uint64_t i = 0; i < qn; i += gn) {
        const uint64_t kk = std::min(gn, qn - i);
        plan::mullo(*c.e, q.p + i, r + i, kk, ginv, kk, kk, false, c.rule);   // the block: r's low limbs g^-1
        if (i + kk >= qn) break;
        // r -= q_i g B^i: the limbs from i + kk below qn (the rest only checks: exact)
        plan::mul_by_rule(*c.e, pr, g, gn, q.p + i, kk, false, c.rule);
        const uint64_t top = std::min(qn, i + kk + gn), m = top - (i + kk);
        const limb bw = core::sub_n(r + i + kk, r + i + kk, pr + kk, m);
        if (bw && top < qn) core::sub_1(r + top, qn - top, bw);
    }
    q.n = qn;
    trim(q);
    c.restore(k);
}

// g = prod over the odd primes p <= min(P0, b - a) of p^min(e_L, e_R) for the halves' lcm exponents (M_L's and M_R's:
// both exact) into gp (room gr limbs, a bound by gbits_hi); its limbs. First a pass over the primes counting each half's
// multiples by floor(x / p) = floor(x (1 / p) + 2^-17) (x < 2^32, p < 2^16: the product's error below 2^-20, a quotient's
// fraction 0 or at least 2^-16; no branches: vectorized), then the flagged ones' higher powers (an interval of q terms
// holds a multiple of q: only powers above the shorter half's length are counted). The prime powers (each below 2^32)
// packed into words, the words multiplied as a binary counter: the top two runs of one level merged, so the runs stay
// a compact stack of O(log) entries whose limbs never exceed the words'.
// g of a merge of at most 64 terms: the odd primes to 61, constant divisors (g below 2^81: at most the odd part of
// lcm(1 .. 32), 4.6e12, times each prime of (32, 64) once, 2.4e11)
template <uint64_t... P> u128 lcm_g_short(uint64_t lim, uint64_t a, uint64_t mid, uint64_t b) noexcept {
    const uint64_t shorter = std::min(mid - a, b - mid);
    u128 g = 1;
    auto one = [&](auto pc) {
        constexpr uint64_t p = decltype(pc)::value;
        if (p > lim) return;
        if (!((mid - 1) / p > (a - 1) / p && (b - 1) / p > (mid - 1) / p)) return;
        uint64_t pm = p;
        for (uint64_t q = p * p; q < b; q *= p) {
            if (q > shorter && !((mid - 1) / q > (a - 1) / q && (b - 1) / q > (mid - 1) / q)) break;
            pm = q;
            if (q > (b - 1) / p) break;
        }
        g *= pm;
    };
    (one(std::integral_constant<uint64_t, P>{}), ...);
    return g;
}
uint64_t lcm_g(hctx &c, limb *gp, uint64_t gr, uint64_t a, uint64_t mid, uint64_t b) noexcept {
    const uint64_t lim = std::min<uint64_t>(c.lcm, b - a), np = odd_primes_upto(lim), wn = np + 2;
    if (b - a <= 64 && gr >= 2) {
        if (!c.e) return 0;
        const u128 g = lcm_g_short<3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61>(lim, a, mid, b);
        gp[0] = limb(g), gp[1] = limb(g >> 64);
        return gp[1] ? 2 : 1;
    }
    const auto k = c.save();
    limb *buf = c.take(wn), *tmp = c.take(wn);
    uint8_t *flag = reinterpret_cast<uint8_t *>(c.take((np + 7) / 8 + 1));
    if (!c.e) {   // the account: the runs, a product's frame at most
        c.peak = std::max(c.peak, c.at + plan::mul_need_of(wn, wn, false, c.rule).frame);
        c.restore(k);
        return 0;
    }
    const double xa = double(a - 1), xm = double(mid - 1), xb = double(b - 1);
    for (uint64_t i = 0; i < np; ++i) {
        const double r = 1.0 / double(odd_primes.p[i]), d = 0x1p-17;
        const double fa = std::floor(xa * r + d), fm = std::floor(xm * r + d), fb = std::floor(xb * r + d);
        flag[i] = (fm > fa) & (fb > fm);
    }
    struct run_t {
        uint64_t off, n;
        unsigned level;
    } st[64];
    unsigned sp = 0;
    uint64_t end = 0;
    auto merge_top = [&] {
        const run_t x = st[sp - 2], y = st[sp - 1];
        const limb *xp = buf + x.off, *yp = buf + y.off;
        if (x.n >= y.n) plan::mul_by_rule(*c.e, tmp, xp, x.n, yp, y.n, false, c.rule);
        else plan::mul_by_rule(*c.e, tmp, yp, y.n, xp, x.n, false, c.rule);
        uint64_t rn = x.n + y.n;
        while (rn > 1 && !tmp[rn - 1]) --rn;
        std::memcpy(buf + x.off, tmp, rn * 8);
        st[sp - 2] = {x.off, rn, x.level + 1};
        --sp;
        end = x.off + rn;
    };
    auto push = [&](limb w) {
        buf[end] = w;
        st[sp++] = {end, 1, 0};
        ++end;
        while (sp >= 2 && st[sp - 1].level == st[sp - 2].level) merge_top();
    };
    const uint64_t shorter = std::min(mid - a, b - mid);
    limb acc = 1;
    for (uint64_t i = 0; i < np; ++i) {
        if (!flag[i]) continue;
        const uint64_t p = odd_primes.p[i];
        uint64_t pm = p;   // p^m, m = min(e_L, e_R) >= 1
        for (uint64_t q = p * p; q < b; q *= p) {
            if (q > shorter) {   // counted: both halves need a multiple of q (q < 2^16: as the first pass)
                bool l, r;
                if (q < (1u << 16)) {
                    const double rq = 1.0 / double(q), d = 0x1p-17;
                    const double fa = std::floor(xa * rq + d), fm = std::floor(xm * rq + d), fb = std::floor(xb * rq + d);
                    l = fm > fa, r = fb > fm;
                } else {
                    l = (mid - 1) / q > (a - 1) / q, r = (b - 1) / q > (mid - 1) / q;
                }
                if (!(l && r)) break;
            }
            pm = q;
            if (q > (b - 1) / p) break;
        }
        const u128 x = u128(acc) * pm;
        if (x >> 64) push(acc), acc = pm;
        else acc = limb(x);
    }
    push(acc);
    while (sp >= 2) merge_top();
    const uint64_t gn = st[0].n;
    SBN4_INVARIANT(gn <= gr && end <= wn, "harmonic: g within its room");
    std::memcpy(gp, buf, gn * 8);
    c.restore(k);
    return gn;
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
    if (yn <= 32) {   // short (the leaf batches' words): one scalar pass
        limb prev = 0;
        unsigned char cy = 0;
        for (uint64_t i = 0; i <= yn; ++i) {
            const limb cur = i < yn ? y[i] : 0;
            cy = machine::addc(cy, r.p[q + i], b ? (cur << b | prev >> (64 - b)) : cur, r.p[q + i]);
            prev = cur;
        }
        if (cy && core::add_1(r.p + top, r.n - top, 1)) r.p[r.n++] = 1;
        trim(r);
        return;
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
// K *= p^(sum - max) of v_p over [a, b) (the batch's multiples of p only): constant divisors (multiplications) for the
// primes a 16-term batch repeats, a generic one past them
inline void leaf_excess_p(uint64_t p, uint64_t a, uint64_t b, u128 &K) noexcept {
    uint64_t sum = 0, mx = 0;
    for (uint64_t k = a + (p - a % p) % p; k < b; k += p) {
        uint64_t v = 1, x = k / p;
        while (x % p == 0) x /= p, ++v;
        sum += v, mx = std::max(mx, v);
    }
    for (uint64_t j = mx; j < sum; ++j) K *= p;
}
template <uint64_t... P> inline void leaf_excess(uint64_t a, uint64_t b, u128 &K) noexcept {
    auto one = [&](auto pc) {
        constexpr uint64_t p = decltype(pc)::value;
        if (p >= b - a) return;
        uint64_t sum = 0, mx = 0;
        for (uint64_t k = a + (p - a % p) % p; k < b; k += p) {
            uint64_t v = 1, x = k / p;
            while (x % p == 0) x /= p, ++v;
            sum += v, mx = std::max(mx, v);
        }
        for (uint64_t j = mx; j < sum; ++j) K *= p;
    };
    (one(std::integral_constant<uint64_t, P>{}), ...);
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
    if (!c.lcm) return;
    // the lcm's form (gamma.md 13.4 item 5): M = D / K, C / K, E / K for K the odd primes' excess over the batch's lcm
    // (only primes below its length repeat: 3 .. 13 for 16 terms, K below 2^42 there)
    u128 K = 1;
    if (c.lcm >= 13) leaf_excess<3, 5, 7, 11, 13>(a, b, K);
    for (unsigned i = 5; i < odd_prime_count && odd_primes.p[i] < b - a && odd_primes.p[i] <= c.lcm; ++i)
        leaf_excess_p(odd_primes.p[i], a, b, K);   // (longer batches: a generic divisor)
    if (c.lcm < 13)
        for (unsigned i = 0; i < 5 && odd_primes.p[i] < b - a && odd_primes.p[i] <= c.lcm; ++i)
            leaf_excess_p(odd_primes.p[i], a, b, K);
    SBN4_INVARIANT(!(K >> 64), "harmonic: a leaf batch's excess a word");
    value &mm = out.v[M];
    std::memcpy(mm.p, d.p, d.n * 8), mm.n = d.n, mm.e2 = d.e2, mm.neg = 0;
    if (K == 1) return;
    const limb k1 = limb(K);
    limb *vs[3] = {mm.p, cc.p, e.p};
    uint64_t vn[3] = {mm.n, cc.n, e.n};
    cancel_div_many(vs, vn, 3, &k1, 1);
    mm.n = vn[0], cc.n = vn[1], e.n = vn[2];
    trim(mm), trim(cc), trim(e);
}

// ---- merges ----

// out = L o R exact (gamma.md 2.2), [a, mid) o [mid, b); out's rooms; the temporaries in the frame, each released
// after its last use (gamma.md 13.4: D; S and X, then T and E_L X; CD, then C and U_L's terms of E)
// u: U_L's odd part odd^(2 (mid - a)) in a room of ur limbs (n's odd part above 1)
void merge_exact(hctx &c, uint64_t a, uint64_t mid, hval &L, hval &R, hval &out, value &u, uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a;
    const uint64_t ush = 2 * uint64_t(c.m) * lenL;   // U_L's power of two
    const uint64_t rd = R.room[D], ld = L.room[D];
    // X = D_R^3 and S = D_R^2 (S taken last: released after T)
    value X = make(c, 3 * rd);
    const auto ks = c.save();
    value S = make(c, 2 * rd);
    product(c, S, 2 * rd, R.v[D], rd, R.v[D], rd);
    // X = D_R S and T = T_L S (a pair on S's spectrum where it runs) + U_L T_R
    if (!shared_pair(c, X, 3 * rd, R.v[D], rd, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd)) {
        product(c, X, 3 * rd, S, 2 * rd, R.v[D], rd);
        product(c, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd);
    }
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
    // D = D_L D_R and CD = C_L D_R (a pair on D_R's spectrum where it runs); C = CD + D_L C_R
    const uint64_t cdr = L.room[C] + rd;
    value CD = make(c, cdr);
    if (!shared_pair(c, out.v[D], out.room[D], L.v[D], ld, CD, cdr, L.v[C], L.room[C], R.v[D], rd)) {
        product(c, out.v[D], out.room[D], L.v[D], ld, R.v[D], rd);
        product(c, CD, cdr, L.v[C], L.room[C], R.v[D], rd);
    }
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

// v /= g in place (room vr; v dead as itself after: a child's M): nothing where g = 1; to 32 limbs the cancellation's
// kernels (series/cancel.hpp: a 64-bit schoolbook in registers to 8 limbs, IFMA's to 32); longer g by blocks into a
// copy (div_exact). gr: g's room (the account's length).
void div_in_place(hctx &c, value &v, uint64_t vr, const limb *g, uint64_t gn, uint64_t gr) noexcept {
    if (!c.e) {   // the account: the block path's frame at g's room (the run's g at most that)
        if (gr > core::bdiv_u52_bn) {
            const auto k = c.save();
            value q = make(c, vr);
            div_exact(c, q, vr, v, vr, g, gr);
            c.restore(k);
        }
        return;
    }
    if ((gn == 1 && g[0] == 1) || !v.n) return;
    if (gn <= core::bdiv_u52_bn) {
        v.n = cancel_div(v.p, v.n, g, gn);
        trim(v);
        return;
    }
    const auto k = c.save();
    value q = make(c, vr);
    div_exact(c, q, vr, v, vr, g, gn);
    std::memcpy(v.p, q.p, q.n * 8), v.n = q.n;
    c.restore(k);
}

// out = L o R exact with the lcm (gamma.md 13.4 item 5): g from the halves' lcm exponents, A_R = M_R / g, A_L = M_L / g,
//   D = D_L D_R   T = T_L D_R^2 + U_L T_R   M = M_L A_R   C = C_L A_R + C_R A_L
//   E = E_L D_R^2 A_R + U_L (C_L A_R T_R + A_L E_R)
// (M = M_L M_R / g, and M / M_L = A_R, M / M_R = A_L carry each half's normalization over); the temporaries released after
// their last use as merge_exact's
void merge_lcm(hctx &c, uint64_t a, uint64_t mid, uint64_t b, hval &L, hval &R, hval &out, value &u, uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a;
    const uint64_t ush = 2 * uint64_t(c.m) * lenL;   // U_L's power of two
    const uint64_t rd = R.room[D], ld = L.room[D], rm = R.room[M], lm = L.room[M];
    // g, then A_R = M_R / g in M_R's room (M_R's last use); A_L = M_L / g in M_L's after M = M_L A_R
    const uint64_t gr = limbs_of(gbits_hi(b - a, b, c.lcm));
    limb *gp = c.take(gr);
    const uint64_t gn = lcm_g(c, gp, gr, a, mid, b);
    value &AR = R.v[M], &AL = L.v[M];
    div_in_place(c, AR, rm, gp, gn, gr);
    const auto ka = c.save();
    // D = D_L D_R
    product(c, out.v[D], out.room[D], L.v[D], ld, R.v[D], rd);
    // X = D_R^2 A_R and S = D_R^2 (S taken last: released after T)
    const uint64_t xr = 2 * rd + rm;
    value X = make(c, xr);
    const auto ks = c.save();
    value S = make(c, 2 * rd);
    product(c, S, 2 * rd, R.v[D], rd, R.v[D], rd);
    product(c, X, xr, S, 2 * rd, AR, rm);
    // T = T_L S + U_L T_R
    product(c, out.v[T], out.room[T], L.v[T], L.room[T], S, 2 * rd);
    if (c.odd > 1) {
        const uint64_t yr = R.room[T] + ur;
        value y = make(c, yr);
        product(c, y, yr, R.v[T], R.room[T], u, ur);
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    } else {
        value y = R.v[T];
        y.e2 += int64_t(ush);
        add_at(c, out.v[T], y);
    }
    c.restore(ks);
    // E = E_L X + ...
    product(c, out.v[E], out.room[E], L.v[E], L.room[E], X, xr);
    c.restore(ka);
    // M = M_L A_R and CA = C_L A_R (a pair on A_R's spectrum where it runs), then A_L; C = CA + C_R A_L
    const uint64_t car = L.room[C] + rm;
    value CA = make(c, car);
    if (!shared_pair(c, out.v[M], out.room[M], L.v[M], lm, CA, car, L.v[C], L.room[C], AR, rm)) {
        product(c, out.v[M], out.room[M], L.v[M], lm, AR, rm);
        product(c, CA, car, L.v[C], L.room[C], AR, rm);
    }
    div_in_place(c, AL, lm, gp, gn, gr);
    if (c.e) std::memcpy(out.v[C].p, CA.p, CA.n * 8), out.v[C].n = CA.n, out.v[C].e2 = CA.e2;
    {
        const auto ky = c.save();
        const uint64_t yr = lm + R.room[C];
        value y = make(c, yr);
        product(c, y, yr, AL, lm, R.v[C], R.room[C]);
        add_at(c, out.v[C], y);
        c.restore(ky);
    }
    // E += U_L (CA T_R + A_L E_R): with U_L's odd part their sum times u, else each at U_L's exponent
    if (c.odd > 1) {
        const uint64_t yr = std::max(car + R.room[T], lm + R.room[E]) + 1;
        value y = make(c, yr), z = make(c, lm + R.room[E]);
        product(c, y, yr, CA, car, R.v[T], R.room[T]);
        product(c, z, lm + R.room[E], AL, lm, R.v[E], R.room[E]);
        add_at(c, y, z);
        value w = make(c, yr + ur);
        product(c, w, yr + ur, y, yr, u, ur);
        w.e2 += int64_t(ush);
        add_at(c, out.v[E], w);
    } else {
        {
            const auto ky = c.save();
            const uint64_t yr = car + R.room[T];
            value y = make(c, yr);
            product(c, y, yr, CA, car, R.v[T], R.room[T]);
            y.e2 += int64_t(ush);
            add_at(c, out.v[E], y);
            c.restore(ky);
        }
        const uint64_t zr = lm + R.room[E];
        value z = make(c, zr);
        product(c, z, zr, AL, lm, R.v[E], R.room[E]);
        z.e2 += int64_t(ush);
        add_at(c, out.v[E], z);
    }
    c.restore(k);
}
// the merge of the context's normalization
void merge_node(hctx &c, uint64_t a, uint64_t mid, uint64_t b, hval &L, hval &R, hval &out, value &u, uint64_t ur) noexcept {
    if (c.lcm) merge_lcm(c, a, mid, b, L, R, out, u, ur);
    else merge_exact(c, a, mid, L, R, out, u, ur);
}

// ---- the exact tree of a block ----

struct level_rooms {
    rooms5 r[max_depth];
    unsigned depth;   // levels below the root to the leaf batches
};
// the rooms per level of [a, b)'s tree (midpoint cuts): the rightmost node of each level (the largest)
level_rooms block_levels(const hctx &c, uint64_t a, uint64_t b, unsigned leaf) noexcept {
    level_rooms L{};
    uint64_t x = a, y = b;
    unsigned d = 0;
    for (;;) {
        L.r[d] = rooms_of(c.n, x, y, c.lcm);
        if (y - x <= leaf || d + 1 == max_depth) break;
        x = (x + y) / 2, ++d;
    }
    L.depth = d;
    return L;
}

void tree(hctx &c, uint64_t a, uint64_t b, unsigned leaf, const level_rooms &lv, unsigned d, hval &out) noexcept {
    if (b - a <= leaf || d == lv.depth) {
        leaf_batch(c, a, b, out);
        return;
    }
    const uint64_t mid = (a + b) / 2;
    const auto k = c.save();
    hval L = make4(c, lv.r[d + 1]), R = make4(c, lv.r[d + 1]);
    if (c.e) tree(c, a, mid, leaf, lv, d + 1, L);
    tree(c, mid, b, leaf, lv, d + 1, R);   // (the account: the right child, the larger)
    value none{};
    uint64_t ur = 0;
    value &u = c.odd > 1 ? upow_of(c, d, mid - a, ur) : none;
    merge_node(c, a, mid, b, L, R, out, u, ur);
    c.restore(k);
}

// ---- a block on a team (gamma.md 13.4 items 2 and 3) ----
// The block's top nodes fork onto halves of the team down to single ranks while a node has fork_min_terms: the fork
// tree, whose leaves (parts) run the serial tree on their ranks. Each node's output lies in the region of its depth's
// parity, in its leaves' columns: two nodes of one parity overlap only where one holds the other, and the inner one is
// consumed (by its parent, of the other parity) before the outer one is written. The parts' frames and the fork
// nodes' merges lie in the work region, a node's area holding its children's areas or its merge's frame (its children
// are done by then). No level's L and R rooms are held while the parts run (13.3).
// The cuts: a node's two subtrees take equal predicted times, the cost of [x, y) (its root's T and E bits by the
// bounds, times log2 of its terms) over the summed speeds of each half's ranks (each part's cost per second and rank
// on the blocks before; equal at first and in the query's account), within [0.35, 0.65] of the node (13.2: on this
// host's balanced power mode the second CCD ran at 0.80 of the first's clock under sustained load).
constexpr unsigned fork_depths = 8;
constexpr uint64_t fork_min_terms = 2048;
constexpr uint64_t part_stack = 128 << 10;   // a part's leader on a worker's stack: the recursion, leaf batches
constexpr unsigned fork_max_nodes = 2 * team_max_width;
struct fork_node {
    uint64_t x, y, mid;
    unsigned base, width, depth;
    int child[2];             // -1: a part
    rooms5 rooms;             // its output's
    uint64_t out_off;         // its output in its parity's region (limbs)
    uint64_t col[2];          // a part: its columns' limbs in the two regions
    uint64_t own;             // a part: its tree's frame; a fork: its merge's (bytes)
    uint64_t work_off, work;  // its area in the work region (bytes)
};
struct fork_plan {
    fork_node node[fork_max_nodes];
    unsigned count;
    uint64_t region[2];       // limbs
    uint64_t work;            // bytes
    uint64_t stack;           // a worker's stack need
    // at equal speeds the cuts are the midpoints: the block's level rooms and odd powers serve every node (the parts'
    // trees are the block's own subtrees); null: the parts' own, from their ranges
    const struct level_rooms *lv;
    const upow_table *up;
};
uint64_t round8(uint64_t x) noexcept { return (x + 7) & ~uint64_t(7); }
uint64_t out_limbs(const rooms5 &r) noexcept {
    return round8(r.d) + round8(r.t) + round8(r.c) + round8(r.e) + round8(r.m);
}
hval out_at(limb *p, const rooms5 &r) noexcept {
    hval h{};
    const uint64_t rr[5] = {r.d, r.t, r.c, r.e, r.m};
    for (unsigned i = 0; i < 5; ++i) h.room[i] = rr[i], h.v[i] = value{rr[i] ? p : nullptr, 0, 0, 0, 0}, p += round8(rr[i]);
    return h;
}
double fork_cost(uint64_t n, uint64_t x, uint64_t y) noexcept {
    const bits5 b = node_bits(n, x, y);
    return (b.t + b.e) * std::log2(double(y - x) + 1);
}
// the cut of [x, y) between halves of speeds s0 and s1: the least m in the clamp with cost(x, m) s1 >= cost(m, y) s0
uint64_t fork_cut(uint64_t n, uint64_t x, uint64_t y, double s0, double s1) noexcept {
    const uint64_t len = y - x;
    uint64_t lo = x + std::max<uint64_t>(1, uint64_t(0.35 * double(len))), hi = x + uint64_t(0.65 * double(len));
    auto f = [&](uint64_t m) { return fork_cost(n, x, m) * s1 - fork_cost(n, m, y) * s0; };   // increasing in m
    if (f(lo) >= 0) return lo;
    if (f(hi) <= 0) return hi;
    while (hi - lo > 1) {
        const uint64_t m = lo + (hi - lo) / 2;
        (f(m) >= 0 ? hi : lo) = m;
    }
    return hi;
}
int fork_build(fork_plan &P, uint64_t n, uint64_t lcm, const double *speed, uint64_t x, uint64_t y, unsigned base,
               unsigned width, unsigned depth) noexcept {
    const unsigned i = P.count++;
    fork_node &N = P.node[i];
    N = fork_node{};
    N.x = x, N.y = y, N.base = base, N.width = width, N.depth = depth, N.child[0] = N.child[1] = -1;
    N.rooms = P.lv ? P.lv->r[depth] : rooms_of(n, x, y, lcm);
    if (width >= 2 && y - x >= fork_min_terms && depth + 1 < fork_depths && P.count + 2 <= fork_max_nodes) {
        const unsigned w0 = width / 2;
        double s0 = 0, s1 = 0;
        if (speed)
            for (unsigned r = 0; r < width; ++r) (r < w0 ? s0 : s1) += speed[base + r];
        const uint64_t mid = speed ? fork_cut(n, x, y, s0, s1) : (x + y) / 2;
        const int c0 = fork_build(P, n, lcm, speed, x, mid, base, w0, depth + 1);
        const int c1 = fork_build(P, n, lcm, speed, mid, y, base + w0, width - w0, depth + 1);
        P.node[i].mid = mid, P.node[i].child[0] = c0, P.node[i].child[1] = c1;
    }
    return int(i);
}
// the columns (dens: the most limbs per term over the ancestors of each parity), the regions' offsets and sizes
void fork_columns(fork_plan &P, unsigned i, double d0, double d1) noexcept {
    fork_node &N = P.node[i];
    const double dn = double(out_limbs(N.rooms)) / double(N.y - N.x);
    (N.depth % 2 ? d1 : d0) = std::max(N.depth % 2 ? d1 : d0, dn);
    N.out_off = P.region[N.depth % 2];   // its first leaf's column (filled below, left to right)
    if (N.child[0] < 0) {
        const double t = double(N.y - N.x);
        N.col[0] = d0 > 0 ? round8(uint64_t(std::ceil(d0 * t)) + 8) : 0;
        N.col[1] = d1 > 0 ? round8(uint64_t(std::ceil(d1 * t)) + 8) : 0;
        P.region[0] += N.col[0], P.region[1] += N.col[1];
        return;
    }
    fork_columns(P, unsigned(N.child[0]), d0, d1);
    fork_columns(P, unsigned(N.child[1]), d0, d1);
}
uint64_t round64(uint64_t x) noexcept { return (x + 63) & ~uint64_t(63); }
// the frames: a part's tree, a fork's merge (with U_L's odd power), each an account at its width (loaded products below
// the root: other parts run at once); the work areas bottom-up, their offsets top-down
void fork_accounts(fork_plan &P, const hctx &c, unsigned leaf, unsigned i) noexcept {
    fork_node &N = P.node[i];
    hctx ac{nullptr, plan::mul_rule{c.rule.tu, N.width, false, N.depth > 0, c.rule.beyond}, c.n, c.odd, c.m};
    ac.cache = c.cache, ac.lcm = c.lcm, ac.shared = c.shared;
    if (N.child[0] < 0) {
        hval out = out_at(nullptr, N.rooms);
        if (P.lv) {
            ac.up = P.up;
            tree(ac, N.x, N.y, leaf, *P.lv, N.depth, out);
        } else {
            const level_rooms lv = block_levels(ac, N.x, N.y, leaf);
            upow_table ut;
            if (c.odd > 1) upow_build(ac, N.x, N.y, lv.depth, ut), ac.up = &ut;
            tree(ac, N.x, N.y, leaf, lv, 0, out);
        }
        N.own = ac.peak + 64;
        N.work = round64(N.own);
        P.stack = std::max({P.stack, ac.stack, part_stack});
        return;
    }
    fork_accounts(P, c, leaf, unsigned(N.child[0]));
    fork_accounts(P, c, leaf, unsigned(N.child[1]));
    const fork_node &C0 = P.node[N.child[0]], &C1 = P.node[N.child[1]];
    hval L = out_at(nullptr, C0.rooms), R = out_at(nullptr, C1.rooms), out = out_at(nullptr, N.rooms);
    value none{};
    uint64_t ur = 0;
    value *u = &none;
    if (c.odd > 1 && P.lv) ac.up = P.up, u = &upow_of(ac, N.depth, N.mid - N.x, ur);
    else if (c.odd > 1) {
        ur = u_room(c.odd, N.mid - N.x), none = make(ac, ur);
        odd_power(ac, none, ur, c.odd, N.mid - N.x);
    }
    merge_node(ac, N.x, N.mid, N.y, L, R, out, *u, ur);
    N.own = ac.peak + 64;
    N.work = std::max(C0.work + C1.work, round64(N.own));
    P.stack = std::max(P.stack, ac.stack);
}
void fork_offsets(fork_plan &P, unsigned i, uint64_t off) noexcept {
    fork_node &N = P.node[i];
    N.work_off = off;
    if (N.child[0] < 0) return;
    fork_offsets(P, unsigned(N.child[0]), off);
    fork_offsets(P, unsigned(N.child[1]), off + P.node[N.child[0]].work);
}
// speed null: the midpoints, with the block's level rooms lv and odd powers up
void fork_plan_of(fork_plan &P, const hctx &c, uint64_t a, uint64_t b, unsigned leaf, const double *speed,
                  const level_rooms *lv, const upow_table *up) noexcept {
    P.count = 0, P.region[0] = P.region[1] = 0, P.stack = 0;
    P.lv = speed ? nullptr : lv, P.up = speed ? nullptr : up;
    fork_build(P, c.n, c.lcm, speed, a, b, 0, c.rule.threads, 0);
    fork_columns(P, 0, 0, 0);
    fork_accounts(P, c, leaf, 0);
    fork_offsets(P, 0, 0);
    P.work = P.node[0].work;
}
struct fork_exec {
    const fork_plan *P;
    const hctx *root;
    unsigned leaf;
    limb *region[2];
    uint8_t *work;
    double *seconds;   // per node: a part's time
    hval *outs;        // per node: its output (each written by its node's leader, read by its parent's after the fork)
};
double seconds_now() noexcept {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9 * double(t.tv_nsec);
}
void fork_node_run(const fork_exec &X, unsigned i, team_view tv) noexcept;
struct fork_pair {
    const fork_exec *X;
    int child[2];
};
void fork_pair_part(void *p, unsigned part, team_view v) {
    const fork_pair &j = *static_cast<const fork_pair *>(p);
    fork_node_run(*j.X, unsigned(j.child[part]), v);
}
void fork_node_run(const fork_exec &X, unsigned i, team_view tv) noexcept {
    const fork_node &N = X.P->node[i];
    frame f(X.work + N.work_off, N.work);
    const exec e{f, tv};
    const hctx &P = *X.root;
    hctx c{&e, plan::mul_rule{P.rule.tu, tv.t ? tv.width : 1, false, N.depth > 0}, P.n, P.odd, P.m};
    c.lcm = P.lcm, c.shared = P.shared;
    hval &out = X.outs[i];
    out = out_at(X.region[N.depth % 2] + N.out_off, N.rooms);
    if (N.child[0] < 0) {
        const double t0 = seconds_now();
        if (X.P->lv) {
            c.up = X.P->up;
            tree(c, N.x, N.y, X.leaf, *X.P->lv, N.depth, out);
        } else {
            const level_rooms lv = block_levels(c, N.x, N.y, X.leaf);
            upow_table ut;
            if (c.odd > 1) upow_build(c, N.x, N.y, lv.depth, ut), c.up = &ut;
            tree(c, N.x, N.y, X.leaf, lv, 0, out);
        }
        X.seconds[i] = seconds_now() - t0;
        SBN4_FRAME_RETIRED(f);
        return;
    }
    fork_pair j{&X, {N.child[0], N.child[1]}};
    team_fork(tv, X.P->node[N.child[0]].width, fork_pair_part, &j);
    hval &L = X.outs[N.child[0]], &R = X.outs[N.child[1]];
    value none{};
    uint64_t ur = 0;
    value *u = &none;
    if (c.odd > 1 && X.P->lv) c.up = X.P->up, u = &upow_of(c, N.depth, N.mid - N.x, ur);
    else if (c.odd > 1) {
        ur = u_room(c.odd, N.mid - N.x), none = make(c, ur);
        odd_power(c, none, ur, c.odd, N.mid - N.x);
    }
    merge_node(c, N.x, N.mid, N.y, L, R, out, *u, ur);
    SBN4_FRAME_RETIRED(f);
}

// ---- the chain: blocks from the tail, the tail (D, T, E) truncated (gamma.md 3.3) ----

// tail = block o tail, truncated to w limbs each, in the tail's own rooms (tr limbs): the block's exact values (rooms
// B.room), each of the tail's values overwritten after its last use (E_t, then D_t, then T_t). Every product's operands
// and the powers of D_t cut to their top w + 2 limbs first (positive values: relative errors below 2^-64(w + 1) each,
// against the window's 2^-64(w - 1)), so no product is longer than (w + 2) + (w + 2). Each product runs into a transient
// room and keeps its top limbs only (w + 3 of a window's operand: a superset of the window's, the same sums as cutting
// the whole product), so at most four kept values and one product live at once (gamma.md 13.4 item 1).
// need_c (a left operand's chain, gamma.md 14): the tail carries C too, tl[3]: C = C_b D_t + D_b C_t (C_b D_t the E
// part's CD; C_t's last use there)
void merge_chain(hctx &c, uint64_t a, uint64_t mid, hval &B, value *tl, uint64_t tr, uint64_t w, value &u,
                 uint64_t ur, bool need_c = false) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a, ush = 2 * uint64_t(c.m) * lenL, wk = w + 2, wr = w + 5;
    if (c.odd > 1 && ur > wk) keep_top(u, wk), ur = wk;   // U_b: the same cut
    value &Dt = tl[0], &Tt = tl[1], &Et = tl[2];
    if (need_c) keep_top(tl[3], wk);
    // the block's values cut (D_b and C_b multiply the tail's values only: the same cut)
    const uint64_t bd = std::min(B.room[D], wk), bt = std::min(B.room[T], wk), bc = std::min(B.room[C], wk),
                   be = std::min(B.room[E], wk);
    for (unsigned x : {D, T, C, E}) keep_top(B.v[x], wk);
    const uint64_t dt = std::min(tr, wk);
    keep_top(Dt, wk), keep_top(Tt, wk), keep_top(Et, wk);
    // dst = the top `keep` limbs of x y (x, y in rooms xr, yr; &x == &y: the square), through a transient room
    auto kept = [&](value &dst, value &x, uint64_t xr, value &y, uint64_t yr, uint64_t keep) {
        const auto kt = c.save();
        value t = make(c, xr + yr);
        product(c, t, xr + yr, x, xr, y, yr);
        if (c.e) {
            const uint64_t drop = t.n > keep ? t.n - keep : 0;
            std::memcpy(dst.p, t.p + drop, (t.n - drop) * 8);
            dst.n = t.n - drop, dst.e2 = t.e2 + int64_t(64 * drop), dst.neg = 0;
            trim(dst);
        }
        c.restore(kt);
    };
    // x and y cut below the top w + 2 limbs of their larger top
    auto window = [&](value &x, value &y) {
        if (!c.e) return;
        const int64_t top = std::max(top_of(x), top_of(y)), floor = top - int64_t(64 * (w + 2));
        cut_below(x, floor), cut_below(y, floor);
    };
    // dst = x + y within the window, then w (x and y destroyed; y may be dst's own value; x's room holds the sum)
    auto windowed = [&](value &x, value &y, value &dst) {
        window(x, y);
        add_into(c, x, y);
        keep_top(x, w);
        if (c.e) std::memcpy(dst.p, x.p, x.n * 8), dst.n = x.n, dst.e2 = x.e2;
    };
    // S = D_t^2 (until T)
    value S = make(c, wr);
    kept(S, Dt, dt, Dt, dt, wk);
    const auto ks = c.save();
    // E = E_b S D_t + U_b (C_b D_t T_t + D_b E_t): E_t's last use
    {
        value Y = make(c, wr);
        {
            const auto kc = c.save();
            value CD = make(c, wr), Z = make(c, wr);
            kept(CD, B.v[C], bc, Dt, dt, wk);
            kept(Y, CD, wk, Tt, dt, w + 3);
            if (need_c) {   // C = CD + D_b C_t (CD's last use)
                value c2 = make(c, wr);
                kept(c2, B.v[D], bd, tl[3], dt, w + 3);
                windowed(CD, c2, tl[3]);
            }
            kept(Z, B.v[D], bd, Et, dt, w + 3);
            window(Y, Z);
            add_into(c, Y, Z);
            c.restore(kc);
        }
        value *y = &Y, Yu{};
        if (c.odd > 1) {
            Yu = make(c, wr + ur);
            product(c, Yu, wr + ur, Y, wr, u, ur);
            y = &Yu;
        }
        y->e2 += int64_t(ush);
        value x = make(c, wr);
        {
            const auto kx = c.save();
            value X = make(c, wr);
            kept(X, S, wk, Dt, dt, wk);
            kept(x, B.v[E], be, X, wk, w + 3);
            c.restore(kx);
        }
        windowed(x, *y, Et);
    }
    c.restore(ks);
    // D = D_b D_t: D_t's last use
    kept(Dt, B.v[D], bd, Dt, dt, w);
    // T = T_b S + U_b T_t: T_t's last use (T_t itself the second term: in its room, tr >= w + 4)
    {
        value x = make(c, wr);
        kept(x, B.v[T], bt, S, wk, w + 3);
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

// The same with the lcm (gamma.md 13.4 item 5): the tail (D, T, E, M) with E normalized by M; across the chain no common
// factor taken out (M = M_b M_t, so M / M_b = M_t and M / M_t = M_b):
//   D = D_b D_t   T = T_b D_t^2 + U_b T_t   M = M_b M_t   E = E_b D_t^2 M_t + U_b (C_b M_t T_t + M_b E_t)
// each tail value overwritten after its last use (E_t, then M_t, D_t, T_t)
void merge_chain_lcm(hctx &c, uint64_t a, uint64_t mid, hval &B, value *tl, uint64_t tr, uint64_t w, value &u,
                     uint64_t ur) noexcept {
    const auto k = c.save();
    const uint64_t lenL = mid - a, ush = 2 * uint64_t(c.m) * lenL, wk = w + 2, wr = w + 5;
    if (c.odd > 1 && ur > wk) keep_top(u, wk), ur = wk;
    value &Dt = tl[0], &Tt = tl[1], &Et = tl[2], &Mt = tl[3];
    const uint64_t bd = std::min(B.room[D], wk), bt = std::min(B.room[T], wk), bc = std::min(B.room[C], wk),
                   be = std::min(B.room[E], wk), bm = std::min(B.room[M], wk);
    for (unsigned x : {D, T, C, E, M}) keep_top(B.v[x], wk);
    const uint64_t dt = std::min(tr, wk);
    keep_top(Dt, wk), keep_top(Tt, wk), keep_top(Et, wk), keep_top(Mt, wk);
    auto kept = [&](value &dst, value &x, uint64_t xr, value &y, uint64_t yr, uint64_t keep) {
        const auto kt = c.save();
        value t = make(c, xr + yr);
        product(c, t, xr + yr, x, xr, y, yr);
        if (c.e) {
            const uint64_t drop = t.n > keep ? t.n - keep : 0;
            std::memcpy(dst.p, t.p + drop, (t.n - drop) * 8);
            dst.n = t.n - drop, dst.e2 = t.e2 + int64_t(64 * drop), dst.neg = 0;
            trim(dst);
        }
        c.restore(kt);
    };
    auto window = [&](value &x, value &y) {
        if (!c.e) return;
        const int64_t top = std::max(top_of(x), top_of(y)), floor = top - int64_t(64 * (w + 2));
        cut_below(x, floor), cut_below(y, floor);
    };
    auto windowed = [&](value &x, value &y, value &dst) {
        window(x, y);
        add_into(c, x, y);
        keep_top(x, w);
        if (c.e) std::memcpy(dst.p, x.p, x.n * 8), dst.n = x.n, dst.e2 = x.e2;
    };
    value S = make(c, wr);
    kept(S, Dt, dt, Dt, dt, wk);
    const auto ks = c.save();
    // E: E_t's last use
    {
        value Y = make(c, wr);
        {
            const auto kc = c.save();
            value CA = make(c, wr), Z = make(c, wr);
            kept(CA, B.v[C], bc, Mt, dt, wk);
            kept(Y, CA, wk, Tt, dt, w + 3);
            kept(Z, B.v[M], bm, Et, dt, w + 3);
            window(Y, Z);
            add_into(c, Y, Z);
            c.restore(kc);
        }
        value *y = &Y, Yu{};
        if (c.odd > 1) {
            Yu = make(c, wr + ur);
            product(c, Yu, wr + ur, Y, wr, u, ur);
            y = &Yu;
        }
        y->e2 += int64_t(ush);
        value x = make(c, wr);
        {
            const auto kx = c.save();
            value X = make(c, wr);
            kept(X, S, wk, Mt, dt, wk);
            kept(x, B.v[E], be, X, wk, w + 3);
            c.restore(kx);
        }
        windowed(x, *y, Et);
    }
    c.restore(ks);
    kept(Mt, B.v[M], bm, Mt, dt, w);   // M_t's last use
    kept(Dt, B.v[D], bd, Dt, dt, w);   // D_t's
    {
        value x = make(c, wr);
        kept(x, B.v[T], bt, S, wk, w + 3);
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

// the frame a forked block takes: the regions and the work area, then (after the work area and the second region are
// released) the chain merge's
uint64_t fork_block_bytes(const fork_plan &P, uint64_t chain) noexcept {
    const uint64_t r0 = plan::take_bytes(P.region[0] * 8);
    return std::max(r0 + plan::take_bytes(P.region[1] * 8) + plan::take_bytes(P.work), r0 + chain);
}

// The blocks [i0, j0) as a chain from j0 - 1 (gamma.md 3.3) into the tail tl (rooms tr; D, T, E, then M with the lcm or
// C where need_c): each block's exact tree (one rank: serial; more: forked), merged into the tail. On a team the
// forks' plan, the cache of its accounts and the parts' measured speeds lie in the frame.
void chain_range(hctx &c, const harmonic_plan &p, unsigned i0, unsigned j0, value *tails, uint64_t tr, bool need_c) noexcept {
    const unsigned nt = c.lcm || need_c ? 4 : 3;
    const bool forked = c.rule.threads >= 2;
    slot_cache *cache = c.cache;
    fork_plan *Pp = nullptr;
    hval *outs = nullptr;
    double *speed = nullptr, *seconds = nullptr;
    if (forked) {
        limb *cp = c.take((sizeof(slot_cache) + 7) / 8);
        limb *pp = c.take((sizeof(fork_plan) + 7) / 8), *op = c.take((sizeof(hval) * fork_max_nodes + 7) / 8);
        limb *sp = c.take(team_max_width + fork_max_nodes);
        if (c.e) {
            cache = reinterpret_cast<slot_cache *>(cp);
            for (auto &x : cache->e) x = slot_cache::entry{};
            Pp = reinterpret_cast<fork_plan *>(pp), outs = reinterpret_cast<hval *>(op);
            speed = reinterpret_cast<double *>(sp), seconds = speed + team_max_width;
            for (unsigned r = 0; r < team_max_width; ++r) speed[r] = 1;
        }
    }
    fork_plan &P = c.e && forked ? *Pp : *c.pscratch;
    bool measured = false;
    for (unsigned i = j0; i-- > i0;) {
        const uint64_t a = p.cut[i], b = p.cut[i + 1];
        const auto k = c.save();
        const level_rooms lv = block_levels(c, a, b, p.leaf);
        // the chain's U_b = odd^(2 (b - a)); the serial tree's odd powers per level
        upow_table ut;
        value ub{};
        uint64_t ubr = 0;
        if (c.odd > 1 && i + 1 < j0) {
            ubr = u_room(c.odd, b - a), ub = make(c, ubr);
            odd_power(c, ub, ubr, c.odd, b - a);
        }
        hval B;
        if (!forked) {
            B = make4(c, lv.r[0]);
            if (c.odd > 1) upow_build(c, a, b, lv.depth, ut), c.up = &ut;
            tree(c, a, b, p.leaf, lv, 0, B);
        } else {
            if (c.odd > 1) upow_build(c, a, b, lv.depth, ut), c.up = &ut;   // (the midpoints' plan's)
            // the plan at the measured speeds where its frame fits, else at equal ones (the query's: it fits)
            hctx ac{nullptr, c.rule, c.n, c.odd, c.m};
            ac.cache = cache, ac.lcm = c.lcm, ac.shared = c.shared;
            uint64_t chain = 0;
            const bool balance = c.e && p.balance && measured;
            if (balance && i + 1 < j0) {   // the chain merge's frame (after the regions' work): the fit's check
                hctx cc{nullptr, c.rule, c.n, c.odd, c.m};
                cc.cache = cache, cc.lcm = c.lcm, cc.shared = c.shared;
                hval Bx = out_at(nullptr, lv.r[0]);
                value tx[4] = {};
                value ux{};
                if (c.lcm) merge_chain_lcm(cc, a, b, Bx, tx, tr, p.keep[i], ux, ubr);
                else merge_chain(cc, a, b, Bx, tx, tr, p.keep[i], ux, ubr, need_c);
                chain = cc.peak;
                c.stack = std::max(c.stack, cc.stack);
            }
            fork_plan_of(P, ac, a, b, p.leaf, balance ? speed : nullptr, &lv, c.up);
            if (balance && fork_block_bytes(P, chain) > c.e->stack.room()) fork_plan_of(P, ac, a, b, p.leaf, nullptr, &lv, c.up);
            c.stack = std::max(c.stack, P.stack);
            limb *r0 = c.take(P.region[0]);
            const auto k1 = c.save();
            limb *r1 = c.take(P.region[1]);
            uint8_t *w = reinterpret_cast<uint8_t *>(c.take((P.work + 7) / 8));
            if (c.e) {
                for (unsigned x = 0; x < P.count; ++x) seconds[x] = 0;
                const fork_exec X{&P, &c, p.leaf, {r0, r1}, w, seconds, outs};
                fork_node_run(X, 0, c.e->team);
                // the parts' speeds (cost per second and rank), averaged with the blocks' before
                for (unsigned x = 0; x < P.count; ++x) {
                    const fork_node &N = P.node[x];
                    if (N.child[0] >= 0 || !(seconds[x] > 0)) continue;
                    const double v = fork_cost(c.n, N.x, N.y) / seconds[x] / double(N.width);
                    for (unsigned r = N.base; r < N.base + N.width; ++r) speed[r] = measured ? 0.5 * speed[r] + 0.5 * v : v;
                }
                measured = measured || P.count > 1;
            }
            c.restore(k1);
            B = c.e ? outs[0] : out_at(r0, lv.r[0]);   // the root's output: the block's values, at region 0's start
        }
        if (i + 1 == j0) {   // the last block: its values, truncated
            for (unsigned x = 0; x < nt; ++x) {
                value &src = B.v[x == 0 ? D : x == 1 ? T : x == 2 ? E : c.lcm ? M : C];
                keep_top(src, p.keep[i]);
                if (c.e) std::memcpy(tails[x].p, src.p, src.n * 8), tails[x].n = src.n, tails[x].e2 = src.e2;
            }
        } else if (c.lcm) {
            merge_chain_lcm(c, a, b, B, tails, tr, p.keep[i], ub, ubr);
        } else {
            merge_chain(c, a, b, B, tails, tr, p.keep[i], ub, ubr, need_c);
        }
        c.up = nullptr;
        c.restore(k);
    }
}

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
        c.peak = std::max(c.peak, c.at + plan::take_bytes(G.part[0]) + plan::take_bytes(G.part[1]));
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
    for (unsigned i = 0; i < p.blocks; ++i) wmax = std::max(wmax, p.keep[i]);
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
    const double levels = std::max(1.0, std::log2(double(b - a) / 16));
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
        const unsigned w0 = std::clamp(unsigned(std::lround(double(width) * l / total)), 1u, width - 1);
        for (unsigned w : {w0, std::max(1u, w0 - 1), std::min(width - 1, w0 + 1)}) {
            const double t = std::max(l / double(w), r / double(width - w));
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
    c0.stack_note(std::max(ac.stack, part_stack + (G.width >= 2 ? (uint64_t(64) << 10) : 0)));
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
    p.threads = std::max(lim.threads, 1u);
    p.balance = sw.harmonic_balance ? 1 : 0;
    p.lcm = std::min<uint64_t>(sw.harmonic_lcm, 65535);   // the prime table's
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
        return std::max<uint64_t>(2, uint64_t(std::ceil(std::max(need, 0.0) / 64)) + 2);
    };
    // the floor per rank of a chain on the whole team; the tree's blocks as one rank's (its ranks share the blocks)
    uint64_t floor_limbs = std::max<uint64_t>(sw.block_min_limbs, 1) * (p.tree ? 1 : p.threads);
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
    p.worker_stack_bytes = std::max(c.stack, stack);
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
