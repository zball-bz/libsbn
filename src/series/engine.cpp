// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's exact engine (series/engine.hpp).
#include "series/engine.hpp"
#include "series/cancel.hpp"
#include "series/ops.hpp"
#include "api/mul.hpp"
#include "common/check.hpp"
#include "plan/linear.hpp"
#include "plan/slot.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "plan/tune.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sbn4::series {
namespace {

using u128 = unsigned __int128;
using plan::ntt48_plan;
using plan::spectrum_mode;
using plan::spectrum_plan;
using plan::spectrum_use;
constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }

void trim(value &v) noexcept {
    while (v.n && !v.p[v.n - 1]) --v.n;
    if (!v.n) v.neg = 0, v.e2 = 0;
}
// The account's envelope samples (site) on a grid of 1/8 octave in each side, shared by an account's sites of similar
// shapes: a direct-mapped cache of their needs by (loaded, width, grid indices).
struct need_cache {
    static constexpr unsigned size = 1024;
    struct entry {
        uint32_t key;   // 0: empty
        plan::mul_need need;
    } e[size];
};

// the bits of |a(k)| at most (k < 2^62): the leaf's room and the first look's bound
constexpr uint64_t a_bits(const series_term &t) noexcept { return 128 + 64 * uint64_t(t.a_degree); }

struct ctx {
    const series_facts &F;
    merge_program prog;
    series_tree opt;
    const exec *e;          // nullptr: accounting only
    const plan::tuning *tu;
    plan::mul_rule rule;    // the products' (threads: the exec's team width)
    uint64_t leaf;
    merge_route route;
    unsigned width;         // rule.threads
    uint64_t at = 0, peak = 0;
    uint64_t stack = 0;     // the account: the stack every team worker needs (the products', the fork parts')
    double ns = 0;          // the account: the estimate of its trees and the chain's products
    need_cache *cache = nullptr;   // the account's envelope samples (nullptr: none kept)
    const cancel_plan *cp = nullptr;      // the tree's cancellation (series/cancel.hpp; nullptr: none)
    const cancel_tables *ct = nullptr;    // its tables (a run's)
    cancel_feed *feed = nullptr;          // the serial subtree's terms' factors (a run's)
    ctx(const series_facts &f, const series_tree &o, const exec *ex, unsigned threads,
        const plan::tuning &t = plan::default_tuning()) noexcept
        : F(f), prog(merge_program_of(f.kind)), opt(o), e(ex), tu(&t), rule{&t, std::max(threads, 1u), false},
          leaf(std::max<uint64_t>(o.leaf, 1)), route(o.route), width(std::max(threads, 1u)) {}
    void need_scratch(uint64_t bytes) noexcept { peak = std::max(peak, at + bytes); }   // a callee's own takes
    // an upper bound of one leaf's bits of any part at k <= kmax (the constants, the factors and a(k) at kmax): cheap
    uint64_t term_bits(uint64_t kmax) const noexcept {
        const series_term &t = F.term;
        uint64_t best = 0;
        const unsigned cb[3] = {F.bits_cp, F.bits_cq, F.bits_cr};
        unsigned i = 0;
        for (const product *x : {&t.P, &t.Q, &t.R}) {
            uint64_t b = cb[i++] + (x == &t.P ? a_bits(t) : 0);
            for (unsigned j = 0; j < x->nf; ++j) {
                const u128 v = u128(x->f[j].alpha) * kmax + (x->f[j].beta > 0 ? uint64_t(x->f[j].beta) : 0);
                b += uint64_t(x->f[j].power) * (128 - (v >> 64 ? __builtin_clzll(uint64_t(v >> 64)) : 64 + __builtin_clzll(uint64_t(v) | 1)));
            }
            best = std::max(best, b);
        }
        return best;
    }

    limb *take(uint64_t limbs) noexcept {
        const uint64_t bytes = align64(limbs * 8);
        if (e) return static_cast<limb *>(e->stack.take(bytes, 64));
        at += bytes, peak = std::max(peak, at);
        return nullptr;
    }
    struct mark {
        frame::mark m;
        uint64_t at;
    };
    mark save() noexcept { return {e ? e->stack.save() : frame::mark{0}, at}; }
    void restore(mark k) noexcept {
        if (e) e->stack.rewind(k.m);
        at = k.at;
    }
    uint64_t room(part x, uint64_t a, uint64_t b) const noexcept { return series_exact_room(F, x, a, b); }
};

// r[0 .. rn) += b[0 .. bn) and -= (bn <= rn): the carry or borrow out (on the caller)
limb add_short(limb *r, uint64_t rn, const limb *b, uint64_t bn) noexcept {
    const limb c = core::add_n(r, r, b, bn);
    return bn < rn ? core::add_1(r + bn, rn - bn, c) : c;
}
limb sub_short(limb *r, uint64_t rn, const limb *b, uint64_t bn) noexcept {
    const limb c = core::sub_n(r, r, b, bn);
    return bn < rn ? core::sub_1(r + bn, rn - bn, c) : c;
}

// r = x + y aligned by the exponents (r's room: max(x, y shifted) + 2 limbs); r overlaps neither. With an exec the
// long passes (the shifted copy, the sum or difference) run on its team (plan/linear.hpp; the caller alone below
// exec_copy_min limbs), the same results.
void add(value &r, const value &x, const value &y, const exec *e = nullptr) noexcept {
    if (!x.n || !y.n) {
        const value &s = x.n ? x : y;
        if (e) exec_copy(*e, r.p, s.p, s.n);
        else std::memcpy(r.p, s.p, s.n * 8);
        r.n = s.n, r.e2 = s.e2, r.neg = s.neg;
        return;
    }
    // A: the operand with the larger exponent, shifted left by the difference onto B's
    const bool x_hi = x.e2 >= y.e2;
    const value &A = x_hi ? x : y, &B = x_hi ? y : x;
    const uint64_t s = uint64_t(A.e2 - B.e2), sw = s / 64, sb = s % 64;
    if (e) exec_zero(*e, r.p, sw);
    else std::memset(r.p, 0, sw * 8);
    uint64_t n = sw + A.n;
    if (sb) {
        if (e) r.p[n++] = plan::exec_lshift_on(*e, r.p + sw, A.p, A.n, unsigned(sb));
        else {
            limb c = 0;
            for (uint64_t i = 0; i < A.n; ++i) {
                const limb v = A.p[i];
                r.p[sw + i] = v << sb | c;
                c = v >> (64 - sb);
            }
            r.p[n++] = c;
        }
    } else if (e)
        exec_copy(*e, r.p + sw, A.p, A.n);
    else
        std::memcpy(r.p + sw, A.p, A.n * 8);
    r.e2 = B.e2;
    while (n && !r.p[n - 1]) --n;
    // the sum of magnitudes, or the difference with the larger one's sign (|B| > |A 2^s| implies B.n >= n)
    const uint64_t m = std::max(n, B.n);
    for (uint64_t i = n; i < m; ++i) r.p[i] = 0;
    if (A.neg == B.neg) {
        if (e) r.p[m] = plan::exec_add_on(*e, r.p, m, B.p, B.n);
        else {
            const limb c = core::add_n(r.p, r.p, B.p, B.n);
            r.p[m] = B.n < m ? core::add_1(r.p + B.n, m - B.n, c) : c;
        }
        r.n = m + 1, r.neg = A.neg;
    } else {
        // compare |A 2^s| (r.p, m limbs) with |B| (B.n limbs, zero-extended)
        int cmp = 0;
        for (uint64_t i = m; i-- > 0 && !cmp;) {
            const limb bi = i < B.n ? B.p[i] : 0;
            if (r.p[i] != bi) cmp = r.p[i] < bi ? -1 : 1;
        }
        if (cmp >= 0) {
            if (e) plan::exec_sub_on(*e, r.p, m, B.p, B.n);
            else {
                const limb b = core::sub_n(r.p, r.p, B.p, B.n);
                if (B.n < m) core::sub_1(r.p + B.n, m - B.n, b);
            }
            r.neg = A.neg;
        } else {   // r = B - r over m = B.n limbs
            if (e) plan::exec_rsub_on(*e, r.p, B.p, m);
            else core::sub_n(r.p, B.p, r.p, m);
            r.neg = B.neg;
        }
        r.n = m;
    }
    trim(r);
}
void copy(value &r, const value &x) noexcept {
    std::memcpy(r.p, x.p, x.n * 8);
    r.n = x.n, r.e2 = x.e2, r.neg = x.neg;
}

// r = r + y aligned by the exponents, in r's room (the sum's: max(r, y shifted onto the lower exponent) + 2 limbs, as
// add's); y a temporary whose room holds y.n + 1 limbs, shifted in place (destroyed). A merge's sum without a second
// temporary (bsplit.md 4.2's lifetimes: one product straight into the output, the other added into it). The shifts in
// place on the caller; the sum or difference on e's team (plan/linear.hpp).
void add_into(value &r, value &y, const exec *e) noexcept {
    if (!y.n) return;
    if (!r.n) {
        copy(r, y);
        return;
    }
    if (r.e2 > y.e2) {   // r up onto y's exponent: r[sw ..) = r << sb, from the top down; r[0 .. sw) = 0
        const uint64_t s = uint64_t(r.e2 - y.e2), sw = s / 64, sb = s % 64, n = r.n;
        if (sb) {
            r.p[n + sw] = r.p[n - 1] >> (64 - sb);
            for (uint64_t i = n; i-- > 1;) r.p[i + sw] = r.p[i] << sb | r.p[i - 1] >> (64 - sb);
            r.p[sw] = r.p[0] << sb;
        } else
            std::memmove(r.p + sw, r.p, n * 8);
        std::memset(r.p, 0, sw * 8);
        r.n = n + sw + (sb ? 1 : 0), r.e2 = y.e2;
        while (r.n && !r.p[r.n - 1]) --r.n;
    }
    // y onto r's exponent: at word sw, its bits shifted in place
    const uint64_t s = uint64_t(y.e2 - r.e2), sw = s / 64, sb = s % 64;
    uint64_t yn = y.n;
    if (sb) {
        limb c = 0;
        for (uint64_t i = 0; i < yn; ++i) {
            const limb v = y.p[i];
            y.p[i] = v << sb | c;
            c = v >> (64 - sb);
        }
        y.p[yn++] = c;
    }
    while (yn && !y.p[yn - 1]) --yn;
    const uint64_t m = std::max(r.n, sw + yn);
    for (uint64_t i = r.n; i < m; ++i) r.p[i] = 0;
    if (r.neg == y.neg) {
        const limb c = e ? plan::exec_add_on(*e, r.p + sw, m - sw, y.p, yn) : add_short(r.p + sw, m - sw, y.p, yn);
        r.p[m] = c;
        r.n = m + 1;
    } else {   // |r| - |y| B^sw; below zero: its magnitude, y's sign
        const limb b = e ? plan::exec_sub_on(*e, r.p + sw, m - sw, y.p, yn) : sub_short(r.p + sw, m - sw, y.p, yn);
        if (b) {
            for (uint64_t i = 0; i < m; ++i) r.p[i] = ~r.p[i];
            core::add_1(r.p, m, 1);
            r.neg = y.neg;
        }
        r.n = m;
    }
    trim(r);
}

// The constant of a product (odd part) as limbs into buf: returns the limbs
uint64_t constant_limbs(const product &x, limb *buf) noexcept {
    buf[0] = x.cofactor;
    uint64_t n = 1;
    for (unsigned i = 0; i < x.nc; ++i) {
        if (x.c[i].p == 2) continue;
        for (uint32_t k = 0; k < x.c[i].e; ++k) {
            buf[n] = core::mul_1(buf, buf, n, x.c[i].p);
            if (buf[n]) ++n;
        }
    }
    return n;
}
unsigned twos_of(const product &x) noexcept {
    for (unsigned i = 0; i < x.nc; ++i)
        if (x.c[i].p == 2) return x.c[i].e;
    return 0;
}

// The leaf value of product X at k (times |a(k)| for P), its sign and power of two separated, into v.p (room).
void leaf_value(const series_term &t, const product &X, bool is_p, uint64_t k, value &v) noexcept {
    v.n = constant_limbs(X, v.p);
    v.e2 = twos_of(X);
    v.neg = (X.sign0 + X.sign1 * (k & 1)) & 1;
    auto times = [&](u128 w) {   // v *= w (w >= 1)
        const limb lo = limb(w), hi = limb(w >> 64);
        if (!hi) {
            v.p[v.n] = core::mul_1(v.p, v.p, v.n, lo);
            ++v.n;
        } else {   // a copy above the value in its room (leaf_room: twice the longest leaf)
            limb *tmp = v.p + v.n + 2;
            std::memcpy(tmp, v.p, v.n * 8);
            v.p[v.n] = core::mul_1(v.p, tmp, v.n, lo);
            v.p[v.n + 1] = 0;
            v.p[v.n + 1] = core::addmul_1(v.p + 1, tmp, v.n, hi);
            v.n += 2;
        }
        while (v.n > 1 && !v.p[v.n - 1]) --v.n;
    };
    for (unsigned i = 0; i < X.nf; ++i) {
        const linear_factor &f = X.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 w = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        for (uint32_t e = 0; e < f.power; ++e) times(w);
    }
    if (is_p) {
        // a(k) by Horner, signed, on a few limbs (|a(k)| < 2^(67 + 63 deg) for k < 2^62)
        limb A[max_a_degree + 3];
        uint64_t an = 0;
        bool aneg = false;
        for (int i = int(t.a_degree); i >= 0; --i) {
            if (an) {
                const limb c = core::mul_1(A, A, an, k);
                if (c) A[an++] = c;
                while (an && !A[an - 1]) --an;
            }
            const int64_t ci = t.a[i];
            const limb m = ci < 0 ? limb(-(ci + 1)) + 1 : limb(ci);
            const bool s = ci < 0;
            if (!m) continue;
            if (!an) A[an++] = m, aneg = s;
            else if (aneg == s) {
                if (core::add_1(A, an, m)) A[an++] = 1;
            } else if (an > 1 || A[0] >= m) {
                core::sub_1(A, an, m);
                while (an && !A[an - 1]) --an;
            } else
                A[0] = m - A[0], aneg = s;
        }
        if (!an) {
            v.n = 0, v.e2 = 0, v.neg = 0;
            return;
        }
        if (aneg) v.neg ^= 1;
        if (an <= 2) times(u128(A[0]) | (an > 1 ? u128(A[1]) << 64 : 0));
        else {   // v *= A: v's copy above it in its room (leaf_room)
            limb *tmp = v.p + v.n + 2;
            std::memcpy(tmp, v.p, v.n * 8);
            if (v.n >= an) core::mul_basecase(v.p, tmp, v.n, A, an);
            else core::mul_basecase(v.p, A, an, tmp, v.n);
            v.n += an;
            while (v.n > 1 && !v.p[v.n - 1]) --v.n;
        }
    }
    // strip the trailing zeros into the exponent
    uint64_t z = 0;
    while (!v.p[z]) ++z;
    const unsigned b = unsigned(__builtin_ctzll(v.p[z]));
    if (z || b) {
        for (uint64_t i = 0; i + z < v.n; ++i)
            v.p[i] = b ? (v.p[i + z] >> b) | (i + z + 1 < v.n ? v.p[i + z + 1] << (64 - b) : 0) : v.p[i + z];
        v.n -= z;
        v.e2 += int64_t(64 * z + b);
        while (v.n && !v.p[v.n - 1]) --v.n;
    }
}
// limbs a leaf value can take: the constant, factors below 2^128, |a(k)| below 2^127; twice that (a copy above the
// value while a 128-bit factor multiplies it)
uint64_t leaf_room(const series_facts &F) noexcept {
    const series_term &t = F.term;
    uint64_t bits = 0;
    const unsigned cb[3] = {F.bits_cp, F.bits_cq, F.bits_cr};
    unsigned i = 0;
    for (const product *x : {&t.P, &t.Q, &t.R}) {
        uint64_t b = cb[i++] + (x == &t.P ? a_bits(t) : 0);
        for (unsigned j = 0; j < x->nf; ++j) b += 128ull * x->f[j].power;
        bits = std::max(bits, b);
    }
    return 2 * (bits / 64 + 3) + 4;
}

// the operand's value in a merge
const value &operand_value(const node_value &L, const node_value &R, operand o) noexcept {
    switch (o) {
        case operand::lt: return L.t;
        case operand::ld: return L.d;
        case operand::lu: return L.u;
        case operand::rt: return R.t;
        case operand::rd: return R.d;
        default: return R.u;
    }
}

// ------------------------------------------------------------------------------------- products at slots

// The slots of a merge's products (program order): each product's shape bound is its operands' rooms.
struct merge_slots {
    plan::slot s[4];
};
uint64_t operand_room(operand o, const uint64_t *lr, const uint64_t *rr) noexcept {
    const unsigned i = unsigned(o);
    return i < 3 ? lr[i] : rr[i - 3];
}
// A product site's slot. The account (the quote) takes the most need of the bound and of the shapes down to half of it
// on either side by eighths (from plan::slot_envelope_min limbs): a level's or a chain merge's operands hold more than
// half their rooms but near the first leaf (smaller ones run at the bound, padded). A run needs the bound's alone: the
// frame holds the envelope there by the quote, so a shape of a larger need runs as it is wherever it fits the frame
// (plan::slot_runs_as_is), and the bound's fits it always (2026-11-02: the envelopes' 48 queries a site were most of
// the query and of a run's planning: zeta(3), 10^7 digits, 8 ranks, a query of 14.3 ms).
// The samples sit on the grid round(2^(k / 8)) of each side within [x / 2, x], so sites of similar shapes share them
// (the account's cache); the bound itself besides.
constexpr double grid_fraction[8] = {1.0, 1.0905077326652577, 1.189207115002721, 1.2968395546510096,
                                     1.4142135623730951, 1.5422108254079407, 1.6817928305074290, 1.8340080864093424};
uint64_t grid_point(unsigned k) noexcept {   // round(2^(k / 8))
    return uint64_t(double(uint64_t(1) << (k >> 3)) * grid_fraction[k & 7] + 0.5);
}
unsigned grid_first(uint64_t x) noexcept {   // the least k with grid_point(k) >= x / 2 (x >= 2)
    const uint64_t h = x / 2;
    unsigned k = 8 * (63 - unsigned(__builtin_clzll(h)));
    while (grid_point(k) < h) ++k;
    return k;
}
plan::mul_need sample_need(const ctx &c, unsigned ka, unsigned kb) noexcept {
    const uint32_t key = (uint32_t(c.rule.loaded) << 26 | uint32_t(c.rule.threads) << 18 | uint32_t(ka) << 9 | uint32_t(kb)) + 1;
    need_cache::entry *x = c.cache ? &c.cache->e[(key * 2654435761u) >> 22] : nullptr;
    if (x && x->key == key) return x->need;
    const plan::mul_need n = plan::mul_need_of(grid_point(ka), grid_point(kb), false, c.rule);
    if (x) x->key = key, x->need = n;
    return n;
}
plan::slot site(const ctx &c, uint64_t an, uint64_t bn) noexcept {
    plan::slot s;
    s.an = an, s.bn = bn;
    if (!an || !bn) return s;
    s.need = plan::mul_need_of(an, bn, false, c.rule);
    if (c.e || an + bn < plan::slot_envelope_min || an < 2 || bn < 2) return s;
    for (unsigned ka = grid_first(an); grid_point(ka) <= an; ++ka)
        for (unsigned kb = grid_first(bn); grid_point(kb) <= bn; ++kb)
            s.need = plan::max_need(s.need, sample_need(c, ka, kb));
    return s;
}
merge_slots slots_of(const ctx &c, const uint64_t *lr, const uint64_t *rr) noexcept {
    merge_slots m{};
    for (unsigned q = 0; q < c.prog.nprod; ++q) {
        const merge_product &mp = c.prog.prod[q];
        m.s[q] = site(c, operand_room(mp.a, lr, rr), operand_room(mp.b, lr, rr));
    }
    return m;
}

// dst = x y at a product site of slot s: x and y within its shape (x's room from x.p at least s.an limbs, y's s.bn: a
// product run at the shape zeroes their tops), dst's room dst_room limbs (at least x.n + y.n). Where the product runs at
// the slot's shape and dst cannot hold s.an + s.bn limbs, it goes through a temporary of that size (the account
// takes it there).
void product(ctx &c, value &dst, uint64_t dst_room, const value &x, const value &y, const plan::slot &s) noexcept {
    const uint64_t padded = uint64_t(s.an) + s.bn;
    if (!c.e) {
        c.need_scratch(plan::slot_room_bytes(s) + (dst_room < padded ? align64(padded * 8) : 0));
        c.stack = std::max(c.stack, s.need.stack);
        dst.n = x.n + y.n;
        return;
    }
    if (!x.n || !y.n) {
        dst.n = 0, dst.neg = 0, dst.e2 = 0;
        return;
    }
    SBN4_INVARIANT(x.n <= s.an && y.n <= s.bn && x.n + y.n <= dst_room, "series: a product within its slot and room");
    if (x.n <= 8 && y.n <= 8) plan::mul_by_rule(*c.e, dst.p, x.p, x.n, y.p, y.n, false, c.rule);   // inline, no frame
    else if (dst_room >= padded || plan::slot_runs_as_is(*c.e, x.n, y.n, s, c.rule))
        plan::slot_product_in_rooms(*c.e, dst.p, x.p, x.n, y.p, y.n, s, c.rule);
    else {
        const auto mk = c.save();
        limb *t = c.take(padded);
        plan::slot_product_in_rooms(*c.e, t, x.p, x.n, y.p, y.n, s, c.rule);
        std::memcpy(dst.p, t, (x.n + y.n) * 8);
        c.restore(mk);
    }
    dst.n = x.n + y.n, dst.e2 = x.e2 + y.e2, dst.neg = x.neg ^ y.neg;
    trim(dst);
}

// ------------------------------------------------------------------ merges on one transform (shared spectra, dots)

// r[0 .. n) = x's magnitude shifted left by s bits, zero above (n >= x.n + ceil(s / 64) + 1)
void shifted_copy(limb *r, uint64_t n, const value &x, uint64_t s) noexcept {
    const uint64_t sw = s / 64, sb = s % 64;
    std::memset(r, 0, n * 8);
    if (!sb) {
        std::memcpy(r + sw, x.p, x.n * 8);
        return;
    }
    limb carry = 0;
    for (uint64_t i = 0; i < x.n; ++i) {
        r[sw + i] = x.p[i] << sb | carry;
        carry = x.p[i] >> (64 - sb);
    }
    r[sw + x.n] = carry;
}
void store_result(value &dst, const limb *r, uint64_t n, int64_t e2, uint32_t neg) noexcept {
    while (n && !r[n - 1]) --n;
    std::memcpy(dst.p, r, n * 8);
    dst.n = n, dst.e2 = n ? e2 : 0, dst.neg = n ? neg : 0;
}

// A product of the merge on the shared transform: its fresh side (transformed in its application, or for a dot's
// side forwarded there), its stored side (forwarded once, read by every product that names it).
struct fused_product {
    operand fresh, stored;
    uint8_t scaled;
    uint64_t shift;   // a dot's: the fresh side's left shift (bits) onto the other product's exponent
    int64_t e2;       // the product's exponent of two
    uint32_t neg;
};

// The merge on one transform where the route runs it (true), else false (the caller runs the products).
bool merge_fused(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
                 node_value &out) noexcept {
    const uint64_t len_r = b - mid;
    if (c.route == merge_route::products || c.route == merge_route::automatic) return false;   // measured: below
    const merge_program &m = c.prog;
    bool needed[4] = {};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1)
            for (int8_t q : m.out[x].prod)
                if (q >= 0) needed[q] = true;
    unsigned uses[6] = {};
    for (unsigned q = 0; q < m.nprod; ++q)
        if (needed[q]) ++uses[unsigned(m.prod[q].a)], ++uses[unsigned(m.prod[q].b)];
    fused_product fp[4]{};
    bool stored[6] = {}, shared = false, dot = false;
    for (unsigned q = 0; q < m.nprod; ++q) {
        if (!needed[q]) continue;
        const merge_product &mp = m.prod[q];
        const operand st = uses[unsigned(mp.b)] >= 2 ? mp.b : uses[unsigned(mp.a)] >= 2 ? mp.a : mp.b;
        fp[q] = {st == mp.b ? mp.a : mp.b, st, mp.scaled, 0, 0, 0};
        stored[unsigned(st)] = true;
        shared = shared || uses[unsigned(st)] >= 2;
    }
    for (unsigned x = 0; x < 3; ++x)
        if ((need >> x & 1) && m.out[x].prod[1] >= 0) dot = true;
    if (!shared && !dot) return false;
    // a deterministic first look (a function of the range only): fresh and stored sides each at most the node's terms
    // times a leaf's bits; far below series_pq16_min the merge runs its products without the exact bounds' sweeps
    if (2 * (b - a) * c.term_bits(b) / 64 + 64 < series_pq16_min) return false;
    auto val = [&](operand o) -> const value & { return operand_value(L, R, o); };
    if (c.e)
        for (unsigned q = 0; q < m.nprod; ++q)
            if (needed[q] && (!val(fp[q].fresh).n || !val(fp[q].stored).n)) return false;   // a zero: the products
    // exponents, signs and the dots' shifts (accounting: a fresh side may grow by its stored side's limbs)
    const int64_t scale = int64_t(c.F.term.stride) * int64_t(len_r);
    for (unsigned q = 0; q < m.nprod; ++q)
        if (needed[q]) {
            fp[q].e2 = val(fp[q].fresh).e2 + val(fp[q].stored).e2 + (fp[q].scaled ? scale : 0);
            fp[q].neg = val(fp[q].fresh).neg ^ val(fp[q].stored).neg;
        }
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1) || m.out[x].prod[1] < 0) continue;
        fused_product &p0 = fp[m.out[x].prod[0]], &p1 = fp[m.out[x].prod[1]];
        const int64_t lo = std::min(p0.e2, p1.e2);
        p0.shift = uint64_t(p0.e2 - lo), p1.shift = uint64_t(p1.e2 - lo);
    }
    // The transform's sizes from the plan-time bounds only (the same in the account and the run): an operand of part x
    // of its child's range has at most series_bits - series_twos mantissa bits (series_twos exact for D and U, 0 for
    // T); a dot's fresh side shifted onto the other product's exponent at most bits(f0) + max(0, E0 - E1 - e_lo(f1))
    // bits (E: the stored side's exact exponent and the scale; the fresh exponents are at least e_lo).
    auto range_of = [&](operand o, uint64_t &x, uint64_t &y, part &pt) {
        const unsigned i = unsigned(o);
        x = i < 3 ? a : mid, y = i < 3 ? mid : b, pt = part(i % 3);
    };
    uint64_t bits_cache[6], twos_cache[6];
    bool cached[6] = {};
    auto fill = [&](operand o) {
        const unsigned i = unsigned(o);
        if (cached[i]) return;
        uint64_t x, y;
        part pt;
        range_of(o, x, y, pt);
        bits_cache[i] = series_bits(c.F, pt, x, y), twos_cache[i] = series_twos(c.F, pt, x, y), cached[i] = true;
    };
    auto bits_of = [&](operand o) { fill(o); return bits_cache[unsigned(o)]; };
    auto twos_of_op = [&](operand o) { fill(o); return twos_cache[unsigned(o)]; };
    auto exact_twos = [&](operand o) { return unsigned(o) % 3 != 0; };   // D and U
    uint64_t A = 0, Bn = 0, fb[4] = {}, sb[4] = {};   // per product: its fresh and stored sides' bounds (limbs)
    for (unsigned q = 0; q < m.nprod; ++q) {
        if (!needed[q]) continue;
        uint64_t fbits = bits_of(fp[q].fresh) - twos_of_op(fp[q].fresh);
        for (unsigned x = 0; x < 3; ++x) {
            const merge_output &mo = m.out[x];
            if (!(need >> x & 1) || mo.prod[1] < 0) continue;
            const int other = mo.prod[0] == int8_t(q) ? mo.prod[1] : mo.prod[1] == int8_t(q) ? mo.prod[0] : -1;
            if (other < 0) continue;
            const fused_product &o = fp[other];
            if (!exact_twos(fp[q].stored) || !exact_twos(o.stored)) return false;   // not a shape of the programs
            const int64_t E0 = int64_t(twos_of_op(fp[q].stored)) + (fp[q].scaled ? scale : 0);
            const int64_t E1 = int64_t(twos_of_op(o.stored)) + (o.scaled ? scale : 0) + int64_t(twos_of_op(o.fresh));
            fbits = bits_of(fp[q].fresh) + uint64_t(std::max<int64_t>(0, E0 - E1));
        }
        fb[q] = fbits / 64 + 2, sb[q] = (bits_of(fp[q].stored) - twos_of_op(fp[q].stored)) / 64 + 1;
        A = std::max(A, fb[q] + 1);   // + the dot's spare limb
        Bn = std::max(Bn, sb[q]);
    }
    if (c.e)   // the run's operands within the bounds
        for (unsigned q = 0; q < m.nprod; ++q)
            if (needed[q]) {
                SBN4_INVARIANT(val(fp[q].fresh).n + (fp[q].shift + 63) / 64 + 1 < A + 1 && val(fp[q].stored).n <= Bn,
                               "series: a merge's operands within their plan-time bounds");
            }
    const uint64_t ring = A + Bn;
    merge_route route = c.route;   // a forced route: the transform it names wherever a merge runs one at all
    if (ring < series_pq16_min || route == merge_route::automatic) route = merge_route::products;
    if (route == merge_route::products) return false;
    // PQ16's dots and applications are run (the GCD's dots) to rings of series_pq16_max limbs: no larger even forced
    if (route == merge_route::pq16 && ring > series_pq16_max) return false;
    const uint64_t rn = A + Bn + 1;   // a dot's result: the sum's carry inside
    const auto mk = c.save();
    value *outs[3] = {&out.t, &out.d, &out.u};
    // the fresh sides of the dots: shifted, one complemented where the products' signs differ (over A limbs)
    auto fresh_side = [&](unsigned q, uint64_t width, bool complement) -> limb * {
        limb *t = c.take(width);
        if (!c.e) return t;
        shifted_copy(t, width, val(fp[q].fresh), fp[q].shift);
        if (complement)
            for (uint64_t i = 0; i < A; ++i) t[i] = ~t[i];
        return t;
    };
    // after a dot: the complemented pair's correction r += b1 - b1 B^A, then the sign
    auto finish_dot = [&](unsigned x, limb *r, bool opposite) {
        const fused_product &p0 = fp[m.out[x].prod[0]], &p1 = fp[m.out[x].prod[1]];
        uint32_t neg = p0.neg;
        if (opposite) {
            const value &b1 = val(p1.stored);
            const limb cy = core::add_n(r, r, b1.p, b1.n);
            if (cy) core::add_1(r + b1.n, rn - b1.n, cy);
            const limb bw = core::sub_n(r + A, r + A, b1.p, b1.n);
            const bool below = bw && rn > A + b1.n ? core::sub_1(r + A + b1.n, rn - A - b1.n, bw) : bw != 0;
            if (below) {   // |p0| < |p1|: the magnitude -r mod B^rn, the second product's sign
                for (uint64_t i = 0; i < rn; ++i) r[i] = ~r[i];
                core::add_1(r, rn, 1);
                neg = p1.neg;
            }
        }
        store_result(*outs[x], r, rn, std::min(p0.e2, p1.e2), neg);
    };
    if (route == merge_route::pq16) {
        spectrum_plan p{};
        const spectrum_use use{A, Bn, spectrum_mode::linear};
        if (!(dot ? plan::spectrum_query_dot(A, Bn, p) : plan::spectrum_query(ring, &use, 1, p)).ok()) {
            c.restore(mk);
            return false;
        }
        for (unsigned q = 0; q < m.nprod; ++q) {   // every application on this shape, directly
            if (!needed[q]) continue;
            uint64_t deficit = 0;
            const spectrum_use u{fb[q], sb[q], spectrum_mode::linear};   // the bounds: the same in the account
            if (!plan::spectrum_admits(plan::spectrum_shape(p), u, deficit) || deficit) {
                c.restore(mk);
                return false;
            }
        }
        const void *tables = nullptr;
        if (c.e) tables = plan::spectrum_tables(p, c.e->stack);
        else c.take((p.table_bytes + 7) / 8);
        void *spec[6] = {};
        for (unsigned o = 0; o < 6; ++o) {
            if (!stored[o]) continue;
            spec[o] = c.take((p.spectrum_bytes + 7) / 8);
            if (c.e) plan::spectrum_forward(p, tables, *c.e, spec[o], val(operand(o)).p, val(operand(o)).n);
            else c.need_scratch(p.forward_bytes);
        }
        for (unsigned x = 0; x < 3; ++x) {
            if (!(need >> x & 1)) continue;
            const merge_output &mo = m.out[x];
            if (mo.prod[1] >= 0) {   // a dot: both fresh sides forwarded too (consumed by it)
                const unsigned q0 = unsigned(mo.prod[0]), q1 = unsigned(mo.prod[1]);
                const bool opposite = fp[q0].neg != fp[q1].neg;
                const auto mk2 = c.save();
                limb *a0 = fresh_side(q0, A, false), *a1 = fresh_side(q1, A, opposite);
                void *s0 = c.take((p.spectrum_bytes + 7) / 8), *s1 = c.take((p.spectrum_bytes + 7) / 8);
                limb *r = c.take(rn);
                if (c.e) {
                    plan::spectrum_forward(p, tables, *c.e, s0, a0, A);
                    plan::spectrum_forward(p, tables, *c.e, s1, a1, A);
                    plan::spectrum_dot(p, tables, *c.e, r, rn, s0, spec[unsigned(fp[q0].stored)], s1,
                                       spec[unsigned(fp[q1].stored)], std::min(A, Bn), true);
                    finish_dot(x, r, opposite);
                } else
                    c.need_scratch(std::max(p.forward_bytes, plan::spectrum_dot_bytes(p, true)));
                c.restore(mk2);
                continue;
            }
            const unsigned q = unsigned(mo.prod[0]);
            const value &f = val(fp[q].fresh), &st = val(fp[q].stored);
            if (mo.plus == operand::none) {   // one product: straight into the output
                value &r = *outs[x];
                if (c.e) {
                    plan::spectrum_apply(p, tables, *c.e, r.p, f.p, f.n, spec[unsigned(fp[q].stored)], st.p, st.n,
                                         spectrum_mode::linear);
                    r.n = f.n + st.n, r.e2 = fp[q].e2, r.neg = fp[q].neg;
                    trim(r);
                } else {
                    c.need_scratch(p.apply_bytes);
                    r.n = f.n + st.n;
                }
                continue;
            }
            // a product plus an operand (hyper's T)
            const auto mk2 = c.save();
            value t{};
            t.p = c.take(f.n + st.n + 1);
            if (c.e) {
                plan::spectrum_apply(p, tables, *c.e, t.p, f.p, f.n, spec[unsigned(fp[q].stored)], st.p, st.n,
                                     spectrum_mode::linear);
                t.n = f.n + st.n, t.e2 = fp[q].e2, t.neg = fp[q].neg;
                trim(t);
                add(*outs[x], t, val(mo.plus));
            } else
                c.need_scratch(p.apply_bytes), outs[x]->n = std::max(f.n + st.n, val(mo.plus).n) + 2;
            c.restore(mk2);
        }
        c.restore(mk);
        return true;
    }
    // NTT48: one Flat two-term plan of fresh sides of A + 1 limbs (a dot's carry) and stored sides of Bn
    ntt48_plan q{};
    {
        const unsigned w = std::min(c.width, 8u);
        uint64_t best = UINT64_MAX;
        for (unsigned np = 4; np <= 10; ++np) {
            ntt48_plan t{};
            if (!plan::ntt48_query_mac(A + 1, Bn, np, t, w).ok()) continue;
            const uint64_t cost = plan::ntt48_flat_cost(t, w);
            if (cost < best) best = cost, q = t;
        }
        if (best == UINT64_MAX) {
            c.restore(mk);
            return false;
        }
    }
    const team_view tv = c.e ? team_part(c.e->team, 0, std::min<unsigned>(q.width > 1 ? q.width : 1,
                                                                            c.e->team.t ? c.e->team.width : 1))
                             : team_view{};
    const void *tables = nullptr;
    {
        limb *tb = c.take((q.table_bytes + 7) / 8);
        if (c.e) {
            frame tf(tb, q.table_bytes);
            tables = plan::ntt48_prepare(q, tf, tv);
        }
    }
    void *work = nullptr;
    if (c.e) work = c.e->stack.take(q.work_bytes, std::max<uint64_t>(q.work_alignment, 64));
    else c.at += q.work_bytes + std::max<uint64_t>(q.work_alignment, 64), c.peak = std::max(c.peak, c.at);
    const uint64_t qa = q.an, qb = q.bn;   // A + 1, Bn
    void *spec[6] = {};
    {
        void *st[4];
        const limb *src[4];
        unsigned count = 0;
        const auto mk2 = c.save();
        for (unsigned o = 0; o < 6; ++o) {
            if (!stored[o]) continue;
            spec[o] = c.take((plan::ntt48_spectrum_bytes(q) + 7) / 8);
            st[count] = spec[o];
            limb *pad = c.take(qb);   // the stored side at the plan's bn limbs
            if (c.e) {
                std::memset(pad, 0, qb * 8);
                std::memcpy(pad, val(operand(o)).p, val(operand(o)).n * 8);
            }
            src[count++] = pad;
        }
        if (c.e) plan::ntt48_forward_n(q, tables, st, src, count, work, tv);
        // the padded copies are dead now, but the spectra above them are not: keep the takes (LIFO frame)
        (void)mk2;
    }
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &mo = m.out[x];
        const auto mk2 = c.save();
        limb *r = c.take(std::max(rn, qa + qb));
        if (mo.prod[1] >= 0) {
            const unsigned q0 = unsigned(mo.prod[0]), q1 = unsigned(mo.prod[1]);
            const bool opposite = fp[q0].neg != fp[q1].neg;
            limb *a0 = fresh_side(q0, qa, false), *a1 = fresh_side(q1, qa, opposite);
            if (c.e) {
                plan::ntt48_mac(q, tables, r, a0, spec[unsigned(fp[q0].stored)], a1, spec[unsigned(fp[q1].stored)], work, tv);
                if (rn > qa + qb) std::memset(r + qa + qb, 0, (rn - qa - qb) * 8);
                finish_dot(x, r, opposite);
            }
        } else {
            const unsigned qq = unsigned(mo.prod[0]);
            limb *a = c.take(qa);
            if (c.e) {
                std::memset(a, 0, qa * 8);
                std::memcpy(a, val(fp[qq].fresh).p, val(fp[qq].fresh).n * 8);
                plan::ntt48_apply(q, tables, r, a, spec[unsigned(fp[qq].stored)], work, tv);
                if (mo.plus == operand::none) {
                    store_result(*outs[x], r, qa + qb, fp[qq].e2, fp[qq].neg);
                } else {
                    value t{};
                    t.p = r, t.n = qa + qb, t.e2 = fp[qq].e2, t.neg = fp[qq].neg;
                    trim(t);
                    // the sum into the output (its room holds it; r is apart)
                    add(*outs[x], t, val(mo.plus));
                }
            } else
                outs[x]->n = qa + qb;
        }
        c.restore(mk2);
    }
    c.restore(mk);
    return true;
}

// out (need) = L o R for L = [a, mid), R = [mid, b): out's rooms orooms (limbs), the products at the slots S
// fused: may run on one transform (a leaf batch's merges, one-term right children, never do: by structure, not size)
void merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
           node_value &out, const uint64_t *orooms, const merge_slots &S, bool fused = true) noexcept {
    const merge_program &m = c.prog;
    const uint64_t len_r = b - mid;
    if (!fused) {
    } else if (c.e) {
        if (merge_fused(c, L, R, a, mid, b, need, out)) return;
    } else {   // the account: the fused merge and the products both (a run falls back on a zero operand)
        const auto mk = c.save();
        node_value o2 = out;
        merge_fused(c, L, R, a, mid, b, need, o2);
        c.restore(mk);
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &o = m.out[x];
        value &r = *outs[x];
        auto product_into = [&](int8_t q, value &dst, uint64_t room) {
            const merge_product &mp = m.prod[q];
            product(c, dst, room, operand_value(L, R, mp.a), operand_value(L, R, mp.b), S.s[q]);
            if (mp.scaled && dst.n) dst.e2 += int64_t(c.F.term.stride) * int64_t(len_r);
        };
        const unsigned terms = (o.prod[0] >= 0) + (o.prod[1] >= 0) + (o.plus != operand::none);
        if (!terms) continue;   // no such output (U of hyper and binary series: 1)
        if (terms == 1 && o.prod[0] >= 0) {
            product_into(o.prod[0], r, orooms[x]);
            continue;
        }
        // a sum: the second term into the output (its product straight there, or the operand copied), the first
        // product into a temporary of its slot's padded shape, then added into the output in place (the second
        // temporary saved: lifetimes)
        if (o.prod[1] >= 0) product_into(o.prod[1], r, orooms[x]);
        else if (c.e) copy(r, operand_value(L, R, o.plus));
        else r.n = operand_value(L, R, o.plus).n;
        const auto mk = c.save();
        value p0{};
        const plan::slot &s0 = S.s[o.prod[0]];
        const uint64_t r0 = uint64_t(s0.an) + s0.bn + 1;
        p0.p = c.take(r0);
        product_into(o.prod[0], p0, r0);
        if (c.e) add_into(r, p0, c.e);
        else r.n = std::max(p0.n, r.n) + 2;
        SBN4_INVARIANT(!c.e || r.n <= orooms[x], "series: a sum within its room");
        c.restore(mk);
    }
}

// ---- The leaf batch on words (bsplit.md 4.4, libsbn v3's mul_1 batch) ----

// A leaf's parts at k as signed words, their powers of two folded in: false where one needs more than a word
struct word_leaf {
    limb t, d, u;
    uint32_t tn, dn, un;
};
bool product_word(const struct product &x, uint64_t k, limb &w, uint32_t &neg) noexcept {
    u128 v = x.cofactor;
    for (unsigned i = 0; i < x.nc; ++i)
        for (uint32_t e = 0; e < x.c[i].e; ++e)
            if ((v *= x.c[i].p) >> 64) return false;
    for (unsigned i = 0; i < x.nf; ++i) {
        const linear_factor &f = x.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 m = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        if (m >> 64) return false;
        for (uint32_t e = 0; e < f.power; ++e)
            if ((v *= m) >> 64) return false;
    }
    w = limb(v), neg = (x.sign0 + x.sign1 * (k & 1)) & 1;
    return true;
}
bool leaf_words(const series_facts &F, uint64_t k, word_leaf &o) noexcept {
    const series_term &t = F.term;
    if (t.first.present && k == t.begin) {
        o = {t.first.t, t.first.d, t.first.u, t.first.t ? t.first.t_negative : 0u, 0, 0};
        return true;
    }
    uint32_t sp = 0;
    limb p = 0;
    if (!product_word(t.P, k, p, sp) || !product_word(t.Q, k, o.d, o.dn)) return false;
    if (F.kind == recipe::common) {
        if (!product_word(t.R, k, o.u, o.un)) return false;
    } else
        o.u = 1, o.un = 0;
    __int128 a = 0;   // a(k): within 2^100 by the bound's check before (poly_bits_upper <= 64 at the batch's last k)
    for (int i = int(t.a_degree); i >= 0; --i) {
        a = a * __int128(k) + t.a[i];
        if (a > (__int128(1) << 100) || a < -(__int128(1) << 100)) return false;
    }
    const u128 am = u128(a < 0 ? -a : a), v = u128(p) * am;
    if (v >> 64) return false;
    o.t = limb(v), o.tn = v ? (sp ^ (a < 0 ? 1u : 0u)) : 0;
    return true;
}
// v's trailing zeros into its exponent (an integer of the word batch into a value)
void strip_into(value &dst, const limb *p, uint64_t n, uint32_t neg) noexcept {
    while (n && !p[n - 1]) --n;
    if (!n) {
        dst.n = 0, dst.e2 = 0, dst.neg = 0;
        return;
    }
    uint64_t z = 0;
    while (!p[z]) ++z;
    const unsigned b = unsigned(__builtin_ctzll(p[z]));
    const uint64_t m = n - z;
    for (uint64_t i = 0; i < m; ++i) dst.p[i] = b ? (p[i + z] >> b) | (i + z + 1 < n ? p[i + z + 1] << (64 - b) : 0) : p[i + z];
    dst.n = m;
    while (dst.n && !dst.p[dst.n - 1]) --dst.n;
    dst.e2 = int64_t(64 * z + b), dst.neg = neg;
}
// r[0 .. m) = |x| d +- |y| w over m limbs (m > max(xn, yn) + 1), the sign by the larger magnitude: returns its sign
uint32_t word_mac(limb *r, uint64_t m, const limb *x, uint64_t xn, uint32_t xs, limb d, const limb *y, uint64_t yn,
                  uint32_t ys, limb w) noexcept {
    for (uint64_t i = 0; i < m; ++i) r[i] = 0;
    if (xn) r[xn] = core::mul_1(r, x, xn, d);
    if (!yn || !w) return xn ? xs : 0;
    if (!xn || xs == ys) {
        const limb c = core::addmul_1(r, y, yn, w);
        core::add_1(r + yn, m - yn, c);
        return xn ? xs : ys;
    }
    const limb bw = core::submul_1(r, y, yn, w);
    if (core::sub_1(r + yn, m - yn, bw)) {   // below zero: the magnitude, y's sign
        for (uint64_t i = 0; i < m; ++i) r[i] = ~r[i];
        core::add_1(r, m, 1);
        return ys;
    }
    return xs;
}
// ---- The cancellation's vectors (series/cancel.hpp): a node's tracked exponents, U's then D's (2 primes entries) ----

uint64_t vec_limbs(const ctx &c) noexcept { return (4 * uint64_t(c.cp->primes) + 7) / 8; }
// A merge's meeting of its children's vectors l, r (U then D, np each): g = min(U_L, D_R) into g, U_L and D_R less it,
// the node's vectors (U_L + U_R, D_L + D_R) into v (when given): nonzero when g is.
// The blocks of 32 lanes where g is nonzero: bit i of the returned flags' word i / 64 (np at most 64 * 64 lanes per word
// of flags: blocks[0 .. np / 2048]).
unsigned cancel_meet(uint16_t *__restrict l, uint16_t *__restrict r, uint16_t *__restrict g, uint16_t *__restrict v,
                     uint32_t np, uint64_t *__restrict blocks) noexcept {
    uint16_t *__restrict ul = l, *__restrict dr = r + np;
    unsigned any = 0;
    for (uint32_t b = 0; b < np / 32; ++b) {
        uint16_t o = 0;
        for (uint32_t i = 32 * b; i < 32 * b + 32; ++i) {
            const uint16_t x = std::min(ul[i], dr[i]);
            ul[i] = uint16_t(ul[i] - x), dr[i] = uint16_t(dr[i] - x), g[i] = x;
            o |= x;
        }
        if (o) blocks[b / 64] |= uint64_t(1) << (b % 64), any = 1;
    }
    if (v) {
        const uint16_t *__restrict ur = r, *__restrict dl = l + np;
        for (uint32_t i = 0; i < np; ++i) v[i] = uint16_t(ul[i] + ur[i]);
        for (uint32_t i = 0; i < np; ++i) v[np + i] = uint16_t(dl[i] + dr[i]);
    }
    return any;
}
// A chain's step at k (a >= factored): Q(k)'s exponents against the chain's U (v[0 .. np)): g's odd words into w (their
// count), the rest of Q(k) into D (v[np ..)), R(k)'s into U (kept for after the merge: R(k) joins U at k + 1).
struct chain_step {
    uint16_t qi[cancel_max_list], qe[cancel_max_list], ri[cancel_max_list], re[cancel_max_list];
    unsigned nq, nr;
};
unsigned chain_take(const ctx &c, uint16_t *v, uint64_t k, limb *w, chain_step &st) noexcept {
    cancel_lists(c.feed, k, st.qi, st.qe, &st.nq, st.ri, st.re, &st.nr);
    const uint32_t np = c.cp->primes, *prime = c.ct->prime;
    unsigned nw = 0;
    limb cur = 1;
    for (unsigned i = 0; i < st.nq; ++i) {
        const uint16_t x = st.qi[i];
        const uint16_t m = std::min(v[x], st.qe[i]);
        v[x] = uint16_t(v[x] - m), v[np + x] = uint16_t(v[np + x] + st.qe[i] - m);
        for (uint16_t r = m; r; --r) {
            if (cur > UINT64_MAX / prime[x]) w[nw++] = cur, cur = 1;
            cur *= prime[x];
        }
    }
    if (cur > 1) w[nw++] = cur;
    return nw;
}
void chain_add(uint16_t *v, const chain_step &st) noexcept {
    for (unsigned i = 0; i < st.nr; ++i) v[st.ri[i]] = uint16_t(v[st.ri[i]] + st.re[i]);
}
// a chain's first term: its Q whole into D, its R into U
void chain_first(const ctx &c, uint16_t *v, uint64_t k) noexcept {
    chain_step st;
    cancel_lists(c.feed, k, st.qi, st.qe, &st.nq, st.ri, st.re, &st.nr);
    const uint32_t np = c.cp->primes;
    for (unsigned i = 0; i < st.nq; ++i) v[np + st.qi[i]] = uint16_t(v[np + st.qi[i]] + st.qe[i]);
    chain_add(v, st);
}

// The batch [a, b) on words where its level allows it (level::words): T' = T d + U t, D' = D d, U' = U u per term
// (hyper: U = 1), exact integers to the batch's end, then stripped into the outputs. The frame's takes are batch's.
void word_batch(ctx &c, const uint64_t *rooms, uint64_t a, uint64_t b, unsigned need, node_value &out, uint16_t *vec) noexcept {
    const uint64_t lr = leaf_room(c.F);
    const bool common = c.F.kind == recipe::common;
    const uint64_t accr[3] = {rooms[0], rooms[1], common ? rooms[2] : lr};
    const auto mk = c.save();
    limb *buf[2][3];
    for (auto &v : buf)
        for (unsigned x = 0; x < 3; ++x) v[x] = c.take(accr[x]);
    for (unsigned x = 0; x < 3; ++x) c.take(lr);   // (batch's leaf rooms: the same account)
    if (!c.e) {
        c.restore(mk);
        return;
    }
    uint64_t n[2][3] = {};
    uint32_t sg[2][3] = {};
    word_leaf w{};
    SBN4_INVARIANT(leaf_words(c.F, a, w), "series: a word batch's leaf");
    buf[0][0][0] = w.t, n[0][0] = w.t ? 1 : 0, sg[0][0] = w.tn;
    buf[0][1][0] = w.d, n[0][1] = 1, sg[0][1] = w.dn;
    buf[0][2][0] = w.u, n[0][2] = 1, sg[0][2] = w.un;
    unsigned cur = 0;
    const limb one = 1;
    // the chain's common factors (series/cancel.hpp): before the step at k, U and d by g; the node's vectors into vec
    const bool cancel = vec && common;
    chain_step st;
    if (cancel) {
        std::fill(vec, vec + 2 * c.cp->primes, uint16_t(0));
        if (a >= c.F.factored) chain_first(c, vec, a);
    }
    for (uint64_t k = a + 1; k < b; ++k) {
        SBN4_INVARIANT(leaf_words(c.F, k, w), "series: a word batch's leaf");
        if (cancel && k >= c.F.factored) {
            limb g[cancel_max_list];
            const unsigned ng = chain_take(c, vec, k, g, st);
            for (unsigned i = 0; i < ng; ++i) {
                n[cur][2] = cancel_divexact(buf[cur][2], n[cur][2], g[i]);
                limb inv = (3 * g[i]) ^ 2;
                for (int s = 0; s < 4; ++s) inv *= 2 - g[i] * inv;
                w.d *= inv;   // exact: g divides d
            }
        }
        limb *const *X = buf[cur], *const *Y = buf[cur ^ 1];
        const uint64_t *xn = n[cur];
        uint64_t *yn = n[cur ^ 1];
        const uint32_t *xs = sg[cur];
        uint32_t *ys = sg[cur ^ 1];
        const uint64_t m = std::max(xn[0], common ? xn[2] : 1) + 2;
        SBN4_INVARIANT(m <= accr[0] && xn[1] + 1 <= accr[1] && (!common || xn[2] + 1 <= accr[2]), "series: a word batch in its rooms");
        if (common) ys[0] = word_mac(Y[0], m, X[0], xn[0], xs[0] ^ w.dn, w.d, X[2], xn[2], xs[2] ^ w.tn, w.t);
        else ys[0] = word_mac(Y[0], m, X[0], xn[0], xs[0] ^ w.dn, w.d, &one, 1, w.tn, w.t);
        yn[0] = m;
        while (yn[0] && !Y[0][yn[0] - 1]) --yn[0];
        if (!yn[0]) ys[0] = 0;
        const limb cd = core::mul_1(Y[1], X[1], xn[1], w.d);
        yn[1] = xn[1] + (cd ? 1 : 0), Y[1][xn[1]] = cd, ys[1] = xs[1] ^ w.dn;
        if (common) {
            const limb cu = core::mul_1(Y[2], X[2], xn[2], w.u);
            yn[2] = xn[2] + (cu ? 1 : 0), Y[2][xn[2]] = cu, ys[2] = xs[2] ^ w.un;
        }
        cur ^= 1;
        if (cancel && k >= c.F.factored) chain_add(vec, st);
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1) strip_into(*outs[x], buf[cur][x], n[cur][x], sg[cur][x]);
    c.restore(mk);
}

// [a, b) term by term (b - a <= leaf): the first term's leaf, then merges with one-term right children (every leaf part
// computed, the intermediate nodes complete: a chain of left children needs them all; the last merge only what `need`
// asks). rooms: the node's (its level's: the accumulators' too), S: the merges' slots (an accumulator times one leaf).
void batch(ctx &c, const uint64_t *rooms, const merge_slots &S, uint64_t a, uint64_t b, unsigned need,
           node_value &out, uint16_t *vec) noexcept {
    const series_term &t = c.F.term;
    const uint64_t lr = leaf_room(c.F);
    const unsigned full = c.F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    const uint64_t accr[3] = {rooms[0], rooms[1], c.F.kind == recipe::common ? rooms[2] : lr};
    const auto mk = c.save();
    node_value acc[2], one{};
    for (node_value &v : acc) {
        v.t.p = c.take(accr[0]), v.d.p = c.take(accr[1]), v.u.p = c.take(accr[2]);
        if (!c.e) v.t.n = accr[0], v.d.n = accr[1], v.u.n = accr[2];
    }
    one.t.p = c.take(lr), one.d.p = c.take(lr), one.u.p = c.take(lr);
    auto leaf_of = [&](uint64_t k, node_value &v) {
        if (!c.e) {
            v.t.n = v.d.n = v.u.n = lr / 2;
            return;
        }
        if (t.first.present && k == t.begin) {
            v.t.p[0] = t.first.t, v.t.n = t.first.t ? 1 : 0, v.t.e2 = 0, v.t.neg = t.first.t ? t.first.t_negative : 0;
            v.d.p[0] = t.first.d, v.d.n = 1, v.d.e2 = 0, v.d.neg = 0;
            v.u.p[0] = t.first.u, v.u.n = 1, v.u.e2 = 0, v.u.neg = 0;
            for (value *x : {&v.t, &v.d, &v.u}) {   // the words' powers of two
                if (!x->n) continue;
                const unsigned z = unsigned(__builtin_ctzll(x->p[0]));
                x->p[0] >>= z, x->e2 = z;
            }
            return;
        }
        leaf_value(t, t.P, true, k, v.t);
        leaf_value(t, t.Q, false, k, v.d);
        if (c.F.kind == recipe::common) leaf_value(t, t.R, false, k, v.u);
        else v.u.p[0] = 1, v.u.n = 1, v.u.e2 = 0, v.u.neg = 0;
    };
    leaf_of(a, one);   // in the leaf rooms (a 128-bit factor needs their slack), then into the accumulator
    if (c.e) copy(acc[0].t, one.t), copy(acc[0].d, one.d), copy(acc[0].u, one.u);
    // the chain's common factors (series/cancel.hpp): before the merge at k, U_acc and Q(k) by g; the node's vectors
    const bool cancel = c.e && vec && c.F.kind == recipe::common;
    chain_step st;
    if (cancel) {
        std::fill(vec, vec + 2 * c.cp->primes, uint16_t(0));
        if (a >= c.F.factored) chain_first(c, vec, a);
    }
    unsigned cur = 0;
    for (uint64_t k = a + 1; k < b; ++k) {
        leaf_of(k, one);
        if (cancel && k >= c.F.factored) {
            limb g[cancel_max_list];
            const unsigned ng = chain_take(c, vec, k, g, st);
            for (unsigned i = 0; i < ng; ++i)
                acc[cur].u.n = cancel_divexact(acc[cur].u.p, acc[cur].u.n, g[i]),
                one.d.n = cancel_divexact(one.d.p, one.d.n, g[i]);
        }
        merge(c, acc[cur], one, a, k, k + 1, k + 1 == b ? need : full, acc[cur ^ 1], accr, S, false);
        cur ^= 1;
        if (cancel && k >= c.F.factored) chain_add(vec, st);
    }
    if (c.e)
        for (unsigned x = 0; x < 3; ++x) {
            if (!(need >> x & 1)) continue;
            const value *src = x == 0 ? &acc[cur].t : x == 1 ? &acc[cur].d : &acc[cur].u;
            value *dst = x == 0 ? &out.t : x == 1 ? &out.d : &out.u;
            copy(*dst, *src);
        }
    c.restore(mk);
}

// ------------------------------------------------------------------------------------- serial subtrees

// A serial subtree [a, b) halves at the term midpoint, so its level l has nodes of floor(len / 2^l) and
// ceil(len / 2^l) terms only; one bound per level serves them all (bsplit.md 3.5, libsbn v3's stage shape per depth).
// A level's rooms bound every node there: series_bits grows with the node's position and length (every factor and |a|
// grow with k), so the rightmost node of the longer length bounds the others' bits; the node holding the explicit first
// leaf (the leftmost, at begin) separately; the mantissa's exponent of two at least series_twos_min of the shorter
// length (exact series_exact_room for the root). The products' slots per level from those rooms.
constexpr unsigned max_levels = 64;
struct level {
    uint64_t room[3];
    plan::mul_need merge[4];   // the needs of its merges' products (their shapes: the next level's rooms)
    plan::mul_need leaf[4];    // of its leaf batches' (an accumulator in this level's rooms times one leaf)
    uint64_t hi;               // the longer of its two lengths
    uint8_t merges, batches;   // nodes of more than `leaf` terms here; of at most `leaf`
    uint8_t words;             // its batches on words (word_batch): every leaf part of the subtree a word, the rooms
                               // holding the batches' values with their powers of two
};
uint64_t level_room(const ctx &c, part x, uint64_t a, uint64_t b, uint64_t hi, uint64_t lo, bool root) noexcept {
    if (x == part::u && c.F.kind != recipe::common) return 1;   // unused (U = 1)
    if (root) return series_exact_room(c.F, x, a, b);
    uint64_t bits = series_bits(c.F, x, b - hi, b);
    const bool first = c.F.term.first.present && a == c.F.term.begin;
    if (first) bits = std::max(bits, series_bits(c.F, x, a, a + hi));
    const uint64_t tw = std::min(bits, series_twos_min(c.F, x, first ? lo - 1 : lo));
    return (bits - tw) / 64 + 4;
}
merge_slots slots_at(const ctx &c, const uint64_t *lr, const uint64_t *rr, const plan::mul_need *need) noexcept {
    merge_slots m{};
    for (unsigned q = 0; q < c.prog.nprod; ++q) {
        const merge_product &mp = c.prog.prod[q];
        m.s[q].an = operand_room(mp.a, lr, rr), m.s[q].bn = operand_room(mp.b, lr, rr), m.s[q].need = need[q];
    }
    return m;
}
uint64_t level_lo(uint64_t len, unsigned l) noexcept { return std::max<uint64_t>(len >> l, 1); }
uint64_t level_hi(uint64_t len, unsigned l) noexcept { return (len >> l) + ((len & ((uint64_t(1) << l) - 1)) != 0); }
// the batch's operand rooms: the accumulator's (non-common U a leaf's), one leaf's
void batch_rooms(const ctx &c, const uint64_t *room, uint64_t *accr, uint64_t *oner) noexcept {
    const uint64_t lr = leaf_room(c.F);
    accr[0] = room[0], accr[1] = room[1], accr[2] = c.F.kind == recipe::common ? room[2] : lr;
    oner[0] = oner[1] = oner[2] = lr;
}
// every leaf of a subtree ending at b on words: the parts at k = b - 1 bound the rest (the factors and the polynomial's
// bound grow with k) and the first leaf's words
bool words_fit(const ctx &c, uint64_t b) noexcept {
    if (b <= c.F.term.begin + (c.F.term.first.present ? 1 : 0)) return true;
    word_leaf w{};
    const series_term &t = c.F.term;
    if (!product_word(t.Q, b - 1, w.d, w.dn) || (c.F.kind == recipe::common && !product_word(t.R, b - 1, w.u, w.un)))
        return false;
    limb p = 0;
    uint32_t sp = 0;
    if (!product_word(t.P, b - 1, p, sp)) return false;
    long double am = 0, kk = 1;   // sum |a_i| k^i
    for (unsigned i = 0; i <= t.a_degree; ++i, kk *= (long double)(b - 1)) am += std::fabs((long double)t.a[i]) * kk;
    return am * (long double)p < 1.8e19L;
}
unsigned levels_of(const ctx &c, uint64_t a, uint64_t b, level *lv, bool slots) noexcept {
    const uint64_t len = b - a;
    unsigned n = 0;
    for (;;) {
        level &L = lv[n];
        const uint64_t hi = level_hi(len, n), lo = level_lo(len, n);
        for (unsigned x = 0; x < 3; ++x) L.room[x] = level_room(c, part(x), a, b, hi, lo, n == 0);
        L.hi = hi, L.merges = hi > c.leaf, L.batches = lo <= c.leaf, L.words = 0;
        if (L.batches && c.F.kind != recipe::binary && words_fit(c, b)) {
            const uint64_t twd = series_twos_min(c.F, part::d, lo), twu = series_twos_min(c.F, part::u, lo);
            L.words = twd <= 128 && twu <= 128;   // the rooms' slack (4 limbs) holds the working limbs and the twos
        }
        ++n;
        if (!L.merges) break;
        SBN4_INVARIANT(n < max_levels, "series: a serial subtree's levels");
    }
    if (slots)
        for (unsigned l = 0; l < n; ++l) {
            level &L = lv[l];
            if (L.merges) {
                const merge_slots m = slots_of(c, lv[l + 1].room, lv[l + 1].room);
                for (unsigned q = 0; q < 4; ++q) L.merge[q] = m.s[q].need;
            }
            if (L.batches) {
                uint64_t accr[3], oner[3];
                batch_rooms(c, L.room, accr, oner);
                const merge_slots m = slots_of(c, accr, oner);
                for (unsigned q = 0; q < 4; ++q) L.leaf[q] = m.s[q].need;
            }
        }
    return n;
}

// The account visits one node per (level, need, length) and replays the rest: a node's subtree is a function of its
// length, and every node of a level takes the same (its rooms, its children's, its products' slots: all its level's).
// The fused routes size their transforms by each merge's own bounds, so with a forced one the account visits every
// node.
// With the tree's cancellation (c.feed at a run, c.cp at the account), a node of at most span terms writes its vectors
// into vec (2 primes entries); a merge of two such children cancels g = min(U_L, D_R) first.
void snode(ctx &c, const level *lv, unsigned l, uint64_t a, uint64_t b, unsigned need, node_value &out,
           uint64_t *memo, uint16_t *vec) noexcept {
    const level &L = lv[l];
    const bool leafy = b - a <= c.leaf;
    uint64_t *k = nullptr, at0 = 0, peak0 = 0;
    if (memo) {
        k = &memo[(uint64_t(l) * 8 + need) * 2 + (b - a == L.hi)];
        if (*k != UINT64_MAX) {
            c.peak = std::max(c.peak, c.at + *k);
            return;
        }
        at0 = c.at, peak0 = c.peak, c.peak = c.at;
    }
    if (leafy && L.words && c.opt.words) word_batch(c, L.room, a, b, need, out, vec);
    else if (leafy) {
        uint64_t accr[3], oner[3];
        batch_rooms(c, L.room, accr, oner);
        batch(c, L.room, slots_at(c, accr, oner, L.leaf), a, b, need, out, vec);
    } else {
        const uint64_t m = a + (b - a) / 2;
        const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
        const level &C = lv[l + 1];
        const auto mk = c.save();
        node_value Lv{}, Rv{};
        value *lp[3] = {&Lv.t, &Lv.d, &Lv.u}, *rp[3] = {&Rv.t, &Rv.d, &Rv.u};
        for (unsigned x = 0; x < 3; ++x) {
            if (nl >> x & 1) lp[x]->p = c.take(C.room[x]), lp[x]->n = c.e ? 0 : C.room[x];
            if (nr >> x & 1) rp[x]->p = c.take(C.room[x]), rp[x]->n = c.e ? 0 : C.room[x];
        }
        // the children's vectors where they carry them (each of at most span terms), and g's room (at most D_R)
        const bool cancel = c.cp && b - a <= 2 * uint64_t(c.cp->span) && (!c.e || c.feed);
        uint16_t *vl = nullptr, *vr = nullptr, *ge = nullptr;
        limb *gl = nullptr;
        if (cancel) {
            vl = reinterpret_cast<uint16_t *>(c.take(vec_limbs(c))), vr = reinterpret_cast<uint16_t *>(c.take(vec_limbs(c)));
            ge = reinterpret_cast<uint16_t *>(c.take(vec_limbs(c) / 2 + 1));
            gl = c.take(C.room[1] + 2);
        }
        snode(c, lv, l + 1, a, m, nl, Lv, memo, vl);
        snode(c, lv, l + 1, m, b, nr, Rv, memo, vr);
        if (cancel && c.e) {
            const uint32_t np = c.cp->primes;
            uint64_t blocks[cancel_max_blocks / 64] = {};
            const unsigned any = cancel_meet(vl, vr, ge, vec, np, blocks);
            if (any) {
                const uint64_t gn = cancel_expand(gl, c.ct->prime, ge, np, blocks);
                Lv.u.n = cancel_div(Lv.u.p, Lv.u.n, gl, gn);
                Rv.d.n = cancel_div(Rv.d.p, Rv.d.n, gl, gn);
            }
        }
        merge(c, Lv, Rv, a, m, b, need, out, L.room, slots_at(c, C.room, C.room, L.merge), true);
        c.restore(mk);
    }
    if (memo) *k = c.peak - at0, c.peak = std::max(peak0, c.peak);
}

// With the tree's cancellation, the subtree's feed (its factored terms in order, as its leaves come).
void serial_root(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    level lv[max_levels];
    levels_of(c, a, b, lv, true);
    const auto mk = c.save();
    cancel_feed *const feed0 = c.feed;
    c.feed = nullptr;
    if (const uint64_t from = std::max(a, c.F.factored); c.cp && from < b) {
        limb *fs = c.take(c.cp->feed_bytes / 8);
        if (c.e) c.feed = cancel_open(*c.cp, *c.ct, from, b, fs);
    }
    const bool replay = !c.e && (c.route == merge_route::automatic || c.route == merge_route::products);
    if (!replay) snode(c, lv, 0, a, b, need, out, nullptr, nullptr);
    else {
        uint64_t memo[max_levels * 16];
        std::fill(memo, memo + max_levels * 16, UINT64_MAX);
        snode(c, lv, 0, a, b, need, out, memo, nullptr);
    }
    c.feed = feed0;
    c.restore(mk);
}

// ------------------------------------------------------------------------------------- the cost estimate

// A product's time (ns) on up to `threads` ranks: the tuning's measured route by the total at the width the rule
// takes (tuning::bcost.total serial, bcost_w[class].total on a team: lines per 1/8 octave, timed at an = 3 bn), an
// unbalanced shape as chunks of 3 bn x bn; below the measured totals (3 tune_bcost_bn_lo) quadratic from there, above
// the last measured piece (the tuner's cost_an) n log n from there. Choices only (bsplit.md 3.2).
double line_at(const plan::key_table<uint32_t, plan::cost_line> &t, uint64_t T) noexcept {
    const plan::cost_line &l = plan::query(t, T);
    return double(l.base) + double(l.per_limb) * double(T);
}
double product_ns(const plan::tuning &tu, uint64_t an, uint64_t bn, unsigned threads) noexcept {
    if (!an || !bn) return 0;
    if (an < bn) std::swap(an, bn);
    if (an > 3 * bn) return double((an + 3 * bn - 1) / (3 * bn)) * product_ns(tu, 3 * bn, bn, threads);
    const uint64_t T = an + bn;
    const unsigned w = plan::team_width_for(T, threads);
    const auto *tab = &tu.bcost.total;
    const unsigned wc = threads > 8 && T >= plan::ntt48_team_handover(threads, false) ? 16 : w;
    if (wc > 1 && tu.bcost_w[plan::unbal_width_index(wc)].total.count) tab = &tu.bcost_w[plan::unbal_width_index(wc)].total;
    if (!tab->count) return 0.4 * double(T) * std::log2(double(T));
    constexpr uint64_t lo = 3 * plan::tune_bcost_bn_lo;
    if (T < lo) return std::max(line_at(*tab, lo), 1.0) * double(T) * double(T) / double(lo * lo);
    const uint64_t hi = tab->count >= 2 ? tab->key[tab->count - 2] : lo;   // the last finite key
    if (T > hi && hi > lo)
        return line_at(*tab, hi) * double(T) / double(hi) * std::log2(double(T)) / std::log2(double(hi));
    return std::max(line_at(*tab, T), 1.0);
}
// the sums' and copies' passes: about 0.5 ns a limb on one rank, on up to exec_copy_width from exec_copy_min
double pass_ns(uint64_t limbs, unsigned threads) noexcept {
    const unsigned w = limbs >= exec_copy_min ? std::min(threads, exec_copy_width) : 1;
    return 0.5 * double(limbs) / double(w);
}
// a merge's products and sums at children's rooms lr, rr
double merge_ns(const ctx &c, const uint64_t *lr, const uint64_t *rr, unsigned need, unsigned threads) noexcept {
    double ns = 0;
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &o = c.prog.out[x];
        uint64_t sum = 0;
        for (int8_t q : o.prod)
            if (q >= 0) {
                const merge_product &mp = c.prog.prod[q];
                const uint64_t an = operand_room(mp.a, lr, rr), bn = operand_room(mp.b, lr, rr);
                ns += product_ns(*c.tu, an, bn, threads), sum = std::max(sum, an + bn);
            }
        if (o.prod[1] >= 0 || o.plus != operand::none) ns += pass_ns(2 * sum, threads);
    }
    return ns;
}
// a serial subtree on `threads` ranks: per level its merges (its nodes of more than leaf terms) at the next level's
// rooms, its leaf batches' merges (a batch of L terms: L - 1) at about half the level's rooms times one leaf. A level
// has nodes of two consecutive lengths at most (the halves of k and k + 1 are k / 2 or k / 2 + 1 rounded).
double serial_ns(const ctx &c, uint64_t a, uint64_t b, unsigned need, unsigned threads) noexcept {
    level lv[max_levels];
    const unsigned n = levels_of(c, a, b, lv, false);
    const uint64_t lr = leaf_room(c.F);
    uint64_t len[2] = {b - a, 0}, cnt[2] = {1, 0};   // the level's lengths and their node counts
    double ns = 0;
    for (unsigned l = 0; l < n; ++l) {
        uint64_t merges = 0, batch_merges = 0, nlen[2] = {0, 0}, ncnt[2] = {0, 0};
        for (unsigned i = 0; i < 2; ++i) {
            if (!cnt[i]) continue;
            if (len[i] <= c.leaf) {
                batch_merges += cnt[i] * (len[i] - 1);
                continue;
            }
            merges += cnt[i];
            for (const uint64_t h : {len[i] / 2, len[i] - len[i] / 2}) {   // the children
                unsigned j = 0;
                while (j < 2 && ncnt[j] && nlen[j] != h) ++j;
                SBN4_INVARIANT(j < 2, "series: two lengths a level");
                nlen[j] = h, ncnt[j] += cnt[i];
            }
        }
        const unsigned nd = l == 0 ? need : need_t | need_d | need_u;
        if (merges && l + 1 < n) ns += double(merges) * merge_ns(c, lv[l + 1].room, lv[l + 1].room, nd, threads);
        if (batch_merges) {
            uint64_t half[3], one[3];
            for (unsigned x = 0; x < 3; ++x) half[x] = lv[l].room[x] / 2 + 1, one[x] = lr / 2;
            ns += double(batch_merges) * merge_ns(c, half, one, need_t | need_d | need_u, 1);
        }
        len[0] = nlen[0], len[1] = nlen[1], cnt[0] = ncnt[0], cnt[1] = ncnt[1];
    }
    return ns;
}

// ------------------------------------------------------------------------------------- top nodes and forks

// A fork's own cost (two regions on the team, the parts' accounts) and the least serial estimate worth a fork
// (2026-11-02, W8 pinned, forks against the serial subtree on the whole team: from an estimate of 50 us, about 0.17 ms
// measured, every fork won: Chudnovsky 1000 terms 0.23 -> 0.17 ms, 2000 0.49 -> 0.24, e 10^4 0.54 -> 0.22, log 2 10^4
// 0.68 -> 0.19, zeta(3) 3000 0.67 -> 0.21; from 10 us the smaller ones lost: Chudnovsky 600 terms 0.13 -> 0.16 ms).
constexpr double fork_ns = 20000, fork_min_ns = 50000;
// The stack a fork part's leader runs on (a worker's): the recursion, the level tables, the products' leader code.
constexpr uint64_t part_stack = 128 << 10;

// The cut of [a, b) for a fork of parts in the ratio theta : 1 - theta (bsplit.md 3.5)
uint64_t split_point(const ctx &c, uint64_t a, uint64_t b, double theta) noexcept {
    if (c.opt.split == tree_split::midpoint) return a + uint64_t(double(b - a) * theta);
    auto mass = [&](uint64_t x, uint64_t y) {
        double s = double(series_bits(c.F, part::t, x, y)) + double(series_bits(c.F, part::d, x, y));
        if (c.F.kind == recipe::common) s += double(series_bits(c.F, part::u, x, y));
        return s;
    };
    const double target = theta * mass(a, b);
    uint64_t lo = a + 1, hi = b - 1;   // the least m with mass(a, m) >= target
    while (lo < hi) {
        const uint64_t m = lo + (hi - lo) / 2;
        if (mass(a, m) >= target) hi = m;
        else lo = m + 1;
    }
    return lo;
}

// The forks of a tree, decided once at its root and accounted once (each part's frame and workers' stack): nodes in
// preorder, a fork's two parts after it; a part that does not fork is a serial subtree.
constexpr unsigned max_fork_nodes = 2 * team_max_width;
struct fork_node {
    uint64_t a, b, mid;
    uint64_t bytes[2], stack[2];   // a fork's parts' accounts
    unsigned need, width, w0;
    int child[2];
    bool fork;
};
struct fork_plan {
    fork_node n[max_fork_nodes];
    unsigned count = 0;
};

// The least estimate of [a, b) on `threads` ranks over the serial subtree and the forks (each part again either);
// with a plan, the decisions of the least into it (node *idx, the parts after it).
double best_ns(const ctx &c, uint64_t a, uint64_t b, unsigned need, unsigned threads, fork_plan *fp, int *idx) noexcept {
    const double ser = serial_ns(c, a, b, need, threads);
    if (fp) {
        SBN4_INVARIANT(fp->count < max_fork_nodes, "series: a tree's fork nodes");
        *idx = int(fp->count);
        fp->n[fp->count++] = fork_node{a, b, 0, {0, 0}, {0, 0}, need, threads, 0, {-1, -1}, false};
    }
    if (!c.opt.forks || threads < 2 || b - a < 4 * c.leaf || ser < fork_min_ns) return ser;
    const unsigned w0 = threads / 2, w1 = threads - w0;
    const uint64_t m = split_point(c, a, b, double(w0) / double(threads));
    if (m <= a || m >= b) return ser;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    uint64_t lr[3], rr[3];
    for (unsigned x = 0; x < 3; ++x) lr[x] = level_room(c, part(x), a, m, 0, 0, true), rr[x] = level_room(c, part(x), m, b, 0, 0, true);
    const unsigned mark = fp ? fp->count : 0;
    int i0 = -1, i1 = -1;
    const double f = merge_ns(c, lr, rr, need, threads) + fork_ns +
                     std::max(best_ns(c, a, m, nl, w0, fp, &i0), best_ns(c, m, b, nr, w1, fp, &i1));
    if (f >= ser) {
        if (fp) fp->count = mark;
        return ser;
    }
    if (fp) {
        fork_node &N = fp->n[*idx];
        N.fork = true, N.mid = m, N.w0 = w0, N.child[0] = i0, N.child[1] = i1;
    }
    return f;
}

void top(ctx &c, fork_plan &fp, int idx, node_value &out) noexcept;

struct fork_job {
    const ctx *parent;
    fork_plan *fp;
    int child[2];
    node_value *out[2];
};
void fork_part(void *p, unsigned part, const exec &pe) {
    const fork_job &j = *static_cast<const fork_job *>(p);
    const ctx &P = *j.parent;
    ctx c(P.F, P.opt, &pe, pe.team.t ? pe.team.width : 1, *P.tu);
    c.rule.loaded = P.opt.loaded != 0;   // the other part runs at once (bsplit.md 3.10)
    c.cp = P.cp, c.ct = P.ct;
    top(c, *j.fp, j.child[part], *j.out[part]);
}

// A top node (out's rooms: series_exact_room): a serial subtree, or a fork: the two parts at once on parts of the team
// (exec_fork; each part's frame its account, into the plan by the account), then the merge on the whole of it.
void top(ctx &c, fork_plan &fp, int idx, node_value &out) noexcept {
    const fork_node &N = fp.n[idx];
    if (!N.fork) return serial_root(c, N.a, N.b, N.need, out);
    const uint64_t a = N.a, m = N.mid, b = N.b;
    const unsigned need = N.need, w0 = N.w0, w1 = c.width - w0;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    uint64_t lr[3], rr[3], orr[3];
    for (unsigned x = 0; x < 3; ++x)
        lr[x] = level_room(c, part(x), a, m, 0, 0, true), rr[x] = level_room(c, part(x), m, b, 0, 0, true),
        orr[x] = level_room(c, part(x), a, b, 0, 0, true);
    const auto mk = c.save();
    node_value L{}, R{};
    value *lp[3] = {&L.t, &L.d, &L.u}, *rp[3] = {&R.t, &R.d, &R.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (nl >> x & 1) lp[x]->p = c.take(lr[x]), lp[x]->n = c.e ? 0 : lr[x];
        if (nr >> x & 1) rp[x]->p = c.take(rr[x]), rp[x]->n = c.e ? 0 : rr[x];
    }
    if (!c.e) {   // the parts' accounts on their widths, into the plan
        ctx c0(c.F, c.opt, nullptr, w0, *c.tu), c1(c.F, c.opt, nullptr, w1, *c.tu);
        c0.rule.loaded = c1.rule.loaded = c.opt.loaded != 0;   // as fork_part runs them
        c0.cp = c1.cp = c.cp;
        c0.cache = c1.cache = c.cache;
        node_value t0{}, t1{};
        top(c0, fp, N.child[0], t0);
        top(c1, fp, N.child[1], t1);
        fork_node &W = fp.n[idx];
        W.bytes[0] = c0.peak + 64, W.bytes[1] = c1.peak + 64, W.stack[0] = c0.stack, W.stack[1] = c1.stack;
        c.need_scratch(W.bytes[0] + W.bytes[1] + 128);
        c.stack = std::max({c.stack, c0.stack, c1.stack, part_stack});
    } else {
        fork_job j{&c, &fp, {N.child[0], N.child[1]}, {&L, &R}};
        exec_fork(*c.e, w0, N.bytes[0], N.bytes[1], fork_part, &j);
    }
    merge(c, L, R, a, m, b, need, out, orr, slots_of(c, lr, rr), true);
    c.restore(mk);
}

void tree_body(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept;

// The tree of [a, b) on c's width: its forks decided, the parts accounted (the account of a run's), then run or
// accounted.
void tree(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    need &= c.F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;   // the recipe's outputs (U = 1)
    // the leaf chains' cancellation: the plan over the tree's factored terms, its root tables before the forks (their
    // parts read them), each serial subtree's feed in its own frame (serial_root), the vectors in snode
    cancel_plan cpl;
    cancel_tables ctb{};
    const auto mk = c.save();
    const cancel_plan *const cp0 = c.cp;
    const cancel_tables *const ct0 = c.ct;
    const bool by_rule = !c.opt.gcd_rule || (c.width >= cancel_min_width && b - a >= cancel_min_tree);
    if (c.opt.gcd && c.opt.gcd < 32 && by_rule && !c.cp &&
        cancel_query(c.F, std::max(a, c.F.factored), b, uint32_t(1) << c.opt.gcd, cpl)) {
        limb *st = c.take(cpl.table_bytes / 8);
        c.need_scratch(cpl.prepare_bytes + 64);
        if (c.e) ctb = cancel_prepare(cpl, *c.e, st);
        c.cp = &cpl, c.ct = &ctb;
    }
    tree_body(c, a, b, need, out);
    c.cp = cp0, c.ct = ct0;
    c.restore(mk);
}
void tree_body(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    fork_plan fp;
    int root = 0;
    const double est = best_ns(c, a, b, need, c.width, &fp, &root);
    if (!c.e) c.ns += est;
    if (c.e && fp.n[0].fork) {
        ctx acc(c.F, c.opt, nullptr, c.width, *c.tu);
        need_cache cache{};
        acc.cache = &cache;
        acc.cp = c.cp;
        node_value t{};
        top(acc, fp, 0, t);
    }
    top(c, fp, 0, out);
}

// ------------------------------------------------------------------------------------- the limited chain

int64_t top_bit(const value &v) noexcept {   // the position past the top bit (v nonzero)
    return v.e2 + int64_t(64 * (v.n - 1)) + int64_t(64 - __builtin_clzll(v.p[v.n - 1]));
}
// v without its limbs wholly below bit `cut` (a view: the window and the exponent)
void window_from(value &v, int64_t cut) noexcept {
    if (!v.n || cut <= v.e2) return;
    const uint64_t k = uint64_t(cut - v.e2) / 64;
    if (k >= v.n) {
        v.n = 0, v.e2 = 0, v.neg = 0;
        return;
    }
    v.p += k, v.n -= k, v.e2 += int64_t(64 * k);
}

// The resident backend (series/ops.hpp): handles are slots of frame storage taken in LIFO order (an account when the
// context has no exec: sizes only, the bounds it is given).
struct resident {
    ctx &c;
    struct slot {
        value v;
        limb *base;
        uint64_t room;
        ctx::mark mk;
    };
    slot s[32];
    unsigned count = 0;

    explicit resident(ctx &cc) noexcept : c(cc), s{} {}
    static resident &of(void *p) noexcept { return *static_cast<resident *>(p); }
    static series_handle make(void *p, uint64_t room) noexcept {
        resident &r = of(p);
        SBN4_INVARIANT(r.count < 32, "series: the resident backend's handles");
        slot &k = r.s[r.count];
        k.mk = r.c.save();
        k.base = r.c.take(room), k.room = room;
        k.v = value{k.base, r.c.e ? 0 : room, 0, 0, 0};
        return {r.count++};
    }
    static void release(void *p, series_handle h) noexcept {
        resident &r = of(p);
        SBN4_INVARIANT(h.id + 1 == r.count, "series: handles released in the reverse order of their making");
        r.c.restore(r.s[h.id].mk);
        --r.count;
    }
    static series_meta meta(void *p, series_handle h) noexcept {
        const value &v = of(p).s[h.id].v;
        series_meta m{v.n, v.e2, v.neg, 0, 0};
        if (of(p).c.e && v.n) m.top = top_bit(v);
        return m;
    }
    value &fresh(series_handle h) noexcept {   // an output: written from its room's base
        slot &k = s[h.id];
        k.v.p = k.base;
        return k.v;
    }
    static void node(void *p, uint64_t a, uint64_t b, unsigned need, series_handle t, series_handle d, series_handle u) noexcept {
        resident &r = of(p);
        node_value nv{};
        if (need & need_t) nv.t = r.fresh(t);
        if (need & need_d) nv.d = r.fresh(d);
        if (need & need_u) nv.u = r.fresh(u);
        tree(r.c, a, b, need, nv);
        if (!r.c.e) {   // the account: the bounds
            if (need & need_t) nv.t.n = r.s[t.id].room;
            if (need & need_d) nv.d.n = r.s[d.id].room;
            if (need & need_u) nv.u.n = r.s[u.id].room;
        }
        if (need & need_t) r.s[t.id].v = nv.t;
        if (need & need_d) r.s[d.id].v = nv.d;
        if (need & need_u) r.s[u.id].v = nv.u;
    }
    // the product at the slot of the generic code's bounds xb, yb (the operands' rooms from their windows hold them)
    static void mul(void *p, series_handle out, series_handle x, series_handle y, uint64_t xb, uint64_t yb) noexcept {
        resident &r = of(p);
        const value a = r.s[x.id].v, b = r.s[y.id].v;
        if (r.c.e)
            SBN4_INVARIANT(a.n <= xb && b.n <= yb && r.s[x.id].base + r.s[x.id].room >= a.p + xb &&
                               r.s[y.id].base + r.s[y.id].room >= b.p + yb,
                           "series: a product's operands within their bounds and rooms");
        const plan::slot sl = site(r.c, xb, yb);
        if (!r.c.e) r.c.ns += product_ns(*r.c.tu, xb, yb, r.c.width);
        product(r.c, r.fresh(out), r.s[out.id].room, a, b, sl);
    }
    static void add(void *p, series_handle out, series_handle x, series_handle y) noexcept {
        resident &r = of(p);
        const value a = r.s[x.id].v, b = r.s[y.id].v;
        value &o = r.fresh(out);
        if (r.c.e) sbn4::series::add(o, a, b, r.c.e);
        else o.n = std::max(a.n, b.n) + 2;
    }
    static void scale(void *p, series_handle h, int64_t e) noexcept {
        value &v = of(p).s[h.id].v;
        if (of(p).c.e && v.n) v.e2 += e;
    }
    static void window(void *p, series_handle h, int64_t cut) noexcept {
        if (of(p).c.e) window_from(of(p).s[h.id].v, cut);
    }
    static void truncate(void *p, series_handle h, uint64_t keep) noexcept {
        value &v = of(p).s[h.id].v;
        if (of(p).c.e) series_truncate(v, keep);
        else v.n = std::min(v.n, keep);
    }
    static void assign(void *p, series_handle r, series_handle h, uint64_t keep) noexcept {
        resident &x = of(p);
        value v = x.s[h.id].v;
        value &o = x.fresh(r);
        if (!x.c.e) {
            o.n = std::min(v.n, keep);
            return;
        }
        series_truncate(v, keep);
        SBN4_INVARIANT(v.n <= x.s[r.id].room, "series: an assignment within its room");
        if (v.n >= exec_copy_min) exec_copy(*x.c.e, o.p, v.p, v.n);
        else std::memcpy(o.p, v.p, v.n * 8);
        o.n = v.n, o.e2 = v.e2, o.neg = v.neg;
    }
    static void compact(void *p, series_handle h, uint64_t keep) noexcept {
        resident &x = of(p);
        SBN4_INVARIANT(h.id + 1 == x.count, "series: the last handle made compacts");
        slot &k = x.s[h.id];
        value v = k.v;
        if (x.c.e) {
            series_truncate(v, keep);
            std::memmove(k.base, v.p, v.n * 8);
        }
        limb *const base = k.base;
        x.c.restore(k.mk);   // the room again from the same mark: the same base, keep limbs
        k.base = x.c.take(keep), k.room = keep;
        SBN4_INVARIANT(!x.c.e || k.base == base, "series: a compacted handle keeps its base");
        k.v = x.c.e ? value{k.base, v.n, v.e2, v.neg, 0} : value{nullptr, std::min(v.n, keep), 0, 0, 0};
    }
    static void read(void *p, series_handle h, value &out) noexcept {
        if (of(p).c.e) copy(out, of(p).s[h.id].v);
    }
    series_backend backend() noexcept {
        return {this, make, release, meta, node, mul, add, scale, window, truncate, assign, compact, read};
    }
};

// the chain on the resident backend into out.t, out.d
void chain(ctx &c, const uint64_t *cut, unsigned m, double bits, node_value &out) noexcept {
    resident r{c};
    const series_backend B = r.backend();
    const uint64_t room = series_chain_room(c.F, cut, m, bits);
    const series_handle n = B.make(&r, room), d = B.make(&r, room);
    series_chain(c.F, B, cut, m, bits, n, d);
    B.read(&r, n, out.t), B.read(&r, d, out.d);
    B.release(&r, d), B.release(&r, n);
}

}  // namespace

void series_truncate(value &v, uint64_t w) noexcept {
    if (v.n <= w) return;
    const uint64_t d = v.n - w;
    v.p += d, v.n = w, v.e2 += int64_t(64 * d);
}

uint64_t series_limited_room(const series_facts &F, const uint64_t *cut, unsigned m, double bits) noexcept {
    return series_chain_room(F, cut, m, bits);
}

// the value operations of the resident engine, for other backends (the gate's test backend)
void series_value_mul(const exec &e, value &r, const value &x, const value &y) noexcept {
    if (!x.n || !y.n) {
        r.n = 0, r.neg = 0, r.e2 = 0;
        return;
    }
    const status st = sbn4::mul(e, r.p, x.p, x.n, y.p, y.n);
    SBN4_INVARIANT(st.ok(), "series: a product within its frame");
    r.n = x.n + y.n, r.e2 = x.e2 + y.e2, r.neg = x.neg ^ y.neg;
    trim(r);
}
void series_value_add(value &r, const value &x, const value &y) noexcept { add(r, x, y); }
void series_window(value &v, int64_t cut) noexcept { window_from(v, cut); }
int64_t series_top(const value &v) noexcept { return v.n ? top_bit(v) : 0; }

uint64_t series_limited_bytes(const series_facts &F, const uint64_t *cut, unsigned m, double bits, const series_tree &t,
                              unsigned threads, uint64_t *worker_stack, double *ns) noexcept {
    ctx c(F, t, nullptr, threads);
    need_cache cache{};
    c.cache = &cache;
    node_value out{};
    chain(c, cut, m, bits, out);
    if (worker_stack) *worker_stack = c.stack;
    if (ns) *ns = c.ns;
    return c.peak + 64;
}

void series_limited(const series_facts &F, const uint64_t *cut, unsigned m, double bits, const series_tree &t,
                    const exec &e, node_value &out) noexcept {
    ctx c(F, t, &e, e.team.t ? e.team.width : 1);
    frame_scope scope(e.stack);
    chain(c, cut, m, bits, out);
}

uint64_t series_exact_room(const series_facts &F, part x, uint64_t a, uint64_t b) noexcept {
    return (series_bits(F, x, a, b) - series_twos(F, x, a, b)) / 64 + 4;
}

uint64_t series_exact_bytes(const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &t,
                            unsigned threads, uint64_t *worker_stack) noexcept {
    ctx c(F, t, nullptr, threads);
    need_cache cache{};
    c.cache = &cache;
    node_value out{};
    tree(c, a, b, need, out);
    if (worker_stack) *worker_stack = c.stack;
    return c.peak + 64;
}

void series_exact(const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &t, const exec &e,
                  node_value &out) noexcept {
    ctx c(F, t, &e, e.team.t ? e.team.width : 1);
    frame_scope scope(e.stack);
    tree(c, a, b, need, out);
}

namespace {
// a merge at the top node [a, b) of the children's own rooms (the account when the exec is null)
void one_merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
               node_value &out) noexcept {
    uint64_t lr[3], rr[3], orr[3];
    for (unsigned x = 0; x < 3; ++x)
        lr[x] = level_room(c, part(x), a, mid, 0, 0, true), rr[x] = level_room(c, part(x), mid, b, 0, 0, true),
        orr[x] = level_room(c, part(x), a, b, 0, 0, true);
    merge(c, L, R, a, mid, b, need, out, orr, slots_of(c, lr, rr), true);
}
}  // namespace

uint64_t series_merge_bytes(const series_facts &F, uint64_t a, uint64_t mid, uint64_t b, unsigned need, merge_route rt,
                            unsigned threads) noexcept {
    series_tree t;
    t.route = rt;
    ctx c(F, t, nullptr, threads);
    need_cache cache{};
    c.cache = &cache;
    need &= F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    node_value L{}, R{}, out{};
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    value *lp[3] = {&L.t, &L.d, &L.u}, *rp[3] = {&R.t, &R.d, &R.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (nl >> x & 1) lp[x]->n = level_room(c, part(x), a, mid, 0, 0, true);
        if (nr >> x & 1) rp[x]->n = level_room(c, part(x), mid, b, 0, 0, true);
    }
    one_merge(c, L, R, a, mid, b, need, out);
    return c.peak + 64;
}

void series_merge(const series_facts &F, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b,
                  unsigned need, merge_route rt, const exec &e, node_value &out) noexcept {
    series_tree t;
    t.route = rt;
    ctx c(F, t, &e, e.team.t ? e.team.width : 1);
    need &= F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    frame_scope scope(e.stack);
    one_merge(c, L, R, a, mid, b, need, out);
}

bool series_words_fit(const series_facts &F, uint64_t b) noexcept {
    const ctx c(F, series_tree{}, nullptr, 1);
    return F.kind != recipe::binary && words_fit(c, b);
}

double series_product_ns(uint64_t an, uint64_t bn, unsigned threads) noexcept {
    return product_ns(plan::default_tuning(), an, bn, threads);
}

double series_tree_ns(const series_facts &F, uint64_t a, uint64_t b, unsigned need, const series_tree &t,
                      unsigned threads) noexcept {
    const ctx c(F, t, nullptr, threads);
    need &= F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    return best_ns(c, a, b, need, c.width, nullptr, nullptr);
}

}  // namespace sbn4::series
