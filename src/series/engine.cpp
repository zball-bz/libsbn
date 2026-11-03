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
#include <immintrin.h>
#include <type_traits>
#include <utility>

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

struct diff_gen;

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
    const cancel_prog *ct = nullptr;      // its progressions (a run's)
    bool cancel_on = false;               // the serial subtree cancels (its feed and scratch taken)
    cancel_feed *feed = nullptr;          // the serial subtree's exponent sieve (a run's)
    uint8_t *rows_q = nullptr, *rows_r = nullptr;   // a cancelling node's rows (a run's)
    uint8_t *rec = nullptr;               // its records (a run's)
    bool own_root = false;                // the serial subtree's root rooms are store_room's (a fork's child)
    diff_gen *gen = nullptr;              // the serial subtree's leaf parts by differences (exact_batch; a run's)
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

// ---- A hyper merge's shared operand (2026-11-03, bench/runs/2026-11-03_e) ----

// T_L D_R and D_L D_R with D_R's spectrum stored once: its forward once instead of twice, each product an application,
// on the transform the route of the longer product runs (mul_rule_route): on one rank PQ16 on its shape (a fold: on its
// ring, each application folding as the route's product does), NTT48 on the rule's plan (one rank or the merge's
// team): Flat's packed spectrum, Bailey's rows alone (ntt48_plan::rows_stored). Measured (bench/runs/2026-11-03_e):
// alone on one rank PQ16 0.86, Flat 0.91-0.94, Bailey 0.92 of the two products; under full load Bailey 0.93 (the
// rows and columns stored: 1.00-1.03).
struct shared_plan {
    plan::mul_tier tier = plan::mul_tier::basecase;   // pq16 or ntt48
    plan::spectrum_plan sp{};
    ntt48_plan q{};
    uint64_t bytes = 0;                               // the frame it takes (temporaries, tables, spectrum, scratch)
};
// The shared run of fresh sides an0 (T_L), an1 (D_L) on a stored bn (D_R): false where the route runs none, or an
// NTT48 plan's where D's room is not the engine's (wide: store_room's, where its product of an + bn limbs, an =
// max(an0, an1), lands directly; through a temporary and its copy, 25M limbs at a 16-rank block root of e at 10^9
// digits, it cost more than the forward saved)
bool shared_of(const ctx &c, uint64_t an0, uint64_t an1, uint64_t bn, bool wide, shared_plan &s) noexcept {
    s = shared_plan{};
    const uint64_t an = std::max(an0, an1), hi = std::max(an, bn), lo = std::min(an, bn);
    if (lo <= 8 || plan::mul_inline_s(hi, lo, c.tu == &plan::default_tuning() && c.width <= 1)) return false;
    core::pq16_shape shape{};
    ntt48_plan q{};
    const plan::mul_tier t = plan::mul_rule_route(hi, lo, c.rule, shape, q);
    constexpr uint64_t slack = 64;   // per take: its alignment
    if ((t == plan::mul_tier::pq16 || t == plan::mul_tier::pq16_fold) && c.width <= 1) {   // a fold: on its ring
        const plan::spectrum_use uses[2] = {{an0, bn, plan::spectrum_mode::linear}, {an1, bn, plan::spectrum_mode::linear}};
        if (!plan::spectrum_query_on(shape, uses, 2, s.sp, *c.tu, 1).ok()) return false;
        s.tier = plan::mul_tier::pq16;
        s.bytes = align64((an0 + bn + 1) * 8) + s.sp.table_bytes + align64(s.sp.spectrum_bytes) +
                  std::max(s.sp.forward_bytes, s.sp.apply_bytes) + 4 * slack;
        return true;
    }
    // NTT48: the route's plan (np, Flat or Bailey, its width) at fresh an and stored bn; Bailey's stored spectrum b's
    // rows alone (rows_stored: the column pass written back cost under load what it saved; rows alone 0.92-0.95)
    if (t != plan::mul_tier::ntt48 || !wide || q.ring || q.square || q.middle || q.mac) return false;
    if (!plan::ntt48_query_candidate(an, bn, false, q.np, q.flat, s.q, q.width > 1 ? q.width : 1).ok()) return false;
    s.q.rows_stored = !s.q.flat;
    if (!plan::ntt48_spectrum_bytes(s.q)) return false;
    s.tier = t;
    s.bytes = align64((an + bn + 1) * 8) + align64((an + bn) * 8) + align64(an * 8) + align64(s.q.table_bytes) +
              align64(plan::ntt48_spectrum_bytes(s.q)) + s.q.work_bytes + std::max<uint64_t>(s.q.work_alignment, 64) +
              4 * slack;
    return true;
}
// The merge so where it runs (true); the account (no exec) quotes it at the slots' shapes and returns false (the
// products' account follows: a run takes either). A run takes it where the plan at its operands' sizes fits that quote.
bool merge_shared(ctx &c, const node_value &L, const node_value &R, unsigned need, node_value &out,
                  const uint64_t *orooms, const merge_slots &S, bool wide) noexcept {
    if (!c.opt.shared || c.F.kind != recipe::hyper || need != (need_t | need_d)) return false;
    const plan::slot &s0 = S.s[0], &s1 = S.s[1];   // hyper's T_L D_R, D_L D_R (merge_program_of)
    shared_plan bound{};
    if (!shared_of(c, s0.an, s1.an, s0.bn, wide, bound)) return false;
    if (!c.e) {
        c.need_scratch(bound.bytes);
        return false;
    }
    const value &TL = L.t, &DL = L.d, &TR = R.t, &DR = R.d;
    if (!TL.n || !DL.n || !DR.n) return false;
    shared_plan s{};
    if (!shared_of(c, TL.n, DL.n, DR.n, wide, s) || s.bytes > bound.bytes) return false;
    const auto mk = c.save();
    value p0{};
    if (s.tier == plan::mul_tier::pq16) {
        p0.p = c.take(TL.n + DR.n + 1);
        const void *tables = plan::spectrum_tables(s.sp, c.e->stack);
        void *spec = c.take((s.sp.spectrum_bytes + 7) / 8);
        plan::spectrum_forward(s.sp, tables, *c.e, spec, DR.p, DR.n);
        plan::spectrum_apply(s.sp, tables, *c.e, p0.p, TL.p, TL.n, spec, DR.p, DR.n, plan::spectrum_mode::linear, *c.tu);
        plan::spectrum_apply(s.sp, tables, *c.e, out.d.p, DL.p, DL.n, spec, DR.p, DR.n, plan::spectrum_mode::linear,
                             *c.tu);
        p0.n = TL.n + DR.n, out.d.n = DL.n + DR.n;
    } else {   // the plan of an = max(T_L, D_L) and bn = D_R limbs: the shorter fresh side zero-padded apart
        const uint64_t an = s.q.an, bn = s.q.bn, rn = an + bn;
        const team_view tv = s.q.width > 1 ? team_part(c.e->team, 0, s.q.width) : team_view{};
        if (s.q.width > 1) team_wake(tv);   // parked workers come up while the frame is taken (as ntt48_run)
        p0.p = c.take(rn + 1);
        limb *rd = c.take(rn), *pad = c.take(an);   // rd: D's product where D's room does not hold it (the quote's)
        limb *tb = c.take((s.q.table_bytes + 7) / 8);
        frame tf(tb, s.q.table_bytes);
        const void *tables = plan::ntt48_prepare(s.q, tf, tv);
        void *spec = c.take((plan::ntt48_spectrum_bytes(s.q) + 7) / 8);
        void *work = c.e->stack.take(s.q.work_bytes, std::max<uint64_t>(s.q.work_alignment, 64));
        auto fresh = [&](const value &v) -> const limb * {
            if (v.n == an) return v.p;
            if (an - v.n >= exec_copy_min || v.n >= exec_copy_min) {
                exec_copy(*c.e, pad, v.p, v.n);
                exec_zero(*c.e, pad + v.n, an - v.n);
            } else {
                std::memcpy(pad, v.p, v.n * 8);
                std::memset(pad + v.n, 0, (an - v.n) * 8);
            }
            return pad;
        };
        plan::ntt48_forward(s.q, tables, spec, DR.p, work, tv);
        plan::ntt48_apply(s.q, tables, p0.p, fresh(TL), spec, work, tv);
        const bool direct = orooms[1] >= rn && (!s.q.flat || !(uintptr_t(out.d.p) & 63));   // Flat: 64-byte aligned
        plan::ntt48_apply(s.q, tables, direct ? out.d.p : rd, fresh(DL), spec, work, tv);
        if (!direct) exec_copy(*c.e, out.d.p, rd, DL.n + DR.n);   // (the product's limbs past D_L + D_R: zero)
        p0.n = rn;
        out.d.n = DL.n + DR.n;
    }
    out.d.e2 = DL.e2 + DR.e2, out.d.neg = DL.neg ^ DR.neg;
    trim(out.d);
    p0.e2 = TL.e2 + DR.e2, p0.neg = TL.neg ^ DR.neg;
    trim(p0);
    add(out.t, p0, TR, c.e);   // T = T_L D_R + T_R (its passes on the team)
    c.restore(mk);
    return true;
}

// out (need) = L o R for L = [a, mid), R = [mid, b): out's rooms orooms (limbs), the products at the slots S
// fused: may run on one transform (a leaf batch's merges, one-term right children, never do: by structure, not size)
// wide: out's D room is the engine's own (store_room's: merge_shared's NTT48 products write D there)
void merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
           node_value &out, const uint64_t *orooms, const merge_slots &S, bool fused = true, bool wide = false) noexcept {
    const merge_program &m = c.prog;
    const uint64_t len_r = b - mid;
    if (!fused) {
    } else if (c.e) {
        if (merge_fused(c, L, R, a, mid, b, need, out)) return;
        if (merge_shared(c, L, R, need, out, orooms, S, wide)) return;
    } else {   // the account: the fused merge, the shared one and the products all (a run falls back on a zero operand)
        const auto mk = c.save();
        node_value o2 = out;
        merge_fused(c, L, R, a, mid, b, need, o2);
        c.restore(mk);
        merge_shared(c, L, R, need, o2, orooms, S, wide);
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
        // a sum: the second product into the output and the first into a temporary of its slot's padded shape, then
        // added into the output in place (the second temporary saved: lifetimes); a product plus an operand (hyper's
        // T): the product into the temporary, then the sum of both into the output (add: its shift, zeros and sum on
        // the team; add_into's shift in place ran on the caller, 25M limbs at a 16-rank merge of e at 10^9 digits)
        const bool plus = o.prod[1] < 0;
        if (!plus) product_into(o.prod[1], r, orooms[x]);
        const auto mk = c.save();
        value p0{};
        const plan::slot &s0 = S.s[o.prod[0]];
        const uint64_t r0 = uint64_t(s0.an) + s0.bn + 1;
        p0.p = c.take(r0);
        product_into(o.prod[0], p0, r0);
        if (!c.e) r.n = std::max(p0.n, plus ? operand_value(L, R, o.plus).n : r.n) + 2;
        else if (plus) add(r, p0, operand_value(L, R, o.plus), c.e);
        else add_into(r, p0, c.e);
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
// ---- The cancellation's simulation (series/cancel.hpp): a cancelling node's tree on the tracked primes' vectors ----

// The tree [a, b) as snode runs it (halves at the term midpoint, leaf batches of at most c.leaf terms), on vectors of
// c.cp->vec_bytes: each leaf's chain (rows eq, er from term a0, lanes bytes a term) and each merge; their g's (a
// chain's: the sum of its steps') into rec[at ..] in post-order, as snode meets them; u, d the node's U and D.
void simulate(const ctx &c, uint64_t a, uint64_t b, uint64_t a0, const uint8_t *eq, const uint8_t *er, uint8_t *u,
              uint8_t *d, uint8_t *rec, uint32_t &at) noexcept {
    const uint64_t L = c.cp->lanes, V = c.cp->vec_bytes;
    if (b - a <= c.leaf) {
        const uint64_t skip = a < c.F.factored ? std::min(b, c.F.factored) - a : 0;   // the explicit first leaf
        cancel_chain(*c.cp, eq + (a - a0) * L, er + (a - a0) * L, uint32_t(b - a), uint32_t(skip), u, d,
                     rec + uint64_t(at++) * V);
        return;
    }
    const uint64_t m = a + (b - a) / 2;
    alignas(64) uint8_t ul[cancel_vec_bytes], dl[cancel_vec_bytes];
    simulate(c, a, m, a0, eq, er, ul, dl, rec, at);
    simulate(c, m, b, a0, eq, er, u, d, rec, at);
    cancel_merge(*c.cp, ul, dl, u, d, u, d, rec + uint64_t(at++) * V);
}
// The records a cancelling node of at most `rows` terms leaves at most (its leaves of at least (leaf + 1) / 2 terms but
// for one, and their merges).
uint64_t cancel_records(uint64_t rows, uint64_t leaf) noexcept { return 2 * (2 * rows / (leaf + 1) + 2); }
// The cursor of a cancelling node's records (nullptr: not inside one; rec nullptr at the account).
struct cancel_cursor {
    const uint8_t *rec;
    uint32_t at;
};
// v /= the record's g where it has one (g's limbs in gl, its room).
void divide_by(const ctx &c, const uint8_t *g, limb *gl, value *const *v, unsigned n) noexcept {
    if (!cancel_any(*c.cp, g)) return;
    uint32_t gn[cancel_max_chunks];
    const unsigned chunks = cancel_expand(gl, *c.cp, g, gn);
    limb *u[3];
    uint64_t len[3];
    for (unsigned i = 0; i < n; ++i) u[i] = v[i]->p, len[i] = v[i]->n;
    const limb *f = gl;
    for (unsigned k = 0; k < chunks; f += gn[k++])   // g's factors one after another (one divisor's chains interleaved)
        if (gn[k] > 1 || f[0] != 1) cancel_div_many(u, len, n, f, gn[k]);
    for (unsigned i = 0; i < n; ++i) v[i]->n = len[i];
}

// The batch [a, b) on words where its level allows it (level::words): T' = T d + U t, D' = D d, U' = U u per term
// (hyper: U = 1), exact integers to the batch's end, then stripped into the outputs. The frame's takes are batch's.
void word_batch(ctx &c, const uint64_t *rooms, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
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
    const series_term &st = c.F.term;
    // A hyper series of positive terms (T' = T d + t, D' = D d): consecutive terms' words combined while they fit a
    // word, (t1, d1) then (t2, d2) being (t1 d2 + t2, d1 d2), so a group takes one pass over T (t as mul_1's carry in)
    // and one over D, in place, instead of a zeroing, a multiply, a one-limb multiply-add and its carry over T per term
    // (the same exact integers; e: two terms a word at 10^9 digits). Signed terms take the general loop below.
    const bool positive = series_positive_hyper(c.F) && !w.tn && !w.dn;
    if (positive) {
        limb *T = buf[0][0], *D = buf[0][1];
        uint64_t tl = n[0][0], dl = 1, k = a + 1;
        // the terms' words: a constant P and one linear factor in Q (e: t = 1, d = k) directly, t and Q's constant
        // from the batch's first leaf (every part one word: the level's admission); else leaf_words per term
        const bool simple = !st.first.present && !st.P.nf && st.Q.nf == 1 && st.Q.f[0].power == 1;
        const linear_factor qf = st.Q.f[0];
        const limb t0 = w.t, qc = simple ? limb(w.d / limb(u128(qf.alpha) * a + qf.beta)) : 0;
        auto term = [&](uint64_t kk, word_leaf &x) {
            if (simple) x.t = t0, x.d = qc * limb(qf.alpha * kk + uint64_t(qf.beta));
            else SBN4_INVARIANT(leaf_words(c.F, kk, x), "series: a word batch's leaf");
        };
        word_leaf x{};
        bool pending = false;   // x: the term k - 1, not yet applied
        for (;;) {
            if (!pending) {
                if (k >= b) break;
                term(k++, x);
            }
            u128 dd = x.d, tt = x.t;   // (|t| d + t' below 2^128: no wrap before the test)
            pending = false;
            while (k < b) {
                term(k++, x);
                const u128 d2 = dd * x.d, t2 = tt * x.d + x.t;
                if ((d2 >> 64) || (t2 >> 64)) {
                    pending = true;
                    break;
                }
                dd = d2, tt = t2;
            }
            SBN4_INVARIANT(tl + 1 <= accr[0] && dl + 1 <= accr[1], "series: a word batch in its rooms");
            const limb ct = core::mul_1(T, T, tl, limb(dd), limb(tt));   // tl 0: tt itself
            if (ct) T[tl++] = ct;
            const limb cd = core::mul_1(D, D, dl, limb(dd));
            if (cd) D[dl++] = cd;
        }
        n[0][0] = tl, n[0][1] = dl, sg[0][0] = sg[0][1] = 0;
    }
    for (uint64_t k = a + 1; k < (positive ? a + 1 : b); ++k) {
        SBN4_INVARIANT(leaf_words(c.F, k, w), "series: a word batch's leaf");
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
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1) strip_into(*outs[x], buf[cur][x], n[cur][x], sg[cur][x]);
    c.restore(mk);
}

// ---- The exact leaf batch (2026-11-03, bench/runs/2026-11-03_leaf; bsplit.md 4.4) ----
//
// A batch [a, b) is a chain of merges with one-term right children. Here every merge runs by the recipe's merge program
// (data: products of a left operand and a right one, summed, an operand added) on exact signed integers: no slots,
// routes, exponent alignment or trims per term, the leaves' constants once per batch, the powers of two kept inside
// the integers until the batch's end (strip_into). Any series_term (constants, linear factors, a(k)) and any merge
// program (common, hyper, binary: its scaled product as the leaf's operand times 2^stride) run here unchanged; a new
// constant or a larger program (Euler's gamma, bsplit.md 4.4) needs no new leaf code. The same exact integers as
// batch()'s (the gate's differential: series_tree::words 2 against 0).

// a signed integer of the executor: |v| = p[0 .. n) (n = 0: zero, top limb nonzero), its sign
struct sint {
    limb *p;
    uint64_t n;
    uint32_t neg;
};
inline void sint_trim(sint &r) noexcept {
    while (r.n && !r.p[r.n - 1]) --r.n;
    if (!r.n) r.neg = 0;
}
// r = x y (r overlaps neither; its room x.n + y.n)
inline void sint_mul(sint &r, const sint &x, const sint &y) noexcept {
    if (!x.n || !y.n) {
        r.n = 0, r.neg = 0;
        return;
    }
    if (y.n == 1) r.p[x.n] = core::mul_1(r.p, x.p, x.n, y.p[0]), r.n = x.n + 1;
    else if (x.n == 1) r.p[y.n] = core::mul_1(r.p, y.p, y.n, x.p[0]), r.n = y.n + 1;
    else core::mul_basecase(r.p, x.p, x.n, y.p, y.n), r.n = x.n + y.n;
    r.neg = x.neg ^ y.neg;
    sint_trim(r);
}
inline void sint_copy(sint &r, const sint &x) noexcept {
    for (uint64_t i = 0; i < x.n; ++i) r.p[i] = x.p[i];
    r.n = x.n, r.neg = x.neg;
}
// r += s (r's room max(r.n, s.n) + 1; s overlaps r not): magnitudes compared first, so no complement pass
inline void sint_add(sint &r, const sint &s) noexcept {
    if (!s.n) return;
    if (!r.n) {
        sint_copy(r, s);
        return;
    }
    const uint64_t rn = r.n, sn = s.n;
    if (r.neg == s.neg) {
        if (rn >= sn) {
            limb c = core::add_n(r.p, r.p, s.p, sn);
            if (rn > sn) c = core::add_1(r.p + sn, rn - sn, c);
            r.p[rn] = c, r.n = rn + (c ? 1 : 0);
        } else {
            for (uint64_t i = rn; i < sn; ++i) r.p[i] = s.p[i];
            const limb c = core::add_1(r.p + rn, sn - rn, core::add_n(r.p, r.p, s.p, rn));
            r.p[sn] = c, r.n = sn + (c ? 1 : 0);
        }
        return;
    }
    int cmp = rn > sn ? 1 : rn < sn ? -1 : 0;
    for (uint64_t i = rn; !cmp && i-- > 0;)
        if (r.p[i] != s.p[i]) cmp = r.p[i] > s.p[i] ? 1 : -1;
    if (!cmp) {
        r.n = 0, r.neg = 0;
        return;
    }
    if (cmp > 0) {   // |r| - |s|
        const limb b = core::sub_n(r.p, r.p, s.p, sn);
        if (rn > sn) core::sub_1(r.p + sn, rn - sn, b);
    } else {   // |s| - |r|, s's sign
        for (uint64_t i = rn; i < sn; ++i) r.p[i] = s.p[i];
        const limb b = core::sub_n(r.p, s.p, r.p, rn);
        if (sn > rn) core::sub_1(r.p + rn, sn - rn, b);
        r.n = sn, r.neg = s.neg;
    }
    sint_trim(r);
}
// r += x y, signed (r overlaps neither; r's room max(r.n, x.n + y.n) + 2): one pass of the shorter operand's limbs
// into r (word_mac's for any length), the difference by borrows mod B^m and one complement where it goes below zero
inline void sint_addmul(sint &r, const sint &x0, const sint &y0) noexcept {
    if (!x0.n || !y0.n) return;
    if (!r.n) {
        sint_mul(r, x0, y0);
        return;
    }
    const sint &x = x0.n >= y0.n ? x0 : y0, &y = x0.n >= y0.n ? y0 : x0;
    const uint32_t s = x.neg ^ y.neg;
    const uint64_t m = std::max(r.n, x.n + y.n) + 1;
    r.p[r.n] = 0, r.p[r.n + 1] = 0;   // (m - r.n is 1 or 2 but for a short r: no memset call per term)
    for (uint64_t i = r.n + 2; i < m; ++i) r.p[i] = 0;
    if (s == r.neg) {
        for (uint64_t j = 0; j < y.n; ++j) {
            const limb c = core::addmul_1(r.p + j, x.p, x.n, y.p[j]);
            if (c) core::add_1(r.p + j + x.n, m - j - x.n, c);
        }
    } else {
        limb under = 0;
        for (uint64_t j = 0; j < y.n; ++j) {
            const limb b = core::submul_1(r.p + j, x.p, x.n, y.p[j]);
            if (b) under |= core::sub_1(r.p + j + x.n, m - j - x.n, b);
        }
        if (under) {   // below zero: the magnitude, the product's sign
            for (uint64_t i = 0; i < m; ++i) r.p[i] = ~r.p[i];
            core::add_1(r.p, m, 1);
            r.neg = s;
        }
    }
    r.n = m;
    sint_trim(r);
}
// r <<= s bits (r's room r.n + s / 64 + 1)
inline void sint_shl(sint &r, uint64_t s) noexcept {
    if (!r.n || !s) return;
    const uint64_t sw = s / 64, sb = s % 64;
    if (sb) {
        r.p[r.n] = r.p[r.n - 1] >> (64 - sb);
        for (uint64_t i = r.n - 1; i > 0; --i) r.p[i] = r.p[i] << sb | r.p[i - 1] >> (64 - sb);
        r.p[0] <<= sb;
        ++r.n;
    }
    if (sw) {
        for (uint64_t i = r.n; i-- > 0;) r.p[i + sw] = r.p[i];
        for (uint64_t i = 0; i < sw; ++i) r.p[i] = 0;
        r.n += sw;
    }
    sint_trim(r);
}
// A one-word leaf part (the batch's every part a word: exact_batch's word instance, word_mac's passes for any program)
struct wint {
    limb v;   // 0: zero
    uint32_t neg;
};
inline void sint_copy(sint &r, const wint &y) noexcept { r.p[0] = y.v, r.n = y.v ? 1 : 0, r.neg = y.v ? y.neg : 0; }
inline void sint_mul(sint &r, const sint &x, const wint &y) noexcept {
    if (!x.n || !y.v) {
        r.n = 0, r.neg = 0;
        return;
    }
    const limb c = core::mul_1(r.p, x.p, x.n, y.v);
    r.p[x.n] = c, r.n = x.n + (c ? 1 : 0), r.neg = x.neg ^ y.neg;
}
inline void sint_addmul(sint &r, const sint &x, const wint &y) noexcept {
    if (!x.n || !y.v) return;
    if (!r.n) {
        sint_mul(r, x, y);
        return;
    }
    const uint32_t s = x.neg ^ y.neg;
    const uint64_t m = std::max(r.n, x.n + 1) + 1;
    r.p[r.n] = 0, r.p[r.n + 1] = 0;   // (m - r.n is 1 or 2 but for a short r: no memset call per term)
    for (uint64_t i = r.n + 2; i < m; ++i) r.p[i] = 0;
    if (s == r.neg) {
        const limb c = core::addmul_1(r.p, x.p, x.n, y.v);
        if (c) core::add_1(r.p + x.n, m - x.n, c);
    } else {
        const limb b = core::submul_1(r.p, x.p, x.n, y.v);
        if (b && core::sub_1(r.p + x.n, m - x.n, b)) {   // below zero: the magnitude, the product's sign
            for (uint64_t i = 0; i < m; ++i) r.p[i] = ~r.p[i];
            core::add_1(r.p, m, 1);
            r.neg = s;
        }
    }
    r.n = m;
    sint_trim(r);
}
inline void sint_add(sint &r, const wint &y) noexcept {
    limb v = y.v;
    const sint w{&v, y.v ? 1u : 0u, y.neg};
    sint_add(r, w);
}
// |the product's constant| as an exact integer (its powers of two included) into buf: limbs
uint64_t exact_constant(const struct product &x, limb *buf) noexcept {
    uint64_t n = constant_limbs(x, buf);
    sint v{buf, n, 0};
    sint_shl(v, twos_of(x));
    return v.n;
}
// r[0 .. n) *= w (r's room n + 2; small n inline)
inline void times_u128(limb *r, uint64_t &n, u128 w, limb *scratch) noexcept {
    const limb lo = limb(w), hi = limb(w >> 64);
    if (!hi) {
        limb c = 0;
        if (n <= 8)
            for (uint64_t i = 0; i < n; ++i) {
                const u128 p = u128(r[i]) * lo + c;
                r[i] = limb(p), c = limb(p >> 64);
            }
        else
            c = core::mul_1(r, r, n, lo);
        r[n++] = c;
    } else if (n <= 8) {
        limb t[10];
        limb c = 0;
        for (uint64_t i = 0; i < n; ++i) {   // r lo, then r hi one limb up
            const u128 p = u128(r[i]) * lo + c;
            t[i] = limb(p), c = limb(p >> 64);
        }
        t[n] = c, c = 0;
        for (uint64_t i = 0; i < n; ++i) {
            const u128 p = u128(r[i]) * hi + t[i + 1] + c;
            t[i + 1] = limb(p), c = limb(p >> 64);
        }
        t[n + 1] = c;
        for (uint64_t i = 0; i < n + 2; ++i) r[i] = t[i];
        n += 2;
    } else {
        for (uint64_t i = 0; i < n; ++i) scratch[i] = r[i];
        const limb ww[2] = {lo, hi};
        core::mul_basecase(r, scratch, n, ww, 2);
        n += 2;
    }
    while (n > 1 && !r[n - 1]) --n;
}
// A batch's plan of one part (exact_part): its factors' values all below 2^64 at the batch's last k (groups then
// close on g >= 2^64 alone), its constant one, a(k) within 2^125 there (Horner in 128 bits unchecked).
struct part_plan {
    bool narrow, unit, small_a;
};
part_plan part_plan_of(const series_term &t, const struct product &X, const limb *cx, uint64_t cn, bool is_p,
                       uint64_t kmax) noexcept {
    part_plan pl{true, cn == 1 && cx[0] == 1, true};
    for (unsigned i = 0; i < X.nf; ++i) {
        const u128 v = u128(X.f[i].alpha) * kmax + (X.f[i].beta > 0 ? uint64_t(X.f[i].beta) : 0);
        if (v >> 64) pl.narrow = false;
    }
    if (is_p) {
        long double am = 0, kk = 1;
        for (unsigned i = 0; i <= t.a_degree; ++i, kk *= (long double)kmax) am += std::fabs((long double)t.a[i]) * kk;
        pl.small_a = am < 4.25e37L;   // 2^125
    }
    return pl;
}
// the leaf's part X at k, exact (its constant cx[0 .. cn), P: times a(k)): into r (room leaf_room); scratch: leaf_room
void exact_part(const series_term &t, const struct product &X, const limb *cx, uint64_t cn, const part_plan &pl,
                bool is_p, uint64_t k, sint &r, limb *scratch) noexcept {
    r.neg = (X.sign0 + X.sign1 * (k & 1)) & 1;
    bool started = false;   // r holds a value (else it is 1)
    auto times = [&](u128 w) {
        if (!started) {
            r.p[0] = limb(w), r.p[1] = limb(w >> 64), r.n = (w >> 64) ? 2 : 1;
            started = true;
            return;
        }
        times_u128(r.p, r.n, w, scratch);
    };
    // the factors' values grouped while their product fits 128 bits, each group one pass over r
    u128 g = 1;
    for (unsigned i = 0; i < X.nf; ++i) {
        const linear_factor &f = X.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 m = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        for (uint32_t e = 0; e < f.power; ++e) {
            if (pl.narrow) {   // g < 2^64 and m < 2^64: no overflow
                if (g >> 64) times(g), g = m;
                else g *= m;
            } else {
                u128 gm;
                if (__builtin_mul_overflow(g, m, &gm)) times(g), g = m;
                else g = gm;
            }
        }
    }
    if (is_p) {
        // a(k) by Horner, signed: in 128 bits where it stays there, else on limbs (leaf_value's)
        __int128 a = 0;
        bool wide = false;
        if (pl.small_a)
            for (int i = int(t.a_degree); i >= 0; --i) a = a * __int128(k) + t.a[i];
        else
            for (int i = int(t.a_degree); i >= 0 && !wide; --i) {
                __int128 y;
                if (__builtin_mul_overflow(a, __int128(k), &y) || __builtin_add_overflow(y, __int128(t.a[i]), &a)) wide = true;
            }
        if (!wide) {
            if (!a) {
                r.n = 0, r.neg = 0;
                return;
            }
            if (a < 0) r.neg ^= 1;
            const u128 am = u128(a < 0 ? -a : a);
            u128 gm;
            if (!(g >> 64) && !(am >> 64)) g *= am;
            else if (!__builtin_mul_overflow(g, am, &gm)) g = gm;
            else times(g), g = am;
        } else {
            if (g != 1) times(g);
            g = 1;
            limb A[max_a_degree + 3];
            uint64_t an = 0;
            bool aneg = false;
            for (int i = int(t.a_degree); i >= 0; --i) {
                if (an) {   // A *= k, inline (a few limbs)
                    limb c = 0;
                    for (uint64_t i2 = 0; i2 < an; ++i2) {
                        const u128 p = u128(A[i2]) * k + c;
                        A[i2] = limb(p), c = limb(p >> 64);
                    }
                    if (c) A[an++] = c;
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
                r.n = 0, r.neg = 0;
                return;
            }
            if (aneg) r.neg ^= 1;
            if (!started) {
                for (uint64_t i = 0; i < an; ++i) r.p[i] = A[i];
                r.n = an, started = true;
            } else {
                for (uint64_t i = 0; i < r.n; ++i) scratch[i] = r.p[i];
                if (r.n >= an) core::mul_basecase(r.p, scratch, r.n, A, an);
                else core::mul_basecase(r.p, A, an, scratch, r.n);
                r.n += an;
                while (r.n > 1 && !r.p[r.n - 1]) --r.n;
            }
        }
    }
    if (g != 1 || !started) times(g);
    if (!pl.unit) {   // times the constant
        if (cn == 1) times_u128(r.p, r.n, cx[0], scratch);
        else {
            for (uint64_t i = 0; i < r.n; ++i) scratch[i] = r.p[i];
            if (r.n >= cn) core::mul_basecase(r.p, scratch, r.n, cx, cn);
            else core::mul_basecase(r.p, cx, cn, scratch, r.n);
            r.n += cn;
            while (r.n > 1 && !r.p[r.n - 1]) --r.n;
        }
    }
    sint_trim(r);
}

bool words_fit(const ctx &c, uint64_t b) noexcept;

// Output X of a one-term merge by recipe K's program, expanded at compile time (O: the outputs, L: the accumulator's
// T, D, U, R: the leaf's): the program's products, sums and added operand as straight code.
template <recipe K, unsigned X, class V>
inline void exact_out(sint *O, const sint *L, const V *R) noexcept {
    constexpr merge_program pg = merge_program_of(K);
    constexpr merge_output o = pg.out[X];
    sint &r = O[X];
    if constexpr (o.prod[0] >= 0) {
        constexpr merge_product m0 = pg.prod[o.prod[0]];
        static_assert(!m0.scaled && unsigned(m0.a) < 3 && unsigned(m0.b) >= 3, "a left operand times a right one");
        sint_mul(r, L[unsigned(m0.a)], R[unsigned(m0.b) - 3]);
        if constexpr (o.prod[1] >= 0) {
            constexpr merge_product m1 = pg.prod[o.prod[1]];
            static_assert(!m1.scaled && unsigned(m1.a) < 3 && unsigned(m1.b) >= 3, "a left operand times a right one");
            sint_addmul(r, L[unsigned(m1.a)], R[unsigned(m1.b) - 3]);
        }
        if constexpr (o.plus != operand::none) {
            constexpr unsigned pi = unsigned(o.plus);
            if constexpr (pi < 3) sint_add(r, L[pi]);
            else sint_add(r, R[pi - 3]);
        }
    } else if constexpr (o.plus != operand::none) {
        constexpr unsigned pi = unsigned(o.plus);
        if constexpr (pi < 3) sint_copy(r, L[pi]);
        else sint_copy(r, R[pi - 3]);
    } else
        r.n = 0, r.neg = 0;
}

// The merge of two one-word nodes by recipe K's program in 128 bits (g = g o x, x one more term): false where a product
// or a sum leaves 127 bits, or a result a word; g unchanged then. The word instance groups consecutive terms so (e's
// positive hyper batches combined terms this way, 2026-11-03; now every recipe but binary, whose scale grows with the
// group).
template <recipe K>
inline bool word_group(wint *g, const wint *x) noexcept {
    constexpr merge_program pg = merge_program_of(K);
    __int128 v[3] = {0, 0, 0};
    auto sv = [](const wint &w) { return w.neg ? -__int128(w.v) : __int128(w.v); };
    for (unsigned o = 0; o < 3; ++o) {
        const merge_output &out = pg.out[o];
        if (out.prod[0] < 0 && out.plus == operand::none) {
            v[o] = 1;   // (U = 1 of hyper)
            continue;
        }
        __int128 acc = 0;
        for (int8_t q : out.prod) {
            if (q < 0) continue;
            const merge_product &mp = pg.prod[q];
            const u128 m = u128(g[unsigned(mp.a)].v) * x[unsigned(mp.b) - 3].v;
            if (m >> 127) return false;
            const __int128 t = (g[unsigned(mp.a)].neg ^ x[unsigned(mp.b) - 3].neg) ? -__int128(m) : __int128(m);
            if (__builtin_add_overflow(acc, t, &acc)) return false;
        }
        if (out.plus != operand::none) {
            const unsigned pi = unsigned(out.plus);
            if (__builtin_add_overflow(acc, sv(pi < 3 ? g[pi] : x[pi - 3]), &acc)) return false;
        }
        const u128 mag = u128(acc < 0 ? -acc : acc);
        if (mag >> 64) return false;
        v[o] = acc;
    }
    for (unsigned o = 0; o < 3; ++o) g[o] = wint{limb(v[o] < 0 ? -v[o] : v[o]), v[o] < 0 ? 1u : 0u};
    return true;
}

// ---- Leaf parts by finite differences (series_tree::diffs; bsplit.md 4.4) ----
// A leaf part (-1)^sign0 c prod (alpha k + beta)^power (P: times a(k)) is a polynomial of degree d in k, so from its
// difference table each next value takes d additions. In W-limb two's complement every addition is exact mod
// 2^(64 W): the rows may wrap, only the value itself must fit (W from the part's bound at the serial subtree's last k
// and a sign bit). diffs 2: eight lanes, lane j the table of p(k0 + j + 8 t), limb j of a row's eight lanes one 512-bit
// word, a step the next eight terms (the carry of s = a + b + c is bit 63 of (a & b) | ((a | b) & ~s): ternlog 0xD4);
// diffs 1: one table, eight scalar steps a fill. (-1)^(sign1 k) and the sign-magnitude form at the output. The tables
// start from the polynomial's coefficients (mod 2^(64 W)) at the subtree's first leaf, then follow its leaves in order
// across its batches; a leaf out of that order starts them again. Measured 2026-11-03 (bench/runs/2026-11-03_fd): per
// term zeta(3) 137.6 ns directly, 33.6 on one table, 10.8 on eight lanes.
constexpr unsigned diff_max_degree = 32, diff_max_limbs = 8;
using diff_fill_fn = void (*)(limb *, limb *, unsigned) noexcept;
struct diff_part {
    limb *tab = nullptr;   // rows (d + 1) x W x lanes
    limb *cur = nullptr;   // the values at [kb, kb + 8): W x 8 (eight lanes: the table's row 0)
    diff_fill_fn fill = nullptr;   // cur = the next eight values
    unsigned d = 0, W = 0;
    uint32_t s1 = 0;
};
struct diff_gen {
    diff_part p[3];
    limb *scratch = nullptr;              // the start's: the constant (leaf_room), coefficients, values, products
    uint64_t kb = 0, next = UINT64_MAX;   // cur's first k, the next leaf (UINT64_MAX: not started)
    unsigned lanes = 8, parts = 0;        // parts: bit x, part x by differences
};
// the terms a subtree needs for a part's table to pay (its start: about 8 (d + 1) evaluations of d steps a lane)
constexpr uint64_t diff_min_terms(unsigned d, unsigned lanes) noexcept { return uint64_t(lanes == 8 ? 16 : 4) * (d + 1); }

template <unsigned W>
void diff_step8(limb *tab, limb *, unsigned d) noexcept {
    for (unsigned i = 0; i < d; ++i) {
        limb *r = tab + uint64_t(i) * (8 * W);
        const limb *s = r + 8 * W;
        [[maybe_unused]] __m512i c = _mm512_setzero_si512();
        [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
            ((void)[&] {
                constexpr unsigned j = J;
                const __m512i x = _mm512_load_si512(r + 8 * j), y = _mm512_load_si512(s + 8 * j);
                __m512i z = _mm512_add_epi64(x, y);
                if constexpr (j > 0) z = _mm512_add_epi64(z, c);
                if constexpr (j + 1 < W) c = _mm512_srli_epi64(_mm512_ternarylogic_epi64(x, y, z, 0xD4), 63);
                _mm512_store_si512(r + 8 * j, z);
            }(), ...);
        }(std::make_integer_sequence<unsigned, W>{});
    }
}
template <unsigned W>
void diff_fill1(limb *tab, limb *cur, unsigned d) noexcept {
    for (unsigned l = 0; l < 8; ++l) {
        for (unsigned j = 0; j < W; ++j) cur[8 * j + l] = tab[j];
        for (unsigned i = 0; i < d; ++i) {
            limb *r = tab + uint64_t(i) * W;
            const limb *s = r + W;
            unsigned char c = 0;
            [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
                ((c = _addcarry_u64(c, r[J], s[J], reinterpret_cast<unsigned long long *>(&r[J]))), ...);
            }(std::make_integer_sequence<unsigned, W>{});
        }
    }
}
constexpr diff_fill_fn diff_fills[2][diff_max_limbs] = {
    {diff_fill1<1>, diff_fill1<2>, diff_fill1<3>, diff_fill1<4>, diff_fill1<5>, diff_fill1<6>, diff_fill1<7>, diff_fill1<8>},
    {diff_step8<1>, diff_step8<2>, diff_step8<3>, diff_step8<4>, diff_step8<5>, diff_step8<6>, diff_step8<7>, diff_step8<8>}};

// W-limb two's complement (mod 2^(64 W)): r = x m (r may be x), r += x, r -= x, r = -r
inline void tc_mul(limb *r, const limb *x, unsigned W, uint64_t m) noexcept {
    limb c = 0;
    for (unsigned j = 0; j < W; ++j) {
        const u128 p = u128(x[j]) * m + c;
        r[j] = limb(p), c = limb(p >> 64);
    }
}
inline void tc_add(limb *r, const limb *x, unsigned W) noexcept {
    unsigned char c = 0;
    for (unsigned j = 0; j < W; ++j) c = _addcarry_u64(c, r[j], x[j], reinterpret_cast<unsigned long long *>(&r[j]));
}
inline void tc_sub(limb *r, const limb *x, unsigned W) noexcept {
    unsigned char c = 0;
    for (unsigned j = 0; j < W; ++j) c = _subborrow_u64(c, r[j], x[j], reinterpret_cast<unsigned long long *>(&r[j]));
}
inline void tc_neg(limb *r, unsigned W) noexcept {
    limb c = 1;
    for (unsigned j = 0; j < W; ++j) {
        const limb x = ~r[j] + c;
        c &= x == 0;
        r[j] = x;
    }
}
// r += x s (s signed); tmp: W limbs
inline void tc_addmul(limb *r, const limb *x, unsigned W, int64_t s, limb *tmp) noexcept {
    if (!s) return;
    tc_mul(tmp, x, W, s < 0 ? uint64_t(0) - uint64_t(s) : uint64_t(s));
    if (s < 0) tc_sub(r, tmp, W);
    else tc_add(r, tmp, W);
}
// co (rows of W limbs, degree d) = part X's polynomial: (-1)^sign0 c, times each factor's (alpha k + beta) power
// times, P: then times a(k); cx: |c| (cn limbs); y: (d + 1) W limbs, tmp: W
void diff_coeffs(const series_term &t, const struct product &X, bool is_p, const limb *cx, uint64_t cn, unsigned W,
                 unsigned d, limb *co, limb *y, limb *tmp) noexcept {
    std::memset(co, 0, uint64_t(d + 1) * W * 8);
    for (unsigned j = 0; j < W && j < cn; ++j) co[j] = cx[j];
    if (X.sign0) tc_neg(co, W);
    unsigned deg = 0;
    for (unsigned i = 0; i < X.nf; ++i)
        for (uint32_t e = 0; e < X.f[i].power; ++e, ++deg) {   // co(k) *= alpha k + beta: from the top
            const uint64_t al = X.f[i].alpha;
            const int64_t be = X.f[i].beta;
            for (unsigned r = deg + 2; r-- > 0;) {   // rows deg + 1 .. 0
                limb *cr = co + uint64_t(r) * W;
                tc_mul(cr, cr, W, be < 0 ? uint64_t(0) - uint64_t(be) : uint64_t(be));
                if (be < 0) tc_neg(cr, W);
                if (r) tc_mul(tmp, cr - W, W, al), tc_add(cr, tmp, W);
            }
        }
    if (!is_p) return;
    std::memset(y, 0, uint64_t(d + 1) * W * 8);
    for (unsigned r = 0; r <= deg; ++r)
        for (unsigned i = 0; i <= t.a_degree; ++i) tc_addmul(y + uint64_t(r + i) * W, co + uint64_t(r) * W, W, t.a[i], tmp);
    std::memcpy(co, y, uint64_t(d + 1) * W * 8);
}
// part p's table at k0 (lanes of step `lanes`) from its coefficients co; y: (d + 1) W limbs
void diff_table(diff_part &p, const limb *co, uint64_t k0, unsigned lanes, limb *y) noexcept {
    const unsigned W = p.W, d = p.d;
    for (unsigned l = 0; l < lanes; ++l) {
        for (unsigned i = 0; i <= d; ++i) {   // the value at k0 + l + lanes i by Horner
            limb *v = y + uint64_t(i) * W;
            const uint64_t k = k0 + l + uint64_t(lanes) * i;
            std::memcpy(v, co + uint64_t(d) * W, W * 8);
            for (unsigned r = d; r-- > 0;) tc_mul(v, v, W, k), tc_add(v, co + uint64_t(r) * W, W);
        }
        for (unsigned r = 1; r <= d; ++r)
            for (unsigned i = d; i >= r; --i) tc_sub(y + uint64_t(i) * W, y + uint64_t(i - 1) * W, W);
        for (unsigned i = 0; i <= d; ++i)
            for (unsigned j = 0; j < W; ++j) p.tab[(uint64_t(i) * W + j) * lanes + l] = y[uint64_t(i) * W + j];
    }
}
// the tables at k0: cur holds [k0, k0 + 8)
[[gnu::noinline]] void diff_start(const ctx &c, diff_gen &g, uint64_t k0) noexcept {
    const series_term &t = c.F.term;
    const struct product *X[3] = {&t.P, &t.Q, &t.R};
    limb *const cx = g.scratch, *const co = cx + leaf_room(c.F);
    for (unsigned x = 0; x < 3; ++x) {
        if (!(g.parts >> x & 1)) continue;
        diff_part &p = g.p[x];
        limb *const y = co + uint64_t(p.d + 1) * p.W, *const tmp = y + uint64_t(p.d + 1) * p.W;
        diff_coeffs(t, *X[x], x == 0, cx, exact_constant(*X[x], cx), p.W, p.d, co, y, tmp);
        diff_table(p, co, k0, g.lanes, y);
        if (g.lanes == 1) p.fill(p.tab, p.cur, p.d);
    }
    g.kb = k0, g.next = k0;
}
// the lane of leaf k in cur (the next eight values, or the tables started at k, as needed)
[[gnu::always_inline]] inline unsigned diff_lane(const ctx &c, diff_gen &g, uint64_t k) noexcept {
    if (k != g.next) diff_start(c, g, k);
    else if (k - g.kb == 8) {
        for (unsigned x = 0; x < 3; ++x)
            if (g.parts >> x & 1) g.p[x].fill(g.p[x].tab, g.p[x].cur, g.p[x].d);
        g.kb += 8;
    }
    g.next = k + 1;
    return unsigned(k - g.kb);
}
// part p's value at lane l (leaf k) into r: sign-magnitude, trimmed (r's room W)
template <unsigned W>
[[gnu::always_inline]] inline void diff_out_w(const diff_part &p, unsigned l, uint64_t k, sint &r) noexcept {
    const limb *v = p.cur + l;
    const bool neg = v[8 * (W - 1)] >> 63;
    if (!neg)
        for (unsigned j = 0; j < W; ++j) r.p[j] = v[8 * j];
    else {
        limb cy = 1;
        for (unsigned j = 0; j < W; ++j) {
            const limb x = ~v[8 * j] + cy;
            cy &= x == 0;
            r.p[j] = x;
        }
    }
    uint64_t n = W;
    while (n && !r.p[n - 1]) --n;
    r.n = n, r.neg = n ? (uint32_t(neg) ^ (p.s1 & uint32_t(k))) & 1 : 0;
}
inline void diff_out(const diff_part &p, unsigned l, uint64_t k, sint &r) noexcept {
    switch (p.W) {
        case 1: return diff_out_w<1>(p, l, k, r);
        case 2: return diff_out_w<2>(p, l, k, r);
        case 3: return diff_out_w<3>(p, l, k, r);
        case 4: return diff_out_w<4>(p, l, k, r);
        case 5: return diff_out_w<5>(p, l, k, r);
        case 6: return diff_out_w<6>(p, l, k, r);
        case 7: return diff_out_w<7>(p, l, k, r);
        default: return diff_out_w<8>(p, l, k, r);
    }
}
// the same value as a word (it is one: words_fit at the batch's last k)
inline wint diff_word(const diff_part &p, unsigned l, uint64_t k) noexcept {
    const limb *v = p.cur + l;
    const bool neg = v[8 * (p.W - 1)] >> 63;
    const limb m = neg ? limb(0) - v[0] : v[0];
    return wint{m, m ? (uint32_t(neg) ^ (p.s1 & uint32_t(k))) & 1 : 0u};
}
// part x's bits at k <= kmax at most: its constant's, its factors' at kmax, P: |a(k)| <= sum |a_i| kmax^i
uint64_t diff_part_bits(const series_facts &F, unsigned x, uint64_t kmax) noexcept {
    const series_term &t = F.term;
    const struct product &X = x == 0 ? t.P : x == 1 ? t.Q : t.R;
    uint64_t bits = x == 0 ? F.bits_cp : x == 1 ? F.bits_cq : F.bits_cr;
    for (unsigned i = 0; i < X.nf; ++i) {
        const u128 v = u128(X.f[i].alpha) * kmax + (X.f[i].beta > 0 ? uint64_t(X.f[i].beta) : 0);
        bits += uint64_t(X.f[i].power) * (128 - (v >> 64 ? __builtin_clzll(uint64_t(v >> 64)) : 64 + __builtin_clzll(uint64_t(v) | 1)));
    }
    if (x == 0) {   // |a(k)| <= sum |a_i| kmax^i (2 bits for the long double's rounding)
        long double am = 0, kk = 1;
        for (unsigned i = 0; i <= t.a_degree; ++i, kk *= (long double)kmax) am += std::fabs((long double)t.a[i]) * kk;
        bits += uint64_t(std::log2(am + 1)) + 2;
    }
    return bits;
}
// The serial subtree [a, b)'s tables (g; their takes the account's too): each part of degree <= diff_max_degree whose
// bound at b - 1 takes <= diff_max_limbs limbs with its sign bit, in a subtree of at least diff_min_terms leaves on
// the factored form
void diff_open(ctx &c, uint64_t a, uint64_t b, diff_gen &g) noexcept {
    const series_term &t = c.F.term;
    const uint64_t a1 = t.first.present && a == t.begin ? a + 1 : a;
    if (b <= a1) return;
    g.lanes = c.opt.diffs >= 2 ? 8 : 1;
    const struct product *X[3] = {&t.P, &t.Q, &t.R};
    uint64_t dmax = 0, wmax = 0;
    for (unsigned x = 0; x < (c.F.kind == recipe::common ? 3u : 2u); ++x) {
        uint64_t d = x == 0 ? t.a_degree : 0;
        for (unsigned i = 0; i < X[x]->nf; ++i) d += X[x]->f[i].power;
        const uint64_t W = (diff_part_bits(c.F, x, b - 1) + 64) / 64;
        if (d > diff_max_degree || W > diff_max_limbs || b - a1 < diff_min_terms(unsigned(d), g.lanes)) continue;
        diff_part &p = g.p[x];
        p.d = unsigned(d), p.W = unsigned(W), p.s1 = X[x]->sign1, p.fill = diff_fills[g.lanes == 8][W - 1];
        p.tab = c.take((d + 1) * W * g.lanes);
        p.cur = g.lanes == 8 ? p.tab : c.take(8 * W);
        g.parts |= 1u << x;
        dmax = std::max(dmax, d), wmax = std::max(wmax, W);
    }
    if (g.parts) g.scratch = c.take(leaf_room(c.F) + 2 * (dmax + 1) * wmax + wmax);
}

// The batch [a, b) exactly (level::exact; work: the level's working limbs per part, the integers with their powers of
// two). The frame's takes: the account's too (the same at every node of the level).
void exact_batch(ctx &c, const uint64_t *work, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    const series_term &t = c.F.term;
    const merge_program &pg = c.prog;
    const bool common = c.F.kind == recipe::common;
    const unsigned full = common ? need_t | need_d | need_u : need_t | need_d;
    const uint64_t lr = leaf_room(c.F), wmax = std::max({work[0], work[1], work[2]});
    const auto mk = c.save();
    limb *acc[2][3], *lf[4], *cst[3], *scr = c.take(std::max(wmax, lr) + 4);
    for (auto &v : acc)
        for (unsigned x = 0; x < 3; ++x) v[x] = c.take(work[x] + 2);
    for (limb *&p : lf) p = c.take(lr + (t.stride ? uint64_t(t.stride) / 64 + 2 : 0));
    for (limb *&p : cst) p = c.take(lr);
    if (!c.e) {
        c.restore(mk);
        return;
    }
    sint A[2][3];
    for (unsigned s = 0; s < 2; ++s)
        for (unsigned x = 0; x < 3; ++x) A[s][x] = sint{acc[s][x], 0, 0};
    // The chain by the merge program, one instance per leaf type (R: the leaf's T, D, U and the scaled operand) and per
    // recipe (the program a constant there: its loops and branches folded; any other program by the same code at run
    // time)
    unsigned cur = 0;
    auto chain_of = [&](const merge_program &pg, auto *R, auto &&leaf_at) {
        leaf_at(a);
        for (unsigned x = 0; x < 3; ++x) sint_copy(A[0][x], R[x]);
        for (uint64_t k = a + 1; k < b; ++k) {
            leaf_at(k);
            bool scaled = false;   // R[3] = the scaled operand's 2^stride times (binary: one-term right children)
            const unsigned mask = k + 1 == b ? need : full;
            sint *L = A[cur], *O = A[cur ^ 1];
            for (unsigned x = 0; x < 3; ++x) {
                if (!(mask >> x & 1)) continue;
                const merge_output &o = pg.out[x];
                sint &r = O[x];
                bool first = true;
                for (int8_t q : o.prod) {
                    if (q < 0) continue;
                    const merge_product &mp = pg.prod[q];
                    const sint &l = L[unsigned(mp.a)];
                    const auto *rr = &R[unsigned(mp.b) - 3];
                    if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(rr)>>, sint>) {
                        if (mp.scaled) {
                            if (!scaled) sint_copy(R[3], *rr), sint_shl(R[3], t.stride), scaled = true;
                            rr = &R[3];
                        }
                    }
                    if (first) sint_mul(r, l, *rr), first = false;
                    else sint_addmul(r, l, *rr);
                }
                if (o.plus != operand::none) {
                    const unsigned pi = unsigned(o.plus);
                    if (pi < 3) {
                        if (first) sint_copy(r, L[pi]), first = false;
                        else sint_add(r, L[pi]);
                    } else {
                        if (first) sint_copy(r, R[pi - 3]), first = false;
                        else sint_add(r, R[pi - 3]);
                    }
                }
                if (first) r.n = 0, r.neg = 0;   // (an output without terms: U = 1 of hyper and binary, unused)
                SBN4_CHECKED_INVARIANT(r.n + 2 <= work[x], "series: an exact batch in its work");
            }
            cur ^= 1;
        }
    };
    auto chain_k = [&](auto kc, auto *R, auto &&leaf_at) {   // recipe K's program at compile time
        constexpr recipe K = decltype(kc)::value;
        leaf_at(a);
        for (unsigned x = 0; x < 3; ++x) sint_copy(A[0][x], R[x]);
        for (uint64_t k = a + 1; k < b; ++k) {
            leaf_at(k);
            const unsigned mask = k + 1 == b ? need : full;
            sint *L = A[cur], *O = A[cur ^ 1];
            if (mask & 1) exact_out<K, 0>(O, L, R);
            if (mask & 2) exact_out<K, 1>(O, L, R);
            if constexpr (K == recipe::common)
                if (mask & 4) exact_out<K, 2>(O, L, R);
            for (unsigned x = 0; x < 3; ++x)   // (the passes write up to n + 2 limbs: the level's bound holds them)
                SBN4_CHECKED_INVARIANT(!(mask >> x & 1) || O[x].n + 2 <= work[x], "series: an exact batch in its work");
            cur ^= 1;
        }
    };
    // the word instance with groups: each step's right child the longest run of terms whose node stays a word
    auto chain_grouped = [&](auto kc, wint *W, auto &&leaf_at) {
        constexpr recipe K = decltype(kc)::value;
        wint G[3], X[3];
        uint64_t k = a;
        bool started = false, pending = false;   // pending: X, the term that ended the last group, starts the next
        while (k < b || pending) {
            if (pending) {
                for (unsigned x = 0; x < 3; ++x) G[x] = X[x];
                pending = false;
            } else {
                leaf_at(k++);
                for (unsigned x = 0; x < 3; ++x) G[x] = W[x];
            }
            while (k < b) {
                leaf_at(k++);
                for (unsigned x = 0; x < 3; ++x) X[x] = W[x];
                if (!word_group<K>(G, X)) {
                    pending = true;
                    break;
                }
            }
            if (!started) {
                for (unsigned x = 0; x < 3; ++x) sint_copy(A[0][x], G[x]);
                started = true;
                continue;
            }
            const unsigned mask = k == b && !pending ? need : full;
            sint *L = A[cur], *O = A[cur ^ 1];
            if (mask & 1) exact_out<K, 0>(O, L, G);
            if (mask & 2) exact_out<K, 1>(O, L, G);
            if constexpr (K == recipe::common)
                if (mask & 4) exact_out<K, 2>(O, L, G);
            for (unsigned x = 0; x < 3; ++x)
                SBN4_CHECKED_INVARIANT(!(mask >> x & 1) || O[x].n + 2 <= work[x], "series: an exact batch in its work");
            cur ^= 1;
        }
    };
    auto chain = [&](auto *R, auto &&leaf_at) {
        if constexpr (std::is_same_v<std::remove_pointer_t<decltype(R)>, wint>)
            if (c.opt.words >= 3) switch (c.F.kind) {   // (switch 3: groups, measured before they become 2's)
                    case recipe::common: return chain_grouped(std::integral_constant<recipe, recipe::common>{}, R, leaf_at);
                    case recipe::hyper: return chain_grouped(std::integral_constant<recipe, recipe::hyper>{}, R, leaf_at);
                    default: break;
                }
        switch (c.F.kind) {
            case recipe::common: return chain_k(std::integral_constant<recipe, recipe::common>{}, R, leaf_at);
            case recipe::hyper: return chain_k(std::integral_constant<recipe, recipe::hyper>{}, R, leaf_at);
            default: return chain_of(pg, R, leaf_at);
        }
    };
    // every part of the batch a word (at its last k, the parts' bound; no binary scale): the word instance
    if (c.F.kind != recipe::binary && words_fit(c, b)) {
        wint W[4] = {};
        word_leaf w{};
        diff_gen *const g = c.gen && c.gen->parts == (common ? 7u : 3u) ? c.gen : nullptr;   // (every part's table)
        chain(W, [&](uint64_t k) {
            if (g && !(t.first.present && k == t.begin)) {
                const unsigned l = diff_lane(c, *g, k);
                W[0] = diff_word(g->p[0], l, k), W[1] = diff_word(g->p[1], l, k);
                W[2] = common ? diff_word(g->p[2], l, k) : wint{1, 0};
                return;
            }
            SBN4_INVARIANT(leaf_words(c.F, k, w), "series: an exact batch's word leaf");
            W[0] = wint{w.t, w.tn}, W[1] = wint{w.d, w.dn}, W[2] = common ? wint{w.u, w.un} : wint{1, 0};
        });
    } else {
        uint64_t cn[3] = {0, 0, 0};
        const struct product *X[3] = {&t.P, &t.Q, &t.R};
        part_plan pl[3]{};
        diff_gen *const g = c.gen;
        for (unsigned x = 0; x < 3; ++x)   // (the direct parts')
            if ((x < 2 || common) && !(g && g->parts >> x & 1))
                cn[x] = exact_constant(*X[x], cst[x]), pl[x] = part_plan_of(t, *X[x], cst[x], cn[x], x == 0, b - 1);
        sint R[4];
        for (unsigned x = 0; x < 4; ++x) R[x] = sint{lf[x], 0, 0};
        chain(R, [&](uint64_t k) {   // R[0..2] = T, D, U of the leaf at k
            if (t.first.present && k == t.begin) {
                R[0].p[0] = t.first.t, R[0].n = t.first.t ? 1 : 0, R[0].neg = t.first.t ? t.first.t_negative : 0;
                R[1].p[0] = t.first.d, R[1].n = 1, R[1].neg = 0;
                R[2].p[0] = t.first.u, R[2].n = 1, R[2].neg = 0;
                return;
            }
            if (g) {   // the parts with tables by differences, the rest directly
                const unsigned l = diff_lane(c, *g, k);
                for (unsigned x = 0; x < (common ? 3u : 2u); ++x)
                    if (g->parts >> x & 1) diff_out(g->p[x], l, k, R[x]);
                    else exact_part(t, *X[x], cst[x], cn[x], pl[x], x == 0, k, R[x], scr);
                if (!common) R[2].p[0] = 1, R[2].n = 1, R[2].neg = 0;
                return;
            }
            exact_part(t, t.P, cst[0], cn[0], pl[0], true, k, R[0], scr);
            exact_part(t, t.Q, cst[1], cn[1], pl[1], false, k, R[1], scr);
            if (common) exact_part(t, t.R, cst[2], cn[2], pl[2], false, k, R[2], scr);
            else R[2].p[0] = 1, R[2].n = 1, R[2].neg = 0;
        });
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1) {
            if (x == 2 && !common) outs[x]->p[0] = 1, outs[x]->n = 1, outs[x]->e2 = 0, outs[x]->neg = 0;
            else strip_into(*outs[x], A[cur][x].p, A[cur][x].n, A[cur][x].neg);
        }
    c.restore(mk);
}

// [a, b) term by term (b - a <= leaf): the first term's leaf, then merges with one-term right children (every leaf part
// computed, the intermediate nodes complete: a chain of left children needs them all; the last merge only what `need`
// asks). rooms: the node's (its level's: the accumulators' too), S: the merges' slots (an accumulator times one leaf).
void batch(ctx &c, const uint64_t *rooms, const merge_slots &S, uint64_t a, uint64_t b, unsigned need,
           node_value &out) noexcept {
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
    unsigned cur = 0;
    for (uint64_t k = a + 1; k < b; ++k) {
        leaf_of(k, one);
        merge(c, acc[cur], one, a, k, k + 1, k + 1 == b ? need : full, acc[cur ^ 1], accr, S, false);
        cur ^= 1;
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
    uint64_t work[3];          // its batches' working limbs on exact integers (exact_batch: their powers of two in)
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
// The room of a value the engine itself allocates (a fork's children, a serial subtree's levels below its root): a
// hyper series whose merges share D_R (merge_shared) gives D its T's room too, so D's product on T's plan (an + bn
// limbs, an = T_L's) lands there directly (2026-11-03, bench/runs/2026-11-03_e: through a temporary and a copy, 2.3 %
// of e's series at 10^9 digits on 16 ranks; e's peak frame unchanged, the terminal's). The caller's rooms (the tree's
// root: series_exact_room) stay as they are.
uint64_t store_room(const ctx &c, part x, uint64_t a, uint64_t b, uint64_t hi, uint64_t lo, bool root) noexcept {
    const uint64_t r = level_room(c, x, a, b, hi, lo, root);
    if (x != part::d || c.F.kind != recipe::hyper || !c.opt.shared) return r;
    return std::max(r, level_room(c, part::t, a, b, hi, lo, root));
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
unsigned levels_of(const ctx &c, uint64_t a, uint64_t b, level *lv, bool slots, bool own = false) noexcept {
    const uint64_t len = b - a;
    unsigned n = 0;
    for (;;) {
        level &L = lv[n];
        const uint64_t hi = level_hi(len, n), lo = level_lo(len, n);
        for (unsigned x = 0; x < 3; ++x)   // the root's: the caller's (own: a fork's, store_room's)
            L.room[x] = n || own ? store_room(c, part(x), a, b, hi, lo, n == 0) : level_room(c, part(x), a, b, hi, lo, true);
        L.hi = hi, L.merges = hi > c.leaf, L.batches = lo <= c.leaf, L.words = 0;
        for (unsigned x = 0; x < 3; ++x) {   // the exact batches' integers: the level's longest batch at its end bounds
            L.work[x] = 1;                   // every node there (the leftmost with the first leaf apart)
            if (!L.batches || (x == 2 && c.F.kind != recipe::common)) continue;
            uint64_t bits = series_bits(c.F, part(x), b - std::min(hi, b - a), b);
            if (c.F.term.first.present && a == c.F.term.begin) bits = std::max(bits, series_bits(c.F, part(x), a, a + std::min(hi, b - a)));
            L.work[x] = bits / 64 + 3;
        }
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
// With the serial subtree's cancellation, a node of at most cp->rows terms not inside such a node cancels: at a run its
// rows come from the feed and its tree is simulated first (its g's recorded); inside it each leaf divides its values by
// its chain's G, each merge U_L and D_R by its g, as the records say in post-order (series/cancel.hpp).
void snode(ctx &c, const level *lv, unsigned l, uint64_t a, uint64_t b, unsigned need, node_value &out,
           uint64_t *memo, cancel_cursor *cc) noexcept {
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
    cancel_cursor root{nullptr, 0};
    if (c.cancel_on && !cc && b - a <= c.cp->rows) {   // a cancelling node
        if (c.e) {
            const uint32_t Ln = c.cp->lanes;
            const uint64_t f0 = std::min(std::max(a, c.F.factored), b), z = f0 - a;
            std::memset(c.rows_q, 0, z * Ln), std::memset(c.rows_r, 0, z * Ln);
            if (b > f0) cancel_rows(c.feed, uint32_t(b - f0), c.rows_q + z * Ln, c.rows_r + z * Ln);
            alignas(64) uint8_t u[cancel_vec_bytes], d[cancel_vec_bytes];
            uint32_t at = 0;
            simulate(c, a, b, a, c.rows_q, c.rows_r, u, d, c.rec, at);
            root.rec = c.rec;
        }
        cc = &root;
    }
    if (leafy) {
        if (L.words && c.opt.words && (c.opt.words < 2 || (c.opt.words == 2 && series_positive_hyper(c.F))))
            word_batch(c, L.room, a, b, need, out);
        else if (c.opt.words >= 2) exact_batch(c, L.work, a, b, need, out);
        else {
            uint64_t accr[3], oner[3];
            batch_rooms(c, L.room, accr, oner);
            batch(c, L.room, slots_at(c, accr, oner, L.leaf), a, b, need, out);
        }
        if (cc) {   // the chain's G (it divides the leaf's D: the room of D's limbs)
            const auto mk = c.save();
            limb *gl = c.take(L.room[1] + 2 + cancel_max_chunks);   // (G divides the leaf's D; its factors' tops)
            if (c.e) {
                value *v[3] = {&out.t, &out.d, &out.u};
                value *sel[3];
                unsigned n = 0;
                for (unsigned x = 0; x < 3; ++x)
                    if (need >> x & 1) sel[n++] = v[x];
                divide_by(c, cc->rec + uint64_t(cc->at++) * c.cp->vec_bytes, gl, sel, n);
            }
            c.restore(mk);
        }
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
        limb *gl = cc ? c.take(C.room[1] + 2 + cancel_max_chunks) : nullptr;   // g's factors (g divides D_R)
        snode(c, lv, l + 1, a, m, nl, Lv, memo, cc);
        snode(c, lv, l + 1, m, b, nr, Rv, memo, cc);
        if (cc && c.e) {
            value *sel[2] = {&Lv.u, &Rv.d};
            divide_by(c, cc->rec + uint64_t(cc->at++) * c.cp->vec_bytes, gl, sel, 2);
        }
        merge(c, Lv, Rv, a, m, b, need, out, L.room, slots_at(c, C.room, C.room, L.merge), true, l || c.own_root);
        c.restore(mk);
    }
    if (memo) *k = c.peak - at0, c.peak = std::max(peak0, c.peak);
}

// With the tree's cancellation, the subtree's feed (its factored terms in order, as its leaves come) and the scratch
// of its cancelling nodes (their rows and records).
void serial_root(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out, bool own) noexcept {
    level lv[max_levels];
    levels_of(c, a, b, lv, true, own);
    const bool own0 = c.own_root;
    c.own_root = own;
    const auto mk = c.save();
    diff_gen dg;   // exact_batch's leaf parts by differences (their tables for this subtree's leaves)
    diff_gen *const gen0 = c.gen;
    c.gen = nullptr;
    if (c.opt.diffs && c.opt.words >= 2 && !(c.opt.words == 2 && series_positive_hyper(c.F))) {
        diff_open(c, a, b, dg);
        if (dg.parts && c.e) c.gen = &dg;
    }
    const bool on0 = c.cancel_on;
    cancel_feed *const feed0 = c.feed;
    uint8_t *const q0 = c.rows_q, *const r0 = c.rows_r;
    uint8_t *const rec0 = c.rec;
    c.cancel_on = false, c.feed = nullptr;
    if (const uint64_t from = std::max(a, c.F.factored); c.cp && from < b) {
        const uint64_t rows = uint64_t(c.cp->rows) * c.cp->lanes;
        limb *fs = c.take(c.cp->feed_bytes / 8), *rq = c.take((rows + 7) / 8), *rr = c.take((rows + 7) / 8);
        limb *rc = c.take((cancel_records(c.cp->rows, c.leaf) * c.cp->vec_bytes + 7) / 8);
        c.cancel_on = true;
        if (c.e) {
            c.feed = cancel_open(*c.cp, c.ct, from, fs);
            c.rows_q = reinterpret_cast<uint8_t *>(rq), c.rows_r = reinterpret_cast<uint8_t *>(rr);
            c.rec = reinterpret_cast<uint8_t *>(rc);
        }
    }
    const bool replay = !c.e && (c.route == merge_route::automatic || c.route == merge_route::products);
    if (!replay) snode(c, lv, 0, a, b, need, out, nullptr, nullptr);
    else {
        uint64_t memo[max_levels * 16];
        std::fill(memo, memo + max_levels * 16, UINT64_MAX);
        snode(c, lv, 0, a, b, need, out, memo, nullptr);
    }
    c.cancel_on = on0, c.feed = feed0, c.rows_q = q0, c.rows_r = r0, c.rec = rec0;
    c.gen = gen0;
    c.restore(mk);
    c.own_root = own0;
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
    for (unsigned x = 0; x < 3; ++x) lr[x] = store_room(c, part(x), a, m, 0, 0, true), rr[x] = store_room(c, part(x), m, b, 0, 0, true);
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
    const bool own = idx != 0;   // out's rooms: a parent fork's (store_room), else the caller's
    if (!N.fork) return serial_root(c, N.a, N.b, N.need, out, own);
    const uint64_t a = N.a, m = N.mid, b = N.b;
    const unsigned need = N.need, w0 = N.w0, w1 = c.width - w0;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    uint64_t lr[3], rr[3], orr[3];
    for (unsigned x = 0; x < 3; ++x)
        lr[x] = store_room(c, part(x), a, m, 0, 0, true), rr[x] = store_room(c, part(x), m, b, 0, 0, true),
        orr[x] = own ? store_room(c, part(x), a, b, 0, 0, true) : level_room(c, part(x), a, b, 0, 0, true);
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
    merge(c, L, R, a, m, b, need, out, orr, slots_of(c, lr, rr), true, own);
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
    const auto mk = c.save();
    const cancel_plan *const cp0 = c.cp;
    const cancel_prog *const ct0 = c.ct;
    const bool by_rule = !c.opt.gcd_rule || series_exact_room(c.F, part::d, a, b) >= cancel_min_limbs;
    if (c.opt.gcd && c.opt.gcd < 32 && by_rule && !c.cp &&
        cancel_query(c.F, std::max(a, c.F.factored), b, uint32_t(1) << c.opt.gcd, c.opt.gcd_vectors, cpl)) {
        limb *st = c.take(cpl.table_bytes / 8);
        c.ct = c.e ? cancel_prepare(cpl, st) : nullptr;
        c.cp = &cpl;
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

bool series_positive_hyper(const series_facts &F) noexcept {
    const series_term &t = F.term;
    return F.kind == recipe::hyper && !t.P.sign0 && !t.P.sign1 && !t.Q.sign0 && !t.Q.sign1 && t.a_degree == 0 &&
           t.a[0] > 0 && !(t.first.present && t.first.t_negative);
}

bool series_words_fit(const series_facts &F, uint64_t b) noexcept {
    const ctx c(F, series_tree{}, nullptr, 1);
    return F.kind != recipe::binary && words_fit(c, b);
}
uint32_t series_auto_leaf(const series_facts &F, uint64_t b, uint8_t words) noexcept {
    const bool fit = words && series_words_fit(F, b);
    if (fit && series_positive_hyper(F)) return 64;
    if (words < 2) return fit ? 32 : 8;
    const uint64_t k = std::max(b, F.factored + 1) - 1;   // the last term's parts (factored)
    uint64_t bits = 0;
    for (unsigned x = 0; x < 3; ++x) bits = std::max(bits, series_bits(F, part(x), k, k + 1));
    const uint64_t w = std::max<uint64_t>((bits + 63) / 64, 1);
    uint32_t leaf = 32;
    while (leaf > 8 && uint64_t(leaf) * w > 64) leaf /= 2;
    return leaf;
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
