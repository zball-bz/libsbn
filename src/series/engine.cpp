// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's exact engine (series/engine.hpp).
#include "series/engine.hpp"
#include "api/mul.hpp"
#include "common/check.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::series {
namespace {

using u128 = unsigned __int128;
constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }

void trim(value &v) noexcept {
    while (v.n && !v.p[v.n - 1]) --v.n;
    if (!v.n) v.neg = 0, v.e2 = 0;
}
struct ctx {
    const series_facts &F;
    merge_program prog;
    uint64_t leaf;
    const exec *e;   // nullptr: accounting only
    uint64_t at = 0, peak = 0;
    unsigned width = 1;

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

    // r = x y (r's room at least x.n + y.n)
    void mul(value &r, const value &x, const value &y) noexcept {
        if (!e) {   // accounting: the product's quote at these sizes
            if (x.n && y.n) {
                plan::mul_plan mp{};
                const uint64_t an = std::max(x.n, y.n), bn = std::min(x.n, y.n);
                if (mul_query(an, bn, false, plan::mul_limits{0, width}, mp).ok()) peak = std::max(peak, at + mp.frame_bytes);
            }
            r.n = x.n + y.n;
            return;
        }
        if (!x.n || !y.n) {
            r.n = 0, r.neg = 0, r.e2 = 0;
            return;
        }
        const status s = sbn4::mul(*e, r.p, x.p, x.n, y.p, y.n);
        SBN4_INVARIANT(s.ok(), "series: a product within its quoted frame");
        r.n = x.n + y.n, r.e2 = x.e2 + y.e2, r.neg = x.neg ^ y.neg;
        trim(r);
    }
};

// r = x + y aligned by the exponents (r's room: max(x, y shifted) + 2 limbs); r overlaps neither
void add(value &r, const value &x, const value &y) noexcept {
    if (!x.n || !y.n) {
        const value &s = x.n ? x : y;
        std::memcpy(r.p, s.p, s.n * 8);
        r.n = s.n, r.e2 = s.e2, r.neg = s.neg;
        return;
    }
    // A: the operand with the larger exponent, shifted left by the difference onto B's
    const bool x_hi = x.e2 >= y.e2;
    const value &A = x_hi ? x : y, &B = x_hi ? y : x;
    const uint64_t s = uint64_t(A.e2 - B.e2), sw = s / 64, sb = s % 64;
    std::memset(r.p, 0, sw * 8);
    uint64_t n = sw + A.n;
    if (sb) {
        limb c = 0;
        for (uint64_t i = 0; i < A.n; ++i) {
            const limb v = A.p[i];
            r.p[sw + i] = v << sb | c;
            c = v >> (64 - sb);
        }
        r.p[n++] = c;
    } else
        std::memcpy(r.p + sw, A.p, A.n * 8);
    r.e2 = B.e2;
    while (n && !r.p[n - 1]) --n;
    // the sum of magnitudes, or the difference with the larger one's sign (|B| > |A 2^s| implies B.n >= n)
    const uint64_t m = std::max(n, B.n);
    for (uint64_t i = n; i < m; ++i) r.p[i] = 0;
    if (A.neg == B.neg) {
        const limb c = core::add_n(r.p, r.p, B.p, B.n);
        r.p[m] = B.n < m ? core::add_1(r.p + B.n, m - B.n, c) : c;
        r.n = m + 1, r.neg = A.neg;
    } else {
        // compare |A 2^s| (r.p, m limbs) with |B| (B.n limbs, zero-extended)
        int cmp = 0;
        for (uint64_t i = m; i-- > 0 && !cmp;) {
            const limb bi = i < B.n ? B.p[i] : 0;
            if (r.p[i] != bi) cmp = r.p[i] < bi ? -1 : 1;
        }
        if (cmp >= 0) {
            const limb b = core::sub_n(r.p, r.p, B.p, B.n);
            if (B.n < m) core::sub_1(r.p + B.n, m - B.n, b);
            r.neg = A.neg;
        } else {   // r = B - r over m = B.n limbs
            core::sub_n(r.p, B.p, r.p, m);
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
        __int128 a = 0;
        for (int i = int(t.a_degree); i >= 0; --i) a = a * __int128(k) + t.a[i];
        if (a < 0) v.neg ^= 1, a = -a;
        if (!a) {
            v.n = 0, v.e2 = 0, v.neg = 0;
            return;
        }
        times(u128(a));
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
        uint64_t b = cb[i++] + (x == &t.P ? 128 : 0);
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

// out (need) = L o R, len_r the right child's terms (binary's scale)
void merge(ctx &c, const node_value &L, const node_value &R, uint64_t len_r, unsigned need, node_value &out) noexcept {
    const merge_program &m = c.prog;
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &o = m.out[x];
        value &r = *outs[x];
        auto product_into = [&](int8_t q, value &dst) {
            const merge_product &mp = m.prod[q];
            c.mul(dst, operand_value(L, R, mp.a), operand_value(L, R, mp.b));
            if (mp.scaled && dst.n) dst.e2 += int64_t(c.F.term.stride) * int64_t(len_r);
        };
        const unsigned terms = (o.prod[0] >= 0) + (o.prod[1] >= 0) + (o.plus != operand::none);
        if (terms == 1 && o.prod[0] >= 0) {
            product_into(o.prod[0], r);
            continue;
        }
        // a sum: the products into temporaries, then aligned
        const auto mk = c.save();
        value p0{}, p1{};
        const value &a0 = operand_value(L, R, m.prod[o.prod[0]].a), &b0 = operand_value(L, R, m.prod[o.prod[0]].b);
        p0.p = c.take(a0.n + b0.n + 1);
        product_into(o.prod[0], p0);
        const value *second;
        if (o.prod[1] >= 0) {
            const value &a1 = operand_value(L, R, m.prod[o.prod[1]].a), &b1 = operand_value(L, R, m.prod[o.prod[1]].b);
            p1.p = c.take(a1.n + b1.n + 1);
            product_into(o.prod[1], p1);
            second = &p1;
        } else
            second = &operand_value(L, R, o.plus);
        if (c.e) add(r, p0, *second);
        else r.n = std::max(p0.n, second->n) + 2;
        c.restore(mk);
    }
}

value room_value(ctx &c, part x, uint64_t a, uint64_t b) noexcept {
    value v{};
    const uint64_t n = c.room(x, a, b);
    v.p = c.take(n);
    v.n = n;   // accounting: the capacity
    return v;
}

void node(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept;

// [a, b) term by term: the first term's leaf, then merges with one-term right children (every leaf part computed, the
// intermediate nodes complete: a chain of left children needs them all; the last merge only what `need` asks)
void batch(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    const series_term &t = c.F.term;
    const uint64_t lr = leaf_room(c.F);
    const unsigned full = c.F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    const auto mk = c.save();
    node_value acc[2], one{};
    for (node_value &v : acc) {
        v.t = room_value(c, part::t, a, b), v.d = room_value(c, part::d, a, b);
        v.u = c.F.kind == recipe::common ? room_value(c, part::u, a, b) : value{};
        if (c.F.kind != recipe::common) v.u.p = c.take(lr);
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
    else acc[0].t.n = acc[0].d.n = acc[0].u.n = lr / 2;
    unsigned cur = 0;
    for (uint64_t k = a + 1; k < b; ++k) {
        leaf_of(k, one);
        merge(c, acc[cur], one, 1, k + 1 == b ? need : full, acc[cur ^ 1]);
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

void node(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    if (b - a <= c.leaf) {
        batch(c, a, b, need, out);
        return;
    }
    const uint64_t m = a + (b - a) / 2;
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    const auto mk = c.save();
    node_value L{}, R{};
    if (nl & need_t) L.t = room_value(c, part::t, a, m);
    if (nl & need_d) L.d = room_value(c, part::d, a, m);
    if (nl & need_u) L.u = room_value(c, part::u, a, m);
    if (nr & need_t) R.t = room_value(c, part::t, m, b);
    if (nr & need_d) R.d = room_value(c, part::d, m, b);
    if (nr & need_u) R.u = room_value(c, part::u, m, b);
    node(c, a, m, nl, L);
    node(c, m, b, nr, R);
    merge(c, L, R, b - m, need, out);
    c.restore(mk);
}

}  // namespace

uint64_t series_exact_room(const series_facts &F, part x, uint64_t a, uint64_t b) noexcept {
    return series_bits(F, x, a, b) / 64 + 4;
}

uint64_t series_exact_bytes(const series_facts &F, uint64_t a, uint64_t b, unsigned need, uint64_t leaf,
                            unsigned width) noexcept {
    ctx c{F, merge_program_of(F.kind), std::max<uint64_t>(leaf, 1), nullptr};
    c.width = std::max(width, 1u);
    node_value out{};
    node(c, a, b, need, out);
    return c.peak + 64;
}

void series_exact(const series_facts &F, uint64_t a, uint64_t b, unsigned need, uint64_t leaf, const exec &e,
                  node_value &out) noexcept {
    ctx c{F, merge_program_of(F.kind), std::max<uint64_t>(leaf, 1), &e};
    c.width = e.team.t ? e.team.width : 1;
    frame_scope scope(e.stack);
    node(c, a, b, need, out);
}

}  // namespace sbn4::series
