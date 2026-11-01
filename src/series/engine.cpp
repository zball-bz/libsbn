// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's exact engine (series/engine.hpp).
#include "series/engine.hpp"
#include "series/ops.hpp"
#include "api/mul.hpp"
#include "common/check.hpp"
#include "plan/linear.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include <algorithm>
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
struct ctx {
    const series_facts &F;
    merge_program prog;
    uint64_t leaf;
    const exec *e;   // nullptr: accounting only
    uint64_t at = 0, peak = 0;
    unsigned width = 1;
    merge_route route = merge_route::automatic;
    void need_scratch(uint64_t bytes) noexcept { peak = std::max(peak, at + bytes); }   // a callee's own takes
    // an upper bound of one leaf's bits of any part at k <= kmax (the constants, the factors and a(k) at kmax): cheap
    uint64_t term_bits(uint64_t kmax) const noexcept {
        const series_term &t = F.term;
        uint64_t best = 0;
        const unsigned cb[3] = {F.bits_cp, F.bits_cq, F.bits_cr};
        unsigned i = 0;
        for (const product *x : {&t.P, &t.Q, &t.R}) {
            uint64_t b = cb[i++] + (x == &t.P ? 128 : 0);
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

// out (need) = L o R for L = [a, mid), R = [mid, b)
// fused: may run on one transform (a leaf batch's merges, one-term right children, never do: by structure, not size)
void merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
           node_value &out, bool fused = true) noexcept {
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
        if (c.e) add(r, p0, *second, c.e);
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
        merge(c, acc[cur], one, a, k, k + 1, k + 1 == b ? need : full, acc[cur ^ 1], false);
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
    merge(c, L, R, a, m, b, need, out);
    c.restore(mk);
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
        sbn4::series::node(r.c, a, b, need, nv);
        if (!r.c.e) {   // the account: the bounds
            if (need & need_t) nv.t.n = r.s[t.id].room;
            if (need & need_d) nv.d.n = r.s[d.id].room;
            if (need & need_u) nv.u.n = r.s[u.id].room;
        }
        if (need & need_t) r.s[t.id].v = nv.t;
        if (need & need_d) r.s[d.id].v = nv.d;
        if (need & need_u) r.s[u.id].v = nv.u;
    }
    static void mul(void *p, series_handle out, series_handle x, series_handle y) noexcept {
        resident &r = of(p);
        const value a = r.s[x.id].v, b = r.s[y.id].v;
        r.c.mul(r.fresh(out), a, b);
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
    static void read(void *p, series_handle h, value &out) noexcept {
        if (of(p).c.e) copy(out, of(p).s[h.id].v);
    }
    series_backend backend() noexcept {
        return {this, make, release, meta, node, mul, add, scale, window, truncate, read};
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

uint64_t series_limited_bytes(const series_facts &F, const uint64_t *cut, unsigned m, double bits, uint64_t leaf,
                              unsigned width) noexcept {
    ctx c{F, merge_program_of(F.kind), std::max<uint64_t>(leaf, 1), nullptr};
    c.width = std::max(width, 1u);
    node_value out{};
    chain(c, cut, m, bits, out);
    return c.peak + 64;
}

void series_limited(const series_facts &F, const uint64_t *cut, unsigned m, double bits, uint64_t leaf, const exec &e,
                    node_value &out) noexcept {
    ctx c{F, merge_program_of(F.kind), std::max<uint64_t>(leaf, 1), &e};
    c.width = e.team.t ? e.team.width : 1;
    frame_scope scope(e.stack);
    chain(c, cut, m, bits, out);
}

uint64_t series_exact_room(const series_facts &F, part x, uint64_t a, uint64_t b) noexcept {
    return (series_bits(F, x, a, b) - series_twos(F, x, a, b)) / 64 + 4;
}

uint64_t series_exact_bytes(const series_facts &F, uint64_t a, uint64_t b, unsigned need, uint64_t leaf,
                            unsigned width, merge_route route) noexcept {
    ctx c{F, merge_program_of(F.kind), std::max<uint64_t>(leaf, 1), nullptr};
    c.width = std::max(width, 1u), c.route = route;
    node_value out{};
    node(c, a, b, need, out);
    return c.peak + 64;
}

void series_exact(const series_facts &F, uint64_t a, uint64_t b, unsigned need, uint64_t leaf, const exec &e,
                  node_value &out, merge_route route) noexcept {
    ctx c{F, merge_program_of(F.kind), std::max<uint64_t>(leaf, 1), &e};
    c.width = e.team.t ? e.team.width : 1, c.route = route;
    frame_scope scope(e.stack);
    node(c, a, b, need, out);
}

}  // namespace sbn4::series
