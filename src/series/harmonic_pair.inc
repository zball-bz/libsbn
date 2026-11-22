// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). Shared transforms: two products by
// one stored spectrum (gamma.md 13.4 item 4). Before it: the bounds, the context and the values in series/harmonic.cpp;
// after it: series/harmonic_lcm.inc.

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
    const uint64_t an = sbn4::algo::max(an0, an1), hi = sbn4::algo::max(an, bn), lo = sbn4::algo::min({an0, an1, bn});
    if (lo <= 8 || plan::mul_inline_s(hi, sbn4::algo::min(an, bn), c.rule.tu == &plan::default_tuning())) return false;
    core::pq16_shape shape{};
    plan::ntt48_plan q{};
    const plan::mul_tier t = plan::mul_rule_route(hi, sbn4::algo::min(an, bn), c.rule, shape, q);
    if (t != plan::mul_tier::pq16 && t != plan::mul_tier::pq16_fold) return false;
    const plan::spectrum_use uses[2] = {{an0, bn, plan::spectrum_mode::linear}, {an1, bn, plan::spectrum_mode::linear}};
    if (!plan::spectrum_query_on(shape, uses, 2, s.sp, *c.rule.tu, 1).ok()) return false;
    s.bytes = (s.sp.table_bytes + 63) / 64 * 64 + (s.sp.spectrum_bytes + 63) / 64 * 64 +
              sbn4::algo::max(s.sp.forward_bytes, s.sp.apply_bytes) + 4 * 64;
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
        c.peak = sbn4::algo::max(c.peak, c.at + bound.bytes);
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
    const uint64_t drop = sbn4::algo::min<uint64_t>(v.n, uint64_t((floor - v.e2) / 64));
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
