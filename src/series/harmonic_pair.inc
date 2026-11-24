// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). Shared transforms: two products by
// one stored spectrum (gamma.md 13.4 item 4). Before it: the bounds, the context and the values in series/harmonic.cpp;
// after it: series/harmonic_lcm.inc.

// ---- shared transforms (gamma.md 13.4 item 4) ----
// r0 = a0 b and r1 = a1 b with b's spectrum stored once: PQ16 on one rank, or NTT48 (Flat packed spectrum, Bailey rows
// stored) on one rank or the merge's team. Both outputs land directly in r0 and r1; a shorter fresh side pads in place
// when its room holds max(a0, a1) limbs.
struct pair_plan {
    plan::mul_tier tier = plan::mul_tier::basecase;   // pq16 or ntt48
    plan::spectrum_plan sp{};
    plan::ntt48_plan q{};
    uint64_t bytes = 0;
    bool need_pad = false;
};
bool pair_of(const hctx &c, uint64_t an0, uint64_t an1, uint64_t bn, uint64_t r0r, uint64_t r1r, uint64_t a0r,
             uint64_t a1r, bool is_bound, pair_plan &s) noexcept {
    s = pair_plan{};
    const uint64_t an = sbn4::algo::max(an0, an1), mn = sbn4::algo::min(an0, an1);
    const uint64_t hi = sbn4::algo::max(an, bn), lo = sbn4::algo::min(an, bn);
    if (lo <= 8 || mn <= 8 || plan::mul_inline_s(hi, lo, c.rule.tu == &plan::default_tuning() && c.rule.threads <= 1))
        return false;
    core::pq16_shape shape{};
    plan::ntt48_plan q{};
    const plan::mul_tier t = plan::mul_rule_route(hi, lo, c.rule, shape, q);
    auto a64 = [](uint64_t x) { return (x + 63) & ~uint64_t(63); };
    if ((t == plan::mul_tier::pq16 || t == plan::mul_tier::pq16_fold) && c.rule.threads <= 1) {
        if (3 * (mn + bn) < 2 * (an + bn)) return false;
        const plan::spectrum_use uses[2] = {{an0, bn, plan::spectrum_mode::linear}, {an1, bn, plan::spectrum_mode::linear}};
        if (!plan::spectrum_query_on(shape, uses, 2, s.sp, *c.rule.tu, 1).ok()) return false;
        s.tier = plan::mul_tier::pq16;
        s.bytes = a64(s.sp.table_bytes) + a64(s.sp.spectrum_bytes) +
                  sbn4::algo::max(s.sp.forward_bytes, s.sp.apply_bytes) + 4 * 64;
        return true;
    }
    if (t != plan::mul_tier::ntt48 || q.ring || q.square || q.middle || q.mac) return false;
    const uint64_t slack = is_bound ? 16 : 0;
    if (r0r + slack < an + bn || r1r + slack < an + bn) return false;
    if (5 * (mn + bn) < 4 * (an + bn)) return false;
    if (!plan::ntt48_query_candidate(an, bn, false, q.np, q.flat, s.q, q.width > 1 ? q.width : 1).ok()) return false;
    s.q.rows_stored = !s.q.flat;
    if (!plan::ntt48_spectrum_bytes(s.q)) return false;
    s.tier = t;
    s.need_pad = a0r < an || a1r < an;
    s.bytes = (s.need_pad ? a64(an * 8) : 0) + a64(s.q.table_bytes) + a64(plan::ntt48_spectrum_bytes(s.q)) +
              s.q.work_bytes + sbn4::algo::max<uint64_t>(s.q.work_alignment, 64) + 4 * 64;
    return true;
}
// The pair where it runs (true); the account (no exec) quotes it at the rooms and returns false (the products' account
// follows: a run takes either). A run takes it where the plan at its operands' sizes fits the remaining frame.
bool shared_pair(hctx &c, value &r0, uint64_t r0r, value &a0, uint64_t a0r, value &r1, uint64_t r1r, value &a1,
                 uint64_t a1r, value &b, uint64_t br) noexcept {
    if (!c.shared) return false;
    if (!c.e) {
        pair_plan bound;
        if (!pair_of(c, a0r, a1r, br, r0r, r1r, a0r, a1r, true, bound)) return false;
        c.peak = sbn4::algo::max(c.peak, c.at + bound.bytes);
        if (bound.tier == plan::mul_tier::ntt48 && bound.q.width > 1)
            c.stack = sbn4::algo::max<uint64_t>(c.stack, sbn4::algo::max<uint64_t>(bound.q.stack_bytes, plan::mul_worker_stack_max()));
        return false;
    }
    if (!a0.n || !a1.n || !b.n || a0.n + b.n > r0r || a1.n + b.n > r1r) return false;
    pair_plan s;
    if (!pair_of(c, a0.n, a1.n, b.n, r0r, r1r, a0r, a1r, false, s) || s.bytes > c.e->stack.room()) return false;
    if (s.tier == plan::mul_tier::ntt48 && s.q.flat && ((uintptr_t(r0.p) & 63) || (uintptr_t(r1.p) & 63))) return false;
    const auto k = c.save();
    if (s.tier == plan::mul_tier::pq16) {
        const void *tables = plan::spectrum_tables(s.sp, c.e->stack);
        void *spec = c.e->stack.take(size_t(s.sp.spectrum_bytes), 64);
        plan::spectrum_forward(s.sp, tables, *c.e, spec, b.p, b.n);
        plan::spectrum_apply(s.sp, tables, *c.e, r0.p, a0.p, a0.n, spec, b.p, b.n, plan::spectrum_mode::linear, *c.rule.tu);
        plan::spectrum_apply(s.sp, tables, *c.e, r1.p, a1.p, a1.n, spec, b.p, b.n, plan::spectrum_mode::linear, *c.rule.tu);
    } else {
        const uint64_t an = s.q.an;
        const team_view tv = s.q.width > 1 ? team_part(c.e->team, 0, s.q.width) : team_view{};
        if (s.q.width > 1) team_wake(tv);
        limb *pad = s.need_pad ? c.take(an) : nullptr;
        limb *tb = c.take((s.q.table_bytes + 7) / 8);
        frame tf(tb, s.q.table_bytes);
        const void *tables = plan::ntt48_prepare(s.q, tf, tv);
        void *spec = c.e->stack.take(size_t(plan::ntt48_spectrum_bytes(s.q)), 64);
        void *work = c.e->stack.take(s.q.work_bytes, sbn4::algo::max<uint64_t>(s.q.work_alignment, 64));
        auto fresh = [&](value &v, uint64_t vr) -> const limb * {
            if (v.n == an) return v.p;
            if (vr >= an) {
                const uint64_t z = an - v.n;
                if (z >= exec_copy_min) exec_zero(*c.e, v.p + v.n, z);
                else std::memset(v.p + v.n, 0, z * 8);
                return v.p;
            }
            if (an - v.n >= exec_copy_min || v.n >= exec_copy_min) {
                exec_copy(*c.e, pad, v.p, v.n);
                exec_zero(*c.e, pad + v.n, an - v.n);
            } else {
                std::memcpy(pad, v.p, v.n * 8);
                std::memset(pad + v.n, 0, (an - v.n) * 8);
            }
            return pad;
        };
        plan::ntt48_forward(s.q, tables, spec, b.p, work, tv);
        plan::ntt48_apply(s.q, tables, r0.p, fresh(a0, a0r), spec, work, tv);
        plan::ntt48_apply(s.q, tables, r1.p, fresh(a1, a1r), spec, work, tv);
    }
    r0.n = a0.n + b.n, r0.e2 = a0.e2 + b.e2, r0.neg = 0;
    r1.n = a1.n + b.n, r1.e2 = a1.e2 + b.e2, r1.neg = 0;
    trim(r0), trim(r1);
    c.restore(k);
    return true;
}

// r <<= s bits in place (r's room holds the result)
void shift_up(value &r, uint64_t s, const exec *e = nullptr) noexcept {
    if (!s || !r.n) return;
    const uint64_t q = s / 64, b = s % 64;
    if (b) {
        if (e && r.n >= exec_copy_min) {
            const limb carry = plan::exec_lshift_inplace_on(*e, r.p, r.n, unsigned(b));
            if (carry) r.p[r.n++] = carry;
        } else {
            limb carry = 0;
            for (uint64_t i = 0; i < r.n; ++i) {
                const limb x = r.p[i];
                r.p[i] = x << b | carry;
                carry = x >> (64 - b);
            }
            if (carry) r.p[r.n++] = carry;
        }
    }
    if (q) {
        std::memmove(r.p + q, r.p, r.n * 8);
        if (e && q >= exec_copy_min) exec_zero(*e, r.p, q);
        else std::memset(r.p, 0, q * 8);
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
        if (y.n >= exec_copy_min) exec_copy(*c.e, r.p, y.p, y.n);
        else std::memcpy(r.p, y.p, y.n * 8);
        r.n = y.n, r.e2 = y.e2;
        return;
    }
    if (r.e2 > y.e2) {
        shift_up(r, uint64_t(r.e2 - y.e2), c.e);
        r.e2 = y.e2;
    } else if (y.e2 > r.e2) {
        shift_up(y, uint64_t(y.e2 - r.e2), c.e);
        y.e2 = r.e2;
    }
    if (r.n < y.n) {
        if (y.n - r.n >= exec_copy_min) exec_zero(*c.e, r.p + r.n, y.n - r.n);
        else std::memset(r.p + r.n, 0, (y.n - r.n) * 8);
        r.n = y.n;
    }
    const limb carry = plan::exec_add_on(*c.e, r.p, r.n, y.p, y.n);
    if (carry) r.p[r.n++] = carry;
}
// r += y aligned by the exponents, y read only: where y's exponent is the larger, y enters r at its offset (r's limbs
// above r.n zeroed first), else r is shifted up in place first. Rooms bound the full integers and every exponent is
// >= 0, so r's room (a bound of the sum) holds either: no temporary carries U_L's power of two as limbs.
void addshift_into(value &r, const limb *y, uint64_t yn, uint64_t s, const exec *e = nullptr) noexcept;
void add_at(hctx &c, value &r, const value &y) noexcept {
    if (!c.e || !y.n) return;
    if (!r.n) {
        if (y.n >= exec_copy_min) exec_copy(*c.e, r.p, y.p, y.n);
        else std::memcpy(r.p, y.p, y.n * 8);
        r.n = y.n, r.e2 = y.e2;
        return;
    }
    if (r.e2 > y.e2) {
        shift_up(r, uint64_t(r.e2 - y.e2), c.e);
        r.e2 = y.e2;
    }
    addshift_into(r, y.p, y.n, uint64_t(y.e2 - r.e2), c.e);
}
// the top `w` limbs of v (w 0: all)
void keep_top(value &v, uint64_t w) noexcept {
    if (w && v.n > w) cut_below(v, v.e2 + int64_t(64 * (v.n - w)));
}
