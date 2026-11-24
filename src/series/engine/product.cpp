// SPDX-License-Identifier: LGPL-3.0-or-later
// Products at slots: the operands' rooms, the envelope's grid, a product's site and its slot, the product itself.
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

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
    if (ka < kb) std::swap(ka, kb);   // mul_need_of is symmetric in (an, bn)
    const uint32_t key = (uint32_t(c.rule.loaded) << 26 | uint32_t(c.rule.threads) << 18 | uint32_t(ka) << 9 | uint32_t(kb)) + 1;
    const unsigned i = (key * 2654435761u) >> 22;
    if (c.cache && c.cache->key[i] == key) {
        const need_cache::raw &r = c.cache->need[i];
        plan::mul_need n;
        n.frame = r.frame, n.width = r.width, n.stack = r.stack;
        return n;
    }
    const plan::mul_need n = plan::mul_need_of(grid_point(ka), grid_point(kb), false, c.rule);
    if (c.cache) c.cache->key[i] = key, c.cache->need[i] = need_cache::raw{n.frame, n.stack, n.width};
    return n;
}
plan::slot site(const ctx &c, uint64_t an, uint64_t bn) noexcept {
    plan::slot s;
    s.an = an, s.bn = bn;
    if (!an || !bn) return s;
    s.need = plan::mul_need_of(an, bn, false, c.rule);
    if (c.rule.threads > 1) s.need.stack = sbn4::algo::max<uint64_t>(s.need.stack, plan::mul_worker_stack_max());
    if (c.e || an + bn < plan::slot_envelope_min || an < 2 || bn < 2) return s;
    const bool sym = an == bn;
    for (unsigned ka = grid_first(an); grid_point(ka) <= an; ++ka)
        for (unsigned kb = grid_first(bn); grid_point(kb) <= bn && (!sym || kb <= ka); ++kb)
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
        c.stack = sbn4::algo::max(c.stack, s.need.stack);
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
        if (x.n + y.n >= exec_copy_min) exec_copy(*c.e, dst.p, t, x.n + y.n);
        else std::memcpy(dst.p, t, (x.n + y.n) * 8);
        c.restore(mk);
    }
    dst.n = x.n + y.n, dst.e2 = x.e2 + y.e2, dst.neg = x.neg ^ y.neg;
    trim(dst);
}

}  // namespace sbn4::series::engine
