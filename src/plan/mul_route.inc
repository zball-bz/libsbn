// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/mul.cpp's translation unit (the integer product above the S tier: its routes, quotes and runs;
// plan/mul.hpp), included there at its place inside the file's anonymous namespace (not a header of its own); it ends
// outside that namespace, with route_mul in sbn4::plan. The route by the measured tables: the small dispatch, the route
// by the total, and for unbalanced shapes the cost-planned blocked chunks (tuning::bcost; docs/design/unbalanced.md
// 14), serial and on a team. After it: plan/mul_ntt48.inc.

// The small dispatch for a shape the S tier did not take: u52 within its range, else the
// basecase rows (a short side under the tuned bound, or below the tables' first total).
constexpr mul_tier small_tier(size_t an) noexcept { return an <= core::u52_max_limbs ? mul_tier::u52 : mul_tier::basecase; }

// The route by the total (the one-dimensional tables; an >= bn, past the S tier): a short side to the small dispatch,
// else the entry of an + bn.
// short_bound false: the table's entry at the total even for a short side (the blocked tier's transform for its
// chunks: 2026-10-27 the short sides to 91-103 sent that lookup to u52 and refused every PQ16 chunk of bn 64-103).
mul_tier route_total(size_t an, size_t bn, bool square, const tuning &tu, core::pq16_shape *shape, unsigned width,
                     bool short_bound = true) noexcept {
    const uint64_t total = uint64_t(an) + bn;
    const tune_route &r = tune_route_for(tu, square, width, total);
    if (total < r.first_total || (short_bound && bn <= tune_short(r, an))) return small_tier(an);
    const tune_entry &e = tune_lookup(r, total);
    switch (tune_tier(e.tier)) {
    case tune_tier::small:
    case tune_tier::u52:   // a checked table gives u52 only where every split is within its range
        return small_tier(an);
    case tune_tier::pq16:
        if (shape) *shape = tune_shape(e);
        return mul_tier::pq16;
    case tune_tier::pq16_fold:
        if (shape) *shape = tune_shape(e);
        return mul_tier::pq16_fold;
    case tune_tier::ntt48:
        break;
    }
    return mul_tier::ntt48;
}

// ---- The cost-planned blocked PQ16 products (tuning::bcost; owner 2026-10-27, docs/design/unbalanced.md §14) ----

core::pq16_shape envelope_shape(unsigned i) noexcept {
    const auto &g = gen::pq16_envelope_worst[i];
    return {g.nfull, g.branch, g.radix, false, core::pq16::Recipe(g.recipe), g.bits, g.balanced};
}

// The serial route by the total's measured cost at `total` (its line in the interval).
double total_cost(const blocked_costs &bc, uint64_t total) noexcept {
    const cost_line &l = query(bc.total, total);
    return double(l.base) + double(l.per_limb) * double(total);
}

struct blocked_pick {
    unsigned shape;   // an envelope index; blocked_ntt_shape: NTT48 chunks
    size_t q;
    double cost;
};
constexpr unsigned blocked_ntt_shape = 255;
// c / bn at the NTT48 rows' points (2^(j/2))
constexpr double ntt_ratio[blocked_ntt_ratios] = {1, 1.4142135623730951, 2, 2.8284271247461903, 4, 5.656854249492381, 8,
                                                  11.313708498984761, 16, 22.627416997969522, 32, 45.254833995939045, 64};
// A folded chunk on shape i (blocked_fold_cost; version 15): c + bn in (ring + 1, fold_hi] (the shorter chunk folds too),
// bn below the ring, the low k = c + bn - ring limbs by the k x k short product (k <= bn); its cost, 0: none.
double fold_apply(const blocked_costs &bc, unsigned i, uint64_t c, uint64_t bn) noexcept {
    const blocked_fold_cost &f = bc.fold[i];
    const uint64_t t = c + bn;
    if (!f.base_ns || t <= uint64_t(f.ring) + 1 || t > f.fold_hi || c > f.ring || bn >= f.ring || t - f.ring > bn) return 0;
    const cost_line &m = query(bc.mullo, t - f.ring);
    return double(f.base_ns) + sbn4::algo::max(0.0, double(m.base) + double(m.per_limb) * double(t - f.ring));
}
// The cheapest chunks for an x bn by the measured costs (F + q A; b's spectrum once, q applications): each frontier
// shape (the least cost per limb at this bn, the hull tangent's neighbourhood) with its chunks at capacity (q = ceil(an
// / capacity)), then at that q evened onto the cheapest shape holding the evened chunk; and that holder at q = 2..4,
// where the chunks' count steps cost most. The wedge of the rounding is about 1 / q0 wide (q0: the tangent shape's
// chunks), so with few chunks smaller rings in more chunks compete (2026-10-27: 131072 x 8192, the frontier's rings of
// 49152-114688 limbs in 2-4 chunks, 1.12x a ring of 24576 in 8): for a product the route by the total puts at w >= 40 us,
// the holder at every q from q0 - 1 to min(3 q0, q0 + 16) as well (at most ~20 more O(1) candidates, < 1 % of it);
// with q0 <= 8, at every q to 2 q0 + 2 whatever the product.
// Folded chunks (version 15; owner 2026-10-28): a frontier shape also at the fewer chunks its fold window holds, and at
// every evened q the cheapest folded shape for the chunk's total as well (bench/runs/2026-10-28_more: a folded chunk
// costs 0.95-1.08 of a direct one per limb, so folds pay where they save a chunk).
// NTT48 chunks (version 16; owner 2026-10-28): the short side's row, its costs per limb interpolated between the chunk
// ratios it was measured at (no ring steps: the truncated transforms' cost moves with the chunk, steps of +-5 % where
// the plan's primes or rows change, bench/runs/2026-10-27_hull); the chunks at each measured ratio and q = 2, 3.
bool blocked_plan(uint64_t an, uint64_t bn, const blocked_costs &bc, double w, blocked_pick &best) noexcept {
    best = {0, 0, 0};
    if (bc.ntt) {
        const uint32_t ri = query(bc.ntt_row, bn);
        if (ri < bc.nntt) {
            const blocked_ntt_row &row = bc.ntt[ri];
            // toward the next row's short side by log2 bn (2026-10-28: a row's costs taken up to its next one put
            // the chunks 2-5 % low: the transforms grow with bn)
            const blocked_ntt_row *next = ri + 1 < bc.nntt ? &bc.ntt[ri + 1] : nullptr;
            const double u = next && bn > row.bn ? sbn4::algo::min(1.0, std::log2(double(bn) / row.bn) / std::log2(double(next->bn) / row.bn)) : 0;
            auto point = [&](unsigned j, double &a, double &f) {   // false: not measured
                a = row.apply[j], f = row.forward[j];
                if (!(a > 0)) return false;
                if (u > 0 && next->apply[j] > 0) a += u * (next->apply[j] - a), f += u * (next->forward[j] - f);
                return true;
            };
            auto chunks = [&](uint64_t q) {
                if (q < 2) return;
                const uint64_t c = (an + q - 1) / q;
                const double x = double(c) / double(bn);
                if (x < 1) return;
                unsigned j = 0;
                while (j + 1 < blocked_ntt_ratios && ntt_ratio[j + 1] <= x) ++j;
                double a, f;
                if (!point(j, a, f)) return;
                if (x > ntt_ratio[j]) {   // between two measured points (past the last: not measured)
                    double a1, f1;
                    if (j + 1 == blocked_ntt_ratios || !point(j + 1, a1, f1)) return;
                    const double t = (x - ntt_ratio[j]) / (ntt_ratio[j + 1] - ntt_ratio[j]);
                    a += t * (a1 - a), f += t * (f1 - f);
                }
                const double cost = f * double(c + bn) + double(q) * a * double(c);
                if (!best.q || cost < best.cost) best = {blocked_ntt_shape, size_t(q), cost};
            };
            chunks(2), chunks(3);
            for (unsigned j = 0; j < blocked_ntt_ratios && row.apply[j] > 0; ++j) {
                const uint64_t cj = uint64_t(ntt_ratio[j] * double(bn)), q = (an + cj - 1) / cj;
                if (q > 3) chunks(q);
            }
        }
    }
    if (bn > bc.bn_hi) return best.q != 0;   // PQ16's frontier: to bn_hi
    auto take = [&](unsigned i, uint64_t q, double apply) {
        const double cost = double(bc.shape[i].forward_ns) + double(q) * apply;
        if (!best.q || cost < best.cost) best = {i, size_t(q), cost};
    };
    auto consider = [&](unsigned i, uint64_t q) {   // (its capacity holds the chunks)
        const blocked_shape_cost &k = bc.shape[i];
        if (q < 2 || !k.apply_ns) return;
        take(i, q, double(k.apply_ns));
    };
    auto folded = [&](unsigned i, uint64_t q) {
        if (q < 2) return;
        if (const double a = fold_apply(bc, i, (an + q - 1) / q, bn)) take(i, q, a);
    };
    // the holder runs the chunk's total at every split: no capacity to check; a fold saves at most one chunk, so the
    // cheapest folded shape only below the tangent's chunks or at q <= 4, and folds only for products the route by the
    // total puts at 20 us or more (2026-10-28: the folds' lookups put a query at 180-200 ns, 4 % of the 3-5 us products
    // the route by the total then ran)
    const bool folds = bc.fold && w >= 20000;
    uint64_t q0 = 0;
    auto evened = [&](uint64_t q) {
        if (q < 2) return;
        const uint64_t t = (an + q - 1) / q + bn;
        const uint32_t h = query(bc.holder, t);
        if (h < bc.nshape) consider(h, q);
        if (folds && (q <= 4 || (q0 && q < q0))) {
            const uint32_t g = query(bc.fold_holder, t);
            if (g < bc.nshape) folded(g, q);
        }
    };
    const blocked_frontier &f = query(bc.frontier, bn);
    for (unsigned k = 0; k < blocked_frontier_width && f.shape[k] < bc.nshape; ++k) {
        const uint64_t u = core::pq16_linear_capacity(envelope_shape(f.shape[k]), bn);
        if (!u) continue;
        const uint64_t q = (an + u - 1) / u;
        if (!q0) q0 = q;
        consider(f.shape[k], q);
        evened(q);
        if (folds && bc.fold[f.shape[k]].base_ns) {   // its fold window's chunks: fewer of them
            const blocked_fold_cost &g = bc.fold[f.shape[k]];
            const uint64_t uf = sbn4::algo::min<uint64_t>(g.fold_hi > bn ? g.fold_hi - bn : 0, g.ring);
            if (uf > u) {
                const uint64_t qf = (an + uf - 1) / uf;
                if (qf < q) folded(f.shape[k], qf);
            }
        }
    }
    for (uint64_t q = 2; q <= 4; ++q) evened(q);
    if (q0 && q0 <= 8)   // few chunks, a wide wedge: every q to 2 q0 + 2 (4851 x 240: a band's ring of 2048 in 3
        for (uint64_t q = 5; q <= 2 * q0 + 2; ++q) evened(q);   // chunks for one of 1216 in 5, 1.08x)
    if (w >= 40000 && q0)
        for (uint64_t q = sbn4::algo::max<uint64_t>(q0, 6) - 1, e = sbn4::algo::min(3 * q0, q0 + 16); q <= e; ++q)
            if (q > (q0 <= 8 ? 2 * q0 + 2 : 4)) evened(q);
    return best.q != 0;
}

// On a team of w ranks (tuning::bcost_w; version 17, owner 2026-10-28): whole chunks per rank cost a round per w chunks
// (the rest once), so r rounds take q = r w chunks evened onto the cheapest shape holding them (one round with fewer
// chunks than ranks where w chunks would be shorter than bn). Rounds 1-4 and around the serial tangent's chunks over w;
// chunks at least bn (2435 x 609 on 8 ranks took 16 chunks of 153, 1.24x).
bool blocked_team_plan(uint64_t an, uint64_t bn, const blocked_costs &bc, const blocked_team_costs &tc, unsigned w,
                       blocked_pick &best) noexcept {
    best = {0, 0, 0};
    auto rounds = [&](uint64_t r) {
        uint64_t q = r * w;
        if (r == 1 && q * bn > an) q = sbn4::algo::max<uint64_t>(2, an / bn);
        if (r < 1 || q < 2 || q * bn > an) return;
        const uint32_t h = query(tc.holder, (an + q - 1) / q + bn);
        if (h >= bc.nshape || !tc.shape[h].round_ns) return;
        const double cost = double(tc.shape[h].round_rest_ns) + double((q + w - 1) / w) * double(tc.shape[h].round_ns);
        if (!best.q || cost < best.cost) best = {h, size_t(q), cost};
    };
    const blocked_frontier &f = query(bc.frontier, bn);
    uint64_t q0 = 0;
    if (f.shape[0] < bc.nshape)
        if (const uint64_t u = core::pq16_linear_capacity(envelope_shape(f.shape[0]), bn)) q0 = (an + u - 1) / u;
    const uint64_t r0 = (q0 + w - 1) / w;
    for (uint64_t r = 1; r <= 4; ++r) rounds(r);
    for (uint64_t r = r0 > 1 ? r0 - 1 : 1; r <= r0 + 2; ++r)
        if (r > 4) rounds(r);
    return best.q != 0;
}

}  // namespace

mul_tier route_mul(size_t an, size_t bn, bool square, const tuning &tu, core::pq16_shape *shape, unsigned width,
                   unbal_entry *blocked, unsigned unbal_width) noexcept {
    if (an < bn) std::swap(an, bn);
    mul_tier t;
    if (route_mul_s(an, bn, square, t)) return t;
    // A serial unbalanced shape whose route by the total runs a transform: the cheapest measured chunks against it
    // (tuning::bcost); the choice to blocked_setup as an entry of m 0 (ratio16: the envelope index | q << 8)
    const blocked_costs &bc = tu.bcost;
    // (the NTT48 rows past PQ16's bn_hi: the planner's domain to the last row's)
    const uint32_t ntt_ri = bc.ntt && bn > bc.bn_hi ? query(bc.ntt_row, bn) : 0xffffffffu;
    if (!square && an >= 2 * bn && bc.nshape && bn >= bc.bn_lo && (bn <= bc.bn_hi || ntt_ri < bc.nntt) &&
        (unbal_width ? unbal_width : width) <= 1) {
        const tune_route &r = tune_route_for(tu, false, 1, uint64_t(an) + bn);
        if (uint64_t(an) + bn >= r.first_total && bn > tune_short(r, an)) {
            // below the least ratio the tuner saw chunks win there (less a margin), no candidate is priced
            // (2026-10-27: the search added 70-80 ns to the queries it lost at ratios 2-4)
            const uint32_t r16 = bn <= bc.bn_hi ? query(bc.frontier, bn).ratio16 : bc.ntt[ntt_ri].ratio16;
            const double w = (unsigned __int128)an * 16 < (unsigned __int128)r16 * bn ? 0 : total_cost(bc, uint64_t(an) + bn);
            blocked_pick p;
            // (chunks only 3 % below it: the composition's own p5 error, bench/runs/2026-10-27_hull)
            if (w > 0 && blocked_plan(an, bn, bc, w, p) && p.q < (size_t(1) << 24) && p.cost * 1.03 < w) {
                if (blocked)
                    *blocked = unbal_entry{uint32_t(p.shape) | uint32_t(p.q) << 8,
                                           uint8_t(p.shape == blocked_ntt_shape ? unbal_kernel::ntt48 : unbal_kernel::pq16), 0, 0, 0};
                return mul_tier::blocked;
            }
            return route_total(an, bn, square, tu, shape, width);
        }
    }
    // A team product whose width has costs of its own (bn in the serial planner's PQ16 range): the cheapest rounds of
    // whole chunks per rank against the route by the total at that width; where the width's table blocks by NTT48 (each
    // chunk's product on the team), the table (2026-10-28: rounds of PQ16 chunks took 1.12-1.17x its NTT48 chunks at
    // 1763488 x 38968 and 2097152 x 46341 on 8 ranks)
    const unbal_table &ut = tune_unbal_table(tu, unbal_width ? unbal_width : width);
    const unbal_entry *ue = !square && an >= 2 * bn && ut.row.count ? unbal_band(ut, an, bn) : nullptr;
    if (const unsigned tw = unbal_width ? unbal_width : width;
        tw > 1 && !square && an >= 2 * bn && bc.nshape && bn >= bc.bn_lo && bn <= bc.bn_hi && unbal_width_index(tw) >= 0 &&
        tu.bcost_w[unbal_width_index(tw)].shape && !(ue && unbal_kernel(ue->kernel) == unbal_kernel::ntt48)) {
        const blocked_team_costs &tc = tu.bcost_w[unbal_width_index(tw)];
        const uint64_t total = uint64_t(an) + bn;
        const tune_route &r = tune_route_for(tu, false, width, total);
        if (total >= r.first_total && bn > tune_short(r, an)) {
            const cost_line &l = query(tc.total, total);
            const double w = double(l.base) + double(l.per_limb) * double(total);
            blocked_pick p;
            if (w > 0 && blocked_team_plan(an, bn, bc, tc, tw, p) && p.q < (size_t(1) << 24) && p.cost * 1.03 < w) {
                if (blocked) *blocked = unbal_entry{uint32_t(p.shape) | uint32_t(p.q) << 8, uint8_t(unbal_kernel::pq16), 0, 0, 0};
                return mul_tier::blocked;
            }
            return route_total(an, bn, square, tu, shape, width);
        }
    }
    if (!square && an >= 2 * bn && ut.row.count) {   // an unbalanced shape: by its shorter side and the ratio
        const unbal_entry *u = ue;
        // on a team a u52 row's chunks at every ratio, one per rank at least (blocked_setup; the team's width rule starts
        // at team_min_total): the width tables' ratios were measured on chunks of m bn, one or two below an 2048 (bh mul_2d
        // 2026-10-28, fresh-w8: the chunks at 0.3-0.9 of the serial product wherever a team ran them)
        if (!u && (unbal_width ? unbal_width : width) > 1) {
            const unbal_entry &f = query(ut.row, bn);
            if (unbal_kernel(f.kernel) == unbal_kernel::u52 && f.ratio16 != UINT32_MAX) u = &f;
        }
        // serially, u52 chunks only past its range: within it one u52 product does the same rows without the chunks'
        // seams and conversions (bh mul_2d 2026-10-27: blocked u52 at 1579-2048 x 3-4 took 1.18-1.33x the single
        // product); on a team the chunks run in parallel, as that width's table says
        if (u && !(unbal_kernel(u->kernel) == unbal_kernel::u52 && an <= core::u52_max_limbs &&
                   (unbal_width ? unbal_width : width) <= 1)) {
            if (unbal_kernel(u->kernel) == unbal_kernel::rows) return mul_tier::basecase;
            if (blocked) *blocked = *u;
            return mul_tier::blocked;
        }
    }
    return route_total(an, bn, square, tu, shape, width);
}
