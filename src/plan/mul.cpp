// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/mul.hpp"
#include "common/query_count.hpp"
#include "core/pq16/pq16.hpp"
#include "core/u52/u52.hpp"
#include "gen/znver5/ntt48_rule.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "gen/znver5/route_mul.hpp"
#include "gen/znver5/team_load_cost.hpp"
#include "plan/fold.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "plan/tune.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace sbn4::plan {

using core::limb;

namespace {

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
    return double(f.base_ns) + std::max(0.0, double(m.base) + double(m.per_limb) * double(t - f.ring));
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
            const double u = next && bn > row.bn ? std::min(1.0, std::log2(double(bn) / row.bn) / std::log2(double(next->bn) / row.bn)) : 0;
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
            const uint64_t uf = std::min<uint64_t>(g.fold_hi > bn ? g.fold_hi - bn : 0, g.ring);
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
        for (uint64_t q = std::max<uint64_t>(q0, 6) - 1, e = std::min(3 * q0, q0 + 16); q <= e; ++q)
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
        if (r == 1 && q * bn > an) q = std::max<uint64_t>(2, an / bn);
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

namespace {

// ---- The L tier (NTT48; Bailey plans on a team): its quote with this entry's takes ----

// The frame bytes ntt48_run takes for a plan: tables and work (the L tier writes any r: no output copy since
// 2026-10-31, before it held 16 bytes per limb in every quote for outputs that are not 64-byte aligned).
// A fold-back plan (p.ring): the mullo of the excess runs first and rewinds, then the ring; the larger of the two.
uint64_t ntt48_frame(const ntt48_plan &p) noexcept {
    const uint64_t ring = ntt48_frame_takes(p);
    if (!p.ring) return ring;
    const size_t k = p.an + p.bn - ntt48_ring_limbs(p);
    return std::max(ring, mullo_need(p.an, p.bn, k, p.square, mul_rule{&default_tuning(), 1, false}).frame);
}

// Fold-back (2026-10-23): the prime count of the measured fold table at this total, 0 for none.
unsigned ntt48_fold_np(uint64_t total) noexcept {
    if (!gen::ntt48_fold_runs || total < gen::ntt48_fold_rule[0].first_total || total > gen::ntt48_rule_last_total) return 0;
    unsigned lo = 0, hi = gen::ntt48_fold_runs - 1;
    while (lo < hi) {
        const unsigned mid = (lo + hi + 1) / 2;
        if (gen::ntt48_fold_rule[mid].first_total <= total) lo = mid;
        else hi = mid - 1;
    }
    return gen::ntt48_fold_rule[lo].np;
}

// The L tier's query within a frame budget (0: none) and a team width: its own ladder prices each candidate as
// ntt48_run's frame (ntt48_frame: the tables and the work at the candidate's alignment), so a budget
// equal to a plan's quote gets that plan (before 2026-10-24 the ladder had the budget less the worst work padding,
// 2 MiB, and refused a limit of its own quote wherever the work was 64 or 4096 aligned).
// loaded (mul_rule::loaded): the loaded rule's candidate first, where it names one and it fits.
status ntt48_quote_all(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p, unsigned threads,
                       bool loaded) noexcept;
// lean (mul_rule::ntt_lean): the plan's prime groups of at most lean primes where it is a linear Bailey product (not a
// square), the same primes and width (ntt48_query_lean)
status ntt48_quote(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p, unsigned threads = 1,
                   bool loaded = false, unsigned lean = 0) noexcept {
    const status s = ntt48_quote_all(an, bn, square, budget, p, threads, loaded);
    if (!s.ok() || !lean || square || p.flat || p.ring || p.middle || p.np < 2) return s;
    ntt48_plan q;
    if (ntt48_query_lean(an, bn, p.np, lean < p.np ? lean : p.np - 1u, q, p.width > 1 ? p.width : 1).ok()) p = q;
    return s;
}
status ntt48_quote_all(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p, unsigned threads,
                       bool loaded) noexcept {
    if (loaded) {
        unsigned np = 0, width = 1;
        bool flat = false;
        if (ntt48_loaded_candidate(uint64_t(an) + (square ? an : bn), threads, np, flat, width) &&
            ntt48_query_candidate(an, bn, square, np, flat, p, width > threads ? threads : width).ok() &&
            (!budget || ntt48_frame(p) <= budget))
            return ok_status();
    }
    // The fold table first (measured on one thread; its ring is Flat): its ring when one fits the operands and the
    // budget, else the linear plans; none fits: insufficient with the smaller need of the ring and the linear ladder
    // (2026-10-26: the ladder's alone was reported, above the ring's own quote, so its quote less one byte asked for
    // more than the quote).
    uint64_t ring_need = 0;
    if (const unsigned np = threads > 1 ? 0 : ntt48_fold_np(an + (square ? an : bn)))
        if (ntt48_query_fold(an, bn, square, np, p).ok()) {
            if (!budget || ntt48_frame(p) <= budget) return ok_status();
            ring_need = ntt48_frame(p);
        }
    ntt48_limits limits;
    limits.threads = threads;
    limits.memory_bytes = budget;
    limits.frame_takes = true;
    status s = ntt48_query(an, bn, square, limits, p);
    if (s.c == code::insufficient && ring_need && ring_need < s.needed) s.needed = ring_need;
    return s;
}

// A fold-back plan: the mullo of the excess k into r[c ..), the ring product into r[0 .. c), fold_bnm1 in place.
void ntt48_fold_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b) noexcept {
    const size_t c = ntt48_ring_limbs(p), k = p.an + p.bn - c;
    mullo(e, r + c, a, p.an, p.square ? a : b, p.bn, k, p.square, mul_rule{&default_tuning(), 1, false});
    {
        frame_scope scope(e.stack);
        frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
        const void *h = ntt48_prepare(p, tables);
        SBN4_FRAME_RETIRED(tables);
        void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        ntt48_execute(p, h, r, a, p.square ? nullptr : b, work);
    }
    fold_bnm1(r, r, c, r + c, k);
}

void ntt48_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b) noexcept {
    if (p.ring) {
        ntt48_fold_run(e, p, r, a, b);
        return;
    }
    if (p.width > 1) team_wake(team_part(e.team, 0, p.width));   // parked workers come up while the frame is taken
    frame_scope scope(e.stack);
    frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables, e.team);
    SBN4_FRAME_RETIRED(tables);
    void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    ntt48_execute(p, h, r, a, p.square ? nullptr : b, work, e.team);
}

// An NTT48 product inside a composite: its query without a budget (the composite's quote holds it), so the same plan
// at the query and at the execution. At execution its sizes are within the tier's limits (the composite's query
// refused the shapes whose products are not); at a composite's query (rule.beyond) a product past the tier records its
// status there and plans as nothing (false).
bool ntt48_inner(size_t an, size_t bn, bool square, const mul_rule &rule, ntt48_plan &p) noexcept {
    const status s = ntt48_quote(an, bn, square, 0, p, 1, rule.loaded, rule.ntt_lean);
    if (s.ok()) return true;
    SBN4_INVARIANT(rule.beyond, "an NTT48 product inside a composite within the tier's limits");
    if (rule.beyond->ok()) *rule.beyond = s;
    p = ntt48_plan{};
    return false;
}
// At execution: the same plan, past the tier the invariant.
ntt48_plan ntt48_inner_run(size_t an, size_t bn, bool square, const mul_rule &rule) noexcept {
    ntt48_plan p;
    mul_rule r{nullptr, 1, false, rule.loaded};
    r.ntt_lean = rule.ntt_lean;
    (void)ntt48_inner(an, bn, square, r, p);
    return p;
}

// ---- PQ16 and the width rule ----

// A product's route under a rule (an >= bn): the tier, the PQ16 shape it runs and the team width it is given (a
// linear product: where its shape splits; a fold: the rule's width, which its ring, assembly and mullo use where
// they can). The shape comes from the route measured at that width (tune_route_for), which priced every shape split
// where it splits and serial where not, and the folds by their ring's split: no shape substitution at run time (the
// cost-model substitute of branch mt-plan 6f5c5de, 0.1-0.3 us a call, picked 1.2-1.6x slower shapes next to the
// powers of two; bench/runs/2026-10-22_exec).
// A blocked product (docs/design/unbalanced.md §5-§6; an >= 2 bn): a in q chunks, the first q - d of c limbs and the
// last d of c - 1 (an = q c - d, the chunks as even as they go), each times b by the kernel and added into r at its
// offset; pq16: b's spectrum stored once (its uses (c, bn) and (c - 1, bn)), on the shape the route takes at the
// chunk's total.
struct blocked_route {
    unbal_kernel kernel;
    size_t c, q, d;
    unsigned width;     // ranks taking whole chunks (docs/design/unbalanced.md §7; 1: the caller alone)
    unsigned pw;        // the ranks each chunk's product runs on (its kernel plan's width; 1: the caller alone)
    bool caller_only;   // u52 whose chunks' machine stack exceeds blocked_worker_stack: no chunks per rank
    spectrum_plan sp;   // pq16
    ntt48_plan ntt;     // ntt48: the chunks' linear Flat plan (an = c), b stored; the d short chunks zero-padded to c
};
struct mul_route {
    mul_tier tier;
    core::pq16_shape shape;
    unsigned width;
    blocked_route blk;   // tier blocked
};

// The blocked route of an x bn (an >= 2 bn) by its entry; false where the kernel cannot run it (an entry tuning_check
// refuses; the route by the total then). u52: chunks of at most m bn and u52_max_limbs. pq16: chunks of at most the ring
// of the route's transform at the total (m' + 1) bn less bn for m' up to m, each on a direct shape (below).
// The machine stack a chunk may take on a team worker: the team's worker stacks are team_options' 256 KiB by default
// and every other kernel stays within it (PQ16 64 KiB, NTT48 Flat 160 KiB); u52's grows with its operands (16 KiB +
// u52_scratch_bytes: 262 KiB at 2048 x 1448 overflowed a worker in the tuner, 2026-10-26).
constexpr size_t blocked_worker_stack = size_t(192) << 10;
constexpr size_t u52_chunk_stack(size_t c, size_t bn) noexcept { return 16384 + 4096 + core::u52_scratch_bytes(c, bn); }

// The route's first direct PQ16 shape at a total of at least `total` (its ring holds it), past the folds' intervals
// (at most four): the blocked chunks' transform (a fold admits only wrapped products). false: none.
bool route_direct(uint64_t total, const tuning &tu, unsigned width, core::pq16_shape &s) noexcept {
    for (unsigned k = 0; k < 4; ++k) {
        const tune_route &r = tune_route_for(tu, false, width, total);
        if (total < r.first_total) return false;
        const tune_entry &e = tune_lookup(r, total);
        if (tune_tier(e.tier) == tune_tier::pq16) {
            s = tune_shape(e);
            return core::pq16_ring_limbs(s) >= total;
        }
        const uint32_t end = r.total.key[&e - r.total.data];
        if (tune_tier(e.tier) != tune_tier::pq16_fold || end == UINT32_MAX) return false;
        total = uint64_t(end) + 1;
    }
    return false;
}

// w: the route's team width; the entry's team mode product asks the kernel's plans for it (PQ16 where the shape splits,
// NTT48 Flat: whole primes per rank), whose width then pw is.
bool blocked_setup(size_t an, size_t bn, const unbal_entry &u, const tuning &tu, unsigned w, blocked_route &br) noexcept {
    const unbal_kernel k = unbal_kernel(u.kernel);
    const size_t m = size_t(u.m ? u.m : 1) * bn;
    const unsigned pw = w > 1 && unbal_team(u.team) == unbal_team::product ? w : 1;
    const unsigned pw16 = std::min(pw, 8u);   // PQ16's team split: 2, 4, 8 ranks
    br.pw = 1;
    br.caller_only = false;
    auto even = [&](size_t cmax) {   // q chunks of c or c - 1 limbs
        br.q = (an + cmax - 1) / cmax;
        br.c = (an + br.q - 1) / br.q;
        br.d = br.q * br.c - an;
    };
    br.kernel = k;
    br.sp = spectrum_plan{};
    br.ntt = ntt48_plan{};
    if (k == unbal_kernel::ntt48) {   // chunks of at least bn (m >= 2 and an >= 2 bn), the L tier's prime count for one
        if (!u.m) {   // the cost planner's choice (route_mul): ratio16 >> 8 chunks
            br.q = u.ratio16 >> 8;
            if (br.q < 2 || an < br.q) return false;
            br.c = (an + br.q - 1) / br.q;
            br.d = br.q * br.c - an;
        } else {
            if (u.m < 2) return false;
            even(m);
        }
        ntt48_plan q;
        if (!ntt48_query(br.c, bn, false, ntt48_limits{}, q).ok()) return false;
        if (!ntt48_query_candidate(br.c, bn, false, q.np, true, br.ntt, pw).ok() || !ntt48_spectrum_bytes(br.ntt)) return false;
        br.pw = br.ntt.width > 1 ? br.ntt.width : 1;
        return true;
    }
    if (k == unbal_kernel::u52) {
        if (bn > core::u52_max_limbs) return false;
        size_t cmax = std::min(m, core::u52_max_limbs);
        if (w > 1) {   // chunks per rank: as long as a worker's stack holds, else on the caller
            // and at least one per rank of 8 at most, each at least bn (2026-10-28: chunks of m bn left an <= 2048 at bn
            // 45-75 in one, the product on one rank or by the total on the team, 1.3-1.6x what a 2-chunk team took past
            // 2048; on the 16 class more ranks only where the chunks of m bn are more: filled to 16 at an 16384, bn 45-128
            // took 1.6-1.9x the 8-12 ranks of those)
            const size_t fill = std::min(w, 8u);
            cmax = std::min(cmax, std::max<size_t>(bn, (an + fill - 1) / fill));
            size_t c = cmax;
            while (c > 1 && u52_chunk_stack(c, bn) > blocked_worker_stack) c -= c / 8 + 1;
            if (u52_chunk_stack(c, bn) <= blocked_worker_stack) cmax = c;
            else br.caller_only = true;
        }
        even(cmax);
        return true;
    }
    if (k != unbal_kernel::pq16) return false;
    if (!u.m) {   // the cost planner's choice (route_mul): the envelope's shape ratio16 & 255 in ratio16 >> 8 chunks
        const unsigned i = u.ratio16 & 255;
        if (i >= gen::pq16_envelope_count || (u.ratio16 >> 8) < 2) return false;
        br.q = u.ratio16 >> 8;
        br.c = (an + br.q - 1) / br.q;
        br.d = br.q * br.c - an;
        const spectrum_use uses[2] = {{br.c, bn, spectrum_mode::linear}, {br.c - 1, bn, spectrum_mode::linear}};
        if (!spectrum_query_on(envelope_shape(i), uses, br.c > 1 ? 2u : 1u, br.sp, tu, 1).ok()) return false;
        br.pw = 1;   // (on a team whole chunks per rank)
        return true;
    }
    // Per chunk multiple m' (the entry's m, then halved down to 2): the chunks as long as the ring of the route's
    // transform at (m' + 1) bn holds with b (a fold's ring there, its shape running them unwrapped), evened out, on the
    // route's first direct shape at their own total or above (route_direct) where its ring is shorter (2026-10-27: past
    // a step of q the chunks filled 2/3 of the ring; bn 215 at an 1876-2432 took 1.12-1.28x the route by the total;
    // route_direct's shape past a fold, also when longer, put bn 76-91 on rings of 800 for 640, 1.2-1.4x slower); a
    // shape that does not run them: spectrum_query's for their total.
    // The entry's m where it makes at least four chunks or its ring exceeds 8192 limbs (the tuner measured it at the
    // largest ratio); else (a step of q costs a third or a quarter of a small ring) among the m' of at least two chunks
    // the cheapest by core::pq16's cost model: b's forward and each chunk's forward and inverse, (2q + 1) / 3 of a
    // chunk's product, and q / 6 more for the sums and each application's setup (bench/runs/2026-10-27_blocked: within
    // 0.4 % of the fastest m at bn 128-2048, ratios 2-32). At larger rings the model (v3's fit) took smaller ones 1.1-1.2x
    // slower on bh: 20-bit rings of 20480 limbs for 16-bit ones of 32768 (77936 x 3444, 524288 x 3756). No search of
    // the envelope per m' (spectrum_query took 150-480 ns a call).
    core::pq16_shape ps{};
    size_t pq = 0;
    double pcost = 0;
    for (unsigned mm = std::max<unsigned>(u.m, 1); mm; mm = mm / 2 >= 2 ? mm / 2 : 0) {
        core::pq16_shape s{};
        const mul_tier t0 = route_total(size_t(mm) * bn, bn, false, tu, &s, pw16, false);   // on the team: that width's
        if (t0 != mul_tier::pq16 && t0 != mul_tier::pq16_fold) continue;
        const uint64_t ring0 = core::pq16_ring_limbs(s);
        if (ring0 <= bn) continue;
        const size_t q = (an + ring0 - bn - 1) / (ring0 - bn);
        if (q < 2) continue;
        const size_t c = (an + q - 1) / q;
        // the shape at (m' + 1) bn (its ring holds the chunk; a fold's ring unwrapped) and, where shorter,
        // route_direct's: both priced (a shorter odd-radix ring priced above m' 4 put 77936 x 3444 on 6 chunks of 20480
        // for 3 of 32768, 1.15x slower)
        core::pq16_shape cs{};   // else the shape at (m' + 1) bn: its ring holds the chunk (a fold's ring unwrapped)
        if (route_direct(c + bn, tu, pw16, cs) && core::pq16_ring_limbs(cs) < ring0) s = cs;
        const double cost = core::pq16::native_cost_of(s, c, bn) * double(5 * q + 2);
        if (!pq || cost < pcost) ps = s, pq = q, pcost = cost;
        if (mm == std::max<unsigned>(u.m, 1) && (q >= 4 || ring0 > 8192)) break;
    }
    if (!pq) return false;
    br.q = pq;
    br.c = (an + pq - 1) / pq;
    br.d = pq * br.c - an;
    const spectrum_use uses[2] = {{br.c, bn, spectrum_mode::linear}, {br.c - 1, bn, spectrum_mode::linear}};
    const unsigned nu = br.c > 1 ? 2u : 1u;
    if (!spectrum_query_on(ps, uses, nu, br.sp, tu, pw16).ok() && !spectrum_query(br.c + bn, uses, nu, br.sp, tu).ok())
        return false;
    br.pw = br.sp.width > 1 ? br.sp.width : 1;
    return true;
}

// What a blocked product takes: the chunks' product after the first (the first is written into r), pq16 the tables,
// b's spectrum and the larger of the forward's and an application's scratch; ntt48 the plan's tables and work, b's
// spectrum, every chunk's product (its output aligned) and a padded chunk.
// On a team (width > 1): the tables and b's spectrum, then each rank's slice (blocked_slice: its chunk's product, the
// kernel's scratch), the chunks' top bn limbs (H) for the caller's sums; the workers' stacks the kernel's.
uint64_t blocked_slice(size_t bn, const blocked_route &br) noexcept {
    const uint64_t t = take_bytes(uint64_t(br.c + bn) * sizeof(limb));
    switch (br.kernel) {
    case unbal_kernel::pq16: return t + br.sp.apply_bytes;
    case unbal_kernel::ntt48:
        return t + br.ntt.work_bytes + (br.ntt.work_alignment > 64 ? br.ntt.work_alignment : 64) - 1 +
               (br.d ? take_bytes(uint64_t(br.c) * sizeof(limb)) : 0);
    default: return t;
    }
}
mul_need blocked_need(size_t bn, const blocked_route &br) noexcept {
    if (br.width > 1) {
        const uint64_t shared = br.kernel == unbal_kernel::pq16    ? br.sp.table_bytes + take_bytes(br.sp.spectrum_bytes)
                                : br.kernel == unbal_kernel::ntt48 ? br.ntt.table_bytes + 63 + take_bytes(ntt48_spectrum_bytes(br.ntt))
                                                                   : 0;
        const uint64_t stack = br.kernel == unbal_kernel::u52     ? u52_chunk_stack(br.c, bn)
                               : br.kernel == unbal_kernel::ntt48 ? br.ntt.stack_bytes + 4096
                                                                  : 0;
        return {shared + take_bytes(uint64_t(br.q) * bn * sizeof(limb)) + take_bytes(br.width * blocked_slice(bn, br)),
                br.width, std::max<uint64_t>(mul_worker_stack_bytes, stack)};
    }
    // On the caller (each chunk's product on pw ranks): u52 and PQ16 write each chunk into r, the previous chunk's top
    // bn limbs set aside (S) and added back; NTT48 into an aligned T.
    if (br.kernel == unbal_kernel::ntt48)
        return {ntt48_frame_takes(br.ntt) + take_bytes(ntt48_spectrum_bytes(br.ntt)) +
                    take_bytes(uint64_t(br.c + bn) * sizeof(limb)) + (br.d ? take_bytes(uint64_t(br.c) * sizeof(limb)) : 0),
                br.pw, br.pw > 1 ? std::max<uint64_t>(mul_worker_stack_bytes, br.ntt.stack_bytes + 4096) : 0};
    const uint64_t t = br.q > 1 ? take_bytes(uint64_t(bn) * sizeof(limb)) : 0;
    if (br.kernel == unbal_kernel::u52) return {t, 1};
    const spectrum_plan &sp = br.sp;
    return {sp.table_bytes + take_bytes(sp.spectrum_bytes) + t + std::max(sp.apply_bytes, sp.forward_bytes), br.pw,
            br.pw > 1 ? mul_worker_stack_bytes : 0};
}

// r[0 .. an + bn) = a b by the blocked route (an >= 2 bn): chunk i's product into r (the first) or T, T added over the
// previous chunk's top bn limbs and copied above them.
// A rank's chunks on a team (blocked_run's width > 1): every width-th from its rank, each product into the rank's slice,
// its low limbs into r and its top bn limbs into H.
struct blocked_team {
    const blocked_route *br;
    const limb *a, *b;
    limb *r, *H;
    size_t bn;
    const void *tables, *spec;
    uint8_t *slices;
    uint64_t slice;
    const tuning *tu;
};
size_t chunk_at(const blocked_route &br, size_t i) noexcept {   // chunks q - d .. q - 1 are one limb shorter
    return i * br.c - (i > br.q - br.d ? i - (br.q - br.d) : 0);
}
void blocked_rank(void *ctx, unsigned rank, unsigned width) {
    const blocked_team &j = *static_cast<const blocked_team *>(ctx);
    const blocked_route &br = *j.br;
    const size_t bn = j.bn;
    frame f(j.slices + rank * j.slice, j.slice);
    for (size_t i = rank; i < br.q; i += width) {
        frame_scope scope(f);
        const size_t at = chunk_at(br, i), len = i < br.q - br.d ? br.c : br.c - 1;
        auto *T = static_cast<limb *>(f.take((br.c + bn) * sizeof(limb), 64));
        switch (br.kernel) {
        case unbal_kernel::u52:
            core::mul_u52(T, j.a + at, len, j.b, bn);
            break;
        case unbal_kernel::pq16:
            spectrum_apply(br.sp, j.tables, exec{f}, T, j.a + at, len, j.spec, j.b, bn, spectrum_mode::linear, *j.tu);
            break;
        default: {
            void *work = f.take(br.ntt.work_bytes, br.ntt.work_alignment < 64 ? 64 : br.ntt.work_alignment);
            const limb *x = j.a + at;
            if (len < br.c) {
                auto *P = static_cast<limb *>(f.take(br.c * sizeof(limb), 64));
                std::memcpy(P, x, len * sizeof(limb));
                P[len] = 0;
                x = P;
            }
            ntt48_apply(br.ntt, j.tables, T, x, j.spec, work);
            break;
        }
        }
        std::memcpy(j.r + at, T, len * sizeof(limb));
        std::memcpy(j.H + i * bn, T + len, bn * sizeof(limb));
    }
    SBN4_FRAME_RETIRED(f);
}

void blocked_run(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const blocked_route &br,
                 const tuning &tu) noexcept {
    frame_scope scope(e.stack);
    if (br.width > 1) {   // whole chunks per rank, then the tops added in order by the caller
        const team_view v = team_part(e.team, 0, br.width);
        team_wake(v);
        blocked_team j{&br, a, b, r, nullptr, bn, nullptr, nullptr, nullptr, blocked_slice(bn, br), &tu};
        if (br.kernel == unbal_kernel::pq16) {
            j.tables = spectrum_tables(br.sp, e.stack);
            j.spec = e.stack.take(size_t(br.sp.spectrum_bytes), 64);
        } else if (br.kernel == unbal_kernel::ntt48) {
            frame tables(e.stack.take(br.ntt.table_bytes, 64), br.ntt.table_bytes);
            j.tables = ntt48_prepare(br.ntt, tables);
            SBN4_FRAME_RETIRED(tables);
            j.spec = e.stack.take(size_t(ntt48_spectrum_bytes(br.ntt)), 64);
        }
        j.H = e.stack.take<limb>(br.q * bn);
        j.slices = static_cast<uint8_t *>(e.stack.take(br.width * j.slice, 64));
        if (br.kernel == unbal_kernel::pq16) {
            spectrum_forward(br.sp, j.tables, e, const_cast<void *>(j.spec), b, bn);
        } else if (br.kernel == unbal_kernel::ntt48) {   // on rank 0's slice's work
            frame f(j.slices, j.slice);
            f.take((br.c + bn) * sizeof(limb), 64);
            ntt48_forward(br.ntt, j.tables, const_cast<void *>(j.spec), b,
                          f.take(br.ntt.work_bytes, br.ntt.work_alignment < 64 ? 64 : br.ntt.work_alignment));
            SBN4_FRAME_RETIRED(f);
        }
        team_run(v, blocked_rank, &j);
        std::memset(r + an, 0, bn * sizeof(limb));
        for (size_t i = 0; i < br.q; ++i) {
            const size_t at = chunk_at(br, i + 1) , n = an + bn - at;   // chunk i's top, above its low limbs
            const limb cy = core::add_n(r + at, r + at, j.H + i * bn, bn);
            const limb top = cy && n > bn ? core::add_1(r + at + bn, n - bn, cy) : cy;
            SBN4_CHECKED_INVARIANT(!top, "a blocked product within an + bn limbs");
            (void)top;
        }
        return;
    }
    if (br.pw > 1) team_wake(team_part(e.team, 0, br.pw));   // each chunk's product on the team
    if (br.kernel == unbal_kernel::ntt48) {
        const ntt48_plan &p = br.ntt;
        const team_view v = team_part(e.team, 0, p.width > 1 ? p.width : 1);
        frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
        const void *h = ntt48_prepare(p, tables, v);
        SBN4_FRAME_RETIRED(tables);
        void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        void *spec = e.stack.take(size_t(ntt48_spectrum_bytes(p)), 64);
        ntt48_forward(p, h, spec, b, work, v);
        auto *T = static_cast<limb *>(e.stack.take((br.c + bn) * sizeof(limb), 64));
        auto *P = br.d ? static_cast<limb *>(e.stack.take(br.c * sizeof(limb), 64)) : nullptr;
        size_t at = 0;
        for (size_t i = 0; i < br.q; ++i) {
            const size_t len = i < br.q - br.d ? br.c : br.c - 1;
            const limb *x = a + at;
            if (len < br.c) {   // zero-padded to the plan's length: the product's top limb zero
                std::memcpy(P, x, len * sizeof(limb));
                P[len] = 0;
                x = P;
            }
            ntt48_apply(p, h, T, x, spec, work, v);
            if (!i) {
                std::memcpy(r, T, (len + bn) * sizeof(limb));
            } else {
                const limb cy = core::add_n(r + at, r + at, T, bn);
                std::memcpy(r + at + bn, T + bn, len * sizeof(limb));
                const limb top = cy ? core::add_1(r + at + bn, len, cy) : 0;
                SBN4_CHECKED_INVARIANT(!top, "a blocked product within an + bn limbs");
                (void)top;
            }
            at += len;
        }
        return;
    }
    const void *tab = nullptr;
    void *spec = nullptr;
    if (br.kernel == unbal_kernel::pq16) {
        tab = spectrum_tables(br.sp, e.stack, e.team);
        spec = e.stack.take(size_t(br.sp.spectrum_bytes), 64);
        spectrum_forward(br.sp, tab, e, spec, b, bn);
    }
    // each chunk's product straight into r over the previous chunk's top bn limbs, set aside in S and added back
    limb *S = br.q > 1 ? e.stack.take<limb>(bn) : nullptr;
    size_t at = 0;
    for (size_t i = 0; i < br.q; ++i) {
        const size_t len = i < br.q - br.d ? br.c : br.c - 1;
        if (i) std::memcpy(S, r + at, bn * sizeof(limb));
        if (br.kernel == unbal_kernel::u52) core::mul_u52(r + at, a + at, len, b, bn);
        else spectrum_apply(br.sp, tab, e, r + at, a + at, len, spec, b, bn, spectrum_mode::linear, tu);
        if (i) {
            const limb cy = core::add_n(r + at, r + at, S, bn);
            const limb top = cy ? core::add_1(r + at + bn, len, cy) : 0;
            SBN4_CHECKED_INVARIANT(!top, "a blocked product within an + bn limbs");
            (void)top;
        }
        at += len;
    }
}

bool blocked_on(size_t an, size_t bn, core::pq16_shape s, size_t q, const tuning &tu, blocked_route &br) noexcept {
    if (q < 2 || an < q) return false;
    br = blocked_route{};
    br.kernel = unbal_kernel::pq16;
    br.q = q;
    br.c = (an + q - 1) / q;
    br.d = q * br.c - an;
    br.width = br.pw = 1;
    const spectrum_use uses[2] = {{br.c, bn, spectrum_mode::linear}, {br.c - 1, bn, spectrum_mode::linear}};
    return spectrum_query_on(s, uses, br.c > 1 ? 2u : 1u, br.sp, tu, 1).ok();
}

[[maybe_unused]] bool fold_in_range(core::pq16_shape s, uint64_t total) noexcept {
    uint64_t lo = 0, hi = 0;
    return core::pq16_fold_range(s, lo, hi) && total >= lo && total <= hi;
}

// wide: the call's threads when more than 8 (route_first): its unbalanced route is the width-16 class's, on up to 16
// ranks (the products by their total keep the rule's width).
mul_route route_rule(size_t an, size_t bn, bool square, const mul_rule &rule, unsigned wide = 0) noexcept {
    mul_route out{mul_tier::basecase, {}, 1, {}};
    unsigned w = team_width_for(uint64_t(an) + bn, rule.threads);
    unsigned uw = wide > 8 && w > 1 ? std::min(wide, 16u) : w;
    unbal_entry u{};
    out.tier = route_mul(an, bn, square, *rule.tu, &out.shape, w, &u, uw);
    // an unbalanced shape its width leaves to the small dispatch (one rank: u52, past its range the basecase rows): the
    // serial route (2026-10-28: 2233 x 12, 25, 49 below the 8-rank table's u52 ratios took the basecase rows, 4.8-7.2x
    // the serial u52 chunks)
    if (w > 1 && !square && an >= 2 * bn && (out.tier == mul_tier::basecase || out.tier == mul_tier::u52)) {
        w = uw = 1;
        out.tier = route_mul(an, bn, square, *rule.tu, &out.shape, 1, &u, 1);
    }
    // an entry its kernel cannot run, or one chunk (the whole product on a transform for longer chunks): by the total;
    // on a team whole chunks per rank, on as many ranks as there are chunks
    // (the entry's team mode: whole chunks per rank, or each chunk's product on the team where its kernel splits)
    if (out.tier == mul_tier::blocked && (!blocked_setup(an, bn, u, *rule.tu, uw, out.blk) || out.blk.q < 2))
        out.tier = route_total(an, bn, square, *rule.tu, &out.shape, w);
    if (out.tier == mul_tier::blocked) {
        out.blk.width = out.blk.pw > 1 || out.blk.caller_only ? 1 : unsigned(std::min<size_t>(uw, out.blk.q));
        out.width = std::max(out.blk.width, out.blk.pw);
    }
    // A table in use passed tuning_check (the default: tuning_gate; the tuner builds its passes' tables from the shapes'
    // capacities), so each PQ16 entry runs every split of its interval and each fold entry's interval lies in its fold
    // range: the route tests neither (a third of a fresh PQ16 query's 42 ns, bench/runs/2026-10-24_api).
    switch (out.tier) {
    case mul_tier::pq16:
        SBN4_CHECKED_INVARIANT(core::pq16_supported(out.shape, an, bn), "a checked table's PQ16 entry runs its interval");
        if (w > 1 && core::pq16_team_splits(out.shape, w)) out.width = w;
        break;
    case mul_tier::pq16_fold:
        SBN4_CHECKED_INVARIANT(fold_in_range(out.shape, an + bn), "a checked table's fold entry lies in its fold range");
        out.width = w;
        break;
    default:
        break;
    }
    return out;
}

// The ladder's first step: the route at the call's whole cap, and the L tier on a team from the measured handover
// where the PQ16 width tables (tuned before NTT48 ran on a team) still route PQ16 (2026-10-24,
// bench/runs/2026-10-24_w8band). threads: the caller's limit (the handover's thread class; rule.threads is it capped
// at 8).
mul_route route_first(size_t an, size_t bn, bool square, const mul_rule &rule, unsigned threads) noexcept {
    mul_route rt = route_rule(an, bn, square, rule, threads);
    if (rule.threads > 1 && (rt.tier == mul_tier::pq16 || rt.tier == mul_tier::pq16_fold) &&
        uint64_t(an) + bn >= ntt48_team_handover(threads, square))
        rt.tier = mul_tier::ntt48;
    return rt;
}

// A linear PQ16 product's scratch (a square's: one spectrum): its own, or the team's (the rows split's parallel emit)
// unless lean.
uint64_t linear_scratch(core::pq16_shape s, size_t an, size_t bn, bool square, unsigned width, bool lean) noexcept {
    const size_t sb = core::pq16_scratch_bytes(s, an, bn, square);
    if (width < 2 || lean) return sb;
    const size_t want = core::pq16_team_scratch_bytes(s, an, bn, width, square);
    return want > sb ? want : sb;
}

// The linear PQ16 product of shape s (supported for an x bn) on the first `width` ranks of e.team where it splits.
void linear_run(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, core::pq16_shape s,
                unsigned width, size_t tb, size_t sb) noexcept {
    const team_view v = team_part(e.team, 0, width);
    if (width > 1) team_wake(v);   // parked workers come up while the tables are made
    frame_scope scope(e.stack);
    frame tables(e.stack.take(tb, 128), tb);
    const auto *t = core::pq16_prepare(tables, s);
    SBN4_FRAME_RETIRED(tables);
    void *w = e.stack.take(sb, 64);
    if (width <= 1 || !core::mul_pq16_team(r, a, an, b, bn, *t, w, sb, v)) core::mul_pq16(r, a, an, b, bn, *t, w, sb);
}

// What run_route takes (an >= bn).
mul_need routed_need(size_t an, size_t bn, bool square, const mul_route &rt, const mul_rule &rule) noexcept {
    switch (rt.tier) {
    case mul_tier::pq16:
        return {take_bytes(core::pq16_table_bytes(rt.shape), 128) +
                    take_bytes(linear_scratch(rt.shape, an, bn, square, rt.width, rule.lean)),
                rt.width, rt.width > 1 ? mul_worker_stack_bytes : 0};
    case mul_tier::pq16_fold:
        return folded_need(an, bn, square, rt.shape, rule);
    case mul_tier::ntt48:
        if (ntt48_plan p; ntt48_inner(an, bn, square, rule, p)) return {ntt48_frame(p), 1};
        return {};
    case mul_tier::blocked:
        return blocked_need(bn, rt.blk);
    default:
        return {};
    }
}

// The route run (an >= bn, a square when square).
void run_route(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square,
               const mul_route &rt, const mul_rule &rule) noexcept {
    switch (rt.tier) {
    case mul_tier::basecase:
        if (square) core::sqr_basecase(r, a, an);
        else core::mul_basecase(r, a, an, b, bn);
        return;
    case mul_tier::u52:
        core::mul_u52(r, a, an, b, bn);
        return;
    case mul_tier::pq16:
        linear_run(e, r, a, an, b, bn, rt.shape, rt.width, core::pq16_table_bytes(rt.shape),
                   linear_scratch(rt.shape, an, bn, square, rt.width, rule.lean));
        return;
    case mul_tier::pq16_fold:
        if (rt.width > 1) team_wake(team_part(e.team, 0, rt.width));
        mul_folded(e, r, a, an, b, bn, rt.shape, rule);
        return;
    case mul_tier::ntt48:
        ntt48_run(e, ntt48_inner_run(an, bn, square, rule), r, a, b);
        return;
    case mul_tier::blocked:
        blocked_run(e, r, a, an, b, bn, rt.blk, *rule.tu);
        return;
    }
}

}  // namespace

size_t mul_worker_stack_max() noexcept {
    return std::max<size_t>({mul_worker_stack_bytes, size_t(160) << 10, mullo_rows_stack_bytes(mullo_rows_max)});
}

status mul_query(size_t an, size_t bn, bool square, const mul_limits &limits, mul_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(mul, an, bn, square, limits.memory_bytes, limits.threads, &tu);
    SBN4_REQUIRE(an >= 1 && bn >= 1 && (!square || an == bn), "mul_query operands");
    p = mul_plan{};
    p.an = an;
    p.bn = bn;
    p.square = square;
    if (an < bn) std::swap(an, bn);
    const unsigned cap = limits.threads >= 8 ? 8 : limits.threads < 1 ? 1 : limits.threads;
    // The budget ladder (contract 05): the team's scratch, the serial scratch on the team, the caller alone.
    const struct {
        unsigned threads;
        bool lean;
    } steps[3] = {{cap, false}, {cap, true}, {1, false}};
    uint64_t smallest = UINT64_MAX;
    for (unsigned i = 0; i < (cap > 1 ? 3u : 1u); ++i) {
        const mul_rule rule{&tu, steps[i].threads, steps[i].lean};
        const mul_route rt = i == 0 ? route_first(an, bn, square, rule, limits.threads) : route_rule(an, bn, square, rule);
        if (rt.tier == mul_tier::ntt48) {   // the tier's own ladder; a Bailey plan takes up to ntt48_max_width ranks
            const unsigned threads = limits.threads > ntt48_max_width ? ntt48_max_width : limits.threads < 1 ? 1 : limits.threads;
            const status s = ntt48_quote(an, bn, square, limits.memory_bytes, p.ntt, threads);
            if (!s.ok()) return s;
            p.tier = uint8_t(mul_tier::ntt48);
            p.frame_bytes = ntt48_frame(p.ntt);
            p.width = p.threads = p.ntt.width > 1 ? p.ntt.width : 1;
            p.worker_stack_bytes = p.ntt.width > 1 ? p.ntt.stack_bytes : 0;   // the workers run the passes execute runs
            return ok_status();
        }
        const mul_need n = routed_need(an, bn, square, rt, rule);
        if (limits.memory_bytes && n.frame > limits.memory_bytes) {
            smallest = n.frame < smallest ? n.frame : smallest;
            continue;
        }
        p.tier = uint8_t(rt.tier);
        p.frame_bytes = n.frame;
        p.width = uint8_t(n.width);
        p.threads = uint8_t(rule.threads);
        p.lean = rule.lean;
        p.worker_stack_bytes = n.width > 1 ? n.stack : 0;
        if (rt.tier == mul_tier::pq16 || rt.tier == mul_tier::pq16_fold) {
            const core::pq16_shape &s = rt.shape;
            p.nfull = s.nfull;
            p.branch = s.branch;
            p.radix = uint8_t(s.radix);
            p.centered = s.centered;
            p.recipe = uint8_t(s.recipe);
            p.bits = uint8_t(s.bits);
            p.balanced = s.balanced;
            p.table_bytes = core::pq16_table_bytes(s);
            if (rt.tier == mul_tier::pq16) p.scratch_bytes = linear_scratch(s, an, bn, square, rt.width, rule.lean);
            else {
                const size_t sb = core::pq16_cyclic_scratch_bytes(s, square),
                             team = core::pq16_cyclic_team_scratch_bytes(s, rt.width, square);
                p.scratch_bytes = rt.width > 1 && !rule.lean && team > sb ? team : sb;
            }
        }
        if (rt.tier == mul_tier::blocked) {
            p.chunk = rt.blk.c;
            p.kernel = uint8_t(rt.blk.kernel);
            p.wide = uint8_t(i == 0 && limits.threads > 8 && rule.threads > 1 ? std::min(limits.threads, 16u) : 0);
            if (rt.blk.kernel == unbal_kernel::ntt48) p.ntt = rt.blk.ntt;
            if (rt.blk.kernel == unbal_kernel::pq16) {
                const spectrum_plan &sp = rt.blk.sp;
                p.nfull = sp.nfull;
                p.branch = sp.branch;
                p.radix = sp.radix;
                p.recipe = sp.recipe;
                p.bits = sp.bits;
                p.balanced = sp.balanced;
                p.table_bytes = sp.table_bytes;
                p.scratch_bytes = std::max(sp.apply_bytes, sp.forward_bytes);
            }
        }
        return ok_status();
    }
    status s;
    s.c = code::insufficient;
    s.about = subject::memory_bytes;
    s.needed = smallest;
    s.limit = limits.memory_bytes;
    return s;
}

void mul_execute(const mul_plan &p, const exec &e, limb *r, const limb *a, const limb *b, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    SBN4_REQUIRE(p.width <= 1 || (e.team.t && e.team.width >= p.width), "the exec's team holds the plan's width");
    SBN4_REQUIRE(!p.square || a == b, "a square's operands are one");
    SBN4_REQUIRE(disjoint_limbs(r, p.an + p.bn, a, p.an) && disjoint_limbs(r, p.an + p.bn, b, p.bn),
                 "mul_execute: r overlaps neither operand");
    SBN4_REQUIRE(e.stack.room(1) >= p.frame_bytes, "the frame holds the plan's quote");
    size_t an = p.an, bn = p.bn;
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    const mul_rule rule{&tu, p.threads, p.lean != 0};
    switch (mul_tier(p.tier)) {
    case mul_tier::pq16:
        linear_run(e, r, a, an, b, bn, plan_shape(p), p.width, p.table_bytes, p.scratch_bytes);
        return;
    case mul_tier::pq16_fold:
        if (p.width > 1) team_wake(team_part(e.team, 0, p.width));
        mul_folded(e, r, a, an, b, bn, plan_shape(p), rule);
        return;
    case mul_tier::ntt48:
        ntt48_run(e, p.ntt, r, a, b);
        return;
    case mul_tier::blocked: {   // its route again (pure: the query's decision)
        const mul_route rt = route_rule(an, bn, false, rule, p.wide);
        SBN4_CHECKED_INVARIANT(rt.tier == mul_tier::blocked && rt.blk.c == p.chunk, "a blocked plan's route at execution");
        blocked_run(e, r, a, an, b, bn, rt.blk, tu);
        return;
    }
    default:
        run_route(e, r, a, an, b, bn, p.square, mul_route{mul_tier(p.tier), {}, 1, {}}, rule);
        return;
    }
}

bool mul_blocked_ntt48_on(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, size_t q,
                          const tuning &tu) noexcept {
    blocked_route br{};
    if (q < 2 || q > (size_t(1) << 24) || an < q ||
        !blocked_setup(an, bn, unbal_entry{blocked_ntt_shape | uint32_t(q) << 8, uint8_t(unbal_kernel::ntt48), 0, 0, 0}, tu, 1, br))
        return false;
    br.width = 1;
    blocked_run(e, r, a, an, b, bn, br, tu);
    return true;
}

bool mul_blocked_team_on(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, unsigned i, size_t q,
                         unsigned width, const tuning &tu) noexcept {
    blocked_route br{};
    const unbal_entry u{uint32_t(i) | uint32_t(q) << 8, uint8_t(unbal_kernel::pq16), 0, 0, 0};
    if (q < 2 || q > (size_t(1) << 24) || an < q || width < 2 || e.team.width < width || !blocked_setup(an, bn, u, tu, width, br))
        return false;
    br.width = unsigned(std::min<size_t>(width, q));
    blocked_run(e, r, a, an, b, bn, br, tu);
    return true;
}

bool mul_blocked_on(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, core::pq16_shape s,
                    size_t q, const tuning &tu) noexcept {
    blocked_route br;
    if (!blocked_on(an, bn, s, q, tu, br)) return false;
    blocked_run(e, r, a, an, b, bn, br, tu);
    return true;
}

status mul_fresh(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square,
                 const tuning &tu) noexcept {
    SBN4_REQUIRE(an >= 1 && bn >= 1 && (!square || (a == b && an == bn)), "mul_fresh operands");
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    const uint64_t room = e.stack.room(1);
    const unsigned threads = e.team.t ? e.team.width : 1;
    // mul_query's first step, run where it fits: the same route and quote, no plan value.
    const mul_rule rule{&tu, threads >= 8 ? 8 : threads, false};
    const mul_route rt = route_first(an, bn, square, rule, threads);
    switch (rt.tier) {
    case mul_tier::basecase:
    case mul_tier::u52:
        run_route(e, r, a, an, b, bn, square, rt, rule);
        return ok_status();
    case mul_tier::pq16: {
        const size_t tb = core::pq16_table_bytes(rt.shape), sb = linear_scratch(rt.shape, an, bn, square, rt.width, false);
        if (take_bytes(tb, 128) + take_bytes(sb) > room) break;
        linear_run(e, r, a, an, b, bn, rt.shape, rt.width, tb, sb);
        return ok_status();
    }
    case mul_tier::pq16_fold:
        if (folded_need(an, bn, square, rt.shape, rule).frame > room) break;
        if (rt.width > 1) team_wake(team_part(e.team, 0, rt.width));
        mul_folded(e, r, a, an, b, bn, rt.shape, rule);
        return ok_status();
    case mul_tier::blocked:
        if (blocked_need(bn, rt.blk).frame > room) break;
        blocked_run(e, r, a, an, b, bn, rt.blk, tu);
        return ok_status();
    case mul_tier::ntt48:
        break;
    }
    // The L tier (its own query and ladder) and the ladder's later steps.
    mul_plan p;
    const status s = mul_query(an, bn, square, mul_limits{room ? room : 1, threads}, p, tu);
    if (!s.ok()) return s;
    mul_execute(p, e, r, a, b, tu);
    return ok_status();
}

status mul_ntt48_fold(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square,
                      unsigned np) noexcept {
    ntt48_plan p;
    const status s = ntt48_query_fold(an, bn, square, np, p);
    if (!s.ok()) return s;
    ntt48_fold_run(e, p, r, a, b);
    return ok_status();
}

status mul_ntt48(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square) noexcept {
    ntt48_plan p;
    const uint64_t room = e.stack.room(1);
    const unsigned threads = e.team.t ? std::min(e.team.width, ntt48_max_width) : 1;
    const status s = ntt48_quote(an, bn, square, room ? room : 1, p, threads);
    if (!s.ok()) return s;
    ntt48_run(e, p, r, a, b);
    return ok_status();
}

static_assert(gen::route_mul_basecase_max >= 8 && gen::route_sqr_basecase_max >= 8,
              "sbn4::mul's inline path sends shapes up to 8 x 8 to the basecase");
static_assert(gen::route_sqr_basecase_max <= 12, "the fixed square kernels end at 12 limbs (core::sqr_basecase)");

void mul_s(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    const bool square = a == b && an == bn;
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    mul_tier t = mul_tier::u52;
    route_mul_s(an, bn, square, t);   // the basecase where it takes it, else u52 (every mul_inline_s shape)
    if (t == mul_tier::u52) return core::mul_u52(r, a, an, b, bn);
    if (square) return core::sqr_basecase(r, a, an);
    return core::mul_basecase(r, a, an, b, bn);
}

void sqr_s(limb *r, const limb *a, size_t n) noexcept {
    if (n <= gen::route_sqr_basecase_max) return core::sqr_basecase(r, a, n);
    return core::mul_u52(r, a, n, a, n);
}

// The L tier inside a composite (mul_by_rule) on a team: the NTT48 plan on the rule's ranks (up to ntt48_max_width), as
// mul_query's first step plans it, the PQ16 routes' handover included (route_first); else (one rank) the route's own.
// Without it a composite's NTT48 products ran on the caller alone (2026-10-30, bench/runs/2026-10-30_divmt: the blocks'
// residue, 87K x 183K limbs, 2.77 ms on 8 ranks as on one, the plain product 0.46 ms).
bool team_ntt48(size_t an, size_t bn, bool square, const mul_rule &rule, const mul_route &rt, ntt48_plan &p) noexcept {
    if (rule.threads < 2) return false;
    const bool pq = rt.tier == mul_tier::pq16 || rt.tier == mul_tier::pq16_fold;
    if (rt.tier != mul_tier::ntt48 && !(pq && uint64_t(an) + bn >= ntt48_team_handover(rule.threads, square))) return false;
    const unsigned threads = rule.threads > ntt48_max_width ? ntt48_max_width : rule.threads;
    return ntt48_quote(an, bn, square, 0, p, threads, rule.loaded, rule.ntt_lean).ok();
}

mul_need mul_need_of(size_t an, size_t bn, bool square, const mul_rule &rule) noexcept {
    SBN4_EXECUTION_SCOPE();   // (a product by rule: what its route plans inside is the product's)
    if (an < bn) std::swap(an, bn);
    if ((an <= 8 && bn <= 8) || mul_inline_s(an, bn, rule.tu == &default_tuning() && rule.threads <= 1)) return {};   // mul_s
    const mul_route rt = route_rule(an, bn, square, rule);
    if (ntt48_plan np; team_ntt48(an, bn, square, rule, rt, np))
        return {ntt48_frame(np), np.width > 1 ? unsigned(np.width) : 1u, np.width > 1 ? np.stack_bytes : 0};
    return routed_need(an, bn, square, rt, rule);
}

mul_tier mul_rule_route(size_t an, size_t bn, const mul_rule &rule, core::pq16_shape &shape, ntt48_plan &ntt) noexcept {
    SBN4_EXECUTION_SCOPE();   // (a product by rule: what its route plans inside is the product's)
    SBN4_REQUIRE(an >= bn && bn > 8, "mul_rule_route: past the inline shapes");
    const mul_route rt = route_rule(an, bn, false, rule);
    shape = rt.shape, ntt = ntt48_plan{};
    if (team_ntt48(an, bn, false, rule, rt, ntt)) return mul_tier::ntt48;   // a team's L tier (its handover included)
    if (rt.tier == mul_tier::ntt48) (void)ntt48_inner(an, bn, false, rule, ntt);
    return rt.tier;
}

void mul_by_rule(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square,
                 const mul_rule &rule) noexcept {
    SBN4_EXECUTION_SCOPE();   // (a product by rule: what its route plans inside is the product's)
    SBN4_REQUIRE(!square || (a == b && an == bn), "a square's operands are one");
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    if (an <= 8 && bn <= 8) {   // sbn4::mul's inline path
        if (square) core::sqr_fixed[an - 1](r, a);
        else core::mul_small[core::small_index(an, bn)](r, a, b, bn);
        return;
    }
    if (mul_inline_s(an, bn, rule.tu == &default_tuning() && rule.threads <= 1)) return mul_s(r, a, an, b, bn);
    const mul_route rt = route_rule(an, bn, square, rule);
    if (ntt48_plan np; team_ntt48(an, bn, square, rule, rt, np)) return ntt48_run(e, np, r, a, b);
    run_route(e, r, a, an, b, bn, square, rt, rule);
}

mul_info mul_describe(const mul_plan &p) noexcept {
    mul_info d{};
    d.width = p.width > 1 ? p.width : 1;
    switch (mul_tier(p.tier)) {
    case mul_tier::basecase:
        d.algorithm = mul_algorithm::basecase;
        break;
    case mul_tier::u52:
        d.algorithm = mul_algorithm::u52;
        break;
    case mul_tier::pq16:
    case mul_tier::pq16_fold:
        d.algorithm = mul_tier(p.tier) == mul_tier::pq16 ? mul_algorithm::pq16 : mul_algorithm::pq16_fold;
        d.radix = p.radix;
        d.codec = uint8_t(p.recipe + (p.balanced ? 8 : 0));
        d.bits = p.bits;
        d.transform = p.nfull;
        if (mul_tier(p.tier) == mul_tier::pq16_fold) d.ring = core::pq16_ring_limbs(plan_shape(p));
        break;
    case mul_tier::ntt48:
        d.algorithm = p.ntt.ring ? mul_algorithm::ntt48_fold : p.ntt.flat ? mul_algorithm::ntt48_flat : mul_algorithm::ntt48_bailey;
        d.np = p.ntt.np;
        d.bits = p.ntt.trunk_bits;
        d.columns = p.ntt.flat ? 1 : uint32_t(1) << p.ntt.column_log;
        d.transform = 8 * d.columns << p.ntt.row_log;
        d.ring = p.ntt.ring ? ntt48_ring_limbs(p.ntt) : 0;
        break;
    case mul_tier::blocked:
        d.chunk = p.chunk;
        if (unbal_kernel(p.kernel) == unbal_kernel::ntt48) {
            d.algorithm = mul_algorithm::blocked_ntt48;
            d.np = p.ntt.np;
            d.bits = p.ntt.trunk_bits;
            d.columns = 1;
            d.transform = 8u << p.ntt.row_log;
        } else if (unbal_kernel(p.kernel) == unbal_kernel::pq16) {
            d.algorithm = mul_algorithm::blocked_pq16;
            d.radix = p.radix;
            d.codec = uint8_t(p.recipe + (p.balanced ? 8 : 0));
            d.bits = p.bits;
            d.transform = p.nfull;
            d.ring = core::pq16_ring_limbs(plan_shape(p));
        } else {
            d.algorithm = mul_algorithm::blocked_u52;
        }
        break;
    }
    return d;
}

const char *mul_algorithm_name(mul_algorithm a) noexcept {
    switch (a) {
    case mul_algorithm::basecase: return "basecase";
    case mul_algorithm::u52: return "u52";
    case mul_algorithm::pq16: return "PQ16";
    case mul_algorithm::pq16_fold: return "PQ16 fold";
    case mul_algorithm::ntt48_flat: return "NTT48 Flat";
    case mul_algorithm::ntt48_bailey: return "NTT48 Bailey";
    case mul_algorithm::ntt48_fold: return "NTT48 fold";
    case mul_algorithm::blocked_u52: return "blocked u52";
    case mul_algorithm::blocked_pq16: return "blocked PQ16";
    case mul_algorithm::blocked_ntt48: return "blocked NTT48";
    }
    return "?";
}

// (docs/design/bsplit.md 3.2; moved from the series engine 2026-11-08, values unchanged)
static double cost_line_at(const key_table<uint32_t, cost_line> &t, uint64_t T) noexcept {
    const cost_line &l = query(t, T);
    return double(l.base) + double(l.per_limb) * double(T);
}
// a measured factor's row at total T (log-linear between the grid's points, its ends past them)
static double factor_at(const float *row, uint64_t T) noexcept {
    const double q = 4 * std::log2(double(T)) - gen::team_load_q0;
    if (q <= 0) return row[0];
    if (q >= gen::team_load_points - 1) return row[gen::team_load_points - 1];
    const unsigned i = unsigned(q);
    const double f = q - i;
    return row[i] * (1 - f) + row[i + 1] * f;
}
double team_load_factor(uint64_t total, unsigned width, unsigned busy) noexcept {
    if (busy <= width) return 1;
    const unsigned b = busy <= 4 ? 0 : busy <= 8 ? 1 : 2, c = width >= 8 ? 3 : width >= 4 ? 2 : width >= 2 ? 1 : 0;
    return factor_at(gen::team_load_factor[b][c], total);
}
double mul_cost_ns(const tuning &tu, uint64_t an, uint64_t bn, unsigned threads, unsigned busy) noexcept {
    if (!an || !bn) return 0;
    if (an < bn) std::swap(an, bn);
    if (an > 3 * bn) return double((an + 3 * bn - 1) / (3 * bn)) * mul_cost_ns(tu, 3 * bn, bn, threads, busy);
    const uint64_t T = an + bn;
    const unsigned w = team_width_for(T, threads);
    const auto *tab = &tu.bcost.total;
    const bool wide = threads > 8 && T >= ntt48_team_handover(threads, false);
    double f = busy > threads ? team_load_factor(T, w, busy) : 1.0;
    if (wide && tu.bcost_w[unbal_width_index(16)].total.count) tab = &tu.bcost_w[unbal_width_index(16)].total;
    else if (w > 1 && tu.bcost_w[unbal_width_index(w)].total.count) {
        tab = &tu.bcost_w[unbal_width_index(w)].total;
        if (wide) f *= factor_at(gen::team_wide_factor, T);   // (no width-16 class in the blob: 8 ranks' times the wide factor)
    }
    if (!tab->count) return f * 0.4 * double(T) * std::log2(double(T));
    constexpr uint64_t lo = 3 * tune_bcost_bn_lo;
    if (T < lo) return f * std::max(cost_line_at(*tab, lo), 1.0) * double(T) * double(T) / double(lo * lo);
    const uint64_t hi = tab->count >= 2 ? tab->key[tab->count - 2] : lo;   // the last finite key
    if (T > hi && hi > lo)
        return f * cost_line_at(*tab, hi) * double(T) / double(hi) * std::log2(double(T)) / std::log2(double(hi));
    return f * std::max(cost_line_at(*tab, T), 1.0);
}

}  // namespace sbn4::plan
