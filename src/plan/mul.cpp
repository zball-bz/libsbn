// SPDX-License-Identifier: LGPL-3.0-or-later
// The integer product above the S tier (plan/mul.hpp): routes, quotes and runs. One translation unit in parts, included
// in this order at their places: plan/mul_route.inc (the route by the measured tables, route_mul), plan/mul_ntt48.inc
// (the L tier), plan/mul_blocked.inc (the blocked products); here the route types, the rule's route, the linear PQ16
// run and the entries (query, execute, fresh, by rule, need, describe, the cost model).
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
#include "common/algo.hpp"
#include <cmath>
#include <cstring>
#include <utility>

namespace sbn4::plan {

using core::limb;

namespace {

#include "plan/mul_route.inc"   // the route by the measured tables; it ends outside this namespace (route_mul)

namespace {

#include "plan/mul_ntt48.inc"   // the L tier (NTT48)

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

#include "plan/mul_blocked.inc"   // the blocked products

[[maybe_unused]] bool fold_in_range(core::pq16_shape s, uint64_t total) noexcept {
    uint64_t lo = 0, hi = 0;
    return core::pq16_fold_range(s, lo, hi) && total >= lo && total <= hi;
}

// wide: the call's threads when more than 8 (route_first): its unbalanced route is the width-16 class's, on up to 16
// ranks (the products by their total keep the rule's width).
mul_route route_rule(size_t an, size_t bn, bool square, const mul_rule &rule, unsigned wide = 0) noexcept {
    mul_route out{mul_tier::basecase, {}, 1, {}};
    unsigned w = team_width_for(uint64_t(an) + bn, rule.threads);
    unsigned uw = wide > 8 && w > 1 ? sbn4::algo::min(wide, 16u) : w;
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
        out.blk.width = out.blk.pw > 1 || out.blk.caller_only ? 1 : unsigned(sbn4::algo::min<size_t>(uw, out.blk.q));
        out.width = sbn4::algo::max(out.blk.width, out.blk.pw);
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
    return sbn4::algo::max<size_t>({mul_worker_stack_bytes, size_t(160) << 10, mullo_rows_stack_bytes(mullo_rows_max)});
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
            p.wide = uint8_t(i == 0 && limits.threads > 8 && rule.threads > 1 ? sbn4::algo::min(limits.threads, 16u) : 0);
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
                p.scratch_bytes = sbn4::algo::max(sp.apply_bytes, sp.forward_bytes);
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
    br.width = unsigned(sbn4::algo::min<size_t>(width, q));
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
    const unsigned threads = e.team.t ? sbn4::algo::min(e.team.width, ntt48_max_width) : 1;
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

bool mul_route_pq16(size_t an, size_t bn, unsigned threads, const tuning &tu, core::pq16_shape &shape,
                    unsigned &width) noexcept {
    SBN4_REQUIRE(an >= 1 && bn >= 1, "mul_route_pq16 operands");
    if (an < bn) std::swap(an, bn);
    const unsigned cap = threads >= 8 ? 8 : threads < 1 ? 1 : threads;
    const mul_rule rule{&tu, cap, false};
    const mul_route rt = route_first(an, bn, false, rule, threads);
    if (rt.tier != mul_tier::pq16 && rt.tier != mul_tier::pq16_fold) return false;
    shape = rt.shape;
    if (cap <= 1 || rt.tier == mul_tier::pq16) {
        width = rt.width;
        return true;
    }
    const unsigned w = team_width_for(uint64_t(an) + bn, cap);
    const size_t c = core::pq16_ring_limbs(rt.shape), t = an + bn, k = t > c ? t - c : 0;
    if (w == cap && (core::pq16_team_splits(rt.shape, w) || k >= fold_team_low)) {
        width = cap;
        return true;
    }
    width = folded_need(an, bn, false, rt.shape, rule).width;
    return true;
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
static double cost_at_width(const tuning &tu, uint64_t T, unsigned w) noexcept {
    const auto *tab = &tu.bcost.total;
    double f = 1.0;
    if (w >= 16 && tu.bcost_w[unbal_width_index(16)].total.count) tab = &tu.bcost_w[unbal_width_index(16)].total;
    else if (w > 1 && tu.bcost_w[unbal_width_index(w >= 8 ? 8 : w)].total.count) {
        tab = &tu.bcost_w[unbal_width_index(w >= 8 ? 8 : w)].total;
        if (w >= 16) f = factor_at(gen::team_wide_factor, T);   // (no width-16 class in the blob: 8 ranks' times the wide factor)
    }
    if (!tab->count) return f * 0.4 * double(T) * std::log2(double(T));
    constexpr uint64_t lo = 3 * tune_bcost_bn_lo;
    if (T < lo) return f * sbn4::algo::max(cost_line_at(*tab, lo), 1.0) * double(T) * double(T) / double(lo * lo);
    const uint64_t hi = tab->count >= 2 ? tab->key[tab->count - 2] : lo;   // the last finite key
    if (T > hi && hi > lo)
        return f * cost_line_at(*tab, hi) * double(T) / double(hi) * std::log2(double(T)) / std::log2(double(hi));
    return f * sbn4::algo::max(cost_line_at(*tab, T), 1.0);
}
double mul_cost_ns(const tuning &tu, uint64_t an, uint64_t bn, unsigned threads, unsigned busy) noexcept {
    if (!an || !bn) return 0;
    if (an < bn) std::swap(an, bn);
    if (an > 3 * bn) return double((an + 3 * bn - 1) / (3 * bn)) * mul_cost_ns(tu, 3 * bn, bn, threads, busy);
    const uint64_t T = an + bn;
    const unsigned w = team_width_for(T, threads);
    const bool ntt_team = threads >= 2 && T >= ntt48_team_handover(threads, false);
    const double f = busy > threads ? team_load_factor(T, w, busy) : 1.0;
    if (ntt_team && threads > 8) {
        if (threads >= 16) return f * cost_at_width(tu, T, 16);
        if (T < 1048576) return f * cost_at_width(tu, T, 8);
        const double t_lo = cost_at_width(tu, T, 8), t_hi = cost_at_width(tu, T, 16);
        const double a = double(threads - 8) / 8.0;
        return f / ((1.0 - a) / t_lo + a / t_hi);
    }
    if (ntt_team && threads > w && threads < 8) {
        const unsigned w_hi = w * 2;
        const double t_lo = cost_at_width(tu, T, w), t_hi = cost_at_width(tu, T, w_hi);
        const double a = double(threads - w) / double(w_hi - w);
        return f / ((1.0 - a) / t_lo + a / t_hi);
    }
    return f * cost_at_width(tu, T, w);
}

}  // namespace sbn4::plan
