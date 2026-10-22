// SPDX-License-Identifier: LGPL-3.0-or-later
#include "plan/mul.hpp"
#include "core/pq16.hpp"
#include "core/u52.hpp"
#include "gen/route_mul.hpp"
#include "plan/fold.hpp"
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include <cstring>
#include <utility>

namespace sbn4::plan {

using core::limb;

namespace {

// The small dispatch for a shape the S tier did not take: u52 within its range, else the
// basecase rows (a short side under the tuned bound, or below the tables' first total).
constexpr mul_tier small_tier(size_t an) noexcept { return an <= core::u52_max_limbs ? mul_tier::u52 : mul_tier::basecase; }

}  // namespace

mul_tier route_mul(size_t an, size_t bn, bool square, const tuning &tu, core::pq16_shape *shape) noexcept {
    if (an < bn) std::swap(an, bn);
    mul_tier t;
    if (route_mul_s(an, bn, square, t)) return t;
    const tune_route &r = square ? tu.sqr : tu.mul;
    const uint64_t total = uint64_t(an) + bn;
    if (total < r.first_total || bn <= tune_short(r, an)) return small_tier(an);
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

namespace {

// ---- The L tier (NTT48, no team yet): its quote with this entry's takes ----

// The worst padding of the work take (ntt48_plan::work_alignment: 64, 4096 or 2 MiB).
constexpr uint64_t ntt48_work_pad = (uint64_t(2) << 20) - 1;

// The frame bytes ntt48_run takes for a plan: tables, work, and the copy of an output that is not 64-byte aligned
// (the L tier writes aligned; a query does not see r, so the quote holds it).
uint64_t ntt48_frame(const ntt48_plan &p) noexcept {
    return take_bytes(p.table_bytes) + take_bytes(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment) +
           take_bytes((p.an + p.bn) * sizeof(limb));
}

// The L tier's query within a frame budget (0: none): its own ladder gets the budget less the paddings and the copy.
status ntt48_quote(size_t an, size_t bn, bool square, uint64_t budget, ntt48_plan &p) noexcept {
    const uint64_t extra = 63 + ntt48_work_pad + take_bytes((uint64_t(an) + bn) * sizeof(limb));
    ntt48_limits limits;
    limits.memory_bytes = !budget ? 0 : budget > extra ? budget - extra : 1;
    status s = ntt48_query(an, bn, square, limits, p);
    if (s.c == code::insufficient) {
        s.needed += extra;
        s.limit = budget;
    }
    return s;
}

void ntt48_run(const exec &e, const ntt48_plan &p, limb *r, const limb *a, const limb *b) noexcept {
    frame_scope scope(e.stack);
    frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables);
    void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    const size_t n = p.an + p.bn;
    limb *out = r;
    if (uintptr_t(r) & 63) out = e.stack.take<limb>(n);
    ntt48_execute(p, h, out, a, p.square ? nullptr : b, work);
    if (out != r) std::memcpy(r, out, n * sizeof(limb));
}

// An NTT48 product inside a composite: its query without a budget (the composite's quote holds it), so the same plan
// at the query and at the execution. Its sizes are within the tier's limits: the composite's own are.
ntt48_plan ntt48_inner(size_t an, size_t bn, bool square) noexcept {
    ntt48_plan p;
    const status s = ntt48_quote(an, bn, square, 0, p);
    SBN4_INVARIANT(s.ok(), "an NTT48 product inside a composite within the tier's limits");
    return p;
}

// ---- PQ16 and the width rule ----

// A team route whose W1 shape has no split takes the cheapest wide-codec CT shape that holds the product and splits
// (core::pq16_team_shape). Codex M1 (bench/runs/2026-10-22_mt/codex/M1/RESULTS.md) measured 16-bit balanced CT
// substitutes ahead of the W1 route at width 4 and 8 everywhere from 2048 limbs; at width 2 (1.6-1.75x on a split)
// behind it next to the powers of two, where those cost ~2x the W1 shape: width 2 takes a substitute of a linear
// route only within 1.3x of the W1 shape's modelled cost (with the cheaper picks of pq16_team_shape, W2 2048 / 4096 /
// 8192 / 13777 / 22188 limbs: 1.25 / 1.30 / 1.48 / 1.48 / 1.56x against 1.00 without; claude/plan/results.txt). The
// pick costs 0.1-0.3 us a call (an offline table, P3, would make it O(1)).
bool team_substitute(size_t an, size_t bn, core::pq16_shape s, bool linear, unsigned width,
                     core::pq16_shape &u) noexcept {
    if (width < 2 || (width < 4 && !linear) || core::pq16_team_splits(s, width)) return false;
    u = core::pq16_team_shape(an, bn, width);
    if (!u.nfull) return false;
    return width >= 4 || core::pq16::native_cost_of(u, an, bn) <= 1.3 * core::pq16::native_cost_of(s, an, bn);
}

// A product's route under a rule (an >= bn): the tier, the PQ16 shape it runs and the team width it is given (a
// linear product: where its shape splits; a fold: the rule's width, which its ring, assembly and mullo use where
// they can).
struct mul_route {
    mul_tier tier;
    core::pq16_shape shape;
    unsigned width;
};

mul_route route_rule(size_t an, size_t bn, bool square, const mul_rule &rule) noexcept {
    mul_route out{mul_tier::basecase, {}, 1};
    out.tier = route_mul(an, bn, square, *rule.tu, &out.shape);
    const unsigned w = team_width_for(uint64_t(an) + bn, rule.threads);
    core::pq16_shape u{};
    switch (out.tier) {
    case mul_tier::pq16:
        if (!core::pq16_supported(out.shape, an, bn)) {
            out.tier = mul_tier::ntt48;
            break;
        }
        if (w > 1 && team_substitute(an, bn, out.shape, true, w, u)) out.shape = u;
        if (w > 1 && core::pq16_team_splits(out.shape, w)) out.width = w;
        break;
    case mul_tier::pq16_fold: {
        uint64_t lo = 0, hi = 0;
        if (!core::pq16_fold_range(out.shape, lo, hi) || an + bn < lo || an + bn > hi) {
            out.tier = mul_tier::ntt48;
            break;
        }
        if (w > 1 && team_substitute(an, bn, out.shape, false, w, u)) {
            out.tier = mul_tier::pq16;
            out.shape = u;
        }
        out.width = w;
        break;
    }
    default:
        break;
    }
    return out;
}

// A linear PQ16 product's scratch: its own, or the team's (the rows split's parallel emit) unless lean.
uint64_t linear_scratch(core::pq16_shape s, size_t an, size_t bn, unsigned width, bool lean) noexcept {
    const size_t sb = core::pq16_scratch_bytes(s, an, bn);
    if (width < 2 || lean) return sb;
    const size_t want = core::pq16_team_scratch_bytes(s, an, bn, width);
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
                    take_bytes(linear_scratch(rt.shape, an, bn, rt.width, rule.lean)),
                rt.width};
    case mul_tier::pq16_fold:
        return folded_need(an, bn, square, rt.shape, rule);
    case mul_tier::ntt48:
        return {ntt48_frame(ntt48_inner(an, bn, square)), 1};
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
                   linear_scratch(rt.shape, an, bn, rt.width, rule.lean));
        return;
    case mul_tier::pq16_fold:
        if (rt.width > 1) team_wake(team_part(e.team, 0, rt.width));
        mul_folded(e, r, a, an, b, bn, rt.shape, rule);
        return;
    case mul_tier::ntt48:
        ntt48_run(e, ntt48_inner(an, bn, square), r, a, b);
        return;
    }
}

}  // namespace

status mul_query(size_t an, size_t bn, bool square, const mul_limits &limits, mul_plan &p, const tuning &tu) noexcept {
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
        const mul_route rt = route_rule(an, bn, square, rule);
        if (rt.tier == mul_tier::ntt48) {   // no team; the tier's own ladder
            const status s = ntt48_quote(an, bn, square, limits.memory_bytes, p.ntt);
            if (!s.ok()) return s;
            p.tier = uint8_t(mul_tier::ntt48);
            p.frame_bytes = ntt48_frame(p.ntt);
            p.width = p.threads = 1;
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
        p.worker_stack_bytes = n.width > 1 ? mul_worker_stack_bytes : 0;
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
            if (rt.tier == mul_tier::pq16) p.scratch_bytes = linear_scratch(s, an, bn, rt.width, rule.lean);
            else {
                const size_t sb = core::pq16_cyclic_scratch_bytes(s), team = core::pq16_cyclic_team_scratch_bytes(s, rt.width);
                p.scratch_bytes = rt.width > 1 && !rule.lean && team > sb ? team : sb;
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
    SBN4_REQUIRE(p.width <= 1 || (e.team.t && e.team.width >= p.width), "the exec's team holds the plan's width");
    SBN4_REQUIRE(!p.square || a == b, "a square's operands are one");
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
    default:
        run_route(e, r, a, an, b, bn, p.square, mul_route{mul_tier(p.tier), {}, 1}, rule);
        return;
    }
}

status mul_routed(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const tuning &tu) noexcept {
    mul_plan p;
    const uint64_t room = e.stack.room(1);
    const status s = mul_query(an, bn, a == b && an == bn, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    if (!s.ok()) return s;
    mul_execute(p, e, r, a, b, tu);
    return ok_status();
}

status mul_ntt48(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square) noexcept {
    ntt48_plan p;
    const uint64_t room = e.stack.room(1);
    const status s = ntt48_quote(an, bn, square, room ? room : 1, p);
    if (!s.ok()) return s;
    ntt48_run(e, p, r, a, b);
    return ok_status();
}

static_assert(gen::route_mul_basecase_max >= 8 && gen::route_sqr_basecase_max >= 8,
              "plan::mul's inline path sends shapes up to 8 x 8 to the basecase");
static_assert(gen::route_sqr_basecase_max <= 12, "the fixed square kernels end at 12 limbs (core::sqr_basecase)");

void mul_s(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    const bool square = a == b && an == bn;
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    mul_tier t = mul_tier::u52;
    route_mul_s(an, bn, square, t);   // always true here (both sides within the u52 threshold)
    if (t == mul_tier::u52) return core::mul_u52(r, a, an, b, bn);
    if (square) return core::sqr_basecase(r, a, an);
    return core::mul_basecase(r, a, an, b, bn);
}

mul_need mul_need_of(size_t an, size_t bn, bool square, const mul_rule &rule) noexcept {
    if (an < bn) std::swap(an, bn);
    if ((an <= 8 && bn <= 8) || an <= gen::route_mul_u52_max) return {};   // plan::mul's inline paths and mul_s
    return routed_need(an, bn, square, route_rule(an, bn, square, rule), rule);
}

void mul_by_rule(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, bool square,
                 const mul_rule &rule) noexcept {
    SBN4_REQUIRE(!square || (a == b && an == bn), "a square's operands are one");
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    if (an <= 8 && bn <= 8) {   // plan::mul's inline path
        if (square) core::sqr_fixed[an - 1](r, a);
        else core::mul_small[core::small_index(an, bn)](r, a, b, bn);
        return;
    }
    if (an <= gen::route_mul_u52_max) return mul_s(r, a, an, b, bn);
    run_route(e, r, a, an, b, bn, square, route_rule(an, bn, square, rule), rule);
}

}  // namespace sbn4::plan
