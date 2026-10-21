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

status mul_ntt48(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                 bool square) noexcept {
    frame_scope scope(stack);
    ntt48_limits limits;
    // The frame's room less the worst alignment padding of the two takes (2 MiB + 64). Never 0,
    // which would mean "no limit": a frame without that much room gets a 1-byte limit.
    const size_t room = stack.room(64), slack = (size_t(2) << 20) + 64;
    limits.memory_bytes = room > slack ? room - slack : 1;
    ntt48_plan p;
    const status s = ntt48_query(an, bn, square, limits, p);
    if (!s.ok()) return s;
    frame tables(stack.take(p.table_bytes, 64), p.table_bytes);
    const void *h = ntt48_prepare(p, tables);
    void *work = stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
    core::limb *out = r;
    if (uintptr_t(r) & 63) out = stack.take<core::limb>(an + bn);   // the L tier writes 64-byte aligned
    ntt48_execute(p, h, out, a, square ? nullptr : b, work);
    if (out != r) std::memcpy(r, out, (an + bn) * sizeof(core::limb));
    return ok_status();
}

static_assert(gen::route_mul_basecase_max >= 8 && gen::route_sqr_basecase_max >= 8,
              "plan::mul's inline path sends shapes up to 8 x 8 to the basecase");
static_assert(gen::route_sqr_basecase_max <= 12, "the fixed square kernels end at 12 limbs (core::sqr_basecase)");

void mul_s(core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept {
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

namespace {

// The linear PQ16 product of shape s (supported for an x bn), on the team where it has one.
void mul_pq16_linear(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                     core::pq16_shape s, team_use tm) noexcept {
    if (tm.width > 1) team_wake(tm.t, tm.width);   // parked workers come up while the tables are made
    frame_scope scope(stack);
    const size_t tb = core::pq16_table_bytes(s);
    frame tables(stack.take(tb, 128), tb);
    const auto *t = core::pq16_prepare(tables, s);
    size_t sb = core::pq16_scratch_bytes(s, an, bn);
    if (tm.width > 1) {   // the team's quote where the frame has it (with less a split still runs, emitting serially)
        const size_t want = core::pq16_team_scratch_bytes(s, an, bn, tm.width);
        if (want > sb && stack.room(64) >= want) sb = want;
    }
    void *w = stack.take(sb, 64);
    if (tm.width <= 1 || !core::mul_pq16_team(r, a, an, b, bn, *t, w, sb, tm.t, tm.width))
        core::mul_pq16(r, a, an, b, bn, *t, w, sb);
}

// A team route whose W1 shape has no split takes the cheapest wide-codec CT shape that holds the product and splits
// (core::pq16_team_shape). Codex M1 (bench/runs/2026-10-22_mt/codex/M1/RESULTS.md) measured 16-bit balanced CT
// substitutes ahead of the W1 route at width 4 and 8 everywhere from 2048 limbs; at width 2 (1.6-1.75x on a split)
// behind it next to the powers of two, where those cost ~2x the W1 shape: width 2 takes a substitute of a linear
// route only within 1.3x of the W1 shape's modelled cost (with the cheaper picks of pq16_team_shape, W2 2048 / 4096 /
// 8192 / 13777 / 22188 limbs: 1.25 / 1.30 / 1.48 / 1.48 / 1.56x against 1.00 without; claude/plan/results.txt). The
// pick costs 0.1-0.3 us a call (an offline table, P3, would make it O(1)).
bool team_substitute(size_t an, size_t bn, core::pq16_shape s, bool linear, team_use tm, core::pq16_shape &u) noexcept {
    if (tm.width < 2 || (tm.width < 4 && !linear) || core::pq16_team_splits(s, tm.width)) return false;
    u = core::pq16_team_shape(an, bn, tm.width);
    if (!u.nfull) return false;
    return tm.width >= 4 || core::pq16::native_cost_of(u, an, bn) <= 1.3 * core::pq16::native_cost_of(s, an, bn);
}

// Below this total (an + bn limbs) a product stays on the caller even with a team: a fold's short mullo (k ~ 460-530
// limbs: its products of ~1000) cost 4-8 % on the team at width 8 (Codex M2, codex/M2/README.md: one more region per
// call); 1536 removes that (2543 limbs: 16.0 -> 13.4 us), 3072 loses where the mullo's products are 1250 x 1250
// (9329 limbs: 34.7 -> 37.6 us; claude/plan/results.txt).
constexpr size_t team_min_total = 1536;

}  // namespace

status mul_routed(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                  const tuning &tu, team_use tm) noexcept {
    if (an + bn < team_min_total) tm = {};
    const bool square = a == b && an == bn;
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    core::pq16_shape s{}, u{};
    switch (route_mul(an, bn, square, tu, &s)) {
    case mul_tier::basecase:
        if (square) core::sqr_basecase(r, a, an);
        else core::mul_basecase(r, a, an, b, bn);
        return ok_status();
    case mul_tier::u52:
        core::mul_u52(r, a, an, b, bn);
        return ok_status();
    case mul_tier::pq16: {
        if (!core::pq16_supported(s, an, bn)) return mul_ntt48(stack, r, a, an, b, bn, square);
        mul_pq16_linear(stack, r, a, an, b, bn, team_substitute(an, bn, s, true, tm, u) ? u : s, tm);
        return ok_status();
    }
    case mul_tier::pq16_fold: {
        uint64_t lo = 0, hi = 0;
        if (!core::pq16_fold_range(s, lo, hi) || an + bn < lo || an + bn > hi) return mul_ntt48(stack, r, a, an, b, bn, square);
        if (team_substitute(an, bn, s, false, tm, u)) {
            mul_pq16_linear(stack, r, a, an, b, bn, u, tm);
            return ok_status();
        }
        if (tm.width > 1) team_wake(tm.t, tm.width);
        return mul_folded(stack, r, a, an, b, bn, s, tu, tm);
    }
    case mul_tier::ntt48:
        return mul_ntt48(stack, r, a, an, b, bn, square);
    }
    return ok_status();
}

}  // namespace sbn4::plan
