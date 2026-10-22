// SPDX-License-Identifier: LGPL-3.0-or-later
// The multiplication route (contract 05) and the pilot's service entry. The route is a pure O(1)
// function of the shape and a tuning table: the S tier by generated thresholds
// (src/gen/route_mul.hpp, measured on bh), everything above by the measured tables of
// plan/tuning.hpp (an+bn picks u52, a PQ16 shape or NTT48; a short side goes back to the small
// dispatch). The service runs the chosen entry with every temporary taken from a value stack
// frame and released before it returns.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/pq16.hpp"
#include "core/u52.hpp"
#include "core/word.hpp"
#include "gen/route_mul.hpp"
#include "plan/tuning.hpp"
#include <utility>

namespace sbn4 {
class team;
}

namespace sbn4::plan {

// The ranks the products of one operation may use (prototype, branch mt-plan; the plan layer's team contract is the
// owner's to decide, bench/runs/2026-10-22_mt/NIGHT-REPORT.md): ranks 0 .. width-1 of t, rank 0 the caller. Every
// PQ16 product the route reaches (the linear tier, a fold's minus ring, the products inside its mullo) runs on them
// where the shape has a split (core::mul_pq16_team); everything else stays on the caller. {nullptr, 1}: serial.
struct team_use {
    team *t = nullptr;
    unsigned width = 1;
};
#define SBN4_PLAN_MUL_TEAM 1   // the bench driver's v4.service.plan_team.wN (bench/ops/mul.cpp) builds on this
// Below this total (an + bn limbs) a product stays on the caller even with a team: a fold's short mullo (k ~ 460-530
// limbs: its products of ~1000) cost 4-8 % on the team at width 8 (Codex M2, codex/M2/README.md: one more region per
// call); 1536 removes that (2543 limbs: 16.0 -> 13.4 us), 3072 loses where the mullo's products are 1250 x 1250
// (9329 limbs: 34.7 -> 37.6 us; claude/plan/results.txt).
inline constexpr size_t team_min_total = 1536;

enum class mul_tier : uint8_t { basecase = 0, u52 = 1, pq16 = 2, ntt48 = 3, pq16_fold = 4 };

// a*b with an >= 1, bn >= 1; square: b == a, bn == an. For the PQ16 tiers (linear or folded),
// *shape (when given) receives the table's shape.
mul_tier route_mul(size_t an, size_t bn, bool square, const tuning &tu = default_tuning(),
                   core::pq16_shape *shape = nullptr) noexcept;

// The S tier of the route for an >= bn: true with t = basecase or u52 for the shapes whose longer
// side is within the u52 threshold (no frame, no tables), false for every other shape (route_mul
// decides those). route_mul starts with it, so the inline path below cannot disagree.
static_assert(gen::route_mul_u52_max <= core::u52_max_limbs && gen::route_sqr_u52_max <= core::u52_max_limbs);
constexpr bool route_mul_s(size_t an, size_t bn, bool square, mul_tier &t) noexcept {
    if (an <= (square ? gen::route_sqr_basecase_max : gen::route_mul_basecase_max) || bn <= 2) {
        t = mul_tier::basecase;
        return true;
    }
    if (an <= (square ? gen::route_sqr_u52_max : gen::route_mul_u52_max)) {
        t = mul_tier::u52;
        return true;
    }
    return false;
}

// r[0 .. an+bn) = a * b (a square when b == a and bn == an). r must not overlap a or b. All
// scratch, tables and workspace come from `stack` (rewound before return). Fails only in the
// L tier's query: insufficient when the frame has too little room (needed = the smallest quote),
// unsupported beyond a mathematical limit; r is then untouched.
// With a team (tm.width > 1) the frame must also hold the team's scratch (core::pq16_team_scratch_bytes,
// pq16_cyclic_team_scratch_bytes; with less, the serial quote, the split emits serially).
status mul_routed(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                  const tuning &tu = default_tuning(), team_use tm = {}) noexcept;

// The L tier alone (NTT48: query, prepare, execute within `stack`); the tuner times it.
status mul_ntt48(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                 bool square) noexcept;

// The S tier above the inline shapes, both sides within the u52 threshold of products (every
// such shape is S tier, squares too): route_mul_s picks basecase or u52 and the kernel is a
// tail call. No frame, every argument in a register: mul_routed's frame (it also holds the M
// and L tiers) cost 2-5 ns a call (bench/runs/2026-10-19_step1/callcost).
static_assert(gen::route_mul_u52_max <= gen::route_sqr_u52_max);
void mul_s(core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept;

inline status mul(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                  const tuning &tu = default_tuning(), team_use tm = {}) noexcept {
    // The smallest S-tier shapes take one table jump inline (the route sends them to the
    // basecase anyway: the static_assert in mul.cpp ties this to the measured thresholds).
    if (an <= 8 && bn <= 8) {
        if (a == b && an == bn) {
            core::sqr_fixed[an - 1](r, a);
            return ok_status();
        }
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        core::mul_small[core::small_index(an, bn)](r, a, b, bn);
        return ok_status();
    }
    if (an <= gen::route_mul_u52_max && bn <= gen::route_mul_u52_max) {
        mul_s(r, a, an, b, bn);
        return ok_status();
    }
    return mul_routed(stack, r, a, an, b, bn, tu, tm);
}

// mul on ranks 0 .. width-1 of t (team_use above); width <= team_width(t), t == nullptr or width 1 is mul. A PQ16
// route starts the team's wake (team_wake) before its tables, so parked workers come up while the caller prepares.
inline status mul_team(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                       team *t, unsigned width, const tuning &tu = default_tuning()) noexcept {
    return mul(stack, r, a, an, b, bn, tu, team_use{t, width});
}

}  // namespace sbn4::plan
