// SPDX-License-Identifier: LGPL-3.0-or-later
// The middle product (docs/design/mulmid.md; owner 2026-10-25): for an >= bn >= 1, r[0 .. an-bn+1) =
// floor(a*b / B^(bn-1)) + c mod B^(an-bn+1), the window error c within the plan's [c_min, c_max], always within
// [-1, 1] (docs/proofs/mulmid-error.md). The route as the product's (contract 05): the S tier (the basecase band, u52)
// by the measured bound in the tuning, above it the measured tables of plan/tuning.hpp (mulmid_route) by an + 1: a
// PQ16 shape's minus ring, the NTT48 Flat ring, NTT48's transposed truncated transforms (the middle recipe), or the
// full product (a shape the key's PQ16 entry does not run, one with a longer short side than the Newton shapes the
// tables are measured on: the next intervals' entry that runs it, else the full product). The query quotes the value-stack bytes, the team
// width and the workers' stack exactly (contract 02); execution takes every temporary from the exec's frame, rewound
// before it returns, and never fails. Callers use api/mulmid.hpp.
#pragma once
#include "common/plan_shape.hpp"
#include "plan/mul.hpp"
#include <cstring>

namespace sbn4::plan {

enum class mulmid_tier : uint8_t { basecase = 0, u52 = 1, pq16_ring = 2, ntt48_ring = 3, full = 4, ntt48_middle = 5,
                                   ntt48_middle_bailey = 6, pq16_fold = 7 };

// The S tier's bound without a tuning table (a blob without mulmid routes): the basecase band up to this short side,
// u52 above where it runs.
inline constexpr unsigned mulmid_basecase_bn_default = 8;

// The plan value (contract 05: typed, fixed size, every byte defined). product: pq16_ring the ring's shape, tables,
// scratch and team width (as mul_plan holds a fold's ring); ntt48_ring and ntt48_middle product.ntt the NTT48 plan
// (ntt48_query_ring, ntt48_query_middle); full the product's
// own plan (mul_query: its tier, width and quote; the L tier on up to ntt48_max_width ranks); an, bn as queried.
struct mulmid_plan {
    mul_plan product;
    uint64_t frame_bytes;          // value-stack bytes execution takes: an exact upper bound, alignment included
    uint8_t tier;                  // mulmid_tier
    int8_t c_min, c_max;           // the window error of this plan's tier
    uint8_t spare;                 // 1: the quote leaves the ring's result to a's spare (mulmid_execute's spare)
    uint8_t reserved[4];
};
static_assert(sizeof(mulmid_plan) <= 256 && std::is_trivially_copyable_v<mulmid_plan> &&
              std::has_unique_object_representations_v<mulmid_plan>);
SBN4_PLAN_SHAPE(mulmid_plan, plan_bytes_single);

// The query (contracts 02, 05): pure, no allocation, no hidden state. a x b, an >= bn >= 1. The budget ladder: the
// team's scratch, the serial scratch on the team, the caller alone (a full product: its own ladder within what the
// window's buffer leaves). ok with the first step within limits.memory_bytes; else insufficient (subject::memory_bytes,
// needed = the smallest step); the full product fails as mul_query does.
// spare_room (plan-internal callers: the fp ladders' residuals): a's buffer has that many limbs, is 64-byte aligned and
// may be overwritten (a copy the caller made); where the route's ring result needs a buffer of its own (the PQ16 fold: an + 2 limbs; the
// NTT48 ring: its limbs) and the spare holds it, the quote leaves it out (plan.spare) and the execution takes the spare.
status mulmid_query(size_t an, size_t bn, const mul_limits &, mulmid_plan &, const tuning &tu = default_tuning(),
                    size_t spare_room = 0) noexcept;

// r[0 .. an-bn+1) by the plan: a and b as queried, r overlapping neither. e.stack has plan.frame_bytes of room
// (rewound before return); e.team has at least plan.product.threads ranks when the plan's width is above 1, their
// workers' stacks plan.product.worker_stack_bytes; tu is the query's. No failure. spare: a's buffer of the query's
// spare_room limbs (required when plan.spare; a then unspecified after).
void mulmid_execute(const mulmid_plan &, const exec &e, core::limb *r, const core::limb *a, const core::limb *b,
                    const tuning &tu = default_tuning(), core::limb *spare = nullptr) noexcept;

// The one-call path (api/mulmid.hpp): the decision mulmid_query makes with the frame's room and the team's width as
// the limits, then its execution; the S tier and a ring that fits the room run without a plan value. Fails only as
// the query does; r is then untouched. spare, spare_room: as mulmid_query's and mulmid_execute's (a == spare).
status mulmid_fresh(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                    const tuning &tu = default_tuning(), core::limb *spare = nullptr, size_t spare_room = 0,
                    size_t actual_an = 0) noexcept;

// One method, forced (offline: gates, the tuner, the bench driver; contract 05): the tier, for pq16_ring the shape (its
// ring at least an + 1 limbs, an + bn within its fold range), for ntt48_ring and ntt48_middle the primes, at most
// `limits.threads` ranks.
// unsupported when the method cannot run the shape; then as mulmid_query.
struct mulmid_method {
    mulmid_tier tier;
    core::pq16_shape shape;
    unsigned np;
};
status mulmid_query_method(size_t an, size_t bn, const mulmid_method &, const mul_limits &, mulmid_plan &,
                           const tuning &tu = default_tuning()) noexcept;

// Route-only query for stored-spectrum planners (avoids computing fold/mullo frame bounds when only the route's
// tier, PQ16 shape/width, or NTT48 middle np/width is needed). Matches mulmid_query(an, bn, {0, threads}, ...)
// for power-of-two widths (for pq16_fold on > 8 threads, width is capped at 8 so pq16_ranks(width) matches);
// on non-power-of-two widths, stored-spectrum routes keep the table's Flat/Bailey split rather than promoting
// Flat entries to Bailey.
struct mulmid_spec_route {
    mulmid_tier tier;
    core::pq16_shape shape;
    unsigned np;
    unsigned width;
    ntt48_plan ntt{};
};
mulmid_spec_route mulmid_route_spec(size_t an, size_t bn, unsigned threads, const tuning &tu = default_tuning()) noexcept;

// True if the shape's minus ring runs the middle product of an x bn (a ring of at least an + 1 limbs, every total to
// an + bn within the measured envelope: tune_pq16_covers below the ring, the fold range above).
bool mulmid_pq16_runs(core::pq16_shape, size_t an, size_t bn) noexcept;
// True if the shape's minus ring runs the middle product of an x bn by folding (plan/mulmid.cpp pq16_fold_run; a ring
// of c <= an limbs, d = an + 1 - c: bn >= d + 2, c >= bn + d + 1, an < 2c, bn within the ring's (ring, rest) bound).
bool mulmid_pq16_fold_runs(core::pq16_shape, size_t an, size_t bn) noexcept;

// The fold's assembly (plan-internal: the PQ16 fold, the stored spectra of plan/spectrum.hpp) with the ring product
// supplied: ring(ctx, e, V, x) writes V[0 .. c) = x b mod (B^c - 1) for x = a mod (B^c - 1) (c limbs, x == V: a ring that
// reads x before it writes V, as every PQ16 product does), its own takes from e.stack; then r[0 .. an - bn + 1) is the
// window with c in [-1, 1] (mulmid_pq16_fold_runs' conditions on c).
// mulmid_fold_window_need: its takes, `ring` the callback's own.
// spare: a's buffer of an + 2 limbs the fold may overwrite (V in it: a folded in place, the ring's result over it).
using mulmid_ring_fn = void (*)(void *ctx, const exec &e, core::limb *V, const core::limb *x) noexcept;
void mulmid_fold_window(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                        size_t c, mulmid_ring_fn ring, void *ctx, const mul_rule &rule, core::limb *spare = nullptr) noexcept;
mul_need mulmid_fold_window_need(size_t an, size_t bn, size_t c, mul_need ring, const mul_rule &rule, bool spare = false) noexcept;

// What a plan runs (contract 05's explanation; bh's per-point facts). full: product names the product's algorithm.
enum class mulmid_algorithm : uint8_t { basecase, u52, pq16_ring, ntt48_ring, full, ntt48_middle, ntt48_middle_bailey,
                                        pq16_fold };
struct mulmid_info {
    mulmid_algorithm algorithm;
    int8_t c_min, c_max;   // the window error
    uint8_t reserved[5];
    mul_info product;      // pq16_ring and ntt48_ring: the ring's transform (ring = its limbs); ntt48_middle: its transform
                           // (ring 0); full: the product's plan
};
mulmid_info mulmid_describe(const mulmid_plan &) noexcept;
const char *mulmid_algorithm_name(mulmid_algorithm) noexcept;   // "basecase", "u52", "PQ16 ring", "NTT48 ring", "full",
                                                                 // "NTT48 middle"

// The one call (api/mulmid.hpp's sbn4::mulmid forwards here; docs/design/layout.md 2.1).
[[nodiscard]] inline status mulmid_call(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                                   const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(an >= bn && disjoint_limbs(r, an - bn + 1, a, an) && disjoint_limbs(r, an - bn + 1, b, bn),
                 "mulmid: r overlaps neither operand");
    if (bn == 1) {   // the window is a * b0 mod B^an (exact)
        if (an == 1) r[0] = a[0] * b[0];
        else (void)core::mul_1(r, a, an, b[0]);
        return ok_status();
    }
    if (an <= 16) {   // the S tier's basecase for every route (plan/mulmid.cpp small_tier)
        core::mulmid_basecase(r, a, an, b, bn);
        return ok_status();
    }
    return mulmid_fresh(e, r, a, an, b, bn, tu);
}

}  // namespace sbn4::plan
