// SPDX-License-Identifier: LGPL-3.0-or-later
// The multiplication route (contract 05), its query and execution, and the fresh call above the S tier. The route is
// a pure O(1) function of the shape and a tuning table: the S tier by generated thresholds (src/gen/znver5/route_mul.hpp,
// measured on bh), everything above by the measured tables of plan/tuning.hpp (an+bn picks u52, a PQ16 shape or
// NTT48; a short side goes back to the small dispatch; an unbalanced shape, by its shorter side and ratio, runs in
// chunks of the longer one: docs/design/unbalanced.md). With a team the rule also decides the width (contract 05: the
// query takes a thread limit, the width goes into the plan). The query quotes the value-stack bytes, the team width
// and the workers' stack exactly (contract 02); execution takes every temporary from the exec's frame, rewound before
// it returns, and never fails. Callers use the product API (api/mul.hpp: sbn4::mul, sbn4::sqr).
#pragma once
#include "common/plan_shape.hpp"
#include "common/frame.hpp"
#include "common/overlap.hpp"
#include "common/status.hpp"
#include "core/pq16/pq16.hpp"
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include "gen/znver5/route_mul.hpp"
#include "team/exec.hpp"
#include "plan/ntt48.hpp"
#include "plan/tuning.hpp"
#include <type_traits>
#include <utility>

namespace sbn4::plan {

// Below this total (an + bn limbs) a product stays on the caller even with a team: a fold's short mullo (k ~ 460-530
// limbs: its products of ~1000) cost 4-8 % on the team at width 8 (Codex M2, codex/M2/README.md: one more region per
// call); 1536 removes that (2543 limbs: 16.0 -> 13.4 us), 3072 loses where the mullo's products are 1250 x 1250
// (9329 limbs: 34.7 -> 37.6 us; bench/runs/2026-10-22_mt/claude/plan/results.txt).
inline constexpr size_t team_min_total = 1536;

// The width rule (contract 05): a product of `total` limbs takes the widest width the PQ16 split has (8, 4, 2) within
// the cap, none below team_min_total. Above it every width measured faster than the next narrower on the split
// shapes (bh v4-1022a, Codex M1/M3). The route at that width then picks the shape from the width's own measured
// table (tuning.hpp tune_route_for).
constexpr unsigned team_width_for(uint64_t total, unsigned threads) noexcept {
    return total < team_min_total || threads < 2 ? 1 : threads >= 8 ? 8 : threads >= 4 ? 4 : 2;
}

// A product's predicted time (ns) on up to `threads` ranks, for choices only (series trees, fp trees on teams;
// docs/design/bsplit.md 3.2, fp-team-tree.md): the tuning's measured route by the total at the width the rule takes
// (tuning::bcost.total serial, bcost_w[class].total on a team: lines per 1/8 octave, timed at an = 3 bn), an unbalanced
// shape as chunks of 3 bn x bn; below the measured totals (3 tune_bcost_bn_lo) quadratic from there, above the last
// measured piece n log n from there. More than 8 threads past NTT48's team handover: the width-16 class's line, or (a
// blob without one) the 8 ranks' times the measured wide factor (gen/znver5/team_load_cost.hpp). busy: the machine's
// ranks at work meanwhile (the call's team: a forked part's siblings run products of their own); past `threads` its time
// alone times the measured load factor of its width class with that many busy (docs/design/fp-team-tree.md 3c).
double mul_cost_ns(const tuning &tu, uint64_t an, uint64_t bn, unsigned threads, unsigned busy = 0) noexcept;
// The load factor alone, of a call on `width` ranks with `busy` at work (a forked part's passes: one rank's).
double team_load_factor(uint64_t total, unsigned width, unsigned busy) noexcept;

// The stack every worker of a product's team needs: the PQ16 team kernels' (a fold's assembly, fold_ranks, takes
// less); a short product split in row blocks needs its own (plan/fold.hpp mullo_rows_stack_bytes).
inline constexpr size_t mul_worker_stack_bytes = core::pq16_team_worker_stack_bytes;
// The most any product's route needs of each team worker's stack (PQ16's team kernels, NTT48's plans: Flat 160 KiB,
// Bailey 64 KiB; a fold's row blocks): a product slot on a team quotes it (plan/slot.cpp)
size_t mul_worker_stack_max() noexcept;

// blocked: chunks of the longer side, each times the shorter (docs/design/unbalanced.md; tuning::unbal).
enum class mul_tier : uint8_t { basecase = 0, u52 = 1, pq16 = 2, ntt48 = 3, pq16_fold = 4, blocked = 5 };

// a*b with an >= 1, bn >= 1; square: b == a, bn == an. For the PQ16 tiers (linear or folded),
// *shape (when given) receives the table's shape. width: the team ranks the product runs on (tune_route_for: the
// route measured at that width, 1 the serial one). blocked (when given) receives the unbalanced route's entry where
// it chose chunks (the tier blocked; its rows kernel is the basecase tier); unbal_width: the unbalanced route's width
// class (tune_unbal_table; 0: width; 16 for a call of more than 8 threads).
mul_tier route_mul(size_t an, size_t bn, bool square, const tuning &tu = default_tuning(),
                   core::pq16_shape *shape = nullptr, unsigned width = 1, unbal_entry *blocked = nullptr,
                   unsigned unbal_width = 0) noexcept;

// The S tier of the route for an >= bn: true with t = basecase or u52 for the shapes whose longer
// side is within the u52 threshold (no frame, no tables), and the basecase for a short bn up to its measured an
// (gen::route_mul_scalar_an: bn 1 at every an), false for every other shape (route_mul decides those). route_mul starts
// with it, so the inline path below cannot disagree.
static_assert(gen::route_mul_u52_max <= core::u52_max_limbs && gen::route_sqr_u52_max <= core::u52_max_limbs);
// The products the S tier runs without a frame (sbn4::mul's inline path, mul_s): both sides within route_mul_u52_max,
// or, for a serial call on the default tables (which send them to the small dispatch: gen::route_mul_u52_short_bn), a
// short side within route_mul_u52_short_bn of a longer side within the u52 range (2026-10-27: they paid mul_fresh's
// 10-14 ns). Other tables, and calls with a team (whose width's unbalanced route may chunk them), route those
// themselves (route_mul, which the tuner times, never takes the second rule).
constexpr bool mul_inline_s(size_t an, size_t bn, bool default_tables) noexcept {
    const size_t hi = an < bn ? bn : an, lo = an < bn ? an : bn;
    return hi <= gen::route_mul_u52_max ||
           (default_tables && hi <= core::u52_max_limbs && lo <= gen::route_mul_u52_short_bn);
}
constexpr bool route_mul_s(size_t an, size_t bn, bool square, mul_tier &t) noexcept {
    if (an <= (square ? gen::route_sqr_basecase_max : gen::route_mul_basecase_max) ||
        (!square && bn <= gen::route_mul_scalar_bn_max && an <= gen::route_mul_scalar_an[bn])) {
        t = mul_tier::basecase;
        return true;
    }
    if (an <= (square ? gen::route_sqr_u52_max : gen::route_mul_u52_max)) {
        t = mul_tier::u52;
        return true;
    }
    return false;
}

// The caller's limits (contract 02).
struct mul_limits {
    uint64_t memory_bytes = 0;   // value-stack bytes the execution may take; 0: no limit
    unsigned threads = 1;        // the widest team its products may use (at most the exec's team width)
};

// The plan value (contract 05: typed, fixed size, every byte defined). The top-level decision and the quote; the
// products inside a fold's mullo are decided again at execution by the same pure rules (mul_rule from threads, lean
// and the tuning table).
struct mul_plan {
    uint64_t an, bn;               // as queried
    uint64_t frame_bytes;          // value-stack bytes execution takes: an exact upper bound, alignment included
    uint64_t worker_stack_bytes;   // the stack every team worker needs (0 without a team)
    uint64_t table_bytes;          // PQ16 tiers: the shape's tables (a fold: its ring's)
    uint64_t scratch_bytes;        // PQ16 tiers: the product's (a fold: the ring's) scratch, the team's included
    uint64_t chunk;                // blocked: the longest chunk of the longer side
    ntt48_plan ntt;                // the L tier's plan, or a blocked NTT48 product's chunk plan (zero otherwise)
    uint32_t nfull, branch;        // PQ16 tiers: the shape run (a team substitute included; a fold: its ring)
    uint8_t radix, centered, recipe, bits, balanced;
    uint8_t tier;                  // mul_tier
    uint8_t square;
    uint8_t width;                 // ranks the call uses at once (1: the caller alone): PQ16 tiers up to 8, the L tier
                                   // up to ntt48_max_width
    uint8_t threads;               // the cap the rules apply: min(limits.threads, 8) (the L tier: its own width)
    uint8_t lean;                  // the budget ladder's second step (mul_rule)
    uint8_t kernel;                // blocked: the chunks' kernel (unbal_kernel)
    uint8_t wide;                  // blocked by the width-16 class: the call's threads (more than 8, at most 16), else 0
    uint8_t reserved[4];
};
static_assert(sizeof(mul_plan) <= 256 && std::is_trivially_copyable_v<mul_plan> &&
              std::has_unique_object_representations_v<mul_plan>);
SBN4_PLAN_SHAPE(mul_plan, plan_bytes_single);

constexpr core::pq16_shape plan_shape(const mul_plan &p) noexcept {
    return {p.nfull, p.branch, p.radix, p.centered != 0, core::pq16::Recipe(p.recipe), p.bits, p.balanced != 0};
}

// The query (contracts 02, 05): pure, no allocation, no hidden state. a x b, an, bn >= 1 (a square: an == bn). The
// budget ladder: the team's scratch, then the serial scratch on the team (its split emitting serially), then the
// caller alone; ok with the first step within limits.memory_bytes; else insufficient (subject::memory_bytes, needed
// = the smallest step). The L tier fails as ntt48_query does (its needed with this entry's alignment and output
// copy added).
status mul_query(size_t an, size_t bn, bool square, const mul_limits &, mul_plan &,
                 const tuning &tu = default_tuning()) noexcept;

// r[0 .. an+bn) = a * b by the plan: a and b as queried (b == a for a square), r overlapping neither. e.stack has
// plan.frame_bytes of room (rewound before return); e.team has at least plan.threads ranks when plan.width > 1 (the
// products take the first plan.width or fewer), their workers' stacks plan.worker_stack_bytes; tu is the query's.
// No failure.
void mul_execute(const mul_plan &, const exec &e, core::limb *r, const core::limb *a, const core::limb *b,
                 const tuning &tu = default_tuning()) noexcept;

// The fresh call above the S tier (api/mul.hpp sbn4::mul and sbn4::sqr): the decision mul_query makes with the frame's
// room and the team's width as the limits, then its execution. Where the ladder's first step fits the room (every
// call on a region's value stack) it runs at once without a plan value; the L tier and the later steps go through
// mul_query and mul_execute (bench/runs/2026-10-24_api). Fails only as the query does; r is then untouched.
// square: b == a and bn == an.
status mul_fresh(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                 bool square, const tuning &tu = default_tuning()) noexcept;

// Offline measurement (tune costs, plan/tune.hpp): r[0 .. an + bn) = a b by the blocked tier's serial PQ16 loop on the
// shape s in q evened chunks (an >= q), as the tier runs it (the tables, b's spectrum, each chunk's application, folded
// where the chunks are longer than the ring: plan/spectrum.hpp); false, r untouched, where the shape does not run the
// chunks. e.stack holds the loop's need.
bool mul_blocked_on(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                    core::pq16_shape s, size_t q, const tuning &tu = default_tuning()) noexcept;
// The same by the blocked tier's serial NTT48 loop in q evened chunks (each chunk's linear Flat plan of the L tier's
// primes, b's spectrum stored once); false, r untouched, where no plan runs the chunks.
bool mul_blocked_ntt48_on(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                          size_t q, const tuning &tu = default_tuning()) noexcept;
// The same on the first `width` ranks of e.team (tune costs at a team width): the admitted shape gen::pq16_envelope_worst[i]
// in q evened chunks, whole chunks per rank.
bool mul_blocked_team_on(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                         unsigned i, size_t q, unsigned width, const tuning &tu = default_tuning()) noexcept;

// What a plan runs (contract 05's explanation; bh's per-point facts). codec: PQ16's recipe (0 PFA/PQ, 1 CT/PQ), plus
// 8 for balanced digits (bh's codec ids).
enum class mul_algorithm : uint8_t { basecase, u52, pq16, pq16_fold, ntt48_flat, ntt48_bailey, ntt48_fold, blocked_u52,
                                     blocked_pq16, blocked_ntt48 };
struct mul_info {
    mul_algorithm algorithm;
    uint8_t width;        // team ranks used at once (1: the caller alone)
    uint8_t np;           // NTT48: primes
    uint8_t radix;        // PQ16: the transform's odd factor (1, 3, 5, 7)
    uint8_t codec;        // PQ16
    uint8_t reserved;
    uint16_t bits;        // PQ16: digit bits; NTT48: trunk bits
    uint32_t transform;   // PQ16: N (complex points); NTT48: trunk slots per prime (8 C M2)
    uint32_t columns;     // NTT48 Bailey: C (1 for Flat)
    uint64_t ring;        // folds: the ring's limbs (0: linear); blocked PQ16: the chunks' ring
    uint64_t chunk;       // blocked: the longest chunk
};
mul_info mul_describe(const mul_plan &) noexcept;
const char *mul_algorithm_name(mul_algorithm) noexcept;   // "basecase", "u52", "PQ16", "PQ16 fold", "NTT48 Flat", ...,
                                                          // "blocked u52", "blocked PQ16", "blocked NTT48"

// The L tier alone (NTT48: query within the frame's room and the team's width, prepare, execute); the tuner times it.
// Fold-back on the L tier (2026-10-23, offline candidate): P from the NTT48 ring just below the total
// (ntt48_query_fold, np primes, full length) and the low k = an + bn - c limbs (mullo), folded in place (fold_bnm1).
// Scratch from e.stack; r of an + bn limbs, disjoint from a and b; square when b == a.
status mul_ntt48_fold(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                      bool square, unsigned np) noexcept;
status mul_ntt48(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                 bool square) noexcept;

// The S tier above the inline shapes, the shapes of mul_inline_s (every such shape is S tier,
// squares too): route_mul_s picks the basecase where it takes it, else u52, and the kernel is a tail call. No frame, every argument in a register: mul_fresh's frame (it also holds the M
// and L tiers) cost 2-5 ns a call (bench/runs/2026-10-19_step1/callcost).
static_assert(gen::route_mul_u52_max <= gen::route_sqr_u52_max);
void mul_s(core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept;
// The S tier of a square, 1 <= n <= route_sqr_u52_max: the basecase to its threshold, then u52.
void sqr_s(core::limb *r, const core::limb *a, size_t n) noexcept;

// ---- Within the plan layer (fold.cpp): the rules and quotes of the products inside a composite ----

// The rule inputs the products of one call share (contract 05: a composite plan keeps its own decisions; its
// products' are recomputed at execution by these same pure rules): the tuning table, the widest team the products
// may take, and the budget ladder's step (lean: team products with the serial scratch, their split emitting serially).
// loaded: the product runs while every other rank of the machine runs work of its own (a fork part of a binary
// splitting tree, docs/design/bsplit.md 3.10): its L-tier plans by the loaded rule (plan/ntt48.hpp
// ntt48_loaded_candidate), measured under full load; every other choice as unloaded.
// beyond: a composite's query only (contract 02: a query refuses, it does not abort). A product past the L tier (NTT48's
// limit 101) inside the quote writes its unsupported status here (the first one) and quotes as nothing, so the quote
// ends and the query reports it (the product tier's limit id); null at execution, where the query refused such a shape
// and an inner product past the tier breaks the composite's invariant. Rules a quote derives (another width, loaded)
// keep it.
// ntt_lean (2026-11-07): the L tier's linear Bailey products (not squares) in prime groups of at most this many
// (ntt48_query_lean; 0: the plans of every prime at once), for a composite's lean step (fp exp's).
struct mul_rule {
    const tuning *tu;
    unsigned threads;
    bool lean;
    bool loaded = false;
    status *beyond = nullptr;
    uint8_t ntt_lean = 0;
};

// What a part takes: value-stack bytes (each take at its worst alignment), the most team ranks at once and the stack
// each of their workers needs.
struct mul_need {
    uint64_t frame = 0;
    unsigned width = 1;
    uint64_t stack = 0;
};
constexpr uint64_t take_bytes(uint64_t n, uint64_t alignment = 64) noexcept { return n + alignment - 1; }
constexpr mul_need max_need(mul_need x, mul_need y) noexcept {
    return {x.frame > y.frame ? x.frame : y.frame, x.width > y.width ? x.width : y.width,
            x.stack > y.stack ? x.stack : y.stack};
}

// sbn4::mul's path for a product inside a composite: the inline S tier, mul_s, else the route and width of the rule;
// temporaries from e.stack, team products on the first ranks of e.team. square: b == a and bn == an. mul_need_of
// quotes it (the same rules, without the operands).
void mul_by_rule(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                 bool square, const mul_rule &) noexcept;
mul_need mul_need_of(size_t an, size_t bn, bool square, const mul_rule &) noexcept;
// The route of mul_by_rule for a product past the S tier (an >= bn > 8, not a square): its tier, the PQ16 shape a PQ16
// tier runs (on the rule's width where the shape splits) and the NTT48 plan the L tier runs (a ring: the fold-back; on
// a team the team's plan, its PQ16 handover included). For a caller that runs the route's transform itself on a stored
// spectrum (the binary-splitting merges' shared operand, series/engine/merge.cpp): the same shape and plan the product
// would take.
mul_tier mul_rule_route(size_t an, size_t bn, const mul_rule &, core::pq16_shape &shape, ntt48_plan &ntt) noexcept;
// Route-only query for a non-square product's PQ16 shape and width without computing fold/mullo frame bounds
// (used by fp stored-spectrum planners). Matches mul_query(an, bn, false, {0, threads}, ...) exactly.
bool mul_route_pq16(size_t an, size_t bn, unsigned threads, const tuning &tu, core::pq16_shape &shape,
                    unsigned &width) noexcept;

// The one call of any size (api/mul.hpp's sbn4::mul / sbn4::sqr forward here; the plan layer's own products call these,
// docs/design/layout.md 2.1): the smallest shapes by one table jump, the S tier by a tail call, else mul_fresh.
[[nodiscard]] inline status mul_call(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                                const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(disjoint_limbs(r, an + bn, a, an) && disjoint_limbs(r, an + bn, b, bn), "mul: r overlaps neither operand");
    // The smallest shapes take one table jump (the route sends them to the basecase: static_assert in mul.cpp).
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
    if (mul_inline_s(an, bn, &tu == &default_tuning() && (!e.team.t || e.team.width <= 1))) {
        mul_s(r, a, an, b, bn);
        return ok_status();
    }
    return mul_fresh(e, r, a, an, b, bn, a == b && an == bn, tu);
}
[[nodiscard]] inline status sqr_call(const exec &e, core::limb *r, const core::limb *a, size_t n, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(disjoint_limbs(r, 2 * n, a, n), "sqr: r does not overlap a");
    if (n <= 8) {
        core::sqr_fixed[n - 1](r, a);
        return ok_status();
    }
    if (n <= gen::route_sqr_u52_max) {
        sqr_s(r, a, n);
        return ok_status();
    }
    return mul_fresh(e, r, a, n, a, n, true, tu);
}

}  // namespace sbn4::plan
