// SPDX-License-Identifier: LGPL-3.0-or-later
// The GCD, extended GCD and Jacobi symbol on the products (docs/design/gcd.md sections 4-6, 8). To
// core::gcd::small_max limbs (or an operand of at most two limbs) the GCD and the symbol take the small kernels
// (core/gcd/small.hpp) without a frame; above, GNU MP's structure through libsbn v3: an unbalanced pair's first
// remainder by the division (plan/div.hpp), then while the pair is above the finish the HGCD of a top part and that
// matrix's inverse on the whole pair (or one exact division step where the HGCD makes no progress), then the small
// kernels. The HGCD: Lehmer head matrices to the leaf, above two half-size recursions, the matrices adjusting the low
// parts and composed by products (mul_by_rule). The extended GCD keeps one row of cofactors (updated by each outer
// matrix, GMP's mpn_gcdext) and finishes by Lehmer steps with cofactors; the symbol is the same reduction observed by
// Moller's quotient-direction state (core/gcd/jacobi.hpp), every committed quotient in order.
//
// Storage (contract 05: the query is pure and quotes exactly, execution never fails): the recursion's takes are quoted
// at each depth's size bound (a node at depth k has at most n_k limbs, n_{k+1} = ceil(n_k / 2)); every product site
// has a slot quoted at its shape bound, need included (from 32768 limbs the most over the shapes down to a quarter of
// it: the routes' needs are not monotone in the shape). A product whose own need still exceeds its slot runs as it is
// where the frame has the room, else at the slot's shape on zero-padded copies, which the slot holds. The outer
// loop's steps run at the recursion's level of their own size. A long quotient's division takes plan::fdiv_residue
// where the frame's room holds its plan, else the schoolbook.
#pragma once
#include "common/plan_shape.hpp"
#include "core/gcd/small.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"

namespace sbn4::plan {

// The switches (v3's measured, experiments/results/gcd_hgcd: leaf 48 +0.6 %, 192 +5.1 %; finish 1024 within 1 %).
// On a team (threads > 1, pair >= 2 * gcd_leaf_team) the second rank composes the leaf's matrix in parallel with the
// caller's Lehmer steps while small products remain serial, so a wider leaf (192) saves 2-4 % at zero extra frame bytes.
inline constexpr size_t gcd_leaf = 96, gcd_leaf_team = 192, gcd_leaf_stripe = 320, gcd_finish = 768;
inline constexpr size_t gcd_default_leaf(size_t na, size_t nb, unsigned threads) noexcept {
    const size_t n = na < nb ? na : nb;
    if (threads >= 4 && n >= 2 * gcd_leaf_stripe) return gcd_leaf_stripe;
    if (threads > 1 && n >= 2 * gcd_leaf_team) return gcd_leaf_team;
    return gcd_leaf;
}
// The small kernels' bound (core::gcd::small_max: what the Lehmer method takes; forced queries to it).
inline constexpr size_t gcd_small_max = core::gcd::small_max;
// The rule's switch to the HGCD (GCD, symbol), and the one-call path without a frame below it (either operand at most
// two limbs, or both below this). By speed (owner 2026-11-07; bench/ndjson/rulecheck.cpp, bench/runs/2026-11-07_rulecheck):
// the HGCD equals Lehmer at about 160 limbs, is within 1.5 % below 390 and 2-16 % faster above (at 1024 15 %); the
// switch where its gain clears the noise. Below it no frame and no failure, as before to 1024.
inline constexpr size_t gcd_hgcd_min = 384;
static_assert(gcd_hgcd_min <= gcd_small_max);
// The extended GCD: Lehmer steps with cofactors to gcdext_small_max limbs, above the HGCD with its Lehmer finish at
// gcdext_finish (scratchpad probe on one CPU: the HGCD 0.92 of Lehmer at 128 limbs, 0.49 at 768; finish 64 and 96
// within 1 %, 32 +3-7 %).
inline constexpr size_t gcdext_small_max = 112, gcdext_finish = 64;
// The one call's frame on the machine stack for operands of at most gcdext_small_max limbs (the Lehmer method's quote
// is below it for every such shape: gcdext_gate).
inline constexpr size_t gcdext_small_frame = 48 << 10;

enum class gcd_method : uint8_t {
    small = 0,   // core::gcd (gcd_small, jacobi_small; the extended GCD's Lehmer steps)
    hgcd = 1,    // the HGCD loop above
};
enum class gcd_kind : uint8_t { gcd = 0, gcdext = 1, jacobi = 2 };
// The extended GCD's cofactors wanted (x of a, y of b).
inline constexpr unsigned gcdext_x = 1, gcdext_y = 2;
// The HGCD's matrix products by dots (one rank) where both sides have at least this many limbs (2026-10-31 probe dot).
inline constexpr size_t gcd_dot_min = 192;
// The HGCD's first half by the approximate HGCD of a copy and the matrix applied to the whole node (GMP
// mpn_hgcd_reduce) from nodes of this many limbs (one rank; 0: never).
inline constexpr size_t gcd_reduce_min = 256;

// The plan value (contract 05: typed, fixed size, every byte defined).
struct gcd_plan {
    uint64_t na, nb;               // as queried (top limbs nonzero; jacobi: nb the denominator)
    uint64_t frame_bytes;          // value-stack bytes execution takes: an exact upper bound, alignment included
    uint64_t worker_stack_bytes;   // the stack every team worker needs (0 without a team)
    uint32_t threads;              // the widest team the products may use
    uint16_t leaf, finish;         // the switches (gates force smaller ones)
    uint8_t method;                // gcd_method
    uint8_t kind;                  // gcd_kind
    uint8_t want;                  // gcdext: gcdext_x | gcdext_y
    uint8_t reserved;
    uint16_t dot_min;              // the matrix products by dots from this many limbs (gcd_dot_min; forced queries)
    uint16_t reduce_min;           // the approximate HGCD from nodes of this many limbs (gcd_reduce_min; 0: never)
};
static_assert(std::is_trivially_copyable_v<gcd_plan>);
SBN4_PLAN_SHAPE(gcd_plan, plan_bytes_single);

// A signed result on caller storage: the magnitude's limbs at p, its length n and sign written.
struct signed_limbs {
    core::limb *p;
    size_t n;
    bool negative;
};

// ---- GCD ----

// The query (contracts 02, 05): pure, no allocation. a, b of na, nb >= 1 limbs, top limbs nonzero. ok; insufficient
// (subject::memory_bytes, needed = the quote) when limits.memory_bytes is below it; unsupported beyond the products.
// The _forced queries: the method and the switches forced (gates; hgcd at any size, leaf >= 4, 8 <= finish <= 1024),
// and the dots' and the approximate HGCD's thresholds (gates: small ones run them at small sizes; above 65535: 65535,
// reduce_min 0: never).
status gcd_query(size_t na, size_t nb, const mul_limits &, gcd_plan &, const tuning &tu = default_tuning()) noexcept;
status gcd_query_forced(size_t na, size_t nb, gcd_method, size_t leaf, size_t finish, const mul_limits &, gcd_plan &,
                        const tuning &tu = default_tuning(), size_t dot_min = gcd_dot_min, size_t reduce_min = gcd_reduce_min) noexcept;
// g = gcd(a, b) by the plan, its limbs returned: a, b of the queried limbs; g has room for min(na, nb) limbs and
// overlaps neither. e.stack has plan.frame_bytes of room (rewound before return), e.team at least plan.threads ranks
// when it is above 1. Never fails.
size_t gcd_execute(const gcd_plan &, const exec &e, core::limb *g, const core::limb *a, const core::limb *b,
                   const tuning &tu = default_tuning()) noexcept;
// One call (api/gcd.hpp): a, b of any na, nb limbs (top zeros allowed; gcd(0, 0) = 0, gn = 0); g has room for
// min(na, nb) limbs when both are nonzero, else max(na, nb). The small GCD without a frame (machine stack), above by the
// query with e.stack's room and the team's width. Fails only as the query does (g untouched).
status gcd_one(const exec &e, core::limb *g, size_t &gn, const core::limb *a, size_t na, const core::limb *b,
               size_t nb, const tuning &tu = default_tuning()) noexcept;

// ---- extended GCD ----

// The query as gcd_query's, with the cofactors wanted (gcdext_x | gcdext_y, possibly 0).
status gcdext_query(size_t na, size_t nb, unsigned want, const mul_limits &, gcd_plan &,
                    const tuning &tu = default_tuning()) noexcept;
status gcdext_query_forced(size_t na, size_t nb, unsigned want, gcd_method, size_t leaf, size_t finish,
                           const mul_limits &, gcd_plan &, const tuning &tu = default_tuning(),
                           size_t dot_min = gcd_dot_min, size_t reduce_min = gcd_reduce_min) noexcept;
// g = gcd(a, b) = x a + y b by the plan, g's limbs returned. The cofactors as GMP's mpz_gcdext gives them: |x| <=
// b / (2g), |y| <= a / (2g), except x = 0, y = 1 for a = b and x = 1 when b = 2g, y = 1 when a = 2g (on the queried a,
// b, both nonzero). x (when wanted) has room for nb limbs, y for na; g for min(na, nb); no overlaps. Never fails.
size_t gcdext_execute(const gcd_plan &, const exec &e, core::limb *g, signed_limbs *x, signed_limbs *y,
                      const core::limb *a, const core::limb *b, const tuning &tu = default_tuning()) noexcept;
// One call (api/gcd.hpp): a, b of any lengths (top zeros allowed). x, y may be null. Zeros: a = b = 0 gives g = x = y
// = 0; one zero gives g = the other, its cofactor 1 and the zero's 0. x has room for max(nb, 1) limbs, y for
// max(na, 1). One word each: gcdext_1; both at most gcdext_small_max limbs: the Lehmer method without the query, in a
// frame on the machine stack; above, the query (fails only as it does, outputs untouched).
status gcdext_one(const exec &e, core::limb *g, size_t &gn, signed_limbs *x, signed_limbs *y, const core::limb *a,
                  size_t na, const core::limb *b, size_t nb, const tuning &tu = default_tuning()) noexcept;

// ---- Jacobi symbol ----

// The query: a (na >= 1 limbs) over the odd n (nn >= 1 limbs), top limbs nonzero.
status jacobi_query(size_t na, size_t nn, const mul_limits &, gcd_plan &, const tuning &tu = default_tuning()) noexcept;
status jacobi_query_forced(size_t na, size_t nn, gcd_method, size_t leaf, size_t finish, const mul_limits &, gcd_plan &,
                           const tuning &tu = default_tuning(), size_t dot_min = gcd_dot_min, size_t reduce_min = gcd_reduce_min) noexcept;
// (a/n) by the plan. Never fails.
int jacobi_execute(const gcd_plan &, const exec &e, const core::limb *a, const core::limb *n,
                   const tuning &tu = default_tuning()) noexcept;
// One call (api/gcd.hpp): (a/n) for a of any length (top zeros allowed, a_negative its sign) and the odd n (nn >= 1,
// top zeros allowed). The small kernels without a frame, above by the query. Fails only as the query does.
status jacobi_one(const exec &e, int &symbol, const core::limb *a, size_t na, bool a_negative, const core::limb *n,
                  size_t nn, const tuning &tu = default_tuning()) noexcept;

// ---- Kronecker symbol ----

// One call (api/gcd.hpp): (a/n) for any signed a and n (n may be 0, negative, or even; top zeros allowed).
status kronecker_one(const exec &e, int &symbol, const core::limb *a, size_t na, bool a_negative, const core::limb *n,
                     size_t nn, bool n_negative, const tuning &tu = default_tuning()) noexcept;

}  // namespace sbn4::plan
