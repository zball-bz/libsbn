// SPDX-License-Identifier: LGPL-3.0-or-later
// Products with one operand stored as its spectrum (docs/design/spectrum.md; owner 2026-10-26: "make a proper
// spectrum(transform) API ... reference y-cruncher"): the operand's forward transform once, then any number of products
// with it as the preserved operand: the whole product, the product on the transform's minus ring, or the middle
// product's window (api/mulmid.hpp). The PQ16 tier (core/pq16.hpp pq16_forward, pq16_apply: each ring product
// bit-identical to mul_pq16_cyclic of the same shape). A product longer than the ring folds (plan/fold.hpp, the middle
// product's fold in plan/mulmid.hpp) where its deficit is at most the ring / fold_deficit_div. Contract 05: the query
// is pure and quotes exactly; forward and apply never fail. Callers inside the library (the fp ladders,
// plan/fp_inv.cpp, fp_km.cpp).
#pragma once
#include "common/plan_shape.hpp"
#include "plan/mul.hpp"

namespace sbn4::plan {

// pq16: the PQ16 tier's spectrum (every spectrum_mode); ntt48: an NTT48 middle plan's short side (plan/ntt48.hpp
// ntt48_forward / ntt48_apply), whose one use is that middle product (an x bn of the plan).
enum class spectrum_kind : uint8_t { pq16 = 1, ntt48 = 2 };

// What one application computes, a (an limbs) the fresh operand, b (bn limbs) the stored one:
//   linear: r[0 .. an + bn) = a b, exact (a ring of fewer limbs folds: the low an + bn - L limbs by a short product);
//   ring:   r[0 .. L) = a b mod (B^L - 1), canonical (an, bn <= L);
//   middle: r[0 .. an - bn + 1) = floor(a b / B^(bn-1)) + c mod B^(an-bn+1), c in [-1, 1] (an >= bn; api/mulmid.hpp's
//           contract: a ring of at least an + 1 limbs, c in {0, 1}, or the fold, c in [-1, 1]).
enum class spectrum_mode : uint8_t { linear = 0, ring = 1, middle = 2 };
struct spectrum_use {
    uint64_t an, bn;
    spectrum_mode mode;
};

// A fold's deficit (the limbs the product is longer than the ring) at most the ring / fold_deficit_div.
inline constexpr uint64_t fold_deficit_div = 8;

// The plan value (contract 05: typed, fixed size, every byte defined).
struct spectrum_plan {
    uint64_t ring;             // L: the ring's limbs
    uint64_t spectrum_bytes;   // one stored spectrum's storage (its page placement included)
    uint64_t table_bytes;      // the shape's tables (pq16_prepare), one take
    uint64_t apply_bytes;      // the frame one application takes at most over the queried uses, alignment included
    uint64_t forward_bytes;    // the frame the forward takes (a team's scratch; 0 on the caller alone)
    uint32_t nfull, branch;
    uint8_t radix, recipe, bits, balanced;
    uint8_t kind;              // spectrum_kind
    uint8_t folds;             // some queried use folds
    uint8_t width;             // the ranks of the exec's team the forward and applications run on (1: the caller)
    uint8_t reserved;
    ntt48_plan ntt;            // kind ntt48: the middle plan (zero for pq16)
};
static_assert(sizeof(spectrum_plan) == 56 + sizeof(ntt48_plan) && std::is_trivially_copyable_v<spectrum_plan> &&
              std::has_unique_object_representations_v<spectrum_plan>);
SBN4_PLAN_SHAPE(spectrum_plan, plan_bytes_single);

constexpr core::pq16_shape spectrum_shape(const spectrum_plan &p) noexcept {
    return {p.nfull, p.branch, p.radix, false, core::pq16::Recipe(p.recipe), p.bits, p.balanced != 0};
}

// The admitted PQ16 shape (the measured envelope, gen/pq16_envelope.hpp) of the fewest points whose ring holds at least
// `ring` limbs and runs every use directly (no fold), among those the cheapest by core::pq16's cost model. unsupported
// when none does. Pure, O(admitted shapes). width > 1 (2, 4, 8): among the shapes that split on as many ranks
// (core::pq16_team_splits; the plan's width), else the serial pick (the cheapest shape is often a PFA one, which no
// team splits: div's residue ring at nb 16384 ran 8 blocks 1.2 ms on 8 ranks, 1.6 ms on one).
status spectrum_query(uint64_t ring, const spectrum_use *uses, unsigned nuses, spectrum_plan &,
                      const tuning &tu = default_tuning(), unsigned width = 1,
                      const size_t *spare_rooms = nullptr) noexcept;
// The plan on the shape s (one the envelope admits; a route's measured choice, its ring or fold) if it runs every use,
// directly or by a fold; else unsupported. width: the team's ranks (2, 4, 8; core::pq16_team_splits) the forward and
// applications run on where the shape splits there, else 1; the folds' short products by tu's routes on as many.
// spare_rooms (optional, nuses entries): per-use spare buffer room in limbs (matches spectrum_use_bytes).
status spectrum_query_on(core::pq16_shape s, const spectrum_use *uses, unsigned nuses, spectrum_plan &,
                         const tuning &tu = default_tuning(), unsigned width = 1,
                         const size_t *spare_rooms = nullptr) noexcept;

// kind ntt48: the middle plan of an x bn (an >= bn) on np primes and up to `width` ranks (ntt48_query_middle; Flat, or
// Bailey's layout), its short side stored; its one use: spectrum_mode::middle of exactly an x bn. unsupported where
// the CRT bound of np primes or the layout's length fails.
status spectrum_query_ntt48_middle(uint64_t an, uint64_t bn, unsigned np, unsigned width, bool bailey,
                                   spectrum_plan &) noexcept;
// Wrap an already-queried NTT48 middle plan into a stored-spectrum plan (no extra ntt48_query_middle).
bool spectrum_from_ntt48_middle(const ntt48_plan &, spectrum_plan &) noexcept;
// Wrap a linear NTT48 plan into a stored-spectrum plan (its b operand stored, r of plan.an + plan.bn limbs).
bool spectrum_from_ntt48_linear(const ntt48_plan &, spectrum_plan &) noexcept;

// The dot of two products on stored spectra (2026-10-31, docs/design/gcd.md: the HGCD's matrix products): r[0 .. rn) =
// a0 b0 + a1 b1, a0 and a1 of at most the queried an limbs, b0 and b1 of at most bn, each stored by spectrum_forward;
// rn <= an + bn + 1 (the sum's limbs). spectrum_query_dot: the cheapest admitted PQ16 shape whose ring holds an + bn + 1
// limbs without a fold and whose envelope runs the sum (core::pq16_dot_admits on the shorter side); one rank;
// unsupported where none. spectrum_dot: its scratch from e.stack (spectrum_dot_bytes, rewound); terms: the shorter
// operand's limbs of the larger pair; consume: a0's and a1's storages are the work (no spectrum after; no copies).
// spectrum_query_dot_ring: the cheapest admitted shape whose ring holds at least min_ring limbs and runs the dot on its
// minus ring (core::pq16_dot_ring_admits) of a's of min(an, ring) limbs and b's of bn; spectrum_dot with ring: r of
// the ring's limbs (rn = plan.ring) = the sum mod B^ring - 1, canonical (zero, never all ones).
status spectrum_query_dot(uint64_t an, uint64_t bn, spectrum_plan &, const tuning &tu = default_tuning()) noexcept;
status spectrum_query_dot_ring(uint64_t min_ring, uint64_t an, uint64_t bn, spectrum_plan &,
                               const tuning &tu = default_tuning()) noexcept;
uint64_t spectrum_dot_bytes(const spectrum_plan &, bool consume = false) noexcept;
// The rows of a matrix product by dots in one pass (core::pq16_dot_rows): r[i][j] (rn limbs; ring: rn = plan.ring, the
// sum mod B^ring - 1, canonical) = a[i][0] b[0][j] + a[i][1] b[1][j] for i < rows, j < cols (1 or 2), each a[i][j]
// consumed (cols 1: a[i][0]), b unchanged; terms as spectrum_dot's; its scratch spectrum_dot_bytes(p, true) from e.stack.
void spectrum_dot_rows(const spectrum_plan &, const void *tables, const exec &e, core::limb *const r[2][2], size_t rn,
                       void *const a[2][2], const void *const b[2][2], unsigned rows, unsigned cols, size_t terms,
                       bool ring = false) noexcept;
// Its two parts for a team (core::pq16_dot_rows_pointwise, pq16_dot_tail): the rows' pointwise (no scratch; part of
// parts: that share of the frequencies, the parts at once on different ranks), then each result's tail (r as
// spectrum_dot_rows', a[i][j] consumed; scratch of spectrum_dot_tail_bytes from e.stack).
void spectrum_dot_rows_pointwise(const spectrum_plan &, const void *tables, void *const a[2][2], const void *const b[2][2],
                                 unsigned rows, unsigned cols, unsigned part = 0, unsigned parts = 1) noexcept;
uint64_t spectrum_dot_tail_bytes(const spectrum_plan &) noexcept;
void spectrum_dot_tail(const spectrum_plan &, const void *tables, const exec &e, core::limb *r, size_t rn, void *a,
                       size_t terms, bool ring = false) noexcept;
void spectrum_dot(const spectrum_plan &, const void *tables, const exec &e, core::limb *r, size_t rn, void *a0,
                  const void *b0, void *a1, const void *b1, size_t terms, bool consume = false, bool ring = false) noexcept;

// True if the shape runs the use (the query's admission); deficit: the limbs it folds (0: none).
bool spectrum_admits(core::pq16_shape, const spectrum_use &, uint64_t &deficit) noexcept;

// The tables, prepared into `f` (one take of table_bytes; NTT48's towers on the plan's ranks of team); execution only
// reads them. The handle is the kind's (core::pq16::Tables, NTT48's).
const void *spectrum_tables(const spectrum_plan &, frame &f, team_view team = {}) noexcept;

// spec (spectrum_bytes of storage) = b's spectrum, bn <= the plan's largest queried bn (ntt48: the plan's bn); on the
// plan's ranks of e.team, its scratch from e.stack (forward_bytes, rewound).
void spectrum_forward(const spectrum_plan &, const void *tables, const exec &e, void *spec, const core::limb *b,
                      size_t bn) noexcept;

// One of the queried uses (or one the plan admits): r as spectrum_mode says, b's spectrum in spec (unchanged), b its
// limbs (a fold's short products read them); the scratch from e.stack (at most apply_bytes, rewound). r overlaps no
// operand. tu: the query's. spare, spare_room: a's buffer (64-byte aligned) the application may overwrite; a middle
// use's ring result or fold assembly in it where it holds them (spectrum_use_bytes with the same room).
void spectrum_apply(const spectrum_plan &, const void *tables, const exec &e, core::limb *r, const core::limb *a,
                    size_t an, const void *spec, const core::limb *b, size_t bn, spectrum_mode mode,
                    const tuning &tu = default_tuning(), core::limb *spare = nullptr, size_t spare_room = 0,
                    size_t actual_an = 0) noexcept;
// What one application of a use takes with a's spare of spare_room limbs (apply_bytes is the plan's largest without).
uint64_t spectrum_use_bytes(const spectrum_plan &, const spectrum_use &, size_t spare_room,
                            const tuning &tu = default_tuning()) noexcept;

// What the plan's products run (mul_describe's terms: PQ16 fold, its ring, its width).
mul_info spectrum_describe(const spectrum_plan &) noexcept;

}  // namespace sbn4::plan
