// SPDX-License-Identifier: LGPL-3.0-or-later
// An fp estimate's verdict and residue (docs/design/div.md section 1, docs/design/sqrt.md), shared by the integer
// quotient (plan/div.hpp) and root (plan/sqrt.hpp). The verdict: the estimate one guard limb below the integer grid decides
// the floor unless its guard limb is within guard_margin of a grid point. The residue: X = (W - u v) mod M for an estimate
// u of a quotient (v the divisor) or of a root (v = u), on the product its plan names: low, M = B^L (plan/fold.hpp mullo;
// a square when u is v); ring, M = B^L - 1 on a PQ16 shape's ring with v's spectrum stored once (plan/spectrum.hpp), or
// for a square plan the shape's cyclic square (core::mul_pq16_cyclic: two transforms, nothing stored); ntt48_ring,
// M = B^L - 1 on an NTT48 Flat ring (plan/ntt48.hpp, where no PQ16 shape holds it; a square plan's square). The caller
// picks L and the kind (its own rule; a ring holds L >= max(un, vn) limbs) and settles the sign. Temporaries from
// e.stack, rewound before return; the _bytes functions quote them.
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "team/exec.hpp"
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"

namespace sbn4::plan {

// The fp entries' leps for an estimate one guard limb below the integer grid (their grid L2 = floor((leps - 2) / 64) =
// -1: within 4 / B), and the guard limb's margin (the callers' error, truncation to the grid included: at most 9 / B,
// docs/proofs/exact-integer.md#guard: 4 single, 8 by blocks' high products, within (-6 - 4 B^-(s+2), 4) by full ones).
inline constexpr core::limb guard_margin = 16;
inline constexpr int64_t guard_leps = -62;

// dst[0 .. n) = the limbs of an fp result (z, o) at grids g .. g + n (zero outside z); with e, its copies on e's team
// (exec_copy).
void grid_limbs(core::limb *dst, size_t n, const core::limb *z, const fp::fxr &o, int64_t g) noexcept;
void grid_limbs(const exec &e, core::limb *dst, size_t n, const core::limb *z, const fp::fxr &o, int64_t g) noexcept;
// The same in place: z (of n limbs' room) already at grid g (an fp result's lowest limb sits at its e - len whatever
// top zeros it trimmed): the limbs above its length zeroed.
void grid_in_place(const exec &e, core::limb *z, size_t n, const fp::fxr &o, int64_t g) noexcept;

// The verdict on an estimate Qe[0 .. m + 2) (Qe[0] the guard limb, the integer part above it, its top limb free for a
// carry): true when the guard limb decides the floor (the integer part); else Qe's integer part becomes the nearest
// integer.
bool guard_settle(core::limb *Qe, size_t m) noexcept;

enum class residue_kind : uint8_t { low = 0, ring = 1, ntt48_ring = 2 };

// The residue's plan value (part of the callers' plans: typed, fixed size, every byte defined).
struct residue_plan {
    uint64_t ring;            // L: the modulus' limbs (low: B^L; a ring: the shape's ring)
    uint8_t kind;             // residue_kind
    uint8_t square;           // the rings: u is v (un = vn), the product a square
    uint8_t stored;           // ntt48_ring (not a square): v's spectrum stored once in prepare
    uint8_t reserved;
    uint32_t low;             // a ring shorter than v: the residue mod B^low (B^ring - 1) (residue_split); else 0
    spectrum_plan sp;         // ring: the spectrum plan
    ntt48_plan nt;            // ntt48_ring: the Flat ring
};
static_assert(std::is_trivially_copyable_v<residue_plan>);
SBN4_PLAN_SHAPE(residue_plan, plan_bytes_composite);

// The residue's limbs: the ring's, and the low ones of a split ring.
constexpr uint64_t residue_limbs(const residue_plan &p) noexcept { return p.ring + p.low; }

// The low product on L limbs.
void residue_low(residue_plan &, size_t L) noexcept;
// A PQ16 ring of at least max(un, vn) limbs for un x vn where a shape runs it; false (the plan untouched) where none.
// square: residue_of's u is v (un = vn). threads: the team's ranks the products may use; from residue_team_min limbs
// un + vn the ring then runs on the width rule's ranks (team_width_for) on a shape that splits there (spectrum_query's
// width) where one holds it (a square's always takes the team in residue_of).
// residue_team_min (bench/runs/2026-10-30_divmt/ratio1.tsv, ratio2.tsv: div blocks, the serial shape against the team's):
// the cheapest shape is often a PFA one no team splits; nb 16384 0.57-0.62 on 8 and 16 ranks, nb 4096 0.75-1.03, nb 1024
// (1.5K limbs) 1.04-1.07.
inline constexpr size_t residue_team_min = 4096;
bool residue_ring(residue_plan &, size_t un, size_t vn, const tuning &tu, bool square = false, unsigned threads = 1) noexcept;
// An NTT48 Flat ring of at least max(un, vn) limbs, of the primes whose ring costs least on `threads` ranks (its
// transform work by the prime count's measured unit cost, over the ranks whole primes per rank give it; with the L tier
// rule's primes alone the ring doubled at some lengths); false where none. square as residue_ring's.
// The NTT48 Flat rings of at least max(un, vn) limbs for un x vn, one per prime count 4..10 (contract 05 "一次规划": the
// full ring and its split weigh the same candidates; one call plans them once and hands them to both).
struct ntt48_rings {
    bool ok[11];
    ntt48_plan q[11];
};
void ntt48_rings_of(ntt48_rings &out, size_t un, size_t vn, bool square, unsigned threads) noexcept;
bool residue_ntt48_ring(residue_plan &, size_t un, size_t vn, bool square = false, unsigned threads = 1,
                        const ntt48_rings *rings = nullptr) noexcept;
// A ring of c < vn limbs (v folded onto it once, mod B^c - 1) and the low k = vn + 1 - c limbs (W's less the mullo of u
// and v), joined by fold_bnm1: the residue mod B^k (B^c - 1), c + k > vn (owner 2026-10-30 "台阶吧": a ring that must
// hold v doubles at each of its capacities). The rings: each prime count's NTT48 ring one row below the one holding v,
// k at most c / 2. Replaces p (an NTT48 ring, not a square) where one costs less by the rings' measured model
// (ntt48_ring_cost; the mullo at the NTT48 ring holding 2k). force: the cheapest split, whatever the full ring's cost.
// Measured (bench/runs/2026-10-30_divmt/splitab1.tsv, residue_of of (nb/2 + 2) x nb, 101K-623K): against the full ring
// geomean 0.940 on one rank, 0.857 on 8 (0.61-0.74 at 193571, 370728-440871), 0.915 on 16. A PQ16 ring split this way
// never runs on these shapes: PQ16's rings wrap only to 1.5 c, so u above c / 2 (two blocks of nb / 2) is not admitted.
bool residue_split(residue_plan &p, size_t un, size_t vn, unsigned threads, bool force = false,
                   const ntt48_rings *rings = nullptr) noexcept;

// What the engine holds while its uses run (tables, v's spectrum), what preparing it takes on top (the forward), and
// what one residue_of takes (P, the product's frame; square: u is v), alignment included.
uint64_t residue_hold_bytes(const residue_plan &) noexcept;
uint64_t residue_prepare_bytes(const residue_plan &) noexcept;
uint64_t residue_step_bytes(const residue_plan &, size_t un, size_t vn, const mul_rule &, bool square = false) noexcept;

// The engine of one plan for one v: its tables and v's spectrum (a ring, not a square) on e.stack (the caller's scope
// keeps them).
struct residue_engine {
    residue_kind kind;
    bool square;
    size_t L;                 // the residue's limbs (c + k for a split ring)
    const spectrum_plan *sp;
    const void *tab;
    void *vs;
    const ntt48_plan *nt;
    size_t c, k;              // a split ring: its limbs and the low ones (k = 0: none)
    const core::limb *vf;     // a split ring: v mod (B^c - 1)
};
residue_engine residue_prepare(const residue_plan &, const exec &e, const core::limb *v, size_t vn) noexcept;

// X[0 .. L) = (W - u v) mod M, canonical (M = B^L, resp. B^L - 1: zero as zero; a split ring B^k (B^c - 1), in [0, M)):
// W of wn limbs, u of un limbs (un <= L on a ring), v of vn limbs (the engine's v). A square when u is v (un = vn); a
// square plan's engine requires it.
void residue_of(const residue_engine &, const exec &e, core::limb *X, const core::limb *W, size_t wn, const core::limb *u,
                size_t un, const core::limb *v, size_t vn, const mul_rule &, const tuning &tu) noexcept;

}  // namespace sbn4::plan
