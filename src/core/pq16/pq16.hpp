// SPDX-License-Identifier: LGPL-3.0-or-later
// M-tier PQ16 products (contract 03): the double-precision complex FFT with 16..20-bit
// digits, ported from libsbn v3 (linear products, one worker). The caller supplies the
// scratch, sized by pq16_scratch_bytes (closed form), and the shape's tables, prepared
// once into the tables segment by pq16_prepare. Nothing allocates; nothing fails.
// Correctness: worst-case empirical (contract 03), evidence in docs/proofs/pq16-envelope.md.
#pragma once
#include "common/frame.hpp"
#include "core/pq16/kernels.hpp"
#include "core/word.hpp"
#include "team/team.hpp"

namespace sbn4::core {

namespace pq16 {
// v3's fitted cost model (offline use: rule generation and its report).
double native_cost_of(Shape, size_t an, size_t bn) noexcept;
}

using pq16_shape = pq16::Shape;
using pq16_family = pq16::Family;

// True if the shape runs a linear an x bn product within its numerical envelope.
bool pq16_supported(pq16_shape, size_t an, size_t bn) noexcept;

// True if the code runs the shape for an x bn at all, admitted or not. Offline only: envelope
// and codec studies (bench/ndjson/pq16shape.cpp), never the runtime path.
bool pq16_code_supported(pq16_shape, size_t an, size_t bn) noexcept;

// The longest an with pq16_code_supported(shape, an, bn) (0: none): the codec's digit count and length caps in
// closed form (the blocked tier's chunk capacity; O(1)).
size_t pq16_linear_capacity(pq16_shape, size_t bn) noexcept;

// Bytes pq16_prepare takes from the tables frame for this shape (beyond the published,
// build-time root bank in .rodata).
size_t pq16_table_bytes(pq16_shape) noexcept;

// Builds the shape's tables in `tables` (the region's tables segment); immutable after.
const pq16::Tables *pq16_prepare(frame &tables, pq16_shape) noexcept;

// Caller scratch for one product: O(1) closed form, 64-byte aligned. one: a square (a == b, an == bn) or a stored
// spectrum's application, which take one spectrum, not two.
size_t pq16_scratch_bytes(pq16_shape, size_t an, size_t bn, bool one = false) noexcept;

// r[0 .. an+bn) = a * b; pq16_supported(shape, an, bn); r disjoint from a and b; a == b
// with an == bn is a square. scratch holds pq16_scratch_bytes bytes.
void mul_pq16(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &, void *scratch,
              size_t scratch_bytes) noexcept;

// The minus ring of a shape (folding, plan/fold.hpp): products mod 2^(64 r) - 1, r =
// nfull * bits / 32 limbs (2 nfull digits; the linear capacity in digits). PFA (16-bit
// unsigned) and CT (16-bit unsigned or balanced, 17..20-bit) shapes; right-angle shapes are
// negacyclic and have no minus ring.
constexpr size_t pq16_ring_limbs(pq16_shape s) noexcept { return size_t(s.nfull) * s.bits / 32; }

// True if the code runs the cyclic an x bn product on the shape (both operands at most a ring;
// v3's transform caps), admitted or not. The measured fold envelope decides what runs; this
// only bounds what the sweep may try.
bool pq16_cyclic_code_supported(pq16_shape, size_t an, size_t bn) noexcept;

// The totals an + bn of the products the shape's minus ring runs by folding (plan/fold.hpp):
// false if none, else every total in [lo, hi], each split evenly or with the longer operand
// reduced to the ring (measured: src/gen/znver5/pq16_fold.hpp, docs/proofs/pq16-envelope.md section 7).
bool pq16_fold_range(pq16_shape, uint64_t &lo, uint64_t &hi) noexcept;

// The longest short operand of a product by the shape's minus ring whose long operand is a full ring (reduced mod
// 2^(64 ring) - 1): the middle product's fold (plan/mulmid.cpp). false if none (measured: src/gen/znver5/pq16_rest.hpp,
// docs/proofs/pq16-envelope.md section 8).
bool pq16_ring_rest(pq16_shape, uint64_t &rest_hi) noexcept;

// Caller scratch for one cyclic product of the shape, 64-byte aligned (one: as pq16_scratch_bytes').
size_t pq16_cyclic_scratch_bytes(pq16_shape, bool one = false) noexcept;

// r[0 .. ring) = a * b mod (2^(64 ring) - 1), canonical (zero as zero, never all ones);
// pq16_cyclic_code_supported(shape, an, bn) within its envelope; r disjoint from b, and from a or equal to it (every
// path reads a in its forward transform before its emit writes r: the middle product's fold keeps x in V); a == b
// with an == bn is a square. The shape's tables are those of pq16_prepare.
void mul_pq16_cyclic(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &, void *scratch,
                     size_t scratch_bytes) noexcept;
// Where a ring product of two operands (not a square, not a stored spectrum's application) may write r inside its own
// scratch (mul_pq16_cyclic's or mul_pq16_cyclic_team's, the full quote): the second spectrum's place, which the CT and
// wide-codec paths read last in the pointwise product, before their emit; nullptr for the classic and PFA recipes, whose
// emit reads it.
limb *pq16_cyclic_out_in_scratch(pq16_shape, void *scratch) noexcept;

// Stored spectra (docs/design/spectrum.md; v3 forward_spectrum / apply_spectrum, one worker): b's forward transform in
// caller storage of pq16_spectrum_bytes, then any number of products a x b with it as the preserved operand, each
// bit-identical to mul_pq16 (linear: pq16_supported(shape, an, bn), r of an + bn limbs) or mul_pq16_cyclic (ring: the
// ring's admission for (an, bn), r of the ring's limbs) of the same shape. bn <= the ring's limbs (a balanced wide codec
// used linearly: below them). The storage is not changed by pq16_apply; scratch of pq16_apply_scratch_bytes. A ring's r
// may be a, as mul_pq16_cyclic's (and on a team).
size_t pq16_spectrum_bytes(pq16_shape) noexcept;
const double *pq16_spectrum_at(const void *storage) noexcept;
void pq16_forward(void *storage, const limb *b, size_t bn, const pq16::Tables &) noexcept;
size_t pq16_apply_scratch_bytes(pq16_shape, size_t an, size_t bn, bool ring) noexcept;
void pq16_apply(limb *r, const limb *a, size_t an, const void *storage, size_t bn, bool ring, const pq16::Tables &,
                void *scratch, size_t scratch_bytes) noexcept;
// The dot of two products on stored spectra (2026-10-31, docs/design/gcd.md: the HGCD's matrix products): r = a0 b0 +
// a1 b1 from four storages of pq16_forward (b0, b1 unchanged; a0, a1 too unless consume: then they are the work and
// hold no spectrum after), each pair's pointwise product summed before one inverse and emit; linear (r[0 .. rn), rn at
// least the longer pair's an + bn and at most the ring's limbs) or on the minus ring (r of the ring's limbs). terms: the
// shorter operand's limbs of the larger pair. pq16_dot_admits: the shape's measured worst error at most 0.125 (the
// sum's at most twice a product's, below the envelope's 0.25) and the summed coefficient within the emit's exact range
// (CT's narrow pack: at most 2^16 digit products). Scratch of pq16_dot_scratch_bytes (consume: no copies).
bool pq16_dot_admits(pq16_shape, size_t terms) noexcept;
// The dot on the minus ring (ring true: r = a0 b0 + a1 b1 mod B^c - 1, c the ring's limbs) of a's of at most an limbs
// and b's of at most bn (both at most c): within the linear envelope as pq16_dot_admits when an + bn <= c, else the
// shape's fold sweep (gen/pq16_fold.hpp: the total in its range, its worst error at most 0.125) and the emit's range.
bool pq16_dot_ring_admits(pq16_shape, size_t an, size_t bn) noexcept;
size_t pq16_dot_scratch_bytes(pq16_shape, bool consume = false) noexcept;
void pq16_dot(limb *r, size_t rn, void *a0, const void *b0, void *a1, const void *b1, size_t terms, bool ring,
              bool consume, const pq16::Tables &, void *scratch, size_t scratch_bytes) noexcept;
// The rows of a 2 x 2 matrix product by dots (rows 1 or 2; cols 2, or 1: a matrix times a vector): r[i][j] = a[i][0]
// b[0][j] + a[i][1] b[1][j] for i < rows, j < cols, each as pq16_dot of those two pairs (terms, ring the same; one
// admission covers them all) consuming a[i][j] (cols 1: a[i][0]; a[i][1] unchanged), b unchanged; the pointwise of all
// of them in one pass (each input's frequency group read once, libsbn v3's FFT matrix episode), then each one's inverse
// and emit. Scratch of pq16_dot_scratch_bytes(s, true).
void pq16_dot_rows(limb *const r[2][2], size_t rn, void *const a[2][2], const void *const b[2][2], unsigned rows,
                   unsigned cols, size_t terms, bool ring, const pq16::Tables &, void *scratch,
                   size_t scratch_bytes) noexcept;
// The two parts of pq16_dot_rows, for a team: the pointwise of the rows (each D_ij over a[i][j], its inverse leaves
// done; rows of different calls may run at once; part of parts: that share of the spectrum's frequencies, the parts
// at once), then the tail of each D_ij (the rest of the inverse and the emit into r, rn limbs or the ring's; scratch of
// pq16_dot_scratch_bytes(s, true); tails of different spectra at once).
void pq16_dot_rows_pointwise(void *const a[2][2], const void *const b[2][2], unsigned rows, unsigned cols,
                             const pq16::Tables &, unsigned part = 0, unsigned parts = 1) noexcept;
void pq16_dot_tail(limb *r, size_t rn, void *a, size_t terms, bool ring, const pq16::Tables &, void *scratch,
                   size_t scratch_bytes) noexcept;


// v3's candidate search over digit widths, radices and recipes (about 64 shapes priced by
// its fitted cost model). Offline only (contract 05): it feeds the generated rule table
// and the bh comparison, never the runtime path.
pq16_shape pq16_search(size_t an, size_t bn, bool square) noexcept;

// The same search, reporting the winner's family (offline: the rule generator and its check).
pq16_family pq16_search_family(size_t an, size_t bn, bool square) noexcept;

// The smallest shape of a family for this size, O(1): what a rule does at run time.
pq16_shape pq16_shape_of(pq16_family, size_t an, size_t bn) noexcept;

// The product on the ranks of a team view of width 2, 4 or 8, called by its leader (team.hpp): the serial
// floating-point graph in phases (core/pq16/mt.hpp), bit-identical to mul_pq16. Scratch: pq16_team_scratch_bytes
// (with less, down to pq16_scratch_bytes, a slower split with a serial emit). False, with nothing written, when the
// shape or width has no split yet (the caller runs mul_pq16). The workers' stack: pq16_team_worker_stack_bytes.
size_t pq16_team_scratch_bytes(pq16_shape, size_t an, size_t bn, unsigned width, bool one = false) noexcept;
// The stack a worker of a team product (linear or the minus ring) needs, its thread descriptor included (contract 02:
// the quote of the workers' stack). Measured on painted stacks (mul_team_gate, widths 2 and 4, linear products, rings
// and fold assemblies to 71468 limbs): 29,008 bytes at most; declared with margin.
inline constexpr size_t pq16_team_worker_stack_bytes = size_t(64) << 10;
bool mul_pq16_team(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &, void *scratch,
                   size_t scratch_bytes, team_view) noexcept;
// Test only (bench/runs/2026-10-22_mt/PLAN.md P1-0): the width split executed serially rank by rank and compared with
// mul_pq16's spectra after the forward transforms, the pointwise product and the inverse, and the products. 0 when
// all agree; bits 1, 2, 4, 8 name the mismatching stages, 16 no split. r receives the product (cyclic: the ring's,
// before mul_pq16_cyclic's canonical zero). `mode` (as pq16_team_mode's) is taken where it applies, 0 the default.
size_t pq16_mt_check_bytes(pq16_shape, size_t an, size_t bn) noexcept;
// The split a team product (cyclic: the minus ring) of `width` takes with `scratch_bytes` of scratch: 0 none, 1
// quarters, 2 shared (the stage-0 split interleaved), 3 rows (runs of every sub-block, the parallel emit;
// core/pq16/mt.hpp). The mode depends on the shape, the width and the scratch only (an, bn are not read; the quote
// of two operands; one: of a square or a stored spectrum). No allocation; the scratch is used as the product's frame
// would be, not read.
unsigned pq16_team_mode(const pq16::Tables &, size_t an, size_t bn, void *scratch, size_t scratch_bytes,
                        unsigned width, bool cyclic = false, bool one = false) noexcept;
unsigned pq16_mt_check(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &, void *scratch,
                       size_t scratch_bytes, unsigned width, unsigned mode = 0, bool cyclic = false) noexcept;
// The minus ring (mul_pq16_cyclic's product) on a team, for the wide-codec CT shapes the team splits; false, with
// nothing written, otherwise. Scratch: pq16_cyclic_team_scratch_bytes (with less, down to pq16_cyclic_scratch_bytes, a
// slower split with a serial emit).
size_t pq16_cyclic_team_scratch_bytes(pq16_shape, unsigned width, bool one = false) noexcept;
// Whether the shape's products and minus ring split on a team of `width` given the team scratch quote: what
// pq16_team_mode reports nonzero for, from the shape alone (no tables).
bool pq16_team_splits(pq16_shape, unsigned width) noexcept;
// The cheapest admitted wide-codec CT shape (radix 1, 3, 5, 7; by the W1 cost model) that holds an x bn linearly and
// splits on `width` (branch mt-plan: what a team route takes where the W1 route's shape has no split); nfull 0 when
// none does.
pq16_shape pq16_team_shape(size_t an, size_t bn, unsigned width) noexcept;
bool mul_pq16_cyclic_team(limb *r, const limb *a, size_t an, const limb *b, size_t bn, const pq16::Tables &,
                          void *scratch, size_t scratch_bytes, team_view) noexcept;
// Stored spectra on a team (docs/design/spectrum.md): pq16_forward and pq16_apply on the ranks of a team view of width
// 2, 4 or 8 (called by its leader) for the shapes the team splits, bit-identical to them; false, with nothing written,
// otherwise (the caller runs the serial one). Scratch: the forward pq16_forward_team_scratch_bytes (0: the shape has
// no team forward), an application pq16_apply_team_scratch_bytes.
bool pq16_forward_team(void *storage, const limb *b, size_t bn, const pq16::Tables &, void *scratch, size_t scratch_bytes,
                       team_view) noexcept;
size_t pq16_forward_team_scratch_bytes(pq16_shape, unsigned width) noexcept;
size_t pq16_apply_team_scratch_bytes(pq16_shape, size_t an, size_t bn, bool ring, unsigned width) noexcept;
bool pq16_apply_team(limb *r, const limb *a, size_t an, const void *storage, size_t bn, bool ring, const pq16::Tables &,
                     void *scratch, size_t scratch_bytes, team_view) noexcept;
}  // namespace sbn4::core
