// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's exact engine (docs/design/bsplit.md sections 3.3, 3.4, 3.6; step 2): the values T, D,
// U of a node [a, b), every merge by the recipe's merge program (series/merge.hpp), leaves included (a leaf batch is
// the same merges with one-term right children), products by sbn4::mul on the exec (its team included), sums aligned
// by the exponents of two. The tree halves down to leaves of at most `leaf` terms; the plan (step 3) will choose
// splits, leaf batches, lifetimes, shared spectra and dot products on top of the same programs.
// Storage: out's values point at caller rooms of at least series_exact_room limbs; temporaries from e.stack, at most
// series_exact_bytes (an exact account of the same takes, products by their mul_query quotes).
#pragma once
#include "plan/exec.hpp"
#include "series/facts.hpp"
#include "series/merge.hpp"

namespace sbn4::series {

// The limbs a value of part x of [a, b) can need (series_bits plus the alignment slack of a sum).
uint64_t series_exact_room(const series_facts &, part x, uint64_t a, uint64_t b) noexcept;
// The frame series_exact takes from e.stack at most (the parts in need of [a, b), products on up to width ranks).
uint64_t series_exact_bytes(const series_facts &, uint64_t a, uint64_t b, unsigned need, uint64_t leaf,
                            unsigned width = 1) noexcept;
// out.t / .d / .u (as need says; their p with room, the rest untouched) = the node [a, b) (begin <= a < b).
void series_exact(const series_facts &, uint64_t a, uint64_t b, unsigned need, uint64_t leaf, const exec &e,
                  node_value &out) noexcept;

}  // namespace sbn4::series
