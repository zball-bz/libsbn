// SPDX-License-Identifier: LGPL-3.0-or-later
// Division by a one- or two-limb divisor (docs/design/unbalanced.md step 6: the fp layer's short divisors,
// plan/fp_inv.cpp, fp_km.cpp).
// Linear: a 2/1 (one limb), resp. 3/2 (two limbs) division per quotient limb with the divisor's precomputed
// reciprocal (N. Moller, T. Granlund, "Improved division by invariant integers", IEEE Trans. Computers 60 (2011),
// algorithms 4, 5, 6). Below the dividend's own limbs (the zero tail: a reciprocal, or a short dividend's quotient)
// each quotient limb depends on the remainder only, so the tail runs as several independent chains, each started at
// its remainder r B^(jS) mod D (div_short_chains1, div_short_chains2).
#pragma once
#include <cstddef>
#include <cstdint>

namespace sbn4::core {

using limb = uint64_t;

// The zero tail runs in this many interleaved chains (one-limb divisor, two limbs) from this many limbs (below: one
// chain; the chains' start, B^S mod D and the jumps, costs about what the serial chain takes over these limbs).
inline constexpr size_t div_short_chains1 = 8, div_short_chains2 = 4, div_short_chains_min1 = 32, div_short_chains_min2 = 56;

// q = floor((R B^(nn + s) + N B^s) / D) and R = that remainder: D = d[0 .. dn), dn in {1, 2}, d[dn - 1] != 0;
// R = r[0 .. dn) < D (the remainder carried in; zero for a plain quotient); N = n[0 .. nn) (any limbs; nn may be 0).
// Writes q[0 .. nn + s) (q may not overlap n, d or r) and the remainder into r. Chunkable through r.
void div_short(limb *q, limb *r, const limb *n, size_t nn, size_t s, const limb *d, size_t dn) noexcept;

}  // namespace sbn4::core
