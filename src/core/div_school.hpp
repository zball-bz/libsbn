// SPDX-License-Identifier: LGPL-3.0-or-later
// Schoolbook division (docs/design/div.md, the block of one limb): each quotient limb by a 3/2 word division of the
// window's top three limbs by the divisor's top two with their precomputed reciprocal, then one submul_1 over the rest
// of the divisor and a rare add-back (N. Moller, T. Granlund, "Improved division by invariant integers", IEEE Trans.
// Computers 60 (2011), section 4 and algorithm 5; own code). Linear in the dividend for a fixed divisor.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sbn4::core {

using limb = uint64_t;

// The dividend goes through a buffer in chunks of this many limbs (the remainder carried between them).
inline constexpr size_t div_school_chunk = 256;
// The work div_school takes, in limbs: the normalized divisor and a chunk of the shifted dividend with the remainder.
constexpr size_t div_school_work(size_t dn) noexcept { return 2 * dn + div_school_chunk; }

// q = floor((R B^nn + N) / D) and R = that remainder: D = d[0 .. dn), dn >= 3, d[dn - 1] != 0; R = r[0 .. dn) < D
// (carried in; zero for a plain quotient); N = n[0 .. nn) (nn may be 0). Writes q[0 .. nn) and the remainder into r;
// q may not overlap n, d, r or work. work: div_school_work(dn) limbs.
void div_school(limb *q, limb *r, const limb *n, size_t nn, const limb *d, size_t dn, limb *work) noexcept;

}  // namespace sbn4::core
