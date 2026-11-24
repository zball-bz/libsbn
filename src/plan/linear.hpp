// SPDX-License-Identifier: LGPL-3.0-or-later
// Linear passes on a team (exec_copy's rule, plan/exec.hpp): sums, differences, complements and shifts of long limb
// vectors from exec_copy_min limbs on the first exec_copy_width ranks of e's team, each rank a contiguous part of whole
// cache lines, else on the caller. A sum's carries between the parts then on the caller, each stopping at its part's
// first limb that does not overflow (a part's sum plus a carry in stays below 2 B^len: one carry out of each part at
// most). Moved from plan/gcd.cpp (2026-11-01: on the caller alone they took 104 of the NTT48 dots' 718 ms in a 4M-limb
// GCD on 8 ranks), shared with the binary-splitting library's merges (2026-11-02).
#pragma once
#include "core/word.hpp"
#include "team/exec.hpp"

namespace sbn4::plan {

using core::limb;

// r[0 .. rn) += b[0 .. bn) (bn <= rn, apart): the carry out.
limb exec_add_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept;
// r[0 .. rn) -= b[0 .. bn) (bn <= rn, apart): the borrow out.
limb exec_sub_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept;
// r[0 .. n) = b[0 .. n) - r[0 .. n) (apart): the borrow out.
limb exec_rsub_on(const exec &e, limb *r, const limb *b, size_t n) noexcept;
// d[0 .. n) = ~s[0 .. n) (apart, or in place with d == s).
void exec_complement_on(const exec &e, limb *d, const limb *s, size_t n) noexcept;
// r[0 .. n) = a[0 .. n) << bits (0 < bits < 64; apart): the bits shifted out of the top.
limb exec_lshift_on(const exec &e, limb *r, const limb *a, size_t n, unsigned bits) noexcept;
// r[0 .. n) <<= bits in place (0 < bits < 64): the bits shifted out of the top.
limb exec_lshift_inplace_on(const exec &e, limb *r, size_t n, unsigned bits) noexcept;
// r[0 .. rn) += b[0 .. bn) << bits (0 < bits < 64; bn + 1 <= rn, apart): the carry out of rn.
limb exec_add_lshift_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn, unsigned bits) noexcept;

}  // namespace sbn4::plan
