// SPDX-License-Identifier: LGPL-3.0-or-later
// Hensel (2-adic) division on the products (docs/design/div.md, divexact's low half): b^-1 mod B^m by Newton's
// x (2 - b x) on short products (plan/fold.hpp mullo) from the schoolbook's base (core/bdiv.hpp), and q = a / b mod B^h
// by the Karp-Markstein step on half of it: x = b^-1 mod B^h1 (h1 = ceil(h / 2)), q0 = a x mod B^h1, then the next h - h1
// limbs from (a - q0 b) / B^h1 times x. b odd; only the low limbs of a and b take part. Temporaries from ex.stack (rewound
// before return; the _bytes functions quote them), products on ex.team under the rule. Own code.
#pragma once
#include "plan/exec.hpp"
#include "plan/mul.hpp"

namespace sbn4::plan {

// At most this many limbs: the schoolbook (h min(h, bn) word products) instead of Newton (probe hensel, pinned clock:
// the schoolbook ahead to 32 limbs, 1.19x behind at 45, 2.6x at 128; Newton's base 24..64 within 1-3 %).
inline constexpr size_t bdiv_school_max = 32;
// A divisor of at most this many limbs: the schoolbook at any length (linear, h bn word products; Newton's products
// cost O(M(h)) whatever bn. Not timed against Newton: div's dispatch gives halves no divisor this short).
inline constexpr size_t bdiv_school_bn = 16;

// x[0 .. m) = b^-1 mod B^m: b[0 .. bn) odd, bn >= 1 (limbs from m on ignored); x disjoint from b.
uint64_t binvert_bytes(size_t m, size_t bn, const mul_rule &, size_t school_max = bdiv_school_max) noexcept;
void binvert(const exec &, core::limb *x, const core::limb *b, size_t bn, size_t m, const mul_rule &,
             size_t school_max = bdiv_school_max) noexcept;

// q[0 .. h) = a b^-1 mod B^h: a of h limbs, b[0 .. bn) odd, bn >= 1 (limbs from h on ignored); q disjoint from a and b.
uint64_t bdiv_q_bytes(size_t h, size_t bn, const mul_rule &, size_t school_max = bdiv_school_max) noexcept;
void bdiv_q(const exec &, core::limb *q, const core::limb *a, const core::limb *b, size_t bn, size_t h, const mul_rule &,
            size_t school_max = bdiv_school_max) noexcept;

}  // namespace sbn4::plan
