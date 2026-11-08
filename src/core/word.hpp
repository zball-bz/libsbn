// SPDX-License-Identifier: LGPL-3.0-or-later
// S-tier word kernels (contract 03): output and every temporary are the caller's
// (the stack only), nothing allocates, nothing fails. Declared ranges, stack bounds,
// permissions and guarantees are data in spec/entries.json (generated: gen/entries.hpp).
//
// Linear kernels are chunkable: each takes a carry in and returns the carry out, so a
// call on [0, n) equals the calls on [0, k) and [k, n) chained through the carry.
#pragma once
#include "common/check.hpp"
#include "common/overlap.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

extern "C" {
// GNU MP 6.3.0 derived (src/core/x86_64/IMPORTS.json). Counts are >= 1.
uint64_t sbn4_add_nc(uint64_t *, const uint64_t *, const uint64_t *, long, uint64_t);
uint64_t sbn4_sub_nc(uint64_t *, const uint64_t *, const uint64_t *, long, uint64_t);
uint64_t sbn4_mul_1c(uint64_t *, const uint64_t *, long, uint64_t, uint64_t);
uint64_t sbn4_mul_1(uint64_t *, const uint64_t *, long, uint64_t);
uint64_t sbn4_addmul_1(uint64_t *, const uint64_t *, long, uint64_t);
uint64_t sbn4_submul_1(uint64_t *, const uint64_t *, long, uint64_t);
uint64_t sbn4_addmul_2(uint64_t *, const uint64_t *, long, const uint64_t *);
// libsbn's own fixed kernels (v3 ports).
void sbn4_mul_basecase_le16(uint64_t *, const uint64_t *, uint64_t, const uint64_t *, uint64_t);
void sbn4_mul_rows_5(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mul_rows_6(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mul_rows_7(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
void sbn4_mul_rows_8(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
}

namespace sbn4::core {

using limb = uint64_t;

// r = a + b + carry_in (carry_in <= 1); returns the carry out. r may equal a or b.
inline limb add_n(limb *r, const limb *a, const limb *b, size_t n, limb carry_in = 0) noexcept {
    SBN4_REQUIRE(carry_in <= 1, "add_n carry_in <= 1");
    SBN4_REQUIRE(in_place_or_disjoint(r, a, n) && in_place_or_disjoint(r, b, n), "add_n: r is a or b, or apart from them");
    return n ? sbn4_add_nc(r, a, b, long(n), carry_in) : carry_in;
}

// r = a - b - borrow_in (borrow_in <= 1); returns the borrow out. r may equal a or b.
inline limb sub_n(limb *r, const limb *a, const limb *b, size_t n, limb borrow_in = 0) noexcept {
    SBN4_REQUIRE(borrow_in <= 1, "sub_n borrow_in <= 1");
    SBN4_REQUIRE(in_place_or_disjoint(r, a, n) && in_place_or_disjoint(r, b, n), "sub_n: r is a or b, or apart from them");
    return n ? sbn4_sub_nc(r, a, b, long(n), borrow_in) : borrow_in;
}

// r = a * b + carry_in; returns the high limb. r may equal a.
inline limb mul_1(limb *r, const limb *a, size_t n, limb b, limb carry_in = 0) noexcept {
    SBN4_REQUIRE(in_place_or_disjoint(r, a, n), "mul_1: r is a, or apart from it");
    return n ? sbn4_mul_1c(r, a, long(n), b, carry_in) : carry_in;
}

// r += c with carry propagation over n limbs; returns the carry out.
inline limb add_1(limb *r, size_t n, limb c) noexcept {
    for (size_t i = 0; i < n && c; ++i) {
        const limb t = r[i] + c;
        c = t < c;
        r[i] = t;
    }
    return c;
}

// r -= c with borrow propagation over n limbs; returns the borrow out.
inline limb sub_1(limb *r, size_t n, limb c) noexcept {
    for (size_t i = 0; i < n && c; ++i) {
        const limb t = r[i];
        r[i] = t - c;
        c = t < c;
    }
    return c;
}

// r = r + a * b + carry_in; returns the high limb (no overflow: r + a*b + c < B^(n+1)).
// r must not overlap a.
inline limb addmul_1(limb *r, const limb *a, size_t n, limb b, limb carry_in = 0) noexcept {
    SBN4_REQUIRE(disjoint_limbs(r, n, a, n), "addmul_1: r apart from a");
    if (!n) return carry_in;
    const limb c = carry_in ? add_1(r, n, carry_in) : 0;
    return sbn4_addmul_1(r, a, long(n), b) + c;
}

// r = r - a * b - borrow_in; returns the borrow limb, so that the true value is
// r - borrow * B^n. r must not overlap a.
inline limb submul_1(limb *r, const limb *a, size_t n, limb b, limb borrow_in = 0) noexcept {
    SBN4_REQUIRE(disjoint_limbs(r, n, a, n), "submul_1: r apart from a");
    if (!n) return borrow_in;
    const limb c = borrow_in ? sub_1(r, n, borrow_in) : 0;
    return sbn4_submul_1(r, a, long(n), b) + c;
}

// r[0 .. n+2) = r[0 .. n) + a * (b[0] + b[1] B), writing r[0 .. n] and returning the
// limb for r[n+1] (GMP's mpn_addmul_2: r[n] is written, not read). n >= 2.
// r must not overlap a or b.
inline limb addmul_2(limb *r, const limb *a, size_t n, const limb *b) noexcept {
    SBN4_REQUIRE(n >= 2, "addmul_2 n >= 2");
    SBN4_REQUIRE(disjoint_limbs(r, n + 1, a, n) && disjoint_limbs(r, n + 1, b, 2), "addmul_2: r apart from a and b");
    return sbn4_addmul_2(r, a, long(n), b);
}

// Output capacity of a product (contract 01: O(1), inline).
constexpr size_t mul_need(size_t an, size_t bn) noexcept { return an + bn; }

// The products and squares of at most 8 limbs: r = a * b for 8 >= an >= bn >= 1 at
// mul_small[small_index(an, bn)](r, a, b, bn) (the longer operand first; the slots bn > an are
// empty): an <= 4 one L0 register-column kernel per shape (bn ignored), 5..8 one row kernel per
// an looped over bn; r = a^2 for 1 <= n <= 8 at sqr_fixed[n - 1] (the square kernels of
// sqr_basecase). r must not overlap a or b; a may equal b.
using mul_small_fn = void (*)(limb *, const limb *, const limb *, size_t);
using sqr_fixed_fn = void (*)(limb *, const limb *);
constexpr size_t small_index(size_t an, size_t bn) noexcept { return (an - 1) * 8 + bn - 1; }
extern const std::array<mul_small_fn, 64> mul_small;
extern const std::array<sqr_fixed_fn, 8> sqr_fixed;

// r[0 .. an+bn) = a * b for an, bn >= 1, any order. r must not overlap a or b.
void mul_basecase(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept;

// r[0 .. 2n) = a^2 for n >= 1. r must not overlap a.
void sqr_basecase(limb *r, const limb *a, size_t n) noexcept;

// The middle product (docs/design/mulmid.md) for an >= bn >= 1: r[0 .. an-bn+1) = floor(a*b / B^(bn-1)) + c
// mod B^(an-bn+1), c = -1 or 0 (0 for bn <= 3): every row of b over the window and two guard limbs below it
// (docs/proofs/mulmid-error.md), for a window of up to 8 limbs from bn = 3 in registers (src/core/x86_64/mulmid_rows.S),
// else up to an = 16 by the whole product and its window (exact), else in memory. Work bn (an-bn+3). r must not
// overlap a or b.
void mulmid_basecase(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept;

}  // namespace sbn4::core
