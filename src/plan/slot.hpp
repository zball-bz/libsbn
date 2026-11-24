// SPDX-License-Identifier: LGPL-3.0-or-later
// Product slots (contract 05: the query quotes exactly, execution never fails) for the composites whose products are
// known at plan time only by a bound of their shapes: the GCD's recursion (plan/gcd_engine.inc), the binary-splitting trees
// (series/engine/product.cpp). A slot is a product site's shape bound and the need of that shape's route under the call's rule,
// enveloped over the smaller shapes the site can run: mul_need_of is not monotone in the shape (131072 x 65539 takes
// NTT48's 4.3 MB, 98305 x 49151 PQ16's 7.4 MB). A product at the site runs as it is where its own need is within the
// slot's or the frame has its room (the speed alone depends on it), else at the slot's shape on zero-padded operands:
// copies the slot holds (slot_product, slot_bytes), or the operands' own rooms where the caller owns them
// (slot_product_in_rooms, slot_room_bytes; no copies).
#pragma once
#include "plan/mul.hpp"

namespace sbn4::plan {

// A product site: its shape bound (an x bn, either order) and the need of that shape's route; where its products may
// run as dots (the GCD's engine::dot_room: a composition's or an adjustment's), their room, else 0.
struct slot {
    size_t an = 0, bn = 0;
    mul_need need{};
    uint64_t dot = 0;
};

// From slot_envelope_min limbs (an + bn) a slot's need is the most of its bound's and of the shapes down to a quarter
// of it on either side, by eighths; a product of a larger need ran at the bound on padded copies, 1.8-10x its area (11 %
// of the GCD at 262144-524288 limbs, 2026-10-31). Below, the GCDs to 65536 limbs padded none.
inline constexpr size_t slot_envelope_min = 32768;

constexpr uint64_t slot_limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(core::limb)) : 0; }

slot slot_of(size_t an, size_t bn, const mul_rule &) noexcept;

// What a slot takes: the bound's need and the zero-padded copies of its operands (slot_product).
uint64_t slot_bytes(const slot &) noexcept;
// What a slot takes when its operands are padded in their rooms (slot_product_in_rooms): the bound's need.
inline uint64_t slot_room_bytes(const slot &s) noexcept { return s.need.frame; }

// r[0 .. an + bn) = a b, an <= s.an, bn <= s.bn; r has room for s.an + s.bn limbs (the padded shape's product); the
// rest of the room above an + bn is unspecified.
void slot_product(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                  const slot &s, const mul_rule &) noexcept;
// The same with a and b padded in their own rooms (a[an .. s.an) and b[bn .. s.bn) set to zero where the slot's shape
// runs; their values unchanged). a and b distinct; r has room for s.an + s.bn limbs.
void slot_product_in_rooms(const exec &e, core::limb *r, core::limb *a, size_t an, core::limb *b, size_t bn,
                           const slot &s, const mul_rule &) noexcept;
// Whether the product an x bn at the site runs as it is (no padding): its need within the slot's, or the frame's room.
bool slot_runs_as_is(const exec &e, size_t an, size_t bn, const slot &s, const mul_rule &) noexcept;

// r[0 .. an + bn) = a b by blocks of the longer operand as long as the shorter (each block's shape within s), for a
// long quotient times a cofactor whose lengths add up to the pair's: r has room for an + bn + 1 limbs.
void slot_product_blocks(const exec &e, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn,
                         const slot &s, const mul_rule &) noexcept;

}  // namespace sbn4::plan
