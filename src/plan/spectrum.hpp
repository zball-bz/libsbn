// SPDX-License-Identifier: LGPL-3.0-or-later
// Products with one operand stored as its spectrum (docs/design/spectrum.md; owner 2026-10-26: "make a proper
// spectrum(transform) API ... reference y-cruncher"): the operand's forward transform once, then any number of products
// with it as the preserved operand, linear or on the transform's minus ring. The PQ16 tier (core/pq16.hpp pq16_forward,
// pq16_apply: each product bit-identical to mul_pq16 / mul_pq16_cyclic of the same shape). Contract 05: the query is pure
// and quotes exactly; forward and apply never fail. Callers inside the library (the fp ladders, plan/fp.cpp).
#pragma once
#include "plan/mul.hpp"

namespace sbn4::plan {

enum class spectrum_kind : uint8_t { pq16 = 1 };

// A product the transform must run: a (an limbs) times the stored b (bn limbs), linear (the whole product, an + bn <=
// the ring) or on the ring (mod B^L - 1, an, bn <= L).
struct spectrum_use {
    uint64_t an, bn;
    bool ring;
};

// The plan value (contract 05: typed, fixed size, every byte defined).
struct spectrum_plan {
    uint64_t ring;             // L: the ring's limbs
    uint64_t spectrum_bytes;   // one stored spectrum's storage (its page placement included)
    uint64_t table_bytes;      // the shape's tables (pq16_prepare), one take
    uint64_t apply_bytes;      // the frame one application takes at most over the queried uses, alignment included
    uint32_t nfull, branch;
    uint8_t radix, recipe, bits, balanced;
    uint8_t kind;              // spectrum_kind
    uint8_t reserved[3];
};
static_assert(sizeof(spectrum_plan) == 48 && std::is_trivially_copyable_v<spectrum_plan> &&
              std::has_unique_object_representations_v<spectrum_plan>);

constexpr core::pq16_shape spectrum_shape(const spectrum_plan &p) noexcept {
    return {p.nfull, p.branch, p.radix, false, core::pq16::Recipe(p.recipe), p.bits, p.balanced != 0};
}

// The admitted PQ16 shape (the measured envelope, gen/pq16_envelope.hpp) of the fewest points whose ring holds at least
// `ring` limbs and admits every use (linear: pq16_supported; ring: the ring's admission, the fold range above the ring),
// among those of equal points the cheapest by the cost model; unsupported when none does. Pure, O(admitted shapes).
status spectrum_query(uint64_t ring, const spectrum_use *uses, unsigned nuses, spectrum_plan &) noexcept;

// True if the shape runs the use (the query's admission).
bool spectrum_admits(core::pq16_shape, const spectrum_use &) noexcept;

// What the plan's products run (mul_describe's terms: PQ16 fold, its ring, width 1).
mul_info spectrum_describe(const spectrum_plan &) noexcept;

// The tables, prepared into `f` (one take of table_bytes); execution only reads them.
const core::pq16::Tables *spectrum_tables(const spectrum_plan &, frame &f) noexcept;

// spec (spectrum_bytes of storage) = b's spectrum, bn <= the plan's largest queried bn.
void spectrum_forward(const spectrum_plan &, const core::pq16::Tables *, void *spec, const core::limb *b, size_t bn) noexcept;

// r = a * b (linear: an + bn limbs) or a * b mod (B^L - 1) (ring: L limbs), b's spectrum in spec (unchanged): one of the
// queried uses (or one the plan admits); the scratch from e.stack (apply_bytes, rewound).
void spectrum_apply(const spectrum_plan &, const core::pq16::Tables *, const exec &e, core::limb *r, const core::limb *a,
                    size_t an, const void *spec, size_t bn, bool ring) noexcept;

}  // namespace sbn4::plan
