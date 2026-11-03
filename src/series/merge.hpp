// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's node values and merge programs (docs/design/bsplit.md sections 3.3, 3.4).
//
// A value is (-1)^neg m 2^e2 with m = p[0 .. n) (n = 0: zero; top limb nonzero): powers of two are exponents
// (constants' 2^e, a leaf's trailing zeros, binary series' scale), and a limited value keeps its top words only, the
// dropped ones counted in e2 (truncation edits the window, never moves data).
//
// A merge program says which products a node's outputs are sums of, written once and read by every executor (the exact
// tree, the precision-limited nodes, the block-tail merge, later the out-of-core one). For [a, m) o [m, b):
//   common: T = T_L D_R + U_L T_R     D = D_L D_R     U = U_L U_R   (D_R and U_L in two products each)
//   hyper:  T = T_L D_R + T_R         D = D_L D_R                   (U = 1; D_R in two products)
//   binary: T = T_L D_R 2^(stride (b - m)) + D_L T_R   D = D_L D_R  (D_R and D_L in two products each)
//   the block-tail merge N = T_b D_t + U_b N_t, D = D_b D_t is common's T and D with the tail on the right.
// A need mask (bit 0 T, 1 D, 2 U) selects the outputs; the inputs the children must supply follow from the products
// those outputs use (child_need): the root needs T and D, so the right spine never computes U.
#pragma once
#include "core/word.hpp"
#include "series/term.hpp"
#include <cstdint>

namespace sbn4::series {

using core::limb;

struct value {
    limb *p;
    uint64_t n;       // limbs of m
    int64_t e2;
    uint32_t neg;
    uint32_t reserved;
};
struct node_value {
    value t, d, u;
};

enum : unsigned { need_t = 1, need_d = 2, need_u = 4 };

// operands of a merge: the left child's T, D, U, the right child's
enum class operand : uint8_t { lt = 0, ld, lu, rt, rd, ru, none };

struct merge_product {
    operand a, b;
    uint8_t scaled;   // binary: this product times 2^(stride (b - m))
};
struct merge_output {
    int8_t prod[2];   // the products summed (-1: none)
    operand plus;     // an operand added as it is (hyper's T_R), or none
};
struct merge_program {
    merge_product prod[4];
    unsigned nprod;
    merge_output out[3];   // T, D, U
};

constexpr merge_program merge_program_of(recipe r) noexcept {
    using o = operand;
    switch (r) {
        case recipe::common:
            return {{{o::lt, o::rd, 0}, {o::lu, o::rt, 0}, {o::ld, o::rd, 0}, {o::lu, o::ru, 0}}, 4,
                    {{{0, 1}, o::none}, {{2, -1}, o::none}, {{3, -1}, o::none}}};
        case recipe::hyper:
            return {{{o::lt, o::rd, 0}, {o::ld, o::rd, 0}, {o::none, o::none, 0}, {o::none, o::none, 0}}, 2,
                    {{{0, -1}, o::rt}, {{1, -1}, o::none}, {{-1, -1}, o::none}}};
        case recipe::binary:
            return {{{o::lt, o::rd, 1}, {o::ld, o::rt, 0}, {o::ld, o::rd, 0}, {o::none, o::none, 0}}, 3,
                    {{{0, 1}, o::none}, {{2, -1}, o::none}, {{-1, -1}, o::none}}};
    }
    return {};
}

// The operands (bit i: operand i) the outputs in `need` read.
constexpr unsigned operands_read(const merge_program &m, unsigned need) noexcept {
    unsigned used = 0;
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &o = m.out[x];
        for (int8_t q : o.prod)
            if (q >= 0) used |= 1u << unsigned(m.prod[q].a) | 1u << unsigned(m.prod[q].b);
        if (o.plus != operand::none) used |= 1u << unsigned(o.plus);
    }
    return used;
}
// The need masks of the children for a parent's need.
constexpr unsigned child_need(const merge_program &m, unsigned need, bool right) noexcept {
    const unsigned used = operands_read(m, need) >> (right ? 3 : 0);
    return used & 7;
}

}  // namespace sbn4::series
