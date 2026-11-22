// SPDX-License-Identifier: LGPL-3.0-or-later
// Product slots (plan/slot.hpp).
#include "plan/slot.hpp"
#include "common/check.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

using core::limb;

slot slot_of(size_t an, size_t bn, const mul_rule &rule) noexcept {
    slot s;
    s.an = an, s.bn = bn;
    if (!an || !bn) return s;
    s.need = mul_need_of(an, bn, false, rule);
    // on a team, the workers' stack of any product's route: a smaller product needing more stack than the bound's route
    // (2^20 x 2^20 on 16 ranks: NTT48 Bailey's 64 KiB, the smaller ones' Flat 160 KiB) ran padded to the bound's shape
    // (2026-11-08: fp exp's lean step at 2^20 limbs on 16 ranks 14.1 s, against 3.0 s on 15)
    if (rule.threads > 1) s.need.stack = sbn4::algo::max<uint64_t>(s.need.stack, mul_worker_stack_max());
    if (an + bn >= slot_envelope_min)
        for (size_t i = 2; i <= 8; ++i)
            for (size_t j = 2; j <= 8; ++j)
                if (i < 8 || j < 8)
                    s.need = max_need(s.need, mul_need_of(sbn4::algo::max<size_t>(an * i / 8, 1), sbn4::algo::max<size_t>(bn * j / 8, 1),
                                                          false, rule));
    return s;
}

uint64_t slot_bytes(const slot &s) noexcept { return s.need.frame + slot_limbs_bytes(s.an) + slot_limbs_bytes(s.bn); }

bool slot_runs_as_is(const exec &e, size_t an, size_t bn, const slot &s, const mul_rule &rule) noexcept {
    const mul_need need = mul_need_of(an, bn, false, rule);
    return need.stack <= s.need.stack && (need.frame <= s.need.frame || need.frame <= e.stack.room(1));
}

void slot_product(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const slot &s,
                  const mul_rule &rule) noexcept {
    SBN4_INVARIANT(an <= s.an && bn <= s.bn, "slot: a product within its slot's shape");
    if (!an || !bn) {
        std::memset(r, 0, (an + bn) * sizeof(limb));
        return;
    }
    if (slot_runs_as_is(e, an, bn, s, rule)) return mul_by_rule(e, r, a, an, b, bn, false, rule);
    frame_scope scope(e.stack);
    limb *A = e.stack.take<limb>(s.an), *B = e.stack.take<limb>(s.bn);
    std::memcpy(A, a, an * sizeof(limb));
    std::memset(A + an, 0, (s.an - an) * sizeof(limb));
    std::memcpy(B, b, bn * sizeof(limb));
    std::memset(B + bn, 0, (s.bn - bn) * sizeof(limb));
    mul_by_rule(e, r, A, s.an, B, s.bn, false, rule);
}

void slot_product_in_rooms(const exec &e, limb *r, limb *a, size_t an, limb *b, size_t bn, const slot &s,
                           const mul_rule &rule) noexcept {
    SBN4_INVARIANT(an <= s.an && bn <= s.bn && a != b, "slot: a product within its slot's shape");
    if (!an || !bn) {
        std::memset(r, 0, (an + bn) * sizeof(limb));
        return;
    }
    if (slot_runs_as_is(e, an, bn, s, rule)) return mul_by_rule(e, r, a, an, b, bn, false, rule);
    std::memset(a + an, 0, (s.an - an) * sizeof(limb));
    std::memset(b + bn, 0, (s.bn - bn) * sizeof(limb));
    mul_by_rule(e, r, a, s.an, b, s.bn, false, rule);
}

void slot_product_blocks(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const slot &s,
                         const mul_rule &rule) noexcept {
    if (an < bn) std::swap(a, b), std::swap(an, bn);
    if (!bn) {   // a cofactor still 0 times an outer division step's long matrix (blocks of 0 limbs would never end)
        std::memset(r, 0, an * sizeof(limb));
        return;
    }
    if (an <= s.an && bn <= s.bn) return slot_product(e, r, a, an, b, bn, s, rule);
    SBN4_INVARIANT(bn <= s.an && bn <= s.bn, "gcd: a block product's shorter side within its slot");
    frame_scope scope(e.stack);
    limb *t = e.stack.take<limb>(s.an + s.bn + 1);
    std::memset(r, 0, (an + bn) * sizeof(limb));
    for (size_t j = 0; j < an; j += bn) {
        const size_t l = sbn4::algo::min(bn, an - j);
        slot_product(e, t, a + j, l, b, bn, s, rule);
        const limb c = core::add_n(r + j, r + j, t, l + bn);
        SBN4_INVARIANT(!c || j + l + bn < an + bn, "gcd: a block product's carry within the result");
        if (c) core::add_1(r + j + l + bn, an + bn - j - l - bn, c);
    }
}

}  // namespace sbn4::plan
