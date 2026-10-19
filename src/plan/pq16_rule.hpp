// SPDX-License-Identifier: LGPL-3.0-or-later
// The run-time PQ16 shape rule (contract 05): a threshold table over an+bn gives the family
// (generated offline, src/gen/pq16_rule.hpp), the family gives the smallest shape for the
// size in O(1). If a family's envelope refuses this exact size, the classic 16-bit plan is
// taken; the rule gate counts how often.
#pragma once
#include "core/pq16.hpp"
#include "gen/pq16_rule.hpp"

namespace sbn4::plan {

inline core::pq16_family pq16_rule_family(size_t an, size_t bn) noexcept {
    const uint64_t t = an + bn;
    if (t < gen::pq16_rule_first_total || t > gen::pq16_rule_last[gen::pq16_rule_runs - 1])
        return core::pq16_family{true, 16, 0, 0};
    unsigned lo = 0, hi = gen::pq16_rule_runs - 1;   // first run whose last total >= t
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (gen::pq16_rule_last[mid] >= t) hi = mid;
        else lo = mid + 1;
    }
    return gen::pq16_rule_family[lo];
}

inline core::pq16_shape pq16_rule_shape(size_t an, size_t bn) noexcept {
    const core::pq16_shape s = core::pq16_shape_of(pq16_rule_family(an, bn), an, bn);
    return core::pq16_supported(s, an, bn) ? s : core::pq16_shape_of(core::pq16_family{true, 16, 0, 0}, an, bn);
}

// True if pq16_rule_shape took the classic fallback for this size.
inline bool pq16_rule_fell_back(core::pq16_shape s, size_t an, size_t bn) noexcept {
    const core::pq16_shape f = core::pq16_shape_of(pq16_rule_family(an, bn), an, bn);
    return !core::pq16_supported(f, an, bn) && s.nfull == core::pq16_shape_of(core::pq16_family{true, 16, 0, 0}, an, bn).nfull;
}

}  // namespace sbn4::plan
