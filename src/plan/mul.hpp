// SPDX-License-Identifier: LGPL-3.0-or-later
// The multiplication route (contract 05) and the pilot's service entry. The route is a pure O(1)
// function of the shape: generated thresholds (src/gen/route_mul.hpp, measured on bh) pick the
// S, M or L entry. The service runs the chosen entry with every temporary taken from a value
// stack frame and released before it returns.
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include <utility>

namespace sbn4::plan {

enum class mul_tier : uint8_t { basecase = 0, u52 = 1, pq16 = 2, ntt48 = 3 };

// a*b with an >= 1, bn >= 1; square: b == a, bn == an.
mul_tier route_mul(size_t an, size_t bn, bool square) noexcept;

// r[0 .. an+bn) = a * b (a square when b == a and bn == an). r must not overlap a or b. All
// scratch, tables and workspace come from `stack` (rewound before return). Fails only in the
// L tier's query: insufficient when the frame has too little room (needed = the smallest quote),
// unsupported beyond a mathematical limit; r is then untouched.
status mul_routed(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept;
inline status mul(frame &stack, core::limb *r, const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept {
    // The smallest S-tier shapes take one table jump inline (the route sends them to the
    // basecase anyway: the static_assert in mul.cpp ties this to the measured thresholds).
    if (an <= 8 && bn <= 8) {
        if (a == b && an == bn) {
            core::sqr_fixed[an - 1](r, a);
            return ok_status();
        }
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        core::mul_small[core::small_index(an, bn)](r, a, b, bn);
        return ok_status();
    }
    return mul_routed(stack, r, a, an, b, bn);
}

}  // namespace sbn4::plan
