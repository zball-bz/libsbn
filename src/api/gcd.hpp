// SPDX-License-Identifier: LGPL-3.0-or-later
// The greatest common divisor on caller storage (docs/design/gcd.md): the one header a caller includes for it.
// plan::gcd_one (plan/gcd.hpp): the small GCD to 1024 limbs without a frame, above GNU MP's HGCD structure on the
// products.
//
// a (na limbs), b (nb limbs), unsigned, top zeros allowed, either may be empty; gcd(0, 0) = 0 (gn = 0). g has room for
// min(na, nb) limbs when both are nonzero, else max(na, nb); only its gn limbs are written; g overlaps neither input (a
// and b may overlap). The exec gives the temporaries (e.stack, rewound before return) and the team the products may
// use. ok; insufficient (subject::memory_bytes: e.stack's room is below the plan, needed = its quote) or unsupported
// (beyond the products' limits): g is then untouched. To 1024 limbs, or with an operand of at most two limbs, it takes
// no frame and never fails. Plan once, run many: plan::gcd_query / gcd_execute.
#pragma once
#include "plan/gcd.hpp"

namespace sbn4 {

using core::limb;
using plan::default_tuning;
using plan::tuning;

// g = gcd(a, b), its limbs in gn.
[[nodiscard]] inline status gcd(const exec &e, limb *g, size_t &gn, const limb *a, size_t na, const limb *b, size_t nb,
                                const tuning &tu = default_tuning()) noexcept {
    return plan::gcd_one(e, g, gn, a, na, b, nb, tu);
}

}  // namespace sbn4
