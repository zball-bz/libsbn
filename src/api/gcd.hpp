// SPDX-License-Identifier: LGPL-3.0-or-later
// The greatest common divisor, extended GCD and Jacobi symbol on caller storage (docs/design/gcd.md): the one header a
// caller includes for them. plan/gcd.hpp: the small kernels below plan::gcd_hgcd_min (384) limbs without a frame (GCD,
// symbol), above GNU MP's
// HGCD structure on the products; the extended GCD keeps one cofactor row (GMP mpn_gcdext) and gives GMP's
// mpz_gcdext cofactors.
//
// a (na limbs), b (nb limbs), unsigned, top zeros allowed, either may be empty; gcd(0, 0) = 0 (gn = 0). g has room for
// min(na, nb) limbs when both are nonzero, else max(na, nb); only its gn limbs are written; g overlaps neither input (a
// and b may overlap). The exec gives the temporaries (e.stack, rewound before return) and the team the products may
// use. ok; insufficient (subject::memory_bytes: e.stack's room is below the plan, needed = its quote) or unsupported
// (beyond the products' limits): g is then untouched. Below plan::gcd_hgcd_min (384) limbs, or with an operand of at most
// two limbs, it takes no frame and never fails (to 1024 before 2026-11-07: the HGCD is faster from there, rulecheck). Plan once, run many: plan::gcd_query / gcd_execute.
#pragma once
#include "plan/gcd.hpp"

namespace sbn4 {

using core::limb;
using plan::default_tuning;
using plan::signed_limbs;
using plan::tuning;

// g = gcd(a, b), its limbs in gn.
[[nodiscard]] inline status gcd(const exec &e, limb *g, size_t &gn, const limb *a, size_t na, const limb *b, size_t nb,
                                const tuning &tu = default_tuning()) noexcept {
    return plan::gcd_one(e, g, gn, a, na, b, nb, tu);
}

// g = gcd(a, b) = x a + y b with GMP mpz_gcdext's cofactors: |x| <= b / (2g), |y| <= a / (2g), except x = 0, y = 1 for
// a = b, x = 1 when b = 2g, y = 1 when a = 2g; one zero operand: g the other, its cofactor 1, the zero's 0. x, y may be
// null (not computed); x->p has room for max(nb, 1) limbs, y->p for max(na, 1); their lengths and signs are written.
// Always through the query (the frame's room), except a zero operand.
[[nodiscard]] inline status gcdext(const exec &e, limb *g, size_t &gn, signed_limbs *x, signed_limbs *y, const limb *a,
                                   size_t na, const limb *b, size_t nb, const tuning &tu = default_tuning()) noexcept {
    return plan::gcdext_one(e, g, gn, x, y, a, na, b, nb, tu);
}

// symbol = (a/n), the Jacobi symbol, for n odd (nn >= 1 limbs, top zeros allowed) and a of any length with its sign
// a_negative; (a/1) = 1. As gcd: below plan::gcd_hgcd_min limbs (or with an operand of at most two) without a frame.
[[nodiscard]] inline status jacobi(const exec &e, int &symbol, const limb *a, size_t na, bool a_negative, const limb *n,
                                   size_t nn, const tuning &tu = default_tuning()) noexcept {
    return plan::jacobi_one(e, symbol, a, na, a_negative, n, nn, tu);
}

// symbol = (a/n), the Kronecker symbol, for a and n of any lengths and signs (n may be zero or even; top zeros allowed).
[[nodiscard]] inline status kronecker(const exec &e, int &symbol, const limb *a, size_t na, bool a_negative,
                                      const limb *n, size_t nn, bool n_negative,
                                      const tuning &tu = default_tuning()) noexcept {
    return plan::kronecker_one(e, symbol, a, na, a_negative, n, nn, n_negative, tu);
}

}  // namespace sbn4
