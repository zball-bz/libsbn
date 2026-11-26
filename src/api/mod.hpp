// SPDX-License-Identifier: LGPL-3.0-or-later
// Arbitrary-precision modular arithmetic and number theory on caller storage (contract 01/02):
//   - powmod, invmod, batch_inv, crt
//   - is_prime (Baillie-PSW), is_perfect_power
//   - sqrtmod, cbrtmod, rootmod
// Forwarders to plan/mod.hpp; e.stack provides temporaries (rewound before return), e.team provides threads.
#pragma once
#include "plan/mod.hpp"

namespace sbn4 {

using core::limb;
using nt::proof;
using plan::default_tuning;
using plan::tuning;

// r[0 .. rn) = a^exp mod m (unsigned, top zeros allowed). r has room >= max(stripped_nm, 1) limbs.
[[nodiscard]] inline status powmod(const exec &e, limb *r, size_t &rn, const limb *a, size_t na, const limb *exp,
                                   size_t ne, const limb *m, size_t nm, const tuning &tu = default_tuning()) noexcept {
    return plan::powmod_one(e, r, rn, a, na, exp, ne, m, nm, tu);
}

// r[0 .. rn) = a^-1 mod m in [1, m - 1] when invertible. r has room >= stripped_nm limbs.
[[nodiscard]] inline status invmod(const exec &e, limb *r, size_t &rn, bool &invertible, const limb *a, size_t na,
                                   const limb *m, size_t nm, const tuning &tu = default_tuning()) noexcept {
    return plan::invmod_one(e, r, rn, invertible, a, na, m, nm, tu);
}

// Batch modular inversion of `count` fixed-stride nm-limb residues in [0, m) (Montgomery's trick).
[[nodiscard]] inline status batch_inv(const exec &e, limb *out, const limb *in, size_t count, const limb *m, size_t nm,
                                      bool &all_invertible, size_t &bad_index, limb *factor_out = nullptr,
                                      size_t *factor_n = nullptr, const tuning &tu = default_tuning()) noexcept {
    return plan::batch_inv_one(e, out, in, count, m, nm, all_invertible, bad_index, factor_out, factor_n, tu);
}

// Two-congruence Chinese Remainder Theorem modulo general positive m, n. r (and M_out if given) need nm + nn limbs.
[[nodiscard]] inline status crt(const exec &e, limb *r, size_t &rn, limb *M_out, size_t *Mn, bool &solvable,
                                const limb *a, size_t na, bool a_neg, const limb *m, size_t nm, const limb *b,
                                size_t nb, bool b_neg, const limb *n, size_t nn,
                                const tuning &tu = default_tuning()) noexcept {
    return plan::crt_one(e, r, rn, M_out, Mn, solvable, a, na, a_neg, m, nm, b, nb, b_neg, n, nn, tu);
}

// Baillie-PSW primality test.
[[nodiscard]] inline status is_prime(const exec &e, bool &is_p, proof *how, const limb *n, size_t nn,
                                     const tuning &tu = default_tuning()) noexcept {
    return plan::is_prime_one(e, is_p, how, n, nn, tu);
}

// Perfect power test (n == b^k, k >= 2). base (when non-null) needs room >= (nn + 1) / 2 limbs.
[[nodiscard]] inline status is_perfect_power(const exec &e, bool &is_pp, limb *base, size_t *bn, uint64_t *exp_out,
                                             const limb *n, size_t nn, const tuning &tu = default_tuning()) noexcept {
    return plan::is_perfect_power_one(e, is_pp, base, bn, exp_out, n, nn, tu);
}

// Square, cube, and k-th roots modulo prime p >= 2. r needs room >= stripped_np limbs.
[[nodiscard]] inline status sqrtmod(const exec &e, limb *r, size_t &rn, bool &exists, const limb *a, size_t na,
                                    const limb *p, size_t np, const tuning &tu = default_tuning()) noexcept {
    return plan::sqrtmod_one(e, r, rn, exists, a, na, p, np, tu);
}

[[nodiscard]] inline status cbrtmod(const exec &e, limb *r, size_t &rn, bool &exists, const limb *a, size_t na,
                                    const limb *p, size_t np, const tuning &tu = default_tuning()) noexcept {
    return plan::cbrtmod_one(e, r, rn, exists, a, na, p, np, tu);
}

[[nodiscard]] inline status rootmod(const exec &e, limb *r, size_t &rn, bool &exists, const limb *a, size_t na,
                                    uint64_t k, const limb *p, size_t np, const tuning &tu = default_tuning()) noexcept {
    return plan::rootmod_one(e, r, rn, exists, a, na, k, p, np, tu);
}

}  // namespace sbn4
