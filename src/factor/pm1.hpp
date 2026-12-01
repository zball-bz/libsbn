// SPDX-License-Identifier: LGPL-3.0-or-later
// Pollard P-1 factorization (Stage 1 chunked modular exponentiation + Stage 2 symmetric trace u(m) = g^m + g^-m
// over BSGS or src/poly/ Bostan-Lecerf-Schost multipoint evaluation with exact zero-collision backtracking).
// Zero heap allocation, zero TLS. Public callers include api/factor.hpp.
#pragma once
#include "factor/factor_common.hpp"

namespace sbn4::factor {

struct pm1_params {
    uint64_t B1 = 10000;
    uint64_t B2 = 0;                                    // 0 -> auto (default 100 * B1 if stage2 != none)
    uint64_t base = 2;                                  // initial base a (default 2)
    stage2_policy stage2 = stage2_policy::auto_select;  // auto_select / none / bsgs / poly
};

// Single-source scratch frame quote for `pm1_run` on an `nm`-limb modulus.
status pm1_bytes(size_t nm, const pm1_params &p, size_t &scratch_bytes,
                 const plan::tuning &tu = plan::default_tuning()) noexcept;

// Run Pollard P-1 on integer n[0..nm) >= 2.
// If a non-trivial factor is found: res.found = true, res.stage in {1, 2}, factor_out[0..res.factor_limbs) holds the
// factor in [2, n - 1] (caller provides >= nm limbs in factor_out).
status pm1_run(const exec &e, const core::limb *n, size_t nm, const pm1_params &p, core::limb *factor_out,
               factor_result &res, const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor
