// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations at any size (docs/design/fp-large.md; contract 04's fp: internal to the library, the ball layer's
// midpoints and the library's own algorithms): the one header for them, sbn4::fp::{mul, sqr, inv, rsqrt, div, sqrt, cbrt,
// exp, expm1, log, log1p}
// with an exec. The format and the result sizes: core/fp/format.hpp; the S kernels themselves (no exec, k <= 512, the
// machine stack only, never fail): core/fp/kernel.hpp, sbn4::core::fp.
//
// Which path a call takes (k = the result's limbs; docs/design/layout.md 4.2):
//   k <= plan::fp_inline_max (200)          the S kernel, inline: no frame, never fails
//   above                                   the operation's measured route (plan/tuning.hpp fp_route; owner 2026-10-26:
//                                           by measurement above 200 limbs, as the integer products): the S kernel
//                                           where it runs (k <= 512) and wins, else a method on the integer products
//                                           (plan/fp.hpp: newton, km, halley, ...), its temporaries from e.stack
//                                           (rewound before return), its products on e.team
//   inv, div with a divisor of at most      the linear short division (plan/fp.hpp short_div), by the operand's length
//   plan::fp_short_limbs limbs, from        and not by the route, the inline range included
//   k = plan::fp_short_div_min
//   sqrt of an x of at most fp_short_limbs  the short root (plan/fp.hpp short_root)
//   limbs, from k = fp_short_root_min
//   cbrt                                    the S kernel to 512 (no route table yet), Newton levels above (plan/fp.hpp)
//   root x^(1/n), a word n                  n = 1 the cut, 2 sqrt, 3 cbrt, n >= 4 exp(log |x| / n) (plan/fpow.hpp)
//   pow x^y                                 binary powering for an integer |y| < 2^16, else exp(y log |x|) (plan/fpow.hpp)
//   exp, expm1                              the S kernel to 512, the multi-prime reduction to 4101 limbs (expm1: 3074),
//                                           bit-burst with e^n above to 2^22 (plan/fexp.hpp), unsupported beyond; with
//                                           a basis of the caller's (series/exp_basis.hpp) its reduction above 4101
//   sin, cos, tan, atan, asin, acos, atan2  the S kernel to 504 limbs (sin, cos, tan: x.e <= 512; tan near a pole: k
//                                           + 2 lz + 3 <= 510); above it sin, cos, tan, atan by the plan (plan/ftrig.hpp:
//                                           exp(i t)'s bit-burst, atan its dual) to fp_trig_kmax (tan: the pole's zero
//                                           limbs lz <= k), asin, acos, atan2 by the same angle; sin, cos, tan
//                                           unsupported for x.e > 512; asin, acos |x| > 1 and atan2 (0, 0):
//                                           subject::domain; with a basis of the caller's (series/trig_basis.hpp)
//                                           the reduction by Gaussian primes above 504
//   sinh, cosh, tanh, asinh, acosh, atanh   exp, expm1, log, log1p and one division or root (plan/fhyp.hpp) at every
//                                           size to fp_hyp_kmax; with an exp basis where those take it; acosh x < 1,
//                                           atanh |x| >= 1: subject::domain
//   log, log1p                              the S kernel to 511, the multi-prime reduction to 4101 limbs, bit-burst
//                                           with e^n above to 3145726 (plan/flog.hpp), unsupported beyond; with a basis
//                                           (exp's) its reduction above 4101; outside the domain (x <= 0, resp. x <= -1)
//                                           unsupported, subject::domain
// Same contract as the S kernels: |z - exact| < 2^leps, z normalized within its need, z disjoint from the inputs.
// Failure (contract 02) only above the inline range: insufficient (subject::memory_bytes: e.stack's room is below the
// smallest plan, needed = its quote) or unsupported (beyond the products' limits); z and out are then untouched.
// Plan once, run many: plan::fp_mul_query / fp_mul_execute, fp_inv_query / fp_inv_execute, fp_rsqrt_query /
// fp_rsqrt_execute, fp_div_query / fp_div_execute, fp_sqrt_query / fp_sqrt_execute, fp_cbrt_query / fp_cbrt_execute, fp_exp_query / fp_exp_execute (plan/fexp.hpp), fp_log_query /
// fp_log_execute (plan/flog.hpp), fp_describe (plan/fp.hpp; one
// name each, in sbn4::plan).
#pragma once
#include "core/fp/kernel.hpp"
#include "plan/fexp.hpp"
#include "plan/fhyp.hpp"
#include "plan/fpow.hpp"
#include "plan/flog.hpp"
#include "plan/ftrig.hpp"
#include "plan/fp.hpp"

namespace sbn4::fp {


// out, z = a * b within 2^leps; z has room for mul_need(a, b, leps) limbs.
[[nodiscard]] inline status mul(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_mul_call(e, out, z, a, b, leps, tu);
}

// out, z = a^2 within 2^leps; z has room for mul_need(a, a, leps) limbs.
[[nodiscard]] inline status sqr(const exec &e, fxr &out, limb *z, const fx &a, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_sqr_call(e, out, z, a, leps, tu);
}

// out, z = 1 / b within 2^leps; z has room for inv_need(b, leps) limbs.
[[nodiscard]] inline status inv(const exec &e, fxr &out, limb *z, const fx &b, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_inv_call(e, out, z, b, leps, tu);
}

// out, z = 1 / sqrt(x) within 2^leps, x > 0; z has room for rsqrt_need(x, leps) limbs.
[[nodiscard]] inline status rsqrt(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_rsqrt_call(e, out, z, x, leps, tu);
}

// out, z = a / b within 2^leps; z has room for div_need(a, b, leps) limbs.
[[nodiscard]] inline status div(const exec &e, fxr &out, limb *z, const fx &a, const fx &b, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_div_call(e, out, z, a, b, leps, tu);
}

// out, z = sqrt(x) within 2^leps, x > 0; z has room for sqrt_need(x, leps) limbs.
[[nodiscard]] inline status sqrt(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_sqrt_call(e, out, z, x, leps, tu);
}

// out, z = cbrt(x) within 2^leps, x of either sign; z has room for cbrt_need(x, leps) limbs.
[[nodiscard]] inline status cbrt(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_cbrt_call(e, out, z, x, leps, tu);
}

// out, z = x^(1/n) within 2^leps for a word n >= 1 (x of either sign for odd n, x >= 0 for even n; else unsupported,
// subject::domain); z has room for root_need(x, n, leps) limbs (plan/fpow.hpp: sqrt, cbrt, exp(log x / n) by n).
[[nodiscard]] inline status root(const exec &e, fxr &out, limb *z, const fx &x, uint64_t n, int64_t leps) noexcept {
    return plan::fp_root_call(e, out, z, x, n, leps);
}
// The same with an exp basis (series/exp_basis.hpp) taken by its log and exp (a basis built for
// plan::fp_root_basis_k(k) limbs)
[[nodiscard]] inline status root(const exec &e, fxr &out, limb *z, const fx &x, uint64_t n, int64_t leps,
                                 const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp root: an open basis");
    return plan::fp_root_call(e, out, z, x, n, leps, plan::default_tuning(), &basis);
}

// out, z = x^y within 2^leps (x < 0: y an integer, else unsupported, subject::domain; |x|^y beyond the format:
// subject::size_limit); z has room for pow_need(x, y, leps) limbs (plan/fpow.hpp: binary powering for an integer y
// below 2^16, exp(y log |x|) otherwise).
[[nodiscard]] inline status pow(const exec &e, fxr &out, limb *z, const fx &x, const fx &y, int64_t leps) noexcept {
    return plan::fp_pow_call(e, out, z, x, y, leps);
}
// The same with an exp basis taken by its log and exp (a basis built for plan::fp_pow_basis_k(k, max(y.e, 0)) limbs)
[[nodiscard]] inline status pow(const exec &e, fxr &out, limb *z, const fx &x, const fx &y, int64_t leps,
                                const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp pow: an open basis");
    return plan::fp_pow_call(e, out, z, x, y, leps, plan::default_tuning(), &basis);
}

// out, z = exp(x) within 2^leps; z has room for exp_need(x, leps) limbs.
[[nodiscard]] inline status exp(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_exp_call(e, out, z, x, leps, tu);
}
// out, z = exp(x) - 1 within 2^leps; z has room for expm1_need(x, leps) limbs.
[[nodiscard]] inline status expm1(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_expm1_call(e, out, z, x, leps, tu);
}
// The same with a basis (series/exp_basis.hpp builds one, plan::fp_exp_basis_open views it): taken where exp's limbs
// are above the prime logs (4101) and within the basis.
[[nodiscard]] inline status exp(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::fp_exp_basis &basis,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_exp_call(e, out, z, x, leps, basis, tu);
}
[[nodiscard]] inline status expm1(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::fp_exp_basis &basis,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_expm1_call(e, out, z, x, leps, basis, tu);
}

// out, z = log(x) within 2^leps, x > 0; z has room for log_need(x, leps) limbs. x <= 0: unsupported (subject::domain).
[[nodiscard]] inline status log(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_log_call(e, out, z, x, leps, tu);
}
// out, z = log(1 + x) within 2^leps, x > -1; z has room for log1p_need(x, leps) limbs. x <= -1: unsupported
// (subject::domain).
[[nodiscard]] inline status log1p(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept {
    return plan::fp_log1p_call(e, out, z, x, leps, tu);
}
// The same with a basis (exp's: series/exp_basis.hpp, plan::fp_exp_basis_open): taken where the result's limbs are above
// the prime logs (4101) and within the basis.
[[nodiscard]] inline status log(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::fp_exp_basis &basis,
                                const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(basis.head, "fp log: an open basis");
    return plan::fp_log_call(e, out, z, x, leps, tu, &basis);
}
[[nodiscard]] inline status log1p(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::fp_exp_basis &basis,
                                  const plan::tuning &tu = plan::default_tuning()) noexcept {
    SBN4_REQUIRE(basis.head, "fp log1p: an open basis");
    return plan::fp_log1p_call(e, out, z, x, leps, tu, &basis);
}

// out, z = sin x, cos x, tan x, atan x, asin x, acos x, atan2(y, x) within 2^leps; z has room for the need's limbs
// (sin_need .., core::fp::tan_need; asin, acos: |x| <= 1, else unsupported (subject::domain); atan2: zero operands len
// 0, not both).
[[nodiscard]] inline status sin(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_sin_call(e, out, z, x, leps);
}
[[nodiscard]] inline status cos(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_cos_call(e, out, z, x, leps);
}
[[nodiscard]] inline status tan(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_tan_call(e, out, z, x, leps);
}
[[nodiscard]] inline status atan(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_atan_call(e, out, z, x, leps);
}
// The same with a basis (series/trig_basis.hpp builds one, plan::fp_trig_basis_open views it): taken above the S tier
// where the working limbs are within the basis's (L - 3; sin, cos, tan: x.e >= 0, atan: |x| >= B^-1)
[[nodiscard]] inline status sin(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::fp_trig_basis &basis) noexcept {
    return plan::fp_sin_call(e, out, z, x, leps, basis);
}
[[nodiscard]] inline status cos(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::fp_trig_basis &basis) noexcept {
    return plan::fp_cos_call(e, out, z, x, leps, basis);
}
[[nodiscard]] inline status tan(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                const plan::fp_trig_basis &basis) noexcept {
    return plan::fp_tan_call(e, out, z, x, leps, basis);
}
[[nodiscard]] inline status atan(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::fp_trig_basis &basis) noexcept {
    return plan::fp_atan_call(e, out, z, x, leps, basis);
}
[[nodiscard]] inline status asin(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_asin_call(e, out, z, x, leps, false);
}
[[nodiscard]] inline status acos(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_asin_call(e, out, z, x, leps, true);
}
[[nodiscard]] inline status atan2(const exec &e, fxr &out, limb *z, const fx &y, const fx &x, int64_t leps) noexcept {
    return plan::fp_atan2_call(e, out, z, y, x, leps);
}
// out, z = sinh x, cosh x, tanh x, asinh x, acosh x (x >= 1), atanh x (|x| < 1) within 2^leps; z has room for the need's
// limbs (fp::sinh_need .. fp::atanh_need); outside the domain unsupported (subject::domain).
[[nodiscard]] inline status sinh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::sinh);
}
[[nodiscard]] inline status cosh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::cosh);
}
[[nodiscard]] inline status tanh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::tanh);
}
[[nodiscard]] inline status asinh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::asinh);
}
[[nodiscard]] inline status acosh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::acosh);
}
[[nodiscard]] inline status atanh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) noexcept {
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::atanh);
}
// The same with an exp basis (series/exp_basis.hpp): taken by their exp, expm1, log, log1p where those take it (a basis
// built for plan::fp_hyp_basis_k(k) limbs: those run at up to k + 4)
[[nodiscard]] inline status sinh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp sinh: an open basis");
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::sinh, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status cosh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp cosh: an open basis");
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::cosh, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status tanh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp tanh: an open basis");
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::tanh, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status asinh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp asinh: an open basis");
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::asinh, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status acosh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp acosh: an open basis");
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::acosh, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status atanh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                  const plan::fp_exp_basis &basis) noexcept {
    SBN4_REQUIRE(basis.head, "fp atanh: an open basis");
    return plan::fp_hyp_call(e, out, z, x, leps, plan::fp_hyp_fn::atanh, plan::default_tuning(), &basis);
}
// The same with a basis (as sin's): taken above the S tier where the first octant's angle is not below B^-1
[[nodiscard]] inline status asin(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::fp_trig_basis &basis) noexcept {
    SBN4_REQUIRE(basis.v.head, "fp asin: an open basis");
    return plan::fp_asin_call(e, out, z, x, leps, false, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status acos(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps,
                                 const plan::fp_trig_basis &basis) noexcept {
    SBN4_REQUIRE(basis.v.head, "fp acos: an open basis");
    return plan::fp_asin_call(e, out, z, x, leps, true, plan::default_tuning(), &basis);
}
[[nodiscard]] inline status atan2(const exec &e, fxr &out, limb *z, const fx &y, const fx &x, int64_t leps,
                                  const plan::fp_trig_basis &basis) noexcept {
    SBN4_REQUIRE(basis.v.head, "fp atan2: an open basis");
    return plan::fp_atan2_call(e, out, z, y, x, leps, plan::default_tuning(), &basis);
}

}  // namespace sbn4::fp
