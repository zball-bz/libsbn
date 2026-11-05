// SPDX-License-Identifier: LGPL-3.0-or-later
// sin, cos, tan, atan, asin, acos, atan2 (docs/design/functions.md 4.4, 4.5, 7 step 5; docs/proofs/fp-trig.md; the public
// sbn4::fp::sin .. atan2 in api/fp.hpp): the S kernel (core/fp/trig.cpp) within its tier (k <= trig_max_limbs, x.e <=
// trig_max_exp for sin / cos / tan, tan near a pole: k + 2 lz + 3 <= 510); above it unsupported for now
// (subject::size_limit). Outside the domain (asin, acos: |x| > 1; atan2: both zero): unsupported, subject::domain, z and
// out untouched.
#pragma once
#include "core/fp/kernel.hpp"
#include "plan/fp.hpp"

namespace sbn4::plan {

namespace trig_detail {
inline status size_limit(int64_t k) noexcept {
    return status{code::unsupported, subject::size_limit, 0, uint64_t(k), uint64_t(core::fp::trig_max_limbs)};
}
inline status domain() noexcept { return status{code::unsupported, subject::domain, 0, 0, 0}; }
}  // namespace trig_detail

// The calls: z has room for the function's need (fp::sin_need .., core::fp::tan_need), disjoint from the inputs.
[[nodiscard]] inline status fp_sin_call(const exec &, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp sin: input and leps");
    const int64_t k = fp::sin_need(x, leps);
    if (k > core::fp::trig_max_limbs || x.e > core::fp::trig_max_exp) return trig_detail::size_limit(k);
    out = core::fp::sin(z, x, leps);
    return ok_status();
}
[[nodiscard]] inline status fp_cos_call(const exec &, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp cos: input and leps");
    const int64_t k = fp::cos_need(x, leps);
    if (k > core::fp::trig_max_limbs || x.e > core::fp::trig_max_exp) return trig_detail::size_limit(k);
    out = core::fp::cos(z, x, leps);
    return ok_status();
}
[[nodiscard]] inline status fp_tan_call(const exec &, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp tan: input and leps");
    if (x.e > core::fp::trig_max_exp || !core::fp::tan_s_tier(x, leps)) return trig_detail::size_limit(0);
    out = core::fp::tan(z, x, leps);
    return ok_status();
}
[[nodiscard]] inline status fp_atan_call(const exec &, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp atan: input and leps");
    const int64_t k = fp::atan_need(x, leps);
    if (k > core::fp::trig_max_limbs) return trig_detail::size_limit(k);
    out = core::fp::atan(z, x, leps);
    return ok_status();
}
[[nodiscard]] inline status fp_asin_call(const exec &, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                         bool acos_) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp asin, acos: input and leps");
    if (!fp::asin_domain(x)) return trig_detail::domain();
    const int64_t k = acos_ ? fp::acos_need(x, leps) : fp::asin_need(x, leps);
    if (k > core::fp::trig_max_limbs) return trig_detail::size_limit(k);
    out = acos_ ? core::fp::acos(z, x, leps) : core::fp::asin(z, x, leps);
    return ok_status();
}
[[nodiscard]] inline status fp_atan2_call(const exec &, fp::fxr &out, fp::limb *z, const fp::fx &y, const fp::fx &x,
                                          int64_t leps) noexcept {
    SBN4_REQUIRE((!fp::len(y.ns) || fp::detail::valid(y)) && (!fp::len(x.ns) || fp::detail::valid(x)) &&
                 leps <= fp::max_leps && leps >= -fp::max_leps, "fp atan2: inputs and leps");
    if (!fp::len(y.ns) && !fp::len(x.ns)) return trig_detail::domain();
    const int64_t k = fp::atan2_need(y, x, leps);
    if (k > core::fp::trig_max_limbs) return trig_detail::size_limit(k);
    out = core::fp::atan2(z, y, x, leps);
    return ok_status();
}

}  // namespace sbn4::plan
