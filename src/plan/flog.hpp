// SPDX-License-Identifier: LGPL-3.0-or-later
// log and log1p at any size (docs/design/functions.md 4.3, 7 step 4; docs/proofs/fp-log.md; the public sbn4::fp::log,
// log1p in api/fp.hpp): the S kernel (core/fp/log.cpp) to core::fp::log_max_limbs (511); above it unsupported for now
// (subject::size_limit). Outside the domain (log: x <= 0, log1p: x <= -1): unsupported, subject::domain, z and out
// untouched.
#pragma once
#include "core/fp/kernel.hpp"
#include "plan/fp.hpp"

namespace sbn4::plan {

// The calls (api/fp.hpp's fp::log, fp::log1p): z: fp::log_need(x, leps), resp. fp::log1p_need(x, leps) limbs, disjoint
// from x.
[[nodiscard]] inline status fp_log_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    (void)e, (void)tu;
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp log: input and leps");
    if (!fp::log_domain(x)) return status{code::unsupported, subject::domain, 0, 0, 0};
    const int64_t k = fp::log_need(x, leps);
    SBN4_REQUIRE(fp::detail::disjoint(z, k, x), "fp log: z disjoint from the input");
    if (k <= core::fp::log_max_limbs) {
        out = sbn4_fp_log(z, &x, leps);
        return ok_status();
    }
    return status{code::unsupported, subject::size_limit, 0, uint64_t(k), uint64_t(core::fp::log_max_limbs)};
}
[[nodiscard]] inline status fp_log1p_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                          const tuning &tu = default_tuning()) noexcept {
    (void)e, (void)tu;
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp log1p: input and leps");
    if (!fp::log1p_domain(x)) return status{code::unsupported, subject::domain, 0, 0, 0};
    const int64_t k = fp::log1p_need(x, leps);
    SBN4_REQUIRE(fp::detail::disjoint(z, k, x), "fp log1p: z disjoint from the input");
    if (k <= core::fp::log_max_limbs) {
        out = sbn4_fp_log1p(z, &x, leps);
        return ok_status();
    }
    return status{code::unsupported, subject::size_limit, 0, uint64_t(k), uint64_t(core::fp::log_max_limbs)};
}

}  // namespace sbn4::plan
