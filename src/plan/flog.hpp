// SPDX-License-Identifier: LGPL-3.0-or-later
// log and log1p at any size (docs/design/functions.md 4.3, 7 step 4; docs/proofs/fp-log.md; the public sbn4::fp::log,
// log1p in api/fp.hpp): the S kernel (core/fp/log.cpp) to core::fp::log_max_limbs (511), above it the dual of exp's
// planned methods (plan/flog.cpp; docs/proofs/fp-log.md sections 10-16): log y = sum_j c_j log p_j + sum_i a_i +
// 2 atanh(t), the prime logs' reduction of a low-precision log (dioph: the 13-prime table to 4101 limbs; basis: a
// caller's basis above, plan/fexp.hpp), the chunks a_i read from the running quotient U / V and applied by exp's
// binary splitting (U <- U exp(-a_i) as den / num), t = (U - V) / (U + V) by one division; burst (above the prime
// logs without a basis, to fp_log_kmax): e^n for the integer part and the chunks from depth 0. Every integer product on
// one product slot, the divisions on their fp routes. Outside the domain (log: x <= 0, log1p: x <= -1): unsupported,
// subject::domain, z and out untouched. Contract 05: the query is pure and quotes exactly; execution never fails.
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "plan/fexp.hpp"
#include "plan/fp.hpp"

namespace sbn4::plan {

enum class fp_log_method : uint8_t { s_kernel = 0, dioph = 1, burst = 2, basis = 3 };

struct fp_log_plan {
    int64_t k;               // the result's limbs: fp::log_need, resp. fp::log1p_need (0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound
    int64_t bk;              // the basis's limbs the plan was quoted with (0: none; a run takes it where its k is within)
    uint32_t threads;        // the widest team the products may use
    uint8_t method;          // fp_log_method
    uint8_t m1;              // log1p
    uint8_t J;               // the dioph method's chunks after the reduction at the plan's limbs
    uint8_t nb;              // the basis's primes (0: none)
};
static_assert(sizeof(fp_log_plan) == 32 && std::is_trivially_copyable_v<fp_log_plan> &&
              std::has_unique_object_representations_v<fp_log_plan>);
SBN4_PLAN_SHAPE(fp_log_plan, plan_bytes_composite);

// The largest k of the dioph method (the working limbs k + 1 within the prime logs' fraction limbs)
int64_t fp_log_dioph_max() noexcept;
// The largest k a plan takes (unsupported above): the working limbs near 1 (4 k / 3 + 3) within 2^22
int64_t fp_log_kmax() noexcept;

// The query (pure, no allocation): ok; insufficient (subject::memory_bytes, needed = the quote) below the limits'
// memory; unsupported (subject::size_limit) above fp_log_kmax. k > 0. With a basis (an open view) the plan takes it
// where k is above the prime logs and within the basis (plan.bk, plan.nb).
status fp_log_query(int64_t k, bool m1, const mul_limits &, fp_log_plan &, const tuning &tu = default_tuning(),
                    const fp_exp_basis *basis = nullptr) noexcept;
// z (k limbs) = log(x), resp. log(1 + x), within 2^leps for every leps with need(x, leps) = plan.k (x in the domain);
// e.stack plan.frame_bytes of room (rewound), e.team plan.threads ranks (none for 1); a plan with a basis (plan.bk) a
// basis of at least plan.bk limbs. Never fails.
fp::fxr fp_log_execute(const fp_log_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                       const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
// One call: the query in the frame's room and the team's width, then the run; fails only as the query does (z and out
// untouched). x in the domain.
status fp_log_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps, bool m1,
                    const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;

// The calls (api/fp.hpp's fp::log, fp::log1p): z: fp::log_need(x, leps), resp. fp::log1p_need(x, leps) limbs, disjoint
// from x (a need past fp_log_kmax is refused before z is touched, unsupported: no room and no disjointness then); the S
// kernel to core::fp::log_max_limbs, the plan above (fp_log_fresh), with a basis where it applies.
[[nodiscard]] inline status fp_log_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning(),
                                        const fp_exp_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp log: input and leps");
    if (!fp::log_domain(x)) return status{code::unsupported, subject::domain, 0, 0, 0};
    const int64_t k = fp::log_need(x, leps);
    SBN4_REQUIRE(fp::detail::disjoint(z, k <= fp_log_kmax() ? k : 0, x), "fp log: z disjoint from the input");
    if (k <= core::fp::log_max_limbs) {
        out = sbn4_fp_log(z, &x, leps);
        return ok_status();
    }
    return fp_log_fresh(e, out, z, x, leps, false, tu, basis);
}
[[nodiscard]] inline status fp_log1p_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                          const tuning &tu = default_tuning(),
                                          const fp_exp_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp log1p: input and leps");
    if (!fp::log1p_domain(x)) return status{code::unsupported, subject::domain, 0, 0, 0};
    const int64_t k = fp::log1p_need(x, leps);
    SBN4_REQUIRE(fp::detail::disjoint(z, k <= fp_log_kmax() ? k : 0, x), "fp log1p: z disjoint from the input");
    if (k <= core::fp::log_max_limbs) {
        out = sbn4_fp_log1p(z, &x, leps);
        return ok_status();
    }
    return fp_log_fresh(e, out, z, x, leps, true, tu, basis);
}

}  // namespace sbn4::plan
