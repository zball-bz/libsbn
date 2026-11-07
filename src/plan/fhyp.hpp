// SPDX-License-Identifier: LGPL-3.0-or-later
// sinh, cosh, tanh, asinh, acosh, atanh (docs/design/functions.md 4.6; docs/proofs/fp-hyp.md; owner 2026-11-06: "then 1"
// = the hyperbolic functions; the public sbn4::fp::sinh .. atanh in api/fp.hpp): compositions of exp, expm1, log, log1p
// and one division or root at every size (each piece on its own tier and route: the S kernels inline, the plans above),
// every intermediate positive and at relative precision (no cancellation):
//   sinh |x| = (E + E / (E + 1)) / 2, E = expm1 |x|;  cosh |x| = (Y + 1 / Y) / 2, Y = exp |x|;
//   tanh |x| = E / (E + 2), E = expm1(2 |x|);
//   asinh s = log1p(s + s^2 / (1 + sqrt(1 + s^2))) (s < 1), log(s + sqrt(s^2 + 1)) (s >= 1);
//   acosh x = log1p(t + sqrt(t (t + 2))) (t = x - 1 < 1), log(x + sqrt(t (x + 1))) (t >= 1);
//   atanh s = log1p(2 s / (1 - s)) / 2.
// The terms below the result's grid are skipped (cosh's 1 / Y, sinh's E / (E + 1) for large |x|; tanh's 1 - 2 / (E + 2)
// at once). With an exp basis (plan/fexp.hpp) its exp, expm1, log and log1p take it where they do. Outside the domain
// (acosh: x < 1; atanh: |x| >= 1): unsupported, subject::domain, z and out untouched; sinh, cosh with exp beyond its
// range: unsupported (subject::size_limit) as exp.
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "plan/fexp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <type_traits>

namespace sbn4::plan {

enum class fp_hyp_fn : uint8_t { sinh = 0, cosh = 1, tanh = 2, asinh = 3, acosh = 4, atanh = 5 };

struct fp_hyp_plan {
    int64_t k;               // the result's limbs: fp::sinh_need .. fp::atanh_need (0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound
    uint32_t threads;        // the widest team the pieces may use
    uint8_t fn;              // fp_hyp_fn
    uint8_t pad[3];
};
static_assert(sizeof(fp_hyp_plan) == 24 && std::is_trivially_copyable_v<fp_hyp_plan> &&
              std::has_unique_object_representations_v<fp_hyp_plan>);
SBN4_PLAN_SHAPE(fp_hyp_plan, plan_bytes_composite);

// The largest k a plan takes (the pieces' ranges: exp's and log's, less the guard limbs)
int64_t fp_hyp_kmax() noexcept;
// The exp basis's limbs a call at k takes: its exp, expm1, log and log1p run at up to k + 4 limbs, and each takes a basis
// only up to the basis's own k (series::exp_basis_query(n, k')), so a basis serves a hyperbolic call at k when
// k' >= fp_hyp_basis_k(k); a smaller one is not taken (no error: the call runs without it)
constexpr int64_t fp_hyp_basis_k(int64_t k) noexcept { return k + 4; }
// The query (pure, no allocation): ok; insufficient (subject::memory_bytes, needed = the quote: the own buffers and the
// largest piece's quote) below the limits' memory; unsupported (subject::size_limit) above fp_hyp_kmax or as the pieces.
status fp_hyp_query(int64_t k, fp_hyp_fn fn, const mul_limits &, fp_hyp_plan &, const tuning &tu = default_tuning(),
                    const fp_exp_basis *basis = nullptr) noexcept;
// z (k limbs) = f(x) within 2^leps for every leps with need(x, leps) = plan.k (x in the domain; sinh, cosh: exp(|x|)
// within exp's range); e.stack plan.frame_bytes of room (rewound), e.team plan.threads ranks (none for 1). Never fails.
fp::fxr fp_hyp_execute(const fp_hyp_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                       const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
// One call: the query in the frame's room and the team's width, then the run; fails only as the query does (z and out
// untouched). x in the domain.
status fp_hyp_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps, fp_hyp_fn fn,
                    const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;

namespace hyp_detail {
constexpr int64_t need(const fp::fx &x, int64_t leps, fp_hyp_fn fn) noexcept {
    switch (fn) {
    case fp_hyp_fn::sinh: return fp::sinh_need(x, leps);
    case fp_hyp_fn::cosh: return fp::cosh_need(x, leps);
    case fp_hyp_fn::tanh: return fp::tanh_need(x, leps);
    case fp_hyp_fn::asinh: return fp::asinh_need(x, leps);
    case fp_hyp_fn::acosh: return fp::acosh_need(x, leps);
    default: return fp::atanh_need(x, leps);
    }
}
}  // namespace hyp_detail

// The call (api/fp.hpp's fp::sinh .. fp::atanh): z has room for the need's limbs (fp::sinh_need ..), disjoint from x
[[nodiscard]] inline status fp_hyp_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        fp_hyp_fn fn, const tuning &tu = default_tuning(),
                                        const fp_exp_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp hyperbolic: input and leps");
    if ((fn == fp_hyp_fn::acosh && !fp::acosh_domain(x)) || (fn == fp_hyp_fn::atanh && !fp::atanh_domain(x)))
        return status{code::unsupported, subject::domain, 0, 0, 0};
    // beyond the limbs (sinh, cosh of |x| >= B: a need of 2^60 limbs): refused before z's room is asked for
    const int64_t k = hyp_detail::need(x, leps, fn);
    if (k > fp_hyp_kmax())
        return status{code::unsupported, subject::size_limit, spec::limit_fp_hyp_limbs.id, uint64_t(k), uint64_t(fp_hyp_kmax())};
    // beyond the format (owner 2026-11-07, as pow's 510): sinh, cosh of |x| >= 1 whose top passes fp::max_exponent
    if (fn == fp_hyp_fn::sinh || fn == fp_hyp_fn::cosh) {
        const int64_t top = fn == fp_hyp_fn::sinh ? fp::sinh_top(x) : fp::cosh_top(x);
        if (top > fp::max_exponent)
            return status{code::unsupported, subject::size_limit, spec::limit_fp_hyp_format.id, uint64_t(top), uint64_t(fp::max_exponent)};
    }
    SBN4_REQUIRE(fp::detail::disjoint(z, k, x), "fp hyperbolic: z disjoint from the input");
    return fp_hyp_fresh(e, out, z, x, leps, fn, tu, basis);
}

}  // namespace sbn4::plan
