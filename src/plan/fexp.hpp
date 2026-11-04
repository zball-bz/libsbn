// SPDX-License-Identifier: LGPL-3.0-or-later
// exp and expm1 above the S tier (docs/design/functions.md 4.2, 7 step 3; docs/proofs/fp-exp.md sections 10-20; the
// public sbn4::fp::exp, expm1 in api/fp.hpp): the S kernel (core/fp/exp.cpp) to core::fp::exp_max_limbs, above it
//   dioph  (k + 3 <= core::fp::gen::plog_limbs): the reduction mod log 2 and the multi-prime reduction by the
//          relation table (logs of the primes 2 .. 41: owner 2026-11-04, "Prime-log tables to 4096"): exp(x) = 2^(q +
//          c_0) (P / Q) exp(t'), t' < 2^-100 or so; exp(t') by J bit-burst chunks (binary splitting of exp(u / B^s))
//          and the sinh series of the rest (rectangular splitting) with one square root;
//   burst  (above, to 2^22; no tables there): exp(x) = e^n exp(f), n = floor(|x|) (n <= 15 in the top chunk, else e's
//          series and powers), exp(f) by bit-burst chunks from f's top word (32-bit halves), the sinh series of the rest;
//          an expm1 plan above the prime logs runs dioph where exp on its grid is within them
// every integer product on one product slot of (W + 4) x (W + 4) limbs (plan/slot.hpp), the square root and the
// division on their fp routes. Contract 05: the query is pure and quotes exactly; execution never fails.
#pragma once
#include "core/fp/kernel.hpp"
#include "plan/fp.hpp"

namespace sbn4::plan {

enum class fp_exp_method : uint8_t { s_kernel = 0, dioph = 1, burst = 2 };

struct fp_exp_plan {
    int64_t k;               // the result's limbs: fp::exp_need, resp. fp::expm1_need (0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound
    uint32_t threads;        // the widest team the products may use
    uint8_t method;          // fp_exp_method
    uint8_t m1;              // expm1
    uint8_t J;               // the bit-burst chunks before the series at the plan's W (dioph: a run at a smaller W
                             // takes that W's; burst: from f's top limb)
    uint8_t reserved;
};
static_assert(sizeof(fp_exp_plan) == 24 && std::is_trivially_copyable_v<fp_exp_plan> &&
              std::has_unique_object_representations_v<fp_exp_plan>);

// The largest k of the dioph method (W + 1 working limbs and two more of x within the prime logs' limbs)
int64_t fp_exp_dioph_max() noexcept;
// The largest k a plan takes (unsupported above): exp's 2^22, expm1's where exp on its grid (4 k / 3 + 3 limbs) is
// within it
int64_t fp_exp_kmax(bool m1) noexcept;

// The query (pure, no allocation): ok; insufficient (subject::memory_bytes, needed = the quote) below the limits'
// memory; unsupported (subject::size_limit) above the methods' range. k > 0.
status fp_exp_query(int64_t k, bool m1, const mul_limits &, fp_exp_plan &, const tuning &tu = default_tuning()) noexcept;
// z (k limbs) = exp(x), resp. exp(x) - 1, within 2^leps for every leps with need(x, leps) = plan.k (the grid L2 =
// top(x) - k); e.stack plan.frame_bytes of room (rewound), e.team plan.threads ranks (none for 1). Never fails.
fp::fxr fp_exp_execute(const fp_exp_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                       const tuning &tu = default_tuning()) noexcept;
// One call: the query in the frame's room and the team's width, then the run; fails only as the query does (z and out
// untouched).
status fp_exp_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps, bool m1,
                    const tuning &tu = default_tuning()) noexcept;

// The calls (api/fp.hpp's fp::exp, fp::expm1): the S kernel inline to fp_inline_max, the S kernel or the plan above
// (fp_exp_fresh). z: fp::exp_need(x, leps), resp. fp::expm1_need(x, leps) limbs, disjoint from x.
[[nodiscard]] inline status fp_exp_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp exp: input and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::exp_need(x, leps), x), "fp exp: z disjoint from the input");
    if (fp::exp_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_exp(z, &x, leps);
        return ok_status();
    }
    return fp_exp_fresh(e, out, z, x, leps, false, tu);
}
[[nodiscard]] inline status fp_expm1_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                          const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp expm1: input and leps");
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::expm1_need(x, leps), x), "fp expm1: z disjoint from the input");
    if (fp::exp_need(x, leps) <= fp_inline_max && fp::expm1_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_expm1(z, &x, leps);
        return ok_status();
    }
    return fp_exp_fresh(e, out, z, x, leps, true, tu);
}

}  // namespace sbn4::plan
