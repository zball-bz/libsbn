// SPDX-License-Identifier: LGPL-3.0-or-later
// x^(1/n) for a word n (docs/design/functions.md 4.1; docs/proofs/fp-pow.md; owner 2026-11-06: "开始做0,1两步", roadmap
// phase 0 item 3; the public sbn4::fp::root in api/fp.hpp): compositions of other fp calls at every size (each on its own
// tier and route: the S kernels inline, the plans above), by n:
//   n = 1: |x| cut to the grid;
//   n = 2, 3: sqrt, cbrt of x fitted to k + 2 limbs, one limb finer than the result's grid, then cut;
//   n >= 4: exp(log(s) / n), s = |x| fitted to k + 2 limbs: log on grid -(k + 1), the quotient by n floored on that grid,
//     exp one limb finer than the result's grid, then cut.
// Odd n: the sign of x; even n and x < 0, n = 0: unsupported (subject::domain), z and out untouched. With an exp basis
// (plan/fexp.hpp) the exp and log take it where they do (a basis of at least fp_root_basis_k(k) limbs).
#pragma once
#include "core/fp/kernel.hpp"
#include "plan/fexp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <type_traits>

namespace sbn4::plan {

enum class fp_root_route : uint8_t { copy = 0, sqrt = 1, cbrt = 2, exp_log = 3 };

struct fp_root_plan {
    int64_t k;               // the result's limbs: fp::root_need (0: zero)
    uint64_t n;              // the root's index
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound
    uint32_t threads;        // the widest team the pieces may use
    uint8_t route;           // fp_root_route
    uint8_t pad[3];
};
static_assert(sizeof(fp_root_plan) == 32 && std::is_trivially_copyable_v<fp_root_plan> &&
              std::has_unique_object_representations_v<fp_root_plan>);

// The largest k a plan takes (the pieces' ranges, less the guard limbs)
int64_t fp_root_kmax() noexcept;
// The exp basis's limbs a call at k takes (its log and exp run at up to k + 3 limbs; plan/fhyp.hpp's fp_hyp_basis_k)
constexpr int64_t fp_root_basis_k(int64_t k) noexcept { return k + 3; }
// The plan at k for the index n (n >= 1): ok, insufficient (needed = the quote) below the limits' memory, unsupported
// (subject::size_limit) above fp_root_kmax.
status fp_root_query(int64_t k, uint64_t n, const mul_limits &, fp_root_plan &, const tuning &tu = default_tuning(),
                     const fp_exp_basis *basis = nullptr) noexcept;
// z (k limbs) = x^(1/n) within 2^leps for every leps with root_need(x, n, leps) = plan.k (x in the domain); e.stack
// plan.frame_bytes of room (rewound), e.team plan.threads ranks (none for 1). Never fails.
fp::fxr fp_root_execute(const fp_root_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                        const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
// One call: the run in the frame's room, else the query with the room and the planned run; fails only as the query does
// (z and out untouched). x in the domain, n >= 1.
status fp_root_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, uint64_t n, int64_t leps,
                     const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;

// The call (api/fp.hpp's fp::root): z has room for fp::root_need(x, n, leps) limbs, disjoint from x
[[nodiscard]] inline status fp_root_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, uint64_t n,
                                         int64_t leps, const tuning &tu = default_tuning(),
                                         const fp_exp_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp root: input and leps");
    if (!n || (!(n & 1) && (x.ns & fp::sign_bit) && fp::len(x.ns))) return status{code::unsupported, subject::domain, 0, 0, 0};
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::root_need(x, n, leps), x), "fp root: z disjoint from the input");
    return fp_root_fresh(e, out, z, x, n, leps, tu, basis);
}

}  // namespace sbn4::plan
