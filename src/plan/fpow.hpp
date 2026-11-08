// SPDX-License-Identifier: LGPL-3.0-or-later
// x^(1/n) for a word n (docs/design/functions.md 4.1; docs/proofs/fp-pow.md; owner 2026-11-06: "开始做0,1两步", roadmap
// phase 0 item 3; the public sbn4::fp::root in api/fp.hpp): compositions of other fp calls at every size (each on its own
// tier and route: the S kernels inline, the plans above), by n (and, for Newton, k: fp_root_route_default):
//   n = 1: |x| cut to the grid;
//   n = 2, 3: sqrt, cbrt of x fitted to k + 2 limbs, one limb finer than the result's grid, then cut;
//   n >= 4: exp(log(s) / n), s = |x| fitted to k + 2 limbs: log on grid -(k + 1), the quotient by n floored on that grid,
//     exp one limb finer than the result's grid, then cut;
//   or Newton's inverse root y -> y + y (1 - s y^n) / n from a double's 45 bits, doubling to 64 k + 8 bits, then
//     1 / y one limb finer than the result's grid, then cut (n <= 2^16, where measured faster).
// Odd n: the sign of x; even n and x < 0, n = 0: unsupported (subject::domain), z and out untouched. With an exp basis
// (plan/fexp.hpp) the exp and log take it where they do (a basis of at least fp_root_basis_k(k) limbs).
#pragma once
#include "common/plan_shape.hpp"
#include "gen/entries.hpp"
#include "core/fp/kernel.hpp"
#include "plan/fexp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <type_traits>

namespace sbn4::plan {

enum class fp_root_route : uint8_t { copy = 0, sqrt = 1, cbrt = 2, exp_log = 3, newton = 4 };
// Newton's inverse root (docs/proofs/fp-pow.md section 4b) takes 4 <= n <= fp_root_newton_nmax at any k (to
// fp_root_newton_kmax);
// to fp_root_newton_inline_kmax its products and the inverse run inline (no frame), above it on fitted operands at quoted
// shapes; the default takes it where it was measured faster (fp_root_route_default)
inline constexpr uint64_t fp_root_newton_nmax = uint64_t(1) << 16;
inline constexpr int64_t fp_root_newton_inline_kmax = 180;
fp_root_route fp_root_route_default(int64_t k, uint64_t n) noexcept;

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
SBN4_PLAN_SHAPE(fp_root_plan, plan_bytes_composite);

// The largest k a plan takes (the pieces' ranges, less the guard limbs): for n > fp_root_newton_nmax (exp and log)
// fp_root_kmax, for n <= fp_root_newton_nmax (copy, sqrt, cbrt, Newton's inverse root: products, divisions and square
// roots; 2026-11-08, p(n)'s roots of exp(C)) fp_root_newton_kmax, exp's range less the guard
int64_t fp_root_kmax() noexcept;
int64_t fp_root_newton_kmax() noexcept;
// The exp basis's limbs a call at k takes (its log and exp run at up to k + 3 limbs; plan/fhyp.hpp's fp_hyp_basis_k)
constexpr int64_t fp_root_basis_k(int64_t k) noexcept { return k + 3; }
// The plan at k for the index n (n >= 1): ok, insufficient (needed = the quote) below the limits' memory, unsupported
// (subject::size_limit) above n's bound (fp_root_kmax: limit fp_root_limbs; fp_root_newton_kmax: fp_root_newton_limbs).
status fp_root_query(int64_t k, uint64_t n, const mul_limits &, fp_root_plan &, const tuning &tu = default_tuning(),
                     const fp_exp_basis *basis = nullptr) noexcept;
// The same with the route forced (probes, gates): unsupported where the route cannot take (k, n)
status fp_root_query_route(int64_t k, uint64_t n, fp_root_route, const mul_limits &, fp_root_plan &,
                           const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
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

// ---- x^y (docs/proofs/fp-pow.md sections 7-10): an integer y with |y| < 2^fp_pow_power_bits by binary powering on x fitted
// to k + 3 limbs (each product to k + 3 limbs, then the inverse for y < 0); any other y by exp(y log |x|): log on x
// fitted to k + 2 + ye limbs at k + 2 + ye limbs (ye = max(y.e, 0): its absolute grid below B^-(k + 1 + ye)), the
// product with y (both fitted to k + 3 limbs) to k + 3 limbs, exp at k + 3 limbs. x < 0: y an integer, the sign (-1)^y,
// else unsupported (subject::domain); |x|^y beyond the format: unsupported (subject::size_limit); x = 1: 1. ----
enum class fp_pow_route : uint8_t { power = 0, exp_log = 1 };
inline constexpr int fp_pow_power_bits = 16;
struct fp_pow_plan {
    int64_t k;               // the result's limbs: fp::pow_need (0: zero)
    int64_t ye;              // exp_log: the largest max(y.e, 0) it serves
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound
    uint32_t threads;        // the widest team the pieces may use
    uint8_t route;           // fp_pow_route
    uint8_t pad[3];
};
static_assert(sizeof(fp_pow_plan) == 32 && std::is_trivially_copyable_v<fp_pow_plan> &&
              std::has_unique_object_representations_v<fp_pow_plan>);
SBN4_PLAN_SHAPE(fp_pow_plan, plan_bytes_composite);
// The route of y, and its ye
constexpr fp_pow_route fp_pow_route_of(const fp::fx &y) noexcept {
    return fp::pow_y_integer(y) && y.e == 1 && fp::len(y.ns) == 1 && y.d[0] < (uint64_t(1) << fp_pow_power_bits)
               ? fp_pow_route::power : fp_pow_route::exp_log;
}
constexpr int64_t fp_pow_ye(const fp::fx &y) noexcept { return y.e > 0 ? y.e : 0; }
// The largest k + ye a plan takes
int64_t fp_pow_kmax() noexcept;
// The exp basis's limbs a call at k takes for a y of ye (its log runs at k + 2 + ye limbs, its exp at k + 3)
constexpr int64_t fp_pow_basis_k(int64_t k, int64_t ye) noexcept { return k + 3 + ye; }
// The plan at k for y's route and ye: ok, insufficient (needed = the quote) below the limits' memory, unsupported
// (subject::size_limit) above fp_pow_kmax.
status fp_pow_query(int64_t k, const fp::fx &y, const mul_limits &, fp_pow_plan &, const tuning &tu = default_tuning(),
                    const fp_exp_basis *basis = nullptr) noexcept;
// z (k limbs) = x^y within 2^leps for every leps with pow_need(x, y, leps) = plan.k (x, y in the domain, y of the plan's
// route and at most its ye); e.stack plan.frame_bytes of room (rewound). Never fails.
fp::fxr fp_pow_execute(const fp_pow_plan &, const exec &e, fp::limb *z, const fp::fx &x, const fp::fx &y,
                       const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
status fp_pow_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, const fp::fx &y, int64_t leps,
                    const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
// The call (api/fp.hpp's fp::pow): z has room for fp::pow_need(x, y, leps) limbs, disjoint from x and y
[[nodiscard]] inline status fp_pow_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, const fp::fx &y,
                                        int64_t leps, const tuning &tu = default_tuning(),
                                        const fp_exp_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && fp::detail::valid(y) && leps <= fp::max_leps && leps >= -fp::max_leps,
                 "fp pow: inputs and leps");
    if ((x.ns & fp::sign_bit) && !fp::pow_y_integer(y)) return status{code::unsupported, subject::domain, 0, 0, 0};
    const int64_t k = fp::pow_need(x, y, leps);
    if (k >= fp::pow_over) return status{code::unsupported, subject::size_limit, spec::limit_fp_pow_format.id, uint64_t(k), uint64_t(fp_pow_kmax())};
    SBN4_REQUIRE(fp::detail::disjoint(z, k, x) && fp::detail::disjoint(z, k, y), "fp pow: z disjoint from the inputs");
    return fp_pow_fresh(e, out, z, x, y, leps, tu, basis);
}

}  // namespace sbn4::plan
