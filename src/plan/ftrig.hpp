// SPDX-License-Identifier: LGPL-3.0-or-later
// sin, cos, tan, atan, asin, acos, atan2 (docs/design/functions.md 4.4, 4.5, 7 step 5; docs/proofs/fp-trig.md; the public
// sbn4::fp::sin .. atan2 in api/fp.hpp): the S kernel (core/fp/trig.cpp) within its tier (k <= trig_max_limbs, x.e <=
// trig_max_exp for sin / cos / tan, tan near a pole: k + 2 lz + 3 <= 510); above it sin, cos, tan and atan by the plan
// (plan/ftrig.cpp; docs/proofs/fp-trig.md sections 10-16): exp(i t) by exp's bit-burst on a complex binary splitting
// after the reduction mod pi / 2 (pi / 2 from the table to 1040 limbs, else 2 atan(1)), atan by its dual (the angle read
// from V / U, the vector rotated back by each chunk, one division and the odd series); asin, acos, atan2 above the S tier
// by the same angle (docs/proofs/fp-trig.md 21, 22: the first octant, pi / 2 and pi around it; asin, acos with c =
// sqrt(1 - x^2) to relative precision). sin, cos, tan with x.e > trig_max_exp: unsupported for now
// (subject::size_limit). Outside the domain (asin, acos: |x| > 1; atan2: both zero): unsupported, subject::domain, z and
// out untouched.
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "plan/fexp.hpp"
#include "plan/fp.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <type_traits>

namespace sbn4::plan {

namespace trig_detail {
inline status size_limit(uint32_t id, int64_t k, int64_t lim) noexcept {
    return status{code::unsupported, subject::size_limit, id, uint64_t(k), uint64_t(lim)};
}
inline status domain() noexcept { return status{code::unsupported, subject::domain, 0, 0, 0}; }
}  // namespace trig_detail

enum class fp_trig_fn : uint8_t { sin = 0, cos = 1, tan = 2, atan = 3, asin = 4, acos = 5, atan2 = 6 };

// ---- the trig basis (owner 2026-11-06: "还是类似exp/log一样，可以做个带显示存表的接口"; docs/proofs/fp-trig.md 17-19):
// the angles theta_j = 2 arg(pi_j) of the first n Gaussian primes pi_j = a_j + i b_j (a_j > b_j > 0 by norm N_j = a_j^2
// + b_j^2: 1 + i, 2 + i, 3 + 2i, 4 + i, ...; theta_0 = pi / 2) and the lattice levels of the reduction by them, built by
// series/trig_basis.hpp into one flat block the caller holds, in exp's basis layout (plan/fexp.hpp): the head (its own
// magic), the norms N_j in the primes' place, the weights, the rows theta_j B^L (L + 1 limbs, the units on top), the
// levels. A call with a basis takes it above the S tier where the result's working limbs are within the basis's L - 3:
// v = c_0 pi / 2 + sum_(j >= 1) c_j theta_j + r (Babai's c, N = |A|^2 within fp_exp_basis_wcap bits), exp(i v) =
// i^c_0 A^2 exp(i r) / N, A = prod pi_j^c_j (conjugates for c_j < 0); atan its dual (the vector rotated by conj(A)^2).
inline constexpr uint64_t fp_trig_basis_magic = 0x3142525450344e42ull;   // "BN4PTRB1"
inline constexpr uint32_t fp_trig_basis_version = 1;
#ifndef TRIG_BASIS_WFAC
#define TRIG_BASIS_WFAC 1
#endif
// the weight bound: N = |A|^2 within fp_trig_basis_wfac 64 Wd bits (Wd the working limbs; and fp_exp_basis_wcap)
inline constexpr int64_t fp_trig_basis_wfac = TRIG_BASIS_WFAC;
struct fp_trig_basis {
    fp_exp_basis v;   // the block in exp's layout (primes: the norms N_j; logs: the angles theta_j)
    uint32_t ga[fp_exp_basis_primes_max], gb[fp_exp_basis_primes_max];   // pi_j = ga_j + i gb_j (from N_j at the open)
};
// The view of the block at data (8-byte aligned): ok; integrity if its head, size or hash does not hold (out untouched)
status fp_trig_basis_open(const void *data, uint64_t bytes, fp_trig_basis &out) noexcept;
// For the build (series/trig_basis.cpp): out (L + 1 limbs, the units on top) = 2 atan(b / a) B^L within 2 units (a >=
// b > 0, a < 2^32), by the planned atan at L + 1 limbs; e.stack fp_trig_angle_bytes(L) of room (rewound), e.team the
// threads' ranks (none for 1)
uint64_t fp_trig_angle_bytes(int64_t L, uint32_t threads, const tuning &tu = default_tuning()) noexcept;
void fp_trig_angle(const exec &e, fp::limb *out, uint64_t a, uint64_t b, int64_t L,
                   const tuning &tu = default_tuning()) noexcept;

struct fp_trig_plan {
    int64_t k;               // the result's limbs: fp::sin_need .., core::fp::tan_need (0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound (0 for the S kernel)
    uint32_t threads;        // the widest team the products may use
    uint8_t fn;              // fp_trig_fn
    uint8_t s_kernel;        // the S kernel (all but tan to trig_max_limbs; tan: decided by x at execution)
    uint8_t nb;              // the basis's primes the plan was quoted with (0: none)
    uint8_t pad;
};
static_assert(sizeof(fp_trig_plan) == 24 && std::is_trivially_copyable_v<fp_trig_plan> &&
              std::has_unique_object_representations_v<fp_trig_plan>);
SBN4_PLAN_SHAPE(fp_trig_plan, plan_bytes_composite);

// The largest k a plan takes (unsupported above): tan's working limbs near a pole (2 k + 6) within the burst's 2^22
int64_t fp_trig_kmax() noexcept;
// The query (pure, no allocation): ok; insufficient (subject::memory_bytes, needed = the quote) below the limits'
// memory; unsupported (subject::size_limit) above fp_trig_kmax. k > 0. tan quotes its plan at every k (the S kernel
// where tan_s_tier holds is chosen at execution).
status fp_trig_query(int64_t k, fp_trig_fn fn, const mul_limits &, fp_trig_plan &,
                     const tuning &tu = default_tuning(), const fp_trig_basis *basis = nullptr) noexcept;
// z (k limbs) = f(x) within 2^leps for every leps with need(x, leps) = plan.k (not atan2); sin, cos, tan: x.e <= trig_max_exp;
// asin, acos: |x| <= 1;
// tan: the pole's zero limbs lz <= k (core::fp::tan_need's). e.stack plan.frame_bytes of room (rewound), e.team
// plan.threads ranks (none for 1). Never fails.
fp::fxr fp_trig_execute(const fp_trig_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                        const tuning &tu = default_tuning(), const fp_trig_basis *basis = nullptr) noexcept;
// atan2's (a plan of fn atan2): z (k limbs) = atan2(y, x) within 2^leps for every leps with atan2_need(y, x, leps) = plan.k
fp::fxr fp_atan2_execute(const fp_trig_plan &, const exec &e, fp::limb *z, const fp::fx &y, const fp::fx &x,
                         const tuning &tu = default_tuning(), const fp_trig_basis *basis = nullptr) noexcept;
// One call: the S kernel within its tier, else the query in the frame's room and the team's width and the run; fails
// only as the query does, or unsupported (size_limit) for x.e > trig_max_exp (sin, cos, tan) and tan's lz > k
// (z and out untouched)
status fp_trig_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps, fp_trig_fn fn,
                     const tuning &tu = default_tuning(), const fp_trig_basis *basis = nullptr) noexcept;
status fp_atan2_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &y, const fp::fx &x, int64_t leps,
                      const tuning &tu = default_tuning(), const fp_trig_basis *basis = nullptr) noexcept;

// The calls: z has room for the function's need (fp::sin_need .., core::fp::tan_need), disjoint from the inputs.
[[nodiscard]] inline status fp_sin_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp sin: input and leps");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::sin, tu);
}
[[nodiscard]] inline status fp_cos_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp cos: input and leps");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::cos, tu);
}
[[nodiscard]] inline status fp_tan_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp tan: input and leps");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::tan, tu);
}
[[nodiscard]] inline status fp_atan_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp atan: input and leps");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::atan, tu);
}
// The same with a basis (api/fp.hpp; the S kernel's range does not read it)
[[nodiscard]] inline status fp_sin_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const fp_trig_basis &basis, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp sin: input and leps");
    SBN4_REQUIRE(basis.v.head, "fp sin: an open basis");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::sin, tu, &basis);
}
[[nodiscard]] inline status fp_cos_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const fp_trig_basis &basis, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp cos: input and leps");
    SBN4_REQUIRE(basis.v.head, "fp cos: an open basis");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::cos, tu, &basis);
}
[[nodiscard]] inline status fp_tan_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const fp_trig_basis &basis, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp tan: input and leps");
    SBN4_REQUIRE(basis.v.head, "fp tan: an open basis");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::tan, tu, &basis);
}
[[nodiscard]] inline status fp_atan_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const fp_trig_basis &basis, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp atan: input and leps");
    SBN4_REQUIRE(basis.v.head, "fp atan: an open basis");
    return fp_trig_fresh(e, out, z, x, leps, fp_trig_fn::atan, tu, &basis);
}
[[nodiscard]] inline status fp_asin_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                         bool acos_, const tuning &tu = default_tuning(),
                                         const fp_trig_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp asin, acos: input and leps");
    if (!fp::asin_domain(x)) return trig_detail::domain();
    return fp_trig_fresh(e, out, z, x, leps, acos_ ? fp_trig_fn::acos : fp_trig_fn::asin, tu, basis);
}
[[nodiscard]] inline status fp_atan2_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &y, const fp::fx &x,
                                          int64_t leps, const tuning &tu = default_tuning(),
                                          const fp_trig_basis *basis = nullptr) noexcept {
    SBN4_REQUIRE((!fp::len(y.ns) || fp::detail::valid(y)) && (!fp::len(x.ns) || fp::detail::valid(x)) &&
                 leps <= fp::max_leps && leps >= -fp::max_leps, "fp atan2: inputs and leps");
    if (!fp::len(y.ns) && !fp::len(x.ns)) return trig_detail::domain();
    return fp_atan2_fresh(e, out, z, y, x, leps, tu, basis);
}

}  // namespace sbn4::plan
