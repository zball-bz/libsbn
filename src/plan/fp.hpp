// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp operations above the inline S range (docs/design/fp-large.md; owner 2026-10-26: "use the benchmark-based
// dispatcher for >200 limbs whenever possible (just like integral case)"). The S kernels (fp/kernel.hpp, k <= 512, the
// machine stack only) stay the fast path; above k = fp_inline_max each operation's measured route (plan/tuning.hpp
// fp_route) picks a method: the S kernel where it runs, or a method on the integer layer's products, its temporaries
// from the exec's value stack and its products on the exec's team. Contract 05: the query is pure and quotes exactly;
// a plan holds this level's decision only (the products are planned again at execution by the same rules); execution
// never fails. Callers use api/fp.hpp.
#pragma once
#include "fp/kernel.hpp"
#include "plan/mulmid.hpp"

namespace sbn4::plan {

// The S kernels run inline up to this k (api/fp.hpp); above it, the route.
inline constexpr int64_t fp_inline_max = 200;
static_assert(fp_inline_max + 1 == int64_t(fp_first_k_min));

// The methods (fp_entry.method), per operation:
//   mul, sqr: s_kernel, the S tier's kernel (k <= 512); full, the integer product of the operand windows
//     (sbn4::mul / sbn4::sqr), the high shape keeping its top k limbs (error < 2 units from the windows, < 1 from the
//     cut); middle (mul, the high shape), the window [k - 1, 2k) of the zero-extended long window by the other
//     (sbn4::mulmid; its c in [-1, 1] at the window's bottom limb, cut off: < 2 units, < 4 in all;
//     docs/proofs/fp-large.md).
enum class fp_method : uint8_t { s_kernel = 0, full = 1, middle = 2 };

// The plan value (contract 05: typed, fixed size, every byte defined; the products' plans are not kept).
struct fp_plan {
    int64_t k, ka, kb;       // the shape (fp::mul_shape; k <= 0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound, alignment included
    uint32_t threads;        // the widest team the products may use (the query's limits.threads)
    uint8_t op;              // fp_route_op
    uint8_t method;          // fp_method
    uint8_t full;            // the full shape (a short operand: the exact product of the windows)
    uint8_t reserved;
};
static_assert(sizeof(fp_plan) == 40 && std::is_trivially_copyable_v<fp_plan> &&
              std::has_unique_object_representations_v<fp_plan>);

// What a plan runs: the method and its integer product (mul_describe / mulmid_describe of the product's plan, queried
// again with the plan's limits).
struct fp_info {
    fp_method method;
    mul_info product;        // s_kernel: u52 (the S tier's product)
    int8_t c_min, c_max;     // middle: the window error of the middle product's plan
};

// The route's method for an operation at k > fp_inline_max (its table; without one the rule: mul the S kernel to 400,
// sqr to 512, above them full).
fp_method fp_route_method(fp_route_op, int64_t k, const tuning &tu = default_tuning()) noexcept;

// mul / sqr. The shape s = fp::mul_shape(a, b, leps) (square: one operand, a = b).
// fp_mul_query: the plan of the route's method within the limits (memory_bytes 0: none; threads: the widest team the
// products may use); pure, no allocation. ok; insufficient (subject::memory_bytes, needed = the smallest quote);
// unsupported as the products. fp_mul_query_method: one method, forced (gates, the tuner, the bench; contract 05:
// offline), unsupported when it cannot run the shape.
status fp_mul_query(const fp::mulshape &s, bool square, const mul_limits &, fp_plan &,
                    const tuning &tu = default_tuning()) noexcept;
status fp_mul_query_method(const fp::mulshape &s, bool square, fp_method, const mul_limits &, fp_plan &,
                           const tuning &tu = default_tuning()) noexcept;
// z = a * b (a for both when the plan is a square's) within 2^leps, by the plan: a and b of the queried shape at any
// exponents (L2 = ea + eb - k); z has room for mul_need limbs and overlaps neither; e.stack has plan.frame_bytes of
// room (rewound before return), e.team at least plan.threads ranks when it is above 1. Never fails.
fp::fxr fp_mul_execute(const fp_plan &, const exec &e, fp::limb *z, const fp::fx &a, const fp::fx &b,
                       const tuning &tu = default_tuning()) noexcept;
// One call (api/fp.hpp above the inline range): the route's method run where its own buffers fit the frame (the
// products then decide on the rest as sbn4::mul and sbn4::mulmid do), else the query. Fails only as the query does;
// z and out are then untouched.
status fp_mul_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &a, const fp::fx &b, int64_t leps,
                    bool square, const tuning &tu = default_tuning()) noexcept;
fp_info fp_describe(const fp_plan &, const tuning &tu = default_tuning()) noexcept;

}  // namespace sbn4::plan
