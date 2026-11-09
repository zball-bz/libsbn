// SPDX-License-Identifier: LGPL-3.0-or-later
// The Gamma family on the fp layer (docs/design/special-gamma.md 4.2, 4.3; docs/proofs/gamma-fn.md): Gamma(x), 1/Gamma(x),
// log|Gamma(x)| and psi(x) = Gamma'(x) / Gamma(x) for real x within 2^leps (fp contract: |z - f| < 2^leps). The routes
// (proof 10), chosen by measured crossovers; psi (proof 14) on both: psi(1 + u) = -R'(u) / R(u) from the same table, the
// rising factorial's derivative for the shift, and psi(z) = log z - 1/(2z) - sum (2k - 1) c_k z^-2k on the same context,
// psi(x) = psi(1 - x) - pi cot(pi x) for x < 0:
//
// Integers (x = n < 2^40, up to a measured n by precision and context; proof 15): (n - 1)! by a product tree (words of
//   terms at the leaves, nodes cut to the precision's limbs), 1/Gamma and log Gamma from it; psi(n) = H_(n-1) - gamma
//   with H = P / Q from the same tree, Euler's constant from the context, the catalog's table or the catalog.
//
// The table route (small precisions, |x| moderate; proof 11): x = r + u (r = round(x), |u| <= 1/2), 1/Gamma(1 + u) =
//   1 + sum c_i u^i from a generated table (special/gen/rgamma_taylor.hpp: 2272 bits, 64 KiB), Horner on limbs; Gamma(x)
//   = rf(1 + u, r - 1) / R (r >= 1), (-1)^|r| / (R u rf(1 - u, |r|)) (r <= 0); no context.
// Stirling's series (otherwise), x < 0 by the reflection Gamma(x) = pi / (sin(pi x) Gamma(1 - x)) (sin(pi x) from x's
//   exact fraction f as sin(pi min(f, 1 - f))):
//
//   z = x + r with r the least integer that takes z to zmin (beta p bits: the shift trades the series' terms against the
//   rising factorial); S(z) = (z - 1/2) log z - z + log sqrt(2 pi) + sum_{k=1}^{N-1} c_k z^(1-2k), c_k = B_2k / (2k (2k-1)),
//   the remainder below |c_N| z^(1-2N) (z real and positive); the sum by Horner in w = 1/z^2, each step on its own grid;
//   rf(x, r) = x (x + 1) ... (x + r - 1) by rectangular splitting (blocks of m factors: each block's integer polynomial
//   in x against x^0 .. x^m); Gamma = exp(S) / rf, 1/Gamma = rf exp(-S), log Gamma = S - log rf.
//
// The coefficients come from a context the caller holds (contract 01): built once for a precision p (gamma_ctx_query,
// gamma_ctx_execute), read by every call whose working precision is at most p (with z shifted to the context's zmin).
// The context's coefficients: exact Bernoulli numbers (special/bernoulli.hpp) where the exact value is shorter than the
// bits the term needs, floats c_k = (-1)^(k+1) F_k zeta(2k) above (F_k = 2 (2k-2)! / (2 pi)^2k down a chain, zeta's
// powers at fixed relative bits); log sqrt(2 pi), pi and Euler's constant. A call without a context builds one for its
// precision on its frame (without Euler's constant).
#pragma once
#include "common/plan_shape.hpp"
#include "common/status.hpp"
#include "core/fp/format.hpp"
#include "gen/entries.hpp"
#include "team/exec.hpp"
#include <cstdint>

namespace sbn4::special {

using limb = uint64_t;
using fp::fx;
using fp::fxr;

// status{unsupported, size_limit, gamma_limit_x}: |x| at or above 2^60; gamma_limit_xv: Gamma or 1/Gamma at |x| at or
// above 2^54 (the value's exponent beyond the format); gamma_limit_p: a context's p beyond gamma_max_p
enum : uint32_t { gamma_limit_x = 526, gamma_limit_p = 527, gamma_limit_xv = 528 };
static_assert(gamma_limit_x == spec::limit_gamma_x.id && gamma_limit_p == spec::limit_gamma_p.id &&
              gamma_limit_xv == spec::limit_gamma_xv.id);
inline constexpr int64_t gamma_max_p = int64_t(1) << 20;   // bits (a context's storage ~ p^2 / log p: 7.6 GB here)

struct gamma_limits {
    uint64_t memory_bytes = 0;   // the value stack's bytes at most (0: no limit)
    unsigned threads = 1;        // the team's ranks at most (the context's Bernoulli table, the products)
};

// One coefficient: c_k = (-1)^neg sum d[i] B^(i + e - len), d = limbs + off
struct gamma_coef {
    uint64_t off;
    uint32_t len, neg;
    int64_t e;
};
// The context (a view of the caller's storage)
struct gamma_ctx {
    int64_t p = 0;                      // the precision it serves (bits; calls at most this)
    uint64_t zmin = 0;                  // calls shift x to z >= zmin
    uint64_t n = 0;                     // coefficients c_1 .. c_(n-1) (coef[k], coef[0] unused)
    const gamma_coef *coef = nullptr;
    const limb *limbs = nullptr;
    gamma_coef ls{};                    // log sqrt(2 pi) (absolute error below 2^-(p + 16))
    gamma_coef pi{};                    // pi (absolute error below 2^-(p + 20))
    gamma_coef eg{};                    // Euler's constant (absolute error below 2^-(p + 20); len 0 in a context
                                        // built for one call)
};

// The context's plan (a job plan, contract 05)
struct gamma_ctx_plan {
    int64_t p;
    uint64_t zmin, n, k0;      // k < k0: exact Bernoulli numbers; k >= k0: the float stream
    uint64_t limbs;            // the coefficients' limbs
    uint64_t storage_bytes;    // the caller's storage (coefficients, then limbs)
    uint64_t frame_bytes;      // execution's frame
    uint32_t threads, reserved;   // (reserved bit 0: a context for one call, its own shift)
};
SBN4_JOB_PLAN_SHAPE(gamma_ctx_plan, 64);

// The context's query (pure): ok; insufficient below the limits' memory (needed = the quote); unsupported for p outside
// [1, gamma_max_p] (gamma_limit_p).
status gamma_ctx_query(int64_t p, const gamma_limits &, gamma_ctx_plan &) noexcept;
// The context into storage (plan.storage_bytes, 8-byte aligned); e.stack plan.frame_bytes, e.team plan.threads ranks.
status gamma_ctx_execute(const gamma_ctx_plan &, const exec &e, void *storage, gamma_ctx &out) noexcept;

enum class gamma_fn : uint8_t { gamma = 0, rgamma = 1, lgamma = 2, digamma = 3 };   // digamma: psi = Gamma' / Gamma

// z's room for f(x) within 2^leps
int64_t gamma_need(const fx &x, int64_t leps, gamma_fn) noexcept;
// The frame of a call's fastest route (ctx: the context it would be given, or null)
uint64_t gamma_frame(const fx &x, int64_t leps, gamma_fn, const gamma_ctx *ctx) noexcept;
// The least frame any route of the call takes (the low-memory route, docs/proofs/gamma-fn.md 12: O(p) bits, no
// Bernoulli numbers, about 2-3 times the time of a call without a context); a call takes the fastest route its room holds
uint64_t gamma_frame_least(const fx &x, int64_t leps, gamma_fn, const gamma_ctx *ctx) noexcept;
// out, z = f(x) within 2^leps (z: gamma_need limbs), *sign (if given) the sign of Gamma(x); with ctx when its p covers
// the working precision, else a context built on the frame. At the poles (x = 0, -1, -2, ...) 1/Gamma is 0; Gamma and
// log|Gamma| are unsupported (domain). The route: the fastest e.stack's room holds (gamma_frame), else the low-memory one
// (gamma_frame_least). ok; insufficient (memory_bytes, needed = gamma_frame_least) when the room is below every route's;
// unsupported for |x| >= 2^60 (gamma_limit_x), and for Gamma, 1/Gamma at |x| >= 2^54 (gamma_limit_xv).
status gamma_call(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, gamma_fn,
                  const gamma_ctx *ctx = nullptr, int *sign = nullptr) noexcept;

}  // namespace sbn4::special
