// SPDX-License-Identifier: LGPL-3.0-or-later
// Elementary functions of real balls (contract 04 "ball 上的函数"; roadmap phase 1 item 3): f(x) for x = [m +- r] at a
// precision p in bits, the midpoint by the fp function (api/fp.hpp) and the radius by a bound of |f'| over the ball:
//   exp        R = |e^m| (e^r - 1)                     expm1   R = (1 + |expm1 m|) (e^r - 1)
//   log        R = r / (m - r)                         log1p   R = r / (1 + m - r)   (the ball in the domain)
//   sin, cos   R = min(r, 2)                           tan     R = r / (|cos m| - r)^2, |cos m| = 1 / sqrt(1 + tan^2 m)
//   atan       R = r / max(1, d^2)                     asin, acos  R = r / sqrt(1 - (|m| + r)^2)
//   sinh       R = r (|sinh m| + 1) e^r                cosh    R = r cosh(m) e^r
//   tanh       R = min(r, 2)                           asinh   R = r / max(1, d)
//   acosh      R = r / sqrt((m - r)^2 - 1)             atanh   R = r / (1 - (|m| + r)^2)
//   cbrt       R = r / (3 d^(2/3)) for |m| > 2 r, else 2 cbrt(|m| + r)
// (d = max(|m| - r, 0); |f(m)| bounded by the computed midpoint plus 2^leps). A ball outside or touching the edge of the
// domain (log, log1p, asin, acos, acosh, atanh, tan across a pole), an input radius +inf or a result beyond the format:
// the midpoint 0 and the radius +inf; sin, cos of an argument beyond the fp range (x.e > 512): [0 +- 1]. A zero midpoint
// takes f(0) (0, 1, or acos's pi / 2) and the same bounds at 0.
// The midpoint's leps: a double estimate of |f(m)|'s top bit (libm on m's top 53 bits; the fp tops where the double range
// ends) minus p - guard_bits, not below the trim of R's estimated size; when the result shows the estimate was high by
// more than 3 bits (an ill-conditioned or near-zero value), once more at most 128 bits finer. Precision: p bits of the
// result for exact, well-conditioned inputs; near a zero of f (sin near k pi, log near 1 ...) at most 128 bits more than
// the first estimate. The need covers both runs.
// Statuses only as the fp functions above their inline range (contract 02: insufficient room on e.stack). Single-run
// calls leave out and z untouched on failure; two-run estimated calls (fn_call, atan2, pow, root) may write z on the
// first run before the finer second run returns insufficient (out stays untouched; cxx::Ball resets z to [0 +- inf]).
#pragma once
#include "ball/ball.hpp"
#include "series/constant.hpp"

namespace sbn4::ball {

enum class fn : uint8_t {
    exp, expm1, log, log1p, sin, cos, tan, atan, asin, acos, sinh, cosh, tanh, asinh, acosh, atanh, cbrt,
};
inline constexpr int fn_count = 17;
const char *fn_name(fn f) noexcept;

// The midpoint's limbs f(x) at p takes (z's room)
int64_t fn_need(fn f, const bx &x, int64_t p) noexcept;
// out = f(x) at precision p; z has room for fn_need(f, x, p) limbs, disjoint from x's limbs
[[nodiscard]] status fn_call(fn f, const exec &e, bxr &out, limb *z, const bx &x, int64_t p) noexcept;

#define SBN4_BALL_FN(name)                                                                                              \
    [[nodiscard]] inline status name(const exec &e, bxr &out, limb *z, const bx &x, int64_t p) noexcept {              \
        return fn_call(fn::name, e, out, z, x, p);                                                                      \
    }
SBN4_BALL_FN(exp)
SBN4_BALL_FN(expm1)
SBN4_BALL_FN(log)
SBN4_BALL_FN(log1p)
SBN4_BALL_FN(sin)
SBN4_BALL_FN(cos)
SBN4_BALL_FN(tan)
SBN4_BALL_FN(atan)
SBN4_BALL_FN(asin)
SBN4_BALL_FN(acos)
SBN4_BALL_FN(sinh)
SBN4_BALL_FN(cosh)
SBN4_BALL_FN(tanh)
SBN4_BALL_FN(asinh)
SBN4_BALL_FN(acosh)
SBN4_BALL_FN(atanh)
SBN4_BALL_FN(cbrt)
#undef SBN4_BALL_FN

// atan2(y, x): R = (pi / 2) (ry + rx) / max(|my|, |mx|); +inf when the box reaches the origin or crosses the cut (y
// around 0 with ry > 0 and x not positive)
int64_t atan2_need(const bx &y, const bx &x, int64_t p) noexcept;
[[nodiscard]] status atan2(const exec &e, bxr &out, limb *z, const bx &y, const bx &x, int64_t p) noexcept;
// x^y: y = 0 exactly: 1; x around 0: only an exact positive word y (n rx (|mx| + rx)^(n - 1)); x < 0: only an exact
// integer y; else by w = y log|x|: R = |x^y| (e^dw - 1), dw = ry (|log mx| + Lr) + |my| Lr, Lr = rx / (|mx| - rx)
int64_t pow_need(const bx &x, const bx &y, int64_t p) noexcept;
[[nodiscard]] status pow(const exec &e, bxr &out, limb *z, const bx &x, const bx &y, int64_t p) noexcept;
// x^(1/n), n >= 1 (odd n: x of either sign): |mx| > rx: R = rx |f| / (n d), d = |mx| - rx; an odd root
// around 0: 2 (|mx| + rx)^(1/n); an even root of a ball reaching below 0: +inf
int64_t root_need(const bx &x, uint64_t n, int64_t p) noexcept;
[[nodiscard]] status root(const exec &e, bxr &out, limb *z, const bx &x, uint64_t n, int64_t p) noexcept;

// Constants at precision p (series/constant.hpp: the catalog's formulas, their tables to 8192 fraction bits): the
// midpoint within 2^leps, leps = top - p - guard_bits (at most 2^40 bits); the radius 2^leps. Statuses as the query's
// (insufficient: e.stack's room below the plan's quote). Both calls hold the 62.5 KB query plan on the machine stack.
enum class constant : uint8_t { pi, e, log2, zeta3, catalan, gamma };
const char *constant_name(constant c) noexcept;
int64_t constant_need(constant c, int64_t p) noexcept;
[[nodiscard]] status constant_value(const exec &e, bxr &out, limb *z, constant c, int64_t p) noexcept;

// ---- prepared forms (refactor R3): one plan for the need and the run ----
// X_prepare makes what X_need and X both compute once (the domain or case, the double estimate of the result's and the
// radius's size, the precision clamped, the midpoint's limbs in .need); X with the prepared value runs it: the same need
// and results as X_need and X at p (the gates compare them bit for bit). atan2's propagated radius rides along.
struct fn_prepared {
    int64_t need;        // the midpoint's limbs (z's room)
    int64_t p;           // the precision, clamped
    int64_t tb, rtop;    // the estimate: |f(m)| < 2^tb, the propagated radius below 2^rtop
    mag R;               // atan2: the propagated radius
    uint8_t how;         // the case (each function's own)
    fn f;                // fn_prepare: the function
    uint8_t reserved[6];
};
fn_prepared fn_prepare(fn f, const bx &x, int64_t p) noexcept;
[[nodiscard]] status fn_call(const exec &e, bxr &out, limb *z, const bx &x, const fn_prepared &) noexcept;
fn_prepared atan2_prepare(const bx &y, const bx &x, int64_t p) noexcept;
[[nodiscard]] status atan2(const exec &e, bxr &out, limb *z, const bx &y, const bx &x, const fn_prepared &) noexcept;
fn_prepared pow_prepare(const bx &x, const bx &y, int64_t p) noexcept;
[[nodiscard]] status pow(const exec &e, bxr &out, limb *z, const bx &x, const bx &y, const fn_prepared &) noexcept;
fn_prepared root_prepare(const bx &x, uint64_t n, int64_t p) noexcept;
[[nodiscard]] status root(const exec &e, bxr &out, limb *z, const bx &x, uint64_t n, const fn_prepared &) noexcept;
// A constant's plan once: the series query (constant_need's without limits, constant_value's with the exec's room and
// width) within `limits`; its need is q.limbs, its frame q.frame_bytes, its team q.threads ranks. constant_value with it
// never fails (e.stack has q.frame_bytes of room, e.team at least q.threads ranks when above 1).
[[nodiscard]] status constant_prepare(constant c, int64_t p, const series::series_limits &limits,
                                      series::constant_plan &q) noexcept;
bxr constant_value(const exec &e, limb *z, const series::constant_plan &q) noexcept;

}  // namespace sbn4::ball
