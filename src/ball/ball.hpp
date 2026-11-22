// SPDX-License-Identifier: LGPL-3.0-or-later
// Real balls (contract 04 "ball"; docs/design/ball-radius.md; roadmap phase 1 item 3): [m +- r], the midpoint an fp value
// (core/fp/format.hpp; zero allowed: len 0), the radius a mag (ball/mag.hpp). Each operation f takes a precision p in bits
// and returns a ball containing f(x) for every x of the input balls:
//   - the midpoint by the fp operation at leps = (a cheap upper bound of |f(m)|'s top bit) - p - guard_bits, aligned to
//     the kernel's grid (the kernel's bound 2^(64 L + c) is then exactly 2^leps); never finer than R's exponent -
//     trim_bits (contract 04's midpoint trim: R = the propagated radius);
//   - the radius = R (the input radii through the standard formulas, rounded up) + 2^leps, the 2^leps left out where the
//     fp operation's O(1) exactness test holds (add, sub, mul, sqr).
// Never fails mathematically (contract 04): a divisor containing 0, sqrt of a ball reaching below 0, an input radius
// +inf, or a result beyond the fp exponent range give the midpoint 0 and the radius +inf; a result below the range gives
// the midpoint 0 and a radius covering it. Statuses only as the fp operations above their inline range (contract 02:
// insufficient room on e.stack, sizes beyond the products' limits); out and z then untouched.
// Each operation has a need (the midpoint's limbs: z has room for them, disjoint from the inputs' limbs). Known gap
// (2026-11-06): add / sub take leps from the larger operand, so exact operands that cancel keep p bits of the larger one
// (arb rounds to p bits of the result).
// Speed (the pilot, bench/runs/2026-11-06_ball/README.md): each plan has an inline path for its common cases (exact
// inputs: leps and 2^leps only; radii within +-dq_lim: the formula in doubles, one rounding up at its end) and an out of
// line general path (zero midpoints, the range ends, radii beyond dq_lim: the same formulas as templates over the fast or
// the slow, integer mag, arithmetic). add, mul and sqr take leps from the exponents alone, so the midpoint's kernel need not
// wait for the radius.
#pragma once
#include "api/fp.hpp"
#include "ball/mag.hpp"

namespace sbn4::ball {

using fp::fx;
using fp::fxr;
using fp::limb;

struct bx {    // an input ball: m's limbs the caller's
    fx m;
    mag r;
};
struct bxr {   // a result: m's limbs in the caller's z
    fxr m;
    mag r;
};

inline constexpr int64_t guard_bits = 4;    // the midpoint's error below 2^(top - p - 4)
inline constexpr int64_t trim_bits = 32;    // and not below 2^(e(R) - 32): at most R 2^-31 more radius
inline constexpr int64_t max_prec = int64_t(1) << 58;
#define SBN4_BALL_INLINE [[gnu::always_inline]] inline

namespace detail {
constexpr bool is_zero(const fx &x) noexcept { return fp::len(x.ns) == 0; }
constexpr bool is_neg(const fx &x) noexcept { return (x.ns & fp::sign_bit) && fp::len(x.ns); }
// |x| < 2^top_bits(x), |x| >= 2^(top_bits(x) - 1); x nonzero
constexpr int64_t top_bits(const fx &x) noexcept { return 64 * x.e - __builtin_clzll(x.d[fp::len(x.ns) - 1]); }
// upper and lower bounds of |x| as mags (0 for zero); O(1): limbs below the top two count as nonzero
constexpr mag mag_of(const fx &x) noexcept {
    const int64_t n = fp::len(x.ns);
    if (!n) return mag_zero();
    return mag_of_limbs(x.d[n - 1], n >= 2 ? x.d[n - 2] : 0, n >= 3, x.e - 1);
}
constexpr mag mag_low(const fx &x) noexcept {
    const int64_t n = fp::len(x.ns);
    if (!n) return mag_zero();
    return mag_low_of_limbs(x.d[n - 1], n >= 2 ? x.d[n - 2] : 0, x.e - 1);
}
constexpr fx neg(const fx &x) noexcept { return fx{x.d, x.e, fp::len(x.ns) ? x.ns ^ fp::sign_bit : 0}; }

// The radius arithmetic of the formulas: fast (dq: doubles, one rounding to a mag at the end) when every radius exponent is
// within +-dq_lim, else slow (the integer mag operations, any exponent). Both give upper bounds; up / low bound |x| of a
// midpoint from above / below.
struct slow {
    using t = mag;
    static t of(const mag &a) noexcept { return a; }
    static t zero() noexcept { return mag_zero(); }
    static t up(const fx &x) noexcept { return mag_of(x); }
    static t low(const fx &x) noexcept { return mag_low(x); }
    static t add(const t &a, const t &b) noexcept { return mag_add(a, b); }
    static t sum(const t &a, const t &b, const t &c, const t &d) noexcept { return mag_add(mag_add(a, b), mag_add(c, d)); }
    static t mul(const t &a, const t &b) noexcept { return mag_mul(a, b); }
    static t twice(const t &a) noexcept { return mag_mul_2exp(a, 1); }
    static t div(const t &a, const t &b) noexcept { return mag_div(a, b); }
    static t sub_low(const t &a, const t &b) noexcept { return mag_sub_lower(a, b); }
    static t rsqrt(const t &a) noexcept { return mag_rsqrt(a); }
    static t pow2(int64_t k) noexcept { return mag_pow2(k); }
    static bool is_zero(const t &a) noexcept { return mag_is_zero(a); }
    static int64_t top(const t &a) noexcept { return a.e; }
    static mag get(const t &a) noexcept { return a; }
};
struct fast {
    using t = dq;
    static t of(const mag &a) noexcept { return dq_of(a); }
    static t zero() noexcept { return dq{0, 0}; }
    // |x| < (X + 1) 2^k with X x's top 64 bits: double(X) within 2^-53 (an upper chain's rounding); low: X's top 53 bits
    static t up(const fx &x) noexcept {
        const int64_t n = fp::len(x.ns);
        const limb t1 = x.d[n - 1], t2 = n >= 2 ? x.d[n - 2] : 0;
        const int c = __builtin_clzll(t1);
        const limb X = c ? (t1 << c) | (t2 >> (64 - c)) : t1;
        return dq{double(X), 64 * (x.e - 1) - c};
    }
    static t low(const fx &x) noexcept {
        const int64_t n = fp::len(x.ns);
        const limb t1 = x.d[n - 1], t2 = n >= 2 ? x.d[n - 2] : 0;
        const int c = __builtin_clzll(t1);
        const limb X = c ? (t1 << c) | (t2 >> (64 - c)) : t1;
        return dq{double(X >> 11), 64 * (x.e - 1) - c + 11};
    }
    static t add(const t &a, const t &b) noexcept { return dq_add(a, b); }
    static t sum(const t &a, const t &b, const t &c, const t &d) noexcept { return dq_sum(a, b, c, d); }
    static t mul(const t &a, const t &b) noexcept { return dq_mul(a, b); }
    static t twice(const t &a) noexcept { return dq{2 * a.v, a.k}; }
    static t div(const t &a, const t &b) noexcept { return dq_div(a, b); }
    static t sub_low(const t &a, const t &b) noexcept { return dq_sub_low(a, b); }
    static t rsqrt(const t &a) noexcept { return dq_rsqrt(a); }
    static t pow2(int64_t k) noexcept { return dq{1.0, k}; }
    static bool is_zero(const t &a) noexcept { return !(a.v > 0); }
    static int64_t top(const t &a) noexcept { return dq_top(a); }
    static mag get(const t &a) noexcept { return dq_up(a); }
};

// The plan of one operation: how the result is made, the midpoint's leps and the result's radius
enum kind : uint8_t {
    run = 0,     // the fp operation at leps
    none = 1,    // midpoint 0, radius +inf
    zero = 2,    // midpoint 0, radius rad
    copy_a = 3,  // the first operand's midpoint cut to grid leps / 64 (add / sub with b's midpoint 0)
    copy_b = 4,  // the second's (a's midpoint 0)
};
struct plan {
    int64_t leps;   // run: the kernel's leps (aligned); copy: 64 L (the cut grid L)
    mag rad;        // the result's radius: the propagated one plus 2^leps (left out where the result is exact)
    uint8_t how;
    uint8_t reserved[7] = {};   // (contract 05: no padding)
};
inline constexpr plan none_plan{0, mag{0, mag_inf_exp}, none};
// leps for a result below 2^tb at precision p, aligned to 64 L + c (the kernel's grid L = floor((leps - c) / 64) and
// bound 2^(64 L + c)), not below the trim of the propagated radius R < 2^rtop (no_top: R = 0), within the fp range. The
// formulas of add, mul and sqr bound R's top from the exponents alone (integer operations: the midpoint's kernel need not
// wait for the radius arithmetic).
inline constexpr int64_t no_top = INT64_MIN / 4;
// r < 2^rexp(r) for a finite r (no_top: zero); clamped to +-2^61 (sums of two stay in range; rtop only steers leps, a
// clamped one costs precision or work, never containment)
constexpr int64_t rexp(const mag &r) noexcept {
    constexpr int64_t lim = int64_t(1) << 61;
    return !r.m ? no_top : r.e > lim ? lim : r.e < -lim ? -lim : r.e;
}
constexpr int64_t max2(int64_t a, int64_t b) noexcept { return a > b ? a : b; }
constexpr int64_t pick(int64_t tb, int64_t p, int64_t rtop, int c) noexcept {
    int64_t l = tb - p - guard_bits;
    l = max2(l, rtop - trim_bits);
    if (l > tb) l = tb;   // (R far above the result: the midpoint's error up to the result's size)
    if (l < -fp::max_leps + 128) l = -fp::max_leps + 128;
    return ((l - c) >> 6) * 64 + c;
}
template <class A> inline int64_t top_of(const typename A::t &R) noexcept { return A::is_zero(R) ? no_top : A::top(R); }
constexpr int64_t clamp_prec(int64_t p) noexcept { return p < 2 ? 2 : p > max_prec ? max_prec : p; }
// the radius R, plus 2^leps unless exact
// 2^leps as a mag (|leps| <= fp::max_leps: within the mag range, no clamp)
constexpr mag pow2_in(int64_t leps) noexcept { return mag{uint64_t(1) << (mag_bits - 1), leps + 1}; }
// both radii exactly 0 (zero mags: m = e = 0)
constexpr bool exact2(const mag &x, const mag &y) noexcept { return !(x.m | y.m | uint64_t(x.e) | uint64_t(y.e)); }
template <class A> inline mag with_round(const typename A::t &R, int64_t leps, bool exact) noexcept {
    if (A::is_zero(R)) return exact ? mag_zero() : mag_pow2(leps);   // (exact inputs: no radius arithmetic)
    return A::get(exact ? R : A::add(R, A::pow2(leps)));
}
// R + 2^tb for a result too small for the format (|f| < 2^tb)
template <class A> inline plan tiny(const typename A::t &R, int64_t tb) noexcept {
    return plan{0, A::get(A::add(R, A::pow2(tb))), zero};
}

// a + b: R = ra + rb
template <class A> inline plan add_plan(const bx &a, const fx &bm, const mag &br, int64_t p) noexcept {
    const bool za = is_zero(a.m), zb = is_zero(bm), rz = !a.r.m && !br.m;
    const int64_t rtop = rz ? no_top : max2(rexp(a.r), rexp(br)) + 1;
    p = clamp_prec(p);
    int64_t leps;
    bool exact;
    uint8_t how = run;
    if (za || zb) {
        if (za && zb) return plan{0, A::get(rz ? A::zero() : A::add(A::of(a.r), A::of(br))), zero};
        const fx &x = za ? bm : a.m;   // the other midpoint cut to the precision's grid
        const int64_t L = pick(top_bits(x), p, rtop, 0) >> 6;
        leps = 64 * L, exact = L <= x.e - fp::len(x.ns), how = uint8_t(za ? copy_b : copy_a);
    } else {
        const int64_t ta = top_bits(a.m), tb = top_bits(bm);
        if (max2(a.m.e, bm.e) + 1 > fp::max_exponent) return none_plan;
        leps = pick(max2(ta, tb) + 1, p, rtop, 1);
        exact = fp::addsub_exact(a.m, bm, leps);
    }
    if (rz) return plan{leps, exact ? mag_zero() : mag_pow2(leps), how};
    return plan{leps, A::get(A::sum(A::of(a.r), A::of(br), exact ? A::zero() : A::pow2(leps), A::zero())), how};
}
// a b: |x y - ma mb| <= |ma| rb + |mb| ra + ra rb
template <class A> inline plan mul_plan(const bx &a, const bx &b, int64_t p) noexcept {
    const bool za = is_zero(a.m), zb = is_zero(b.m), rz = !a.r.m && !b.r.m;
    const int64_t ea = rexp(a.r), eb = rexp(b.r), ta = za ? no_top : top_bits(a.m), tb = zb ? no_top : top_bits(b.m);
    const int64_t rtop = rz ? no_top : max2(ea + eb, max2(ta + eb, tb + ea)) + 2;
    const auto radius = [&](const typename A::t &round) {
        const typename A::t ra = A::of(a.r), rb = A::of(b.r);
        return A::get(A::sum(A::mul(ra, rb), za ? A::zero() : A::mul(A::up(a.m), rb), zb ? A::zero() : A::mul(A::up(b.m), ra),
                             round));
    };
    if (za || zb) return plan{0, rz ? mag_zero() : radius(A::zero()), zero};
    if (a.m.e + b.m.e > fp::max_exponent) return none_plan;
    if (a.m.e + b.m.e - 1 < -fp::max_exponent) return plan{0, radius(A::pow2(ta + tb)), zero};
    const int64_t leps = pick(ta + tb, clamp_prec(p), rtop, 2);
    const bool exact = fp::mul_exact(a.m, b.m, leps);
    if (rz) return plan{leps, exact ? mag_zero() : mag_pow2(leps), run};
    return plan{leps, radius(exact ? A::zero() : A::pow2(leps)), run};
}
// a^2: |x^2 - m^2| <= 2 |m| r + r^2
template <class A> inline plan sqr_plan(const bx &a, int64_t p) noexcept {
    const bool za = is_zero(a.m), rz = !a.r.m;
    const int64_t er = rexp(a.r), ta = za ? no_top : top_bits(a.m);
    const int64_t rtop = rz ? no_top : max2(2 * er, ta + er + 1) + 2;
    const auto radius = [&](const typename A::t &round) {
        const typename A::t r = A::of(a.r);
        return A::get(A::sum(A::mul(r, r), za ? A::zero() : A::twice(A::mul(A::up(a.m), r)), round, A::zero()));
    };
    if (za) return plan{0, rz ? mag_zero() : radius(A::zero()), zero};
    if (2 * a.m.e > fp::max_exponent) return none_plan;
    if (2 * a.m.e - 1 < -fp::max_exponent) return plan{0, radius(A::pow2(2 * ta)), zero};
    const int64_t leps = pick(2 * ta, clamp_prec(p), rtop, 2);
    const bool exact = fp::mul_exact(a.m, a.m, leps);
    if (rz) return plan{leps, exact ? mag_zero() : mag_pow2(leps), run};
    return plan{leps, radius(exact ? A::zero() : A::pow2(leps)), run};
}
// a / b: |x / y - ma / mb| <= (ra + |ma / mb| rb) / (|mb| - rb) for |x - ma| <= ra, |y - mb| <= rb < |mb|
template <class A> inline plan div_plan(const bx &a, const bx &b, int64_t p) noexcept {
    const typename A::t Bl = A::low(b.m), D = b.r.m ? A::sub_low(Bl, A::of(b.r)) : Bl;   // |y| >= D
    if (A::is_zero(D)) return none_plan;
    if (is_zero(a.m)) return plan{0, A::get(a.r.m ? A::div(A::of(a.r), D) : A::zero()), zero};
    typename A::t R = A::zero();
    if (a.r.m || b.r.m) R = A::div(A::add(A::of(a.r), A::mul(A::div(A::up(a.m), Bl), A::of(b.r))), D);
    const int64_t tb = top_bits(a.m) - top_bits(b.m) + 1, et = a.m.e - b.m.e + 1;
    if (et > fp::max_exponent) return none_plan;
    if (et - 1 < -fp::max_exponent) return tiny<A>(R, tb);
    const int64_t leps = pick(tb, clamp_prec(p), top_of<A>(R), 2);
    return plan{leps, with_round<A>(R, leps, false), run};
}
// 1 / b: |1 / y - 1 / mb| <= rb / (|mb| (|mb| - rb))
template <class A> inline plan inv_plan(const bx &b, int64_t p) noexcept {
    const typename A::t Bl = A::low(b.m), D = b.r.m ? A::sub_low(Bl, A::of(b.r)) : Bl;
    if (A::is_zero(D)) return none_plan;
    const typename A::t R = b.r.m ? A::div(A::div(A::of(b.r), Bl), D) : A::zero();
    const int64_t tb = 2 - top_bits(b.m), et = 1 - b.m.e + 1;
    if (et > fp::max_exponent) return none_plan;
    if (et - 1 < -fp::max_exponent) return tiny<A>(R, tb);
    const int64_t leps = pick(tb, clamp_prec(p), top_of<A>(R), 2);
    return plan{leps, with_round<A>(R, leps, false), run};
}
// sqrt: |sqrt(x) - sqrt(m)| = |x - m| / (sqrt(x) + sqrt(m)) <= r / sqrt(m) for x >= 0 in the ball; a ball reaching below
// 0 (or touching it: r >= |m|'s lower bound): +inf
template <class A> inline plan sqrt_plan(const bx &a, int64_t p) noexcept {
    typename A::t R = A::zero();
    if (a.r.m) {
        const typename A::t Ml = A::low(a.m), r = A::of(a.r);
        if (A::is_zero(A::sub_low(Ml, r))) return none_plan;
        R = A::mul(r, A::rsqrt(Ml));
    }
    const int64_t t = top_bits(a.m), tb = t >= 0 ? (t + 1) / 2 : -((-t) / 2);   // ceil(t / 2): sqrt|m| < 2^tb
    const int64_t leps = pick(tb, clamp_prec(p), top_of<A>(R), 2);
    return plan{leps, with_round<A>(R, leps, false), run};
}

// The plans: the special inputs, then the fast or the slow arithmetic
[[gnu::noinline]] inline plan add_plan_general(const bx &a, const fx &bm, const mag &br, int64_t p) noexcept {
    if (mag_is_inf(a.r) || mag_is_inf(br)) return none_plan;
    return dq_in(a.r) && dq_in(br) ? add_plan<fast>(a, bm, br, p) : add_plan<slow>(a, bm, br, p);
}
SBN4_BALL_INLINE plan add_plan(const bx &a, const fx &bm, const mag &br, int64_t p) noexcept {
    if (!is_zero(a.m) && !is_zero(bm) && max2(a.m.e, bm.e) + 1 <= fp::max_exponent) [[likely]] {
        const int64_t ta = top_bits(a.m), tb = top_bits(bm);
        if (exact2(a.r, br)) {   // exact inputs: leps, 2^leps
            const int64_t leps = pick(max2(ta, tb) + 1, clamp_prec(p), no_top, 1);
            return plan{leps, fp::addsub_exact(a.m, bm, leps) ? mag_zero() : pow2_in(leps), run};
        }
        if (dq_in(a.r) && dq_in(br)) {   // radii in the fast range: R = ra + rb (+ 2^leps), one rounding
            const int64_t leps = pick(max2(ta, tb) + 1, clamp_prec(p), max2(rexp(a.r), rexp(br)) + 1, 1);
            const dq round = fp::addsub_exact(a.m, bm, leps) ? dq{0, 0} : dq{1.0, leps};
            return plan{leps, dq_up(dq_sum(dq_of(a.r), dq_of(br), round, dq{0, 0})), run};
        }
    }
    return add_plan_general(a, bm, br, p);
}
[[gnu::noinline]] inline plan mul_plan_general(const bx &a, const bx &b, int64_t p) noexcept {
    if (mag_is_inf(a.r) || mag_is_inf(b.r)) return none_plan;
    return dq_in(a.r) && dq_in(b.r) ? mul_plan<fast>(a, b, p) : mul_plan<slow>(a, b, p);
}
SBN4_BALL_INLINE plan mul_plan(const bx &a, const bx &b, int64_t p) noexcept {
    const int64_t s = a.m.e + b.m.e;
    if (!is_zero(a.m) && !is_zero(b.m) && s <= fp::max_exponent && s - 1 >= -fp::max_exponent) [[likely]] {
        const int64_t ta = top_bits(a.m), tb = top_bits(b.m);
        if (exact2(a.r, b.r)) {
            const int64_t leps = pick(ta + tb, clamp_prec(p), no_top, 2);
            return plan{leps, fp::mul_exact(a.m, b.m, leps) ? mag_zero() : pow2_in(leps), run};
        }
        if (dq_in(a.r) && dq_in(b.r)) {   // R = |ma| rb + |mb| ra + ra rb (+ 2^leps), one rounding
            const int64_t ea = rexp(a.r), eb = rexp(b.r);
            const int64_t leps = pick(ta + tb, clamp_prec(p), max2(ea + eb, max2(ta + eb, tb + ea)) + 2, 2);
            const dq ra = dq_of(a.r), rb = dq_of(b.r);
            const dq round = fp::mul_exact(a.m, b.m, leps) ? dq{0, 0} : dq{1.0, leps};
            return plan{leps, dq_up(dq_sum(dq_mul(ra, rb), dq_mul(fast::up(a.m), rb), dq_mul(fast::up(b.m), ra), round)), run};
        }
    }
    return mul_plan_general(a, b, p);
}
[[gnu::noinline]] inline plan sqr_plan_general(const bx &a, int64_t p) noexcept {
    if (mag_is_inf(a.r)) return none_plan;
    return dq_in(a.r) ? sqr_plan<fast>(a, p) : sqr_plan<slow>(a, p);
}
SBN4_BALL_INLINE plan sqr_plan(const bx &a, int64_t p) noexcept {
    if (exact2(a.r, a.r) && !is_zero(a.m) && 2 * a.m.e <= fp::max_exponent && 2 * a.m.e - 1 >= -fp::max_exponent) [[likely]] {
        const int64_t leps = pick(2 * top_bits(a.m), clamp_prec(p), no_top, 2);
        return plan{leps, fp::mul_exact(a.m, a.m, leps) ? mag_zero() : pow2_in(leps), run};
    }
    return sqr_plan_general(a, p);
}
[[gnu::noinline]] inline plan div_plan_general(const bx &a, const bx &b, int64_t p) noexcept {
    if (mag_is_inf(a.r) || mag_is_inf(b.r) || is_zero(b.m)) return none_plan;
    return dq_in(a.r) && dq_in(b.r) ? div_plan<fast>(a, b, p) : div_plan<slow>(a, b, p);
}
SBN4_BALL_INLINE plan div_plan(const bx &a, const bx &b, int64_t p) noexcept {
    const int64_t et = a.m.e - b.m.e + 1;
    if (!is_zero(a.m) && !is_zero(b.m) && et <= fp::max_exponent && et - 1 >= -fp::max_exponent) [[likely]] {
        const int64_t tq = top_bits(a.m) - top_bits(b.m) + 1;
        if (exact2(a.r, b.r)) {
            const int64_t leps = pick(tq, clamp_prec(p), no_top, 2);
            return plan{leps, pow2_in(leps), run};
        }
        if (dq_in(a.r) && dq_in(b.r)) {   // R = (ra + |ma| / |mb| rb) / (|mb| - rb) (+ 2^leps), one rounding
            const dq Bl = fast::low(b.m), D = b.r.m ? dq_sub_low(Bl, dq_of(b.r)) : Bl;
            if (D.v > 0) {
                const dq R = dq_div(dq_add(dq_of(a.r), dq_mul(dq_div(fast::up(a.m), Bl), dq_of(b.r))), D);
                const int64_t leps = pick(tq, clamp_prec(p), dq_top(R), 2);
                return plan{leps, dq_up(dq_add(R, dq{1.0, leps})), run};
            }
        }
    }
    return div_plan_general(a, b, p);
}
[[gnu::noinline]] inline plan inv_plan_general(const bx &b, int64_t p) noexcept {
    if (mag_is_inf(b.r) || is_zero(b.m)) return none_plan;
    return dq_in(b.r) ? inv_plan<fast>(b, p) : inv_plan<slow>(b, p);
}
SBN4_BALL_INLINE plan inv_plan(const bx &b, int64_t p) noexcept {
    if (exact2(b.r, b.r) && !is_zero(b.m) && 2 - b.m.e <= fp::max_exponent) [[likely]] {
        const int64_t leps = pick(2 - top_bits(b.m), clamp_prec(p), no_top, 2);
        return plan{leps, pow2_in(leps), run};
    }
    return inv_plan_general(b, p);
}
[[gnu::noinline]] inline plan sqrt_plan_general(const bx &a, int64_t p) noexcept {
    if (mag_is_inf(a.r) || is_neg(a.m)) return none_plan;
    if (is_zero(a.m)) return a.r.m ? none_plan : plan{0, mag_zero(), zero};
    return dq_in(a.r) ? sqrt_plan<fast>(a, p) : sqrt_plan<slow>(a, p);
}
SBN4_BALL_INLINE plan sqrt_plan(const bx &a, int64_t p) noexcept {
    if (!is_zero(a.m) && !is_neg(a.m)) [[likely]] {
        const int64_t t = top_bits(a.m), tb = t >= 0 ? (t + 1) / 2 : -((-t) / 2);
        if (exact2(a.r, a.r)) {
            const int64_t leps = pick(tb, clamp_prec(p), no_top, 2);
            return plan{leps, pow2_in(leps), run};
        }
        if (dq_in(a.r)) {   // R = r / sqrt(|m|) (+ 2^leps), one rounding; r below |m|
            const dq Ml = fast::low(a.m), r = dq_of(a.r);
            if (dq_sub_low(Ml, r).v > 0) {
                const dq R = dq_mul(r, dq_rsqrt(Ml));
                const int64_t leps = pick(tb, clamp_prec(p), dq_top(R), 2);
                return plan{leps, dq_up(dq_add(R, dq{1.0, leps})), run};
            }
        }
    }
    return sqrt_plan_general(a, p);
}

// The midpoint's limbs of a plan (the fp operation's need, or the cut's length)
constexpr int64_t cut_need(const fx &x, int64_t L) noexcept {
    const int64_t g = x.e - fp::len(x.ns), lo = L > g ? L : g;
    return x.e > lo ? x.e - lo : 0;
}
// x truncated to grid L (toward zero: error < 2^(64 L)); the result normalized (top limb nonzero, or zero)
inline fxr cut(limb *z, const fx &x, int64_t L) noexcept {
    const int64_t n = fp::len(x.ns), g = x.e - n, lo = L > g ? L : g;
    int64_t k = x.e > lo ? x.e - lo : 0;
    const limb *s = x.d + (lo - g);
    for (int64_t i = 0; i < k; ++i) z[i] = s[i];
    if (!k) return fxr{0, 0};
    return fxr{x.e, (x.ns & fp::sign_bit) | uint64_t(k)};
}
constexpr bxr special(const plan &q) noexcept { return bxr{fxr{0, 0}, q.rad}; }

// A plan's midpoint limbs and its run (the gate runs the slow arithmetic's plans through these too)
inline int64_t add_need(const bx &a, const fx &bm, const plan &q) noexcept {
    if (q.how == run) return fp::addsub_need(a.m, bm, q.leps);
    if (q.how == copy_a) return cut_need(a.m, q.leps >> 6);
    if (q.how == copy_b) return cut_need(bm, q.leps >> 6);
    return 0;
}
SBN4_BALL_INLINE bxr add_exec(limb *z, const bx &a, const fx &bm, const plan &q) noexcept {
    switch (q.how) {
    case run: return bxr{core::fp::add(z, a.m, bm, q.leps), q.rad};
    case copy_a: return bxr{cut(z, a.m, q.leps >> 6), q.rad};
    case copy_b: return bxr{cut(z, bm, q.leps >> 6), q.rad};
    default: return special(q);
    }
}
enum class unop : uint8_t { sqr, inv, sqrt };
enum class binop : uint8_t { mul, div };
inline int64_t need(binop o, const bx &a, const bx &b, const plan &q) noexcept {
    if (q.how != run) return 0;
    return o == binop::mul ? fp::mul_need(a.m, b.m, q.leps) : fp::div_need(a.m, b.m, q.leps);
}
inline int64_t need(unop o, const bx &a, const plan &q) noexcept {
    if (q.how != run) return 0;
    return o == unop::sqr ? fp::mul_need(a.m, a.m, q.leps) : o == unop::inv ? fp::inv_need(a.m, q.leps)
                                                                             : fp::sqrt_need(a.m, q.leps);
}
SBN4_BALL_INLINE status exec_plan(binop o, const exec &e, bxr &out, limb *z, const bx &a, const bx &b, const plan &q) noexcept {
    if (q.how != run) return out = special(q), ok_status();
    fxr m{};
    const status s = o == binop::mul ? fp::mul(e, m, z, a.m, b.m, q.leps) : fp::div(e, m, z, a.m, b.m, q.leps);
    if (s.ok()) out = bxr{m, q.rad};
    return s;
}
SBN4_BALL_INLINE status exec_plan(unop o, const exec &e, bxr &out, limb *z, const bx &a, const plan &q) noexcept {
    if (q.how != run) return out = special(q), ok_status();
    fxr m{};
    const status s = o == unop::sqr ? fp::sqr(e, m, z, a.m, q.leps)
                     : o == unop::inv ? fp::inv(e, m, z, a.m, q.leps) : fp::sqrt(e, m, z, a.m, q.leps);
    if (s.ok()) out = bxr{m, q.rad};
    return s;
}
}  // namespace detail

// ---- add, sub: no exec (the fp add at every size); never fail ----
inline int64_t add_need(const bx &a, const bx &b, int64_t p) noexcept {
    return detail::add_need(a, b.m, detail::add_plan(a, b.m, b.r, p));
}
inline int64_t sub_need(const bx &a, const bx &b, int64_t p) noexcept {
    const fx nb = detail::neg(b.m);
    return detail::add_need(a, nb, detail::add_plan(a, nb, b.r, p));
}
inline bxr add(limb *z, const bx &a, const bx &b, int64_t p) noexcept {
    return detail::add_exec(z, a, b.m, detail::add_plan(a, b.m, b.r, p));
}
inline bxr sub(limb *z, const bx &a, const bx &b, int64_t p) noexcept {
    const fx nb = detail::neg(b.m);
    return detail::add_exec(z, a, nb, detail::add_plan(a, nb, b.r, p));
}

// ---- mul, sqr, div, inv, sqrt: an exec as the fp operations (inline, no frame, at most fp_inline_max limbs) ----
inline int64_t mul_need(const bx &a, const bx &b, int64_t p) noexcept {
    return detail::need(detail::binop::mul, a, b, detail::mul_plan(a, b, p));
}
inline int64_t div_need(const bx &a, const bx &b, int64_t p) noexcept {
    return detail::need(detail::binop::div, a, b, detail::div_plan(a, b, p));
}
inline int64_t sqr_need(const bx &a, int64_t p) noexcept { return detail::need(detail::unop::sqr, a, detail::sqr_plan(a, p)); }
inline int64_t inv_need(const bx &b, int64_t p) noexcept { return detail::need(detail::unop::inv, b, detail::inv_plan(b, p)); }
inline int64_t sqrt_need(const bx &a, int64_t p) noexcept {
    return detail::need(detail::unop::sqrt, a, detail::sqrt_plan(a, p));
}
[[nodiscard]] inline status mul(const exec &e, bxr &out, limb *z, const bx &a, const bx &b, int64_t p) noexcept {
    return detail::exec_plan(detail::binop::mul, e, out, z, a, b, detail::mul_plan(a, b, p));
}
[[nodiscard]] inline status div(const exec &e, bxr &out, limb *z, const bx &a, const bx &b, int64_t p) noexcept {
    return detail::exec_plan(detail::binop::div, e, out, z, a, b, detail::div_plan(a, b, p));
}
[[nodiscard]] inline status sqr(const exec &e, bxr &out, limb *z, const bx &a, int64_t p) noexcept {
    return detail::exec_plan(detail::unop::sqr, e, out, z, a, detail::sqr_plan(a, p));
}
[[nodiscard]] inline status inv(const exec &e, bxr &out, limb *z, const bx &b, int64_t p) noexcept {
    return detail::exec_plan(detail::unop::inv, e, out, z, b, detail::inv_plan(b, p));
}
[[nodiscard]] inline status sqrt(const exec &e, bxr &out, limb *z, const bx &a, int64_t p) noexcept {
    return detail::exec_plan(detail::unop::sqrt, e, out, z, a, detail::sqrt_plan(a, p));
}

// ---- prepared forms (refactor R3): one plan for the need and the run ----
// X_prepare plans the operation once (the midpoint's leps, the result's radius, how it is made) and gives its midpoint's
// limbs in .need (z's room, as X_need); X with the prepared value runs that plan (z of .need limbs, disjoint from the
// inputs). The same need and results as X_need and X at p, the plan made once (bench/runs/2026-11-11_cxx_boundary).
struct prepared {
    detail::plan q;
    int64_t need;
};
inline prepared add_prepare(const bx &a, const bx &b, int64_t p) noexcept {
    const detail::plan q = detail::add_plan(a, b.m, b.r, p);
    return {q, detail::add_need(a, b.m, q)};
}
inline prepared sub_prepare(const bx &a, const bx &b, int64_t p) noexcept {
    const fx nb = detail::neg(b.m);
    const detail::plan q = detail::add_plan(a, nb, b.r, p);
    return {q, detail::add_need(a, nb, q)};
}
inline prepared mul_prepare(const bx &a, const bx &b, int64_t p) noexcept {
    const detail::plan q = detail::mul_plan(a, b, p);
    return {q, detail::need(detail::binop::mul, a, b, q)};
}
inline prepared div_prepare(const bx &a, const bx &b, int64_t p) noexcept {
    const detail::plan q = detail::div_plan(a, b, p);
    return {q, detail::need(detail::binop::div, a, b, q)};
}
inline prepared sqr_prepare(const bx &a, int64_t p) noexcept {
    const detail::plan q = detail::sqr_plan(a, p);
    return {q, detail::need(detail::unop::sqr, a, q)};
}
inline prepared inv_prepare(const bx &b, int64_t p) noexcept {
    const detail::plan q = detail::inv_plan(b, p);
    return {q, detail::need(detail::unop::inv, b, q)};
}
inline prepared sqrt_prepare(const bx &a, int64_t p) noexcept {
    const detail::plan q = detail::sqrt_plan(a, p);
    return {q, detail::need(detail::unop::sqrt, a, q)};
}
inline bxr add(limb *z, const bx &a, const bx &b, const prepared &w) noexcept { return detail::add_exec(z, a, b.m, w.q); }
inline bxr sub(limb *z, const bx &a, const bx &b, const prepared &w) noexcept {
    return detail::add_exec(z, a, detail::neg(b.m), w.q);
}
[[nodiscard]] inline status mul(const exec &e, bxr &out, limb *z, const bx &a, const bx &b, const prepared &w) noexcept {
    return detail::exec_plan(detail::binop::mul, e, out, z, a, b, w.q);
}
[[nodiscard]] inline status div(const exec &e, bxr &out, limb *z, const bx &a, const bx &b, const prepared &w) noexcept {
    return detail::exec_plan(detail::binop::div, e, out, z, a, b, w.q);
}
[[nodiscard]] inline status sqr(const exec &e, bxr &out, limb *z, const bx &a, const prepared &w) noexcept {
    return detail::exec_plan(detail::unop::sqr, e, out, z, a, w.q);
}
[[nodiscard]] inline status inv(const exec &e, bxr &out, limb *z, const bx &b, const prepared &w) noexcept {
    return detail::exec_plan(detail::unop::inv, e, out, z, b, w.q);
}
[[nodiscard]] inline status sqrt(const exec &e, bxr &out, limb *z, const bx &a, const prepared &w) noexcept {
    return detail::exec_plan(detail::unop::sqrt, e, out, z, a, w.q);
}

// ---- signs and comparisons (contract 04: three-valued; never fail) ----
enum class tri : int8_t { lt = -1, eq = 0, gt = 1, unknown = 2 };
namespace detail {
// sign(|x| - r) exactly (x's limbs below its top two read only on a tie of the top 30 bits)
inline int abs_cmp_mag(const fx &x, const mag &r) noexcept {
    const int64_t n = fp::len(x.ns);
    if (!n) return r.m ? -1 : (mag_is_inf(r) ? -1 : 0);
    if (mag_is_inf(r)) return -1;
    if (!r.m) return 1;
    const int64_t tb = top_bits(x);   // |x| in [2^(tb - 1), 2^tb); r in [2^(r.e - 1), 2^r.e)
    if (tb != r.e) return tb > r.e ? 1 : -1;
    const limb t1 = x.d[n - 1], t2 = n >= 2 ? x.d[n - 2] : 0;
    const int c = __builtin_clzll(t1);
    const limb X = c ? (t1 << c) | (t2 >> (64 - c)) : t1;   // x's top 64 bits from its top bit
    const uint64_t top30 = X >> 34;
    if (top30 != r.m) return top30 > r.m ? 1 : -1;
    if (X & ((uint64_t(1) << 34) - 1)) return 1;
    if (c ? (t2 << c) != 0 : t2 != 0) return 1;   // (t2's bits below X)
    for (int64_t i = n - 3; i >= 0; --i)
        if (x.d[i]) return 1;
    return 0;
}
// True when a and b are nonzero, same sign, same exponent, and agree in their normalized top 30 bits.
// In this case try_cmp_fast's 30-bit mag bounds necessarily overlap, so skipping it avoids ~20 ns of
// dead work on close-ball comparisons without changing any decision (inf radii are checked first).
inline bool mid_close_30(const fx &a, const fx &b) noexcept {
    const int64_t an = fp::len(a.ns), bn = fp::len(b.ns);
    if (!an || !bn || a.e != b.e || ((a.ns ^ b.ns) & fp::sign_bit)) return false;
    const limb a1 = a.d[an - 1], b1 = b.d[bn - 1];
    const int ca = __builtin_clzll(a1), cb = __builtin_clzll(b1);
    if (ca != cb) return false;
    const limb a2 = an >= 2 ? a.d[an - 2] : 0;
    const limb b2 = bn >= 2 ? b.d[bn - 2] : 0;
    const limb ax = ca ? (a1 << ca) | (a2 >> (64 - ca)) : a1;
    const limb bx = ca ? (b1 << ca) | (b2 >> (64 - ca)) : b1;
    return (ax >> 34) == (bx >> 34);
}
}  // namespace detail
// The ball's sign: lt (all negative), gt (all positive), eq (exactly zero), unknown (contains 0, not exactly zero)
inline tri sign(const bx &a) noexcept {
    if (mag_is_inf(a.r)) return tri::unknown;
    if (detail::is_zero(a.m)) return a.r.m ? tri::unknown : tri::eq;
    if (detail::abs_cmp_mag(a.m, a.r) <= 0) return tri::unknown;
    return detail::is_neg(a.m) ? tri::lt : tri::gt;
}
inline bool contains_zero(const bx &a) noexcept {
    return mag_is_inf(a.r) || detail::abs_cmp_mag(a.m, a.r) <= 0;
}
// O(1) comparison fast path: resolves +inf, exact/zero signs, opposite signs, and non-overlapping
// magnitude intervals without allocating or computing a - b. Returns false only when the two balls
// have overlapping 30-bit magnitude bounds (so a - b is needed to resolve close values).
inline bool try_cmp_fast(const bx &a, const bx &b, tri &out) noexcept {
    if (mag_is_inf(a.r) || mag_is_inf(b.r)) return out = tri::unknown, true;
    if (detail::mid_close_30(a.m, b.m)) return false;
    const tri sa = sign(a), sb = sign(b);
    if (sa == tri::eq) {
        out = sb == tri::gt ? tri::lt : sb == tri::lt ? tri::gt : sb == tri::eq ? tri::eq : tri::unknown;
        return true;
    }
    if (sb == tri::eq) {
        out = sa == tri::lt ? tri::lt : sa == tri::gt ? tri::gt : tri::unknown;
        return true;
    }
    if (sa == tri::lt && sb == tri::gt) return out = tri::lt, true;
    if (sa == tri::gt && sb == tri::lt) return out = tri::gt, true;
    if (sa == tri::unknown && sb == tri::unknown) return out = tri::unknown, true;
    // Remaining cases: both strictly positive, both strictly negative, or one strict and one unknown.
    const bool aneg = detail::is_neg(a.m), bneg = detail::is_neg(b.m);
    const mag a_lo = mag_sub_lower(detail::mag_low(a.m), a.r);
    const mag b_lo = mag_sub_lower(detail::mag_low(b.m), b.r);
    if (sa == tri::gt) {
        // Every value in a is >= a_lo > 0. Upper bound on b is |mb| + rb if mb >= 0, else rb (since mb < 0).
        const mag b_hi = bneg ? b.r : mag_add(detail::mag_of(b.m), b.r);
        if (mag_cmp(b_hi, a_lo) < 0) return out = tri::gt, true;
        if (sb == tri::gt) {
            const mag a_hi = mag_add(detail::mag_of(a.m), a.r);
            if (mag_cmp(a_hi, b_lo) < 0) return out = tri::lt, true;
        }
    } else if (sa == tri::lt) {
        // Every value in a is <= -a_lo < 0. Lower bound on b is -(|mb| + rb) if mb <= 0, else -rb.
        const mag b_hi_neg = bneg ? mag_add(detail::mag_of(b.m), b.r) : b.r;
        if (mag_cmp(b_hi_neg, a_lo) < 0) return out = tri::lt, true;
        if (sb == tri::lt) {
            const mag a_hi_neg = mag_add(detail::mag_of(a.m), a.r);
            if (mag_cmp(a_hi_neg, b_lo) < 0) return out = tri::gt, true;
        }
    } else if (sb == tri::gt) {
        // sa == unknown, sb == gt: every value in b is >= b_lo > 0; upper bound on a is a_hi.
        const mag a_hi = aneg ? a.r : mag_add(detail::mag_of(a.m), a.r);
        if (mag_cmp(a_hi, b_lo) < 0) return out = tri::lt, true;
    } else if (sb == tri::lt) {
        // sa == unknown, sb == lt: every value in b is <= -b_lo < 0; lower bound on a is -a_hi_neg.
        const mag a_hi_neg = aneg ? mag_add(detail::mag_of(a.m), a.r) : a.r;
        if (mag_cmp(a_hi_neg, b_lo) < 0) return out = tri::gt, true;
    }
    return false;
}
// Threshold below which sub_prepare + stack-buffer sub is faster than try_cmp_fast's mag bounds.
inline constexpr int64_t cmp_inline_limbs = 64;
// a against b: lt / gt when every value of a is below / above every value of b, eq when both are the same exact value,
// else unknown. Scratch: cmp_need(a, b) limbs (0 when large-need try_cmp_fast decides in O(1); else sub_need).
inline int64_t cmp_need(const bx &a, const bx &b) noexcept {
    const int64_t n = sub_need(a, b, max_prec);
    if (n < cmp_inline_limbs) return n;
    tri out{};
    return try_cmp_fast(a, b, out) ? 0 : n;
}
inline tri cmp(limb *scratch, const bx &a, const bx &b) noexcept {
    const prepared w = sub_prepare(a, b, max_prec);
    if (w.q.how == detail::none || w.need >= cmp_inline_limbs) {
        tri out{};
        if (try_cmp_fast(a, b, out)) return out;
    }
    const bxr d = sub(scratch, a, b, w);
    return sign(bx{fx{scratch, d.m.e, d.m.ns}, d.r});
}

}  // namespace sbn4::ball
