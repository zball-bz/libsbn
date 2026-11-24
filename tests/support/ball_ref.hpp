// SPDX-License-Identifier: LGPL-3.0-or-later
// Independent references for the ball gates (contract 04 "ball 包含性": the true value decided by an implementation that
// shares nothing with the library's fp functions): rigorous intervals from the tests' own integer references, exp
// (exp_ref.hpp: Taylor and squarings), sin, cos and pi (trig_ref.hpp: Machin, Taylor, halvings), and log (here: x =
// 2^k u, u in [1/2, 1), log u = -2 atanh((1 - u) / (1 + u)) by its series, log 2 = sum 1 / (k 2^k), every floor
// counted). Whether f(x) lies in [L, U]: the direct functions' intervals inside it; the inverse functions by their
// monotone inverse at L and U (log: exp(L) <= x <= exp(U); asin: sin L <= x <= sin U on [-pi/2, pi/2]; ...); cbrt and
// root by exact powers; tan and tanh as products (no division); pow by exp at the ends of y log x; atan2 by the
// half-planes of the directions L and U. Products by the references' kernels (sbn4::mul above their range, its own
// gate), quotients by sbn4::divrem (its gate).
#pragma once
#include "support/ball_num.hpp"
#include "support/trig_ref.hpp"
#include <algorithm>
#include <vector>

namespace ballref {

using namespace ballnum;
using expref::big;

// sign of x - y
inline int cmpn(const num &x, const num &y) {
    const num d = addn(x, negn(y));
    return d.m.empty() ? 0 : d.neg ? -1 : 1;
}
inline num half(num a) { return a.F += 1, a; }
inline num fixed(const big &m, bool neg, int64_t F) { return num{neg && !m.empty(), m, F}; }

struct iv {   // lo <= the value <= hi
    num lo, hi;
};
inline iv point(const num &v) { return {v, v}; }
inline iv around(const big &V, bool neg, const big &err, int64_t F) {
    const num v = fixed(V, neg, F), e = num{false, err, F};
    return {addn(v, negn(e)), addn(v, e)};
}
inline iv add(const iv &a, const iv &b) { return {addn(a.lo, b.lo), addn(a.hi, b.hi)}; }
inline iv neg(const iv &a) { return {negn(a.hi), negn(a.lo)}; }
inline iv sub(const iv &a, const iv &b) { return add(a, neg(b)); }
inline iv mul(const iv &a, const iv &b) {
    const num p[4] = {muln(a.lo, b.lo), muln(a.lo, b.hi), muln(a.hi, b.lo), muln(a.hi, b.hi)};
    iv r{p[0], p[0]};
    for (const num &x : p) {
        if (cmpn(x, r.lo) < 0) r.lo = x;
        if (cmpn(x, r.hi) > 0) r.hi = x;
    }
    return r;
}
inline bool positive(const iv &a) { return cmpn(a.lo, num{}) > 0; }
inline bool negative(const iv &a) { return cmpn(a.hi, num{}) < 0; }

// ---- the references (bits: the absolute precision asked, 2^-bits) ----
inline iv exp_iv(const num &x, int64_t bits) {
    if (x.m.empty()) return point(of_int(1));
    std::vector<limb> d;
    const fx X = to_fx(x, d);
    const expref::refv r = expref::ref_exp(X, bits);
    return around(r.E, false, r.err, r.F);
}
inline iv sin_cos_iv(const num &x, int64_t bits, bool want_sin) {
    if (x.m.empty()) return point(want_sin ? num{} : of_int(1));
    std::vector<limb> d;
    const fx X = to_fx(x, d);
    int64_t err;
    const trigref::sv r = trigref::sin_cos_x(X, bits + 8, want_sin, err);
    return around(r.m, r.neg, big{limb(err)}, bits + 8);
}
inline iv pi_iv(int64_t bits) {
    int64_t err;
    const big P = trigref::pi_ref(bits + 8, err);
    return around(P, false, big{limb(err)}, bits + 8);
}
// log 2 2^G within err units: sum_{k >= 1} floor(2^Q / (k 2^k)) at Q >= G (Q terms of a floor each, the tail below
// one), kept for the largest Q asked and shifted down
inline big log2_ref(int64_t G, int64_t &err) {
    static big cache;
    static int64_t cQ = -1;
    if (G > cQ) {
        const int64_t Q = std::max<int64_t>(G, 2 * cQ) + 64;
        big s;
        for (int64_t k = 1; k <= Q; ++k) s = addb(s, divsmall(shr(pow2(Q), k), limb(k)));
        cache = s, cQ = Q;
    }
    err = ((cQ + 2) >> (cQ - G)) + 2;
    return shr(cache, cQ - G);
}
// log x for x > 0
inline iv log_iv(const num &x, int64_t bits) {
    const int64_t k = bitlen(x.m) - x.F;   // x = 2^k u, u in [1/2, 1)
    const int64_t G = bits + 64 + (k ? 64 - __builtin_clzll(uint64_t(k < 0 ? -k : k)) : 0);
    // u 2^G = x.m 2^(G - F - k) (exact when the shift is up, floored otherwise)
    const int64_t sh = G - x.F - k;
    const big Ue = sh >= 0 ? shl(x.m, sh) : shr(x.m, -sh);
    const bool exact_u = sh >= 0;
    // t = (1 - u) / (1 + u) in [0, 1/3]: T = floor(t 2^G) (within 1, plus 1 when u was floored)
    const big one = pow2(G);
    const big T = trigref::divb(shl(subb(one, Ue), G), addb(one, Ue));
    // atanh t = sum t^(2j+1) / (2j+1): P_0 = T, P_j = floor(P_{j-1} T2 / 2^G), T2 = floor(T^2 / 2^G)
    const big T2 = shr(mulb(T, T), G);
    big S = T, P = T;
    int64_t terms = 1;
    for (int64_t j = 1;; ++j) {
        P = shr(mulb(P, T2), G);
        if (P.empty()) break;
        S = addb(S, divsmall(P, limb(2 * j + 1)));
        ++terms;
    }
    // each P_j within j + 3 units of t^(2j+1) 2^G (t <= 1/3: the earlier errors shrink by t^2 <= 1/9 a step; T within 2)
    const int64_t serr = 4 * terms + 8 + (exact_u ? 0 : 4);
    // log x = k log 2 - 2 atanh t
    int64_t e2;
    const big L2 = log2_ref(G, e2);
    const num kl2 = muln(of_int(k), fixed(L2, false, G));
    const num at2 = fixed(shl(S, 1), false, G);
    const num v = addn(kl2, negn(at2));
    const big err = big{limb((k < 0 ? -k : k) * e2 + 2 * serr + 4)};
    return {addn(v, negn(num{false, err, G})), addn(v, num{false, err, G})};
}

// k with 2^(k-1) <= |x| < 2^k (x nonzero)
inline int64_t magnitude(const num &x) { return bitlen(x.m) - x.F; }
// An inverse function's value v known to lie in (-B, B): [L, U] decided without the references where an end is
// beyond B (1 or 0 for that side; -1: compute)
inline int beyond_lo(const num &L, int64_t B) { return cmpn(L, of_int(-B)) <= 0 ? 1 : cmpn(L, of_int(B)) >= 0 ? 0 : -1; }
inline int beyond_hi(const num &U, int64_t B) { return cmpn(U, of_int(B)) >= 0 ? 1 : cmpn(U, of_int(-B)) <= 0 ? 0 : -1; }

// ---- f(x) in [L, U]? 1 yes, 0 no, -1 not decided (x outside the domain, a comparison within the references' error) ----
inline int decide(bool lo_ok, bool hi_ok) { return lo_ok && hi_ok ? 1 : 0; }
inline int inside(const iv &v, const num &L, const num &U) { return decide(cmpn(v.lo, L) >= 0, cmpn(v.hi, U) <= 0); }
// the ordering of a and an interval: -1 below, 1 above, 0 within its error (undecided)
inline int order(const num &a, const iv &b) { return cmpn(a, b.lo) < 0 ? -1 : cmpn(a, b.hi) > 0 ? 1 : 0; }

// [lo, hi] for sinh, cosh
inline iv sinh_iv(const num &x, int64_t bits) {
    const iv a = exp_iv(x, bits + 2), b = exp_iv(negn(x), bits + 2);
    iv r = sub(a, b);
    return {half(r.lo), half(r.hi)};
}
inline iv cosh_iv(const num &x, int64_t bits) {
    const iv a = exp_iv(x, bits + 2), b = exp_iv(negn(x), bits + 2);
    iv r = add(a, b);
    return {half(r.lo), half(r.hi)};
}
inline num pown(const num &x, uint64_t n) {
    num r = of_int(1), b = x;
    for (; n; n >>= 1) {
        if (n & 1) r = muln(r, b);
        if (n > 1) b = muln(b, b);
    }
    return r;
}

// fn as ball/elem.hpp numbers them: exp, expm1, log, log1p, sin, cos, tan, atan, asin, acos, sinh, cosh, tanh, asinh,
// acosh, atanh, cbrt
enum class f1 { exp, expm1, log, log1p, sin, cos, tan, atan, asin, acos, sinh, cosh, tanh, asinh, acosh, atanh, cbrt };

inline int contains(f1 f, const num &x, const num &L, const num &U, int64_t bits) {
    const num one = of_int(1), zero{};
    switch (f) {
    case f1::exp: return inside(exp_iv(x, bits), L, U);
    case f1::expm1: return inside(sub(exp_iv(x, bits), point(one)), L, U);
    case f1::sin: return inside(sin_cos_iv(x, bits, true), L, U);
    case f1::cos: return inside(sin_cos_iv(x, bits, false), L, U);
    case f1::sinh: return inside(sinh_iv(x, bits), L, U);
    case f1::cosh: return inside(cosh_iv(x, bits), L, U);
    case f1::tan: {   // tan x = S / C: L <= S / C <= U as products
        const iv S = sin_cos_iv(x, bits, true), C = sin_cos_iv(x, bits, false);
        if (!positive(C) && !negative(C)) return -1;
        const iv LC = mul(point(L), C), UC = mul(point(U), C);
        if (positive(C)) return decide(cmpn(S.lo, LC.hi) >= 0, cmpn(S.hi, UC.lo) <= 0);
        return decide(cmpn(S.hi, LC.lo) <= 0, cmpn(S.lo, UC.hi) >= 0);
    }
    case f1::tanh: {   // tanh x = (y - 1) / (y + 1), y = e^2x > 0: L <= tanh x iff y (1 - L) >= 1 + L (L < 1)
        if (cmpabs(x, of_int((bits + 64) / 2)) > 0) {   // |x| > (bits + 64) / 2: 1 - |tanh x| < 2 e^-2|x| < 2^-bits
            const num eps{false, big{1}, bits};
            const iv t = x.neg ? iv{negn(one), addn(negn(one), eps)} : iv{addn(one, negn(eps)), one};
            return inside(t, L, U);
        }
        const iv y = exp_iv(addn(x, x), bits + 2);
        const bool lo = cmpn(L, negn(one)) <= 0 ||
                        (cmpn(L, one) < 0 && cmpn(mul(y, point(addn(one, negn(L)))).lo, addn(one, L)) >= 0);
        const bool hi = cmpn(U, one) >= 0 ||
                        (cmpn(U, negn(one)) > 0 && cmpn(mul(y, point(addn(one, negn(U)))).hi, addn(one, U)) <= 0);
        return decide(lo, hi);
    }
    case f1::cbrt: return decide(cmpn(pown(L, 3), x) <= 0, cmpn(x, pown(U, 3)) <= 0);
    case f1::log: case f1::log1p: case f1::asinh: case f1::acosh: case f1::atanh: {
        // the domain, and B with |f(x)| < B (log: 2^(k-1) <= x < 2^k; asinh, acosh: below ln(2|x| + 1); atanh: below
        // (q + 3) / 2 for 1 - |x| >= 2^-q)
        int64_t B;
        num arg = x;   // the value the inverse must reach (log1p: x itself, its inverse e^v - 1)
        if (f == f1::log) {
            if (cmpn(x, zero) <= 0) return -1;
            const int64_t k = magnitude(x);
            B = (k < 0 ? -k : k) + 2;
        } else if (f == f1::log1p) {
            if (cmpn(x, negn(one)) <= 0) return -1;
            const int64_t k = magnitude(addn(x, one));
            B = (k < 0 ? -k : k) + 2;
        } else if (f == f1::atanh) {
            if (cmpabs(x, one) >= 0) return -1;
            const int64_t q = -magnitude(addn(one, negn(num{false, x.m, x.F}))) + 1;
            B = (q + 3) / 2 + 1;
        } else {
            if (f == f1::acosh && cmpn(x, one) < 0) return -1;
            B = (x.m.empty() ? 0 : std::max<int64_t>(magnitude(x), 0)) + 3;
        }
        int lo = beyond_lo(L, B), hi = beyond_hi(U, B);
        if (f == f1::acosh && lo < 0 && cmpn(L, zero) <= 0) lo = 1;   // acosh >= 0
        if (f == f1::acosh && hi < 0 && cmpn(U, zero) < 0) hi = 0;
        // g = the inverse (increasing): g(L) <= arg <= g(U)
        auto g = [&](const num &v, bool upper_end) -> bool {
            switch (f) {
            case f1::log: return upper_end ? cmpn(arg, exp_iv(v, bits).lo) <= 0 : cmpn(exp_iv(v, bits).hi, arg) <= 0;
            case f1::log1p: {
                const iv e = sub(exp_iv(v, bits), point(one));
                return upper_end ? cmpn(arg, e.lo) <= 0 : cmpn(e.hi, arg) <= 0;
            }
            case f1::asinh: return upper_end ? cmpn(arg, sinh_iv(v, bits).lo) <= 0 : cmpn(sinh_iv(v, bits).hi, arg) <= 0;
            case f1::acosh: return upper_end ? cmpn(arg, cosh_iv(v, bits).lo) <= 0 : cmpn(cosh_iv(v, bits).hi, arg) <= 0;
            default: {   // atanh: tanh(v) <= x iff e^2v (1 - x) <= 1 + x
                const num a = addn(one, negn(x)), b = addn(one, x);
                const iv y = mul(exp_iv(addn(v, v), bits + 2), point(a));
                return upper_end ? cmpn(y.lo, b) >= 0 : cmpn(y.hi, b) <= 0;
            }
            }
        };
        if (lo < 0) lo = g(L, false);
        if (hi < 0) hi = g(U, true);
        return decide(lo, hi);
    }
    case f1::atan: case f1::asin: case f1::acos: {
        const iv pi = pi_iv(bits), hp{half(pi.lo), half(pi.hi)};
        if (f != f1::atan && cmpabs(x, one) > 0) return -1;
        if (f == f1::acos) {   // range [0, pi], decreasing: L <= acos x iff x <= cos L
            const int oL0 = cmpn(L, zero), oLp = order(L, pi), oU0 = cmpn(U, zero), oUp = order(U, pi);
            if ((oL0 > 0 && oLp == 0) || (oU0 >= 0 && oUp == 0)) return -1;
            const bool lo = oL0 <= 0 || (oLp < 0 && cmpn(x, sin_cos_iv(L, bits, false).lo) <= 0);
            const bool hi = oUp > 0 || (oU0 >= 0 && cmpn(sin_cos_iv(U, bits, false).hi, x) <= 0);
            return decide(lo, hi);
        }
        // atan, asin: range [-pi/2, pi/2], increasing
        const int oL = order(L, neg(hp)), oLh = order(L, hp), oU = order(U, hp), oUl = order(U, neg(hp));
        if (oL == 0 || oLh == 0 || oU == 0 || oUl == 0) return -1;
        bool lo, hi;
        if (f == f1::asin) {   // sin L <= x <= sin U
            lo = oL < 0 || (oLh < 0 && cmpn(sin_cos_iv(L, bits, true).hi, x) <= 0);
            hi = oU > 0 || (oUl > 0 && cmpn(x, sin_cos_iv(U, bits, true).lo) <= 0);
        } else {   // atan: sin L <= x cos L, x cos U <= sin U (cos > 0 inside)
            if (oL < 0) lo = true;
            else if (oLh > 0) lo = false;
            else lo = cmpn(sin_cos_iv(L, bits, true).hi, mul(point(x), sin_cos_iv(L, bits, false)).lo) <= 0;
            if (oU > 0) hi = true;
            else if (oUl < 0) hi = false;
            else hi = cmpn(mul(point(x), sin_cos_iv(U, bits, false)).hi, sin_cos_iv(U, bits, true).lo) <= 0;
        }
        return decide(lo, hi);
    }
    }
    return -1;
}

// x^(1/n) in [L, U] (x >= 0, or n odd): t^n increasing where it applies
inline int root_contains(const num &x, uint64_t n, const num &L, const num &U) {
    const num zero{};
    if (x.neg && !(n & 1)) return -1;
    if (n & 1) return decide(cmpn(pown(L, n), x) <= 0, cmpn(x, pown(U, n)) <= 0);
    const bool lo = cmpn(L, zero) <= 0 || cmpn(pown(L, n), x) <= 0;
    const bool hi = cmpn(U, zero) >= 0 && cmpn(x, pown(U, n)) <= 0;
    return decide(lo, hi);
}
// x^y in [L, U]: x > 0 by exp at the ends of y log x; x < 0 with an integer y by |x|^y and the sign
inline int pow_contains(const num &x, const num &y, const num &L, const num &U, int64_t bits) {
    if (y.m.empty()) return decide(cmpn(L, of_int(1)) <= 0, cmpn(of_int(1), U) <= 0);
    if (x.m.empty()) return y.neg ? -1 : decide(cmpn(L, num{}) <= 0, cmpn(num{}, U) <= 0);
    bool negate = false;
    num ax = x;
    if (x.neg) {   // an integer y only: (-1)^y |x|^y
        int64_t tz = 0;   // y's trailing zero bits: an integer when they reach F
        for (size_t i = 0; i < y.m.size(); ++i) {
            if (y.m[i]) {
                tz += __builtin_ctzll(y.m[i]);
                break;
            }
            tz += 64;
        }
        if (y.F > tz) return -1;
        const int64_t bit = y.F;   // the units bit of y's integer
        const bool odd = bit >= 0 && size_t(bit / 64) < y.m.size() && ((y.m[size_t(bit / 64)] >> (bit % 64)) & 1);
        negate = odd, ax.neg = false;
    }
    const int64_t yb = bitlen(y.m) - y.F;
    const iv l = log_iv(ax, bits + std::max<int64_t>(0, yb) + 8);
    const iv t = mul(point(y), l);
    const iv v{exp_iv(t.lo, bits).lo, exp_iv(t.hi, bits).hi};
    return inside(negate ? neg(v) : v, L, U);
}
// atan2(a, b) (the angle of (b, a)) in [L, U]: the point on the left of direction L and on the right of direction U,
// U - L below pi, and the branch: the angle in (-pi, pi]
inline int atan2_contains(const num &a, const num &b, const num &L, const num &U, int64_t bits) {
    if (a.m.empty() && b.m.empty()) return -1;
    const iv pi = pi_iv(bits);
    if (cmpn(addn(U, negn(L)), pi.lo) >= 0) return -1;
    const iv cL = sin_cos_iv(L, bits, false), sL = sin_cos_iv(L, bits, true);
    const iv cU = sin_cos_iv(U, bits, false), sU = sin_cos_iv(U, bits, true);
    // sin(theta - L) >= 0: a cos L - b sin L >= 0; sin(U - theta) >= 0: b sin U - a cos U >= 0
    const iv left = sub(mul(point(a), cL), mul(point(b), sL)), right = sub(mul(point(b), sU), mul(point(a), cU));
    if (!(cmpn(left.lo, num{}) >= 0 && cmpn(right.lo, num{}) >= 0)) return 0;
    // the branch: the angle's sign is a's (pi when a = 0, b < 0); the interval must hold that representative
    const bool upper = a.m.empty() ? b.neg : !a.neg;   // theta in [0, pi] (else (-pi, 0))
    if (upper && cmpn(U, num{}) < 0) return 0;
    if (!upper && cmpn(L, num{}) > 0) return 0;
    return 1;
}

}  // namespace ballref
