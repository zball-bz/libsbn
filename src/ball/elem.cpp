// SPDX-License-Identifier: LGPL-3.0-or-later
// Elementary functions of real balls (ball/elem.hpp): the domain on the whole ball, a double estimate of |f(m)| and of the
// radius's size for the midpoint's leps, the fp function (once more finer when the estimate was high), the radius from a
// bound of |f'| over the ball (mag arithmetic, rounded up).
#include "ball/elem.hpp"
#include <cmath>

namespace sbn4::ball {

namespace {

using detail::clamp_prec;
using detail::is_neg;
using detail::is_zero;
using detail::mag_low;
using detail::mag_of;
using detail::no_top;
using detail::pick;
using detail::top_bits;

const mag one = mag_pow2(0), two = mag_pow2(1);
constexpr double log2e = 1.4426950408889634;
constexpr int64_t retry_bits = 128;   // the second run at most this much finer (two limbs)
constexpr int64_t min_leps = -fp::max_leps + 66;   // the finest leps a run takes (64 L + 2, within the fp range)
constexpr int64_t finer(int64_t leps) noexcept { return leps - retry_bits < min_leps ? min_leps : leps - retry_bits; }

// x's value as a double (its top 64 bits rounded) when within +-2^1000
bool to_d(const fx &x, double &d) {
    const int64_t n = fp::len(x.ns);
    const limb t1 = x.d[n - 1], t2 = n >= 2 ? x.d[n - 2] : 0;
    const int c = __builtin_clzll(t1);
    const limb X = c ? (t1 << c) | (t2 >> (64 - c)) : t1;
    const int64_t k = 64 * (x.e - 1) - c;   // x ~ X 2^k, X in [2^63, 2^64)
    if (k > 1000 - 64 || k < -1000) return false;
    d = std::ldexp(double(X), int(k));
    if (x.ns & fp::sign_bit) d = -d;
    return true;
}

// the fp function: its limb top (|f(x)| < B^top), need and call
int64_t fp_top(fn f, const fx &x) {
    switch (f) {
    case fn::exp: return fp::exp_top(x);
    case fn::expm1: return fp::expm1_top(x);
    case fn::log: return fp::log_top(x);
    case fn::log1p: return fp::log1p_top(x);
    case fn::sin: return fp::sin_top(x);
    case fn::cos: return fp::cos_top(x);
    case fn::tan: return sbn4_fp_tan_top(&x, nullptr);
    case fn::atan: return fp::atan_top(x);
    case fn::asin: return fp::asin_top(x);
    case fn::acos: return fp::acos_top(x);
    case fn::sinh: return fp::sinh_top(x);
    case fn::cosh: return fp::cosh_top(x);
    case fn::tanh: return fp::tanh_top(x);
    case fn::asinh: return fp::asinh_top(x);
    case fn::acosh: return fp::acosh_top(x);
    case fn::atanh: return fp::atanh_top(x);
    default: return x.e + 2 >= 0 ? (x.e + 2) / 3 : -((-(x.e + 2) + 2) / 3);   // cbrt: ceil(e / 3)
    }
}
int64_t fp_need(fn f, const fx &x, int64_t leps) {
    switch (f) {
    case fn::exp: return fp::exp_need(x, leps);
    case fn::expm1: return fp::expm1_need(x, leps);
    case fn::log: return fp::log_need(x, leps);
    case fn::log1p: return fp::log1p_need(x, leps);
    case fn::sin: return fp::sin_need(x, leps);
    case fn::cos: return fp::cos_need(x, leps);
    case fn::tan: return core::fp::tan_need(x, leps);
    case fn::atan: return fp::atan_need(x, leps);
    case fn::asin: return fp::asin_need(x, leps);
    case fn::acos: return fp::acos_need(x, leps);
    case fn::sinh: return fp::sinh_need(x, leps);
    case fn::cosh: return fp::cosh_need(x, leps);
    case fn::tanh: return fp::tanh_need(x, leps);
    case fn::asinh: return fp::asinh_need(x, leps);
    case fn::acosh: return fp::acosh_need(x, leps);
    case fn::atanh: return fp::atanh_need(x, leps);
    default: return fp::cbrt_need(x, leps);
    }
}
status fp_call(fn f, const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) {
    switch (f) {
    case fn::exp: return fp::exp(e, out, z, x, leps);
    case fn::expm1: return fp::expm1(e, out, z, x, leps);
    case fn::log: return fp::log(e, out, z, x, leps);
    case fn::log1p: return fp::log1p(e, out, z, x, leps);
    case fn::sin: return fp::sin(e, out, z, x, leps);
    case fn::cos: return fp::cos(e, out, z, x, leps);
    case fn::tan: return fp::tan(e, out, z, x, leps);
    case fn::atan: return fp::atan(e, out, z, x, leps);
    case fn::asin: return fp::asin(e, out, z, x, leps);
    case fn::acos: return fp::acos(e, out, z, x, leps);
    case fn::sinh: return fp::sinh(e, out, z, x, leps);
    case fn::cosh: return fp::cosh(e, out, z, x, leps);
    case fn::tanh: return fp::tanh(e, out, z, x, leps);
    case fn::asinh: return fp::asinh(e, out, z, x, leps);
    case fn::acosh: return fp::acosh(e, out, z, x, leps);
    case fn::atanh: return fp::atanh(e, out, z, x, leps);
    default: return fp::cbrt(e, out, z, x, leps);
    }
}

// f(0): 0, 1, or acos's pi / 2
enum class at0 : uint8_t { zero, one, half_pi, none };
at0 value_at_zero(fn f) {
    switch (f) {
    case fn::exp: case fn::cos: case fn::cosh: return at0::one;
    case fn::acos: return at0::half_pi;
    case fn::log: case fn::acosh: return at0::none;
    default: return at0::zero;
    }
}

// The ball in f's domain (the whole ball: the radius counted), m's lower / upper |m| bounds Al, A
bool in_domain(fn f, const fx &m, const mag &r) {
    const mag A = mag_of(m), Al = mag_low(m);
    switch (f) {
    case fn::log: return !is_zero(m) && !is_neg(m) && !mag_is_zero(mag_sub_lower(Al, r));
    case fn::log1p:
        if (is_neg(m)) return !mag_is_zero(mag_sub_lower(one, mag_add(A, r)));
        return !mag_is_zero(mag_sub_lower(one, r)) || !mag_is_zero(mag_sub_lower(Al, r));
    case fn::asin: case fn::acos: case fn::atanh: return mag_cmp(mag_add(A, r), one) < 0;
    case fn::acosh: {
        if (is_zero(m) || is_neg(m)) return false;
        const mag v = mag_sub_lower(Al, r);
        return !mag_is_zero(mag_sub_lower(mag_mul_lower(v, v), one));
    }
    default: return true;
    }
}

// The propagated radius: a bound of |f(x) - f(m)| over |x - m| <= r, F an upper bound of |f(m)|; false: no finite bound
// (tan across a pole)
bool radius(fn f, const fx &m, const mag &r, const mag &F, mag &R) {
    if (mag_is_zero(r)) return R = mag_zero(), true;
    const mag A = mag_of(m), Al = mag_low(m);
    switch (f) {
    case fn::exp: R = mag_mul(F, mag_expm1(r)); return true;
    case fn::expm1: R = mag_mul(mag_add(one, F), mag_expm1(r)); return true;
    case fn::log: R = mag_div(r, mag_sub_lower(Al, r)); return true;
    case fn::log1p: {
        mag D;
        if (is_neg(m)) D = mag_sub_lower(one, mag_add(A, r));
        else D = mag_max(mag_sub_lower(one, r), mag_sub_lower(Al, r));
        R = mag_div(r, D);
        return true;
    }
    case fn::sin: case fn::cos: case fn::tanh: R = mag_min(r, two); return true;
    case fn::tan: {
        // |cos m| = 1 / sqrt(1 + tan^2 m) >= 1 / sqrt(1 + F^2); |cos x| >= |cos m| - r = D > 0; |tan'| = 1 / cos^2 <= 1 / D^2
        const mag c = mag_div_lower(one, mag_sqrt(mag_add(one, mag_mul(F, F)))), D = mag_sub_lower(c, r);
        if (mag_is_zero(D)) return false;
        R = mag_div(r, mag_mul_lower(D, D));
        return true;
    }
    case fn::atan: {
        const mag d = mag_sub_lower(Al, r);
        R = mag_div(r, mag_max(one, mag_mul_lower(d, d)));
        return true;
    }
    case fn::asin: case fn::acos: {
        const mag u = mag_add(A, r), D = mag_sub_lower(one, mag_mul(u, u));
        R = mag_div(r, mag_sqrt(D, false));
        return true;
    }
    case fn::sinh: R = mag_mul(mag_mul(r, mag_add(F, one)), mag_exp(r)); return true;
    case fn::cosh: R = mag_mul(mag_mul(r, F), mag_exp(r)); return true;
    case fn::asinh: R = mag_div(r, mag_max(one, mag_sub_lower(Al, r))); return true;
    case fn::acosh: {
        const mag v = mag_sub_lower(Al, r), D = mag_sub_lower(mag_mul_lower(v, v), one);
        R = mag_div(r, mag_sqrt(D, false));
        return true;
    }
    case fn::atanh: {
        const mag u = mag_add(A, r);
        R = mag_div(r, mag_sub_lower(one, mag_mul(u, u)));
        return true;
    }
    default: {   // cbrt
        if (mag_cmp(Al, mag_mul_2exp(r, 1)) > 0) {
            const mag c = mag_cbrt(mag_sub_lower(Al, r), false);
            R = mag_div(r, mag_mul_lower(mag_mul_lower(c, c), mag_up(3, mag_bits)));
        } else {
            R = mag_mul_2exp(mag_cbrt(mag_add(A, r)), 1);
        }
        return true;
    }
    }
}

// Estimates (no rigor needed: they steer leps): |f(m)| < 2^tb, the propagated radius below 2^rtop (no_top: none)
struct estimate {
    int64_t tb, rtop;
};
estimate estimate_of(fn f, const fx &m, const mag &r) {
    const int64_t et = fp_top(f, m), fallback = 64 * (et < -(int64_t(1) << 54) ? -(int64_t(1) << 54) : et);   // (zero: -2^60)
    double md = 0;
    if (!to_d(m, md)) return estimate{fallback, no_top};
    const double am = std::fabs(md);
    double fd = NAN, ld = NAN;   // f(m) (or log2 |f(m)| in lt when it would overflow), log2 |f'(m)|
    double lt = NAN;
    switch (f) {
    case fn::exp: lt = md * log2e, ld = lt; break;
    case fn::expm1: fd = std::expm1(md), ld = md * log2e; if (!std::isfinite(fd)) lt = ld; break;
    case fn::log: fd = std::log(md), ld = -std::log2(md); break;
    case fn::log1p: fd = std::log1p(md), ld = -std::log2(1 + md); break;
    case fn::sin: if (am < 0x1p40) fd = std::sin(md); ld = 0; break;
    case fn::cos: if (am < 0x1p40) fd = std::cos(md); ld = 0; break;
    case fn::tan: if (am < 0x1p40) fd = std::tan(md), ld = std::log2(1 + fd * fd); break;
    case fn::atan: fd = std::atan(md), ld = -std::log2(1 + md * md); break;
    case fn::asin: fd = std::asin(md), ld = -0.5 * std::log2(1 - md * md); break;
    case fn::acos: fd = std::acos(md), ld = -0.5 * std::log2(1 - md * md); break;
    case fn::sinh:
        if (am < 700) fd = std::sinh(md), ld = std::log2(std::cosh(md));
        else lt = am * log2e - 1, ld = lt;
        break;
    case fn::cosh:
        if (am < 700) fd = std::cosh(md), ld = std::log2(std::fabs(std::sinh(md)));
        else lt = am * log2e - 1, ld = lt;
        break;
    case fn::tanh: fd = std::tanh(md), ld = am < 700 ? -2 * std::log2(std::cosh(md)) : -2 * am * log2e; break;
    case fn::asinh: fd = std::asinh(md), ld = -0.5 * std::log2(1 + md * md); break;
    case fn::acosh: fd = std::acosh(md), ld = -0.5 * std::log2(md * md - 1); break;
    case fn::atanh: fd = std::atanh(md), ld = -std::log2(1 - md * md); break;
    default: fd = std::cbrt(md), ld = std::log2(1.0 / 3) - (2.0 / 3) * std::log2(am); break;
    }
    int64_t tb = fallback;
    if (std::isfinite(lt) && std::fabs(lt) < 0x1p60) tb = int64_t(std::ceil(lt)) + 2;
    else if (std::isfinite(fd) && fd != 0) tb = int64_t(std::ilogb(fd)) + 2;
    if (tb > fallback) tb = fallback;
    int64_t rtop = no_top;
    if (r.m && std::isfinite(ld)) {
        const bool grow = f == fn::exp || f == fn::expm1 || f == fn::sinh || f == fn::cosh;
        const double rd = mag_get_d(r), lr = std::log2(grow ? std::expm1(rd) : rd) + ld;
        if (std::isfinite(lr) && std::fabs(lr) < 0x1p60) rtop = int64_t(std::ceil(lr)) + 2;
    }
    return estimate{tb, rtop};
}

// the first run's leps and the finest one a call may take
struct leps_pair {
    int64_t first, finest;
};
leps_pair leps_of(fn f, const fx &m, const mag &r, int64_t p) {
    const estimate s = estimate_of(f, m, r);
    const int64_t l = pick(s.tb, clamp_prec(p), s.rtop, 2);
    return leps_pair{l, finer(l)};
}

constexpr bxr none_ball() noexcept { return bxr{fxr{0, 0}, mag_inf()}; }

}  // namespace

const char *fn_name(fn f) noexcept {
    static const char *const n[fn_count] = {"exp",  "expm1", "log",  "log1p", "sin",  "cos",   "tan",   "atan", "asin",
                                            "acos", "sinh",  "cosh", "tanh",  "asinh", "acosh", "atanh", "cbrt"};
    return n[int(f)];
}

int64_t fn_need(fn f, const bx &x, int64_t p) noexcept {
    if (mag_is_inf(x.r) || !in_domain(f, x.m, x.r)) return 0;
    if (is_zero(x.m)) {
        const at0 v = value_at_zero(f);
        if (v == at0::one) return 1;
        if (v != at0::half_pi) return 0;
        const limb u = 1;
        return fp::atan2_need(fx{&u, 1, 1}, fx{nullptr, 0, 0}, pick(1, clamp_prec(p), no_top, 2));
    }
    return fp_need(f, x.m, leps_of(f, x.m, x.r, p).finest);
}

status fn_call(fn f, const exec &e, bxr &out, limb *z, const bx &x, int64_t p) noexcept {
    if (mag_is_inf(x.r) || !in_domain(f, x.m, x.r)) return out = none_ball(), ok_status();
    p = clamp_prec(p);
    if (is_zero(x.m)) {   // f(0) and the bounds at 0
        const at0 v = value_at_zero(f);
        fxr m{0, 0};
        mag F = mag_zero(), rnd = mag_zero();
        if (v == at0::one) z[0] = 1, m = fxr{1, 1}, F = one;
        if (v == at0::half_pi) {
            const limb u = 1;
            const int64_t leps = pick(1, p, no_top, 2);
            const status s = fp::atan2(e, m, z, fx{&u, 1, 1}, fx{nullptr, 0, 0}, leps);
            if (!s.ok()) return s;
            rnd = mag_pow2(leps);
            F = mag_add(mag_of(fx{z, m.e, m.ns}), rnd);
        }
        mag R;
        if (!radius(f, x.m, x.r, F, R)) return out = none_ball(), ok_status();
        return out = bxr{m, mag_add(R, rnd)}, ok_status();
    }
    const estimate s = estimate_of(f, x.m, x.r);
    int64_t leps = pick(s.tb, p, s.rtop, 2);
    fxr m{};
    status st = fp_call(f, e, m, z, x.m, leps);
    if (!st.ok()) {
        if (st.c != code::unsupported) return st;   // (insufficient: the caller's room)
        // beyond the fp range: sin, cos of a huge argument are within [-1, 1]; the rest has no finite bound
        out = (f == fn::sin || f == fn::cos) ? bxr{fxr{0, 0}, one} : none_ball();
        return ok_status();
    }
    // the estimate high by more than 3 bits (a near-zero value): once more, at most retry_bits finer
    const int64_t n = fp::len(m.ns), tr = n ? top_bits(fx{z, m.e, m.ns}) : no_top;
    if (tr < s.tb - 3 && s.rtop - trim_bits < leps) {
        int64_t l2 = n ? pick(tr, p, s.rtop, 2) : finer(leps);
        if (l2 < finer(leps)) l2 = finer(leps);
        if (l2 < leps) {
            st = fp_call(f, e, m, z, x.m, l2);
            if (!st.ok()) {
                if (st.c != code::unsupported) return st;
                out = (f == fn::sin || f == fn::cos) ? bxr{fxr{0, 0}, one} : none_ball();
                return ok_status();
            }
            leps = l2;
        }
    }
    const mag rnd = mag_pow2(leps), F = mag_add(mag_of(fx{z, m.e, m.ns}), rnd);
    mag R;
    if (!radius(f, x.m, x.r, F, R)) return out = none_ball(), ok_status();
    out = bxr{m, mag_add(R, rnd)};
    return ok_status();
}

}  // namespace sbn4::ball
