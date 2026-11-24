// SPDX-License-Identifier: LGPL-3.0-or-later
// Elementary functions of real balls (ball/elem.hpp): the domain on the whole ball, a double estimate of |f(m)| and of the
// radius's size for the midpoint's leps, the fp function (once more finer when the estimate was high), the radius from a
// bound of |f'| over the ball (mag arithmetic, rounded up).
#include "ball/elem.hpp"
#include "common/algo.hpp"
#include "series/constant.hpp"
#include <bit>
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

constexpr mag one = mag_pow2(0), two = mag_pow2(1);
constexpr double log2e = 1.4426950408889634;
constexpr int64_t exactly_zero = -(int64_t(1) << 59);   // the fp tops of an exactly zero value: -2^60 (log 1, atan2(0, x > 0))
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
    d = double(X) * std::bit_cast<double>(uint64_t(1023 + k) << 52);   // (2^k exactly: k in [-1000, 936])
    if (x.ns & fp::sign_bit) d = -d;
    return true;
}

// ilogb(v) of a finite nonzero v: a normal number's from its bits (no libm call), else libm's
inline int ilogb_d(double v) noexcept {
    const int e = int((std::bit_cast<uint64_t>(v) >> 52) & 0x7ff);
    return e ? e - 1023 : std::ilogb(v);
}

// the fp function: its limb top (|f(x)| < B^top), need and call (inline into fn_need, fn_call: one copy each; per-function
// copies were measured no faster at twice the code, 2026-11-07)
SBN4_BALL_INLINE int64_t fp_top(fn f, const fx &x) {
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
SBN4_BALL_INLINE int64_t fp_need(fn f, const fx &x, int64_t leps) {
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
SBN4_BALL_INLINE status fp_call(fn f, const exec &e, fxr &out, limb *z, const fx &x, int64_t leps) {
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
constexpr at0 value_at_zero(fn f) {
    switch (f) {
    case fn::exp: case fn::cos: case fn::cosh: return at0::one;
    case fn::acos: return at0::half_pi;
    case fn::log: case fn::acosh: return at0::none;
    default: return at0::zero;
    }
}

// The ball in f's domain (the whole ball: the radius counted), m's lower / upper |m| bounds Al, A; an exact point may be
// a closed end (asin, acos of +-1, acosh of 1)
[[gnu::noinline]] bool in_domain_r(fn f, const fx &m, const mag &r);
SBN4_BALL_INLINE bool in_domain(fn f, const fx &m, const mag &r) {
    if (!r.m) {
        switch (f) {
        case fn::log: return !is_zero(m) && !is_neg(m);
        case fn::log1p: return !is_neg(m) || detail::abs_cmp_mag(m, one) < 0;
        case fn::asin: case fn::acos: return detail::abs_cmp_mag(m, one) <= 0;
        case fn::atanh: return detail::abs_cmp_mag(m, one) < 0;
        case fn::acosh: return !is_neg(m) && detail::abs_cmp_mag(m, one) >= 0;
        default: return true;
        }
    }
    switch (f) {
    case fn::log: case fn::log1p: case fn::asin: case fn::acos: case fn::atanh: case fn::acosh: return in_domain_r(f, m, r);
    default: return true;   // (the rest: every real)
    }
}
// (with a radius: one copy for every function, out of line)
bool in_domain_r(fn f, const fx &m, const mag &r) {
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
[[gnu::noinline]] bool radius(fn f, const fx &m, const mag &r, const mag &F, mag &R) {
    if (mag_is_zero(r)) return R = mag_zero(), true;
    switch (f) {
    case fn::exp: R = mag_mul(F, mag_expm1(r)); return true;
    case fn::expm1: R = mag_mul(mag_add(one, F), mag_expm1(r)); return true;
    case fn::log: R = mag_div(r, mag_sub_lower(mag_low(m), r)); return true;
    case fn::log1p: {
        mag D;
        if (is_neg(m)) D = mag_sub_lower(one, mag_add(mag_of(m), r));
        else D = mag_max(mag_sub_lower(one, r), mag_sub_lower(mag_low(m), r));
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
        const mag d = mag_sub_lower(mag_low(m), r);
        R = mag_div(r, mag_max(one, mag_mul_lower(d, d)));
        return true;
    }
    case fn::asin: case fn::acos: {
        const mag u = mag_add(mag_of(m), r), D = mag_sub_lower(one, mag_mul(u, u));
        R = mag_div(r, mag_sqrt(D, false));
        return true;
    }
    case fn::sinh: R = mag_mul(mag_mul(r, mag_add(F, one)), mag_exp(r)); return true;
    case fn::cosh: R = mag_mul(mag_mul(r, F), mag_exp(r)); return true;
    case fn::asinh: R = mag_div(r, mag_max(one, mag_sub_lower(mag_low(m), r))); return true;
    case fn::acosh: {
        const mag v = mag_sub_lower(mag_low(m), r), D = mag_sub_lower(mag_mul_lower(v, v), one);
        R = mag_div(r, mag_sqrt(D, false));
        return true;
    }
    case fn::atanh: {
        const mag u = mag_add(mag_of(m), r);
        R = mag_div(r, mag_sub_lower(one, mag_mul(u, u)));
        return true;
    }
    default: {   // cbrt
        const mag Al = mag_low(m);
        if (mag_cmp(Al, mag_mul_2exp(r, 1)) > 0) {
            const mag c = mag_cbrt(mag_sub_lower(Al, r), false);
            R = mag_div(r, mag_mul_lower(mag_mul_lower(c, c), mag_up(3, mag_bits)));
        } else {
            R = mag_mul_2exp(mag_cbrt(mag_add(mag_of(m), r)), 1);
        }
        return true;
    }
    }
}

// Estimates (no rigor needed: they steer leps): |f(m)| < 2^tb, the propagated radius below 2^rtop (no_top: none)
struct estimate {
    int64_t tb, rtop;
};
// The propagated radius's size from f's derivative at the midpoint (only with a radius: one copy, out of line)
[[gnu::noinline]] int64_t rtop_of(fn f, double md, double am, double fd, double lt, const mag &r) {
    int64_t rtop = no_top;
    {
        double ld = NAN;   // log2 |f'(m)|
        switch (f) {
        case fn::exp: ld = lt; break;
        case fn::expm1: ld = md * log2e; break;
        case fn::log: ld = -std::log2(md); break;
        case fn::log1p: ld = -std::log2(1 + md); break;
        case fn::sin: case fn::cos: ld = 0; break;
        case fn::tan: if (am < 0x1p40) ld = std::log2(1 + fd * fd); break;
        case fn::atan: ld = -std::log2(1 + md * md); break;
        case fn::asin: case fn::acos: ld = -0.5 * std::log2(1 - md * md); break;
        case fn::sinh: ld = am < 700 ? std::log2(std::cosh(md)) : lt; break;
        case fn::cosh: ld = am < 700 ? std::log2(std::fabs(std::sinh(md))) : lt; break;
        case fn::tanh: ld = am < 700 ? -2 * std::log2(std::cosh(md)) : -2 * am * log2e; break;
        case fn::asinh: ld = -0.5 * std::log2(1 + md * md); break;
        case fn::acosh: ld = -0.5 * std::log2(md * md - 1); break;
        case fn::atanh: ld = -std::log2(1 - md * md); break;
        default: ld = std::log2(1.0 / 3) - (2.0 / 3) * std::log2(am); break;
        }
        if (std::isfinite(ld)) {
            const bool grow = f == fn::exp || f == fn::expm1 || f == fn::sinh || f == fn::cosh;
            // (log2 r from the mag: a double of r would clamp below 2^-1000, steering leps to 2^-1000; expm1(r) ~ r below
            // 2^-30)
            const double lr = (grow && r.e > -30 ? std::log2(std::expm1(mag_get_d(r))) : mag_log2(r)) + ld;
            if (std::isfinite(lr) && std::fabs(lr) < 0x1p60) rtop = int64_t(std::ceil(lr)) + 2;
        }
    }
    return rtop;
}
// (et = fp_top(m), within the format: the caller's). The derivative's size (ld) only with a radius: exact inputs make
// no libm calls for it.
SBN4_BALL_INLINE estimate estimate_of(fn f, const fx &m, const mag &r, int64_t et) {
    const int64_t fallback = 64 * (et < -(int64_t(1) << 54) ? -(int64_t(1) << 54) : et);   // (zero: -2^60)
    double md = 0;
    if (!to_d(m, md)) return estimate{fallback, no_top};
    const double am = std::fabs(md);
    double fd = NAN, lt = NAN;   // f(m) (or log2 |f(m)| in lt when it would overflow)
    switch (f) {
    case fn::exp: lt = md * log2e; break;
    case fn::expm1: fd = std::expm1(md); if (!std::isfinite(fd)) lt = md * log2e; break;
    case fn::log: fd = std::log(md); break;
    case fn::log1p: fd = std::log1p(md); break;
    case fn::sin: if (am < 0x1p40) fd = std::sin(md); break;
    case fn::cos: if (am < 0x1p40) fd = std::cos(md); break;
    case fn::tan: if (am < 0x1p40) fd = std::tan(md); break;
    case fn::atan: fd = std::atan(md); break;
    case fn::asin: fd = std::asin(md); break;
    case fn::acos: fd = std::acos(md); break;
    case fn::sinh: if (am < 700) fd = std::sinh(md); else lt = am * log2e - 1; break;
    case fn::cosh: if (am < 700) fd = std::cosh(md); else lt = am * log2e - 1; break;
    case fn::tanh: fd = std::tanh(md); break;
    case fn::asinh: fd = std::asinh(md); break;
    case fn::acosh: fd = std::acosh(md); break;
    case fn::atanh: fd = std::atanh(md); break;
    default: fd = std::cbrt(md); break;
    }
    int64_t tb = fallback;
    if (std::isfinite(lt) && std::fabs(lt) < 0x1p60) tb = int64_t(std::ceil(lt)) + 2;
    else if (std::isfinite(fd) && fd != 0) tb = int64_t(ilogb_d(fd)) + 2;
    if (tb > fallback) tb = fallback;
    return estimate{tb, r.m ? rtop_of(f, md, am, fd, lt, r) : no_top};
}

// the first run's leps and the finest one a call may take
struct leps_pair {
    int64_t first, finest;
};
leps_pair leps_from(const estimate &s, int64_t p) {
    const int64_t l = pick(s.tb, clamp_prec(p), s.rtop, 2);
    return leps_pair{l, finer(l)};
}

constexpr bxr none_ball() noexcept { return bxr{fxr{0, 0}, mag_inf()}; }
// the fp function's largest k (its calls above: unsupported, subject::size_limit); cbrt: the products' (none here)
int64_t kmax_of(fn f) {
    switch (f) {
    case fn::exp: return plan::fp_exp_kmax(false);
    case fn::expm1: return plan::fp_exp_kmax(true);
    case fn::log: case fn::log1p: return plan::fp_log_kmax();
    case fn::sin: case fn::cos: case fn::tan: case fn::atan: case fn::asin: case fn::acos: return plan::fp_trig_kmax();
    case fn::cbrt: return INT64_MAX;
    default: return plan::fp_hyp_kmax();
    }
}
// f(m) beyond: its top above the fp exponent range (et; exp's sentinel 2^60 for a huge argument; a wide radius would
// make the leps beyond the fp range too; checked before the estimate), or its need k at the finest leps a call may take
// above the fp function's k: the fp call would be unsupported (fn_need 0: nothing written)
constexpr bool beyond_format(int64_t et) noexcept { return et > fp::max_exponent; }
// (needs to 2^20 limbs: within every fp function's k, the least trig's 2^21 - 8; tests/gate/ball_elem_gate.cpp checks)
inline bool beyond_size(fn f, int64_t k) { return k > (int64_t(1) << 20) && k > kmax_of(f); }
// the ball for an fp call beyond its range: sin, cos within [-1, 1]; the rest has no finite bound
bxr beyond_ball(fn f) { return f == fn::sin || f == fn::cos ? bxr{fxr{0, 0}, one} : none_ball(); }

// The midpoint by run(leps, m) at the estimate's leps, once more (at most retry_bits finer) when the result shows the
// estimate was high by more than 3 bits and the radius does not dominate. ok: m and leps set; else run's status.
// run_estimated_inline: the same, always inline (atan2, pow, root: their run halves serve two entry points since R3,
// which made the compiler keep a shared out-of-line copy: atan2 +3-11 %, pow +2-4 %; inline in each, as before R3).
template <class Run>
SBN4_BALL_INLINE status run_estimated_inline(Run &&run, const estimate &s, int64_t p, const limb *z, fxr &m, int64_t &leps) {
    leps = pick(s.tb, p, s.rtop, 2);
    status st = run(leps, m);
    if (!st.ok()) return st;
    const int64_t n = fp::len(m.ns), tr = n ? top_bits(fx{z, m.e, m.ns}) : no_top;
    if (tr < s.tb - 3 && s.rtop - trim_bits < leps) {
        int64_t l2 = n ? pick(tr, p, s.rtop, 2) : finer(leps);
        if (l2 < finer(leps)) l2 = finer(leps);
        if (l2 < leps) {
            st = run(l2, m);
            if (!st.ok()) return st;
            leps = l2;
        }
    }
    return ok_status();
}
template <class Run> status run_estimated(Run &&run, const estimate &s, int64_t p, const limb *z, fxr &m, int64_t &leps) {
    return run_estimated_inline(run, s, p, z, m, leps);
}
// an estimate's log2 values to bits (non-finite or far out: the fallback)
int64_t bits_of(double l, int64_t fallback) {
    return std::isfinite(l) && std::fabs(l) < 0x1p60 ? int64_t(std::ceil(l)) + 2 : fallback;
}
int64_t clamp_top(int64_t et) {
    constexpr int64_t lim = int64_t(1) << 54;
    return 64 * (et < -lim ? -lim : et > lim ? lim : et);
}

}  // namespace

const char *fn_name(fn f) noexcept {
    static const char *const n[fn_count] = {"exp",  "expm1", "log",  "log1p", "sin",  "cos",   "tan",   "atan", "asin",
                                            "acos", "sinh",  "cosh", "tanh",  "asinh", "acosh", "atanh", "cbrt"};
    return n[int(f)];
}

namespace {

// f(0) and the bounds at 0 (one copy, out of line)
[[gnu::noinline]] status at_zero(fn f, const exec &e, bxr &out, limb *z, const bx &x, int64_t p) {
    const at0 v = value_at_zero(f);
    fxr m{0, 0};
    mag Fm = mag_zero(), rnd = mag_zero();
    if (v == at0::one) z[0] = 1, m = fxr{1, 1}, Fm = one;
    if (v == at0::half_pi) {
        const limb u = 1;
        const int64_t leps = pick(1, p, no_top, 2);
        const status s = fp::atan2(e, m, z, fx{&u, 1, 1}, fx{nullptr, 0, 0}, leps);
        if (!s.ok()) return s;
        rnd = mag_pow2(leps);
        Fm = mag_add(mag_of(fx{z, m.e, m.ns}), rnd);
    }
    mag R;
    if (!radius(f, x.m, x.r, Fm, R)) return out = none_ball(), ok_status();
    return out = bxr{m, mag_add(R, rnd)}, ok_status();
}
// f(m) exactly 0 (log 1, acosh 1: the fp top -2^60): the radius alone
[[gnu::noinline]] status exactly_zero_value(fn f, bxr &out, const bx &x) {
    mag R;
    if (!radius(f, x.m, x.r, mag_zero(), R)) return out = none_ball(), ok_status();
    return out = bxr{fxr{0, 0}, R}, ok_status();
}
// the result's radius for an input with one (out of line)
[[gnu::noinline]] status with_radius(fn f, bxr &out, const limb *z, const fxr &m, const bx &x, const mag &rnd) {
    const bool reads_f = f == fn::exp || f == fn::expm1 || f == fn::tan || f == fn::sinh || f == fn::cosh;
    const mag Fm = reads_f ? mag_add(mag_of(fx{z, m.e, m.ns}), rnd) : mag_zero();   // (|f(m)|: exp expm1 tan sinh cosh)
    mag R;
    if (!radius(f, x.m, x.r, Fm, R)) return out = none_ball(), ok_status();
    out = bxr{m, mag_add(R, rnd)};
    return ok_status();
}

}  // namespace

namespace {

// The shared halves of fn_need, fn_call and the prepared forms (refactor R3: one plan for the need and the run): the
// case and estimate (the need only where `need` is asked: fn_call's own plan skips at_zero's), then the run of a case.
enum class fcase : uint8_t { run, none, at_zero, exactly_zero, beyond };
template <bool need> SBN4_BALL_INLINE fn_prepared fn_plan(fn f, const bx &x, int64_t p) {
    fn_prepared w{};
    w.f = f, w.p = clamp_prec(p);
    if (mag_is_inf(x.r) || !in_domain(f, x.m, x.r)) return w.how = uint8_t(fcase::none), w;
    if (is_zero(x.m)) {
        w.how = uint8_t(fcase::at_zero);
        if constexpr (need) {
            const at0 v = value_at_zero(f);
            const limb u = 1;
            w.need = v == at0::one ? 1 : v != at0::half_pi ? 0 : fp::atan2_need(fx{&u, 1, 1}, fx{nullptr, 0, 0}, pick(1, w.p, no_top, 2));
        }
        return w;
    }
    const int64_t et = fp_top(f, x.m);
    if (et <= exactly_zero) return w.how = uint8_t(fcase::exactly_zero), w;   // (log 1, acosh 1)
    if (beyond_format(et)) return w.how = uint8_t(fcase::beyond), w;   // (beyond: +inf or [0 +- 1], nothing written)
    const estimate s = estimate_of(f, x.m, x.r, et);   // (once: the size check and the run)
    const int64_t k = fp_need(f, x.m, leps_from(s, w.p).finest);
    if (beyond_size(f, k)) return w.how = uint8_t(fcase::beyond), w;
    w.how = uint8_t(fcase::run), w.need = k, w.tb = s.tb, w.rtop = s.rtop;
    return w;
}
SBN4_BALL_INLINE status fn_run(const exec &e, bxr &out, limb *z, const bx &x, const fn_prepared &w) {
    const fn f = w.f;
    switch (fcase(w.how)) {
    case fcase::none: return out = none_ball(), ok_status();
    case fcase::at_zero: return at_zero(f, e, out, z, x, w.p);
    case fcase::exactly_zero: return exactly_zero_value(f, out, x);
    case fcase::beyond: return out = beyond_ball(f), ok_status();
    case fcase::run: break;
    }
    int64_t leps = 0;
    fxr m{};
    const status st = run_estimated([&](int64_t l, fxr &o) { return fp_call(f, e, o, z, x.m, l); }, estimate{w.tb, w.rtop},
                                    w.p, z, m, leps);
    if (!st.ok()) {
        if (st.c != code::unsupported) return st;   // (insufficient: the caller's room)
        out = beyond_ball(f);   // (beyond the fp range: sin, cos of a huge argument)
        return ok_status();
    }
    const mag rnd = mag_pow2(leps);
    if (!x.r.m) return out = bxr{m, rnd}, ok_status();   // (an exact input: the rounding alone; radius() would give 0)
    return with_radius(f, out, z, m, x, rnd);
}

}  // namespace

int64_t fn_need(fn f, const bx &x, int64_t p) noexcept { return fn_plan<true>(f, x, p).need; }
status fn_call(fn f, const exec &e, bxr &out, limb *z, const bx &x, int64_t p) noexcept {
    return fn_run(e, out, z, x, fn_plan<false>(f, x, p));
}
fn_prepared fn_prepare(fn f, const bx &x, int64_t p) noexcept { return fn_plan<true>(f, x, p); }
status fn_call(const exec &e, bxr &out, limb *z, const bx &x, const fn_prepared &w) noexcept { return fn_run(e, out, z, x, w); }

// ======== atan2, pow, root, constants ========
namespace {

// Exact compile-time equivalents of mag_set_d(1.5707963267948968) and mag_set_d(0.6931471805599454)
constexpr mag half_pi_up{843314857ull, 1}, ln2_up{744261118ull, 0};

// atan2's specials: none when an input radius is +inf, both midpoints are 0, the box reaches the origin (rx + ry at
// least max(|mx|, |my|), a lower bound of the midpoint's distance) or crosses the cut (y around 0 with ry > 0, x not
// positive). R = (pi / 2) (rx + ry) / rho: a point within delta < rho of p turns by at most asin(delta / rho).
bool atan2_radius(const bx &y, const bx &x, mag &R) {
    if (mag_is_inf(y.r) || mag_is_inf(x.r) || (is_zero(y.m) && is_zero(x.m))) return false;
    const mag delta = mag_add(y.r, x.r), rho = mag_max(mag_low(x.m), mag_low(y.m));
    if (delta.m && mag_cmp(delta, rho) >= 0) return false;
    if (y.r.m && contains_zero(y) && (is_neg(x.m) || contains_zero(x))) return false;
    R = delta.m ? mag_div(mag_mul(half_pi_up, delta), rho) : mag_zero();
    return true;
}
estimate atan2_estimate(const fx &y, const fx &x, const mag &delta) {
    const int64_t fallback = clamp_top(fp::atan2_top(y, x));
    double yd = 0, xd = 0;
    if ((!is_zero(y) && !to_d(y, yd)) || (!is_zero(x) && !to_d(x, xd))) return estimate{fallback, no_top};
    const double fd = std::atan2(yd, xd);
    int64_t tb = fd != 0 ? bits_of(std::log2(std::fabs(fd)), fallback) : fallback;
    if (tb > fallback) tb = fallback;
    const int64_t rtop = delta.m ? bits_of(mag_log2(delta) - std::log2(std::hypot(xd, yd)) + 1, no_top) : no_top;
    return estimate{tb, rtop};
}

// pow's case: one (the result exactly 1), zero_base (x's midpoint 0: [0 +- rx^n]), power (x around 0, y an exact
// positive word n: R = n rx (|mx| + rx)^(n - 1)), log (x excludes 0: w = y log|x| moves by at most ry (|log mx| + Lr) +
// |my| Lr, Lr = rx / (|mx| - rx); R = |x^y| (e^dw - 1)), unit (y's midpoint 0: the midpoint 1, the same dw), none
enum class pcase : uint8_t { one, zero_base, power, log, unit, none };
bool small_word(const fx &y, uint64_t &n) {
    if (!fp::pow_y_integer(y) || (y.ns & fp::sign_bit) || y.e != 1 || fp::len(y.ns) != 1) return false;
    n = y.d[0];
    return true;
}
pcase pow_case(const bx &x, const bx &y) {
    if (mag_is_inf(x.r) || mag_is_inf(y.r)) return pcase::none;
    uint64_t n = 0;
    if (is_zero(y.m)) {
        if (!y.r.m) return pcase::one;
        return sign(x) == tri::gt ? pcase::unit : pcase::none;
    }
    const bool yint = !y.r.m && fp::pow_y_integer(y.m);
    if (is_zero(x.m)) return !y.r.m && small_word(y.m, n) ? pcase::zero_base : pcase::none;
    if (!mag_is_zero(mag_sub_lower(mag_low(x.m), x.r))) return is_neg(x.m) && !yint ? pcase::none : pcase::log;
    return !y.r.m && small_word(y.m, n) ? pcase::power : pcase::none;
}
// the change of w = y log|x| over the balls (log and unit cases)
mag pow_dw(const bx &x, const bx &y) {
    const mag d = mag_sub_lower(mag_low(x.m), x.r), Lr = x.r.m ? mag_div(x.r, d) : mag_zero();
    const int64_t tb = top_bits(x.m);
    const mag Lm = mag_mul(mag_up(uint64_t(tb < 0 ? -tb : tb) + 1, mag_bits), ln2_up);   // |log mx| <= (|tb| + 1) ln 2
    return mag_add(mag_mul(y.r, mag_add(Lm, Lr)), mag_mul(mag_of(y.m), Lr));
}
estimate pow_estimate(const bx &x, const bx &y) {
    const int64_t fallback = clamp_top(fp::pow_top(x.m, y.m));
    double xd = 0, yd = 0;
    if (!to_d(x.m, xd) || !to_d(y.m, yd)) return estimate{fallback, no_top};
    const double l = yd * std::log2(std::fabs(xd));
    int64_t tb = bits_of(l, fallback);
    if (tb > fallback) tb = fallback;
    // log2(ry |log x| + |y| rx / |x|) from the two terms' logs (mags: no clamp below 2^-1000)
    const double t1 = mag_log2(y.r) + std::log2(std::fabs(std::log(std::fabs(xd)))),
                 t2 = std::log2(std::fabs(yd)) + mag_log2(x.r) - std::log2(std::fabs(xd));
    const double tm = sbn4::algo::max(t1, t2), lw = tm + std::log2(1 + std::exp2(sbn4::algo::min(t1, t2) - tm));
    return estimate{tb, std::isfinite(lw) ? bits_of(l + lw, no_top) : no_top};
}

// root's case: zero (exactly 0), odd_zero (x's midpoint 0, n odd: [0 +- rx^(1/n)]), deriv (|mx| > rx: the derivative
// xi^(1/n - 1) / n decreases, so at most root(d) / (n d) <= |f| / (n d) over the ball: R = rx |f| / (n d), d = |mx| -
// rx), holder (n odd, x around 0: R = 2 (|mx| + rx)^(1/n)), none (n = 0, an even root of
// a ball reaching below 0, +inf)
enum class rcase : uint8_t { zero, odd_zero, deriv, holder, none };
rcase root_case(const bx &x, uint64_t n) {
    if (!n || mag_is_inf(x.r)) return rcase::none;
    const bool odd = n & 1;
    if (is_zero(x.m)) return !x.r.m ? rcase::zero : odd ? rcase::odd_zero : rcase::none;
    if (!odd && is_neg(x.m)) return rcase::none;
    if (!mag_is_zero(mag_sub_lower(mag_low(x.m), x.r))) return rcase::deriv;
    return odd ? rcase::holder : rcase::none;
}
estimate root_estimate(const bx &x, uint64_t n) {
    const int64_t fallback = clamp_top(fp::root_top(x.m, n));
    double xd = 0;
    if (!to_d(x.m, xd)) return estimate{fallback, no_top};
    const double l = std::log2(std::fabs(xd)) / double(n);
    int64_t tb = bits_of(l, fallback);
    if (tb > fallback) tb = fallback;
    return estimate{tb, x.r.m ? bits_of(mag_log2(x.r) + l - std::log2(double(n) * std::fabs(xd)), no_top) : no_top};
}

series::constant_id id_of(constant c) {
    switch (c) {
    case constant::pi: return series::constant_id::pi;
    case constant::e: return series::constant_id::e;
    case constant::log2: return series::constant_id::log2;
    case constant::zeta3: return series::constant_id::zeta3;
    case constant::catalan: return series::constant_id::catalan;
    default: return series::constant_id::gamma;
    }
}
// the constant's leps: |value| < 2^tb, tb - p - guard bits, within the query's [-2^40, 0]
int64_t constant_leps(constant c, int64_t p) {
    const int64_t tb = int64_t(std::ceil(series::constant_of(id_of(c)).log2_value)) + 1;
    int64_t l = tb - clamp_prec(p) - guard_bits;
    constexpr int64_t lo = -(int64_t(1) << 40);
    return l > 0 ? 0 : l < lo ? lo : l;
}

}  // namespace

namespace {

// The shared halves of atan2_need, atan2 and the prepared forms (as fn_plan / fn_run): how 0 the run, 1 none, 2 the
// value exactly 0 (y = 0, x > 0: the radius R alone)
template <bool need> SBN4_BALL_INLINE fn_prepared atan2_plan(const bx &y, const bx &x, int64_t p) {
    fn_prepared w{};
    w.p = clamp_prec(p);
    if (!atan2_radius(y, x, w.R)) return w.how = 1, w;
    if (fp::atan2_top(y.m, x.m) <= exactly_zero) return w.how = 2, w;
    const estimate s = atan2_estimate(y.m, x.m, mag_add(y.r, x.r));
    w.tb = s.tb, w.rtop = s.rtop;
    if constexpr (need) w.need = fp::atan2_need(y.m, x.m, finer(pick(s.tb, w.p, s.rtop, 2)));
    return w;
}
SBN4_BALL_INLINE status atan2_run(const exec &e, bxr &out, limb *z, const bx &y, const bx &x, const fn_prepared &w) {
    if (w.how == 1) return out = none_ball(), ok_status();
    if (w.how == 2) return out = bxr{fxr{0, 0}, w.R}, ok_status();
    int64_t leps = 0;
    fxr m{};
    const status st = run_estimated_inline([&](int64_t l, fxr &o) { return fp::atan2(e, o, z, y.m, x.m, l); },
                                    estimate{w.tb, w.rtop}, w.p, z, m, leps);
    if (!st.ok()) return st.c == code::unsupported ? (out = none_ball(), ok_status()) : st;
    out = bxr{m, mag_add(w.R, mag_pow2(leps))};
    return ok_status();
}

// pow's: how the pcase; none also where the result is beyond the format (pow_need at leps 0: the call's test); need
// as pow_need's (the finest leps; beyond pow_over: 0)
template <bool need> SBN4_BALL_INLINE fn_prepared pow_plan(const bx &x, const bx &y, int64_t p) {
    fn_prepared w{};
    w.p = clamp_prec(p);
    const pcase c = pow_case(x, y);
    w.how = uint8_t(c);
    if (c == pcase::one || c == pcase::unit) w.need = 1;
    if (c != pcase::log && c != pcase::power) return w;
    const estimate s = pow_estimate(x, y);
    w.tb = s.tb, w.rtop = s.rtop;
    if constexpr (need) {
        const int64_t k = fp::pow_need(x.m, y.m, finer(pick(s.tb, w.p, s.rtop, 2)));
        w.need = k >= fp::pow_over ? 0 : k;
    }
    if (fp::pow_need(x.m, y.m, 0) >= fp::pow_over) w.how = uint8_t(pcase::none);   // (beyond the format)
    return w;
}
SBN4_BALL_INLINE status pow_run(const exec &e, bxr &out, limb *z, const bx &x, const bx &y, const fn_prepared &w) {
    const pcase c = pcase(w.how);
    switch (c) {
    case pcase::none: return out = none_ball(), ok_status();
    case pcase::one: return z[0] = 1, out = bxr{fxr{1, 1}, mag_zero()}, ok_status();
    case pcase::unit: return z[0] = 1, out = bxr{fxr{1, 1}, mag_expm1(pow_dw(x, y))}, ok_status();
    case pcase::zero_base: return out = bxr{fxr{0, 0}, mag_pow(x.r, y.m.d[0])}, ok_status();
    default: break;
    }
    int64_t leps = 0;
    fxr m{};
    const status st = run_estimated_inline([&](int64_t l, fxr &o) { return fp::pow(e, o, z, x.m, y.m, l); },
                                    estimate{w.tb, w.rtop}, w.p, z, m, leps);
    if (!st.ok()) return st.c == code::unsupported ? (out = none_ball(), ok_status()) : st;
    const mag rnd = mag_pow2(leps), F = mag_add(mag_of(fx{z, m.e, m.ns}), rnd);
    mag R;
    if (c == pcase::log) {
        R = mag_mul(F, mag_expm1(pow_dw(x, y)));
    } else {   // power: n rx (|mx| + rx)^(n - 1)
        const uint64_t n = y.m.d[0];
        R = mag_mul(mag_mul(mag_up(n, mag_bits), x.r), mag_pow(mag_add(mag_of(x.m), x.r), n - 1));
    }
    out = bxr{m, mag_add(R, rnd)};
    return ok_status();
}

// root's: how the rcase, the estimate for deriv and holder
template <bool need> SBN4_BALL_INLINE fn_prepared root_plan(const bx &x, uint64_t n, int64_t p) {
    fn_prepared w{};
    w.p = clamp_prec(p);
    const rcase c = root_case(x, n);
    w.how = uint8_t(c);
    if (c != rcase::deriv && c != rcase::holder) return w;
    const estimate s = root_estimate(x, n);
    w.tb = s.tb, w.rtop = s.rtop;
    if constexpr (need) w.need = fp::root_need(x.m, n, finer(pick(s.tb, w.p, s.rtop, 2)));
    return w;
}
SBN4_BALL_INLINE status root_run(const exec &e, bxr &out, limb *z, const bx &x, uint64_t n, const fn_prepared &w) {
    const rcase c = rcase(w.how);
    switch (c) {
    case rcase::none: return out = none_ball(), ok_status();
    case rcase::zero: return out = bxr{fxr{0, 0}, mag_zero()}, ok_status();
    case rcase::odd_zero: return out = bxr{fxr{0, 0}, mag_root(x.r, n)}, ok_status();
    default: break;
    }
    int64_t leps = 0;
    fxr m{};
    const status st = run_estimated_inline([&](int64_t l, fxr &o) { return fp::root(e, o, z, x.m, n, l); },
                                    estimate{w.tb, w.rtop}, w.p, z, m, leps);
    if (!st.ok()) return st.c == code::unsupported ? (out = none_ball(), ok_status()) : st;
    const mag rnd = mag_pow2(leps), F = mag_add(mag_of(fx{z, m.e, m.ns}), rnd);
    mag R = mag_zero();
    if (c == rcase::holder) {
        R = mag_mul_2exp(mag_root(mag_add(mag_of(x.m), x.r), n), 1);
    } else if (x.r.m) {
        const mag d = mag_sub_lower(mag_low(x.m), x.r);
        R = mag_div(mag_mul(x.r, F), mag_mul_lower(mag_down(n, mag_bits), d));
    }
    out = bxr{m, mag_add(R, rnd)};
    return ok_status();
}

}  // namespace

int64_t atan2_need(const bx &y, const bx &x, int64_t p) noexcept { return atan2_plan<true>(y, x, p).need; }
status atan2(const exec &e, bxr &out, limb *z, const bx &y, const bx &x, int64_t p) noexcept {
    return atan2_run(e, out, z, y, x, atan2_plan<false>(y, x, p));
}
fn_prepared atan2_prepare(const bx &y, const bx &x, int64_t p) noexcept { return atan2_plan<true>(y, x, p); }
status atan2(const exec &e, bxr &out, limb *z, const bx &y, const bx &x, const fn_prepared &w) noexcept {
    return atan2_run(e, out, z, y, x, w);
}
int64_t pow_need(const bx &x, const bx &y, int64_t p) noexcept { return pow_plan<true>(x, y, p).need; }
status pow(const exec &e, bxr &out, limb *z, const bx &x, const bx &y, int64_t p) noexcept {
    return pow_run(e, out, z, x, y, pow_plan<false>(x, y, p));
}
fn_prepared pow_prepare(const bx &x, const bx &y, int64_t p) noexcept { return pow_plan<true>(x, y, p); }
status pow(const exec &e, bxr &out, limb *z, const bx &x, const bx &y, const fn_prepared &w) noexcept {
    return pow_run(e, out, z, x, y, w);
}
int64_t root_need(const bx &x, uint64_t n, int64_t p) noexcept { return root_plan<true>(x, n, p).need; }
status root(const exec &e, bxr &out, limb *z, const bx &x, uint64_t n, int64_t p) noexcept {
    return root_run(e, out, z, x, n, root_plan<false>(x, n, p));
}
fn_prepared root_prepare(const bx &x, uint64_t n, int64_t p) noexcept { return root_plan<true>(x, n, p); }
status root(const exec &e, bxr &out, limb *z, const bx &x, uint64_t n, const fn_prepared &w) noexcept {
    return root_run(e, out, z, x, n, w);
}

const char *constant_name(constant c) noexcept { return series::constant_name(id_of(c)); }
int64_t constant_need(constant c, int64_t p) noexcept {
    series::constant_plan q;
    if (!series::constant_query(id_of(c), constant_leps(c, p), series::series_limits{}, series::series_switches{}, q).ok())
        return 0;
    return q.limbs;
}
status constant_value(const exec &e, bxr &out, limb *z, constant c, int64_t p) noexcept {
    series::constant_plan q;
    const uint64_t room = e.stack.room(1);
    const status s = series::constant_query(id_of(c), constant_leps(c, p),
                                            series::series_limits{room ? room : 1, e.team.t ? e.team.width : 1u},
                                            series::series_switches{}, q);
    if (!s.ok()) return s;
    out = bxr{series::constant_execute(q, e, z), mag_pow2(q.leps)};
    return ok_status();
}
status constant_prepare(constant c, int64_t p, const series::series_limits &limits, series::constant_plan &q) noexcept {
    return series::constant_query(id_of(c), constant_leps(c, p), limits, series::series_switches{}, q);
}
bxr constant_value(const exec &e, limb *z, const series::constant_plan &q) noexcept {
    return bxr{series::constant_execute(q, e, z), mag_pow2(q.leps)};
}

}  // namespace sbn4::ball
