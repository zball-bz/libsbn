// SPDX-License-Identifier: LGPL-3.0-or-later
// Elementary functions of real balls (ball/elem.hpp), decided by independent references (contract 04 "ball 包含性"):
// for x at the ball's ends, midpoint and random points between, f(x) lies in [M - R, M + R] by the tests' own integer
// references (tests/support/ball_ref.hpp: exp, sin, cos, pi and log on naturals, sharing nothing with the library's
// fp functions; the inverse functions by their monotone inverses at M - R and M + R, cbrt and root by exact powers;
// the references' error 192 bits below the radius). The constants against MPFR's digits (tests/support/
// constant_prefixes.hpp). Also: exact well-conditioned inputs give a radius of at most |M| 2^(1 - p); no write beyond
// the need, the input unchanged; zero midpoints (f(0) and the bounds at 0); the domain edges (+inf); huge arguments
// (sin, cos: [0 +- 1]; exp: +inf). Precisions 2 .. 1000 bits (and 13000: the planned fp paths, fewer cases). Every case
// of fn_call, atan2, pow, root and the constants also by its prepared form (refactor R3): the same need and bits.
#include "ball/elem.hpp"
#include "region/region.hpp"
#include "support/ball_num.hpp"
#include "support/ball_ref.hpp"
#include "support/constant_prefixes.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace sbn4::ball;
using namespace ballnum;
gate::rng Rg(0xe1e0'0001);
sbn4::region reg;
uint64_t cases = 0, points = 0, skipped = 0, controls = 0;

static_assert(int(fn::exp) == int(ballref::f1::exp) && int(fn::tan) == int(ballref::f1::tan) &&
              int(fn::atanh) == int(ballref::f1::atanh) && int(fn::cbrt) == int(ballref::f1::cbrt) && fn_count == 17);

struct ballv {
    std::vector<limb> d;
    bx b{};
};
// x = (random value of the shape) with radius 0 (a third), 2^(top - delta) (delta 8 .. 300), 2^(top - 3 .. top + 2)
ballv make(const num &v, int kind) {
    ballv B;
    const fx X = to_fx(v, B.d);
    mag r = mag_zero();
    if (kind > 0 && sbn4::fp::len(X.ns)) {
        const int64_t top = detail::top_bits(X);
        const int64_t delta = kind == 1 ? 8 + int64_t(Rg() % 293) : int64_t(Rg() % 6) - 2;
        r = mag{(uint64_t(1) << 29) | (Rg() >> 35), top - delta};
    } else if (kind > 0) {
        r = mag{(uint64_t(1) << 29) | (Rg() >> 35), -int64_t(Rg() % 40)};
    }
    B.b = bx{X, r};
    return B;
}
// a random value: sign, magnitude 2^s with s in [lo, hi), 1 .. 3 limbs of random bits
num rand_val(double lo, double hi, bool pos) {
    const double s = lo + (hi - lo) * double(Rg() >> 11) * 0x1p-53;
    const int64_t bits = 64 + int64_t(Rg() % 129);
    big m;
    for (int64_t i = 0; i < (bits + 63) / 64; ++i) m.push_back(Rg());
    m.back() |= limb(1) << 63;
    trim(m);
    num v{!pos && (Rg() & 1), m, int64_t(bitlen(m)) - int64_t(std::floor(s))};
    if (v.F < 0) v = num{v.neg, shl(v.m, -v.F), 0};
    return v;
}

// the input ranges per function: log2 |x| in [lo, hi); positive only
struct range {
    double lo, hi;
    bool pos;
};
range range_of(fn f) {
    switch (f) {
    case fn::exp: case fn::expm1: case fn::sinh: case fn::cosh: return {-40, 9, false};
    case fn::log: return {-60, 200, true};
    case fn::log1p: return {-60, 100, true};
    case fn::sin: case fn::cos: case fn::tan: return {-40, 30, false};
    case fn::asin: case fn::acos: case fn::atanh: return {-60, -0.05, false};
    case fn::acosh: return {0.2, 100, true};
    default: return {-60, 100, false};
    }
}

// a prepared form's run (refactor R3) against the need and the call at p: the same need, status, midpoint limbs,
// exponent and radius, no write beyond the need
uint64_t prepared_cases = 0;
template <class Run>
void prepared_agrees(const char *nm, int64_t p, int64_t need, const bxr &r, const limb *z, int64_t need2, Run &&run2) {
    std::vector<limb> z2(size_t(need2) + 8, 0x5a5a5a5a5a5a5a5aull);
    bxr r2{};
    const bool ok = run2(r2, z2.data());
    const int64_t n = sbn4::fp::len(r.m.ns);
    CHECK_MSG(ok && need2 == need && r2.m.ns == r.m.ns && (!n || r2.m.e == r.m.e) && r2.r.m == r.r.m && r2.r.e == r.r.e &&
                  !std::memcmp(z2.data(), z, size_t(n) * 8),
              "%s: the prepared form differs (p %lld)", nm, (long long)p);
    for (size_t i = size_t(need2); i < z2.size(); ++i) CHECK(z2[i] == 0x5a5a5a5a5a5a5a5aull);
    ++prepared_cases;
}

void one_case(fn f, const ballv &B, int64_t p, bool check_precision) {
    const bx &x = B.b;
    const int64_t need = fn_need(f, x, p);
    std::vector<limb> z(size_t(need) + 8, 0x5a5a5a5a5a5a5a5aull);
    const std::vector<limb> d0 = B.d;
    bxr r{};
    if (!fn_call(f, reg.exec(), r, z.data(), x, p).ok()) {
        CHECK_MSG(false, "%s: status at p %lld", fn_name(f), (long long)p);
        return;
    }
    {
        const fn_prepared w = fn_prepare(f, x, p);
        prepared_agrees(fn_name(f), p, need, r, z.data(), w.need,
                        [&](bxr &r2, limb *z2) { return fn_call(reg.exec(), r2, z2, x, w).ok(); });
    }
    ++cases;
    CHECK(B.d == d0);
    for (size_t i = size_t(need); i < z.size(); ++i) CHECK_MSG(z[i] == 0x5a5a5a5a5a5a5a5aull, "%s: write beyond need", fn_name(f));
    const int64_t n = sbn4::fp::len(r.m.ns);
    CHECK(n <= need && (n == 0 || z[size_t(n - 1)] != 0));
    if (mag_is_inf(r.r)) {
        CHECK_MSG(!check_precision, "%s: +inf radius on an exact, well-conditioned input (p %lld)", fn_name(f), (long long)p);
        return;
    }
    const num M = of_fxr(r.m, z.data()), Rr = of_mag(r.r);
    // the reference's leps: 192 bits below the radius (at least 2^-(p + 300) below |M| scale)
    const int64_t lr = std::min<int64_t>(r.r.e - 192, (n ? detail::top_bits(fx{z.data(), r.m.e, r.m.ns}) : 0) - p - 300);
    const num M0 = of_fx(x.m);
    std::vector<num> xs{M0};
    if (x.r.m) {
        const num rr = of_mag(x.r);
        xs.push_back(addn(M0, rr));
        xs.push_back(addn(M0, negn(rr)));
        for (int i = 0; i < 2; ++i) {
            num t = muln(rr, of_int(int64_t(Rg() % 131073) - 65536));
            t.F += 16;
            xs.push_back(addn(M0, t));
        }
    }
    const num lo = addn(M, negn(Rr)), hi = addn(M, Rr);
    for (const num &xv : xs) {
        const int c = ballref::contains(ballref::f1(int(f)), xv, lo, hi, std::max<int64_t>(-lr, 64));
        if (c < 0) {   // x outside f's domain (a ball's end), or the reference within its error of an end
            ++skipped;
            continue;
        }
        ++points;
        CHECK_MSG(c == 1, "%s: not contained (p %lld, x.e %lld, n %lld, r.e %lld)", fn_name(f), (long long)p,
                  (long long)x.m.e, (long long)sbn4::fp::len(x.m.ns), (long long)x.r.e);
        // the control (every 8th point): the ball moved by 2R holds no f(x) the reference accepts
        if (!Rr.m.empty() && points % 8 == 0) {
            const num R2 = addn(Rr, Rr);
            const int s = ballref::contains(ballref::f1(int(f)), xv, addn(lo, R2), addn(hi, R2), std::max<int64_t>(-lr, 64));
            CHECK_MSG(s != 1, "%s: the reference accepts a ball moved by 2R (p %lld, x.e %lld)", fn_name(f), (long long)p, (long long)x.m.e);
            ++controls;
        }
    }
    if (check_precision && n) {   // R <= |M| 2^(1 - p)
        num Rp = Rr;
        Rp.m = shl(Rp.m, p - 1);
        CHECK_MSG(cmpabs(Rp, M) <= 0, "%s: radius above |M| 2^(1 - p) (p %lld, x.e %lld)", fn_name(f), (long long)p,
                  (long long)x.m.e);
    }
}

void special_cases() {
    const sbn4::exec e = reg.exec();
    std::vector<limb> z(4096);
    bxr r{};
    limb one = 1, three = 3, half = limb(1) << 63, big2[2] = {0, 1};
    const bx b1{fx{&one, 1, 1}, mag_zero()}, bhalf_w{fx{&half, 0, 1}, mag_pow2(-1)}, bm1{fx{&one, 1, 1 | sbn4::fp::sign_bit}, mag_zero()};
    const bx b0{fx{nullptr, 0, 0}, mag_zero()}, b0r{fx{nullptr, 0, 0}, mag_pow2(-10)};
    // domain edges: +inf
    CHECK(log(e, r, z.data(), b0r, 64).ok() && mag_is_inf(r.r));
    CHECK(log(e, r, z.data(), bm1, 64).ok() && mag_is_inf(r.r));
    const bx b1w{fx{&one, 1, 1}, mag_pow2(-10)};
    CHECK(asin(e, r, z.data(), b1w, 64).ok() && mag_is_inf(r.r));                // 1 +- 2^-10 reaches past the edge
    CHECK(asin(e, r, z.data(), b1, 64).ok() && mag_is_finite(r.r) && r.m.e == 1);   // asin 1 = pi / 2 (the closed end)
    CHECK(acosh(e, r, z.data(), b1w, 64).ok() && mag_is_inf(r.r));
    CHECK(atanh(e, r, z.data(), bhalf_w, 64).ok() && mag_is_inf(r.r));           // 1/2 +- 1/2 reaches 1
    CHECK(acosh(e, r, z.data(), b1, 64).ok() && mag_is_zero(r.r) && sbn4::fp::len(r.m.ns) == 0);   // acosh 1 = 0 exactly
    CHECK(log1p(e, r, z.data(), bm1, 64).ok() && mag_is_inf(r.r));
    // zero midpoints: exp(0 +- r) = 1 +- (e^r - 1), cos(0) = 1, acos(0) = pi / 2, sin(0 +- r) = 0 +- r
    CHECK(exp(e, r, z.data(), b0, 64).ok() && mag_is_zero(r.r) && r.m.e == 1 && sbn4::fp::len(r.m.ns) == 1 && z[0] == 1);
    CHECK(sin(e, r, z.data(), b0r, 64).ok() && sbn4::fp::len(r.m.ns) == 0 && mag_cmp(r.r, mag_pow2(-10)) == 0);
    CHECK(acos(e, r, z.data(), b0, 64).ok() && r.m.e == 1 && z[sbn4::fp::len(r.m.ns) - 1] == 1 && mag_is_finite(r.r));
    CHECK(exp(e, r, z.data(), b0r, 64).ok() && z[0] == 1 && mag_cmp(r.r, mag_pow2(-10)) >= 0 && mag_cmp(r.r, mag_pow2(-9)) < 0);
    CHECK(log(e, r, z.data(), b0, 64).ok() && mag_is_inf(r.r));
    // exact: log(1) = 0 exactly up to the rounding term, exp(3) contains e^3
    CHECK(log(e, r, z.data(), b1, 200).ok() && sbn4::fp::len(r.m.ns) == 0 && mag_is_zero(r.r));
    // huge arguments: sin, cos within [0 +- 1]; exp beyond the format: +inf; tan: +inf
    const bx huge{fx{big2, 600, 2}, mag_zero()};
    CHECK(sin(e, r, z.data(), huge, 64).ok() && sbn4::fp::len(r.m.ns) == 0 && mag_cmp(r.r, mag_pow2(0)) == 0);
    CHECK(cos(e, r, z.data(), huge, 64).ok() && mag_cmp(r.r, mag_pow2(0)) == 0);
    CHECK(tan(e, r, z.data(), huge, 64).ok() && mag_is_inf(r.r));
    const bx ehuge{fx{&three, 3, 1}, mag_zero()};   // 3 B^2 = 3 2^128
    CHECK(exp(e, r, z.data(), ehuge, 64).ok() && mag_is_inf(r.r) && fn_need(fn::exp, ehuge, 64) == 0);
    {   // one limb, t ~ 2^62.4: exp's top ~ 1.4e17 limbs, beyond the format (not the sentinel): +inf, not [0 +- 2^9e18]
        limb t = 6279636307065334441ull;
        for (int64_t p : {2, 64}) {
            const bx w{fx{&t, 1, 1}, mag_pow2(2)};
            CHECK_MSG(fn_need(fn::exp, w, p) == 0 && exp(e, r, z.data(), w, p).ok() && mag_is_inf(r.r), "exp(t +- 4) at %lld",
                      (long long)p);
            CHECK(fn_need(fn::sinh, w, p) == 0 && sinh(e, r, z.data(), w, p).ok() && mag_is_inf(r.r));
        }
    }
    for (int64_t re : {64, 200, 4000}) {   // a wide radius: the leps from it beyond the fp range (exp's top 2^60 B)
        const bx w{ehuge.m, mag_pow2(re)};
        CHECK_MSG(fn_need(fn::exp, w, 64) == 0 && exp(e, r, z.data(), w, 64).ok() && mag_is_inf(r.r), "exp(3 B^2 +- 2^%lld)",
                  (long long)re);
        CHECK(fn_need(fn::cosh, w, 64) == 0 && cosh(e, r, z.data(), w, 64).ok() && mag_is_inf(r.r));
    }
    // the fp functions' k above 2^20 limbs (elem.cpp's beyond_size asks kmax only above it)
    CHECK(sbn4::plan::fp_exp_kmax(false) > (int64_t(1) << 20) && sbn4::plan::fp_exp_kmax(true) > (int64_t(1) << 20) &&
          sbn4::plan::fp_log_kmax() > (int64_t(1) << 20) && sbn4::plan::fp_trig_kmax() > (int64_t(1) << 20) &&
          sbn4::plan::fp_hyp_kmax() > (int64_t(1) << 20));
    // a precision past the fp function's k: nothing needed, +inf (sin, cos: [0 +- 1]); cbrt has no k of its own
    {
        const bx bh{fx{&half, 0, 1}, mag_zero()};
        const int64_t pk = int64_t(1) << 40;
        CHECK(fn_need(fn::exp, bh, pk) == 0 && exp(e, r, z.data(), bh, pk).ok() && mag_is_inf(r.r));
        CHECK(fn_need(fn::sin, bh, pk) == 0 && sin(e, r, z.data(), bh, pk).ok() && sbn4::fp::len(r.m.ns) == 0 &&
              mag_cmp(r.r, mag_pow2(0)) == 0);
        CHECK(fn_need(fn::atanh, bh, pk) == 0 && atanh(e, r, z.data(), bh, pk).ok() && mag_is_inf(r.r));
        CHECK(fn_need(fn::cbrt, bh, pk) > sbn4::plan::fp_exp_kmax(false));
        // just past a function's own k (below 2^30 limbs: the size check is not a fixed cap)
        const int64_t pt = 64 * (sbn4::plan::fp_trig_kmax() + 64), ph = 64 * (sbn4::plan::fp_hyp_kmax() + 64);
        CHECK(fn_need(fn::sin, bh, pt) == 0 && sin(e, r, z.data(), bh, pt).ok() && sbn4::fp::len(r.m.ns) == 0 &&
              mag_cmp(r.r, mag_pow2(0)) == 0);
        CHECK(fn_need(fn::atan, bh, pt) == 0 && fn_need(fn::atanh, bh, ph) == 0 && atanh(e, r, z.data(), bh, ph).ok() &&
              mag_is_inf(r.r));
        // exp of -t, t ~ 2^59 with radius 4 at 53 bits (the C++ layer's case, 2026-11-06): a finite ball
        limb tn = 0x0a0e9fbb79895cabull;
        const bx bneg{fx{&tn, 1, 1 | sbn4::fp::sign_bit}, mag_pow2(2)};
        std::vector<limb> zn(size_t(fn_need(fn::exp, bneg, 53)) + 1);
        CHECK(exp(e, r, zn.data(), bneg, 53).ok() && mag_is_finite(r.r) && !mag_is_zero(r.r) && sbn4::fp::len(r.m.ns));
    }
    // tan across a pole: pi / 2 +- 0.1 -> +inf
    limb pih = 0x921fb54442d18469ull;   // ~ pi / 2 as 1.57... in [1, 2): units limb 1, fraction
    limb pid[2] = {pih, 1};
    const bx pole{fx{pid, 1, 2}, mag_pow2(-3)};
    CHECK(tan(e, r, z.data(), pole, 64).ok() && mag_is_inf(r.r));
    // near zeros the double estimate misses (pi to 128 bits: sin ~ 2^-129, the estimate ~ 2^-51): the second run gives p
    // bits; likewise cos at pi / 2 to 128 bits
    {
        limb pi3[3] = {0x13198A2E03707344ull, 0x243F6A8885A308D3ull, 3}, hp[3] = {0x898CC51701B839A2ull, 0x921FB54442D18469ull, 1};
        const bx bpi{fx{pi3, 1, 3}, mag_zero()}, bhp{fx{hp, 1, 3}, mag_zero()};
        for (int64_t p : {30, 64, 100}) {
            for (int c = 0; c < 2; ++c) {
                CHECK(fn_call(c ? fn::cos : fn::sin, e, r, z.data(), c ? bhp : bpi, p).ok());
                const int64_t n = sbn4::fp::len(r.m.ns);
                CHECK_MSG(n > 0 && r.r.e + p - 1 <= detail::top_bits(fx{z.data(), r.m.e, r.m.ns}) - 1,
                          "%s near its zero: p %lld bits not reached", c ? "cos" : "sin", (long long)p);
            }
        }
    }
    // a radius 2^-1 around 3: exp radius about e^3 (e^0.5 - 1): finite, above 13
    const bx b3w{fx{&three, 1, 1}, mag_pow2(-1)};
    CHECK(exp(e, r, z.data(), b3w, 64).ok() && mag_cmp(r.r, mag_up(13, mag_bits)) > 0 && mag_is_finite(r.r));
}

// ---- atan2, pow, root, constants, comparisons ----
std::vector<num> points_of(const bx &b) {
    const num M0 = of_fx(b.m);
    std::vector<num> v{M0};
    if (b.r.m) {
        const num rr = of_mag(b.r);
        v.push_back(addn(M0, rr));
        v.push_back(addn(M0, negn(rr)));
        num t = muln(rr, of_int(int64_t(Rg() % 131073) - 65536));
        t.F += 16;
        v.push_back(addn(M0, t));
    }
    return v;
}
int64_t ref_leps(const bxr &r, const limb *z, int64_t p) {
    const int64_t n = sbn4::fp::len(r.m.ns);
    return std::min<int64_t>(r.r.e - 192, (n ? detail::top_bits(fx{z, r.m.e, r.m.ns}) : 0) - p - 300);
}
enum class two { atan2, pow, root };
void two_case(two w, const ballv &A, const ballv &B, uint64_t n, int64_t p) {
    const bx &a = A.b, &b = B.b;
    const int64_t need = w == two::atan2 ? atan2_need(a, b, p) : w == two::pow ? pow_need(a, b, p) : root_need(a, n, p);
    std::vector<limb> z(size_t(need) + 8, 0x5a5a5a5a5a5a5a5aull);
    bxr r{};
    const sbn4::exec e = reg.exec();
    const sbn4::status st = w == two::atan2 ? atan2(e, r, z.data(), a, b, p)
                            : w == two::pow ? pow(e, r, z.data(), a, b, p)
                                            : root(e, r, z.data(), a, n, p);
    const char *nm = w == two::atan2 ? "atan2" : w == two::pow ? "pow" : "root";
    if (!st.ok()) {
        CHECK_MSG(false, "%s: status at p %lld", nm, (long long)p);
        return;
    }
    {
        const fn_prepared q = w == two::atan2 ? atan2_prepare(a, b, p) : w == two::pow ? pow_prepare(a, b, p) : root_prepare(a, n, p);
        prepared_agrees(nm, p, need, r, z.data(), q.need, [&](bxr &r2, limb *z2) {
            return (w == two::atan2 ? atan2(e, r2, z2, a, b, q) : w == two::pow ? pow(e, r2, z2, a, b, q) : root(e, r2, z2, a, n, q)).ok();
        });
    }
    ++cases;
    for (size_t i = size_t(need); i < z.size(); ++i) CHECK_MSG(z[i] == 0x5a5a5a5a5a5a5a5aull, "%s: write beyond need", nm);
    if (mag_is_inf(r.r)) return;
    const num M = of_fxr(r.m, z.data()), Rr = of_mag(r.r);
    const int64_t lr = ref_leps(r, z.data(), p);
    const std::vector<num> xs = points_of(a), ys = w == two::root ? std::vector<num>{num{}} : points_of(b);
    const num lo = addn(M, negn(Rr)), hi = addn(M, Rr);
    const int64_t bits = std::max<int64_t>(-lr, 64);
    for (const num &xa : xs)
        for (const num &xb : ys) {
            const int c = w == two::atan2 ? ballref::atan2_contains(xa, xb, lo, hi, bits)
                          : w == two::pow ? ballref::pow_contains(xa, xb, lo, hi, bits)
                                          : ballref::root_contains(xa, n, lo, hi);
            if (c < 0) {   // outside the domain (atan2 at the origin, pow of x < 0 at a non-integer y, an even root of x < 0)
                ++skipped;
                continue;
            }
            ++points;
            CHECK_MSG(c == 1, "%s: not contained (p %lld, a.e %lld na %lld ra.e %lld, b.e %lld nb %lld rb.e %lld neg %d%d, n %llu; R.e %lld)",
                      nm, (long long)p, (long long)a.m.e, (long long)sbn4::fp::len(a.m.ns), (long long)a.r.e, (long long)b.m.e,
                      (long long)sbn4::fp::len(b.m.ns), (long long)b.r.e, int(a.m.ns >> 63), int(b.m.ns >> 63),
                      (unsigned long long)n, (long long)r.r.e);
        }
}
// the ball constants' MPFR digits as N / 10^D (N: the integer and D fraction digits)
struct prefix_ref {
    num N, scale;
};
const prefix_ref &prefix_of(int c) {
    static prefix_ref refs[6];
    static bool made = false;
    if (!made) {
        CHECK(sizeof constant_refs::prefixes / sizeof constant_refs::prefixes[0] == 6);
        for (int i = 0; i < 6; ++i) {
            const std::string digits = std::string(constant_refs::prefixes[i].integer) + constant_refs::prefixes[i].fraction;
            big N, S{1};
            for (size_t j = 0; j < digits.size(); j += 19) {
                const std::string chunk = digits.substr(j, 19);
                limb t = 1;
                for (size_t q = 0; q < chunk.size(); ++q) t *= 10;
                const limb v = limb(std::stoull(chunk));
                N = N.empty() ? (v ? big{v} : big{}) : addb(mulb(N, big{t}), v ? big{v} : big{});
                trim(N);
            }
            for (size_t j = 0; j < std::strlen(constant_refs::prefixes[i].fraction); j += 19) {
                limb t = 1;
                for (size_t q = j; q < std::min(j + 19, std::strlen(constant_refs::prefixes[i].fraction)); ++q) t *= 10;
                S = mulb(S, big{t});
            }
            refs[i] = {num{false, N, 0}, num{false, S, 0}};
        }
        made = true;
    }
    return refs[c];
}
int cmpn_(const num &x, const num &y) { return ballref::cmpn(x, y); }
num rand_int(uint64_t lim) {   // a random integer in (-lim, lim)
    const int64_t v = int64_t(Rg() % (2 * lim - 1)) - int64_t(lim - 1);
    return of_int(v);
}
// expm1, sinh, tanh of exact balls whose fp call runs an expm1 plan of k 384 .. 512 outside the S kernel's tier
// (plan/fexp.cpp: the planned path there; docs/proofs/fp-exp.md 14; before 2026-11-11 (R1b) that plan ran the S kernel
// for every argument: SIGSEGV): p = 64 * 450 bits, the midpoint below B^-E, top limb in [2^62, 2^63), E 64 .. 140 (exp on
// expm1's grid then 1 + E + k > 512 limbs, below the tiny threshold E ~ k / 3)
uint64_t gap_cases = 0;
void gap_cases_run() {
    for (fn f : {fn::expm1, fn::sinh, fn::tanh})
        for (int64_t E : {64, 100, 140}) {
            big m(3);
            for (auto &w : m) w = Rg();
            m.back() = (Rg() >> 2) | limb(1) << 62;
            one_case(f, make(num{Rg() & 1 ? true : false, m, 64 * (3 + E)}, 0), 64 * 450, false);
            ++gap_cases;
        }
}

void more_cases() {
    const sbn4::exec e = reg.exec();
    for (int64_t p : {2, 53, 64, 200, 1000}) {
        for (int i = 0; i < 30; ++i) {
            for (int kind = 0; kind < 3; ++kind) {
                // atan2 over all four quadrants and the axes
                const num y = Rg() % 8 ? rand_val(-30, 30, false) : num{}, x = Rg() % 8 ? rand_val(-30, 30, false) : num{};
                two_case(two::atan2, make(y, kind), make(x, int(Rg() % 3)), 0, p);
                // pow: x > 0 any y; x < 0 integer y; x around 0 a word y
                const num xp = rand_val(-10, 10, true), yv = rand_val(-8, 5, false);
                two_case(two::pow, make(xp, kind), make(yv, int(Rg() % 3)), 0, p);
                const num xn = rand_val(-4, 4, false), yi = rand_int(40);
                two_case(two::pow, make(xn, kind), make(yi, 0), 0, p);
                two_case(two::pow, make(rand_val(-4, 0, false), 2), make(of_int(int64_t(1 + Rg() % 9)), 0), 0, p);
                // root: n of either parity, x of either sign
                const uint64_t ns[] = {1, 2, 3, 4, 5, 7, 10, 64, 1001};
                two_case(two::root, make(rand_val(-30, 30, false), kind), make(num{}, 0), ns[Rg() % 9], p);
            }
        }
        // constants: within a reference 256 bits finer
        for (int c = 0; c < 6; ++c) {
            const constant k = constant(c);
            const int64_t need = constant_need(k, p);
            std::vector<limb> z(size_t(need) + 8);
            bxr r{};
            CHECK(constant_value(e, r, z.data(), k, p).ok());
            {   // the prepared form: within the region's room (as constant_value) and with no limit (the C++ layer's heap)
                for (const uint64_t room : {e.stack.room(1), uint64_t(0)}) {
                    sbn4::series::constant_plan q;
                    CHECK(constant_prepare(k, p, sbn4::series::series_limits{room, 1}, q).ok());
                    prepared_agrees(constant_name(k), p, need, r, z.data(), q.limbs, [&](bxr &r2, limb *z2) {
                        r2 = constant_value(e, z2, q);
                        return true;
                    });
                }
            }
            ++cases;
            const num M = of_fxr(r.m, z.data()), Rr = of_mag(r.r);
            // MPFR's N / 10^D <= the constant < (N + 1) / 10^D inside [M - R, M + R]
            const prefix_ref &P = prefix_of(c);
            CHECK_MSG(mag_is_finite(r.r) && cmpn_(muln(addn(M, negn(Rr)), P.scale), P.N) <= 0 &&
                          cmpn_(addn(P.N, of_int(1)), muln(addn(M, Rr), P.scale)) <= 0,
                      "%s: not contained at p %lld", constant_name(k), (long long)p);
            num Rp = Rr;
            Rp.m = shl(Rp.m, p - 1);
            CHECK_MSG(cmpabs(Rp, M) <= 0, "%s: radius above |M| 2^(1 - p) at p %lld", constant_name(k), (long long)p);
        }
    }
    // atan2 specials: the origin, the cut, exact points on the cut (pi)
    {
        std::vector<limb> z(64);
        bxr r{};
        limb one = 1;
        const bx m1{fx{&one, 1, 1 | sbn4::fp::sign_bit}, mag_zero()}, zw{fx{nullptr, 0, 0}, mag_pow2(-20)}, z0{fx{nullptr, 0, 0}, mag_zero()};
        CHECK(atan2(e, r, z.data(), zw, m1, 64).ok() && mag_is_inf(r.r));                          // crosses the cut
        CHECK(atan2(e, r, z.data(), z0, m1, 64).ok() && mag_is_finite(r.r) && r.m.e == 1 &&
          z[sbn4::fp::len(r.m.ns) - 1] == 3);   // pi
        CHECK(atan2(e, r, z.data(), z0, z0, 64).ok() && mag_is_inf(r.r));
        CHECK(pow(e, r, z.data(), m1, bx{fx{&one, 0, 1}, mag_zero()}, 64).ok() && mag_is_inf(r.r));  // (-1)^(2^-64)
        CHECK(root(e, r, z.data(), m1, 2, 64).ok() && mag_is_inf(r.r));
        CHECK(root(e, r, z.data(), m1, 3, 64).ok() && mag_is_finite(r.r));
        CHECK(root(e, r, z.data(), zw, 3, 64).ok() && sbn4::fp::len(r.m.ns) == 0 && mag_cmp(r.r, mag_root(mag_pow2(-20), 3)) == 0);
        CHECK(pow(e, r, z.data(), zw, bx{fx{&one, 1, 1}, mag_zero()}, 64).ok() && mag_cmp(r.r, mag_pow2(-20)) == 0);
        CHECK(pow(e, r, z.data(), m1, z0, 64).ok() && mag_is_zero(r.r) && z[0] == 1);              // x^0 = 1
    }
    // comparisons against the exact intervals
    for (int i = 0; i < 4000; ++i) {
        const num va = rand_val(-10, 10, false), vb = i % 3 ? addn(va, rand_val(-80, 2, false)) : rand_val(-10, 10, false);
        const ballv A = make(va, int(Rg() % 3)), B = make(vb, int(Rg() % 3));
        std::vector<limb> s(size_t(cmp_need(A.b, B.b)) + 1);
        const tri t = cmp(s.data(), A.b, B.b);
        const num ra = of_mag(A.b.r), rb = of_mag(B.b.r), ma = of_fx(A.b.m), mb = of_fx(B.b.m);
        const num gap_ab = addn(addn(mb, negn(rb)), negn(addn(ma, ra)));   // min b - max a
        const num gap_ba = addn(addn(ma, negn(ra)), negn(addn(mb, rb)));   // min a - max b
        ++cases;
        if (t == tri::lt) CHECK(!gap_ab.neg && !gap_ab.m.empty());
        else if (t == tri::gt) CHECK(!gap_ba.neg && !gap_ba.m.empty());
        else if (t == tri::eq) CHECK(!A.b.r.m && !B.b.r.m && cmpabs(addn(ma, negn(mb)), num{}) == 0);
        else {   // unknown: the intervals meet, or the gap is within 2^-28 of the radii
            const num slack{false, addn(ra, rb).m, addn(ra, rb).F + 28};
            CHECK((gap_ab.neg || cmpabs(gap_ab, slack) <= 0) && (gap_ba.neg || cmpabs(gap_ba, slack) <= 0));
        }
    }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    special_cases();
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    for (int fi = 0; fi < fn_count; ++fi) {
        const fn f = fn(fi);
        const range rg = range_of(f);
        for (int64_t p : {2, 30, 53, 64, 100, 200, 400, 1000, 13000}) {
            if (p > 1000 && (gate::asan || gate::tsan)) continue;   // (the planned paths: native and checked)
            const int reps = p > 1000 ? 1 : (slow ? 3 : 12);
            for (int i = 0; i < reps; ++i) {
                const num v = rand_val(rg.lo, rg.hi, rg.pos);
                for (int kind = 0; kind < 3; ++kind) {
                    const ballv B = make(v, kind);
                    // precision on exact inputs away from the functions' zeros and edges
                    bool well = kind == 0;
                    if (f == fn::log && std::fabs(rg.lo) > 0) {
                        const double lx = double(bitlen(v.m)) - double(v.F);
                        well = well && (lx > 1.5 || lx < -0.5);
                    }
                    if (f == fn::sin || f == fn::cos || f == fn::tan) well = false;   // (zeros at k pi / 2)
                    if (f == fn::acosh || f == fn::log1p || f == fn::expm1) well = false;
                    one_case(f, B, p, well);
                    if (kind == 0) {   // the zero midpoint with this radius scale
                        ballv Z = make(num{}, 1);
                        if (f != fn::log && f != fn::acosh) one_case(f, Z, p, false);
                    }
                }
            }
        }
    }
    more_cases();
    if (!gate::asan && !gate::tsan) gap_cases_run();   // (the planned fp paths: native and checked, as p 13000)
    std::printf("ball_elem_gate: %llu cases (%llu through expm1's planned path at k 384 .. 512; %llu also by the prepared "
                "forms), %llu points against the independent references (%llu outside the domain), %llu moved-ball controls "
                "rejected, %.2f s\n",
                (unsigned long long)cases, (unsigned long long)gap_cases, (unsigned long long)prepared_cases,
                (unsigned long long)points, (unsigned long long)skipped, (unsigned long long)controls, gate::seconds() - t0);
    CHECK(prepared_cases > 1000);
    CHECK(controls > (gate::asan || gate::tsan || SBN4_CHECKED ? 200u : 1000u));
    return gate::finish("ball_elem_gate");
}
