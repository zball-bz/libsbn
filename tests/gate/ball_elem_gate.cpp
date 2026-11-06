// SPDX-License-Identifier: LGPL-3.0-or-later
// Elementary functions of real balls (ball/elem.hpp), decided on exact integers: for x at the ball's ends, midpoint and
// random points between, f(x) by the fp function at a leps 192 bits below the result's (its own bound 2^lr, the fp gates'
// subject) satisfies |f(x) - M| + 2^lr <= R. Also: exact well-conditioned inputs give a radius of at most |M| 2^(1 - p);
// no write beyond the need, the input unchanged; zero midpoints (f(0) and the bounds at 0); the domain edges (+inf); huge
// arguments (sin, cos: [0 +- 1]; exp: +inf). Precisions 2 .. 1000 bits (and 13000: the planned fp paths, fewer cases).
#include "ball/elem.hpp"
#include "region/region.hpp"
#include "support/ball_num.hpp"
#include "support/gate.hpp"
#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace sbn4::ball;
using namespace ballnum;
gate::rng Rg(0xe1e0'0001);
sbn4::region reg;
uint64_t cases = 0, points = 0, skipped = 0;

sbn4::status fp_f(fn f, const sbn4::exec &e, sbn4::fp::fxr &out, limb *z, const fx &x, int64_t leps) {
    namespace F = sbn4::fp;
    switch (f) {
    case fn::exp: return F::exp(e, out, z, x, leps);
    case fn::expm1: return F::expm1(e, out, z, x, leps);
    case fn::log: return F::log(e, out, z, x, leps);
    case fn::log1p: return F::log1p(e, out, z, x, leps);
    case fn::sin: return F::sin(e, out, z, x, leps);
    case fn::cos: return F::cos(e, out, z, x, leps);
    case fn::tan: return F::tan(e, out, z, x, leps);
    case fn::atan: return F::atan(e, out, z, x, leps);
    case fn::asin: return F::asin(e, out, z, x, leps);
    case fn::acos: return F::acos(e, out, z, x, leps);
    case fn::sinh: return F::sinh(e, out, z, x, leps);
    case fn::cosh: return F::cosh(e, out, z, x, leps);
    case fn::tanh: return F::tanh(e, out, z, x, leps);
    case fn::asinh: return F::asinh(e, out, z, x, leps);
    case fn::acosh: return F::acosh(e, out, z, x, leps);
    case fn::atanh: return F::atanh(e, out, z, x, leps);
    default: return F::cbrt(e, out, z, x, leps);
    }
}
// f(0) exactly where it is 0 or 1 (the reference for zero points)
bool exact_at_zero(fn f, num &v) {
    if (f == fn::exp || f == fn::cos || f == fn::cosh) return v = of_int(1), true;
    if (f == fn::acos || f == fn::log || f == fn::acosh) return false;
    return v = num{}, true;
}

// f(x) within 2^lr (num, lr); false: x outside f's domain or the reference failed
bool reference(fn f, const num &x, int64_t lr, num &v) {
    std::vector<limb> dx;
    const fx X = to_fx(x, dx);
    if (!sbn4::fp::len(X.ns)) return exact_at_zero(f, v);
    // the need at lr: the fp tops are at most a few limbs above
    std::vector<limb> z(size_t(std::max<int64_t>(0, (64 * (X.e > 0 ? X.e : 0) + 4096 - lr) / 64 + 16)));
    sbn4::fp::fxr r{};
    if (!fp_f(f, reg.exec(), r, z.data(), X, lr).ok()) return false;
    v = of_fxr(r, z.data());
    return true;
}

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
    for (const num &xv : xs) {
        num v;
        if (!reference(f, xv, lr, v)) {
            ++skipped;
            continue;
        }
        ++points;
        // |v - M| + 2^lr <= R
        num dlt = addn(v, negn(M));
        dlt.neg = false;
        const num lhs = addn(dlt, lr >= 0 ? num{false, pow2(lr), 0} : num{false, big{1}, -lr});
        CHECK_MSG(cmpabs(lhs, Rr) <= 0, "%s: not contained (p %lld, x.e %lld, n %lld, r.e %lld)", fn_name(f), (long long)p,
                  (long long)x.m.e, (long long)sbn4::fp::len(x.m.ns), (long long)x.r.e);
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
// |v - M| + 2^lr <= R
bool inside(const num &v, int64_t lr, const num &M, const num &Rr, bool exact = false) {
    num dlt = addn(v, negn(M));
    dlt.neg = false;
    if (exact) return cmpabs(dlt, Rr) <= 0;
    return cmpabs(addn(dlt, lr >= 0 ? num{false, pow2(lr), 0} : num{false, big{1}, -lr}), Rr) <= 0;
}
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
    ++cases;
    for (size_t i = size_t(need); i < z.size(); ++i) CHECK_MSG(z[i] == 0x5a5a5a5a5a5a5a5aull, "%s: write beyond need", nm);
    if (mag_is_inf(r.r)) return;
    const num M = of_fxr(r.m, z.data()), Rr = of_mag(r.r);
    const int64_t lr = ref_leps(r, z.data(), p);
    const std::vector<num> xs = points_of(a), ys = w == two::root ? std::vector<num>{num{}} : points_of(b);
    for (const num &xa : xs)
        for (const num &xb : ys) {
            std::vector<limb> d1, d2;
            const fx X = to_fx(xa, d1), Y = to_fx(xb, d2);
            num v;
            std::vector<limb> zz(size_t(std::max<int64_t>(64, (64 * 64 - lr) / 64 + 64)));
            sbn4::fp::fxr o{};
            bool ok = true, exact = false;
            if (w == two::atan2) {
                if (!sbn4::fp::len(X.ns) && !sbn4::fp::len(Y.ns)) ok = false;
                else if (!sbn4::fp::len(X.ns) && !(Y.ns >> 63)) o = sbn4::fp::fxr{0, 0}, exact = true;   // atan2(0, x > 0)
                else ok = sbn4::fp::atan2(e, o, zz.data(), X, Y, lr).ok();
            } else if (w == two::pow) {
                if (!sbn4::fp::len(Y.ns)) o = sbn4::fp::fxr{1, 1}, zz[0] = 1, exact = true;
                else if (!sbn4::fp::len(X.ns)) o = sbn4::fp::fxr{0, 0}, exact = true;
                else ok = sbn4::fp::pow(e, o, zz.data(), X, Y, lr).ok();
            } else {
                if (!sbn4::fp::len(X.ns)) o = sbn4::fp::fxr{0, 0}, exact = true;
                else ok = sbn4::fp::root(e, o, zz.data(), X, n, lr).ok();
            }
            if (!ok) {
                ++skipped;
                continue;
            }
            ++points;
            v = of_fxr(o, zz.data());
            if (!inside(v, lr, M, Rr, exact)) {
                num dl = addn(v, negn(M));
                CHECK_MSG(false, "%s: not contained (p %lld, a.e %lld na %lld ra.e %lld, b.e %lld nb %lld rb.e %lld neg %d%d, n %llu; R.e %lld lr %lld |v-M| 2^%lld M top %lld v top %lld)", nm, (long long)p,
                      (long long)a.m.e, (long long)sbn4::fp::len(a.m.ns), (long long)a.r.e, (long long)b.m.e, (long long)sbn4::fp::len(b.m.ns), (long long)b.r.e,
                      int(a.m.ns >> 63), int(b.m.ns >> 63), (unsigned long long)n, (long long)r.r.e, (long long)lr,
                      (long long)(bitlen(dl.m) - dl.F), (long long)(bitlen(M.m) - M.F), (long long)(bitlen(v.m) - v.F));
            }
        }
}
num rand_int(uint64_t lim) {   // a random integer in (-lim, lim)
    const int64_t v = int64_t(Rg() % (2 * lim - 1)) - int64_t(lim - 1);
    return of_int(v);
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
            std::vector<limb> z(size_t(constant_need(k, p)) + 8), zr(size_t(constant_need(k, p + 256)) + 8);
            bxr r{}, rr{};
            CHECK(constant_value(e, r, z.data(), k, p).ok() && constant_value(e, rr, zr.data(), k, p + 256).ok());
            ++cases;
            const num M = of_fxr(r.m, z.data()), Rr = of_mag(r.r), V = of_fxr(rr.m, zr.data());
            CHECK_MSG(mag_is_finite(r.r) && inside(V, rr.r.e, M, Rr), "%s: not contained at p %lld", constant_name(k), (long long)p);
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
    std::printf("ball_elem_gate: %llu cases, %llu points (%llu outside the domain), %.2f s\n", (unsigned long long)cases,
                (unsigned long long)points, (unsigned long long)skipped, gate::seconds() - t0);
    return gate::finish("ball_elem_gate");
}
