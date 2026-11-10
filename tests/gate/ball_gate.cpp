// SPDX-License-Identifier: LGPL-3.0-or-later
// Real balls (ball/ball.hpp) and their radius type (ball/mag.hpp), decided on exact integers (values m 2^-F):
//   mag: every operation an upper bound (lower for the _lower / down ones) of the exact value, and within 2^-26 of it
//     (expm1 against long double's); the bounds of an fp value's magnitude;
//   ball add, sub, mul, sqr, div, inv, sqrt: the result contains f(x) for x at the input balls' ends, midpoints and random
//     points between (div, inv, sqrt by the equivalent integer inequalities: |x - M y| <= R |y|, (M - R)^2 <= x <= (M +
//     R)^2); exact inputs: radius at most |midpoint| 2^-p, and 0 where the fp exactness test holds; no write beyond the
//     need, the inputs unchanged; the never-fail cases (a divisor ball containing 0, sqrt reaching below 0, +inf radii,
//     exponents beyond the range) give +inf or a covering radius. Precisions 2 .. 13440 bits (above 200 limbs: the
//     planned fp paths). Each case of the public operations also by its prepared form (X_prepare, X with it; refactor R3):
//     the same need and bits.
#include "ball/ball.hpp"
#include "region/region.hpp"
#include "support/ball_num.hpp"
#include "support/exp_ref.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace sbn4::ball;
using namespace expref;
using namespace ballnum;
gate::rng Rg(0xba11'0001);
sbn4::region reg;
uint64_t cases = 0, points = 0;

// ---- mag ----
mag rand_mag(int64_t elo, int64_t ehi) {
    const uint64_t m = (uint64_t(1) << 29) | (Rg() >> 35);
    return mag{m, elo + int64_t(Rg() % uint64_t(ehi - elo + 1))};
}
// a <= b (1 + 2^-s)
bool within(const num &a, const num &b, int s) { return cmpabs(a, addn(b, num{false, b.m, b.F + s})) <= 0; }
void mag_cases() {
    for (int i = 0; i < 20000; ++i) {
        const mag a = rand_mag(-200, 200), b = i % 4 ? rand_mag(a.e - 70, a.e + 70) : rand_mag(-200, 200);
        const num A = of_mag(a), B = of_mag(b);
        const mag s = mag_add(a, b), p = mag_mul(a, b), q = mag_div(a, b), ql = mag_div_lower(a, b);
        const num S = of_mag(s), P = of_mag(p), Q = of_mag(q), QL = of_mag(ql), sum = addn(A, B), prod = muln(A, B);
        CHECK(cmpabs(sum, S) <= 0 && within(S, sum, 27));
        CHECK(cmpabs(prod, P) <= 0 && within(P, prod, 27));
        CHECK(cmpabs(A, muln(Q, B)) <= 0 && within(muln(Q, B), A, 26));   // q b >= a, q b <= a (1 + 2^-26)
        CHECK(cmpabs(muln(QL, B), A) <= 0 && within(A, muln(QL, B), 26));
        const mag d = mag_sub_lower(a, b);
        if (cmpabs(A, B) <= 0) CHECK(mag_is_zero(d));
        else {
            const num D = addn(A, negn(B));
            CHECK(cmpabs(of_mag(d), D) <= 0);
            if (cmpabs(B, num{false, A.m, A.F + 1}) < 0) CHECK(within(D, of_mag(d), 26));   // (b < a / 2)
        }
        const mag r = mag_sqrt(a), rl = mag_sqrt(a, false), rs = mag_rsqrt(a);
        CHECK(cmpabs(A, muln(of_mag(r), of_mag(r))) <= 0 && within(muln(of_mag(r), of_mag(r)), A, 26));
        CHECK(cmpabs(muln(of_mag(rl), of_mag(rl)), A) <= 0 && within(A, muln(of_mag(rl), of_mag(rl)), 26));
        CHECK(cmpabs(of_int(1), muln(muln(of_mag(rs), of_mag(rs)), A)) <= 0);   // rs^2 a >= 1
        CHECK(mag_cmp(a, b) == cmpabs(A, B) && mag_cmp(mag_max(a, b), a) >= 0 && mag_cmp(mag_max(a, b), b) >= 0);
        const int64_t k = int64_t(Rg() % 200) - 100;
        CHECK(mag_cmp(mag_mul_2exp(a, k), mag_mul(a, mag_pow2(k))) == 0);
    }
    // specials: zero, +inf, the range ends
    const mag z = mag_zero(), inf = mag_inf(), one = mag_pow2(0), big2 = mag{(uint64_t(1) << 30) - 1, mag_emax};
    CHECK(mag_is_zero(mag_add(z, z)) && mag_is_inf(mag_add(inf, one)) && mag_is_inf(mag_add(one, inf)));
    CHECK(mag_is_zero(mag_mul(z, inf)) && mag_is_inf(mag_mul(inf, one)) && mag_is_zero(mag_mul(one, z)));
    CHECK(mag_is_inf(mag_div(one, z)) && mag_is_zero(mag_div(one, inf)) && mag_is_zero(mag_div(z, z)));
    CHECK(mag_is_inf(mag_mul(big2, big2)) && mag_is_inf(mag_add(big2, big2)));
    CHECK(mag_is_zero(mag_sub_lower(one, inf)) && mag_is_inf(mag_sub_lower(inf, one)) && mag_cmp(mag_sub_lower(one, z), one) == 0);
    const mag small = mag{uint64_t(1) << 29, mag_emin};
    CHECK(mag_cmp(mag_mul(small, small), small) == 0);   // (the least positive value: still an upper bound)
    CHECK(mag_is_inf(mag_div(big2, small)) && mag_is_zero(mag_div_lower(small, big2)));
    CHECK(mag_cmp(mag_up(1, 30), one) == 0 && mag_cmp(mag_up(3, 31, true), mag_pow2(3)) == 0);
    // expm1 / exp against long double (64-bit mantissa, a few ulps): upper bounds with room, and within 2^-26
    for (int i = 0; i < 4000; ++i) {
        const mag a = rand_mag(-70, 9);
        const long double x = std::ldexp((long double)a.m, int(a.e - mag_bits)), y = std::expm1(x);
        const long double r = std::ldexp((long double)mag_expm1(a).m, int(mag_expm1(a).e - mag_bits));
        CHECK_MSG(r >= y * (1 + 0x1p-45L) && r <= y * (1 + 0x1p-26L), "mag_expm1 at %Lg", x);
        const long double E = std::ldexp((long double)mag_exp(a).m, int(mag_exp(a).e - mag_bits));
        CHECK(E >= (y + 1) * (1 - 0x1p-60L) && E <= (y + 1) * (1 + 0x1p-26L));
    }
    CHECK(mag_is_inf(mag_expm1(mag_pow2(10))) && mag_is_inf(mag_expm1(mag_up(710, 30))));
    CHECK(mag_cmp(mag_expm1(mag_pow2(-1100)), mag_pow2(-1100)) > 0 && mag_cmp(mag_expm1(mag_pow2(-990)), mag_pow2(-990)) > 0);
    // double round trips: set_d an upper bound, get_d exact in range
    for (int i = 0; i < 4000; ++i) {
        const double d = std::ldexp(double(Rg() >> 11) + 1, int(Rg() % 600) - 300);
        const mag m = mag_set_d(d);
        CHECK(mag_get_d(m) >= d && mag_get_d(m) <= d * (1 + 0x1p-28));
    }
    // signs: a ball touching 0 has none
    {
        limb one = 1, two = 2;
        CHECK(sign(bx{fx{&one, 1, 1}, mag_pow2(0)}) == tri::unknown && contains_zero(bx{fx{&one, 1, 1}, mag_pow2(0)}));
        CHECK(sign(bx{fx{&two, 1, 1 | sbn4::fp::sign_bit}, mag_pow2(0)}) == tri::lt);
        CHECK(sign(bx{fx{&two, 1, 1}, mag_up(3, 31, true)}) == tri::unknown);
        CHECK(sign(bx{fx{nullptr, 0, 0}, mag_zero()}) == tri::eq && sign(bx{fx{nullptr, 0, 0}, mag_pow2(-9)}) == tri::unknown);
        CHECK(sign(bx{fx{&one, 1, 1}, mag_inf()}) == tri::unknown && sign(bx{fx{&one, 1, 1}, mag_pow2(-1)}) == tri::gt);
    }
    // the exact compare of |x| with a radius at ties: x = r exactly, r + one low bit (in the top window, in t2 below it, in
    // a lower limb), r minus one low bit; top limbs with 0 and with c > 0 leading zeros
    for (int c : {0, 5, 33, 63}) {
        for (int i = 0; i < 200; ++i) {
            const uint64_t rm = (uint64_t(1) << 29) | (Rg() >> 35);
            limb d[3] = {0, 0, 0};
            // x = rm 2^(64 * 2 + (64 - c) - 30) with its top bit at bit 63 - c of the top limb: rm shifted into d[2], d[1]
            const int sh = 64 - c - 30;   // the mantissa's low bit position in the top limb (may be negative: into d[1])
            if (sh >= 0) d[2] = rm << sh;
            else d[2] = rm >> -sh, d[1] = rm << (64 + sh);
            const fx x{d, 3, 3};
            const mag r{rm, 128 + 64 - c};   // r = rm 2^(128 + 64 - c - 30): the same value
            CHECK(detail::abs_cmp_mag(fx{d, 3, 3}, r) == 0 || d[0] != 0);
            limb e1[3] = {1, d[1], d[2]};
            CHECK(detail::abs_cmp_mag(fx{e1, 3, 3}, r) == 1);   // one bit in the lowest limb
            if (sh > 0) {
                limb e2[3] = {0, d[1], d[2] | 1};
                CHECK(detail::abs_cmp_mag(fx{e2, 3, 3}, r) == 1);   // within the top window, below the mantissa
            }
            limb e3[3] = {0, d[1] | 1, d[2]};
            if (sh < 0 || c == 0 || true) CHECK(detail::abs_cmp_mag(fx{e3, 3, 3}, r) == (d[1] & 1 ? 0 : 1));
            CHECK(detail::abs_cmp_mag(x, mag{rm + 1 < (uint64_t(1) << 30) ? rm + 1 : rm, r.e}) == (rm + 1 < (uint64_t(1) << 30) ? -1 : 0));
        }
    }
    // an fp value's magnitude: upper and lower bounds, within 2^-28
    for (int i = 0; i < 20000; ++i) {
        limb d[5];
        const int n = 1 + int(Rg() % 5);
        for (int j = 0; j < n; ++j) d[j] = i % 3 ? Rg() : (j == n - 1 ? limb(1) << (Rg() % 64) : 0);
        if (!d[n - 1]) d[n - 1] = 1;
        const fx x{d, int64_t(Rg() % 9) - 4, uint64_t(n) | (Rg() & sbn4::fp::sign_bit)};
        num X = of_fx(x);
        X.neg = false;
        const num U = of_mag(detail::mag_of(x)), L = of_mag(detail::mag_low(x));
        CHECK(cmpabs(X, U) <= 0 && within(U, X, 28) && cmpabs(L, X) <= 0 && within(X, L, 28));
        CHECK(detail::top_bits(x) == int64_t(bitlen(X.m)) - X.F);
    }
}

// ---- balls ----
struct ballv {
    std::vector<limb> d;
    bx b{};
    void set(int n, int64_t e, bool neg, mag r) {
        b = bx{fx{d.data(), e, uint64_t(n) | (neg && n ? sbn4::fp::sign_bit : 0)}, r};
    }
};
// A random ball: midpoint of 0 .. nmax limbs (top limb random, 1, or all ones; lower limbs random or zero), exponent
// -2 .. 2; radius 0 (a third), else 2^(top - delta) with delta in -3 .. 300 (a few far below: exact-looking), rarely +inf
ballv rand_ball(int nmax, bool pos = false) {
    ballv v;
    const int n = Rg() % 16 == 0 ? 0 : 1 + int(Rg() % uint64_t(nmax));
    v.d.resize(size_t(std::max(n, 1)));
    const int pat = int(Rg() % 4);
    for (int j = 0; j < n; ++j) v.d[size_t(j)] = pat == 1 && j < n - 1 ? 0 : Rg();
    if (n) v.d[size_t(n - 1)] = pat == 2 ? 1 : pat == 3 ? ~limb(0) : (v.d[size_t(n - 1)] | 1);
    const int64_t e = int64_t(Rg() % 5) - 2;
    mag r = mag_zero();
    const uint64_t rk = Rg() % 64;
    if (rk == 0) r = mag_inf();
    else if (rk < 43) {
        const int64_t top = n ? 64 * e - __builtin_clzll(v.d[size_t(n - 1)]) : -int64_t(Rg() % 200);
        r = rand_mag(top - 300, top + 3);
        if (rk < 10) r = rand_mag(top - 40, top + 3);
    }
    v.set(n, e, !pos && (Rg() & 1), r);
    return v;
}
// points of a ball: both ends, the midpoint, two random ones between (t = j / 2^16)
std::vector<num> points_of(const bx &b) {
    const num M = of_fx(b.m);
    if (!b.r.m) return {M};
    const num Rr = of_mag(b.r);
    std::vector<num> v{M, addn(M, Rr), addn(M, negn(Rr))};
    for (int i = 0; i < 2; ++i) {
        const int64_t j = int64_t(Rg() % 131073) - 65536;
        num t = muln(Rr, of_int(j));
        t.F += 16;
        v.push_back(addn(M, t));
    }
    return v;
}

enum op { ADD, SUB, MUL, SQR, DIV, INV, SQRT };
const char *opname[] = {"add", "sub", "mul", "sqr", "div", "inv", "sqrt"};

bool slow_mode = false;   // the plans of the slow (integer mag) arithmetic, else the public operations (fast)
// the slow arithmetic's plan, the specials as the dispatchers take them
detail::plan slow_plan(op o, const bx &a, const bx &b, int64_t p) {
    using S = detail::slow;
    const fx nb = detail::neg(b.m);
    switch (o) {
    case ADD: return mag_is_inf(a.r) || mag_is_inf(b.r) ? detail::none_plan : detail::add_plan<S>(a, b.m, b.r, p);
    case SUB: return mag_is_inf(a.r) || mag_is_inf(b.r) ? detail::none_plan : detail::add_plan<S>(a, nb, b.r, p);
    case MUL: return mag_is_inf(a.r) || mag_is_inf(b.r) ? detail::none_plan : detail::mul_plan<S>(a, b, p);
    case SQR: return mag_is_inf(a.r) ? detail::none_plan : detail::sqr_plan<S>(a, p);
    case DIV:
        return mag_is_inf(a.r) || mag_is_inf(b.r) || detail::is_zero(b.m) ? detail::none_plan : detail::div_plan<S>(a, b, p);
    case INV: return mag_is_inf(b.r) || detail::is_zero(b.m) ? detail::none_plan : detail::inv_plan<S>(b, p);
    default:
        if (mag_is_inf(a.r) || detail::is_neg(a.m)) return detail::none_plan;
        if (detail::is_zero(a.m)) return a.r.m ? detail::none_plan : detail::plan{0, mag_zero(), detail::zero};
        return detail::sqrt_plan<S>(a, p);
    }
}
int64_t need_of(op o, const bx &a, const bx &b, int64_t p) {
    if (slow_mode) {
        const detail::plan q = slow_plan(o, a, b, p);
        switch (o) {
        case ADD: return detail::add_need(a, b.m, q);
        case SUB: return detail::add_need(a, detail::neg(b.m), q);
        case MUL: return detail::need(detail::binop::mul, a, b, q);
        case DIV: return detail::need(detail::binop::div, a, b, q);
        case SQR: return detail::need(detail::unop::sqr, a, q);
        case INV: return detail::need(detail::unop::inv, b, q);
        default: return detail::need(detail::unop::sqrt, a, q);
        }
    }
    switch (o) {
    case ADD: return add_need(a, b, p);
    case SUB: return sub_need(a, b, p);
    case MUL: return mul_need(a, b, p);
    case SQR: return sqr_need(a, p);
    case DIV: return div_need(a, b, p);
    case INV: return inv_need(b, p);
    default: return sqrt_need(a, p);
    }
}
bool run(op o, bxr &r, limb *z, const bx &a, const bx &b, int64_t p) {
    const sbn4::exec e = reg.exec();
    if (slow_mode) {
        const detail::plan q = slow_plan(o, a, b, p);
        switch (o) {
        case ADD: r = detail::add_exec(z, a, b.m, q); return true;
        case SUB: r = detail::add_exec(z, a, detail::neg(b.m), q); return true;
        case MUL: return detail::exec_plan(detail::binop::mul, e, r, z, a, b, q).ok();
        case DIV: return detail::exec_plan(detail::binop::div, e, r, z, a, b, q).ok();
        case SQR: return detail::exec_plan(detail::unop::sqr, e, r, z, a, q).ok();
        case INV: return detail::exec_plan(detail::unop::inv, e, r, z, b, q).ok();
        default: return detail::exec_plan(detail::unop::sqrt, e, r, z, a, q).ok();
        }
    }
    switch (o) {
    case ADD: r = add(z, a, b, p); return true;
    case SUB: r = sub(z, a, b, p); return true;
    case MUL: return mul(e, r, z, a, b, p).ok();
    case SQR: return sqr(e, r, z, a, p).ok();
    case DIV: return div(e, r, z, a, b, p).ok();
    case INV: return inv(e, r, z, b, p).ok();
    default: return sqrt(e, r, z, a, p).ok();
    }
}

// f(x, y) in [M - R, M + R]
bool contains(op o, const num &x, const num &y, const num &M, const num &Rr) {
    switch (o) {
    case ADD: return cmpabs(addn(addn(x, y), negn(M)), Rr) <= 0;
    case SUB: return cmpabs(addn(addn(x, negn(y)), negn(M)), Rr) <= 0;
    case MUL: return cmpabs(addn(muln(x, y), negn(M)), Rr) <= 0;
    case SQR: return cmpabs(addn(muln(x, x), negn(M)), Rr) <= 0;
    case DIV: return y.m.empty() || cmpabs(addn(x, negn(muln(M, y))), muln(Rr, y)) <= 0;
    case INV: return y.m.empty() || cmpabs(addn(of_int(1), negn(muln(M, y))), muln(Rr, y)) <= 0;
    default: {
        if (x.neg) return false;
        const num lo = addn(M, negn(Rr)), hi = addn(M, Rr);
        if (!lo.neg && cmpabs(muln(lo, lo), x) > 0) return false;
        return !hi.neg && cmpabs(x, muln(hi, hi)) <= 0;
    }
    }
}

// the prepared form (X_prepare, then X with it: refactor R3) against X_need and X: the same need, status, midpoint
// limbs, exponent and radius, no write beyond the need
uint64_t prepared_cases = 0;
void prepared_agrees(op o, const bx &a, const bx &b, int64_t p, int64_t need, const bxr &r, const limb *z) {
    prepared w{};
    switch (o) {
    case ADD: w = add_prepare(a, b, p); break;
    case SUB: w = sub_prepare(a, b, p); break;
    case MUL: w = mul_prepare(a, b, p); break;
    case SQR: w = sqr_prepare(a, p); break;
    case DIV: w = div_prepare(a, b, p); break;
    case INV: w = inv_prepare(b, p); break;
    default: w = sqrt_prepare(a, p); break;
    }
    std::vector<limb> z2(size_t(w.need) + 8, 0x5a5a5a5a5a5a5a5aull);
    bxr r2{};
    const sbn4::exec e = reg.exec();
    bool ok = true;
    switch (o) {
    case ADD: r2 = add(z2.data(), a, b, w); break;
    case SUB: r2 = sub(z2.data(), a, b, w); break;
    case MUL: ok = mul(e, r2, z2.data(), a, b, w).ok(); break;
    case SQR: ok = sqr(e, r2, z2.data(), a, w).ok(); break;
    case DIV: ok = div(e, r2, z2.data(), a, b, w).ok(); break;
    case INV: ok = inv(e, r2, z2.data(), b, w).ok(); break;
    default: ok = sqrt(e, r2, z2.data(), a, w).ok(); break;
    }
    const int64_t n = sbn4::fp::len(r.m.ns);
    CHECK_MSG(ok && w.need == need && r2.m.ns == r.m.ns && (!n || r2.m.e == r.m.e) && r2.r.m == r.r.m && r2.r.e == r.r.e &&
                  !std::memcmp(z2.data(), z, size_t(n) * 8),
              "%s: the prepared form differs (p %lld)", opname[o], (long long)p);
    for (size_t i = size_t(w.need); i < z2.size(); ++i) CHECK(z2[i] == 0x5a5a5a5a5a5a5a5aull);
    ++prepared_cases;
}

void one_case(op o, const ballv &A, const ballv &B, int64_t p) {
    const bx &a = A.b, &b = B.b;
    const int64_t need = need_of(o, a, b, p);
    std::vector<limb> z(size_t(need) + 8, 0x5a5a5a5a5a5a5a5aull);
    const std::vector<limb> a0 = A.d, b0 = B.d;
    bxr r{};
    if (!run(o, r, z.data(), a, b, p)) {
        CHECK_MSG(false, "%s: status at p %lld", opname[o], (long long)p);
        return;
    }
    if (!slow_mode) prepared_agrees(o, a, b, p, need, r, z.data());
    ++cases;
    CHECK(A.d == a0 && B.d == b0);
    for (size_t i = size_t(need); i < z.size(); ++i) CHECK_MSG(z[i] == 0x5a5a5a5a5a5a5a5aull, "%s: write beyond need", opname[o]);
    const int64_t n = sbn4::fp::len(r.m.ns);
    CHECK(n <= need && (n == 0 || z[size_t(n - 1)] != 0));
    if (mag_is_inf(r.r)) return;
    const num M = of_fxr(r.m, z.data()), Rr = of_mag(r.r);
    const bool unary = o == SQR || o == INV || o == SQRT;
    const std::vector<num> xs = o == INV ? std::vector<num>{num{}} : points_of(a),
                           ys = unary && o != INV ? std::vector<num>{num{}} : points_of(b);
    for (const num &x : xs)
        for (const num &y : ys) {
            ++points;
            CHECK_MSG(contains(o, x, y, M, Rr), "%s: not contained (p %lld, a n %lld e %lld, b n %lld e %lld)", opname[o],
                      (long long)p, (long long)sbn4::fp::len(a.m.ns), (long long)a.m.e, (long long)sbn4::fp::len(b.m.ns),
                      (long long)b.m.e);
        }
    // exact inputs: the radius at most |M| 2^-p (add / sub only without cancellation: same effective signs)
    const bool exact_in = o == INV ? !b.r.m : !a.r.m && (unary || !b.r.m);
    if (exact_in && n) {
        const bool cancel = (o == ADD || o == SUB) && !detail::is_zero(a.m) && !detail::is_zero(b.m) &&
                            (detail::is_neg(a.m) != detail::is_neg(b.m)) == (o == ADD);
        if (!cancel) {
            num Rp = Rr;
            Rp.m = shl(Rp.m, std::min<int64_t>(p, max_prec));
            CHECK_MSG(cmpabs(Rp, M) <= 0, "%s: radius above |M| 2^-p (p %lld)", opname[o], (long long)p);
        }
    }
}

void special_cases() {
    std::vector<limb> z(64);
    limb one = 1, three = 3;
    const bx b1{fx{&one, 1, 1}, mag_zero()}, bm1{fx{&one, 1, 1 | sbn4::fp::sign_bit}, mag_zero()};
    const bx b3{fx{&three, 1, 1}, mag_zero()}, b0{fx{nullptr, 0, 0}, mag_zero()};
    const bx b0r{fx{nullptr, 0, 0}, mag_pow2(-5)}, b1w{fx{&one, 1, 1}, mag_pow2(1)}, binf{fx{&one, 1, 1}, mag_inf()};
    const sbn4::exec e = reg.exec();
    bxr r{};
    CHECK(div(e, r, z.data(), b1, b0, 64).ok() && mag_is_inf(r.r) && sbn4::fp::len(r.m.ns) == 0);
    CHECK(div(e, r, z.data(), b1, b0r, 64).ok() && mag_is_inf(r.r));
    CHECK(div(e, r, z.data(), b1, b1w, 64).ok() && mag_is_inf(r.r));
    CHECK(inv(e, r, z.data(), b1w, 64).ok() && mag_is_inf(r.r));
    CHECK(sqrt(e, r, z.data(), bm1, 64).ok() && mag_is_inf(r.r));
    CHECK(sqrt(e, r, z.data(), b1w, 64).ok() && mag_is_inf(r.r));
    CHECK(sqrt(e, r, z.data(), b0r, 64).ok() && mag_is_inf(r.r));
    CHECK(sqrt(e, r, z.data(), b0, 64).ok() && mag_is_zero(r.r) && sbn4::fp::len(r.m.ns) == 0);
    CHECK(mul(e, r, z.data(), b1, binf, 64).ok() && mag_is_inf(r.r));
    r = add(z.data(), binf, b1, 64);
    CHECK(mag_is_inf(r.r));
    // exact results: 3 * 3, 3 + 1, 3 - 3, 0 * x (radius 0); 1 / 3 not exact
    CHECK(mul(e, r, z.data(), b3, b3, 64).ok() && mag_is_zero(r.r) && r.m.e == 1 && z[0] == 9);
    r = add(z.data(), b3, b1, 64);
    CHECK(mag_is_zero(r.r) && z[0] == 4);
    r = sub(z.data(), b3, b3, 64);
    CHECK(mag_is_zero(r.r) && sbn4::fp::len(r.m.ns) == 0);
    CHECK(mul(e, r, z.data(), b0, b3, 64).ok() && mag_is_zero(r.r) && sbn4::fp::len(r.m.ns) == 0);
    CHECK(div(e, r, z.data(), b1, b3, 64).ok() && !mag_is_zero(r.r) && mag_is_finite(r.r));
    // 0 +- r times 3: radius 3 r (zero midpoint)
    const num r3 = of_mag(mag_mul(mag_pow2(-5), mag_up(3, 30)));   // (exactly 3 2^-5)
    CHECK(mul(e, r, z.data(), b0r, b3, 64).ok() && sbn4::fp::len(r.m.ns) == 0 && cmpabs(r3, of_mag(r.r)) <= 0 &&
          within(of_mag(r.r), r3, 26));
    // the exponent range: a product above it +inf, below it the midpoint 0 with a finite covering radius
    const int64_t E = sbn4::fp::max_exponent - 4;
    const bx hi{fx{&three, E, 1}, mag_zero()}, lo{fx{&three, -E, 1}, mag_zero()};
    CHECK(mul(e, r, z.data(), hi, hi, 64).ok() && mag_is_inf(r.r));
    CHECK(mul(e, r, z.data(), lo, lo, 64).ok() && sbn4::fp::len(r.m.ns) == 0 && mag_is_finite(r.r) && !mag_is_zero(r.r));
    CHECK(sqr(e, r, z.data(), hi, 64).ok() && mag_is_inf(r.r));
    CHECK(div(e, r, z.data(), hi, lo, 64).ok() && mag_is_inf(r.r));
    CHECK(inv(e, r, z.data(), lo, 64).ok() && mag_is_finite(r.r) && r.m.e == E + 1);
    // a radius far above the midpoint: the midpoint's work trimmed (need at most a few limbs at any p)
    limb w[40];
    for (limb &x : w) x = 0x123456789abcdef1ull;
    const bx wide{fx{w, 1, 40}, mag_pow2(-100)};
    CHECK(mul_need(wide, wide, 64 * 40) <= 6 && div_need(wide, wide, 64 * 40) <= 6 && add_need(wide, wide, 64 * 40) <= 6);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    mag_cases();
    special_cases();
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    for (int mode = 0; mode < 2; ++mode) {   // the fast arithmetic (the public operations), then the slow one's plans
        slow_mode = mode == 1;
        for (int64_t p : {2, 7, 53, 64, 65, 100, 128, 192, 256, 400, 640, 1000, 13440}) {
            const int reps = (p > 1000 ? 20 : 300) / (slow ? 4 : 1) / (slow_mode ? 2 : 1);
            for (int i = 0; i < reps; ++i)
                for (op o : {ADD, SUB, MUL, SQR, DIV, INV, SQRT}) {
                    const int nmax = p > 1000 ? 8 : 6;
                    const ballv A = rand_ball(nmax, o == SQRT && Rg() % 8), B = rand_ball(nmax);
                    one_case(o, A, B, p);
                }
        }
    }
    slow_mode = false;
    // near-zero divisors (|mb| - rb tiny: the lower bound of |mb| decides): mb = 2^63 + j + B^-1 t (bits past a double's
    // 53), rb = 2^63 (one bit): x / y, 1 / y, sqrt(y) at the ends
    for (int mode = 0; mode < 2; ++mode) {
        slow_mode = mode == 1;
        for (int i = 0; i < 400; ++i) {
            ballv A = rand_ball(3), B;
            B.d = {Rg() >> (Rg() % 64), (limb(1) << 63) + (Rg() % 4096)};
            B.set(2, 1, i & 1, mag_pow2(63 - int64_t(Rg() % 3)));
            const int64_t p = 64 + int64_t(Rg() % 200);
            one_case(DIV, A, B, p);
            one_case(INV, A, B, p);
            B.set(2, 1, false, B.b.r);
            one_case(SQRT, B, A, p);
        }
    }
    slow_mode = false;
    // the fast arithmetic's range: radii beyond +-dq_lim take the slow one (results +inf or covering, no overflow)
    {
        std::vector<limb> z(64);
        limb t = 5;
        const bx huge{fx{&t, 1, 1}, mag{uint64_t(1) << 29, dq_lim + 7}}, tinyr{fx{&t, 1, 1}, mag{uint64_t(1) << 29, -dq_lim - 7}};
        bxr r{};
        CHECK(mul(reg.exec(), r, z.data(), huge, huge, 64).ok() && mag_cmp(r.r, mag_mul(huge.r, huge.r)) >= 0);
        CHECK(mul(reg.exec(), r, z.data(), tinyr, tinyr, 64).ok() && mag_is_finite(r.r) && r.m.e == 1 && z[0] == 25);
        CHECK(div(reg.exec(), r, z.data(), tinyr, huge, 64).ok() && mag_is_inf(r.r));
        CHECK(sqrt(reg.exec(), r, z.data(), tinyr, 64).ok() && mag_is_finite(r.r));
        r = add(z.data(), tinyr, huge, 64);
        CHECK(mag_cmp(r.r, huge.r) >= 0);
    }
    std::printf("ball_gate: %llu cases (%llu also by the prepared forms), %llu points, %.2f s\n", (unsigned long long)cases,
                (unsigned long long)prepared_cases, (unsigned long long)points, gate::seconds() - t0);
    CHECK(prepared_cases > 1000);
    return gate::finish("ball_gate");
}
