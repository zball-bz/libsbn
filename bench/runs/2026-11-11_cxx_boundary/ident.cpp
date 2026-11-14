// R3 identity probe (README.md here): every sbn4::Integer and sbn4::Ball operation through its procedural form and its
// operators (c = a op b, a op= b, a = a op b, a = b op a, a = a op a, expressions with temporaries, expiring operands),
// each case in three settings: no scope, a scope on a 1 GiB region, a scope on a 2 MiB region (the large calls fall back
// to the heap there). One line per case and setting: "what : hash" of the result (Integer: sign and limbs; Ball:
// midpoint header, exponent, limbs, radius, precision). Compiled with each tree's headers and linked with its library
// (old 5b22b108, new R3); cmp.py compares the outputs line by line. The source compiles against both (the old operators
// return values, the new ones proxies).
#include "cxx/ball.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using sbn4::Ball;
using sbn4::Integer;
using sbn4::cxx::limb;
namespace cx = sbn4::cxx;
namespace bl = sbn4::ball;

namespace {
uint64_t S = 0x2545f4914f6cdd1dull;
uint64_t rnd() { S ^= S << 13, S ^= S >> 7, S ^= S << 17; return S; }
uint64_t fnv(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char *b = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
uint64_t hash(const Integer &x) {
    const uint64_t s = x.negative();
    return fnv(x.limbs(), x.size() * 8, fnv(&s, 8));
}
uint64_t hash(const Ball &x) {
    const bl::bx v = x.view();
    const int64_t n = sbn4::fp::len(v.m.ns), e = n ? v.m.e : 0, pr = x.precision();
    uint64_t h = fnv(&v.m.ns, 8);
    h = fnv(&e, 8, h), h = fnv(v.m.d, size_t(n) * 8, h), h = fnv(&v.r.m, 8, h), h = fnv(&v.r.e, 8, h);
    return fnv(&pr, 8, h);
}
Integer rint(size_t n, bool neg) {
    std::vector<limb> d(n ? n : 1);
    for (auto &w : d) w = rnd();
    if (n && rnd() % 4 == 0) d[n - 1] >>= rnd() % 60;
    if (n && !d[n - 1]) d[n - 1] = 1;
    return Integer::from_limbs(d.data(), n, neg);
}
Ball rball(size_t n, int64_t p, int radius) {
    Ball x(rint(n, rnd() & 1), p);
    cx::mul_2exp(x, x, int64_t(rnd() % 400) - 200 - 64 * int64_t(n));
    if (radius == 1) x.add_error_2exp(64 * (x.view().m.e - int64_t(n)) + 8);   // (the last 8 bits)
    if (radius == 2) x.add_error_2exp(64 * x.view().m.e - 40);                 // (wide)
    return x;
}
sbn4::region *big, *small;
int setting = 0;   // 0 none, 1 big, 2 small
std::string tag;
void out(const std::string &what, uint64_t h) { std::printf("%s %s : %016llx\n", tag.c_str(), what.c_str(), (unsigned long long)h); }
template <class F> void each_setting(const std::string &t, F &&f) {
    for (setting = 0; setting < 3; ++setting) {
        tag = t + (setting == 0 ? " none" : setting == 1 ? " big" : " small");
        if (setting == 0) f();
        else {
            cx::scope sc(setting == 1 ? *big : *small);
            f();
        }
    }
}

void integers() {
    const size_t sizes[][2] = {{0, 3},     {1, 1},     {2, 1},      {2, 2},       {3, 2},       {8, 8},        {9, 9},
                               {16, 16},   {31, 16},   {40, 30},    {64, 64},     {100, 3},     {128, 128},    {300, 200},
                               {399, 399}, {500, 260}, {1000, 999}, {3000, 20},   {3000, 3000}, {9000, 4000},  {20000, 20000},
                               {60000, 30000}, {140000, 140000}, {400000, 400000}, {1000000, 1000000}};
    for (const auto &sz : sizes) {
        const size_t n = sz[0], m = sz[1];
        const Integer a = rint(n, rnd() & 1), b = rint(m, rnd() & 1), c = rint(m ? m : 1, rnd() & 1);
        const Integer a2 = a * a + b;   // (a long dividend)
        const bool large = n >= 140000;
        each_setting("int " + std::to_string(n) + "x" + std::to_string(m), [&] {
            Integer r, q, t = rint(n + m + 3, false);
            cx::mul(r, a, b), out("mul", hash(r));
            cx::sqr(r, a), out("sqr", hash(r));
            cx::mul(t, a, b), out("mul room", hash(t));
            if (large) return;
            cx::add(r, a, b), out("add", hash(r));
            cx::sub(r, a, b), out("sub", hash(r));
            if (!b.is_zero()) {
                (void)cx::divrem(q, r, a2, b), out("divrem q", hash(q)), out("divrem r", hash(r));
                (void)cx::div(q, a2, b), out("div", hash(q));
                (void)cx::rem(r, a2, b), out("rem", hash(r));
                (void)cx::rem(r, a, b), out("rem short", hash(r));
                out("a / b", hash(Integer(a2 / b))), out("a % b", hash(Integer(a2 % b)));
            }
            (void)cx::sqrt(r, cx::abs(a2)), out("sqrt", hash(r));
            if (n <= 20000) cx::gcd(r, a * c, b * c), out("gcd", hash(r));
            for (unsigned base : {10u, 16u, 7u, 36u, 64u}) {
                if (n > 60000 && base != 10) continue;
                const std::string s = cx::to_string(a, base);
                out("to_string " + std::to_string(base), fnv(s.data(), s.size()));
                (void)cx::from_string(r, s, base), out("from_string " + std::to_string(base), hash(r));
            }
            // operators: proxies, aliasing, temporaries, expiring operands
            Integer x = a;
            x = x * b, out("x = x * b", hash(x));
            x = a, x *= b, out("x *= b", hash(x));
            x = b, x = a - x, out("x = a - x", hash(x));
            x = a, x = x * x, out("x = x * x", hash(x));
            x = a, x += x, out("x += x", hash(x));
            out("(a + b) * c", hash(Integer((a + b) * c)));
            out("a * b + c", hash(Integer(a * b + c)));
            out("-(a - b)", hash(Integer(-(a - b))));
            if (!b.is_zero()) {
                x = a2, x /= b, out("x /= b", hash(x));
                x = a2, x %= b, out("x %= b", hash(x));
                Integer y = a2;
                out("move(y) % b", hash(Integer(std::move(y) % b)));
            }
            Integer y = a;
            out("move(y) + b", hash(Integer(std::move(y) + b)));
        });
    }
}

void balls() {
    const bl::fn fns[] = {bl::fn::exp,  bl::fn::expm1, bl::fn::log,  bl::fn::log1p, bl::fn::sin,   bl::fn::cos,
                          bl::fn::tan,  bl::fn::atan,  bl::fn::asin, bl::fn::acos,  bl::fn::sinh,  bl::fn::cosh,
                          bl::fn::tanh, bl::fn::asinh, bl::fn::acosh, bl::fn::atanh, bl::fn::cbrt};
    for (int64_t p : {2, 53, 64, 128, 300, 1000, 5000, 20000, 64 * 700}) {
        for (int i = 0; i < 6; ++i) {
            const size_t n = 1 + rnd() % size_t(p / 64 + 2 < 12 ? p / 64 + 2 : 12);
            const int rad = i % 3;
            const Ball a = rball(n, p, rad), b = rball(1 + rnd() % n, i & 1 ? p : p + 64, (i + 1) % 3);
            Ball c(0.75);
            c.set_precision(p);
            if (rad) c.add_error_2exp(-p - 4);
            const Ball ex(Integer(int64_t(rnd() % 2001) - 1000)), one(1LL);
            each_setting("ball p " + std::to_string(p) + " #" + std::to_string(i), [&] {
                Ball r, t = rball(40, 64, 0);
                cx::add(r, a, b, p), out("add", hash(r));
                cx::sub(r, a, b, p), out("sub", hash(r));
                cx::mul(r, a, b, p), out("mul", hash(r));
                cx::div(r, a, b, p), out("div", hash(r));
                cx::sqrt(r, Ball(a * a), p), out("sqrt", hash(r));
                cx::mul(t, a, b, p), out("mul room", hash(t));
                cx::pow(r, c, c, p), out("pow", hash(r));
                cx::pow(r, a, Ball(3LL), p), out("pow 3", hash(r));
                cx::root(r, a, 3, p), out("root 3", hash(r));
                cx::root(r, a, 2, p), out("root 2", hash(r));
                cx::atan2(r, a, b, p), out("atan2", hash(r));
                for (bl::fn f : fns) {
                    const Ball &x = f == bl::fn::log || f == bl::fn::acosh ? Ball(c + one) : f == bl::fn::exp || f == bl::fn::sinh ||
                                    f == bl::fn::cosh || f == bl::fn::expm1 || f == bl::fn::asin || f == bl::fn::acos ||
                                    f == bl::fn::atanh ? c : a;
                    cx::apply(r, f, x, p), out(std::string("fn ") + bl::fn_name(f), hash(r));
                }
                cx::mul_2exp(r, a, 77), out("mul_2exp", hash(r));
                out("cmp", uint64_t(int(cx::cmp(a, b)) + 8));
                // operators (the operators' precision: the smaller of the operands')
                out("a + b", hash(Ball(a + b))), out("a - b", hash(Ball(a - b))), out("a * b", hash(Ball(a * b)));
                out("a / b", hash(Ball(a / b))), out("a * ex", hash(Ball(a * ex))), out("ex + a", hash(Ball(ex + a)));
                Ball x = a;
                x = x + b, out("x = x + b", hash(x));
                x = a, x += b, out("x += b", hash(x));
                x = a, x -= b, out("x -= b", hash(x));
                x = a, x *= b, out("x *= b", hash(x));
                x = a, x /= b, out("x /= b", hash(x));
                x = b, x = a - x, out("x = a - x", hash(x));
                x = a, x = x * x, out("x = x * x", hash(x));
                x = a, x *= x, out("x *= x", hash(x));
                t = a * b, out("t = a * b (room)", hash(t));
                out("(a + b) * c", hash(Ball((a + b) * c)));
                out("a * (b - c)", hash(Ball(a * (b - c))));
                out("-(a - b)", hash(Ball(-(a - b))));
                Ball y = a, z = b;
                out("move(y) / b", hash(Ball(std::move(y) / b)));
                y = a;
                out("move(y) + move(z)", hash(Ball(std::move(y) + std::move(z))));
                out("exp(a * c)", hash(cx::exp(Ball(a * c))));
                out("sqrt(c)", hash(cx::sqrt(c))), out("atan2(a, b)", hash(cx::atan2(a, b))), out("pow(c, c)", hash(cx::pow(c, c)));
                out("root(c, 5)", hash(cx::root(c, 5)));
            });
        }
        each_setting("const p " + std::to_string(p), [&] {
            for (int k = 0; k < 6; ++k) out(bl::constant_name(bl::constant(k)), hash(Ball::constant(bl::constant(k), p)));
        });
    }
    for (int64_t p : {int64_t(1) << 16, int64_t(1) << 18}) {   // (constants past their tables: the series, frames)
        each_setting("const p " + std::to_string(p), [&] {
            for (int k = 0; k < 6; ++k) out(bl::constant_name(bl::constant(k)), hash(Ball::constant(bl::constant(k), p)));
        });
    }
}
}  // namespace

int main() {
    sbn4::region rb, rs;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!rb.create(o).ok()) return 2;
    o.bytes = uint64_t(2) << 20;
    if (!rs.create(o).ok()) return 2;
    big = &rb, small = &rs;
    integers();
    balls();
}
