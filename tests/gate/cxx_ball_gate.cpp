// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Ball (cxx/ball.hpp): every procedural operation bit for bit the ball layer's on the same inputs (midpoint limbs,
// exponent, radius), aliasing (r = a op a, r = a op r), the precision rule of the operators (the smaller of the operands';
// exact ones do not count; exact add / sub / mul stay exact; an inexact operation of exact operands aborts: a child
// process), mul_2exp (exact, in place, beyond the format) and add_error (a radius without a precision takes the
// operators), conversions (int64, double exactly, Integer), constants, and a few identities as containments (sin pi, exp
// against the constant e, sqrt(x)^2 against x). The operators (refactor R3): c = a op b through the one-level proxy into
// c's room without a block, a construction one block, a op= b, a = a op b, b = a op b, a = a op a, expiring operands
// (one or both), nested expressions (a proxy becomes a value first), -x of an expiring x in place: the procedural form's
// bits and precision at the operators' precision.
#include "cxx/ball.hpp"
#include "support/gate.hpp"
#include <cmath>
#include <csignal>
#include <cstring>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

using sbn4::Ball;
using sbn4::Integer;
namespace bl = sbn4::ball;
using bl::limb;
gate::rng R(0xba11c0de);
uint64_t cases = 0;
sbn4::region reg;

Ball rand_ball(size_t n, int64_t p) {
    std::vector<limb> d(n);
    for (auto &w : d) w = R();
    if (n) d[n - 1] |= 1;
    return Ball(Integer::from_limbs(d.data(), n, R() & 1), p);
}
// the same bits: midpoint header, limbs, exponent, radius
bool same(const Ball &x, const bl::bxr &o, const limb *z) {
    const bl::bx v = x.view();
    if (v.m.ns != o.m.ns || (sbn4::fp::len(o.m.ns) && v.m.e != o.m.e)) return false;
    if (std::memcmp(v.m.d, z, size_t(sbn4::fp::len(o.m.ns)) * 8)) return false;
    return bl::mag_cmp(v.r, o.r) == 0 && v.r.m == o.r.m && v.r.e == o.r.e;
}
// a ball with a radius: (x + 2^k) - 2^k through the ball layer at precision p (each rounding adds to the radius)
Ball widen(const Ball &x, int64_t k, int64_t p) {
    const Ball t(std::ldexp(1.0, int(k)));
    Ball r;
    sbn4::cxx::add(r, x, t, p);
    sbn4::cxx::sub(r, r, t, p);
    return r;
}

void layer_equality() {
    for (int64_t p : {2, 53, 64, 128, 300, 1000, 5000}) {
        for (int i = 0; i < 40; ++i) {
            const Ball a = widen(rand_ball(1 + R() % 6, 64), -int64_t(R() % 200), p);
            const Ball b = widen(rand_ball(1 + R() % 6, 64), -int64_t(R() % 200), p);
            const bl::bx av = a.view(), bv = b.view();
            std::vector<limb> z(4096);
            bl::bxr o{};
            Ball r;
            sbn4::cxx::add(r, a, b, p);
            o = bl::add(z.data(), av, bv, p);
            CHECK(same(r, o, z.data()));
            sbn4::cxx::mul(r, a, b, p);
            CHECK(bl::mul(reg.exec(), o, z.data(), av, bv, p).ok() && same(r, o, z.data()));
            sbn4::cxx::div(r, a, b, p);
            CHECK(bl::div(reg.exec(), o, z.data(), av, bv, p).ok() && same(r, o, z.data()));
            const Ball pa = (a.view().m.ns >> 63) ? -a : a;
            sbn4::cxx::sqrt(r, pa, p);
            CHECK(bl::sqrt(reg.exec(), o, z.data(), pa.view(), p).ok() && same(r, o, z.data()));
            for (bl::fn f : {bl::fn::exp, bl::fn::log, bl::fn::sin, bl::fn::atan, bl::fn::tanh}) {
                if (p > 1000) continue;
                const Ball &x = f == bl::fn::log ? pa : a;
                sbn4::cxx::apply(r, f, x, p);
                const sbn4::status st = bl::fn_call(f, reg.exec(), o, z.data(), x.view(), p);
                CHECK(st.ok() && same(r, o, z.data()));
            }
            // aliasing: r = a op a, a = a op b
            Ball s = a;
            sbn4::cxx::mul(s, s, s, p);
            CHECK(bl::mul(reg.exec(), o, z.data(), av, av, p).ok() && same(s, o, z.data()));
            s = a;
            sbn4::cxx::sub(s, s, b, p);
            o = bl::sub(z.data(), av, bv, p);
            CHECK(same(s, o, z.data()));
            ++cases;
        }
    }
}

void precision_rule() {
    const Ball x3(Integer(3)), x5(Integer(5)), y(Integer(7), 64);
    // exact add / sub / mul: exact
    const Ball s = x3 + x5, d = x3 - x5, m = x3 * x5;
    CHECK(s.is_exact() && s.precision() == sbn4::cxx::exact_prec && s.mid_double() == 8);
    CHECK(d.is_exact() && d.mid_double() == -2 && m.is_exact() && m.mid_double() == 15);
    // a precise operand: its precision
    const Ball q = y / x3;
    CHECK(q.precision() == 64 && !q.is_exact() && std::fabs(q.mid_double() - 7.0 / 3) < 1e-15);
    const Ball w(Integer(2), 200);
    CHECK(Ball(y * w).precision() == 64 && Ball(w + x3).precision() == 200);   // (a proxy: a value first)
    // functions of an inexact value; of an exact one: abort (a child)
    const Ball e1 = sbn4::cxx::exp(Ball(Integer(1), 128));
    const Ball ec = Ball::constant(bl::constant::e, 256);
    CHECK(sbn4::cxx::contains_zero(e1 - ec));
    const pid_t pid = fork();
    if (pid == 0) {
        const rlimit none{0, 0};
        setrlimit(RLIMIT_CORE, &none);   // (the abort writes no core)
        const Ball t = x3 / x5;   // (exact operands, an inexact operation)
        (void)t;
        _exit(0);
    }
    int st = 0;
    CHECK(pid > 0 && waitpid(pid, &st, 0) == pid && WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT);
    ++cases;
}

// mul_2exp: the midpoint times 2^e exactly (against an exact product with a power-of-two double), the radius scaled,
// aliasing, beyond the format; add_error: the radius grows, the midpoint stays; a ball with a radius and no precision
// takes the operators (no abort) and works to its radius
void scaling_and_errors() {
    const int64_t es[] = {0, 1, 5, 63, 64, 65, 127, 128, -1, -5, -63, -64, -65, -127, -128, 700, -700};
    for (int i = 0; i < 60; ++i) {
        const int64_t p = i % 3 == 0 ? sbn4::cxx::exact_prec : 64 + 64 * (i % 5);
        Ball a = rand_ball(1 + R() % 5, p);
        if (i & 1) a = -a;
        if (i % 4 == 1) a.add_error_2exp(-int64_t(R() % 300));
        for (int64_t e : es) {
            Ball r, t;
            sbn4::cxx::mul_2exp(r, a, e);
            sbn4::cxx::mul(t, a, Ball(std::ldexp(1.0, int(e))), bl::max_prec);
            Ball d;
            sbn4::cxx::sub(d, r, t, bl::max_prec);
            const bl::bx rv = r.view();
            CHECK_MSG(sbn4::cxx::contains_zero(d) && (!a.is_exact() || d.is_exact()), "mul_2exp %lld", (long long)e);
            CHECK(bl::mag_cmp(rv.r, bl::mag_mul_2exp(a.radius(), e)) == 0 && r.precision() == a.precision());
            CHECK(!rv.m.ns || rv.m.d[sbn4::fp::len(rv.m.ns) - 1] != 0);
            Ball s = a;
            sbn4::cxx::mul_2exp(s, s, e);   // (in place)
            CHECK(same(s, bl::bxr{sbn4::fp::fxr{rv.m.e, rv.m.ns}, rv.r}, rv.m.d));
            sbn4::cxx::mul_2exp(s, s, -e);   // (back: the same value and radius, the limbs' layout may differ)
            sbn4::cxx::sub(d, s, a, bl::max_prec);
            CHECK(sbn4::cxx::contains_zero(d) && !d.view().m.ns && bl::mag_cmp(s.radius(), a.radius()) == 0);
            ++cases;
        }
        // beyond the format: above +inf; below a zero midpoint with a finite radius >= |a| 2^e
        Ball r;
        sbn4::cxx::mul_2exp(r, a, int64_t(1) << 62);
        CHECK(!r.is_finite());
        sbn4::cxx::mul_2exp(r, a, -(int64_t(1) << 62));
        CHECK(r.is_finite() && !r.view().m.ns && !r.is_exact() && r.precision() == a.precision());
    }
    // zero: the radius scaled only
    Ball z(0LL);
    z.add_error_2exp(-5);
    Ball r;
    sbn4::cxx::mul_2exp(r, z, 10);
    CHECK(!r.view().m.ns && bl::mag_cmp(r.radius(), bl::mag_pow2(5)) == 0);
    // add_error: the midpoint stays, the radius at least the error; no precision: the operators work to the radius
    Ball x(Integer(7));
    x.add_error_2exp(-100);
    CHECK(!x.is_exact() && x.precision() == sbn4::cxx::exact_prec && x.mid_double() == 7 &&
          bl::mag_cmp(x.radius(), bl::mag_pow2(-100)) >= 0);
    const Ball q = x / Ball(3LL), e7 = sbn4::cxx::exp(x);
    CHECK(q.precision() == sbn4::cxx::exact_prec && std::fabs(q.mid_double() - 7.0 / 3) < 1e-15 && q.is_finite());
    CHECK(e7.is_finite() && std::fabs(e7.mid_double() / std::exp(7.0) - 1) < 1e-14 &&
          bl::mag_cmp(e7.radius(), bl::mag_pow2(-80)) < 0);   // (exp(7) 2^-100 ~ 2^-90: the radius bounds the work)
    ++cases;
}

void conversions_and_identities() {
    for (double v : {0.1, -2.5, 1e300, 3e-300, 1.0, -0.0, 123456789.0}) {
        const Ball b(v);
        CHECK(b.is_exact() && b.mid_double() == v);
    }
    CHECK(!Ball(NAN).is_finite() && !Ball(INFINITY).is_finite());
    CHECK(Ball(-7LL).mid_double() == -7 && Ball(Integer(1) * Integer(1)).is_exact());
    for (int64_t p : {64, 256, 1000}) {
        const Ball pi = Ball::constant(bl::constant::pi, p);
        CHECK(pi.precision() == p && std::fabs(pi.mid_double() - M_PI) < 1e-15);
        CHECK(sbn4::cxx::contains_zero(sbn4::cxx::sin(pi)));
        const Ball two(Integer(2), p);
        const Ball r2 = sbn4::cxx::sqrt(two);
        CHECK(sbn4::cxx::contains_zero(r2 * r2 - two) && sbn4::cxx::sign(r2) == bl::tri::gt);
        CHECK(sbn4::cxx::cmp(pi, two) == bl::tri::gt && sbn4::cxx::cmp(two, pi) == bl::tri::lt);
        ++cases;
    }
}

// ---- the operators (refactor R3): the one-level proxy, compound assignment, aliasing, expiring operands ----
// the same value: midpoint limbs, exponent, radius, precision
bool same_ball(const Ball &x, const Ball &y) {
    const bl::bx u = x.view(), v = y.view();
    const int64_t n = sbn4::fp::len(u.m.ns);
    return u.m.ns == v.m.ns && (!n || u.m.e == v.m.e) && u.r.m == v.r.m && u.r.e == v.r.e && x.precision() == y.precision() &&
           !std::memcmp(u.m.d, v.m.d, size_t(n) * 8);
}
// a op b by the procedural form at the operators' precision, into a fresh value
Ball ref(char o, const Ball &a, const Ball &b) {
    const int64_t p = sbn4::cxx::operator_precision(a, b, o != '/');
    const int64_t lp = sbn4::cxx::layer_precision(p);
    Ball r;
    if (o == '+') sbn4::cxx::add(r, a, b, lp);
    if (o == '-') sbn4::cxx::sub(r, a, b, lp);
    if (o == '*') sbn4::cxx::mul(r, a, b, lp);
    if (o == '/') sbn4::cxx::div(r, a, b, lp);
    return r.set_precision(p), r;
}
uint64_t op_cases = 0, op_blocks_aliased = 0, op_aliased = 0;
template <class F> uint64_t blocks_of(F &&f) {
#if SBN4_CHECKED
    const uint64_t b0 = sbn4::cxx::counters().blocks.load();
    f();
    return sbn4::cxx::counters().blocks.load() - b0;
#else
    f();
    return 0;
#endif
}
void operators() {
    for (int64_t p : {2, 64, 300, 2000}) {
        for (int i = 0; i < 40; ++i) {
            // operands: precision p or p + 64, exact ones (no precision) sometimes, radii sometimes
            auto operand = [&](int k) {
                if (k % 7 == 3) return Ball((long long)(R() % 2001) - 1000);
                Ball x = rand_ball(1 + R() % 6, k % 3 ? p : p + 64);
                if (k % 2) x = widen(x, -int64_t(R() % 200), x.precision());
                if (R() & 1) x = -x;
                return x;
            };
            const Ball a = operand(i), b = operand(i + 1), c = operand(i + 2);
            for (char o : {'+', '-', '*', '/'}) {
                const bool exact_pair = a.is_exact() && b.is_exact() && a.precision() == sbn4::cxx::exact_prec &&
                                        b.precision() == sbn4::cxx::exact_prec;
                if (o == '/' && (exact_pair || (a.is_exact() && a.precision() == sbn4::cxx::exact_prec && b.is_exact() &&
                                                b.precision() == sbn4::cxx::exact_prec)))
                    continue;   // (an inexact operation of exact operands aborts: precision_rule)
                const Ball want = ref(o, a, b), want_aa = o == '/' && a.is_exact() && a.precision() == sbn4::cxx::exact_prec
                                                              ? Ball() : ref(o, a, a);
                auto apply = [&](Ball &r, const Ball &x, const Ball &y) {   // r = x o y through the proxy
                    if (o == '+') r = x + y;
                    if (o == '-') r = x - y;
                    if (o == '*') r = x * y;
                    if (o == '/') r = x / y;
                };
                auto compound = [&](Ball &r, const Ball &y) {
                    if (o == '+') r += y;
                    if (o == '-') r -= y;
                    if (o == '*') r *= y;
                    if (o == '/') r /= y;
                };
                // c = a o b into c's room: no block (c is neither operand)
                Ball room = rand_ball(80, 64);
                CHECK_MSG(blocks_of([&] { apply(room, a, b); }) == 0, "c = a %c b took a block (p %lld)", o, (long long)p);
                CHECK_MSG(same_ball(room, want), "c = a %c b differs from the procedural form (p %lld)", o, (long long)p);
                // a construction: one block of the need (none for a zero midpoint)
                {
                    uint64_t nb = 0;
                    nb = blocks_of([&] {
                        const Ball x = o == '+' ? Ball(a + b) : o == '-' ? Ball(a - b) : o == '*' ? Ball(a * b) : Ball(a / b);
                        CHECK(same_ball(x, want));
                    });
#if SBN4_CHECKED
                    CHECK(nb == (sbn4::fp::len(want.view().m.ns) ? 1u : 0u) || !sbn4::fp::len(want.view().m.ns));
#else
                    (void)nb;
#endif
                }
                // aliasing: a = a o b, a o= b, b = a o b (the target an operand: a new block of the need)
                Ball x = a;
                const uint64_t ab = blocks_of([&] { apply(x, x, b); });
                CHECK_MSG(same_ball(x, want), "a = a %c b (p %lld)", o, (long long)p);
                op_blocks_aliased += ab, ++op_aliased;
                x = a;
                compound(x, b);
                CHECK_MSG(same_ball(x, want), "a %c= b (p %lld)", o, (long long)p);
                x = b;
                apply(x, a, x);
                CHECK_MSG(same_ball(x, want), "b = a %c b (p %lld)", o, (long long)p);
                if (sbn4::fp::len(a.view().m.ns) || o != '/') {
                    if (!(o == '/' && a.is_exact() && a.precision() == sbn4::cxx::exact_prec)) {
                        x = a;
                        apply(x, x, x);
                        CHECK_MSG(same_ball(x, want_aa), "a = a %c a (p %lld)", o, (long long)p);
                        x = a;
                        compound(x, x);
                        CHECK_MSG(same_ball(x, want_aa), "a %c= a (p %lld)", o, (long long)p);
                    }
                }
                // expiring operands: the result in the expiring object; both expiring
                {
                    Ball t = a, u = b;
                    const Ball v = o == '+' ? std::move(t) + b : o == '-' ? std::move(t) - b : o == '*' ? std::move(t) * b : std::move(t) / b;
                    CHECK_MSG(same_ball(v, want), "a&& %c b (p %lld)", o, (long long)p);
                    t = a;
                    const Ball w = o == '+' ? a + std::move(u) : o == '-' ? a - std::move(u) : o == '*' ? a * std::move(u) : a / std::move(u);
                    CHECK_MSG(same_ball(w, want), "a %c b&& (p %lld)", o, (long long)p);
                    u = b;
                    const Ball y = o == '+' ? std::move(t) + std::move(u) : o == '-' ? std::move(t) - std::move(u)
                                   : o == '*' ? std::move(t) * std::move(u) : std::move(t) / std::move(u);
                    CHECK_MSG(same_ball(y, want), "a&& %c b&& (p %lld)", o, (long long)p);
                }
                ++op_cases;
            }
            // one level: a proxy as an operand becomes a value first (then an rvalue)
            CHECK(same_ball(Ball((a + b) * c), ref('*', ref('+', a, b), c)));
            CHECK(same_ball(Ball(a * (b - c)), ref('*', a, ref('-', b, c))));
            CHECK(same_ball(Ball(a + b + c), ref('+', ref('+', a, b), c)));
            Ball neg = -(a - b), want = ref('-', a, b);
            want.negate();
            CHECK(same_ball(neg, want));
            {   // negation of an expiring value: in place, no block
                Ball t = a;
                const uint64_t nb = blocks_of([&] { Ball u = -std::move(t); CHECK(same_ball(-u, a)); });
#if SBN4_CHECKED
                CHECK(nb == (sbn4::fp::len(a.view().m.ns) ? 1u : 0u));   // (the one copy -u makes)
#else
                (void)nb;
#endif
            }
            const auto px = a * b;   // (auto: the proxy; a and b outlive its use)
            Ball fromx = px;
            CHECK(same_ball(fromx, ref('*', a, b)));
            ++op_cases;
        }
    }
    std::printf("    operators: %llu cases; a = a op b took %.2f blocks on average (the target an operand: a new block)\n",
                (unsigned long long)op_cases, double(op_blocks_aliased) / double(op_aliased ? op_aliased : 1));
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    layer_equality();
    precision_rule();
    scaling_and_errors();
    conversions_and_identities();
    operators();
    std::printf("cxx_ball_gate: %llu cases, %.2f s\n", (unsigned long long)cases, gate::seconds() - t0);
    return gate::finish("cxx_ball_gate");
}
