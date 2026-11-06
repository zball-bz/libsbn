// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Ball (cxx/ball.hpp): every procedural operation bit for bit the ball layer's on the same inputs (midpoint limbs,
// exponent, radius), aliasing (r = a op a, r = a op r), the precision rule of the operators (the smaller of the operands';
// exact ones do not count; exact add / sub / mul stay exact; an inexact operation of exact operands aborts: a child
// process), conversions (int64, double exactly, Integer), constants, and a few identities as containments (sin pi, exp
// against the constant e, sqrt(x)^2 against x).
#include "cxx/ball.hpp"
#include "support/gate.hpp"
#include <cmath>
#include <csignal>
#include <cstring>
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
    CHECK((y * w).precision() == 64 && (w + x3).precision() == 200);
    // functions of an inexact value; of an exact one: abort (a child)
    const Ball e1 = sbn4::cxx::exp(Ball(Integer(1), 128));
    const Ball ec = Ball::constant(bl::constant::e, 256);
    CHECK(sbn4::cxx::contains_zero(e1 - ec));
    const pid_t pid = fork();
    if (pid == 0) {
        const Ball t = x3 / x5;   // (exact operands, an inexact operation)
        (void)t;
        _exit(0);
    }
    int st = 0;
    CHECK(pid > 0 && waitpid(pid, &st, 0) == pid && WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT);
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

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    layer_equality();
    precision_rule();
    conversions_and_identities();
    std::printf("cxx_ball_gate: %llu cases, %.2f s\n", (unsigned long long)cases, gate::seconds() - t0);
    return gate::finish("cxx_ball_gate");
}
