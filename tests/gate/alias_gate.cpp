// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 01 "权限与别名": the checked build asserts each integer entry's aliasing rules, and a gate covers every entry
// that allows an output in place. Two halves:
// - in place (every build): add_n and sub_n with r == a and r == b, mul_1 with r == a, and the entries whose two read-
//   only inputs may overlap (gcd, gcdext, jacobi: a and b in one buffer, partly or wholly) give what they give apart;
// - illegal aliasing (checked builds): an output overlapping an input it may not (by one limb or byte) stops the call
//   (gate::dies) at the word kernels, the basecases, the one-call entries (mul, sqr, mulmid, divrem, sqrtrem, gcd,
//   gcdext, format, parse) and the plan executes; and the same calls apart do not.
// The fp entries' own (z disjoint from the inputs) are fp_gate's.
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
namespace pl = sbn4::plan;
using vec = std::vector<limb>;
gate::rng R(0x616c6961);

vec random(size_t n) {
    vec v(n);
    for (auto &w : v) w = R();
    v.back() |= limb(1) << 63;
    return v;
}

// add_n, sub_n (r == a, r == b), mul_1 (r == a): the in-place result and carry equal the result apart
void in_place_linear() {
    for (size_t n : {1, 2, 7, 100, 1000}) {
        const vec a = random(n), b = random(n);
        vec r(n), x;
        for (int op = 0; op < 2; ++op) {
            const limb c = op ? sbn4::core::sub_n(r.data(), a.data(), b.data(), n) : sbn4::core::add_n(r.data(), a.data(), b.data(), n);
            x = a;
            const limb ca = op ? sbn4::core::sub_n(x.data(), x.data(), b.data(), n) : sbn4::core::add_n(x.data(), x.data(), b.data(), n);
            CHECK_MSG(x == r && ca == c, "%s n %zu: r == a differs", op ? "sub_n" : "add_n", n);
            x = b;
            const limb cb = op ? sbn4::core::sub_n(x.data(), a.data(), x.data(), n) : sbn4::core::add_n(x.data(), a.data(), x.data(), n);
            CHECK_MSG(x == r && cb == c, "%s n %zu: r == b differs", op ? "sub_n" : "add_n", n);
        }
        const limb m = R();
        const limb c = sbn4::core::mul_1(r.data(), a.data(), n, m);
        x = a;
        CHECK_MSG(sbn4::core::mul_1(x.data(), x.data(), n, m) == c && x == r, "mul_1 n %zu: r == a differs", n);
    }
}

// gcd, gcdext, jacobi with a and b in one buffer (overlapping in part, or the same limbs): as on copies
void overlapping_inputs(const sbn4::exec &e) {
    for (auto [na, nb, off] : {std::tuple<size_t, size_t, size_t>{40, 30, 10}, {1200, 1100, 60}, {20, 20, 0}, {1100, 1100, 0}}) {
        vec buf = random(off + nb > na ? off + nb : na);
        buf[off] |= 1;   // (b odd: jacobi's denominator)
        if (buf[off + nb - 1] == 0) buf[off + nb - 1] = 1;
        const limb *a = buf.data(), *b = buf.data() + off;
        const vec ac(a, a + na), bc(b, b + nb);
        vec g1(std::max(na, nb)), g2(std::max(na, nb));
        size_t n1 = 0, n2 = 0;
        CHECK(sbn4::gcd(e, g1.data(), n1, ac.data(), na, bc.data(), nb).ok());
        CHECK(sbn4::gcd(e, g2.data(), n2, a, na, b, nb).ok());
        CHECK_MSG(n1 == n2 && std::equal(g1.begin(), g1.begin() + n1, g2.begin()), "gcd %zu %zu at +%zu: overlapping inputs differ", na, nb, off);
        vec x1(nb + 1), y1(na + 1), x2(nb + 1), y2(na + 1);
        sbn4::signed_limbs sx1{x1.data(), 0, false}, sy1{y1.data(), 0, false}, sx2{x2.data(), 0, false}, sy2{y2.data(), 0, false};
        CHECK(sbn4::gcdext(e, g1.data(), n1, &sx1, &sy1, ac.data(), na, bc.data(), nb).ok());
        CHECK(sbn4::gcdext(e, g2.data(), n2, &sx2, &sy2, a, na, b, nb).ok());
        CHECK_MSG(n1 == n2 && std::equal(g1.begin(), g1.begin() + n1, g2.begin()) && sx1.n == sx2.n && sy1.n == sy2.n &&
                      sx1.negative == sx2.negative && sy1.negative == sy2.negative &&
                      std::equal(x1.begin(), x1.begin() + sx1.n, x2.begin()) && std::equal(y1.begin(), y1.begin() + sy1.n, y2.begin()),
                  "gcdext %zu %zu at +%zu: overlapping inputs differ", na, nb, off);
        int j1 = 0, j2 = 0;
        CHECK(sbn4::jacobi(e, j1, ac.data(), na, false, bc.data(), nb).ok());
        CHECK(sbn4::jacobi(e, j2, a, na, false, b, nb).ok());
        CHECK_MSG(j1 == j2, "jacobi %zu %zu at +%zu: overlapping inputs differ", na, nb, off);
    }
}

#if SBN4_CHECKED
unsigned deaths = 0;
// each call dies with the overlap and returns with the buffers apart
template <class Bad, class Good> void stops(const char *what, Bad &&bad, Good &&good) {
    CHECK_MSG(gate::dies(bad), "%s: an illegal overlap was not stopped", what);
    CHECK_MSG(!gate::dies(good), "%s: the call apart died", what);
    ++deaths;
}

void illegal(const sbn4::exec &e) {
    namespace co = sbn4::core;
    vec buf(1 << 16), out(1 << 16);
    for (auto &w : buf) w = R() | 1;
    limb *p = buf.data(), *o = out.data();
    // word kernels and basecases (n 10): r one limb into a
    stops("add_n", [&] { co::add_n(p + 1, p, p + 50, 10); }, [&] { co::add_n(o, p, p + 50, 10); });
    stops("sub_n", [&] { co::sub_n(p + 51, p, p + 50, 10); }, [&] { co::sub_n(o, p, p + 50, 10); });
    stops("mul_1", [&] { co::mul_1(p + 1, p, 10, 3); }, [&] { co::mul_1(o, p, 10, 3); });
    stops("addmul_1", [&] { co::addmul_1(p, p, 10, 3); }, [&] { co::addmul_1(o, p, 10, 3); });
    stops("submul_1", [&] { co::submul_1(p + 9, p, 10, 3); }, [&] { co::submul_1(o, p, 10, 3); });
    stops("addmul_2", [&] { co::addmul_2(p + 9, p, 10, p + 40); }, [&] { co::addmul_2(o, p, 10, p + 40); });
    stops("mul_basecase", [&] { co::mul_basecase(p + 29, p, 10, p + 40, 20); }, [&] { co::mul_basecase(o, p, 10, p + 40, 20); });
    stops("sqr_basecase", [&] { co::sqr_basecase(p + 19, p + 20, 10); }, [&] { co::sqr_basecase(o, p + 20, 10); });
    stops("mulmid_basecase", [&] { co::mulmid_basecase(p + 5, p, 30, p + 40, 10); }, [&] { co::mulmid_basecase(o, p, 30, p + 40, 10); });
    // the one calls: the S tier (6 limbs) and the transforms (3000)
    for (size_t n : {size_t(6), size_t(3000)}) {
        limb *a = p, *b = p + 2 * n + 8;
        stops("mul (r into a)", [&] { (void)sbn4::mul(e, a + n - 1, a, n, b, n); }, [&] { (void)sbn4::mul(e, o, a, n, b, n); });
        stops("mul (b into r)", [&] { (void)sbn4::mul(e, b - n, a, n, b, n); }, [&] { (void)sbn4::mul(e, o, a, n, b, n); });
        stops("sqr", [&] { (void)sbn4::sqr(e, b - 2 * n + 1, b, n); }, [&] { (void)sbn4::sqr(e, o, b, n); });
        stops("mulmid", [&] { (void)sbn4::mulmid(e, a + n, a, 2 * n, b, n); }, [&] { (void)sbn4::mulmid(e, o, a, 2 * n, b, n); });
    }
    // division, square root (a 4000 limbs, b 1500): q into a, r into b, q into r
    {
        limb *a = p, *b = p + 5000, *q = o, *r = o + 3000;
        stops("divrem (q into a)", [&] { (void)sbn4::divrem(e, a + 3999, r, a, 4000, b, 1500); },
              [&] { (void)sbn4::divrem(e, q, r, a, 4000, b, 1500); });
        stops("divrem (r into b)", [&] { (void)sbn4::divrem(e, q, b + 1, a, 4000, b, 1500); },
              [&] { (void)sbn4::divrem(e, q, r, a, 4000, b, 1500); });
        stops("divrem (q into r)", [&] { (void)sbn4::divrem(e, q, q + 2500, a, 4000, b, 1500); },
              [&] { (void)sbn4::divrem(e, q, r, a, 4000, b, 1500); });
        stops("div (q into b)", [&] { (void)sbn4::div(e, b - 2000, a, 4000, b, 1500); }, [&] { (void)sbn4::div(e, q, a, 4000, b, 1500); });
        stops("sqrtrem (s into a)", [&] { (void)sbn4::sqrtrem(e, a + 3000, r, a, 4000); }, [&] { (void)sbn4::sqrtrem(e, q, r, a, 4000); });
        stops("sqrtrem (r into s)", [&] { (void)sbn4::sqrtrem(e, q, q + 1999, a, 4000); }, [&] { (void)sbn4::sqrtrem(e, q, r, a, 4000); });
        stops("sqrt (small)", [&] { (void)sbn4::sqrt(e, a + 1, a, 4); }, [&] { (void)sbn4::sqrt(e, q, a, 4); });
    }
    // gcd, gcdext: g into a, x into b, y into g
    {
        limb *a = p, *b = p + 4000;
        size_t gn = 0;
        stops("gcd (g into a)", [&] { (void)sbn4::gcd(e, a + 2000, gn, a, 3000, b, 2500); }, [&] { (void)sbn4::gcd(e, o, gn, a, 3000, b, 2500); });
        stops("gcd (small)", [&] { (void)sbn4::gcd(e, b + 5, gn, a, 30, b, 20); }, [&] { (void)sbn4::gcd(e, o, gn, a, 30, b, 20); });
        sbn4::signed_limbs x{o + 4000, 0, false}, y{o + 8000, 0, false}, xb{b + 100, 0, false}, yg{o + 10, 0, false};
        stops("gcdext (x into b)", [&] { (void)sbn4::gcdext(e, o, gn, &xb, &y, a, 300, b, 250); },
              [&] { (void)sbn4::gcdext(e, o, gn, &x, &y, a, 300, b, 250); });
        stops("gcdext (y into g)", [&] { (void)sbn4::gcdext(e, o, gn, &x, &yg, a, 300, b, 250); },
              [&] { (void)sbn4::gcdext(e, o, gn, &x, &y, a, 300, b, 250); });
    }
    // radix: format's out over m, parse's out over the digits
    {
        const sbn4::format_shape fs{10, 500, 0, 0, sbn4::radix_mode::exact};
        CHECK(sbn4::format_layout_of(fs).bytes <= out.size() * 8);
        auto *bytes = reinterpret_cast<uint8_t *>(o);
        sbn4::format_result fr{};
        stops("format (out over m)", [&] { (void)sbn4::format(e, reinterpret_cast<uint8_t *>(p) + 8, fr, p, fs); },
              [&] { (void)sbn4::format(e, bytes, fr, p, fs); });
        std::vector<uint8_t> text(20000, '7');
        uint64_t bad = 0;
        const sbn4::parse_shape ps{10, 20000, 0, 0};
        stops("parse (out over the digits)", [&] { (void)sbn4::parse(e, reinterpret_cast<limb *>(text.data()) + 8, bad, text.data(), ps); },
              [&] { (void)sbn4::parse(e, o, bad, text.data(), ps); });
    }
    // the plan executes
    {
        const pl::mul_limits lim{};
        pl::mul_plan mp;
        CHECK(pl::mul_query(3000, 2000, false, lim, mp).ok());
        stops("mul_execute", [&] { pl::mul_execute(mp, e, p + 2999, p, p + 3000); }, [&] { pl::mul_execute(mp, e, o, p, p + 3000); });
        pl::mulmid_plan mm;
        CHECK(pl::mulmid_query(3000, 1000, lim, mm).ok() && !mm.spare);
        stops("mulmid_execute", [&] { pl::mulmid_execute(mm, e, p + 3500, p, p + 3000); },
              [&] { pl::mulmid_execute(mm, e, o, p, p + 3000); });
        pl::div_plan dp;
        CHECK(pl::div_query(4000, 1500, pl::residue_want::remainder, lim, dp).ok());
        stops("div_execute", [&] { pl::div_execute(dp, e, o, p + 4500, p, p + 4100); }, [&] { pl::div_execute(dp, e, o, o + 3000, p, p + 4100); });
        pl::sqrt_plan sp;
        CHECK(pl::sqrt_query(4000, pl::root_want::remainder, lim, sp).ok());
        stops("sqrt_execute", [&] { pl::sqrt_execute(sp, e, p + 100, o, p); }, [&] { pl::sqrt_execute(sp, e, o + 3000, o, p); });
        pl::gcd_plan gp;
        CHECK(pl::gcd_query(3000, 2500, lim, gp).ok());
        stops("gcd_execute", [&] { (void)pl::gcd_execute(gp, e, p + 3100, p, p + 3000); }, [&] { (void)pl::gcd_execute(gp, e, o, p, p + 3000); });
        CHECK(pl::gcdext_query(3000, 2500, sbn4::plan::gcdext_x | sbn4::plan::gcdext_y, lim, gp).ok());
        sbn4::signed_limbs x{o + 4000, 0, false}, y{o + 8000, 0, false}, xa{p + 10, 0, false};
        stops("gcdext_execute", [&] { (void)pl::gcdext_execute(gp, e, o, &xa, &y, p, p + 3000); },
              [&] { (void)pl::gcdext_execute(gp, e, o, &x, &y, p, p + 3000); });
        const sbn4::format_shape fs{10, 500, 0, 0, sbn4::radix_mode::exact};
        pl::format_plan fp;
        CHECK(pl::format_query(fs, nullptr, lim, fp).ok());
        stops("format_execute", [&] { (void)pl::format_execute(fp, e, reinterpret_cast<uint8_t *>(p) + 16, p); },
              [&] { (void)pl::format_execute(fp, e, reinterpret_cast<uint8_t *>(o), p); });
        std::vector<uint8_t> text(20000, '3');
        const sbn4::parse_shape ps{10, 20000, 0, 0};
        pl::parse_plan pp;
        CHECK(pl::parse_query(ps, nullptr, lim, pp).ok());
        stops("parse_execute", [&] { (void)pl::parse_execute(pp, e, reinterpret_cast<limb *>(text.data()), text.data()); },
              [&] { (void)pl::parse_execute(pp, e, o, text.data()); });
    }
}
#endif

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region reg;
    sbn4::region_options opt;
    opt.bytes = uint64_t(1) << 28;
    CHECK(reg.create(opt).ok());
    const sbn4::exec e = reg.exec();
    in_place_linear();
    overlapping_inputs(e);
#if SBN4_CHECKED
    illegal(e);
    std::printf("alias_gate: in place and overlapping inputs as apart; %u illegal overlaps stopped, %.2f s\n", deaths,
                gate::seconds() - t0);
#else
    std::printf("alias_gate: in place and overlapping inputs as apart (illegal overlaps: checked builds), %.2f s\n",
                gate::seconds() - t0);
#endif
    return gate::finish("alias_gate");
}
