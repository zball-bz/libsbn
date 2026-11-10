// SPDX-License-Identifier: LGPL-3.0-or-later
// The axioms (tests/support/axioms.hpp; FLINT gr/test_ring.c's idea) on every public number type: sbn4::Integer (an exact
// ring with truncating division, square root, gcd, text), sbn4::Ball in exact arithmetic (exact elements, add / sub /
// mul at the ball layer's max_prec: every identity yes) and sbn4::Ball at p 2, 53, 64, 128, 300, 1000, 5000 (the ring,
// the field's division and square root, the elementary functions, pow, root, atan2 and the constants: identities
// must overlap). Random elements: Integer zero, small, 2^(64 k) (- 1), sparse, 1..40 limbs, sometimes 100..1200 limbs;
// balls zero (exact or with a radius), small integers, 1..40-limb midpoints at 2^e (|e| to 10^4 bits), exact or with a
// radius 2^-(p + d) relative (d -8..40), wider than the midpoint, or +inf. The ball ring also through the operators
// (refactor R3: the one-level proxy and compound assignment), exact and at p 2, 64, 300, 1000.
#include "cxx/ball.hpp"
#include "support/axioms.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

using axioms::ord;
using axioms::truth;
using sbn4::Ball;
using sbn4::Integer;
namespace bl = sbn4::ball;
using bl::limb;

std::string clip(std::string s) { return s.size() > 90 ? s.substr(0, 40) + "..." + s.substr(s.size() - 40) : s; }

struct integer_ctx {
    using T = Integer;
    const char *name() const { return "Integer"; }
    bool exact() const { return true; }
    T random(gate::rng &g) const {
        const unsigned k = unsigned(g.below(16));
        if (k == 0) return Integer(0);
        if (k == 1) return Integer((long long)g.below(201) - 100);
        std::vector<limb> d;
        const bool neg = g() & 1;
        if (k == 2 || k == 3) {   // 2^(64 j) or 2^(64 j) - 1
            const size_t j = 1 + g.below(4);
            if (k == 2) d.assign(j + 1, 0), d[j] = 1;
            else d.assign(j, ~limb(0));
            return Integer::from_limbs(d.data(), d.size(), neg);
        }
        const size_t n = k == 4 ? 100 + g.below(1100) : 1 + g.below(40);
        d.resize(n);
        for (auto &w : d) w = k == 5 ? (g() & g() & g() & g()) : g();   // (k 5: sparse bits)
        if (!d[n - 1]) d[n - 1] = 1;
        return Integer::from_limbs(d.data(), n, neg);
    }
    T from_int(int64_t v) const { return Integer((long long)v); }
    truth equal(const T &a, const T &b) const { return a == b ? truth::yes : truth::no; }
    void add(T &r, const T &a, const T &b) const { sbn4::cxx::add(r, a, b); }
    void sub(T &r, const T &a, const T &b) const { sbn4::cxx::sub(r, a, b); }
    void sub_exact(T &r, const T &a, const T &b) const { sbn4::cxx::sub(r, a, b); }
    void mul(T &r, const T &a, const T &b) const { sbn4::cxx::mul(r, a, b); }
    void neg(T &r, const T &a) const { r = -a; }
    std::string show(const T &a) const { return clip(sbn4::cxx::to_string(a, 16)) + " (" + std::to_string(a.size()) + " limbs)"; }
    bool finite(const T &) const { return true; }
    ord order(const T &a, const T &b) const { return ord(sbn4::cxx::cmp(a, b)); }
    sbn4::status divrem(T &q, T &r, const T &a, const T &b) const { return sbn4::cxx::divrem(q, r, a, b); }
    sbn4::status sqrt(T &s, const T &a) const { return sbn4::cxx::sqrt(s, a); }
    void gcd(T &g, const T &a, const T &b) const { sbn4::cxx::gcd(g, a, b); }
    bool is_zero(const T &a) const { return a.is_zero(); }
    int sign(const T &a) const { return a.sign(); }
    int cmpabs(const T &a, const T &b) const { return sbn4::cxx::cmpabs(a, b); }
    bool text(const T &a) const {   // (the base from a's low bits: 2..64)
        const unsigned base = 2 + unsigned((a.size() ? a.limbs()[0] : 0) % 63);
        Integer b;
        return sbn4::cxx::from_string(b, sbn4::cxx::to_string(a, base), base).ok() && b == a;
    }
};

// |x| < 2^top, >= 2^(top - 1) (x's midpoint nonzero)
int64_t top_bits(const Ball &x) {
    const bl::bx v = x.view();
    return 64 * v.m.e - __builtin_clzll(v.m.d[sbn4::fp::len(v.m.ns) - 1]);
}

// Balls; p = exact_prec: exact arithmetic (exact elements, the ring at max_prec)
struct ball_ctx {
    using T = Ball;
    int64_t p;
    char nm[32];
    explicit ball_ctx(int64_t prec) : p(prec) {
        if (p == sbn4::cxx::exact_prec) std::snprintf(nm, sizeof nm, "Ball (exact)");
        else std::snprintf(nm, sizeof nm, "Ball p %lld", (long long)p);
    }
    bool is_exact_ctx() const { return p == sbn4::cxx::exact_prec; }
    int64_t lp() const { return is_exact_ctx() ? bl::max_prec : p; }
    const char *name() const { return nm; }
    bool exact() const { return is_exact_ctx(); }
    Ball limbs_at(gate::rng &g, size_t n, int64_t e, bool full_top) const {
        std::vector<limb> d(n);
        for (auto &w : d) w = g();
        if (full_top) d[n - 1] |= limb(1) << 63;
        if (!d[n - 1]) d[n - 1] = 1;
        Ball x(Integer::from_limbs(d.data(), n, g() & 1), is_exact_ctx() ? sbn4::cxx::exact_prec : p);
        sbn4::cxx::mul_2exp(x, x, e);
        return x;
    }
    void radius(gate::rng &g, Ball &x, unsigned k) const {   // k: 0-3 exact, 4-7 relative, 8 wide, 9 wide or +inf
        if (is_exact_ctx() || k < 4 || !sbn4::fp::len(x.view().m.ns)) return;
        const int64_t t = top_bits(x);
        if (k < 8) x.add_error_2exp(t - p - (int64_t(g.below(48)) - 8));
        else if (k == 8 || g.below(4)) x.add_error_2exp(t + int64_t(g.below(3)));
        else x.add_error(bl::mag_inf());
    }
    T random(gate::rng &g) const {
        const unsigned k = unsigned(g.below(20));
        if (k == 0) return Ball(0LL);
        if (k == 1) {
            Ball z(0LL);
            if (!is_exact_ctx()) z.add_error_2exp(-int64_t(g.below(200)));
            return z;
        }
        if (k == 2) return Ball((long long)g.below(2001) - 1000);
        const size_t n = 1 + g.below(uint64_t(std::min<int64_t>(is_exact_ctx() ? 8 : p / 64 + 3, 40)));
        const int64_t e = k == 3 ? int64_t(g.below(20001)) - 10000 : int64_t(g.below(400)) - 200 - 64 * int64_t(n);
        Ball x = limbs_at(g, n, e, false);
        radius(g, x, unsigned(g.below(10)));
        return x;
    }
    // |x| in [2^(t - 1), 2^t), t in [lo, hi]
    T scaled(gate::rng &g, int64_t lo, int64_t hi, bool positive) const {
        const size_t n = 1 + g.below(uint64_t(std::min<int64_t>(p / 64 + 2, 20)));
        const int64_t t = lo + int64_t(g.below(uint64_t(hi - lo + 1)));
        Ball x = limbs_at(g, n, t - 64 * int64_t(n), true);
        if (positive && x.view().m.ns >> 63) x = -x;
        radius(g, x, unsigned(g.below(8)));   // (exact or relative: no wide radius)
        return x;
    }
    T moderate(gate::rng &g) const { return scaled(g, -20, 6, false); }
    T positive(gate::rng &g) const { return scaled(g, -20, 6, true); }
    T unit(gate::rng &g) const { return scaled(g, -20, 0, false); }
    T from_int(int64_t v) const { return Ball((long long)v); }
    void sub_exact(T &r, const T &a, const T &b) const { sbn4::cxx::sub(r, a, b, bl::max_prec); }
    void mul_exact(T &r, const T &a, const T &b) const { sbn4::cxx::mul(r, a, b, bl::max_prec); }
    truth equal(const T &a, const T &b) const {
        Ball d;
        sub_exact(d, a, b);   // (exact midpoints; the radius the sum of the two, rounded up)
        if (d.is_exact()) return sbn4::fp::len(d.view().m.ns) ? truth::no : truth::yes;
        return sbn4::cxx::contains_zero(d) ? truth::unknown : truth::no;
    }
    void add(T &r, const T &a, const T &b) const { sbn4::cxx::add(r, a, b, lp()); }
    void sub(T &r, const T &a, const T &b) const { sbn4::cxx::sub(r, a, b, lp()); }
    void mul(T &r, const T &a, const T &b) const { sbn4::cxx::mul(r, a, b, lp()); }
    void neg(T &r, const T &a) const { r = -a; }
    void mul_2exp(T &r, const T &a, int64_t e) const { sbn4::cxx::mul_2exp(r, a, e); }
    std::string show(const T &a) const {
        char b[160];
        std::snprintf(b, sizeof b, "[%.17g +- %.3g] (%llu limbs, e %lld, p %lld)", a.mid_double(), bl::mag_get_d(a.radius()),
                      (unsigned long long)sbn4::fp::len(a.view().m.ns), (long long)a.view().m.e, (long long)a.precision());
        return b;
    }
    bool finite(const T &a) const { return a.is_finite(); }
    ord order(const T &a, const T &b) const { return ord(int8_t(sbn4::cxx::cmp(a, b))); }
    bool exact_value(const T &a) const { return a.is_exact(); }
    // the larger side's top bit over the difference's radius, in bits (INT64_MIN: both midpoints zero)
    int64_t agreement(const T &a, const T &b) const {
        const bool za = !sbn4::fp::len(a.view().m.ns), zb = !sbn4::fp::len(b.view().m.ns);
        if (za && zb) return INT64_MIN;
        const int64_t t = za ? top_bits(b) : zb ? top_bits(a) : std::max(top_bits(a), top_bits(b));
        Ball d;
        sub_exact(d, a, b);
        return t - d.radius().e;
    }
};

// the inexact contexts add the field's division, square root and the elementary functions
struct ball_field_ctx : ball_ctx {
    using ball_ctx::ball_ctx;
    void div(T &r, const T &a, const T &b) const { sbn4::cxx::div(r, a, b, p); }
    void sqrt(T &r, const T &a) const { sbn4::cxx::sqrt(r, a, p); }
    void fn(T &r, bl::fn f, const T &a) const { sbn4::cxx::apply(r, f, a, p); }
    void pow(T &r, const T &a, const T &b) const { sbn4::cxx::pow(r, a, b, p); }
    void root(T &r, const T &a, uint64_t n) const { sbn4::cxx::root(r, a, n, p); }
    void atan2(T &r, const T &y, const T &x) const { sbn4::cxx::atan2(r, y, x, p); }
    T constant(bl::constant c) const { return Ball::constant(c, p); }
};

// The ring through the operators (refactor R3): r = a op b by the one-level proxy, r op= b where r is a (compound
// assignment), r = -a; the operators' precision is the smaller of the operands' (the elements' p, or none for exact
// ones: then exact)
struct ball_op_ctx : ball_ctx {
    explicit ball_op_ctx(int64_t prec) : ball_ctx(prec) {
        if (p == sbn4::cxx::exact_prec) std::snprintf(nm, sizeof nm, "Ball (exact, operators)");
        else std::snprintf(nm, sizeof nm, "Ball p %lld (operators)", (long long)p);
    }
    void add(T &r, const T &a, const T &b) const {
        if (&r == &a) r += b;
        else r = a + b;
    }
    void sub(T &r, const T &a, const T &b) const {
        if (&r == &a) r -= b;
        else r = a - b;
    }
    void mul(T &r, const T &a, const T &b) const {
        if (&r == &a) r *= b;
        else r = a * b;
    }
};

gate::rng G(0xa810c5);

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    uint64_t checks = 0;
    {
        integer_ctx R;
        axioms::run<integer_ctx> u{R, G};
        axioms::ring(u, slow ? 200 : 1500);
        axioms::report(u), checks += u.checks();
    }
    {
        ball_ctx R(sbn4::cxx::exact_prec);
        axioms::run<ball_ctx> u{R, G};
        axioms::ring(u, slow ? 200 : 1500);
        axioms::report(u), checks += u.checks();
    }
    for (int64_t p : {sbn4::cxx::exact_prec, int64_t(2), int64_t(64), int64_t(300), int64_t(1000)}) {
        ball_op_ctx R(p);
        axioms::run<ball_op_ctx> u{R, G};
        axioms::ring(u, slow ? 100 : 400);
        axioms::report(u), checks += u.checks();
    }
    for (int64_t p : {2, 53, 64, 128, 300, 1000, 5000}) {
        ball_field_ctx R(p);
        axioms::run<ball_field_ctx> u{R, G};
        const int k = p <= 300 ? 600 : p <= 1000 ? 250 : 100;
        axioms::ring(u, slow ? k / 4 : k);
        axioms::analytic(u, slow ? k / 4 : k);
        axioms::report(u), checks += u.checks();
        // tightness (exact inputs): a tenth of all identities at least p - 16 bits, every function identity's median at
        // least p - 8 (2026-11-06: radii below 2^-1000 read through a clamped double gave ~1070 bits at p 5000)
        const char *which = "";
        const int64_t q10 = axioms::agreement_at(u, 0.1), med = axioms::analytic_median(u, &which);
        std::printf("    tightness: 10 %% %lld bits, the least function median %lld (%s)\n", (long long)q10, (long long)med,
                    which);
        if (p >= 53) {
            CHECK_MSG(q10 >= p - 16, "%s: a tenth of the identities agree to %lld bits", R.name(), (long long)q10);
            CHECK_MSG(med >= p - 8, "%s: %s agrees to %lld bits (median)", R.name(), which, (long long)med);
        }
    }
    std::printf("cxx_axioms_gate: %llu checks, %.2f s\n", (unsigned long long)checks, gate::seconds() - t0);
    return gate::finish("cxx_axioms_gate");
}
