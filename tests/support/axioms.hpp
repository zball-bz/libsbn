// SPDX-License-Identifier: LGPL-3.0-or-later
// Axioms for every number type (FLINT gr/test_ring.c's idea; docs/design/flint-architecture.md 9, contract 08 "检查").
// A context C (gr's ctx: what the values do not carry, e.g. a ball's working precision) gives the type's operations and
// its equality: yes, no or unknown (balls that overlap). Each axiom computes both sides of an identity on random
// elements of the context; it fails on no, and on unknown where the context is exact (Integer, balls in exact
// arithmetic). The axioms of operations a context lacks are not instantiated (requires-expressions). Per context and
// axiom the counts are kept: an inexact context whose identities say unknown only because a side is +inf tests little,
// so the finite share is reported and bounded.
//
// C:  using T; const char *name(); bool exact(); T random(gate::rng &); T from_int(int64_t); truth equal(a, b);
//     add / sub / mul(T &r, const T &a, const T &b) (r may be a or b); neg(r, a); std::string show(a); bool finite(a)
//   optional (each a group of axioms): ord order(a, b); status divrem(q, r, a, b) (truncating); div(r, a, b) (a field's
//     division, with mul_exact(r, a, b) and exact_value(a): an exact quotient checked); sqrt(r, a); gcd(g, a, b); bool text(a) (a round trip through text); mul_2exp(r, a, e); the elementary
//     functions fn(r, f, a), pow(r, a, b), root(r, a, n), atan2(r, y, x), constant(c), moderate(rng) (|a| in [2^-20,
//     2^6)), positive(rng) (the same, > 0), unit(rng) (|a| < 1)
#pragma once
#include "ball/elem.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace axioms {

enum class truth : uint8_t { yes, no, unknown };
enum class ord : int8_t { lt = -1, eq = 0, gt = 1, unknown = 2 };

struct tally {
    const char *axiom = nullptr;
    uint64_t yes = 0, unknown = 0, finite_unknown = 0, no = 0;
    std::vector<int64_t> agree;   // (inexact contexts: the bits two overlapping finite sides agree to, inputs exact)
    bool analytic = false;        // (an identity of the elementary functions: well conditioned on its arguments)
};

// The q-quantile of agreements (bits; 0 for none)
inline int64_t quantile(std::vector<int64_t> v, double q) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[size_t(q * double(v.size() - 1))];
}

// The record of one context's run
template <class C> struct run {
    const C &R;
    gate::rng &rng;
    std::vector<tally> t;
    unsigned printed = 0;
    std::vector<int64_t> agree;   // (all axioms')
    bool in_analytic = false;

    run(const C &r, gate::rng &g) : R(r), rng(g) {}

    tally &of(const char *axiom) {
        for (auto &x : t)
            if (x.axiom == axiom) return x;
        tally x;
        x.axiom = axiom, x.analytic = in_analytic;
        t.push_back(x);
        return t.back();
    }
    // One verdict on the identity lhs = rhs (the inputs shown on a failure)
    template <class... X> void note(const char *axiom, const typename C::T &lhs, const typename C::T &rhs, const X &...in) {
        const truth v = R.equal(lhs, rhs);
        tally &x = of(axiom);
        if (v == truth::yes) ++x.yes;
        else if (v == truth::unknown) ++x.unknown, x.finite_unknown += R.finite(lhs) && R.finite(rhs);
        else ++x.no;
        if constexpr (sizeof...(in) > 0 && requires { R.agreement(lhs, rhs); R.exact_value(lhs); }) {
            if (v == truth::unknown && R.finite(lhs) && R.finite(rhs) && (R.exact_value(in) && ...)) {
                const int64_t b = R.agreement(lhs, rhs);
                if (b != INT64_MIN) agree.push_back(b), x.agree.push_back(b);
                if (const char *lo = std::getenv("AXIOMS_LOW"); lo && b != INT64_MIN && b < std::atoll(lo)) {
                    std::printf("  low agreement %lld: %s: %s\n  lhs = %s\n  rhs = %s\n", (long long)b, R.name(), axiom,
                                R.show(lhs).c_str(), R.show(rhs).c_str());
                    int i = 0;
                    ((std::printf("  in%d = %s\n", i++, R.show(in).c_str())), ...);
                }
            }
        }
        const bool bad = v == truth::no || (v == truth::unknown && R.exact());
        CHECK_MSG(!bad, "%s: %s: %s", R.name(), axiom, v == truth::no ? "not equal" : "unknown in an exact context");
        if (bad && printed < 8) {
            ++printed;
            std::printf("  lhs = %s\n  rhs = %s\n", R.show(lhs).c_str(), R.show(rhs).c_str());
            int i = 0;
            ((std::printf("  in%d = %s\n", i++, R.show(in).c_str())), ...);
        }
    }
    // A predicate that must hold (no identity to compare)
    void holds(const char *axiom, bool ok, const typename C::T &in) {
        tally &x = of(axiom);
        ok ? ++x.yes : ++x.no;
        CHECK_MSG(ok, "%s: %s", R.name(), axiom);
        if (!ok && printed < 8) ++printed, std::printf("  in = %s\n", R.show(in).c_str());
    }
    uint64_t checks() const {
        uint64_t n = 0;
        for (auto &x : t) n += x.yes + x.unknown + x.no;
        return n;
    }
};

// ---- the ring ----
template <class C> void ring(run<C> &u, int iters) {
    const C &R = u.R;
    using T = typename C::T;
    for (int i = 0; i < iters; ++i) {
        const T a = R.random(u.rng), b = R.random(u.rng), c = R.random(u.rng);
        T x, y, z;
        // equality, copies, swap
        u.note("equal: reflexive", a, a);
        T a2 = a;
        u.note("copy", a2, a);
        T s1 = a, s2 = b;
        std::swap(s1, s2);
        u.note("swap", s1, b), u.note("swap", s2, a);
        // zero, one, negation
        const T zero = R.from_int(0), one = R.from_int(1);
        R.add(x, a, zero), u.note("add: zero", x, a, a);
        R.mul(x, a, one), u.note("mul: one", x, a, a);
        R.mul(x, a, zero), u.note("mul: zero", x, zero, a);
        R.neg(x, a), R.neg(x, x), u.note("neg: involution", x, a, a);
        R.neg(x, a), R.add(x, a, x), u.note("add: inverse", x, zero, a);
        R.sub(x, a, a), u.note("sub: self", x, zero, a);
        // from integers
        const int64_t m = int64_t(u.rng() >> 33) - (int64_t(1) << 30), n = int64_t(u.rng() >> 33) - (int64_t(1) << 30);
        R.add(x, R.from_int(m), R.from_int(n)), u.note("from_int: add", x, R.from_int(m + n));
        R.mul(x, R.from_int(m), R.from_int(n)), u.note("from_int: mul", x, R.from_int(m * n));
        // add
        R.add(x, a, b), R.add(x, x, c), R.add(y, b, c), R.add(y, a, y), u.note("add: associative", x, y, a, b, c);
        R.add(x, a, b), R.add(y, b, a), u.note("add: commutative", x, y, a, b);
        // sub
        R.sub(x, a, b), R.neg(y, b), R.add(y, a, y), u.note("sub: equal neg add", x, y, a, b);
        R.sub(x, a, b), R.add(x, x, b), u.note("sub: then add", x, a, a, b);
        // mul
        R.mul(x, a, b), R.mul(x, x, c), R.mul(y, b, c), R.mul(y, a, y), u.note("mul: associative", x, y, a, b, c);
        R.mul(x, a, b), R.mul(y, b, a), u.note("mul: commutative", x, y, a, b);
        R.add(x, b, c), R.mul(x, a, x), R.mul(y, a, b), R.mul(z, a, c), R.add(y, y, z);
        u.note("mul: left distributive", x, y, a, b, c);
        R.add(x, a, b), R.mul(x, x, c), R.mul(y, a, c), R.mul(z, b, c), R.add(y, y, z);
        u.note("mul: right distributive", x, y, a, b, c);
        R.sub(x, a, b), R.mul(x, x, c), R.mul(y, a, c), R.mul(z, b, c), R.sub(y, y, z);
        u.note("mul: distributive over sub", x, y, a, b, c);
        R.mul(x, a, a), R.neg(y, a), R.mul(y, y, y), u.note("mul: (-a)^2 = a^2", x, y, a);
        // aliasing (gr_test_binary_op_aliasing's four cases) for add, sub, mul
        aliasing(u, a, b, "add: aliasing", [&](T &r, const T &p, const T &q) { R.add(r, p, q); });
        aliasing(u, a, b, "sub: aliasing", [&](T &r, const T &p, const T &q) { R.sub(r, p, q); });
        aliasing(u, a, b, "mul: aliasing", [&](T &r, const T &p, const T &q) { R.mul(r, p, q); });
        if constexpr (requires(T &r, int64_t e) { R.mul_2exp(r, a, e); }) {
            const int64_t e = int64_t(u.rng.below(400)) - 200;
            R.mul_2exp(x, a, e), R.mul_2exp(x, x, -e), u.note("mul_2exp: inverse", x, a, a);
            R.mul_2exp(x, a, 1), R.add(y, a, a), u.note("mul_2exp: doubling", x, y, a);
            R.mul_2exp(x, a, e), R.mul_2exp(y, b, e), R.add(x, x, y), R.add(z, a, b), R.mul_2exp(z, z, e);
            u.note("mul_2exp: distributive", x, z, a, b);
        }
        if constexpr (requires { R.order(a, b); }) order(u, a, b, c);
        if constexpr (requires(T &q, T &r) { R.divrem(q, r, a, b); }) euclid(u, a, b);
        if constexpr (requires(T &r) { R.div(r, a, b); }) field(u, a, b, c);
        if constexpr (requires(T &r) { R.gcd(r, a, b); }) gcds(u, a, b, c);
        if constexpr (requires { R.text(a); }) u.holds("text: round trip", R.text(a), a);
    }
}

// r = a op b with the target aliasing: r = a first, r = b first, b = a, r = a = b
template <class C, class Op>
void aliasing(run<C> &u, const typename C::T &a, const typename C::T &b, const char *axiom, Op &&op) {
    using T = typename C::T;
    T want, r = a;
    op(want, a, b);
    op(r, r, b), u.note(axiom, r, want, a, b);
    r = b, op(r, a, r), u.note(axiom, r, want, a, b);
    op(want, a, a);
    T x = a;
    op(r, x, x), u.note(axiom, r, want, a);
    op(x, x, x), u.note(axiom, x, want, a);
}

// orders: antisymmetric, consistent with the sign of the difference, transitive where known
template <class C> void order(run<C> &u, const typename C::T &a, const typename C::T &b, const typename C::T &c) {
    const C &R = u.R;
    typename C::T d;
    const ord ab = R.order(a, b), ba = R.order(b, a);
    const bool anti = ab == ord::unknown ? ba == ord::unknown : int(ba) == -int(ab);
    u.holds("order: antisymmetric", anti, a);
    R.sub_exact(d, a, b);
    const ord ds = R.order(d, R.from_int(0));
    u.holds("order: the difference's sign", ab == ord::unknown || ds == ord::unknown ? true : ab == ds, a);
    u.holds("order: reflexive", R.order(a, a) == ord::eq || (!R.exact() && R.order(a, a) == ord::unknown), a);
    u.holds("order: a strict order apart", ab == ord::unknown || ab == ord::eq || R.equal(a, b) == truth::no, a);
    u.holds("order: eq is equal", ab != ord::eq || R.equal(a, b) == truth::yes, a);
    const ord bc = R.order(b, c), ac = R.order(a, c);
    if (ab != ord::unknown && ab == bc && ab != ord::eq) u.holds("order: transitive", ac == ab, a);
}

// truncating division with remainder: a = q b + r, |r| < |b|, r = 0 or its sign a's; (a b) / b = a; a zero divisor:
// a domain status, the targets untouched
template <class C> void euclid(run<C> &u, const typename C::T &a, const typename C::T &b) {
    const C &R = u.R;
    using T = typename C::T;
    T q, r, x;
    if (R.is_zero(b)) {
        T q0 = R.from_int(5), r0 = R.from_int(7);
        const sbn4::status st = R.divrem(q0, r0, a, b);
        u.holds("divrem: zero divisor", !st.ok() && R.equal(q0, R.from_int(5)) == truth::yes &&
                                            R.equal(r0, R.from_int(7)) == truth::yes, a);
        return;
    }
    u.holds("divrem: status", R.divrem(q, r, a, b).ok(), a);
    R.mul(x, q, b), R.add(x, x, r), u.note("divrem: a = q b + r", x, a, a, b);
    u.holds("divrem: |r| < |b|", R.cmpabs(r, b) < 0, a);
    u.holds("divrem: sign of r", R.is_zero(r) || R.sign(r) == R.sign(a), a);
    R.mul(x, a, b);
    u.holds("divrem: exact", R.divrem(q, r, x, b).ok(), a);
    u.note("divrem: (a b) / b", q, a, a, b), u.note("divrem: (a b) % b", r, R.from_int(0), a, b);
    // aliasing: q = a, r = b (the procedural forms allow either target to be an input)
    T qa = a, rb = b, q2, r2;
    (void)R.divrem(q2, r2, a, b);
    u.holds("divrem: aliasing", R.divrem(qa, rb, qa, rb).ok(), a);
    u.note("divrem: aliasing", qa, q2, a, b), u.note("divrem: aliasing", rb, r2, a, b);
    // integral domain (b is not zero here)
    R.mul(x, a, b);
    u.holds("integral domain", !R.is_zero(x) || R.is_zero(a), a);
    if constexpr (requires(T &s) { R.sqrt(s, a); }) {
        T s, t;
        T m = a;
        if (R.sign(m) < 0) R.neg(m, m);
        u.holds("sqrt: status", R.sqrt(s, m).ok(), m);
        R.mul(t, s, s);
        u.holds("sqrt: s^2 <= a", R.cmpabs(t, m) <= 0, m);
        R.add(t, s, R.from_int(1)), R.mul(t, t, t);
        u.holds("sqrt: a < (s + 1)^2", R.cmpabs(m, t) < 0, m);
        R.mul(t, a, a);
        u.holds("sqrt: of a square", R.sqrt(s, t).ok(), a);
        T abs_a = m;
        u.note("sqrt: of a square", s, abs_a, a);
        if (!R.is_zero(a)) {
            T n = m, s0 = R.from_int(3);
            R.neg(n, n);
            u.holds("sqrt: negative", !R.sqrt(s0, n).ok() && R.equal(s0, R.from_int(3)) == truth::yes, a);
        }
    }
}

// gcd: divides both, symmetric, gcd(a, 0) = |a|, gcd(a + c b, b) = gcd(a, b), the cofactors coprime
template <class C> void gcds(run<C> &u, const typename C::T &a, const typename C::T &b, const typename C::T &c) {
    const C &R = u.R;
    using T = typename C::T;
    T g, h, x, q, r;
    R.gcd(g, a, b), R.gcd(h, b, a);
    u.note("gcd: symmetric", g, h, a, b);
    u.holds("gcd: nonnegative", R.sign(g) >= 0, a);
    if (!R.is_zero(g)) {
        (void)R.divrem(q, r, a, g), u.note("gcd: divides a", r, R.from_int(0), a, b);
        T qa = q;
        (void)R.divrem(q, r, b, g), u.note("gcd: divides b", r, R.from_int(0), a, b);
        R.gcd(x, qa, q), u.note("gcd: cofactors coprime", x, R.from_int(1), a, b);
    }
    R.gcd(x, a, R.from_int(0));
    T abs_a = a;
    if (R.sign(abs_a) < 0) R.neg(abs_a, abs_a);
    u.note("gcd: with zero", x, abs_a, a);
    R.mul(x, c, b), R.add(x, a, x), R.gcd(h, x, b), u.note("gcd: a + c b", h, g, a, b, c);
}

// a field's division: (a / b) b = a, (a b) / b = a, (a + c) / b = a / b + c / b, 1 / (1 / b) = b, aliasing
template <class C>
void field(run<C> &u, const typename C::T &a, const typename C::T &b, const typename C::T &c) {
    const C &R = u.R;
    using T = typename C::T;
    T x, y, z;
    R.div(x, a, b), R.mul(x, x, b), u.note("div: then mul", x, a, a, b);
    R.mul(x, a, b), R.div(x, x, b), u.note("div: mul then div", x, a, a, b);
    R.add(x, a, c), R.div(x, x, b), R.div(y, a, b), R.div(z, c, b), R.add(y, y, z);
    u.note("div: distributive", x, y, a, b, c);
    const T one = R.from_int(1);
    R.div(x, one, b), R.div(x, one, x), u.note("div: inverse involution", x, b, b);
    R.div(x, a, b), R.div(y, one, b), R.mul(y, a, y), u.note("div: as mul by the inverse", x, y, a, b);
    aliasing(u, a, b, "div: aliasing", [&](T &r, const T &p, const T &q) { R.div(r, p, q); });
    // a result that says it is exact is: multiplied back exactly it gives the input (a ball's own exact arithmetic)
    R.div(x, a, b);
    if (R.exact_value(x)) R.mul_exact(y, x, b), u.note("div: an exact quotient", y, a, a, b);
    if constexpr (requires(T &s) { R.sqrt(s, a); }) {
        T m = a;
        if (R.order(m, R.from_int(0)) == ord::lt) R.neg(m, m);
        R.sqrt(x, m), R.mul(x, x, x), u.note("sqrt: squared", x, m, m);
        R.sqrt(x, m);
        if (R.exact_value(x)) R.mul_exact(y, x, x), u.note("sqrt: an exact root", y, m, m);
        R.mul(x, a, a), R.sqrt(x, x), u.note("sqrt: of a square", x, m, a);
        T mb = b;   // (sqrt(|a|) sqrt(|b|) = sqrt(|a| |b|))
        if (R.order(mb, R.from_int(0)) == ord::lt) R.neg(mb, mb);
        R.sqrt(y, mb), R.sqrt(x, m), R.mul(x, x, y), R.mul(z, m, mb), R.sqrt(z, z);
        u.note("sqrt: multiplicative", x, z, m, mb);
    }
}

// ---- the elementary functions (balls; complex balls later the same) ----
template <class C> void analytic(run<C> &u, int iters) {
    const C &R = u.R;
    u.in_analytic = true;
    using T = typename C::T;
    using sbn4::ball::fn;
    const T one = R.from_int(1), two = R.from_int(2);
    T pi2;   // pi / 2
    R.mul_2exp(pi2, R.constant(sbn4::ball::constant::pi), -1);
    for (int i = 0; i < iters; ++i) {
        const T a = R.moderate(u.rng), b = R.moderate(u.rng), x = R.positive(u.rng), y = R.positive(u.rng),
                w = R.unit(u.rng);
        T p, q, r, s;
        auto f = [&](T &o, fn g, const T &v) { R.fn(o, g, v); };
        // exp, log
        R.add(p, a, b), f(p, fn::exp, p), f(q, fn::exp, a), f(r, fn::exp, b), R.mul(q, q, r);
        u.note("exp: of a sum", p, q, a, b);
        R.mul(p, x, y), f(p, fn::log, p), f(q, fn::log, x), f(r, fn::log, y), R.add(q, q, r);
        u.note("log: of a product", p, q, x, y);
        f(p, fn::log, x), f(p, fn::exp, p), u.note("exp: of log", p, x, x);
        f(p, fn::expm1, a), f(q, fn::exp, a), R.sub(q, q, one), u.note("expm1: exp - 1", p, q, a);
        f(p, fn::log1p, x), R.add(q, x, one), f(q, fn::log, q), u.note("log1p: log(1 + x)", p, q, x);
        // trig
        f(p, fn::sin, a), f(q, fn::cos, a), R.mul(p, p, p), R.mul(q, q, q), R.add(p, p, q);
        u.note("sin^2 + cos^2", p, one, a);
        R.mul_2exp(p, a, 1), f(p, fn::sin, p), f(q, fn::sin, a), f(r, fn::cos, a), R.mul(q, q, r), R.mul_2exp(q, q, 1);
        u.note("sin: double angle", p, q, a);
        f(p, fn::tan, w), f(q, fn::sin, w), f(r, fn::cos, w), R.div(q, q, r), u.note("tan: sin / cos", p, q, w);
        f(p, fn::sin, w), f(p, fn::asin, p), u.note("asin: of sin", p, w, w);
        f(p, fn::asin, w), f(q, fn::acos, w), R.add(p, p, q), u.note("asin + acos", p, pi2, w);
        f(p, fn::atan, a), R.atan2(q, a, one), u.note("atan: atan2(a, 1)", p, q, a);
        R.atan2(p, a, x), R.div(q, a, x), f(q, fn::atan, q), u.note("atan2: atan(y / x), x > 0", p, q, a, x);
        f(p, fn::atan, x), R.div(q, one, x), f(q, fn::atan, q), R.add(p, p, q), u.note("atan(x) + atan(1 / x)", p, pi2, x);
        // hyperbolic
        f(p, fn::cosh, a), f(q, fn::sinh, a), R.mul(p, p, p), R.mul(q, q, q), R.sub(p, p, q);
        u.note("cosh^2 - sinh^2", p, one, a);
        f(p, fn::tanh, a), f(q, fn::sinh, a), f(r, fn::cosh, a), R.div(q, q, r), u.note("tanh: sinh / cosh", p, q, a);
        f(p, fn::sinh, a), f(q, fn::exp, a), R.neg(r, a), f(r, fn::exp, r), R.sub(q, q, r), R.mul_2exp(q, q, -1);
        u.note("sinh: (e^a - e^-a) / 2", p, q, a);
        f(p, fn::sinh, w), f(p, fn::asinh, p), u.note("asinh: of sinh", p, w, w);
        f(p, fn::tanh, w), f(p, fn::atanh, p), u.note("atanh: of tanh", p, w, w);
        R.add(s, x, one), f(p, fn::acosh, s), f(p, fn::cosh, p), u.note("cosh: of acosh", p, s, s);
        // roots, powers
        f(p, fn::cbrt, a), R.mul(q, p, p), R.mul(q, q, p), u.note("cbrt: cubed", q, a, a);
        const uint64_t n = 2 + u.rng.below(9);
        R.root(p, x, n), R.pow(q, p, R.from_int(int64_t(n))), u.note("root: to the n", q, x, x);
        R.pow(p, x, a), f(q, fn::log, x), R.mul(q, q, a), f(q, fn::exp, q), u.note("pow: exp(y log x)", p, q, x, a);
        R.add(p, a, b), R.pow(p, x, p), R.pow(q, x, a), R.pow(r, x, b), R.mul(q, q, r);
        u.note("pow: exponent addition", p, q, x, a, b);
        R.pow(p, x, two), R.mul(q, x, x), u.note("pow: squared", p, q, x);
        T h;
        R.mul_2exp(h, one, -1);
        R.pow(p, x, h), R.sqrt(q, x), u.note("pow: one half", p, q, x);
    }
    // the constants against the functions
    T p;
    R.fn(p, fn::exp, one), u.note("constant e", p, R.constant(sbn4::ball::constant::e), one);
    R.fn(p, fn::log, two), u.note("constant log 2", p, R.constant(sbn4::ball::constant::log2), two);
    R.fn(p, fn::atan, one), R.mul_2exp(p, p, 2), u.note("constant pi", p, R.constant(sbn4::ball::constant::pi), one);
    u.in_analytic = false;
}

template <class C> int64_t agreement_at(const run<C> &u, double q) { return quantile(u.agree, q); }
// The least median agreement over the analytic identities with at least 8 cases (its axiom in *which)
template <class C> int64_t analytic_median(const run<C> &u, const char **which) {
    int64_t m = INT64_MAX;
    for (auto &x : u.t)
        if (x.analytic && x.agree.size() >= 8 && quantile(x.agree, 0.5) < m) m = quantile(x.agree, 0.5), *which = x.axiom;
    return m;
}

// One summary line per context (and a line per axiom with the AXIOMS_VERBOSE environment variable)
template <class C> void report(const run<C> &u) {
    uint64_t y = 0, k = 0, fk = 0, n = 0;
    for (auto &x : u.t) y += x.yes, k += x.unknown, fk += x.finite_unknown, n += x.no;
    std::printf("  %-22s %3zu axioms, %7llu checks: yes %llu, unknown %llu (both sides finite %llu), no %llu",
                u.R.name(), u.t.size(), (unsigned long long)(y + k + n), (unsigned long long)y, (unsigned long long)k,
                (unsigned long long)fk, (unsigned long long)n);
    if (!u.agree.empty())
        std::printf("; agreement (exact inputs) min %lld, 10 %% %lld, median %lld bits", (long long)agreement_at(u, 0),
                    (long long)agreement_at(u, 0.1), (long long)agreement_at(u, 0.5));
    std::printf("\n");
    if (std::getenv("AXIOMS_VERBOSE"))
        for (auto &x : u.t)
            std::printf("    %-34s yes %6llu unknown %6llu (finite %6llu) no %llu; agreement %zu cases, 10 %% %lld, median %lld\n",
                        x.axiom, (unsigned long long)x.yes, (unsigned long long)x.unknown,
                        (unsigned long long)x.finite_unknown, (unsigned long long)x.no, x.agree.size(),
                        (long long)quantile(x.agree, 0.1), (long long)quantile(x.agree, 0.5));
}

}  // namespace axioms
