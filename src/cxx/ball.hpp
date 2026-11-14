// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Ball (contract 08 v5, contract 04 "ball"): a real ball [m +- r] as a C++ value: the midpoint's limbs in a block
// (cxx/block.hpp, mimalloc), its limb exponent, the radius (ball/mag.hpp) and a precision in bits (exact_prec: an exact
// value given no precision, e.g. from an integer or a double). The operations are ball/ball.hpp's and ball/elem.hpp's.
// Precision (contract 08 "Ball 的精度"): the procedural forms take p; an operator takes the smaller of its operands'
// precisions (exact ones do not count; the more precise operand is trimmed to the less precise one's error 2^-31 by the
// ball layer's midpoint trim); with every operand exact, add, sub, mul and neg are exact and any other operation aborts
// (every build: use the procedural form with a p); a ball with a radius but no precision (add_error) counts by its radius.
// Balls never fail mathematically (contract 04: a divisor containing 0, a
// domain edge, a result beyond the format: radius +inf); resource failures throw std::bad_alloc.
// Evaluation (refactor R3, as Integer's: cxx/integer.hpp): the operators +, -, *, / on two lvalues return a one-level
// proxy, so c = a op b is the procedural op(c, a, b, p) at the operators' precision (no allocation when c's block holds
// the result and is neither operand's) and a construction allocates once; a proxy does not nest (as an operand it first
// becomes a value, then an rvalue); auto x = a + b is a proxy: a and b must outlive its use. Compound assignment a op= b
// is op(a, a, b, p). The ball layer writes a result apart from its inputs (ball/ball.hpp), so a target that is an
// operand (a op= b, a = a op b, an expiring operand) takes a new block of the need and frees its old one; negation of
// an expiring value is in place. Each call plans once (the ball layer's prepared forms) for its need and its run.
#pragma once
#include "ball/elem.hpp"
#include "cxx/integer.hpp"
#include <cstdint>
#include <utility>

namespace sbn4::cxx {

inline constexpr int64_t exact_prec = INT64_MAX;

class Ball;
// The one-level proxy of a op b (add, sub, mul, div) on two lvalue balls
template <op O> struct ball_expr {
    const Ball &a, &b;
};
// r = a op b at the operators' precision (r may be a or b; an inexact operation of exact operands aborts)
void eval(Ball &r, op o, const Ball &a, const Ball &b);
// a op b as a new value (one block of its need)
Ball make(op o, const Ball &a, const Ball &b);

class Ball {
    block *m_;          // the midpoint's limbs; ns: sign | length (the shared zero: 0)
    int64_t e_ = 0;     // the midpoint's limb exponent
    ball::mag r_ = ball::mag_zero();
    int64_t p_ = exact_prec;
    friend struct ball_access;

public:
    Ball() noexcept : m_(zero_block()) {}
    Ball(long long v);
    Ball(int v) : Ball((long long)v) {}
    Ball(long v) : Ball((long long)v) {}
    Ball(double d);   // exact (NaN or an infinity: [0 +- inf])
    explicit Ball(const Integer &x, int64_t p = exact_prec);
    Ball(const Ball &o);
    Ball(Ball &&o) noexcept : m_(o.m_), e_(o.e_), r_(o.r_), p_(o.p_) { o.m_ = zero_block(); }
    template <op O> Ball(const ball_expr<O> &x) : Ball(make(O, x.a, x.b)) {}
    Ball &operator=(const Ball &o);
    Ball &operator=(Ball &&o) noexcept {
        std::swap(m_, o.m_), std::swap(e_, o.e_), std::swap(r_, o.r_), std::swap(p_, o.p_);
        return *this;
    }
    template <op O> Ball &operator=(const ball_expr<O> &x) {
        eval(*this, O, x.a, x.b);
        return *this;
    }
    ~Ball() { block_free(m_); }
    // the midpoint's limbs the block holds (0: the shared zero)
    size_t capacity() const noexcept { return size_t(cap(m_)); }

    Ball &operator+=(const Ball &o) { return eval(*this, op::add, *this, o), *this; }
    Ball &operator-=(const Ball &o) { return eval(*this, op::sub, *this, o), *this; }
    Ball &operator*=(const Ball &o) { return eval(*this, op::mul, *this, o), *this; }
    Ball &operator/=(const Ball &o) { return eval(*this, op::div, *this, o), *this; }
    // -x in place (exact)
    void negate() noexcept {
        if (len(m_)) m_->ns ^= sign_bit;
    }

    // A constant at precision p (ball/elem.hpp constant_value)
    static Ball constant(ball::constant c, int64_t p);

    int64_t precision() const noexcept { return p_; }
    Ball &set_precision(int64_t p) noexcept { return p_ = p, *this; }
    // The radius plus e (rounded up; e.g. a bound of a truncation or of a sum of doubles); the precision stays
    Ball &add_error(const ball::mag &e) noexcept { return r_ = ball::mag_add(r_, e), *this; }
    Ball &add_error_2exp(int64_t e) noexcept { return add_error(ball::mag_pow2(e)); }
    const ball::mag &radius() const noexcept { return r_; }
    bool is_exact() const noexcept { return ball::mag_is_zero(r_); }
    bool is_finite() const noexcept { return ball::mag_is_finite(r_); }
    // The ball layer's view: the midpoint as an fp value and the radius
    ball::bx view() const noexcept { return ball::bx{fp::fx{m_->d(), e_, m_->ns}, r_}; }
    // The midpoint (to the nearest double, truncated: a reading, not a bound)
    double mid_double() const noexcept;
};

// r = a op b at precision p (r may be a or b)
void add(Ball &r, const Ball &a, const Ball &b, int64_t p);
void sub(Ball &r, const Ball &a, const Ball &b, int64_t p);
void mul(Ball &r, const Ball &a, const Ball &b, int64_t p);
void div(Ball &r, const Ball &a, const Ball &b, int64_t p);
void sqrt(Ball &r, const Ball &a, int64_t p);
void pow(Ball &r, const Ball &a, const Ball &b, int64_t p);
void root(Ball &r, const Ball &a, uint64_t n, int64_t p);
void atan2(Ball &r, const Ball &y, const Ball &x, int64_t p);
// r = f(a) at precision p (ball/elem.hpp's functions)
void apply(Ball &r, ball::fn f, const Ball &a, int64_t p);
// r = a 2^e exactly (the midpoint's limbs shifted, the radius scaled; r may be a). Beyond the format: above, +inf radius;
// below, a zero midpoint with the radius |a| 2^e. The precision is a's.
void mul_2exp(Ball &r, const Ball &a, int64_t e);

// Three-valued comparisons (ball/ball.hpp: lt, gt, eq for the same exact value, unknown)
ball::tri cmp(const Ball &a, const Ball &b);
inline ball::tri sign(const Ball &a) noexcept { return ball::sign(a.view()); }
inline bool contains_zero(const Ball &a) noexcept { return ball::contains_zero(a.view()); }

// The operators' precision: the smaller of the operands' (exact_prec where neither has one); an inexact operation of exact
// operands (radius 0, no precision) aborts. A ball with a radius and no precision (add_error on an exact value) works to
// what its radius allows.
int64_t operator_precision(const Ball &a, const Ball &b, bool exact_op);
// the ball layer's p for an operator's precision (none: as fine as it goes, the radius bounding the work)
constexpr int64_t layer_precision(int64_t p) noexcept { return p == exact_prec ? ball::max_prec : p; }
// Two lvalues: the proxy
inline ball_expr<op::add> operator+(const Ball &a, const Ball &b) noexcept { return {a, b}; }
inline ball_expr<op::sub> operator-(const Ball &a, const Ball &b) noexcept { return {a, b}; }
inline ball_expr<op::mul> operator*(const Ball &a, const Ball &b) noexcept { return {a, b}; }
inline ball_expr<op::div> operator/(const Ball &a, const Ball &b) noexcept { return {a, b}; }
// An expiring operand: the result in its object (a new block of the need: the ball layer writes apart from its inputs)
#define SBN4_CXX_BALL_RVALUE(sym, o)                                                                                    \
    inline Ball operator sym(Ball &&a, const Ball &b) { return eval(a, o, a, b), std::move(a); }                        \
    inline Ball operator sym(const Ball &a, Ball &&b) { return eval(b, o, a, b), std::move(b); }                        \
    inline Ball operator sym(Ball &&a, Ball &&b) { return eval(a, o, a, b), std::move(a); }
SBN4_CXX_BALL_RVALUE(+, op::add)
SBN4_CXX_BALL_RVALUE(-, op::sub)
SBN4_CXX_BALL_RVALUE(*, op::mul)
SBN4_CXX_BALL_RVALUE(/, op::div)
#undef SBN4_CXX_BALL_RVALUE
Ball operator-(const Ball &a);
inline Ball operator-(Ball &&a) noexcept {
    a.negate();
    return std::move(a);
}
Ball sqrt(const Ball &a);
Ball pow(const Ball &a, const Ball &b);
Ball root(const Ball &a, uint64_t n);
Ball atan2(const Ball &y, const Ball &x);
#define SBN4_CXX_BALL_FN(name)                                                                                          \
    inline Ball name(const Ball &a) {                                                                                   \
        Ball r;                                                                                                         \
        const int64_t p = operator_precision(a, a, false);                                                              \
        apply(r, ball::fn::name, a, layer_precision(p));                                                                \
        return r.set_precision(p), r;                                                                                   \
    }
SBN4_CXX_BALL_FN(exp)
SBN4_CXX_BALL_FN(expm1)
SBN4_CXX_BALL_FN(log)
SBN4_CXX_BALL_FN(log1p)
SBN4_CXX_BALL_FN(sin)
SBN4_CXX_BALL_FN(cos)
SBN4_CXX_BALL_FN(tan)
SBN4_CXX_BALL_FN(atan)
SBN4_CXX_BALL_FN(asin)
SBN4_CXX_BALL_FN(acos)
SBN4_CXX_BALL_FN(sinh)
SBN4_CXX_BALL_FN(cosh)
SBN4_CXX_BALL_FN(tanh)
SBN4_CXX_BALL_FN(asinh)
SBN4_CXX_BALL_FN(acosh)
SBN4_CXX_BALL_FN(atanh)
SBN4_CXX_BALL_FN(cbrt)
#undef SBN4_CXX_BALL_FN

}  // namespace sbn4::cxx

namespace sbn4 {
using cxx::Ball;
}
