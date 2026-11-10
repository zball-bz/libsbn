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
#pragma once
#include "ball/elem.hpp"
#include "cxx/integer.hpp"
#include <cstdint>
#include <utility>

namespace sbn4::cxx {

inline constexpr int64_t exact_prec = INT64_MAX;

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
    Ball &operator=(const Ball &o);
    Ball &operator=(Ball &&o) noexcept {
        std::swap(m_, o.m_), std::swap(e_, o.e_), std::swap(r_, o.r_), std::swap(p_, o.p_);
        return *this;
    }
    ~Ball() { block_free(m_); }
    // the midpoint's limbs the block holds (0: the shared zero)
    size_t capacity() const noexcept { return size_t(cap(m_)); }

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
Ball operator+(const Ball &a, const Ball &b);
Ball operator-(const Ball &a, const Ball &b);
Ball operator*(const Ball &a, const Ball &b);
Ball operator/(const Ball &a, const Ball &b);
Ball operator-(const Ball &a);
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

inline Ball &operator+=(Ball &a, const Ball &b) { return a = a + b; }
inline Ball &operator-=(Ball &a, const Ball &b) { return a = a - b; }
inline Ball &operator*=(Ball &a, const Ball &b) { return a = a * b; }
inline Ball &operator/=(Ball &a, const Ball &b) { return a = a / b; }

}  // namespace sbn4::cxx

namespace sbn4 {
using cxx::Ball;
}
