// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Ball (cxx/ball.hpp): the ball layer's operations on mimalloc blocks, the operators' precision rule.
#include "cxx/ball.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace sbn4::cxx {

struct ball_access {
    static block *&m(Ball &x) noexcept { return x.m_; }
    static int64_t &e(Ball &x) noexcept { return x.e_; }
    static ball::mag &r(Ball &x) noexcept { return x.r_; }
    static int64_t &p(Ball &x) noexcept { return x.p_; }
    static const block *m(const Ball &x) noexcept { return x.m_; }
};
using B = ball_access;

namespace {

// The midpoint's block for a result of `need` limbs: r's own when it holds them and is neither input's (the ball layer
// writes z disjoint from its inputs); else a new one (need 0: the shared zero, nothing written)
block *prepare(Ball &r, int64_t need, const Ball *x, const Ball *y) {
    block *b = B::m(r);
    if (kind_of(b) != kind::fixed && cap(b) >= uint64_t(need) && (!x || b != B::m(*x)) && (!y || b != B::m(*y))) return b;
    return need > 0 ? block_new(uint64_t(need)) : zero_block();
}
// A result's new block (prepare's, not r's own) until finish takes it: freed when the library call between them throws
// (resource_failed, scratch_new; refactor R3: it leaked)
class fresh_guard {
    block *b_;

public:
    fresh_guard(Ball &r, block *dst) noexcept : b_(dst != B::m(r) ? dst : nullptr) {}
    fresh_guard(const fresh_guard &) = delete;
    fresh_guard &operator=(const fresh_guard &) = delete;
    ~fresh_guard() {
        if (b_) block_free(b_);
    }
    void keep() noexcept { b_ = nullptr; }
};
// r takes dst, the result's midpoint header and radius, precision p
void finish(Ball &r, block *dst, const ball::bxr &out, int64_t p) noexcept {
    if (kind_of(dst) != kind::fixed) dst->ns = out.m.ns;
    block *&m = B::m(r);
    if (dst != m) {
        block_free(m);
        m = dst;
    }
    B::e(r) = fp::len(out.m.ns) ? out.m.e : 0;
    B::r(r) = out.r;
    B::p(r) = p;
}
[[noreturn]] void exact_abort() noexcept {
    std::fprintf(stderr, "sbn4::Ball: an inexact operation of exact operands has no precision (contract 08: use the "
                         "procedural form with p)\n");
    std::abort();   // abort: precondition, every build (contract 08): an inexact operator has an operand with a precision
}
int64_t layer_p(int64_t p) noexcept { return layer_precision(p); }

}  // namespace

// ---- construction ----
Ball::Ball(long long v) : m_(zero_block()) {
    if (!v) return;
    m_ = block_new(1);
    m_->d()[0] = v < 0 ? 0ull - (unsigned long long)v : (unsigned long long)v;
    m_->ns = 1 | (v < 0 ? sign_bit : 0);
    e_ = 1;
}
Ball::Ball(double d) : m_(zero_block()) {
    if (std::isnan(d) || std::isinf(d)) {
        r_ = ball::mag_inf();
        return;
    }
    if (d == 0) return;
    int k = 0;
    const double f = std::frexp(std::fabs(d), &k);   // |d| = f 2^k
    const uint64_t M = uint64_t(std::ldexp(f, 53));   // |d| = M 2^(k - 53), exactly
    const int64_t t = int64_t(k) - 53, s = ((t % 64) + 64) % 64, g = (t - s) / 64;
    m_ = block_new(2);
    limb *x = m_->d();
    x[0] = M << s, x[1] = s ? M >> (64 - s) : 0;
    const uint64_t n = x[1] ? 2 : 1;
    m_->ns = n | (d < 0 ? sign_bit : 0);
    e_ = g + int64_t(n);
}
Ball::Ball(const Integer &x, int64_t p) : m_(zero_block()), p_(p) {
    const uint64_t n = x.size();
    if (!n) return;
    m_ = block_new(n);
    std::memcpy(m_->d(), x.limbs(), size_t(n) * 8);
    m_->ns = n | (x.negative() ? sign_bit : 0);
    e_ = int64_t(n);
}
Ball::Ball(const Ball &o) : m_(zero_block()), e_(o.e_), r_(o.r_), p_(o.p_) {
    const uint64_t n = len(o.m_);
    if (!n) return;
    m_ = block_new(n);
    std::memcpy(m_->d(), o.m_->d(), size_t(n) * 8);
    m_->ns = o.m_->ns;
}
Ball &Ball::operator=(const Ball &o) {
    if (this == &o) return *this;
    const uint64_t n = len(o.m_);
    block *dst = n && (kind_of(m_) == kind::fixed || cap(m_) < n) ? block_new(n) : m_;
    if (n) {
        std::memcpy(dst->d(), o.m_->d(), size_t(n) * 8);
        dst->ns = o.m_->ns;
    } else if (kind_of(dst) != kind::fixed) {
        dst->ns = 0;
    }
    if (dst != m_) block_free(m_), m_ = dst;
    e_ = o.e_, r_ = o.r_, p_ = o.p_;
    return *this;
}
Ball Ball::constant(ball::constant c, int64_t p) {
    Ball r;
    // the series plan once (62.5 KB): in a scope within its exec's room and width; without one, or where the region is
    // too small, with no memory limit and the caller alone, its frame from the heap (as Integer's run_planned)
    series::constant_plan q;
    const sbn4::exec *se = current_scope ? &current_scope->exec() : nullptr;
    status st{code::insufficient, subject::memory_bytes, 0, 0, 0};
    if (se) {
        const uint64_t room = se->stack.room(1);
        st = ball::constant_prepare(c, p, series::series_limits{room ? room : 1, se->team.t ? se->team.width : 1u}, q);
    }
    const bool heap = !st.ok();
    if (heap) {
        st = ball::constant_prepare(c, p, series::series_limits{0, 1}, q);
        if (!st.ok()) resource_failed(st);
    }
    block *dst = prepare(r, q.limbs, nullptr, nullptr);
    fresh_guard g(r, dst);
    ball::bxr out{};
    if (heap) on_heap_frame(q.frame_bytes, [&](const sbn4::exec &e) { out = ball::constant_value(e, dst->d(), q); });
    else out = ball::constant_value(*se, dst->d(), q);
    g.keep();
    finish(r, dst, out, p);
    return r;
}
double Ball::mid_double() const noexcept {
    const uint64_t n = len(m_);
    if (!n) return 0;
    double v = double(m_->d()[n - 1]);
    if (n >= 2) v += std::ldexp(double(m_->d()[n - 2]), -64);
    v = std::ldexp(v, int(64 * (e_ - 1)));
    return neg(m_) ? -v : v;
}

// ---- operations at p: the ball layer's prepared forms (one plan for the need and the run) ----
void add(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::add_prepare(av, bv, p);
    block *dst = prepare(r, w.need, &a, &b);
    const ball::bxr out = ball::add(dst->d(), av, bv, w);
    finish(r, dst, out, p);
}
void sub(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::sub_prepare(av, bv, p);
    block *dst = prepare(r, w.need, &a, &b);
    const ball::bxr out = ball::sub(dst->d(), av, bv, w);
    finish(r, dst, out, p);
}
namespace {
// r = the run of a prepared plan of `need` limbs into r's block or a new one; run_call(e, out, z) -> status. A resource
// failure (std::bad_alloc) leaves r as it was, except where the run may have written r's own block first (twice): the
// ball layer's functions that run their fp function twice (elem.cpp run_estimated: fn_call, atan2, pow, root) may
// write z on the first run and then return the second's insufficient status (refactor R3: found by cxx_boundary_gate),
// so there r becomes [0 +- inf] (a valid ball, every value in it), its precision kept. (The basic operations run one fp
// operation, which leaves z untouched when it fails.)
template <class Run>
void run_into(Ball &r, int64_t need, const Ball *x, const Ball *y, int64_t p, bool twice, Run &&run_call) {
    block *dst = prepare(r, need, x, y);
    fresh_guard g(r, dst);
    ball::bxr out{};
    limb *z = dst->d();
    try {
        run([&](const sbn4::exec &e) { return run_call(e, out, z); });
    } catch (...) {
        if (twice && dst == B::m(r)) {
            dst->ns = 0;
            B::e(r) = 0, B::r(r) = ball::mag_inf();
        }
        throw;
    }
    g.keep();
    finish(r, dst, out, p);
}
}  // namespace
void mul(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::mul_prepare(av, bv, p);
    run_into(r, w.need, &a, &b, p, false, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::mul(e, out, z, av, bv, w); });
}
void div(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::div_prepare(av, bv, p);
    run_into(r, w.need, &a, &b, p, false, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::div(e, out, z, av, bv, w); });
}
void sqrt(Ball &r, const Ball &a, int64_t p) {
    const ball::bx av = a.view();
    const ball::prepared w = ball::sqrt_prepare(av, p);
    run_into(r, w.need, &a, nullptr, p, false, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::sqrt(e, out, z, av, w); });
}
void pow(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::fn_prepared w = ball::pow_prepare(av, bv, p);
    run_into(r, w.need, &a, &b, p, true, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::pow(e, out, z, av, bv, w); });
}
void root(Ball &r, const Ball &a, uint64_t n, int64_t p) {
    const ball::bx av = a.view();
    const ball::fn_prepared w = ball::root_prepare(av, n, p);
    run_into(r, w.need, &a, nullptr, p, true, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::root(e, out, z, av, n, w); });
}
void atan2(Ball &r, const Ball &y, const Ball &x, int64_t p) {
    const ball::bx yv = y.view(), xv = x.view();
    const ball::fn_prepared w = ball::atan2_prepare(yv, xv, p);
    run_into(r, w.need, &y, &x, p, true, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::atan2(e, out, z, yv, xv, w); });
}
void apply(Ball &r, ball::fn f, const Ball &a, int64_t p) {
    const ball::bx av = a.view();
    const ball::fn_prepared w = ball::fn_prepare(f, av, p);
    run_into(r, w.need, &a, nullptr, p, true, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::fn_call(e, out, z, av, w); });
}
void mul_2exp(Ball &r, const Ball &a, int64_t e) {
    const block *am = B::m(a);
    const uint64_t n = len(am);
    const ball::mag rr = ball::mag_mul_2exp(a.radius(), e);
    const int64_t pa = a.precision();
    if (!n) {
        block *&m = B::m(r);
        block_free(m), m = zero_block();
        B::e(r) = 0, B::r(r) = rr, B::p(r) = pa;
        return;
    }
    const int64_t q = e >> 6, s = e & 63;   // e = 64 q + s, s in [0, 64)
    const limb top = s ? am->d()[n - 1] >> (64 - s) : 0;
    const uint64_t nn = n + (top ? 1 : 0);
    const __int128 ne = __int128(a.view().m.e) + q + (top ? 1 : 0);
    if (ne > fp::max_exponent || ne < -fp::max_exponent) {   // beyond the format
        const ball::mag big = ne > 0 ? ball::mag_inf() : ball::mag_mul_2exp(ball::mag_add(ball::detail::mag_of(a.view().m), a.radius()), e);
        block *&m = B::m(r);
        block_free(m), m = zero_block();
        B::e(r) = 0, B::r(r) = big, B::p(r) = pa;
        return;
    }
    block *m = B::m(r);
    block *dst = kind_of(m) != kind::fixed && cap(m) >= nn ? m : block_new(nn);   // (in place from the top down: r = a)
    const limb *x = am->d();
    limb *z = dst->d();
    if (!s) {
        if (z != x) std::memmove(z, x, size_t(n) * 8);
    } else {
        if (top) z[n] = top;
        for (uint64_t i = n - 1; i > 0; --i) z[i] = (x[i] << s) | (x[i - 1] >> (64 - s));
        z[0] = x[0] << s;
    }
    dst->ns = nn | (am->ns & sign_bit);
    if (dst != m) block_free(m), B::m(r) = dst;
    B::e(r) = int64_t(ne), B::r(r) = rr, B::p(r) = pa;
}

ball::tri cmp(const Ball &a, const Ball &b) {   // (ball::cmp by the prepared difference: one plan)
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::sub_prepare(av, bv, ball::max_prec);
    std::vector<limb> s(size_t(w.need) + 1);
    const ball::bxr d = ball::sub(s.data(), av, bv, w);
    return ball::sign(ball::bx{fp::fx{s.data(), d.m.e, d.m.ns}, d.r});
}

// ---- operators ----
int64_t operator_precision(const Ball &a, const Ball &b, bool exact_op) {
    const int64_t p = a.precision() < b.precision() ? a.precision() : b.precision();
    if (p == exact_prec && !exact_op && a.is_exact() && b.is_exact()) exact_abort();
    return p;
}
Ball operator+(const Ball &a, const Ball &b) {
    const int64_t p = operator_precision(a, b, true);
    Ball r;
    add(r, a, b, layer_p(p));
    return r.set_precision(p), r;
}
Ball operator-(const Ball &a, const Ball &b) {
    const int64_t p = operator_precision(a, b, true);
    Ball r;
    sub(r, a, b, layer_p(p));
    return r.set_precision(p), r;
}
Ball operator*(const Ball &a, const Ball &b) {
    const int64_t p = operator_precision(a, b, true);
    Ball r;
    mul(r, a, b, layer_p(p));
    return r.set_precision(p), r;
}
Ball operator/(const Ball &a, const Ball &b) {
    const int64_t p = operator_precision(a, b, false);
    Ball r;
    div(r, a, b, layer_p(p));
    return r.set_precision(p), r;
}
Ball operator-(const Ball &a) {
    Ball r(a);
    block *&m = B::m(r);
    if (len(m)) m->ns ^= sign_bit;
    return r;
}
Ball sqrt(const Ball &a) {
    Ball r;
    const int64_t p = operator_precision(a, a, false);
    sqrt(r, a, layer_p(p));
    return r.set_precision(p), r;
}
Ball pow(const Ball &a, const Ball &b) {
    Ball r;
    const int64_t p = operator_precision(a, b, false);
    pow(r, a, b, layer_p(p));
    return r.set_precision(p), r;
}
Ball root(const Ball &a, uint64_t n) {
    Ball r;
    const int64_t p = operator_precision(a, a, false);
    root(r, a, n, layer_p(p));
    return r.set_precision(p), r;
}
Ball atan2(const Ball &y, const Ball &x) {
    Ball r;
    const int64_t p = operator_precision(y, x, false);
    atan2(r, y, x, layer_p(p));
    return r.set_precision(p), r;
}

}  // namespace sbn4::cxx
