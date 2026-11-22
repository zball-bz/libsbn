// SPDX-License-Identifier: LGPL-3.0-or-later
// sbn4::Ball (cxx/ball.hpp): the ball layer's operations on mimalloc blocks, the operators' precision rule.
#include "cxx/ball.hpp"
#include "plan/fexp.hpp"
#include "plan/fhyp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/fpow.hpp"
#include "plan/ftrig.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    // too small, with no memory limit and the scope's team preserved, its frame from the heap (as Integer's run_planned)
    series::constant_plan q;
    const sbn4::exec *se = current_scope ? &current_scope->exec() : nullptr;
    const team_view tv = se ? se->team : team_view{};
    const uint32_t threads = tv.t ? tv.width : 1u;
    status st{code::insufficient, subject::memory_bytes, 0, 0, 0};
    if (se) {
        const uint64_t room = se->stack.room(1);
        st = ball::constant_prepare(c, p, series::series_limits{room ? room : 1, threads}, q);
    }
    const bool heap = !st.ok();
    if (heap) {
        st = ball::constant_prepare(c, p, series::series_limits{0, threads}, q);
        if (!st.ok()) resource_failed(st);
    }
    block *dst = prepare(r, q.limbs, nullptr, nullptr);
    fresh_guard g(r, dst);
    ball::bxr out{};
    if (heap) on_heap_frame(q.frame_bytes, [&](const sbn4::exec &e) { out = ball::constant_value(e, dst->d(), q); }, tv);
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
// Out-of-line cold paths for Ball operations: `out` never escapes the hot path (stays SROA'd in
// registers), no capturing lambdas or unwind landing pads exist on the hot path, and the cold
// path owns fresh_guard + run_cold_fallback + finish.
[[gnu::noinline, gnu::cold]] void run_bin_cold(
    status st, const scope *s, Ball &r, block *dst, int64_t p,
    const ball::bx &av, const ball::bx &bv, const ball::prepared &w, bool is_div) {
    fresh_guard g(r, dst);
    ball::bxr out{};
    if (w.q.how == ball::detail::run && st.c == code::insufficient) {
        const team_view tv = s ? s->exec().team : team_view{};
        const uint32_t threads = tv.t ? tv.width : 1u;
        plan::fp_plan fp{};
        const status qs = is_div
                              ? plan::fp_div_query(w.need, fp::len(bv.m.ns), plan::mul_limits{0, threads}, fp)
                              : plan::fp_mul_query(fp::mul_shape(av.m, bv.m, w.q.leps), false,
                                                   plan::mul_limits{0, threads}, fp);
        if (!qs.ok()) resource_failed(qs);
        if (!fp.frame_bytes) {
            frame none;
            const fp::fxr m = is_div ? plan::fp_div_execute(fp, sbn4::exec{none, tv}, dst->d(), av.m, bv.m)
                                     : plan::fp_mul_execute(fp, sbn4::exec{none, tv}, dst->d(), av.m, bv.m);
            out = ball::bxr{m, w.q.rad};
            g.keep();
            finish(r, dst, out, p);
            return;
        }
        if (void *buf = scratch_try_new(fp.frame_bytes)) {
            frame fr(buf, size_t(fp.frame_bytes));
            const fp::fxr m = is_div ? plan::fp_div_execute(fp, sbn4::exec{fr, tv}, dst->d(), av.m, bv.m)
                                     : plan::fp_mul_execute(fp, sbn4::exec{fr, tv}, dst->d(), av.m, bv.m);
            SBN4_UNPOISON(buf, size_t(fp.frame_bytes));
            scratch_free(buf);
            out = ball::bxr{m, w.q.rad};
            g.keep();
            finish(r, dst, out, p);
            return;
        }
    }
    struct ctx_t {
        const ball::bx &av, &bv;
        const ball::prepared &w;
        ball::bxr &out;
        limb *z;
        bool is_div;
    } ctx{av, bv, w, out, dst->d(), is_div};
    run_cold_fallback(
        st, s, &ctx,
        [](void *q, const sbn4::exec &e) -> status {
            auto *c = static_cast<ctx_t *>(q);
            return c->is_div ? ball::div(e, c->out, c->z, c->av, c->bv, c->w)
                             : ball::mul(e, c->out, c->z, c->av, c->bv, c->w);
        },
        nullptr);
    g.keep();
    finish(r, dst, out, p);
}
[[gnu::noinline, gnu::cold]] void run_sqrt_cold(
    status st, const scope *s, Ball &r, block *dst, int64_t p,
    const ball::bx &av, const ball::prepared &w) {
    fresh_guard g(r, dst);
    ball::bxr out{};
    if (w.q.how == ball::detail::run && st.c == code::insufficient) {
        const team_view tv = s ? s->exec().team : team_view{};
        const uint32_t threads = tv.t ? tv.width : 1u;
        plan::fp_plan fp{};
        const status qs = plan::fp_sqrt_query(w.need, fp::len(av.m.ns), plan::mul_limits{0, threads}, fp);
        if (!qs.ok()) resource_failed(qs);
        if (!fp.frame_bytes) {
            frame none;
            const fp::fxr m = plan::fp_sqrt_execute(fp, sbn4::exec{none, tv}, dst->d(), av.m);
            out = ball::bxr{m, w.q.rad};
            g.keep();
            finish(r, dst, out, p);
            return;
        }
        if (void *buf = scratch_try_new(fp.frame_bytes)) {
            frame fr(buf, size_t(fp.frame_bytes));
            const fp::fxr m = plan::fp_sqrt_execute(fp, sbn4::exec{fr, tv}, dst->d(), av.m);
            SBN4_UNPOISON(buf, size_t(fp.frame_bytes));
            scratch_free(buf);
            out = ball::bxr{m, w.q.rad};
            g.keep();
            finish(r, dst, out, p);
            return;
        }
    }
    struct ctx_t {
        const ball::bx &av;
        const ball::prepared &w;
        ball::bxr &out;
        limb *z;
    } ctx{av, w, out, dst->d()};
    run_cold_fallback(
        st, s, &ctx,
        [](void *q, const sbn4::exec &e) -> status {
            auto *c = static_cast<ctx_t *>(q);
            return ball::sqrt(e, c->out, c->z, c->av, c->w);
        },
        nullptr);
    g.keep();
    finish(r, dst, out, p);
}
uint64_t fn_preferred_bytes(ball::fn f, const ball::bx &av, int64_t need, uint32_t threads) noexcept {
    const plan::mul_limits lim{0, threads};
    switch (f) {
    case ball::fn::exp:
    case ball::fn::expm1: {
        plan::fp_exp_plan ep{};
        return plan::fp_exp_query(need, f == ball::fn::expm1, lim, ep).ok() ? ep.frame_bytes : 0;
    }
    case ball::fn::log:
    case ball::fn::log1p: {
        plan::fp_log_plan lp{};
        return plan::fp_log_query(need, f == ball::fn::log1p, lim, lp).ok() ? lp.frame_bytes : 0;
    }
    case ball::fn::sin:
    case ball::fn::cos:
    case ball::fn::tan:
    case ball::fn::atan:
    case ball::fn::asin:
    case ball::fn::acos: {
        const plan::fp_trig_fn tf = f == ball::fn::sin    ? plan::fp_trig_fn::sin
                                    : f == ball::fn::cos  ? plan::fp_trig_fn::cos
                                    : f == ball::fn::tan  ? plan::fp_trig_fn::tan
                                    : f == ball::fn::atan ? plan::fp_trig_fn::atan
                                    : f == ball::fn::asin ? plan::fp_trig_fn::asin
                                                          : plan::fp_trig_fn::acos;
        plan::fp_trig_plan tp{};
        return plan::fp_trig_query(need, tf, lim, tp).ok() ? tp.frame_bytes : 0;
    }
    case ball::fn::sinh:
    case ball::fn::cosh:
    case ball::fn::tanh:
    case ball::fn::asinh:
    case ball::fn::acosh:
    case ball::fn::atanh: {
        const plan::fp_hyp_fn hf = f == ball::fn::sinh    ? plan::fp_hyp_fn::sinh
                                   : f == ball::fn::cosh  ? plan::fp_hyp_fn::cosh
                                   : f == ball::fn::tanh  ? plan::fp_hyp_fn::tanh
                                   : f == ball::fn::asinh ? plan::fp_hyp_fn::asinh
                                   : f == ball::fn::acosh ? plan::fp_hyp_fn::acosh
                                                          : plan::fp_hyp_fn::atanh;
        plan::fp_hyp_plan hp{};
        return plan::fp_hyp_query(need, hf, lim, hp).ok() ? hp.frame_bytes : 0;
    }
    case ball::fn::cbrt: {
        plan::fp_plan cp{};
        return plan::fp_cbrt_query(need, fp::len(av.m.ns), lim, cp).ok() ? cp.frame_bytes : 0;
    }
    }
    return 0;
}
enum class elem_kind : uint8_t { fn, pow, root, atan2 };
[[gnu::noinline, gnu::cold]] void run_elem_cold(
    status st, const scope *s, Ball &r, block *dst, int64_t p, elem_kind kind,
    const ball::bx &av, const ball::bx *bv, uint64_t n, ball::fn f, const ball::fn_prepared &w) {
    fresh_guard g(r, dst);
    ball::bxr out{};
    struct ctx_t {
        elem_kind kind;
        const ball::bx &av;
        const ball::bx *bv;
        uint64_t n;
        ball::fn f;
        const ball::fn_prepared &w;
        ball::bxr &out;
        limb *z;
    } ctx{kind, av, bv, n, f, w, out, dst->d()};
    try {
        run_cold_fallback(
            st, s, &ctx,
            [](void *q, const sbn4::exec &e) -> status {
                auto *c = static_cast<ctx_t *>(q);
                switch (c->kind) {
                case elem_kind::fn: return ball::fn_call(e, c->out, c->z, c->av, c->w);
                case elem_kind::pow: return ball::pow(e, c->out, c->z, c->av, *c->bv, c->w);
                case elem_kind::root: return ball::root(e, c->out, c->z, c->av, c->n, c->w);
                default: return ball::atan2(e, c->out, c->z, c->av, *c->bv, c->w);
                }
            },
            [](void *q, uint32_t th) -> uint64_t {
                auto *c = static_cast<ctx_t *>(q);
                const plan::mul_limits lim{0, th};
                switch (c->kind) {
                case elem_kind::fn: return fn_preferred_bytes(c->f, c->av, c->w.need, th);
                case elem_kind::pow: {
                    plan::fp_pow_plan pp{};
                    return plan::fp_pow_query(c->w.need, c->bv->m, lim, pp).ok() ? pp.frame_bytes : 0;
                }
                case elem_kind::root: {
                    plan::fp_root_plan rp{};
                    return plan::fp_root_query(c->w.need, c->n, lim, rp).ok() ? rp.frame_bytes : 0;
                }
                default: {
                    plan::fp_trig_plan tp{};
                    return plan::fp_trig_query(c->w.need, plan::fp_trig_fn::atan2, lim, tp).ok() ? tp.frame_bytes : 0;
                }
                }
            });
    } catch (...) {
        if (dst == B::m(r)) {
            if (kind_of(dst) != kind::fixed) dst->ns = 0;
            B::e(r) = 0, B::r(r) = ball::mag_inf();
        }
        throw;
    }
    g.keep();
    finish(r, dst, out, p);
}
// No scope, above the inline range: the high product and the long divisor need a frame (straight to the plan);
// a full product with a short operand and a short divisor's quotient run on an empty frame first (the query would be extra).
[[gnu::noinline]] void run_bin_big(Ball &r, block *dst, int64_t p, const ball::bx &av, const ball::bx &bv,
                                   const ball::prepared &w, bool is_div) {
    const bool frameless = is_div ? fp::len(bv.m.ns) <= plan::fp_short_limbs
                                  : fp::len(av.m.ns) < w.need || fp::len(bv.m.ns) < w.need;
    if (!frameless)
        return run_bin_cold(status{code::insufficient, subject::memory_bytes, 0, 0, 0}, nullptr, r, dst, p, av, bv, w, is_div);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = is_div ? ball::div(e0, out, dst->d(), av, bv, w) : ball::mul(e0, out, dst->d(), av, bv, w);
    if (!st.ok()) [[unlikely]] return run_bin_cold(st, nullptr, r, dst, p, av, bv, w, is_div);
    finish(r, dst, out, p);
}
}  // namespace
void mul(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::mul_prepare(av, bv, p);
    block *dst = prepare(r, w.need, &a, &b);
    const scope *s = current_scope;
    if (!s && w.need > plan::fp_inline_max) [[unlikely]]
        return run_bin_big(r, dst, p, av, bv, w, false);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::mul(s ? s->exec() : e0, out, dst->d(), av, bv, w);
    if (!st.ok()) [[unlikely]] return run_bin_cold(st, s, r, dst, p, av, bv, w, false);
    finish(r, dst, out, p);
}
void div(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::div_prepare(av, bv, p);
    block *dst = prepare(r, w.need, &a, &b);
    const scope *s = current_scope;
    if (!s && w.need > plan::fp_inline_max) [[unlikely]]
        return run_bin_big(r, dst, p, av, bv, w, true);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::div(s ? s->exec() : e0, out, dst->d(), av, bv, w);
    if (!st.ok()) [[unlikely]] return run_bin_cold(st, s, r, dst, p, av, bv, w, true);
    finish(r, dst, out, p);
}
void sqrt(Ball &r, const Ball &a, int64_t p) {
    const ball::bx av = a.view();
    const ball::prepared w = ball::sqrt_prepare(av, p);
    block *dst = prepare(r, w.need, &a, nullptr);
    const scope *s = current_scope;
    if (!s && w.need > plan::fp_inline_max) [[unlikely]]
        return run_sqrt_cold(status{code::insufficient, subject::memory_bytes, 0, 0, 0}, nullptr, r, dst, p, av, w);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::sqrt(s ? s->exec() : e0, out, dst->d(), av, w);
    if (!st.ok()) [[unlikely]] return run_sqrt_cold(st, s, r, dst, p, av, w);
    finish(r, dst, out, p);
}
void pow(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::fn_prepared w = ball::pow_prepare(av, bv, p);
    block *dst = prepare(r, w.need, &a, &b);
    const scope *s = current_scope;
    if (!s && w.need > plan::fp_inline_max + 2) [[unlikely]]
        return run_elem_cold(status{code::insufficient, subject::memory_bytes, 0, 0, 0}, nullptr, r, dst, p,
                             elem_kind::pow, av, &bv, 0, ball::fn::exp, w);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::pow(s ? s->exec() : e0, out, dst->d(), av, bv, w);
    if (!st.ok()) [[unlikely]] return run_elem_cold(st, s, r, dst, p, elem_kind::pow, av, &bv, 0, ball::fn::exp, w);
    finish(r, dst, out, p);
}
void root(Ball &r, const Ball &a, uint64_t n, int64_t p) {
    const ball::bx av = a.view();
    const ball::fn_prepared w = ball::root_prepare(av, n, p);
    block *dst = prepare(r, w.need, &a, nullptr);
    const scope *s = current_scope;
    if (!s && n > 1 && w.need > plan::fp_inline_max + 2) [[unlikely]]
        return run_elem_cold(status{code::insufficient, subject::memory_bytes, 0, 0, 0}, nullptr, r, dst, p,
                             elem_kind::root, av, nullptr, n, ball::fn::exp, w);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::root(s ? s->exec() : e0, out, dst->d(), av, n, w);
    if (!st.ok()) [[unlikely]] return run_elem_cold(st, s, r, dst, p, elem_kind::root, av, nullptr, n, ball::fn::exp, w);
    finish(r, dst, out, p);
}
void atan2(Ball &r, const Ball &y, const Ball &x, int64_t p) {
    const ball::bx yv = y.view(), xv = x.view();
    const ball::fn_prepared w = ball::atan2_prepare(yv, xv, p);
    block *dst = prepare(r, w.need, &y, &x);
    const scope *s = current_scope;
    if (!s && w.need > plan::fp_inline_max + 2) [[unlikely]]
        return run_elem_cold(status{code::insufficient, subject::memory_bytes, 0, 0, 0}, nullptr, r, dst, p,
                             elem_kind::atan2, yv, &xv, 0, ball::fn::exp, w);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::atan2(s ? s->exec() : e0, out, dst->d(), yv, xv, w);
    if (!st.ok()) [[unlikely]] return run_elem_cold(st, s, r, dst, p, elem_kind::atan2, yv, &xv, 0, ball::fn::exp, w);
    finish(r, dst, out, p);
}
void apply(Ball &r, ball::fn f, const Ball &a, int64_t p) {
    const ball::bx av = a.view();
    const ball::fn_prepared w = ball::fn_prepare(f, av, p);
    block *dst = prepare(r, w.need, &a, nullptr);
    const scope *s = current_scope;
    if (!s && w.need > plan::fp_inline_max + 2) [[unlikely]]
        return run_elem_cold(status{code::insufficient, subject::memory_bytes, 0, 0, 0}, nullptr, r, dst, p,
                             elem_kind::fn, av, nullptr, 0, f, w);
    ball::bxr out{};
    frame none;
    const sbn4::exec e0{none, {}};
    const status st = ball::fn_call(s ? s->exec() : e0, out, dst->d(), av, w);
    if (!st.ok()) [[unlikely]] return run_elem_cold(st, s, r, dst, p, elem_kind::fn, av, nullptr, 0, f, w);
    finish(r, dst, out, p);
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

namespace {
[[gnu::noinline]] ball::tri cmp_large(const ball::bx &av, const ball::bx &bv, const ball::prepared &w) {
    ball::tri fast{};
    if (ball::try_cmp_fast(av, bv, fast)) return fast;
    constexpr int64_t stack_limbs = 256;
    if (w.need <= stack_limbs) {
        limb s[stack_limbs];
        const ball::bxr d = ball::sub(s, av, bv, w);
        return ball::sign(ball::bx{fp::fx{s, d.m.e, d.m.ns}, d.r});
    }
    const size_t n = size_t(w.need) + 1;
    const uint64_t bytes = uint64_t(n) * sizeof(limb);
    if (current_scope && current_scope->exec().stack.room(64) >= bytes) {
        frame &st = current_scope->exec().stack;
        frame_scope sc(st);
        limb *s = st.take<limb>(n);
        const ball::bxr d = ball::sub(s, av, bv, w);
        return ball::sign(ball::bx{fp::fx{s, d.m.e, d.m.ns}, d.r});
    }
    void *p = scratch_new(bytes);
    limb *s = static_cast<limb *>(p);
    const ball::bxr d = ball::sub(s, av, bv, w);
    const ball::tri res = ball::sign(ball::bx{fp::fx{s, d.m.e, d.m.ns}, d.r});
    SBN4_UNPOISON(p, size_t(bytes));
    scratch_free(p);
    return res;
}
}  // namespace

ball::tri cmp(const Ball &a, const Ball &b) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::sub_prepare(av, bv, ball::max_prec);
    if (w.q.how != ball::detail::none && w.need < ball::cmp_inline_limbs) [[likely]] {
        limb s[ball::cmp_inline_limbs];
        const ball::bxr d = ball::sub(s, av, bv, w);
        return ball::sign(ball::bx{fp::fx{s, d.m.e, d.m.ns}, d.r});
    }
    return cmp_large(av, bv, w);
}

// ---- operators ----
int64_t operator_precision(const Ball &a, const Ball &b, bool exact_op) {
    const int64_t p = a.precision() < b.precision() ? a.precision() : b.precision();
    if (p == exact_prec && !exact_op && a.is_exact() && b.is_exact()) exact_abort();
    return p;
}
void eval(Ball &r, op o, const Ball &a, const Ball &b) {
    const int64_t p = operator_precision(a, b, o != op::div);   // (before r, which may be a or b, changes)
    switch (o) {
    case op::add: add(r, a, b, layer_p(p)); break;
    case op::sub: sub(r, a, b, layer_p(p)); break;
    case op::mul: mul(r, a, b, layer_p(p)); break;
    default: div(r, a, b, layer_p(p)); break;
    }
    r.set_precision(p);
}
Ball make(op o, const Ball &a, const Ball &b) {
    Ball r;
    eval(r, o, a, b);
    return r;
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
