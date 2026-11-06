// SPDX-License-Identifier: LGPL-3.0-or-later
// sinh, cosh, tanh, asinh, acosh, atanh (plan/fhyp.hpp; docs/proofs/fp-hyp.md sections 2-7): the pieces exp, expm1, log,
// log1p, div, inv, sqrt and mul through their calls (the S kernels inline, the plans above), each at k + 1 .. k + 4 limbs
// (the quote takes the largest over those sizes), the operands of divisions, roots and products fitted to exactly N = k
// + 3 limbs (their top limbs, zeros below), so every piece runs a shape the query quoted.
#include "plan/fhyp.hpp"
#include "common/check.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

namespace {

using fp::fx;
using fp::fxr;
using fp::limb;

constexpr int64_t GUARD = 3;   // the relative intermediates' limbs past k: N = k + GUARD (section 2)
constexpr int NBUF = 7;        // the own buffers, N + 8 limbs each
static_assert(fp_hyp_basis_k(0) == GUARD + 1, "fp hyperbolic: the basis's limbs cover the pieces' k + 1 .. k + 4");

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}
status size_limit(int64_t k, int64_t lim) noexcept { return status{code::unsupported, subject::size_limit, 0, uint64_t(k), uint64_t(lim)}; }
uint64_t own_bytes(int64_t k) noexcept { return uint64_t(NBUF) * take_bytes(uint64_t(k + GUARD + 8) * 8); }

// ---- fixed-point helpers on fx values ----
constexpr limb one_limb = 1, two_limb = 2;
constexpr fx ONE{&one_limb, 1, 1}, TWO{&two_limb, 1, 1};
fx mag(const fx &a) noexcept { return fx{a.d, a.e, a.ns & ~fp::sign_bit}; }
// dst (n limbs) = a's top n limbs, zeros below where a is shorter: the value a truncated to n limbs (relative B^-(n - 1))
fx fit(limb *dst, const fx &a, int64_t n) noexcept {
    const int64_t na = fp::len(a.ns), m = std::min(na, n);
    for (int64_t i = 0; i < n - m; ++i) dst[i] = 0;
    std::memmove(dst + (n - m), a.d + (na - m), size_t(m) * 8);   // (dst may be a's own limbs)
    return fx{dst, a.e, uint64_t(n) | (a.ns & fp::sign_bit)};
}
fx of(limb *z, const fxr &r) noexcept { return fx{z, r.e, r.ns}; }
// z = a + b, a - b (sub) dropping the limbs below the grid g (a, b >= 0; a - b >= 0): exact above it
fx addg(limb *z, const fx &a, const fx &b, int64_t g, bool sub = false) noexcept {
    const fxr r = sub ? sbn4_fp_sub(z, &a, &b, 64 * g + 1) : sbn4_fp_add(z, &a, &b, 64 * g + 1);
    return of(z, r);
}
// a + b, both positive, to n limbs relative (the grid n + 1 below the larger top, then fitted)
fx addn(limb *z, limb *t, const fx &a, const fx &b, int64_t n) noexcept {
    const int64_t top = std::max(a.e, b.e) + 1;
    return fit(t, addg(z, a, b, top - n - 1), n);
}
// z on grid L2 from S (S's limbs from L2 up; half: S / 2), at most k limbs (above: B^k - 1), the sign
fxr cut_grid(limb *z, const fx &S, int64_t L2, int64_t k, bool neg, bool half) noexcept {
    const int64_t n = fp::len(S.ns), g0 = S.e - n;
    auto at = [&](int64_t p) -> limb {
        const int64_t i = p - g0;
        return i >= 0 && i < n ? S.d[i] : 0;
    };
    int64_t m = S.e - L2;
    if (m <= 0 || !n) return fxr{0, 0};
    const uint64_t sg = neg ? fp::sign_bit : 0;
    if (m > k + 1) {   // (S's top limb at most one above the need: k + 1 limbs read)
        for (int64_t j = 0; j < k; ++j) z[j] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    limb w[2];
    int64_t top = m;
    while (top > 0) {   // the top nonzero limb of the result
        const int64_t p = L2 + top - 1;
        const limb v = half ? (at(p) >> 1) | (at(p + 1) << 63) : at(p);
        if (v) break;
        --top;
    }
    if (!top) return fxr{0, 0};
    if (top > k) {
        for (int64_t j = 0; j < k; ++j) z[j] = ~limb(0);
        return fxr{L2 + k, uint64_t(k) | sg};
    }
    for (int64_t j = 0; j < top; ++j) {
        const int64_t p = L2 + j;
        w[0] = at(p), w[1] = at(p + 1);
        z[j] = half ? (w[0] >> 1) | (w[1] << 63) : w[0];
    }
    return fxr{L2 + top, uint64_t(top) | sg};
}

// ---- the pieces (sections 2-7) ----
struct run_ctx {
    const exec &e;
    const tuning &tu;
    const fp_exp_basis *bs;
    int64_t k, L2, N;
    limb *b[NBUF];
    bool planned;   // a plan's run (its frame quoted: every piece fits) or a fresh one (the frame's room: a piece may not)
    status st;      // a fresh run's first failed piece (insufficient); the run returns at once, z untouched
};
// a piece's status: a plan's run never fails; a fresh one stops at the first insufficient piece (fp_hyp_fresh then quotes)
#define HYP_OK(...) do { const status st_ = (__VA_ARGS__); \
    if (!st_.ok()) { SBN4_INVARIANT(!r.planned && st_.c == code::insufficient, "fp hyperbolic: a piece within the plan's frame"); \
                     if (r.st.ok()) r.st = st_; } } while (0)

// a basis of at least fp_hyp_basis_k(k) limbs serves every exp / log piece (need: the piece's k)
void basis_serves(const run_ctx &r, int64_t need) noexcept {
    SBN4_INVARIANT(!r.bs || r.bs->head->k < fp_hyp_basis_k(r.k) || need <= r.bs->head->k,
                           "fp hyperbolic: a basis of fp_hyp_basis_k(k) limbs serves the pieces");
    (void)r, (void)need;
}
fx expm1_at(run_ctx &r, limb *z, const fx &s, int64_t kk) noexcept {   // expm1(s) to kk limbs below its top
    fxr o{0, 0};
    basis_serves(r, fp::expm1_need(s, 64 * (fp::expm1_top(s) - kk) + 2));
    if (r.bs) HYP_OK(fp_expm1_call(r.e, o, z, s, 64 * (fp::expm1_top(s) - kk) + 2, *r.bs, r.tu));
    else HYP_OK(fp_expm1_call(r.e, o, z, s, 64 * (fp::expm1_top(s) - kk) + 2, r.tu));
    return of(z, o);
}
fx exp_grid(run_ctx &r, limb *z, const fx &s, int64_t g) noexcept {   // exp(s) on grid g
    fxr o{0, 0};
    basis_serves(r, fp::exp_need(s, 64 * g + 2));
    if (r.bs) HYP_OK(fp_exp_call(r.e, o, z, s, 64 * g + 2, *r.bs, r.tu));
    else HYP_OK(fp_exp_call(r.e, o, z, s, 64 * g + 2, r.tu));
    return of(z, o);
}
// the grid of a piece whose top is `top`: g, but its limbs within the quoted k + 1 .. k + 4 (a finer grid below k + 1: the
// quoted shape; above k + 4 it never is, section 8)
int64_t clamp_grid(const run_ctx &r, int64_t top, int64_t g) noexcept {
    const int64_t gg = std::min(g, top - (r.k + 1));
    SBN4_INVARIANT(top - gg <= r.k + GUARD + 1, "fp hyperbolic: a piece within the quoted limbs");
    return gg;
}
fx div_grid(run_ctx &r, limb *z, limb *t, const fx &a, const fx &b, int64_t g) noexcept {   // a / b on grid g, b fitted to N
    const fx bf = fit(t, b, r.N);
    fxr o{0, 0};
    HYP_OK(fp_div_call(r.e, o, z, a, bf, 64 * clamp_grid(r, a.e - bf.e + 1, g) + 2, r.tu));
    return of(z, o);
}
fx sqrt_rel(run_ctx &r, limb *z, limb *t, const fx &a) noexcept {   // sqrt(a) to N limbs, a fitted to N
    const fx af = fit(t, a, r.N);
    fxr o{0, 0};
    HYP_OK(fp_sqrt_call(r.e, o, z, af, 64 * (((af.e + 1) >> 1) - r.N) + 2, r.tu));
    return of(z, o);
}
fx mul_rel(run_ctx &r, limb *z, limb *ta, limb *tb, const fx &a, const fx &b) noexcept {   // a b to N limbs (fitted)
    const fx af = fit(ta, a, r.N), bf = fit(tb, b, r.N);
    fxr o{0, 0};
    HYP_OK(fp_mul_call(r.e, o, z, af, bf, 64 * (af.e + bf.e - r.N) + 2, r.tu));
    return of(z, o);
}
fx log_at(run_ctx &r, limb *z, const fx &u, bool m1, int64_t kk) noexcept {   // log(u), log1p(u) to kk limbs below its top
    fxr o{0, 0};
    const int64_t top = m1 ? fp::log1p_top(u) : fp::log_top(u);
    basis_serves(r, m1 ? fp::log1p_need(u, 64 * (top - kk) + 2) : fp::log_need(u, 64 * (top - kk) + 2));
    HYP_OK(m1 ? fp_log1p_call(r.e, o, z, u, 64 * (top - kk) + 2, r.tu, r.bs) : fp_log_call(r.e, o, z, u, 64 * (top - kk) + 2, r.tu, r.bs));
    return of(z, o);
}

// sinh s = (E + E / (E + 1)) / 2 on grid L2 - 2; where e^-s < B^(L2 - 3): exp(s) / 2 (section 3)
fxr sinh_run(run_ctx &r, limb *z, const fx &s, bool neg) noexcept {
    const int64_t L2 = r.L2, g = L2 - 2;
    const fx ms{s.d, s.e, s.ns | fp::sign_bit};
    if (s.e >= 1 && fp::exp_top(ms) <= L2 - 3) {
        const fx Y = exp_grid(r, r.b[0], s, g);
        if (!r.st.ok()) return fxr{0, 0};
        return cut_grid(z, Y, L2, r.k, neg, true);
    }
    const fx E = expm1_at(r, r.b[0], s, fp::expm1_top(s) - g);
    if (!r.st.ok()) return fxr{0, 0};
    const fx D = addn(r.b[1], r.b[2], E, ONE, r.N);
    const fx R = div_grid(r, r.b[3], r.b[4], E, D, g);
    if (!r.st.ok()) return fxr{0, 0};
    const fx S = addg(r.b[5], E, R, g);
    return cut_grid(z, S, L2, r.k, neg, true);
}
// cosh s = (Y + 1 / Y) / 2 on grid L2 - 2, 1 / Y skipped below B^(L2 - 3) (section 4)
fxr cosh_run(run_ctx &r, limb *z, const fx &s) noexcept {
    const int64_t L2 = r.L2, g = L2 - 2;
    const fx Y = exp_grid(r, r.b[0], s, g);
    if (!r.st.ok()) return fxr{0, 0};
    const fx ms{s.d, s.e, s.ns | fp::sign_bit};
    if (fp::exp_top(ms) <= L2 - 3) return cut_grid(z, Y, L2, r.k, false, true);
    const fx Yf = fit(r.b[1], Y, r.N);
    fxr o{0, 0};
    HYP_OK(fp_inv_call(r.e, o, r.b[2], Yf, 64 * clamp_grid(r, 1 - Yf.e, g) + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    const fx S = addg(r.b[3], Y, of(r.b[2], o), g);
    return cut_grid(z, S, L2, r.k, false, true);
}
// tanh s = E / (E + 2), E = expm1(2 s) (s fitted to N limbs, doubled); 1 - B^L2 where 2 e^-2s < B^(L2 - 2) (section 5)
fxr tanh_run(run_ctx &r, limb *z, const fx &s, bool neg) noexcept {
    const int64_t L2 = r.L2, g = L2 - 2, N = r.N;
    const fx sf = fit(r.b[0], s, N);
    limb *t2 = r.b[1];   // 2 sf: N + 1 limbs
    limb hi = 0;
    for (int64_t i = 0; i < N; ++i) {
        t2[i] = (sf.d[i] << 1) | hi;
        hi = sf.d[i] >> 63;
    }
    t2[N] = hi;
    const fx T2 = hi ? fx{t2, sf.e + 1, uint64_t(N + 1)} : fx{t2, sf.e, uint64_t(N)};
    const fx mt{T2.d, T2.e, T2.ns | fp::sign_bit};
    if (s.e >= 1 && fp::exp_top(mt) + 1 <= g) {   // tanh in (1 - B^(L2 - 2), 1): k limbs of B - 1 under the units
        for (int64_t j = 0; j < r.k; ++j) z[j] = ~limb(0);
        return fxr{L2 + r.k, uint64_t(r.k) | (neg ? fp::sign_bit : 0)};
    }
    const fx E = expm1_at(r, r.b[2], T2, N);
    if (!r.st.ok()) return fxr{0, 0};
    const fx D = addn(r.b[3], r.b[4], E, TWO, N);
    const fx T = div_grid(r, r.b[5], r.b[6], E, D, g);
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, T, L2, r.k, neg, false);
}
// asinh s: s < 1: log1p(s + s^2 / (1 + sqrt(1 + s^2))), else log(s + sqrt(s^2 + 1)); s fitted to N (section 6)
fxr asinh_run(run_ctx &r, limb *z, const fx &s, bool neg) noexcept {
    const int64_t N = r.N;
    const fx sf = fit(r.b[0], s, N);
    const fx q2 = mul_rel(r, r.b[1], r.b[2], r.b[3], sf, sf);
    if (!r.st.ok()) return fxr{0, 0};
    const fx w = addn(r.b[2], r.b[3], q2, ONE, N);
    const fx rt = sqrt_rel(r, r.b[4], r.b[5], w);
    if (!r.st.ok()) return fxr{0, 0};
    fx u;
    bool m1 = s.e <= 0;
    if (m1) {
        const fx d = addn(r.b[2], r.b[3], rt, ONE, N);
        const fx q = div_grid(r, r.b[5], r.b[6], q2, d, q2.e - d.e + 1 - N);
        if (!r.st.ok()) return fxr{0, 0};
        u = addn(r.b[1], r.b[2], sf, q, N);
    } else {
        u = addn(r.b[1], r.b[2], sf, rt, N);
    }
    const fx L = log_at(r, r.b[3], u, m1, r.k + GUARD);
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, L, r.L2, r.k, neg, false);
}
// acosh x (x > 1): t = x - 1 (its limbs under the units when x < 2, else x - 1 to N limbs); t < 1: log1p(t + sqrt(t (t
// + 2))), else log(x + sqrt(t (x + 1))) (section 7)
fxr acosh_run(run_ctx &r, limb *z, const fx &x) noexcept {
    const int64_t N = r.N, n = fp::len(x.ns);
    const bool small = x.e == 1 && x.d[n - 1] == 1;
    fx t;
    if (small) {   // t: x's limbs under the units (x's top limb the units 1), from its top nonzero one
        int64_t i = n - 2;
        while (i >= 0 && !x.d[i]) --i;
        t = fit(r.b[0], fx{x.d, -(n - 2 - i), uint64_t(i + 1)}, N);
    } else {
        const fx xf = fit(r.b[1], x, N);
        t = fit(r.b[0], addg(r.b[2], xf, ONE, xf.e - N, true), N);
    }
    fx u;
    if (small) {
        const fx tp2 = addn(r.b[1], r.b[2], t, TWO, N);
        const fx w = mul_rel(r, r.b[3], r.b[1], r.b[2], t, tp2);
        if (!r.st.ok()) return fxr{0, 0};
        const fx v = sqrt_rel(r, r.b[4], r.b[5], w);
        if (!r.st.ok()) return fxr{0, 0};
        u = addn(r.b[1], r.b[2], t, v, N);
    } else {
        const fx xf = fit(r.b[6], x, N);
        const fx xp1 = addn(r.b[1], r.b[2], xf, ONE, N);
        const fx w = mul_rel(r, r.b[3], r.b[1], r.b[2], t, xp1);
        if (!r.st.ok()) return fxr{0, 0};
        const fx v = sqrt_rel(r, r.b[4], r.b[5], w);
        if (!r.st.ok()) return fxr{0, 0};
        u = addn(r.b[1], r.b[2], xf, v, N);
    }
    const fx L = log_at(r, r.b[3], u, small, r.k + GUARD);
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, L, r.L2, r.k, false, false);
}
// atanh s = log1p(2 s / (1 - s)) / 2: 1 - s from s's limbs under its leading all-ones ones (j of them: d = B^-j - (s's
// next N + 1 limbs), exactly), 2 s from s fitted to N (section 7)
fxr atanh_run(run_ctx &r, limb *z, const fx &s, bool neg) noexcept {
    const int64_t N = r.N, n = fp::len(s.ns), M = N + 1;
    int64_t j = 0;
    if (s.e == 0)
        while (j < n && s.d[n - 1 - j] == ~limb(0)) ++j;
    // W = s's limbs at positions [-j - M, -j) (zeros past its end); d = B^M - W on grid -j - M (W < B^M; W = 0: d = B^M)
    limb *W = r.b[0];
    for (int64_t i = 0; i < M; ++i) {
        const int64_t p = -j - M + i, si = p - (s.e - n);
        W[i] = si >= 0 && si < n ? s.d[si] : 0;
    }
    limb *dd = r.b[1];
    unsigned long long br = 0;
    for (int64_t i = 0; i <= M; ++i) dd[i] = __builtin_subcll(i == M ? 1 : 0, i < M ? W[i] : 0, br, &br);
    int64_t nd = M + 1;
    while (nd && !dd[nd - 1]) --nd;
    const fx d{dd, -j - M + nd, uint64_t(nd)};
    const fx sf = fit(r.b[2], s, N);
    limb *s2 = r.b[3];
    limb hi = 0;
    for (int64_t i = 0; i < N; ++i) {
        s2[i] = (sf.d[i] << 1) | hi;
        hi = sf.d[i] >> 63;
    }
    s2[N] = hi;
    const fx S2 = hi ? fx{s2, sf.e + 1, uint64_t(N + 1)} : fx{s2, sf.e, uint64_t(N)};
    const fx q = div_grid(r, r.b[4], r.b[5], S2, d, S2.e - d.e + 1 - N);
    if (!r.st.ok()) return fxr{0, 0};
    const fx L = log_at(r, r.b[6], q, true, r.k + GUARD + 1);
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, L, r.L2, r.k, neg, true);
}

// the pieces' largest quote at k (section 8): every piece at k + 1 .. k + GUARD + 1 limbs and N-limb operands
status pieces(fp_hyp_fn fn, int64_t k, unsigned threads, const tuning &tu, const fp_exp_basis *bs, uint64_t &bytes) noexcept {
    const mul_limits lim{0, threads};
    const int64_t N = k + GUARD;
    bytes = 0;
    auto take = [&](const status &st, uint64_t b) -> bool {
        if (!st.ok()) return false;
        bytes = std::max(bytes, b);
        return true;
    };
    for (int64_t kk = k + 1; kk <= k + GUARD + 1; ++kk) {
        status st = ok_status();
        auto q_exp = [&](bool m1) {
            fp_exp_plan p;
            const status s = fp_exp_query(kk, m1, lim, p, tu, bs);
            if (!take(s, p.frame_bytes)) st = s;
        };
        auto q_log = [&](bool m1) {
            fp_log_plan p;
            const status s = fp_log_query(kk, m1, lim, p, tu, bs);
            if (!take(s, p.frame_bytes)) st = s;
        };
        auto q_fp = [&](int op) {   // 0 div, 1 inv, 2 sqrt, 3 mul
            fp_plan p;
            const status s = op == 0 ? fp_div_query(kk, N, lim, p, tu)
                           : op == 1 ? fp_inv_query(kk, N, lim, p, tu)
                           : op == 2 ? fp_sqrt_query(kk, N, lim, p, tu)
                                     : fp_mul_query(fp::mulshape{kk, kk, kk, false}, false, lim, p, tu);
            if (!take(s, p.frame_bytes)) st = s;
        };
        switch (fn) {
        case fp_hyp_fn::sinh: q_exp(true), q_exp(false), q_fp(0); break;
        case fp_hyp_fn::cosh: q_exp(false), q_fp(1); break;
        case fp_hyp_fn::tanh: q_exp(true), q_fp(0); break;
        case fp_hyp_fn::asinh: q_fp(3), q_fp(2), q_fp(0), q_log(true), q_log(false); break;
        case fp_hyp_fn::acosh: q_fp(3), q_fp(2), q_log(true), q_log(false); break;
        default: q_fp(0), q_log(true); break;
        }
        if (!st.ok()) return st;
    }
    return ok_status();
}

// the run at k: own buffers from the frame (a fresh run: insufficient where they do not fit), then the function
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, fp_hyp_fn fn, const tuning &tu, const fp_exp_basis *bs,
           bool planned) noexcept {
    int64_t top = 0;
    switch (fn) {
    case fp_hyp_fn::sinh: top = fp::sinh_top(x); break;
    case fp_hyp_fn::cosh: top = fp::cosh_top(x); break;
    case fp_hyp_fn::tanh: top = fp::tanh_top(x); break;
    case fp_hyp_fn::asinh: top = fp::asinh_top(x); break;
    case fp_hyp_fn::acosh: top = fp::acosh_top(x); break;
    default: top = fp::atanh_top(x); break;
    }
    if (!planned && e.stack.room(1) < own_bytes(k)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    run_ctx r{e, tu, bs, k, top - k, k + GUARD, {}, planned, ok_status()};
    for (int i = 0; i < NBUF; ++i) r.b[i] = e.stack.take<limb>(size_t(k + GUARD + 8));
    const fx s = mag(x);
    const bool neg = x.ns & fp::sign_bit;
    fxr o{};
    switch (fn) {
    case fp_hyp_fn::sinh: o = sinh_run(r, z, s, neg); break;
    case fp_hyp_fn::cosh: o = cosh_run(r, z, s); break;
    case fp_hyp_fn::tanh: o = tanh_run(r, z, s, neg); break;
    case fp_hyp_fn::asinh: o = asinh_run(r, z, s, neg); break;
    case fp_hyp_fn::acosh: o = acosh_run(r, z, x); break;
    default: o = atanh_run(r, z, s, neg); break;
    }
    if (!r.st.ok()) return r.st;
    out = o;
    return ok_status();
}

}  // namespace

int64_t fp_hyp_kmax() noexcept { return std::min(fp_exp_kmax(true), fp_log_kmax()) - GUARD - 2; }

status fp_hyp_query(int64_t k, fp_hyp_fn fn, const mul_limits &lim, fp_hyp_plan &p, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    if (k > fp_hyp_kmax()) return size_limit(k, fp_hyp_kmax());
    fp_hyp_plan q{};
    q.k = k;
    q.fn = uint8_t(fn);
    q.threads = lim.threads ? lim.threads : 1;
    uint64_t b = 0;
    const status st = pieces(fn, k, q.threads, tu, basis, b);
    if (!st.ok()) return st;
    q.frame_bytes = own_bytes(k) + b;
    if (lim.memory_bytes && lim.memory_bytes < q.frame_bytes) return insufficient(q.frame_bytes, lim.memory_bytes);
    p = q;
    return ok_status();
}

fxr fp_hyp_execute(const fp_hyp_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                   const fp_exp_basis *basis) noexcept {
    if (p.k <= 0) return {0, 0};
    const fp_hyp_fn fn = fp_hyp_fn(p.fn);
    fxr out{};
    const status st = run(e, out, z, x, p.k, fn, tu, basis, true);
    SBN4_INVARIANT(st.ok(), "fp hyperbolic: a plan's frame runs it");
    return out;
}

status fp_hyp_fresh(const exec &e, fxr &out, limb *z, const fx &x, int64_t leps, fp_hyp_fn fn, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    const int64_t k = hyp_detail::need(x, leps, fn);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (k > fp_hyp_kmax()) return size_limit(k, fp_hyp_kmax());
    // the run in the frame's room (each piece's own call checks its room; no quote on the way); a piece short of room:
    // insufficient with the quote (z and out untouched: z is written last)
    fxr o{};
    const status st = run(e, o, z, x, k, fn, tu, basis, false);
    if (st.ok()) {
        out = o;
        return ok_status();
    }
    if (st.c != code::insufficient) return st;
    fp_hyp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_hyp_query(k, fn, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;   // (insufficient: needed = the quote)
    out = fp_hyp_execute(p, e, z, x, tu, basis);   // (the quote fits the room: the planned run)
    return ok_status();
}

}  // namespace sbn4::plan
