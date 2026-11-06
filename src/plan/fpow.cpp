// SPDX-License-Identifier: LGPL-3.0-or-later
// x^(1/n) (plan/fpow.hpp; docs/proofs/fp-pow.md sections 1-4): the pieces sqrt, cbrt, log and exp through their calls
// (the S kernels inline, the plans above) at k + 1 .. k + 3 limbs (the quote takes the largest over those sizes), their
// operand fitted to exactly N = k + 2 limbs, so every piece runs a shape the query quoted.
#include "plan/fpow.hpp"
#include "plan/fcompose.hpp"
#include "common/check.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

namespace {

using namespace fcomp;   // (plan/fcompose.hpp)

constexpr int64_t GUARD = 2;   // the fitted operand's limbs past k: N = k + GUARD (section 2)
constexpr int NBUF = 4;        // the own buffers (s fitted, log, the quotient, exp), N + 8 limbs each
static_assert(fp_root_basis_k(0) == GUARD + 1, "fp root: the basis's limbs cover the pieces' k + 1 .. k + 3");
uint64_t own_bytes(int64_t k) noexcept { return uint64_t(NBUF) * take_bytes(uint64_t(k + GUARD + 8) * 8); }

fp_root_route route_of(uint64_t n) noexcept {
    return n == 1 ? fp_root_route::copy : n == 2 ? fp_root_route::sqrt : n == 3 ? fp_root_route::cbrt : fp_root_route::exp_log;
}

struct run_ctx {
    const exec &e;
    const tuning &tu;
    const fp_exp_basis *bs;
    int64_t k, L2, N;
    limb *b[NBUF];
    bool planned;   // a plan's run (its frame quoted: every piece fits) or a fresh one (the frame's room: a piece may not)
    status st;      // a fresh run's first failed piece (insufficient); the run returns at once, z untouched
};
#define ROOT_OK(...) do { const status st_ = (__VA_ARGS__); \
    if (!st_.ok()) { SBN4_INVARIANT(!r.planned && st_.c == code::insufficient, "fp root: a piece within the plan's frame"); \
                     if (r.st.ok()) r.st = st_; } } while (0)

// a piece's grid: g, but finer where the piece would take fewer than k + 1 limbs (its quoted sizes are k + 1 .. k + 3)
int64_t piece_grid(const run_ctx &r, int64_t top, int64_t g) noexcept {
    const int64_t gg = std::min(g, top - (r.k + 1));
    SBN4_INVARIANT(top - gg <= r.k + GUARD + 1, "fp root: a piece within the quoted limbs");
    return gg;
}
// sqrt (n = 2) or cbrt (3) of s fitted to N, one limb finer than the result's grid (section 2)
fxr small_run(run_ctx &r, limb *z, const fx &s, bool neg, bool cube) noexcept {
    const fx sf = fit(r.b[0], s, r.N);
    const int64_t g = r.L2 - 1;
    fxr o{0, 0};
    if (cube) ROOT_OK(fp_cbrt_call(r.e, o, r.b[3], sf, 64 * g + 2, r.tu));
    else ROOT_OK(fp_sqrt_call(r.e, o, r.b[3], sf, 64 * g + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, of(r.b[3], o), r.L2, r.k, neg, false);
}
// exp(log(s) / n), n >= 4 (section 3)
fxr exp_log_run(run_ctx &r, limb *z, const fx &s, uint64_t n, bool neg) noexcept {
    const fx sf = fit(r.b[0], s, r.N);
    // L = log(sf) on grid g1 = -(k + 1) (finer where log would take fewer than k + 1 limbs)
    const int64_t tl = fp::log_top(sf), g1 = piece_grid(r, tl, -(r.k + 1));
    fxr ol{0, 0};
    ROOT_OK(fp_log_call(r.e, ol, r.b[1], sf, 64 * g1 + 2, r.tu, r.bs));
    if (!r.st.ok()) return fxr{0, 0};
    // W = floor(|L| / n) on L's grid, L's sign (W's limbs: the quotient's, the top ones stripped)
    const int64_t nl = fp::len(ol.ns);
    limb *W = r.b[2];
    limb rem = 0;
    for (int64_t i = nl; i-- > 0;) {
        const unsigned __int128 t = (unsigned __int128)rem << 64 | r.b[1][i];
        W[i] = limb(t / n), rem = limb(t % n);
    }
    int64_t nw = nl;
    while (nw && !W[nw - 1]) --nw;
    if (!nw) return cut_grid(z, ONE, r.L2, r.k, neg, false);   // (W = 0: exp(W) = 1 exactly)
    const fx Wv{W, ol.e - (nl - nw), uint64_t(nw) | (ol.ns & fp::sign_bit)};
    // Y = exp(W) one limb finer than the result's grid (finer where exp would take fewer than k + 1 limbs)
    const int64_t g3 = piece_grid(r, fp::exp_top(Wv), r.L2 - 1);
    fxr oy{0, 0};
    if (r.bs) ROOT_OK(fp_exp_call(r.e, oy, r.b[3], Wv, 64 * g3 + 2, *r.bs, r.tu));
    else ROOT_OK(fp_exp_call(r.e, oy, r.b[3], Wv, 64 * g3 + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, of(r.b[3], oy), r.L2, r.k, neg, false);
}

// the pieces' largest quote at k (section 4)
status pieces(fp_root_route rt, int64_t k, unsigned threads, const tuning &tu, const fp_exp_basis *bs, uint64_t &bytes) noexcept {
    const mul_limits lim{0, threads};
    const int64_t N = k + GUARD;
    bytes = 0;
    auto take = [&](const status &st, uint64_t b) -> status {
        if (st.ok()) bytes = std::max(bytes, b);
        return st;
    };
    if (rt == fp_root_route::copy) return ok_status();
    if (rt != fp_root_route::exp_log) {   // (one finer limb: k + 1 limbs from the N-limb operand)
        fp_plan p;
        return take(rt == fp_root_route::sqrt ? fp_sqrt_query(k + 1, N, lim, p, tu) : fp_cbrt_query(k + 1, N, lim, p, tu),
                    p.frame_bytes);
    }
    for (int64_t kk = k + 1; kk <= k + GUARD + 1; ++kk) {
        fp_log_plan pl;
        status st = take(fp_log_query(kk, false, lim, pl, tu, bs), pl.frame_bytes);
        if (!st.ok()) return st;
        fp_exp_plan pe;
        st = take(fp_exp_query(kk, false, lim, pe, tu, bs), pe.frame_bytes);
        if (!st.ok()) return st;
    }
    return ok_status();
}

// the run at k: own buffers from the frame (a fresh run: insufficient where they do not fit), then the route
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, uint64_t n, const tuning &tu, const fp_exp_basis *bs,
           bool planned) noexcept {
    const int64_t top = fp::root_top(x, n);
    const fx s = mag(x);
    const bool neg = (x.ns & fp::sign_bit) && fp::len(x.ns);
    const fp_root_route rt = route_of(n);
    if (rt == fp_root_route::copy) {   // (|z - x| < 1 unit: floored on the grid)
        out = cut_grid(z, s, top - k, k, neg, false);
        return ok_status();
    }
    if (!planned && e.stack.room(1) < own_bytes(k)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    run_ctx r{e, tu, bs, k, top - k, k + GUARD, {}, planned, ok_status()};
    for (int i = 0; i < NBUF; ++i) r.b[i] = e.stack.take<limb>(size_t(k + GUARD + 8));
    const fxr o = rt == fp_root_route::exp_log ? exp_log_run(r, z, s, n, neg) : small_run(r, z, s, neg, rt == fp_root_route::cbrt);
    if (!r.st.ok()) return r.st;
    out = o;
    return ok_status();
}

}  // namespace

int64_t fp_root_kmax() noexcept { return std::min(fp_exp_kmax(false), fp_log_kmax()) - GUARD - 2; }

status fp_root_query(int64_t k, uint64_t n, const mul_limits &lim, fp_root_plan &p, const tuning &tu,
                     const fp_exp_basis *basis) noexcept {
    if (!n) return domain();
    if (k > fp_root_kmax()) return size_limit(k, fp_root_kmax());
    fp_root_plan q{};
    q.k = k;
    q.n = n;
    q.route = uint8_t(route_of(n));
    q.threads = lim.threads ? lim.threads : 1;
    uint64_t b = 0;
    const status st = pieces(fp_root_route(q.route), k, q.threads, tu, basis, b);
    if (!st.ok()) return st;
    q.frame_bytes = q.route == uint8_t(fp_root_route::copy) ? 0 : own_bytes(k) + b;
    if (lim.memory_bytes && lim.memory_bytes < q.frame_bytes) return insufficient(q.frame_bytes, lim.memory_bytes);
    p = q;
    return ok_status();
}

fxr fp_root_execute(const fp_root_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    if (p.k <= 0) return {0, 0};
    fxr out{};
    const status st = run(e, out, z, x, p.k, p.n, tu, basis, true);
    SBN4_INVARIANT(st.ok(), "fp root: a plan's frame runs it");
    return out;
}

status fp_root_fresh(const exec &e, fxr &out, limb *z, const fx &x, uint64_t n, int64_t leps, const tuning &tu,
                     const fp_exp_basis *basis) noexcept {
    const int64_t k = fp::root_need(x, n, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    if (k > fp_root_kmax()) return size_limit(k, fp_root_kmax());
    fxr o{};
    const status st = run(e, o, z, x, k, n, tu, basis, false);
    if (st.ok()) {
        out = o;
        return ok_status();
    }
    if (st.c != code::insufficient) return st;
    fp_root_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_root_query(k, n, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;   // (insufficient: needed = the quote)
    out = fp_root_execute(p, e, z, x, tu, basis);
    return ok_status();
}

// ======== x^y (sections 7-10) ========
namespace {

constexpr int64_t PG = 3;      // the power route's limbs past k: products to k + 3 limbs (section 8)
constexpr int NPBUF = 5;       // the own buffers, k + ye + 16 limbs each

uint64_t pow_own(int64_t k, int64_t ye) noexcept { return uint64_t(NPBUF) * take_bytes(uint64_t(k + ye + PG + 16) * 8); }

// p = a b (or a^2) to n limbs relative (operands fitted to n), into z
fx mul_n(run_ctx &r, limb *z, limb *ta, limb *tb, const fx &a, const fx &b, int64_t n, bool square) noexcept {
    const fx af = fit(ta, a, n), bf = square ? af : fit(tb, b, n);
    fxr o{0, 0};
    if (square) ROOT_OK(fp_sqr_call(r.e, o, z, af, 64 * (2 * af.e - n) + 2, r.tu));
    else ROOT_OK(fp_mul_call(r.e, o, z, af, bf, 64 * (af.e + bf.e - n) + 2, r.tu));
    return of(z, o);
}
// |x|^m by binary powering, 1 <= m < 2^16, each product to N = k + 3 limbs; y < 0: then the inverse (section 8)
fxr power_run(run_ctx &r, limb *z, const fx &s, uint64_t m, bool inverse, bool neg, limb *const *b) noexcept {
    const int64_t N = r.k + PG;
    fx P = fit(b[0], s, N);
    limb *cur = b[0], *spare = b[1];
    for (int i = 62 - __builtin_clzll(m | 1); i >= 0 && m > 1; --i) {
        fx Q = mul_n(r, spare, b[2], b[3], P, P, N, true);
        if (!r.st.ok()) return fxr{0, 0};
        std::swap(cur, spare);
        P = Q;
        if (m >> i & 1) {
            Q = mul_n(r, spare, b[2], b[3], P, fit(b[4], s, N), N, false);
            if (!r.st.ok()) return fxr{0, 0};
            std::swap(cur, spare);
            P = Q;
        }
    }
    if (!inverse) return cut_grid(z, P, r.L2, r.k, neg, false);
    // 1 / P at k + 2 limbs (its grid at or below L2 - 1), P fitted to N
    const fx Pf = fit(spare, P, N);
    const int64_t ti = 1 - Pf.e, g = ti - (r.k + 2);   // (1 / P <= B^(1 - P.e): k + 2 limbs, the grid below L2 - 1)
    fxr o{0, 0};
    ROOT_OK(fp_inv_call(r.e, o, b[2], Pf, 64 * g + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, of(b[2], o), r.L2, r.k, neg, false);
}
// exp(y log |x|) (section 9)
fxr exp_log_pow(run_ctx &r, limb *z, const fx &s, const fx &y, int64_t ye, bool neg, limb *const *b) noexcept {
    const int64_t KL = r.k + 2 + ye, M = r.k + 3;
    const fx sf = fit(b[0], s, KL);
    fxr ol{0, 0};
    ROOT_OK(fp_log_call(r.e, ol, b[1], sf, 64 * (fp::log_top(sf) - KL) + 2, r.tu, r.bs));   // (KL limbs: its grid at or below -(k + 1 + ye))
    if (!r.st.ok()) return fxr{0, 0};
    if (!fp::len(ol.ns)) return cut_grid(z, ONE, r.L2, r.k, neg, false);   // (log = 0: x^y = 1)
    const fx W = mul_n(r, b[2], b[3], b[4], of(b[1], ol), y, M, false);
    if (!r.st.ok()) return fxr{0, 0};
    if (!fp::len(W.ns)) return cut_grid(z, ONE, r.L2, r.k, neg, false);
    const int64_t g = fp::exp_top(W) - M;   // (M limbs: at or below L2 - 1)
    SBN4_INVARIANT(g <= r.L2 - 1, "fp pow: exp's grid below the result's");
    fxr oy{0, 0};
    if (r.bs) ROOT_OK(fp_exp_call(r.e, oy, b[0], W, 64 * g + 2, *r.bs, r.tu));
    else ROOT_OK(fp_exp_call(r.e, oy, b[0], W, 64 * g + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, of(b[0], oy), r.L2, r.k, neg, false);
}
// the pieces' largest quote (section 10)
status pow_pieces(fp_pow_route rt, int64_t k, int64_t ye, unsigned threads, const tuning &tu, const fp_exp_basis *bs,
                  uint64_t &bytes) noexcept {
    const mul_limits lim{0, threads};
    bytes = 0;
    auto take = [&](const status &st, uint64_t b) -> status {
        if (st.ok()) bytes = std::max(bytes, b);
        return st;
    };
    fp_plan p;
    if (rt == fp_pow_route::power) {
        const int64_t N = k + PG;
        status st = take(fp_mul_query(fp::mulshape{N, N, N, false}, true, lim, p, tu), p.frame_bytes);
        if (!st.ok()) return st;
        st = take(fp_mul_query(fp::mulshape{N, N, N, false}, false, lim, p, tu), p.frame_bytes);
        if (!st.ok()) return st;
        return take(fp_inv_query(k + 2, N, lim, p, tu), p.frame_bytes);
    }
    const int64_t M = k + 3;
    fp_log_plan pl;
    status st = take(fp_log_query(k + 2 + ye, false, lim, pl, tu, bs), pl.frame_bytes);
    if (!st.ok()) return st;
    st = take(fp_mul_query(fp::mulshape{M, M, M, false}, false, lim, p, tu), p.frame_bytes);
    if (!st.ok()) return st;
    fp_exp_plan pe;
    return take(fp_exp_query(M, false, lim, pe, tu, bs), pe.frame_bytes);
}
status pow_run(const exec &e, fxr &out, limb *z, const fx &x, const fx &y, int64_t k, int64_t ye, fp_pow_route rt,
               const tuning &tu, const fp_exp_basis *bs, bool planned) noexcept {
    const int64_t top = fp::pow_top(x, y);
    const bool neg = (x.ns & fp::sign_bit) && fp::pow_y_odd(y);
    const fx s = mag(x);
    if (fp::len(s.ns) == 1 && s.e == 1 && s.d[0] == 1) {   // (x = 1: 1)
        out = cut_grid(z, ONE, top - k, k, neg, false);
        return ok_status();
    }
    if (!planned && e.stack.room(1) < pow_own(k, ye)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    run_ctx r{e, tu, bs, k, top - k, k + PG, {}, planned, ok_status()};
    limb *b[NPBUF];
    for (int i = 0; i < NPBUF; ++i) b[i] = e.stack.take<limb>(size_t(k + ye + PG + 16));
    const fxr o = rt == fp_pow_route::power ? power_run(r, z, s, y.d[0], bool(y.ns & fp::sign_bit), neg, b)
                                            : exp_log_pow(r, z, s, y, ye, neg, b);
    if (!r.st.ok()) return r.st;
    out = o;
    return ok_status();
}

}  // namespace

int64_t fp_pow_kmax() noexcept { return std::min(fp_exp_kmax(false), fp_log_kmax()) - PG - 4; }

status fp_pow_query(int64_t k, const fx &y, const mul_limits &lim, fp_pow_plan &p, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    const fp_pow_route rt = fp_pow_route_of(y);
    const int64_t ye = rt == fp_pow_route::exp_log ? fp_pow_ye(y) : 0;
    if (k + ye > fp_pow_kmax()) return size_limit(k + ye, fp_pow_kmax());
    fp_pow_plan q{};
    q.k = k, q.ye = ye, q.route = uint8_t(rt);
    q.threads = lim.threads ? lim.threads : 1;
    uint64_t b = 0;
    const status st = pow_pieces(rt, k, ye, q.threads, tu, basis, b);
    if (!st.ok()) return st;
    q.frame_bytes = pow_own(k, ye) + b;
    if (lim.memory_bytes && lim.memory_bytes < q.frame_bytes) return insufficient(q.frame_bytes, lim.memory_bytes);
    p = q;
    return ok_status();
}

fxr fp_pow_execute(const fp_pow_plan &p, const exec &e, limb *z, const fx &x, const fx &y, const tuning &tu,
                   const fp_exp_basis *basis) noexcept {
    if (p.k <= 0) return {0, 0};
    SBN4_INVARIANT(uint8_t(fp_pow_route_of(y)) == p.route && (p.route == uint8_t(fp_pow_route::power) || fp_pow_ye(y) <= p.ye),
                   "fp pow: y of the plan's route and ye");
    fxr out{};
    const status st = pow_run(e, out, z, x, y, p.k, p.ye, fp_pow_route(p.route), tu, basis, true);
    SBN4_INVARIANT(st.ok(), "fp pow: a plan's frame runs it");
    return out;
}

status fp_pow_fresh(const exec &e, fxr &out, limb *z, const fx &x, const fx &y, int64_t leps, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    const int64_t k = fp::pow_need(x, y, leps);
    if (k <= 0) {
        out = fxr{0, 0};
        return ok_status();
    }
    const fp_pow_route rt = fp_pow_route_of(y);
    const int64_t ye = rt == fp_pow_route::exp_log ? fp_pow_ye(y) : 0;
    if (k >= fp::pow_over || k + ye > fp_pow_kmax()) return size_limit(k + ye, fp_pow_kmax());
    fxr o{};
    const status st = pow_run(e, o, z, x, y, k, ye, rt, tu, basis, false);
    if (st.ok()) {
        out = o;
        return ok_status();
    }
    if (st.c != code::insufficient) return st;
    fp_pow_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_pow_query(k, y, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu, basis);
    if (!q.ok()) return q;
    out = fp_pow_execute(p, e, z, x, y, tu, basis);
    return ok_status();
}

}  // namespace sbn4::plan
