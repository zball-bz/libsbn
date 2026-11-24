// SPDX-License-Identifier: LGPL-3.0-or-later
// x^(1/n) (plan/fpow.hpp; docs/proofs/fp-pow.md sections 1-4): the pieces sqrt, cbrt, log and exp through their calls
// (the S kernels inline, the plans above) at k + 1 .. k + 3 limbs (the quote takes the largest over those sizes), their
// operand fitted to exactly N = k + 2 limbs, so every piece runs a shape the query quoted.
#include "plan/fpow.hpp"
#include "common/query_count.hpp"
#include "plan/fcompose.hpp"
#include "common/check.hpp"
#include "common/algo.hpp"
#include <cmath>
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
bool newton_takes(int64_t k, uint64_t n) noexcept { return n >= 4 && n <= fp_root_newton_nmax && k <= fp_root_newton_kmax(); }
// the k bound of an index: its routes' (copy, sqrt, cbrt, Newton to fp_root_newton_nmax; exp and log above), and its limit
int64_t kmax_of(uint64_t n) noexcept { return n <= fp_root_newton_nmax ? fp_root_newton_kmax() : fp_root_kmax(); }
uint32_t kmax_id(uint64_t n) noexcept {
    return n <= fp_root_newton_nmax ? spec::limit_fp_root_newton_limbs.id : spec::limit_fp_root_limbs.id;
}
// Newton's own buffers (sf, y twice, the power twice, s y^n, 1 - s y^n, y d and d / n, two fitted operands), 2 k + 24 limbs
constexpr int NNBUF = 10;
uint64_t newton_own(int64_t k) noexcept { return uint64_t(NNBUF) * take_bytes(uint64_t(2 * k + 24) * 8); }
// Newton's steps: the targets p (bits) from the last (64 k + 8) back, each from the previous with 2 p_prev >= p + lg + 2,
// the first from the double's 45 bits; ps[0] the last, ps[np - 1] the first
constexpr int64_t newton_p0 = 45;
int newton_steps(int64_t k, int lg, int64_t *ps) noexcept {
    int np = 0;
    ps[np++] = 64 * k + 8;
    while (ps[np - 1] > 2 * newton_p0 - lg - 2) ps[np] = (ps[np - 1] + lg + 2 + 1) / 2, ++np;
    return np;
}
// a product to relative 2^-q: its shape's k in [ceil((q + 2) / 64), ceil((q + 128) / 64)] (both operands' top limbs
// counted); above the inline range the operands are fitted to the larger: the shape {k, k, k}, one of these three
int64_t shape_lo(int64_t q) noexcept { return (q + 2 + 63) / 64; }
int64_t shape_hi(int64_t q) noexcept { return (q + 128 + 63) / 64; }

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
    const int64_t gg = sbn4::algo::min(g, top - (r.k + 1));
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

// ---- Newton's inverse root (section 4b) ----
int64_t tbits(const fx &a) noexcept { return 64 * a.e - __builtin_clzll(a.d[fp::len(a.ns) - 1]); }   // |a| < 2^tbits, a nonzero
// a b, a^2 within 2^(tbits(a) + tbits(b) - pe): relative 2^(2 - pe); fixed (above the inline range): a and b fitted to
// shape_hi(pe) limbs first (into fa, fb; relative 2^(-pe - 64) each), so the shape is one the query quoted
fx mul_rel(run_ctx &r, limb *z, const fx &a, const fx &b, int64_t pe, bool square, limb *fa, limb *fb) noexcept {
    const int64_t leps = tbits(a) + tbits(b) - pe;
    fx af = a, bf = b;
    if (fa) {
        af = fit(fa, a, shape_hi(pe));
        bf = square ? af : fit(fb, b, shape_hi(pe));
    }
    fxr o{0, 0};
    if (square) ROOT_OK(fp_sqr_call(r.e, o, z, af, leps, r.tu));
    else ROOT_OK(fp_mul_call(r.e, o, z, af, bf, leps, r.tu));
    return of(z, o);
}
// |q| = floor(|v| / n) on v's grid (v's sign): within one unit of v's grid
fx div_word(limb *q, const fx &v, uint64_t n) noexcept {
    const int64_t nv = fp::len(v.ns);
    limb rem = 0;
    for (int64_t i = nv; i-- > 0;) {
        const unsigned __int128 t = (unsigned __int128)rem << 64 | v.d[i];
        q[i] = limb(t / n), rem = limb(t % n);
    }
    int64_t m = nv;
    while (m && !q[m - 1]) --m;
    return fx{q, v.e - (nv - m), m ? uint64_t(m) | (v.ns & fp::sign_bit) : 0};
}
fxr newton_run(run_ctx &r, limb *z, const fx &s, uint64_t n, bool neg, limb *const *b) noexcept {
    const fx sf = fit(b[0], s, r.N);
    const int lg = 64 - __builtin_clzll(n - 1);   // ceil(log2 n)
    const int64_t g = 8 + lg;                     // the guard bits of a step's operations
    limb *fa = r.k > fp_root_newton_inline_kmax ? b[8] : nullptr, *fb = fa ? b[9] : nullptr;
    // y0 = s^(-1/n) within 2^-45 (relative): s = m 2^E, m in [1/2, 1), E = n q + t, t in [0, n); s^(-1/n) = 2^(-(log2 m + t)
    // / n) 2^-q, the double's exponent in (-1, 1/n]
    const int64_t E = tbits(sf);
    const __int128 nn = __int128(n);
    const __int128 q = E >= 0 ? __int128(E) / nn : -((-__int128(E) + nn - 1) / nn);
    const int64_t t = int64_t(__int128(E) - nn * q);
    const int64_t ns = fp::len(sf.ns);
    const limb t1 = sf.d[ns - 1], t2 = ns >= 2 ? sf.d[ns - 2] : 0;
    const int c = __builtin_clzll(t1);
    const limb X = c ? (t1 << c) | (t2 >> (64 - c)) : t1;
    const double v = (std::log2(std::ldexp(double(X), -64)) + double(t)) / double(n);
    const uint64_t Y0 = uint64_t(std::ldexp(std::exp2(-v), 62));   // y0 = Y0 2^(-62 - q), Y0 in (2^61, 2^62 1.2]
    const int64_t S = -62 - int64_t(q), L = S >= 0 ? S / 64 : -((-S + 63) / 64), sh = S - 64 * L;   // S = 64 L + sh
    limb *y = b[1], *ys = b[2];
    y[0] = sh ? Y0 << sh : Y0, y[1] = sh ? Y0 >> (64 - sh) : 0;
    fx Y{y, L + 2, 2};
    if (!y[1]) Y = fx{y, L + 1, 1};
    int64_t ps[64];
    const int np = newton_steps(r.k, lg, ps);
    for (int j = np - 1; j >= 0; --j) {
        const int64_t pe = ps[j] + g, pprev = j + 1 < np ? ps[j + 1] : newton_p0;
        // T = y^n, left to right
        fx T = Y;
        limb *tc = b[3], *tsp = b[4];
        for (int i = 62 - __builtin_clzll(n); i >= 0; --i) {
            T = mul_rel(r, tsp, T, T, pe, true, fa, fb);
            if (!r.st.ok()) return fxr{0, 0};
            std::swap(tc, tsp);
            if (n >> i & 1) {
                T = mul_rel(r, tsp, T, Y, pe, false, fa, fb);
                if (!r.st.ok()) return fxr{0, 0};
                std::swap(tc, tsp);
            }
        }
        const fx U = mul_rel(r, b[5], sf, T, pe, false, fa, fb);
        if (!r.st.ok()) return fxr{0, 0};
        // D = 1 - U exactly (|D| < 2^(lg - pprev + 2))
        const int64_t gu = sbn4::algo::min<int64_t>(0, U.e - int64_t(fp::len(U.ns)));
        const fx D = of(b[6], sbn4_fp_sub(b[6], &ONE, &U, 64 * gu));
        if (!fp::len(D.ns)) continue;   // (converged)
        // V = y D within 2^(ty - pe): inline at that leps (the product as short as the actual D allows); above the inline
        // range to relative 2^-qv, qv = pe - pprev + lg + 4 (|D| < 2^(lg - pprev + 2): within 2^(ty - pe - 2), the shapes
        // quoted); W = V / n; y += W within 2^(ty - pe + 1)
        const int64_t ty = tbits(Y);
        fx V{};
        if (fa) {
            V = mul_rel(r, b[7], Y, D, pe - pprev + lg + 4, false, fa, fb);
        } else {
            fxr ov{0, 0};
            ROOT_OK(fp_mul_call(r.e, ov, b[7], Y, D, ty - pe, r.tu));
            V = of(b[7], ov);
        }
        if (!r.st.ok()) return fxr{0, 0};
        if (!fp::len(V.ns)) continue;
        const fx W = div_word(b[7], V, n);
        if (!fp::len(W.ns)) continue;
        Y = of(ys, sbn4_fp_add(ys, &Y, &W, ty - pe + 1));
        std::swap(y, ys);
    }
    // R = 1 / y one limb finer than the result's grid (|1 / y| < B^top: at most k + 2 limbs; fixed: y fitted to k + 3), then cut
    fxr o{0, 0};
    const fx Yi = fa ? fit(fa, Y, r.k + 3) : Y;
    ROOT_OK(fp_inv_call(r.e, o, b[3], Yi, 64 * (r.L2 - 1) + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    return cut_grid(z, of(b[3], o), r.L2, r.k, neg, false);
}
// Newton's quote above the inline range: every step's products at their three shapes (power, s T, y D), the inverse at k ..
// k + 2 from k + 3 limbs
status newton_pieces(int64_t k, uint64_t n, unsigned threads, const tuning &tu, uint64_t &bytes) noexcept {
    bytes = 0;
    if (k <= fp_root_newton_inline_kmax) return ok_status();
    const mul_limits lim{0, threads};
    const int lg = 64 - __builtin_clzll(n - 1);
    int64_t ps[64];
    const int np = newton_steps(k, lg, ps);
    fp_plan p;
    auto quote = [&](int64_t q, bool sq) -> status {
        for (int64_t kk = shape_lo(q); kk <= shape_hi(q); ++kk) {
            const status st = fp_mul_query(fp::mulshape{kk, kk, kk, false}, sq, lim, p, tu);
            if (!st.ok()) return st;
            bytes = sbn4::algo::max<uint64_t>(bytes, p.frame_bytes);
        }
        return ok_status();
    };
    for (int j = np - 1; j >= 0; --j) {
        const int64_t pe = ps[j] + 8 + lg, pprev = j + 1 < np ? ps[j + 1] : newton_p0;
        status st = quote(pe, true);
        if (st.ok()) st = quote(pe, false);
        if (st.ok()) st = quote(pe - pprev + lg + 4, false);
        if (!st.ok()) return st;
    }
    for (int64_t kk = k; kk <= k + 2; ++kk) {
        const status st = fp_inv_query(kk, k + 3, lim, p, tu);
        if (!st.ok()) return st;
        bytes = sbn4::algo::max<uint64_t>(bytes, p.frame_bytes);
    }
    return ok_status();
}

// the pieces' largest quote at k (section 4)
status pieces(fp_root_route rt, int64_t k, uint64_t n, unsigned threads, const tuning &tu, const fp_exp_basis *bs,
              uint64_t &bytes) noexcept {
    const mul_limits lim{0, threads};
    const int64_t N = k + GUARD;
    bytes = 0;
    auto take = [&](const status &st, uint64_t b) -> status {
        if (st.ok()) bytes = sbn4::algo::max(bytes, b);
        return st;
    };
    if (rt == fp_root_route::copy) return ok_status();
    if (rt == fp_root_route::newton) return newton_pieces(k, n, threads, tu, bytes);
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
status run_at(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, uint64_t n, fp_root_route rt, const tuning &tu,
              const fp_exp_basis *bs, bool planned) noexcept {
    const int64_t top = fp::root_top(x, n);
    const fx s = mag(x);
    const bool neg = (x.ns & fp::sign_bit) && fp::len(x.ns);
    if (rt == fp_root_route::copy) {   // (|z - x| < 1 unit: floored on the grid)
        out = cut_grid(z, s, top - k, k, neg, false);
        return ok_status();
    }
    if (rt == fp_root_route::newton) {
        if (!planned && e.stack.room(1) < newton_own(k)) return insufficient(0, 0);
        frame_scope scope(e.stack);
        run_ctx r{e, tu, bs, k, top - k, k + GUARD, {}, planned, ok_status()};
        limb *b[NNBUF];
        for (int i = 0; i < NNBUF; ++i) b[i] = e.stack.take<limb>(size_t(2 * k + 24));
        const fxr o = newton_run(r, z, s, n, neg, b);
        if (!r.st.ok()) return r.st;
        out = o;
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
// x's exponent far from 0 (|x.e| > 2^20, n <= 2^20): x^(1/n) = B^q (x B^(-n q))^(1/n), q = floor(gx / n) on x's grid gx, the
// result's exponent moved by q (docs/proofs/fp-pow.md section 2): the pieces see x.e in [len, len + n), so exp's argument
// log|x| / n stays small (its e_top's relative 2^-40 margin is hundreds of limbs at |log x| / n near 2^53: a piece past the
// quoted limbs, 2026-11-07 fp_rootn_gate at x.e = 2^54, n = 64). Exact, and root_top(x B^(-n q)) + q = root_top(x) = k + L2.
status run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, uint64_t n, fp_root_route rt, const tuning &tu,
           const fp_exp_basis *bs, bool planned) noexcept {
    constexpr int64_t far = int64_t(1) << 20;
    if ((x.e > far || x.e < -far) && n <= uint64_t(far)) {
        const int64_t gx = x.e - int64_t(fp::len(x.ns)), ni = int64_t(n);
        const int64_t q = gx >= 0 ? gx / ni : -((-gx + ni - 1) / ni);
        const status st = run_at(e, out, z, fx{x.d, x.e - ni * q, x.ns}, k, n, rt, tu, bs, planned);
        if (st.ok() && fp::len(out.ns)) out.e += q;
        return st;
    }
    return run_at(e, out, z, x, k, n, rt, tu, bs, planned);
}

}  // namespace

int64_t fp_root_kmax() noexcept { return sbn4::algo::min(fp_exp_kmax(false), fp_log_kmax()) - GUARD - 2; }
int64_t fp_root_newton_kmax() noexcept { return fp_exp_kmax(false) - GUARD - 2; }

// Newton where it was measured faster than exp / log (pinned, CPU 3, 4.55 GHz, 2026-11-06, bench/runs/2026-11-06_pow/
// route_out2.txt: 19 n by 18 k), by y^n's products m = floor(log2 n) + popcount(n) - 1: from k = 1 for m <= 2 (n = 4), 4
// for m = 3 (n = 5, 6, 8), 5 for 4 (7, 10, 12, 16), 8 for 5 .. 7 (24, 32, 48, 64, 128), 12 for 8 .. 9 (100, 257, 512), 48
// for 10 .. 14 (1000, 4096), 64 above (65536); and at k = 1 for m <= 5 (one step from the double's 45 bits reaches 64 k +
// 8; k = 2 .. 4 take two). At every larger k (route_out3.txt, k 181 .. 16384): 0.22 .. 0.68 of exp / log at k = 181, 0.03
// (n = 4) .. 0.11 (n = 65536) at 16384.
int newton_m(uint64_t n) noexcept { return 63 - __builtin_clzll(n) + __builtin_popcountll(n) - 1; }
int64_t newton_kmin(uint64_t n) noexcept {
    const int m = newton_m(n);
    return m <= 2 ? 1 : m == 3 ? 4 : m == 4 ? 5 : m <= 7 ? 8 : m <= 9 ? 12 : m <= 14 ? 48 : 64;
}
fp_root_route fp_root_route_default(int64_t k, uint64_t n) noexcept {
    const fp_root_route rt = route_of(n);
    const bool newton = newton_takes(k, n) && (k >= newton_kmin(n) || (k == 1 && newton_m(n) <= 5));
    return rt == fp_root_route::exp_log && newton ? fp_root_route::newton : rt;
}

status fp_root_query(int64_t k, uint64_t n, const mul_limits &lim, fp_root_plan &p, const tuning &tu,
                     const fp_exp_basis *basis) noexcept {
    return fp_root_query_route(k, n, fp_root_route_default(k, n), lim, p, tu, basis);
}
status fp_root_query_route(int64_t k, uint64_t n, fp_root_route rt, const mul_limits &lim, fp_root_plan &p,
                           const tuning &tu, const fp_exp_basis *basis) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_root, uint64_t(k), n, unsigned(rt), lim.memory_bytes, lim.threads, &tu, basis);
    if (!n) return domain();
    if (k > kmax_of(n)) return size_limit(kmax_id(n), k, kmax_of(n));
    const fp_root_route nat = route_of(n);
    // (a forced route that cannot take (k, n): not a limit; exp and log end at fp_root_kmax)
    if (rt == fp_root_route::newton ? !newton_takes(k, n) : rt != nat || (rt == fp_root_route::exp_log && k > fp_root_kmax()))
        return status{code::unsupported, subject::none, 0, uint64_t(k), uint64_t(n)};
    fp_root_plan q{};
    q.k = k;
    q.n = n;
    q.route = uint8_t(rt);
    q.threads = lim.threads ? lim.threads : 1;
    uint64_t b = 0;
    const status st = pieces(fp_root_route(q.route), k, n, q.threads, tu, basis, b);
    if (!st.ok()) return st;
    q.frame_bytes = rt == fp_root_route::copy ? 0 : rt == fp_root_route::newton ? newton_own(k) + b : own_bytes(k) + b;
    if (lim.memory_bytes && lim.memory_bytes < q.frame_bytes) return insufficient(q.frame_bytes, lim.memory_bytes);
    p = q;
    return ok_status();
}

fxr fp_root_execute(const fp_root_plan &p, const exec &e, limb *z, const fx &x, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    SBN4_EXECUTION_SCOPE();
    if (p.k <= 0) return {0, 0};
    fxr out{};
    const status st = run(e, out, z, x, p.k, p.n, fp_root_route(p.route), tu, basis, true);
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
    if (k > kmax_of(n)) return size_limit(kmax_id(n), k, kmax_of(n));
    fxr o{};
    const status st = run(e, o, z, x, k, n, fp_root_route_default(k, n), tu, basis, false);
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
    fx W = mul_n(r, b[2], b[3], b[4], of(b[1], ol), y, M, false);
    if (!r.st.ok()) return fxr{0, 0};
    if (!fp::len(W.ns)) return cut_grid(z, ONE, r.L2, r.k, neg, false);
    // |W| >= 2^40 (|x|^y beyond B^(+-2^34)): exp's e_top and pow_top, each within a relative 2^-40, are thousands of limbs
    // apart there; take B^J out: W'' = W - J 64 log 2 (J at least 2^15 below |W| / (64 log 2): W'' in [0, 2^21) with W's sign),
    // log 2 to M + 2 limbs, J 64 log 2 by word products (exact), exp(W'') B^J (section 9; 2026-11-07 fp_pow_gate)
    int64_t J = 0;
    const int64_t nW = fp::len(W.ns);
    const bool wneg = W.ns & fp::sign_bit;
    // (|W| < 2^64 where the plan runs: |W| >= 2^64 puts |x|^y beyond the format's B^(+-2^55), refused or zero before)
    SBN4_INVARIANT(W.e <= 1, "fp pow: |y log x| below 2^64 within the format");
    if (W.e == 1 && W.d[nW - 1] >= (limb(1) << 40)) {
        const double c = 1.0 / (64.0 * 0.6931471805599453);
        J = sbn4::algo::max<int64_t>(0, int64_t(double(W.d[nW - 1]) * c) - (int64_t(1) << 15));
        fxr o2{0, 0};
        ROOT_OK(fp_log_call(r.e, o2, b[1], TWO, 64 * (fp::log_top(TWO) - (M + 2)) + 2, r.tu, r.bs));
        if (!r.st.ok()) return fxr{0, 0};
        const int64_t n2 = fp::len(o2.ns);
        limb *P = b[3], carry = 0;   // P = log 2 * 64 * J: n2 + 2 limbs
        for (int64_t i = 0; i < n2; ++i) {
            const unsigned __int128 t = (unsigned __int128)b[1][i] * limb(J) + carry;
            P[i] = limb(t), carry = limb(t >> 64);
        }
        P[n2] = carry, P[n2 + 1] = 0;
        for (int64_t i = n2 + 1; i > 0; --i) P[i] = P[i] << 6 | P[i - 1] >> 58;
        P[0] <<= 6;
        int64_t np = n2 + 2;
        while (np && !P[np - 1]) --np;
        const fx JL{P, o2.e - n2 + np, uint64_t(np)};
        const fx Wm = addg(b[4], mag(W), JL, W.e - M - 1, true);   // (|W| > J 64 log 2 by J's margin)
        W = fp::len(Wm.ns) ? fx{Wm.d, Wm.e, Wm.ns | (wneg ? fp::sign_bit : 0)} : Wm;
        if (!fp::len(W.ns)) {   // (W'' = 0: B^(+-J))
            const fx one_j{ONE.d, ONE.e + (wneg ? -J : J), ONE.ns};
            return cut_grid(z, one_j, r.L2, r.k, neg, false);
        }
    }
    const int64_t shift = wneg ? -J : J;
    const int64_t g = fp::exp_top(W) - M;   // (M limbs: at or below L2 - 1)
    SBN4_INVARIANT(g + shift <= r.L2 - 1, "fp pow: exp's grid below the result's");
    fxr oy{0, 0};
    if (r.bs) ROOT_OK(fp_exp_call(r.e, oy, b[0], W, 64 * g + 2, *r.bs, r.tu));
    else ROOT_OK(fp_exp_call(r.e, oy, b[0], W, 64 * g + 2, r.tu));
    if (!r.st.ok()) return fxr{0, 0};
    fx Y = of(b[0], oy);
    if (fp::len(Y.ns)) Y.e += shift;
    return cut_grid(z, Y, r.L2, r.k, neg, false);
}
// the pieces' largest quote (section 10)
status pow_pieces(fp_pow_route rt, int64_t k, int64_t ye, unsigned threads, const tuning &tu, const fp_exp_basis *bs,
                  uint64_t &bytes) noexcept {
    const mul_limits lim{0, threads};
    bytes = 0;
    auto take = [&](const status &st, uint64_t b) -> status {
        if (st.ok()) bytes = sbn4::algo::max(bytes, b);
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
    if (k + 2 + ye != M + 2) {   // (log 2 where |W| >= 2^40; the same size: the plan above, queried once)
        st = take(fp_log_query(M + 2, false, lim, pl, tu, bs), pl.frame_bytes);
        if (!st.ok()) return st;
    }
    st = take(fp_mul_query(fp::mulshape{M, M, M, false}, false, lim, p, tu), p.frame_bytes);
    if (!st.ok()) return st;
    fp_exp_plan pe;
    return take(fp_exp_query(M, false, lim, pe, tu, bs), pe.frame_bytes);
}
status pow_run(const exec &e, fxr &out, limb *z, const fx &x, const fx &y, int64_t k, int64_t ye, fp_pow_route rt,
               const tuning &tu, const fp_exp_basis *bs, bool planned) noexcept {
    SBN4_EXECUTION_SCOPE();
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
    // the power route with x's exponent far from 0 (|x.e| > 2^20): |x|^m = |x B^-j|^m B^(j m), j = x.e - 1 (section 8): the
    // products' grids stay within the format's (at x.e near -2^54 and m = 2 they fell below B^(-2^55): leps past -2^61,
    // 2026-11-07 fp_pow_gate under ASan); |j m| is within the result's exponent (pow_top refused beyond, zero below)
    int64_t shift = 0;
    fx sp = s;
    if (rt == fp_pow_route::power && (s.e > (int64_t(1) << 20) || s.e < -(int64_t(1) << 20))) {
        const int64_t j = s.e - 1;
        const __int128 jm = (__int128)j * int64_t(y.d[0]) * ((y.ns & fp::sign_bit) ? -1 : 1);
        SBN4_INVARIANT(jm > -(__int128(1) << 62) && jm < (__int128(1) << 62), "fp pow: the moved exponent within the format's");
        shift = int64_t(jm);
        sp = fx{s.d, 1, s.ns};
        r.L2 -= shift;
    }
    fxr o = rt == fp_pow_route::power ? power_run(r, z, sp, y.d[0], bool(y.ns & fp::sign_bit), neg, b)
                                      : exp_log_pow(r, z, s, y, ye, neg, b);
    if (!r.st.ok()) return r.st;
    if (shift && fp::len(o.ns)) o.e += shift;
    out = o;
    return ok_status();
}

}  // namespace

int64_t fp_pow_kmax() noexcept { return sbn4::algo::min(fp_exp_kmax(false), fp_log_kmax()) - PG - 4; }

status fp_pow_query(int64_t k, const fx &y, const mul_limits &lim, fp_pow_plan &p, const tuning &tu,
                    const fp_exp_basis *basis) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_pow, uint64_t(k), uint64_t(y.e), y.ns, y.ns ? y.d[0] : 0, y.ns ? y.d[fp::len(y.ns) - 1] : 0, lim.memory_bytes, lim.threads, &tu, basis);
    const fp_pow_route rt = fp_pow_route_of(y);
    const int64_t ye = rt == fp_pow_route::exp_log ? fp_pow_ye(y) : 0;
    if (k + ye > fp_pow_kmax()) return size_limit(spec::limit_fp_pow_limbs.id, k + ye, fp_pow_kmax());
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
    if (k >= fp::pow_over) return size_limit(spec::limit_fp_pow_format.id, k, fp_pow_kmax());
    if (k + ye > fp_pow_kmax()) return size_limit(spec::limit_fp_pow_limbs.id, k + ye, fp_pow_kmax());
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
