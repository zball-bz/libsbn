// Gamma(x) without Bernoulli numbers (bench/runs/2026-11-09_lowmem, owner 2026-11-09 "第二条测一下吧"): the incomplete
// gamma split Gamma(x) = gamma(x, N) + Gamma(x, N), Gamma(x, N) below 2^-(p + 16) Gamma(x) for the integer N chosen,
// gamma(x, N) = N^x e^-N S, S = sum_{k < K} N^k / (x (x + 1) ... (x + k)) = U_1 / x, U_j = 1 + N U_(j+1) / (x + j);
// fraction-free U_j = P_j / Q_j, m steps at a time: (P, Q) <- [[N^m, A(x)], [0, B(x)]] (P, Q) with B = prod (x + j + i)
// and A = sum_i N^i prod_{l >= i} (x + j + l) integer polynomials (GMP), evaluated against x^1 .. x^m (the library's fp
// products). Memory: the m powers and a handful of values, O(m p). Every value on relative p + g bits, all terms
// positive. Checked against MPFR's mpfr_gamma.
//
// usage: lg MODE p [m]
//   MODE ig    this method (m: the block length; 0 tries 4 .. 128 and prints each); checked against mpfr_gamma below
//              65536 bits, arb_hypgeom_gamma from there
//   MODE lib   special::gamma_call with a context (the call alone) and without one (the context built in the call);
//              memory = the context's storage + the call's frame, and gamma_frame without a context
//   MODE arb   arb_hypgeom_gamma: the first call in this process (its Bernoulli cache built) and the second; the
//              resident set's growth over the first call
//   MODE mpfr  mpfr_gamma the same way
// x = a + a p-bit random fraction for a in {1, 3, 10}: the median of the three (each the best of 3 runs; first calls once)
#include <gmp.h>
#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "region/region.hpp"
#include "special/gamma.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/resource.h>
#include <vector>
using namespace sbn4;
using limb = uint64_t;
using fp::fx;
using fp::fxr;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long rss_kb() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_maxrss;
}
static int64_t top(const fx &v) {   // |v| < 2^top
    const int64_t n = fp::len(v.ns);
    return n ? 64 * v.e - __builtin_clzll(v.d[n - 1]) : INT64_MIN / 4;
}
static void to_mpfr(mpfr_t r, const fx &x) {
    const int64_t n = fp::len(x.ns);
    mpz_t z;
    mpz_init(z);
    mpz_import(z, size_t(n), -1, 8, 0, 0, x.d);
    mpfr_set_z(r, z, MPFR_RNDN);
    mpfr_mul_2si(r, r, 64 * (x.e - n), MPFR_RNDN);
    if (x.ns & fp::sign_bit) mpfr_neg(r, r, MPFR_RNDN);
    mpz_clear(z);
}

// an owned value
struct Num {
    std::vector<limb> b;
    fx v{nullptr, 0, 0};
    void room(size_t n) { if (b.size() < n) b.assign(n, 0); }
};
struct Ops {
    const exec &e;
    int64_t bits;     // relative bits of every result
    size_t L;         // a value's room
    uint64_t bytes = 0;
    Num mk() {
        Num n;
        n.room(L);
        bytes += L * 8;
        return n;
    }
    void mul(Num &o, const fx &a, const fx &b) {
        fxr r{0, 0};
        if (!fp::mul(e, r, o.b.data(), a, b, top(a) + top(b) - bits).ok()) std::abort();
        o.v = fx{o.b.data(), r.e, r.ns};
    }
    void div(Num &o, const fx &a, const fx &b) {
        fxr r{0, 0};
        if (!fp::div(e, r, o.b.data(), a, b, top(a) - top(b) + 1 - bits).ok()) std::abort();
        o.v = fx{o.b.data(), r.e, r.ns};
    }
    void add(Num &o, const fx &a, const fx &b) {   // a, b >= 0
        const fxr r = core::fp::add(o.b.data(), a, b, std::max(top(a), top(b)) - bits);
        o.v = fx{o.b.data(), r.e, r.ns};
    }
};
// an mpz (>= 0) as an exact fx in w
static fx int_fx(std::vector<limb> &w, const mpz_t z) {
    size_t n = mpz_size(z);
    w.assign(n + 1, 0);
    if (n) mpz_export(w.data(), &n, -1, 8, 0, 0, z);
    while (n && !w[n - 1]) --n;
    return fx{w.data(), int64_t(n), uint64_t(n)};
}

struct Arg {
    std::vector<limb> d;
    fx x;
    double xd;
};
static Arg make_arg(long p, uint64_t a) {
    Arg g;
    const size_t xl = size_t(p / 64) + 1;
    g.d.assign(xl + 1, 0);
    uint64_t s = 0x9E3779B97F4A7C15ull ^ a ^ uint64_t(p);
    for (size_t i = 0; i < xl; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; g.d[i] = s; }
    g.d[xl] = a;
    g.x = fx{g.d.data(), 1, uint64_t(xl + 1)};
    g.xd = double(a) + double(g.d[xl - 1]) / 18446744073709551616.0;
    return g;
}

// Gamma(x) into out (relative p + 16 bits); the measured bytes of values in *bytes
static void gamma_ig(const exec &e, const Arg &g, long p, int m, Num &out, uint64_t *bytes, long *Kout) {
    const double xd = g.xd, ln2 = 0.6931471805599453;
    // N: Gamma(x, N) <= N^(x-1) e^-N / (1 - (x-1)/N) within 2^-(p + 16) Gamma(x)
    long N = std::max<long>(long(2 * xd) + 2, long(p * ln2));
    while ((xd - 1) * std::log(double(N)) - double(N) - std::log1p(-(xd - 1) / double(N)) - std::lgamma(xd) > -(p + 16) * ln2) ++N;
    // K: the terms past K below 2^-(p + 16) S: t_K / (1 - N / (x + K)), log S ~ lgamma(x) + N - x ln N
    const double lS = std::lgamma(xd) + double(N) - xd * std::log(double(N));
    long K = N + 1;
    while (double(K) * std::log(double(N)) - (std::lgamma(xd + double(K) + 1) - std::lgamma(xd)) - std::log1p(-double(N) / (xd + double(K))) > lS - (p + 16) * ln2) K += 16;
    *Kout = K;
    const int64_t gbits = int64_t(std::ceil(std::log2(4.0 * double(K) / m + 2.0 * m))) + 10;
    Ops o{e, p + 16 + gbits, size_t((p + 16 + gbits + 64 * 8) / 64) * 2 + 32};
    // the powers x^1 .. x^m as fixed-point integers floor(x^i 2^F) (F a multiple of 64; x exact on it)
    const int64_t F = 64 * ((o.bits + 64 + 63) / 64 + 1);
    Num X1 = o.mk();
    {
        const int64_t n = fp::len(g.x.ns), keep = (o.bits + 64 + 63) / 64 + 1;
        X1.v = n > keep ? fx{g.x.d + (n - keep), g.x.e, uint64_t(keep)} : g.x;
    }
    std::vector<mpz_t> X(m + 1);
    for (int i = 0; i <= m; ++i) mpz_init(X[i]);
    {
        const int64_t n = fp::len(X1.v.ns);
        mpz_import(X[1], size_t(n), -1, 8, 0, 0, X1.v.d);
        const int64_t sh = F + 64 * (X1.v.e - n);   // x = d B^(e - n): times 2^F
        if (sh >= 0) mpz_mul_2exp(X[1], X[1], uint64_t(sh));
        else mpz_tdiv_q_2exp(X[1], X[1], uint64_t(-sh));
    }
    mpz_set_ui(X[0], 1), mpz_mul_2exp(X[0], X[0], uint64_t(F));
    for (int i = 2; i <= m; ++i) mpz_mul(X[i], X[i - 1], X[1]), mpz_tdiv_q_2exp(X[i], X[i], uint64_t(F));
    uint64_t pow_bytes = 0;
    for (int i = 0; i <= m; ++i) pow_bytes += 8 * mpz_size(X[i]);
    Num P = o.mk(), Q = o.mk(), Av = o.mk(), Bv = o.mk(), T = o.mk(), T2 = o.mk(), T3 = o.mk(), P2 = o.mk(), Q2 = o.mk();
    limb one = 1;
    P.v = fx{&one, 1, 1};
    Q.v = fx{&one, 1, 1};
    // block polynomials (GMP): a, A[0..mb], B[0..mb]
    std::vector<mpz_t> A(m + 2), B(m + 2), C(m + 2);
    for (int i = 0; i < m + 2; ++i) mpz_init(A[i]), mpz_init(B[i]), mpz_init(C[i]);
    mpz_t a, t;
    mpz_init(a), mpz_init(t);
    std::vector<limb> w1, w2;
    uint64_t poly_bytes = 0;
    for (long jtop = K - 1; jtop >= 1;) {
        const long j0 = std::max<long>(1, jtop - m + 1);
        const int mb = int(jtop - j0 + 1);
        mpz_set_ui(a, 1);
        for (int i = 0; i <= mb; ++i) mpz_set_ui(A[i], 0), mpz_set_ui(B[i], 0);
        mpz_set_ui(B[0], 1);
        for (long j = j0, deg = 0; j <= jtop; ++j, ++deg) {
            // A <- (a + A) (x + j), B <- B (x + j), a <- a N
            mpz_add(A[0], A[0], a);
            for (long i = deg + 1; i >= 0; --i) {
                mpz_mul_ui(C[i], A[i], uint64_t(j));
                if (i) mpz_add(C[i], C[i], A[i - 1]);
            }
            for (long i = 0; i <= deg + 1; ++i) mpz_swap(A[i], C[i]);
            for (long i = deg + 1; i >= 0; --i) {
                mpz_mul_ui(C[i], B[i], uint64_t(j));
                if (i) mpz_add(C[i], C[i], B[i - 1]);
            }
            for (long i = 0; i <= deg + 1; ++i) mpz_swap(B[i], C[i]);
            mpz_mul_ui(a, a, uint64_t(N));
        }
        uint64_t pb = 0;
        for (int i = 0; i <= mb; ++i) pb += 8 * (mpz_size(A[i]) + mpz_size(B[i]));
        poly_bytes = std::max(poly_bytes, pb);
        // A(x), B(x) against the powers
        auto eval = [&](Num &acc, std::vector<mpz_t> &c) {   // sum c_i x^i (every term positive) as an fx on 2^-F
            mpz_set_ui(t, 0);
            for (int i = 0; i <= mb; ++i)
                if (mpz_sgn(c[i])) mpz_addmul(t, c[i], X[i]);
            size_t n = mpz_size(t);
            acc.room(n + 4);
            mpz_export(acc.b.data(), &n, -1, 8, 0, 0, t);
            acc.v = fx{acc.b.data(), int64_t(n) - F / 64, uint64_t(n)};
        };
        eval(Av, A);
        eval(Bv, B);
        const fx af = int_fx(w2, a);
        o.mul(T, Av.v, Q.v);
        o.mul(T2, af, P.v);
        o.add(P2, T.v, T2.v);
        o.mul(Q2, Bv.v, Q.v);
        std::swap(P.b, P2.b), P.v = fx{P.b.data(), P2.v.e, P2.v.ns};
        std::swap(Q.b, Q2.b), Q.v = fx{Q.b.data(), Q2.v.e, Q2.v.ns};
        jtop = j0 - 1;
    }
    // Gamma = exp(x ln N - N) P / (Q x)
    Num U = o.mk(), S = o.mk(), lnN = o.mk(), xl = o.mk(), arg = o.mk(), ex = o.mk();
    o.div(U, P.v, Q.v);
    o.div(S, U.v, X1.v);
    limb nl = limb(N);
    const fx Nf{&nl, 1, 1};
    {
        fxr r{0, 0};
        if (!fp::log(e, r, lnN.b.data(), Nf, -o.bits - 8 - int64_t(std::log2(xd + 1))).ok()) std::abort();
        lnN.v = fx{lnN.b.data(), r.e, r.ns};
    }
    o.mul(xl, X1.v, lnN.v);
    {
        const fxr r = core::fp::sub(arg.b.data(), xl.v, Nf, -o.bits - 8);
        arg.v = fx{arg.b.data(), r.e, r.ns};
        fxr r2{0, 0};
        const double lex = (xd * std::log(double(N)) - double(N)) / ln2;
        if (!fp::exp(e, r2, ex.b.data(), arg.v, int64_t(std::floor(lex)) - o.bits).ok()) std::abort();
        ex.v = fx{ex.b.data(), r2.e, r2.ns};
    }
    out.room(o.L);
    o.mul(out, ex.v, S.v);
    if (getenv("LG_DEBUG")) {
        mpfr_t t;
        mpfr_init2(t, 120);
        auto pr = [&](const char *nm, const fx &v) { to_mpfr(t, v); mpfr_printf("%s = %.30Re\n", nm, t); };
        std::printf("N %ld K %ld x %.17g\n", N, K, xd);
        pr("x", X1.v), pr("P/Q", U.v), pr("S", S.v), pr("lnN", lnN.v), pr("arg", arg.v), pr("ex", ex.v), pr("out", out.v);
        mpfr_clear(t);
    }
    *bytes = o.bytes + poly_bytes + pow_bytes;
    for (int i = 0; i < m + 2; ++i) mpz_clear(A[i]), mpz_clear(B[i]), mpz_clear(C[i]);
    for (int i = 0; i <= m; ++i) mpz_clear(X[i]);
    mpz_clear(a), mpz_clear(t);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1];
    const long p = atol(argv[2]);
    const int marg = argc > 3 ? atoi(argv[3]) : 16;
    region reg;
    region_options ro;
    ro.bytes = uint64_t(48) << 30;
    if (!reg.create(ro).ok()) return 5;
    const exec &e = reg.exec();
    const uint64_t as[] = {1, 3, 10};
    // LG_FN=2: log|Gamma| (arb_hypgeom_lgamma, mpfr_lngamma; leps relative to |log Gamma|); 3: psi (arb_digamma,
    // mpfr_digamma; leps = -p)
    const int lgfn = getenv("LG_FN") ? atoi(getenv("LG_FN")) : 0;
    const bool psi = lgfn == 3, lgm = lgfn == 2;
    const special::gamma_fn fnv = psi ? special::gamma_fn::digamma : lgm ? special::gamma_fn::lgamma : special::gamma_fn::gamma;
    if (mode == "ig") {
        std::vector<int> ms = marg ? std::vector<int>{marg} : std::vector<int>{4, 8, 16, 32, 64, 128};
        for (int m : ms) {
            std::vector<double> tv;
            uint64_t bytes = 0;
            long K = 0;
            double worst = -1e9;
            for (uint64_t a : as) {
                const Arg g = make_arg(p, a);
                Num out;
                double best = 1e30;
                const int reps = p >= 65536 ? 1 : 3;
                for (int r = 0; r < reps; ++r) {
                    frame_scope sc(e.stack);
                    const double t0 = now();
                    gamma_ig(e, g, p, m, out, &bytes, &K);
                    best = std::min(best, now() - t0);
                }
                tv.push_back(best);
                mpfr_t mx, mf, mz;
                mpfr_inits2(mpfr_prec_t(64 * (p / 64 + 3)), mx, (mpfr_ptr)0);
                mpfr_inits2(mpfr_prec_t(p + 64), mf, mz, (mpfr_ptr)0);
                to_mpfr(mx, g.x);
                if (p < 65536) mpfr_gamma(mf, mx, MPFR_RNDN);
                else {   // (MPFR's first call takes 262 s at 65536 bits: arb, also independent, from there)
                    arb_t ax, ay;
                    arb_init(ax), arb_init(ay);
                    arf_set_mpfr(arb_midref(ax), mx);
                    arb_hypgeom_gamma(ay, ax, p + 64);
                    arf_get_mpfr(mf, arb_midref(ay), MPFR_RNDN);
                    arb_clear(ax), arb_clear(ay);
                }
                to_mpfr(mz, out.v);
                mpfr_sub(mz, mz, mf, MPFR_RNDN);
                mpfr_div(mz, mz, mf, MPFR_RNDN);
                const double rel = mpfr_zero_p(mz) ? -1e9 : double(mpfr_get_exp(mz));
                worst = std::max(worst, rel);
                mpfr_clears(mx, mf, mz, (mpfr_ptr)0);
            }
            std::sort(tv.begin(), tv.end());
            std::printf("ig p %6ld m %3d K %8ld: %10.3f ms  values %.3g B  rel err 2^%.0f (need < 2^-%ld)\n", p, m, K, tv[1] * 1e3, double(bytes), worst, p);
        }
        return 0;
    }
    if (mode == "lib") {
        special::gamma_ctx_plan cp;
        if (!special::gamma_ctx_query(p + (psi ? 24 : 16), special::gamma_limits{}, cp).ok()) return 6;
        std::vector<double> tc, tn, tb, tl;
        uint64_t fr_ctx = 0, fr_none = 0, fr_low = 0;
        for (uint64_t a : as) {
            const Arg g = make_arg(p, a);
            const int64_t leps = psi ? -p
                                 : lgm ? int64_t(std::floor(std::log2(std::fabs(std::lgamma(g.xd))))) - p
                                       : int64_t(std::floor(std::lgamma(g.xd) / 0.6931471805599453)) - p;
            std::vector<limb> z(size_t(special::gamma_need(g.x, leps, fnv)) + 4);
            double bb = 1e30, bc = 1e30, bn = 1e30, bl = 1e30;
            const uint64_t least = special::gamma_frame_least(g.x, leps, fnv, nullptr);
            fr_low = std::max(fr_low, least);
            for (int r = 0; r < (p >= 65536 ? 1 : 3); ++r) {
                std::vector<limb> st(cp.storage_bytes / 8 + 1);
                special::gamma_ctx ctx;
                double t0 = now();
                {
                    frame_scope sc(e.stack);
                    if (!special::gamma_ctx_execute(cp, e, st.data(), ctx).ok()) return 7;
                }
                bb = std::min(bb, now() - t0);
                fr_ctx = std::max<uint64_t>(fr_ctx, cp.storage_bytes + std::max<uint64_t>(cp.frame_bytes, special::gamma_frame(g.x, leps, fnv, &ctx)));
                fr_none = std::max<uint64_t>(fr_none, special::gamma_frame(g.x, leps, fnv, nullptr));
                fxr out{0, 0};
                t0 = now();
                {
                    frame_scope sc(e.stack);
                    if (!special::gamma_call(e, out, z.data(), g.x, leps, fnv, &ctx).ok()) return 8;
                }
                bc = std::min(bc, now() - t0);
                t0 = now();
                {
                    frame_scope sc(e.stack);
                    if (!special::gamma_call(e, out, z.data(), g.x, leps, fnv, nullptr).ok()) return 9;
                }
                bn = std::min(bn, now() - t0);
                {   // the low-memory route: a frame of exactly the least quote
                    std::vector<limb> fm(least / 8 + 2);
                    frame f(fm.data(), size_t(least));
                    t0 = now();
                    if (!special::gamma_call(exec{f, e.team}, out, z.data(), g.x, leps, fnv, nullptr).ok()) return 10;
                    bl = std::min(bl, now() - t0);
                }
            }
            tb.push_back(bb), tc.push_back(bc), tn.push_back(bn), tl.push_back(bl);
        }
        std::sort(tb.begin(), tb.end()), std::sort(tc.begin(), tc.end()), std::sort(tn.begin(), tn.end()), std::sort(tl.begin(), tl.end());
        std::printf("lib p %6ld: context %10.3f ms, call with it %10.3f ms, call without %10.3f ms, low-memory call %10.3f ms; memory with %.3g B (storage %.3g), without %.3g B, low %.3g B\n",
                    p, tb[1] * 1e3, tc[1] * 1e3, tn[1] * 1e3, tl[1] * 1e3, double(fr_ctx), double(cp.storage_bytes), double(fr_none), double(fr_low));
        return 0;
    }
    if (mode == "arb" || mode == "mpfr") {
        // first calls: one argument (a = 3), in this fresh process
        const Arg g = make_arg(p, 3);
        mpfr_t mx, my;
        mpfr_init2(mx, mpfr_prec_t(64 * (p / 64 + 3)));
        mpfr_init2(my, mpfr_prec_t(p));
        to_mpfr(mx, g.x);
        arb_t ax, ay;
        arb_init(ax), arb_init(ay);
        arf_set_mpfr(arb_midref(ax), mx);
        const long r0 = rss_kb();
        double t0 = now();
        if (mode == "arb") { if (psi) arb_digamma(ay, ax, p); else if (lgm) arb_hypgeom_lgamma(ay, ax, p); else arb_hypgeom_gamma(ay, ax, p); }
        else if (psi) mpfr_digamma(my, mx, MPFR_RNDN);
        else if (lgm) mpfr_lngamma(my, mx, MPFR_RNDN);
        else mpfr_gamma(my, mx, MPFR_RNDN);
        const double first = now() - t0;
        const long r1 = rss_kb();
        double second = 1e30;
        for (int r = 0; r < (p >= 65536 ? 1 : 3); ++r) {
            t0 = now();
            if (mode == "arb") { if (psi) arb_digamma(ay, ax, p); else if (lgm) arb_hypgeom_lgamma(ay, ax, p); else arb_hypgeom_gamma(ay, ax, p); }
            else if (psi) mpfr_digamma(my, mx, MPFR_RNDN);
            else if (lgm) mpfr_lngamma(my, mx, MPFR_RNDN);
            else mpfr_gamma(my, mx, MPFR_RNDN);
            second = std::min(second, now() - t0);
        }
        std::printf("%s p %6ld: first call %10.3f ms, second %10.3f ms, resident growth %.3g B\n", mode.c_str(), p, first * 1e3,
                    second * 1e3, double(r1 - r0) * 1024);
        return 0;
    }
    return 3;
}
