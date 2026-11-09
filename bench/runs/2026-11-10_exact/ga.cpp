// Integer points against arb (bench/runs/2026-11-10_exact): special::gamma_call at x = n (the library's dispatch: the
// integer route where gx.cpp measured it faster) with a covering context and without, against arb_hypgeom_gamma and
// arb_digamma on the exact integer (warm: arb's Euler constant and Bernoulli numbers cached by a first call). Gamma
// relative to p bits, psi absolute 2^-p. ns per call, the best of 3 rounds of at least 5 ms (or one call).
// usage: ga fn p ...   (fn 0 Gamma, 3 psi); prints per n: ours with a context, ours without, arb, and the ratios
#include <gmp.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>
#include "special/gamma.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4;
using namespace sbn4::special;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> static double best(F f) {
    double b = 1e30;
    for (int r = 0; r < 3; ++r) {
        int reps = 1;
        for (;;) {
            const double t0 = now();
            for (int k = 0; k < reps; ++k) f();
            const double t = (now() - t0) / reps;
            if (now() - t0 > 0.005 || reps >= 1 << 16) {
                b = std::min(b, t);
                break;
            }
            reps *= 4;
        }
        if (b > 0.5) break;
    }
    return b * 1e9;
}
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const gamma_fn fn = gamma_fn(atoi(argv[1]));
    region reg;
    region_options o;
    o.bytes = uint64_t(16) << 30;
    if (!reg.create(o).ok()) return 5;
    const exec &e = reg.exec();
    std::printf("%6s %8s %12s %12s %12s %7s %7s\n", "p", "n", "ctx", "no ctx", "arb", "ctx/arb", "no/arb");
    for (int i = 2; i < argc; ++i) {
        const long p = atol(argv[i]);
        gamma_ctx_plan cp;
        std::vector<uint64_t> st;
        gamma_ctx ctx{};
        if (!gamma_ctx_query(p + 32, gamma_limits{}, cp).ok()) return 6;
        st.assign(cp.storage_bytes / 8 + 1, 0);
        {
            frame_scope sc(e.stack);
            if (!gamma_ctx_execute(cp, e, st.data(), ctx).ok()) return 7;
        }
        for (uint64_t n : {10ull, 100ull, 1000ull, 10000ull, 100000ull, 1000000ull}) {
            limb v = n;
            const fx x{&v, 1, 1};
            const int64_t leps = fn == gamma_fn::digamma ? -p : int64_t(std::floor(std::lgamma(double(n)) / 0.6931471805599453)) - p;
            std::vector<uint64_t> z(size_t(gamma_need(x, leps, fn)) + 4);
            auto ours = [&](const gamma_ctx *c) {
                return best([&] {
                    frame_scope sc(e.stack);
                    fxr out{0, 0};
                    if (!gamma_call(e, out, z.data(), x, leps, fn, c).ok()) std::exit(8);
                });
            };
            const double tc = ours(&ctx), tn = ours(nullptr);
            arb_t ax, ay;
            arb_init(ax), arb_init(ay);
            arb_set_ui(ax, n);
            auto a = [&] {
                if (fn == gamma_fn::digamma) arb_digamma(ay, ax, p);
                else arb_hypgeom_gamma(ay, ax, p);
            };
            a();   // (warm)
            const double ta = best(a);
            arb_clear(ax), arb_clear(ay);
            std::printf("%6ld %8llu %12.0f %12.0f %12.0f %7.2f %7.2f\n", p, (unsigned long long)n, tc, tn, ta, tc / ta, tn / ta);
            std::fflush(stdout);
        }
    }
    flint_cleanup();
}
