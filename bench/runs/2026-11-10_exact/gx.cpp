// The integer route's crossovers (bench/runs/2026-11-10_exact): src/special/gamma.cpp compiled into this probe with
// -DSBN4_GAMMA_INT_PROBE (the route's bound set here). For each precision: the integer route against the routes the call
// takes otherwise, n on the grid round(2^(j/2)) from 2 until it loses at two points in a row, then the bracket bisected
// three times (2^(1/16)); with a context covering the call (ctx 1) and without (ctx 0). Times: ns per call, the best of
// 3 rounds of at least 5 ms (or one call). Gamma: leps relative (lgamma(n) / ln 2 - p), psi: leps = -p.
// usage: gx fn ctx p ...   (fn 0 Gamma, 1 1/Gamma, 2 log|Gamma|, 3 psi); GX_J0=j starts the scan at n = 2^(j/2) (log|Gamma|
// at 46341 and 65536 bits: both routes take the same fp log for small n, a tie the scan stops at); GX_N=1: the times
// (integer route / the other) at n = 10, 100, ..., 10^6
// prints: p n* (the crossover, geometric mean of the last bracket) and the times at the bracket's ends
#include "special/gamma.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace sbn4::special {
extern uint64_t gamma_int_nmax_probe;
}
using namespace sbn4;
using namespace sbn4::special;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const exec *E;
static gamma_ctx *C;
static gamma_fn FN;
static long P;
static double tcall(uint64_t n, bool exact) {
    gamma_int_nmax_probe = exact ? uint64_t(1) << 41 : 0;
    limb v = n;
    const fx x{&v, 1, 1};
    const double lg = std::lgamma(double(n)) / 0.6931471805599453;
    const int64_t leps = FN == gamma_fn::digamma ? -P
                         : FN == gamma_fn::lgamma ? -P
                         : FN == gamma_fn::rgamma ? int64_t(std::floor(-lg)) - P
                                                  : int64_t(std::floor(lg)) - P;
    std::vector<uint64_t> z(size_t(gamma_need(x, leps, FN)) + 4);
    double best = 1e30;
    for (int r = 0; r < 3; ++r) {
        int reps = 1;
        for (;;) {
            const double t0 = now();
            for (int k = 0; k < reps; ++k) {
                frame_scope sc(E->stack);
                fxr out{0, 0};
                if (!gamma_call(*E, out, z.data(), x, leps, FN, C).ok()) std::exit(8);
            }
            const double t = (now() - t0) / reps;
            if (now() - t0 > 0.005 || reps >= 1 << 16) {
                best = std::min(best, t);
                break;
            }
            reps *= 4;
        }
        if (best > 0.5) break;
    }
    return best * 1e9;
}
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    FN = gamma_fn(atoi(argv[1]));
    const bool withctx = atoi(argv[2]) != 0;
    region reg;
    region_options o;
    o.bytes = uint64_t(24) << 30;
    if (!reg.create(o).ok()) return 5;
    E = &reg.exec();
    for (int i = 3; i < argc; ++i) {
        P = atol(argv[i]);
        gamma_ctx_plan cp;
        std::vector<uint64_t> st;
        gamma_ctx ctx{};
        C = nullptr;
        if (withctx) {
            if (!gamma_ctx_query(P + 32, gamma_limits{}, cp).ok()) return 6;
            st.assign(cp.storage_bytes / 8 + 1, 0);
            frame_scope sc(E->stack);
            if (!gamma_ctx_execute(cp, *E, st.data(), ctx).ok()) return 7;
            C = &ctx;
        }
        if (getenv("GX_N")) {   // GX_N: the two routes' times at n = 10, 100, ..., 10^6 instead of the scan
            std::printf("%7ld", P);
            for (uint64_t n = 10; n <= 1000000; n *= 10) std::printf("  %9.0f/%-9.0f", tcall(n, true), tcall(n, false));
            std::printf("\n");
            std::fflush(stdout);
            continue;
        }
        auto at = [](double j) { return std::max<uint64_t>(2, uint64_t(std::llround(std::exp2(j / 2)))); };
        double j = getenv("GX_J0") ? atof(getenv("GX_J0")) : 2, jw = -1;   // jw: the last grid point it won (GX_J0: start)
        int losses = 0;
        double te = 0, to = 0;
        for (;; j += 1) {
            const uint64_t n = at(j);
            te = tcall(n, true), to = tcall(n, false);
            if (te <= to) jw = j, losses = 0;
            else if (++losses == 2) break;
            if (te > 2e9 || n > (uint64_t(1) << 36)) break;
        }
        if (losses < 2) {
            std::printf("%7ld  >%llu\n", P, (unsigned long long)at(j));
            std::fflush(stdout);
            continue;
        }
        if (jw < 0) {
            std::printf("%7ld  none  (n 2: %.0f vs %.0f)\n", P, tcall(2, true), tcall(2, false));
            std::fflush(stdout);
            continue;
        }
        double a = jw, b = jw + 1;   // win at a, loss at b
        for (int k = 0; k < 3; ++k) {
            const double m = (a + b) / 2;
            const uint64_t n = at(m);
            te = tcall(n, true), to = tcall(n, false);
            (te <= to ? a : b) = m;
        }
        const double ta = tcall(at(a), true), tb = tcall(at(a), false);
        std::printf("%7ld %12.0f   at %llu: %.0f vs %.0f\n", P, std::exp2((a + b) / 4), (unsigned long long)at(a), ta, tb);
        std::fflush(stdout);
    }
}
