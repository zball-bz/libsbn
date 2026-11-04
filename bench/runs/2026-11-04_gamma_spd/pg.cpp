// gamma_query's own steps at digits/width, the least of reps (us): gamma_n_of's search, the series analyses, the
// terminal frames' fp queries (12 div queries a div_frame, 4 mul queries a mul_frame_k), digits_layout's format queries
#include "series/constant.hpp"
#include "series/harmonic.hpp"
#include "series/catalog.hpp"
#include "plan/fp.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t sink;
static void divf(int64_t k, int64_t nb, unsigned th) {
    for (int64_t kk = std::max<int64_t>(k - 2, 1); kk <= k; ++kk)
        for (int64_t b : {nb, kk + 2, (kk + 2) / 2, int64_t(3)}) {
            if (kk <= plan::fp_inline_max || b < 1) continue;
            plan::fp_plan q{};
            if (plan::fp_div_query(kk, b, plan::mul_limits{0, th}, q).ok()) sink += q.frame_bytes;
        }
}
static void mulf(int64_t k, unsigned th) {
    for (const fp::mulshape s : {fp::mulshape{k, k, k, false}, fp::mulshape{k, k - 1, k, true},
                                 fp::mulshape{k, k, k - 1, true}, fp::mulshape{k, k - 1, k - 1, true}}) {
        plan::fp_plan q{};
        if (s.k > plan::fp_inline_max && plan::fp_mul_query(s, false, plan::mul_limits{0, th}, q).ok()) sink += q.frame_bytes;
    }
}
int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1]));
    const uint64_t digits = strtoull(argv[2], nullptr, 10);
    const int reps = argc > 3 ? atoi(argv[3]) : 50;
    series_limits lim; lim.threads = w;
    series_switches sw;
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - 64;
    constant_plan p;
    if (!constant_query(constant_id::gamma, leps, lim, sw, p).ok()) return 1;
    const double P = double(-leps);
    const int64_t kx = (-leps + 16 + 130 + 63) / 64, kc = (p.rel_c + 130 + 63) / 64, kq = 2 - ((leps - 8) >> 6);
    double t[8];
    for (double &x : t) x = 1e30;
    for (int r = 0; r < reps; ++r) {
        double a;
        a = now(); { constant_plan q; constant_query(constant_id::gamma, leps, lim, sw, q); } t[0] = std::min(t[0], now() - a);
        a = now(); { digits_plan q; constant_digits_query(constant_id::gamma, digits, lim, sw, q); } t[1] = std::min(t[1], now() - a);
        a = now();
        for (uint64_t c = 1; c <= (P < 131072 ? 1 : 15); c += 2) { uint64_t n = c; while (double(n) < (P + 3 + std::log2(24.0)) / (8 * 1.4426950408889634)) n *= 2; sink += harmonic_terms(n, P + 5); }
        t[2] = std::min(t[2], now() - a);
        a = now(); sink += harmonic_terms(p.bm_n, P + 5); t[3] = std::min(t[3], now() - a);
        a = now(); { series_facts F{}; series_analyze(bm_refinement(p.bm_n), F); sink += F.term.begin; } t[4] = std::min(t[4], now() - a);
        a = now(); mulf(kx, w); mulf(kc, w); t[5] = std::min(t[5], now() - a);
        a = now(); divf(kq, kx, w); divf(kq, kx - 1, w); divf(kc, kx, w); divf(kc, kx + 1, w); t[6] = std::min(t[6], now() - a);
    }
    std::printf("%7llu W%-2u us: constant_query %.1f digits_query %.1f (layout %.1f) | n search %.1f harmonic_terms %.1f "
                "analyze C %.1f mul frames %.1f div frames %.1f | kx %lld kc %lld kq %lld\n", (unsigned long long)digits, w,
                t[0] * 1e6, t[1] * 1e6, (t[1] - t[0]) * 1e6, t[2] * 1e6, t[3] * 1e6, t[4] * 1e6, t[5] * 1e6, t[6] * 1e6,
                (long long)kx, (long long)kc, (long long)kq);
    return sink == 7;
}
