#include "series/constant.hpp"
#include "series/harmonic.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1]));
    const uint64_t digits = strtoull(argv[2], nullptr, 10);
    series_limits lim; lim.threads = w; series_switches sw;
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - 64;
    constant_plan p;
    if (!constant_query(constant_id::gamma, leps, lim, sw, p).ok()) return 1;
    std::printf("n %llu m %u comps %u terms %llu blocks %u tree %u groups %u\n", (unsigned long long)p.bm_n, p.bm_m, p.n,
                (unsigned long long)p.h.terms, p.h.blocks, p.h.tree, p.h.groups);
    for (unsigned i = 0; i < p.n; ++i) {
        double best = 1e30;
        for (int r = 0; r < 40; ++r) { const double a = now(); series_plan q; series_query(p.comp[i].F, p.comp[i].bits, lim, sw, q); best = std::min(best, now() - a); }
        std::printf("  comp %u bits %.0f terms [%llu, %llu) query %.1f us\n", i, p.comp[i].bits, (unsigned long long)p.comp[i].F.term.begin,
                    (unsigned long long)p.comp[i].end, best * 1e6);
    }
    double best = 1e30;
    for (int r = 0; r < 40; ++r) { const double a = now(); harmonic_plan q; harmonic_query(p.bm_n, p.h.terms, p.h.bits, lim, sw, q); best = std::min(best, now() - a); }
    std::printf("  harmonic query %.1f us\n", best * 1e6);
}
