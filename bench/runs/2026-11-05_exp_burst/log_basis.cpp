// (README.md 8) the 13 basis series log((x + 1) / x) (41-smooth Størmer pairs, stormer.py) at Wd limbs by the series engine,
// each its cheaper kind by the cost model; against e and log 2's own formula
#include "series/logn.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <memory>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    std::vector<uint64_t> xs;
    std::ifstream in(argv[1]);
    for (uint64_t x; in >> x;) xs.push_back(x);
    auto plan = std::make_unique<series::constant_plan>();
    auto run = [&](const series::constant_formula &cf, int64_t leps) {
        if (!series::constant_query(cf, leps, {0, 1}, {}, *plan).ok()) return -1.0;
        std::vector<fp::limb> z(size_t(plan->limbs) + 8);
        double best = 1e30;
        for (int r = 0; r < 3; ++r) { const double a = now(); (void)series::constant_execute(*plan, reg.exec(), z.data()); best = std::min(best, now() - a); }
        return best;
    };
    for (int ci = 2; ci < argc; ++ci) {
        const long Wd = atol(argv[ci]);
        const int64_t leps = -64 * Wd;
        double tot = 0;
        std::printf("Wd %6ld:", Wd);
        for (uint64_t x : xs) {
            series::log_formula f{};
            f.n = 0, f.count = 1, f.d = 1;
            uint32_t kind = 0;
            (void)series::log_pair_cost(x + 1, x, kind);
            f.term[0] = {x + 1, x, 1, kind, 0};
            const double t = run(series::log_constant(f), leps);
            if (t < 0) { std::printf(" [query failed %llu]", (unsigned long long)x); continue; }
            tot += t;
            std::printf(" %.2f%s", t * 1e3, kind ? "a" : "z");
        }
        series::log_formula f2, g2;
        (void)series::log_formula_query(2, f2, g2);
        const double tl2 = run(series::log_constant(f2), leps);
        const double te = run(series::constant_of(series::constant_id::e), leps);
        std::printf(" | 13 series %.2f ms (log 2 alone %.2f, e %.2f)\n", tot * 1e3, tl2 * 1e3, te * 1e3);
    }
}
