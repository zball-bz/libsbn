// mul_query's time per shape on each listed tuning blob ('-': the default tables) and on the default tables without the
// unbalanced routes and the cost planner (the route by the total). usage: qtime BLOB[,BLOB..] an:bn ...
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    std::vector<uint64_t> tbuf(1 << 19), sbuf(1 << 19);
    frame tf(tbuf.data(), tbuf.size() * 8), sf(sbuf.data(), sbuf.size() * 8);
    std::vector<const tuning *> T;
    for (char *p = std::strtok(argv[1], ","); p; p = std::strtok(nullptr, ",")) {
        const tuning *t = &default_tuning();
        if (std::strcmp(p, "-") && !tuning_load(tf, sf, p, t).ok()) return 1;
        T.push_back(t);
    }
    tuning W = default_tuning();
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    W.bcost = {};
    T.push_back(&W);
    for (int i = 2; i < argc; ++i) {
        size_t an = 0, bn = 0;
        std::sscanf(argv[i], "%zu:%zu", &an, &bn);
        std::printf("%zu x %zu:", an, bn);
        for (const tuning *tu : T) {
            mul_plan p;
            double best = 1e300;
            for (int r = 0; r < 7; ++r) {
                const double t0 = now();
                for (int k = 0; k < 20000; ++k) {
                    (void)mul_query(an, bn, false, {}, p, *tu);
                    asm volatile("" ::: "memory");
                }
                best = std::min(best, (now() - t0) / 20000);
            }
            std::printf("  %.0f ns (tier %u)", best, unsigned(p.tier));
        }
        std::printf("\n");
    }
}
