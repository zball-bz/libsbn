// mul_query's time per shape: default tables vs the same without the unbalanced routes
#include "plan/mul.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
using namespace sbn4::plan;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(3, &cs); sched_setaffinity(0, sizeof cs, &cs);
    const tuning &D = default_tuning();
    tuning W = D; W.unbal = {}; for (auto &w : W.unbal_w) w = {}; W.bcost = {};
    for (int i = 1; i < argc; ++i) {
        size_t an = 0, bn = 0; std::sscanf(argv[i], "%zu:%zu", &an, &bn);
        double t[2];
        for (int c = 0; c < 2; ++c) {
            const tuning &tu = c ? W : D;
            mul_plan p; double best = 1e300;
            for (int r = 0; r < 7; ++r) {
                const double t0 = now();
                for (int k = 0; k < 20000; ++k) { (void)mul_query(an, bn, false, {}, p, tu); asm volatile("" ::: "memory"); }
                best = std::min(best, (now() - t0) / 20000);
            }
            t[c] = best;
            if (!c) std::printf("%zu x %zu tier %u kernel %u: ", an, bn, unsigned(p.tier), unsigned(p.kernel));
        }
        std::printf("query D %.0f ns, W %.0f ns\n", t[0], t[1]);
    }
}
