#include "plan/fexp.hpp"
#ifdef EXP_PLAN_COUNT
#include "plan/fexp_parts.hpp"
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
using namespace sbn4;
int main(int argc, char **argv) {
    const int64_t k = atoll(argv[1]);
    const unsigned W = unsigned(atoi(argv[2]));
    const int reps = argc > 3 ? atoi(argv[3]) : 100;
    plan::fp_exp_plan p;
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!plan::fp_exp_query(k + (r & 1), false, plan::mul_limits{0, W}, p).ok()) return 2;
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("k %lld W%u: query %.1f us, quote %.1f V\n", (long long)k, W, best, p.frame_bytes / (8.0 * k));
#ifdef EXP_PLAN_COUNT
    auto &c = plan::fparts::pcount;
    std::printf("  per query: slot misses %.1f (%.1f us), states %.1f, dps %.1f, chunk_ns calls %.1f\n", double(c.slot_miss) / reps,
                double(c.slot_ns) / 1e3 / reps, double(c.states) / reps, double(c.dps) / reps, double(c.chunk_ns_calls) / reps);
#endif
}
