// the route by the total at one total, different splits (W tuning)
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <vector>
using namespace sbn4; using namespace sbn4::plan; using core::limb;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(3, &cs); sched_setaffinity(0, sizeof cs, &cs);
    region reg; region_options o; o.bytes = uint64_t(4) << 30; if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    tuning W = default_tuning(); W.unbal = {}; for (auto &w : W.unbal_w) w = {}; W.bcost = {};
    std::vector<limb> A(1 << 23), B(1 << 22), R((1 << 23) + (1 << 22));
    uint64_t x = 1; for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x; for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (int i = 1; i < argc; ++i) {
        const size_t t = std::strtoull(argv[i], nullptr, 10);
        std::printf("total %zu:", t);
        for (size_t k : {3u, 8u, 16u, 32u}) {
            const size_t bn = t / (k + 1), an = t - bn;
            double v[5];
            for (int r = 0; r < 5; ++r) { (void)mul_fresh(e, R.data(), A.data(), an, B.data(), bn, false, W); const double t0 = now(); (void)mul_fresh(e, R.data(), A.data(), an, B.data(), bn, false, W); v[r] = now() - t0; }
            std::sort(v, v + 5);
            std::printf("  k %zu: %.0f", k, v[2]);
        }
        std::printf("\n");
    }
}
