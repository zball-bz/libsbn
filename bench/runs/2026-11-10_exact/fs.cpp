// The factorial's direct path against prime swing (bench/runs/2026-11-10_exact): src/special/gamma.cpp compiled into this
// probe with -DSBN4_FACT_DIRECT=0 (prime swing above the table's 25) or =1000000000 (single-limb steps throughout) and
// -DSBN4_GAMMA_INT_PROBE (the integer route always); Gamma(n) relative to p bits, ns per call, the best of 5 rounds of at
// least 20 ms.
// usage: fs p n ...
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
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    gamma_int_nmax_probe = uint64_t(1) << 41;
    region reg;
    region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 5;
    const exec &e = reg.exec();
    const long p = atol(argv[1]);
    for (int i = 2; i < argc; ++i) {
        const uint64_t n = strtoull(argv[i], nullptr, 0);
        limb v = n;
        const fx x{&v, 1, 1};
        const int64_t leps = int64_t(std::floor(std::lgamma(double(n)) / 0.6931471805599453)) - p;
        std::vector<uint64_t> z(size_t(gamma_need(x, leps, gamma_fn::gamma)) + 4);
        double best = 1e30;
        for (int r = 0; r < 5; ++r) {
            int reps = 1;
            for (;;) {
                const double t0 = now();
                for (int k = 0; k < reps; ++k) {
                    frame_scope sc(e.stack);
                    fxr out{0, 0};
                    if (!gamma_call(e, out, z.data(), x, leps, gamma_fn::gamma).ok()) return 8;
                }
                const double t = (now() - t0) / reps;
                if (now() - t0 > 0.02) {
                    best = std::min(best, t);
                    break;
                }
                reps *= 4;
            }
        }
        std::printf("%8llu %10.1f\n", (unsigned long long)n, best * 1e9);
        std::fflush(stdout);
    }
}
