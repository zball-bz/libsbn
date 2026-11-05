// (README.md 7) fp::exp without a basis at k <= 4101 (the table's greedy reduction): stage by stage, best of R rounds per input;
// the greedy's own final dot (13 primes over Wd) by the formula's cost is in 'reduce'
#include "api/fp.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
extern "C" { extern double sbt[8]; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    const int R = atoi(argv[1]), A = atoi(argv[2]);
    const char *nm[8] = {"log2", "reduce", "-", "P,Q", "burst", "sinh", "mul", "div"};
    for (int ai = 3; ai < argc; ++ai) {
        const int64_t k = atol(argv[ai]);
        uint64_t rng = 0x243f6a8885a308d3ull ^ uint64_t(k); auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        std::vector<std::vector<uint64_t>> xd(A);
        std::vector<fp::fx> xs;
        for (int i = 0; i < A; ++i) {
            xd[i].resize(size_t(k) + 2);
            for (auto &w : xd[i]) w = nx();
            xd[i][size_t(k) - 1] |= uint64_t(1) << 63;
            xs.push_back({xd[i].data(), 0, uint64_t(k) | (i & 1 ? fp::sign_bit : 0)});
        }
        std::vector<uint64_t> z(size_t(k) + 16);
        double st[8] = {}, tot = 0;
        for (int i = 0; i < A; ++i) {
            double bt = 1e30, bs[8];
            for (int r = 0; r < R; ++r) {
                for (double &d : sbt) d = 0;
                const int64_t leps = 64 * (fp::exp_top(xs[i]) - k) + 2;
                fp::fxr out;
                const double t = now();
                if (!fp::exp(reg.exec(), out, z.data(), xs[i], leps).ok()) return 4;
                const double d = now() - t;
                if (d < bt) { bt = d; for (int j = 0; j < 8; ++j) bs[j] = sbt[j]; }
            }
            tot += bt / A;
            for (int j = 0; j < 8; ++j) st[j] += bs[j] / A;
        }
        double sum = 0;
        for (double d : st) sum += d;
        std::printf("k %5lld: total %8.1f us;", (long long)k, tot * 1e6);
        for (int j = 0; j < 8; ++j) if (j != 2) std::printf(" %s %.1f (%.2f%%)", nm[j], st[j] * 1e6, 100 * st[j] / tot);
        std::printf(" other %.1f\n", (tot - sum) * 1e6);
    }
}
