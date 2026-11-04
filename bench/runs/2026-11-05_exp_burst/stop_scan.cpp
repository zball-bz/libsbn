// (README.md 2) the burst method's sinh depth D_stop = Wd >> shift, shifts 3..11, x in [1/2, 1) (n = 0), 4 inputs in turn, best of 3
#include "fexp_s.cpp"   // README.md 2: src/plan/fexp.cpp with burst_stop read from g_shift
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::printf("%6s |", "n"); for (int sh = 3; sh <= 11; ++sh) std::printf("  >>%-2d   ", sh); std::printf("| best\n");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        constexpr int NI = 4;
        std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
        std::vector<sbn4::fp::fx> xs;
        for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; xs.push_back({v.data(), 0, uint64_t(n)}); }
        const int64_t leps = -64 * n + 2;
        std::vector<uint64_t> z(size_t(n) + 16);
        std::printf("%6ld |", n);
        double best = 1e30; int bs = 0;
        for (int sh = 3; sh <= 11; ++sh) {
            sbn4::plan::g_shift = sh;
            sbn4::fp::fxr out;
            double t = 1e30;
            for (int r = 0; r < 3; ++r) {
                const double a = now();
                for (int i = 0; i < NI; ++i) if (!sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[size_t(i)], leps, false).ok()) return 3;
                t = std::min(t, (now() - a) / NI);
            }
            std::printf(" %8.0f ", t * 1e6);
            if (t < best) best = t, bs = sh;
        }
        std::printf("| >>%d\n", bs);
    }
}
