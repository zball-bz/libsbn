// (README.md 7) the top limb's split (bit widths), n = 0, 4 inputs, best of 3
#include "fexp_sp.cpp"   // README.md 7: src/plan/fexp.cpp with TOP_SPLIT as the global g_split
#include "region/region.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    const int S[][5] = {{64}, {32, 32}, {24, 40}, {40, 24}, {16, 48}, {16, 16, 32}, {20, 20, 24}, {12, 20, 32}, {8, 24, 32}};
    std::printf("%6s |", "n"); for (auto &sp : S) { char b[32] = ""; for (int k = 0; k < 5 && sp[k]; ++k) std::sprintf(b + std::strlen(b), "%s%d", k ? "+" : "", sp[k]); std::printf(" %9s", b); } std::printf("\n");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        constexpr int NI = 4;
        std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
        std::vector<sbn4::fp::fx> xs;
        for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; xs.push_back({v.data(), 0, uint64_t(n)}); }
        const int64_t leps = -64 * n + 2;
        std::vector<uint64_t> z(size_t(n) + 16);
        std::printf("%6ld |", n);
        for (auto &sp : S) {
            for (int k = 0; k < 5; ++k) sbn4::plan::g_split[k] = sp[k];
            sbn4::fp::fxr out;
            double t = 1e30;
            for (int r = 0; r < 3; ++r) {
                const double a = now();
                for (int i = 0; i < NI; ++i) if (!sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[size_t(i)], leps, false).ok()) return 3;
                t = std::min(t, (now() - a) / NI);
            }
            std::printf(" %9.0f", t * 1e6);
        }
        std::printf("\n");
    }
}
