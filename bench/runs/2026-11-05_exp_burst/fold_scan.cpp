// (README.md 7) x = n + f, the integer part folded into the top chunk against e^n (division and powers), 3 inputs, best of 3
#include "fexp_nf.cpp"   // README.md 7: src/plan/fexp.cpp with NFOLD as the global g_nfold
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::printf("n %6ld:", n);
        for (uint64_t ip : {0ull, 1ull, 2ull, 3ull, 5ull, 8ull, 12ull, 16ull}) {
            constexpr int NI = 3;
            std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
            std::vector<sbn4::fp::fx> xs;
            for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; v[size_t(n)] = ip; xs.push_back({v.data(), ip ? 1 : 0, uint64_t(ip ? n + 1 : n)}); }
            const int64_t leps = 64 * (sbn4::fp::exp_top(xs[0]) - n) + 2;
            std::vector<uint64_t> z(size_t(n) + 16);
            double t[2];
            for (int fold = 0; fold < 2; ++fold) {
                sbn4::plan::g_nfold = fold ? 16 : 0;
                sbn4::fp::fxr out;
                t[fold] = 1e30;
                for (int r = 0; r < 3; ++r) {
                    const double a = now();
                    for (int i = 0; i < NI; ++i) if (!sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[size_t(i)], leps, false).ok()) return 3;
                    t[fold] = std::min(t[fold], (now() - a) / NI);
                }
            }
            std::printf("  int %llu: e^n %.0f fold %.0f", (unsigned long long)ip, t[0] * 1e6, t[1] * 1e6);
        }
        std::printf("\n");
    }
}
