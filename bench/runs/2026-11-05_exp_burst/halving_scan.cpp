// (README.md 2) argument halving r before the burst (exp(f / 2^r)^(2^r)), r 0..32, n = 0, 4 inputs, best of 3
#include "fexp_r.cpp"   // README.md 2: src/plan/fexp.cpp with the halving r (g_r) in burst_exp
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    const int rs[] = {0, 4, 8, 12, 16, 20, 24, 32};
    std::printf("%6s |", "n"); for (int r : rs) std::printf("   r=%-3d  ", r); std::printf("| best\n");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        constexpr int NI = 4;
        std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
        std::vector<sbn4::fp::fx> xs;
        for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; xs.push_back({v.data(), 0, uint64_t(n)}); }
        const int64_t leps = -64 * n + 2;
        std::vector<uint64_t> z(size_t(n) + 16), z0(size_t(n) + 16);
        std::printf("%6ld |", n);
        double best = 1e30; int br = 0;
        for (int r : rs) {
            sbn4::plan::g_r = r;
            sbn4::fp::fxr out, o0;
            double t = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double a = now();
                for (int i = 0; i < NI; ++i) if (!sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[size_t(i)], leps, false).ok()) return 3;
                t = std::min(t, (now() - a) / NI);
            }
            // check against r = 0 on input 3 (top limbs)
            sbn4::plan::g_r = 0; (void)sbn4::plan::fp_exp_fresh(reg.exec(), o0, z0.data(), xs[3], leps, false);
            sbn4::plan::g_r = r; (void)sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[3], leps, false);
            const bool same = out.e == o0.e && z[size_t(n) - 1] == z0[size_t(n) - 1] && z[size_t(n) - 2] == z0[size_t(n) - 2];
            std::printf(" %8.0f%c ", t * 1e6, same ? ' ' : '!');
            if (t < best) best = t, br = r;
        }
        std::printf("| r=%d\n", br);
    }
}
