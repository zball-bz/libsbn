// (README.md 2) word-leaf lengths: chunk L = 1 (l1), L = 2 (l2), e's unit leaves (lu); n = 0 and n = 5, 4 inputs, best of 3
#include "fexp_l.cpp"   // README.md 2: src/plan/fexp.cpp with the leaf lengths g_l1, g_l2, g_lu
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    struct P { uint64_t l1, l2, lu; } ps[] = {{32,16,32},{16,16,32},{64,16,32},{32,8,32},{32,32,32},{32,16,64},{32,16,128},{32,16,256}};
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        for (uint64_t ip : {0ull, 5ull}) {
            constexpr int NI = 4;
            std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
            std::vector<sbn4::fp::fx> xs;
            for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; v[size_t(n)] = ip; xs.push_back({v.data(), ip ? 1 : 0, uint64_t(ip ? n + 1 : n)}); }
            const int64_t leps = 64 * (sbn4::fp::exp_top(xs[0]) - n) + 2;
            std::vector<uint64_t> z(size_t(n) + 16);
            std::printf("n %6ld int %llu:", n, (unsigned long long)ip);
            for (auto &p : ps) {
                sbn4::plan::g_l1 = p.l1, sbn4::plan::g_l2 = p.l2, sbn4::plan::g_lu = p.lu;
                sbn4::fp::fxr out;
                double t = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    const double a = now();
                    for (int i = 0; i < NI; ++i) if (!sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[size_t(i)], leps, false).ok()) return 3;
                    t = std::min(t, (now() - a) / NI);
                }
                std::printf("  %llu/%llu/%llu %.0f", (unsigned long long)p.l1, (unsigned long long)p.l2, (unsigned long long)p.lu, t * 1e6);
            }
            std::printf("\n");
        }
    }
}
