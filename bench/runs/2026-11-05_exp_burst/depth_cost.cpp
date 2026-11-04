// (README.md 9) fp::exp(f) at k limbs for f < 2^-R (what a reduction to 2^-R leaves the burst), 4 inputs, best of 3
#include "api/fp.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ci = 1; ci < argc; ++ci) {
        const long k = atol(argv[ci]);
        std::printf("k %6ld:", k);
        for (int R : {0, 32, 52, 62, 83, 100, 116, 150, 185}) {
            // f = m 2^-(64 n + R'): k + 2 fraction limbs below 2^-R (R = 64 e + r)
            const int e = R / 64, r = R % 64;
            constexpr int NI = 4;
            std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(k) + 8));
            std::vector<sbn4::fp::fx> xs;
            for (auto &v : m) {
                for (long i = 0; i < k + 2; ++i) v[size_t(i)] = nx();
                v[size_t(k + 1)] = (v[size_t(k + 1)] >> r) | (uint64_t(1) << (63 - r));   // top bit at 2^-(R+1)
                xs.push_back({v.data(), -e, uint64_t(k + 2)});
            }
            const int64_t leps = 64 * (1 - k) + 2;   // exp(f) in [1, 2): k limbs
            std::vector<uint64_t> z(size_t(k) + 16);
            sbn4::fp::fxr out;
            double t = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double a = now();
                for (int i = 0; i < NI; ++i) if (!sbn4::fp::exp(reg.exec(), out, z.data(), xs[size_t(i)], leps).ok()) return 3;
                t = std::min(t, (now() - a) / NI);
            }
            std::printf("  R %d: %.0f", R, t * 1e6);
        }
        std::printf(" (us)\n");
    }
}
