// The burst method's phases: e^n, the chunks (each), the sinh rest, the division (README.md 2)
#include "fexp_t.cpp"   // README.md 2: src/plan/fexp.cpp with phase timers g_ph, g_nch
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        for (uint64_t ip : {0ull, 5ull}) {
            std::vector<uint64_t> m(size_t(n) + 4);
            for (long i = 0; i < n; ++i) m[size_t(i)] = nx();
            m[size_t(n) - 1] |= uint64_t(1) << 63;
            m[size_t(n)] = ip;
            const sbn4::fp::fx x{m.data(), ip ? 1 : 0, uint64_t(ip ? n + 1 : n)};
            const int64_t leps = 64 * (sbn4::fp::exp_top(x) - n) + 2;
            std::vector<uint64_t> z(size_t(n) + 16);
            sbn4::fp::fxr out;
            const int R = 5;
            (void)sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), x, leps, false);
            for (auto &v : sbn4::plan::g_ph) v = 0;
            const double t0 = sbn4::plan::nowp();
            for (int r = 0; r < R; ++r) (void)sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), x, leps, false);
            const double tt = (sbn4::plan::nowp() - t0) / R;
            std::printf("n %6ld int %llu: total %8.0f us | e^n %6.0f chunks %7.0f sinh %6.0f div %6.0f | per chunk:", n, (unsigned long long)ip, tt * 1e6,
                        sbn4::plan::g_ph[0] / R * 1e6, sbn4::plan::g_ph[1] / R * 1e6, sbn4::plan::g_ph[2] / R * 1e6, sbn4::plan::g_ph[3] / R * 1e6);
            for (int j = 0; j < sbn4::plan::g_nch; ++j) std::printf(" %.0f", sbn4::plan::g_ph[10 + j] / R * 1e6);
            std::printf("\n");
        }
    }
}
