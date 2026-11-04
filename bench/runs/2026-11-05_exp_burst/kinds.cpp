// (README.md 7) where the burst's time goes: per phase (e, chunk 0, chunks 1+, sinh, division) and per kind
#include "fexp_i.cpp"   // README.md 7: src/plan/fexp.cpp with timers per phase, product kind and depth
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    const char *ph[] = {"e", "chunk0", "chunks1+", "sinh", "div"}, *kd[] = {"TL*Q", "pw*T", "QL*Q", "vadd", "leaf", "pwtab", "up/dn", "all"};
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<uint64_t> m(size_t(n) + 4);
        for (long i = 0; i < n; ++i) m[size_t(i)] = nx();
        m[size_t(n) - 1] |= uint64_t(1) << 63;
        m[size_t(n)] = 5;
        const sbn4::fp::fx x{m.data(), 1, uint64_t(n + 1)};
        const int64_t leps = 64 * (sbn4::fp::exp_top(x) - n) + 2;
        std::vector<uint64_t> z(size_t(n) + 16);
        sbn4::fp::fxr out;
        (void)sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), x, leps, false);
        for (auto &r : sbn4::plan::g_t) for (auto &v : r) v = 0;
        for (auto &r : sbn4::plan::g_c) for (auto &v : r) v = 0;
        const int R = 5;
        const double t0 = sbn4::plan::nowp();
        for (int r = 0; r < R; ++r) (void)sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), x, leps, false);
        const double tt = (sbn4::plan::nowp() - t0) / R;
        std::printf("n %ld (x = 5.x): total %.0f us\n", n, tt * 1e6);
        for (int p = 0; p < 5; ++p) {
            double s = 0;
            for (int k = 0; k < 8; ++k) s += sbn4::plan::g_t[p][k];
            if (s == 0) continue;
            std::printf("  %-9s %7.0f us (%4.1f %%):", ph[p], s / R * 1e6, 100 * s / R / tt);
            for (int k = 0; k < 8; ++k) if (sbn4::plan::g_t[p][k] > 0) std::printf(" %s %.0f (%ld)", kd[k], sbn4::plan::g_t[p][k] / R * 1e6, sbn4::plan::g_c[p][k] / R);
            std::printf("\n");
        }
        for (int p = 0; p < 3; ++p) {
            std::printf("  %s by depth (TL*Q / pw*T / QL*Q us):", ph[p]);
            for (int d = 0; d < 14; ++d) std::printf(" d%d %.0f/%.0f/%.0f", d, sbn4::plan::g_lv[p][0][d] / R * 1e6, sbn4::plan::g_lv[p][1][d] / R * 1e6, sbn4::plan::g_lv[p][2][d] / R * 1e6);
            std::printf("\n");
        }
        for (auto &a : sbn4::plan::g_lv) for (auto &b : a) for (auto &v : b) v = 0;
    }
}
