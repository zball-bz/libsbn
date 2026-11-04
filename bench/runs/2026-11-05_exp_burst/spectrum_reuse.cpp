// (README.md 7) the power table's spectra reused across a chunk's nodes (not quoted: malloc), n = 0, 4 inputs, best of 3
#include "fexp_spc.cpp"   // README.md 7: src/plan/fexp.cpp with the power table's spectra cached per i in bs (malloc, not quoted)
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
        constexpr int NI = 4;
        std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
        std::vector<sbn4::fp::fx> xs;
        for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; xs.push_back({v.data(), 0, uint64_t(n)}); }
        const int64_t leps = -64 * n + 2;
        std::vector<uint64_t> z(size_t(n) + 16), z0(size_t(n) + 16);
        std::printf("n %6ld:", n);
        for (int64_t mn : {0, 256, 384, 768, 1536, 4096}) {
            sbn4::plan::g_spec = mn > 0;
            sbn4::plan::g_spec_min = mn;
            sbn4::fp::fxr out;
            double t = 1e30;
            sbn4::plan::g_napply = sbn4::plan::g_nfwd = 0;
            for (int r = 0; r < 3; ++r) {
                const double a = now();
                for (int i = 0; i < NI; ++i) if (!sbn4::plan::fp_exp_fresh(reg.exec(), out, z.data(), xs[size_t(i)], leps, false).ok()) return 3;
                t = std::min(t, (now() - a) / NI);
            }
            if (mn == 0) z0 = z;
            std::printf("  min %lld: %.0f us (%ld fwd, %ld apply)%s", (long long)mn, t * 1e6, sbn4::plan::g_nfwd / 12, sbn4::plan::g_napply / 12, z == z0 ? "" : " DIFF");
        }
        std::printf("\n");
    }
}
