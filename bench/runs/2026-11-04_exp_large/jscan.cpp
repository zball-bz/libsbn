// The bit-burst chunks J before the sinh series (README.md 3), forced 0..4, at k = n + 1 (x in [1/2, 1), 64 n bits),
// against FLINT 3.7 mp_real_exp_bits at 64 n bits; the default rule's J marked. 9 calls per J, the best; 8 inputs in
// turn. fexp_j.cpp is src/plan/fexp.cpp with chunks_of forced by a variable (README.md 3 has the command; the run was on
// the same code under namespace sbn4::series, before the move to plan/).
#include "fexp_j.cpp"
#include "region/region.hpp"
#include <flint/mp_real.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::printf("%5s %9s | %9s %9s %9s %9s %9s | rule J | best/FLINT\n", "n", "FLINT us", "J0", "J1", "J2", "J3", "J4");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        constexpr int NI = 8;
        std::vector<std::vector<uint64_t>> m(NI, std::vector<uint64_t>(size_t(n) + 4));
        std::vector<sbn4::fp::fx> xs;
        for (auto &v : m) { for (long i = 0; i < n; ++i) v[size_t(i)] = nx(); v[size_t(n) - 1] |= uint64_t(1) << 63; xs.push_back({v.data(), 0, uint64_t(n)}); }
        const int64_t leps = -64 * n + 2;
        std::vector<uint64_t> z(size_t(n) + 16);
        double t[5];
        for (int J = 0; J <= 4; ++J) {
            sbn4::plan::g_forceJ = J;
            sbn4::fp::fxr out;
            double best = 1e30;
            for (int r = 0; r < 9; ++r) {
                const double a = now();
                for (int i = 0; i < NI; ++i) if (!sbn4::fp::exp(reg.exec(), out, z.data(), xs[size_t(i)], leps).ok()) return 3;
                best = std::min(best, (now() - a) / NI);
            }
            t[J] = best;
        }
        sbn4::plan::g_forceJ = -1;
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        double tf = 1e30;
        for (int r = 0; r < 9; ++r) {
            double s = 0;
            for (int i = 0; i < NI; ++i) {
                _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(m[size_t(i)].data()), n, -64 * n);
                const double a = now(); mp_real_exp_bits(yf, xf, 64 * n); s += now() - a;
            }
            tf = std::min(tf, s / NI);
        }
        mp_real_clear(xf), mp_real_clear(yf);
        const int rj = sbn4::plan::chunks_of(n + 1);
        const double bt = *std::min_element(t, t + 5);
        std::printf("%5ld %9.1f | %9.1f %9.1f %9.1f %9.1f %9.1f |   %d    | %.3f (rule %.3f)\n", n, tf * 1e6, t[0] * 1e6, t[1] * 1e6, t[2] * 1e6,
                    t[3] * 1e6, t[4] * 1e6, rj, bt / tf, t[rj] / tf);
    }
}
