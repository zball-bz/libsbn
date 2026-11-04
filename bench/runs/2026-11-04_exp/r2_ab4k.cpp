// scratch: same-process A/B of sbn4_fp_exp (working tree) vs old_fp_exp (78bd3176), interleaved rounds; equal precision
#include "core/fp/kernel.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static int NIN = 4096;
extern "C" sbn4::fp::fxr old_fp_exp(uint64_t *, const sbn4::fp::fx *, int64_t) noexcept;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double run(F &&f, long n) { const double a = now(); for (long i = 0; i < n; ++i) f(); return (now() - a) / double(n) * 1e9; }
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    std::printf("%5s | %9s %9s | %6s  (min over 9 interleaved rounds; 8 rotating inputs)\n", "limbs", "new", "old", "new/old");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<std::vector<uint64_t>> ms(NIN, std::vector<uint64_t>(size_t(n) + 4));
        for (auto &m : ms) { for (long i = 0; i < n; ++i) m[size_t(i)] = nx(); m[size_t(n) - 1] |= uint64_t(1) << 63; }
        std::vector<uint64_t> z(size_t(n) + 16), z2(size_t(n) + 16);
        const int64_t leps = -64 * n + 2;
        int k = 0;
        auto fnew = [&] { const sbn4::fp::fx x{ms[k++ % NIN].data(), 0, uint64_t(n)}; asm volatile("" ::: "memory"); (void)sbn4_fp_exp(z.data(), &x, leps); };
        auto fold = [&] { const sbn4::fp::fx x{ms[k++ % NIN].data(), 0, uint64_t(n)}; asm volatile("" ::: "memory"); (void)old_fp_exp(z.data(), &x, leps); };
        fnew(); const double a = now(); for (int i = 0; i < 16; ++i) fnew(); const double one = (now() - a) / 16;
        const long reps = std::max(16L, long(1.5e-3 / std::max(one, 1e-9)));
        double bn = 1e30, bo = 1e30;
        for (int r = 0; r < 9; ++r) {
            if (r & 1) { bo = std::min(bo, run(fold, reps)); bn = std::min(bn, run(fnew, reps)); }
            else { bn = std::min(bn, run(fnew, reps)); bo = std::min(bo, run(fold, reps)); }
        }
        // results agree within the contract (both within 2^leps of exp(x)): compare
        long maxd = 0;
        for (int t = 0; t < 8 && t < NIN; ++t) {
            const sbn4::fp::fx x{ms[t].data(), 0, uint64_t(n)};
            const auto r1 = sbn4_fp_exp(z.data(), &x, leps), r2 = old_fp_exp(z2.data(), &x, leps);
            if (r1.e != r2.e || r1.ns != r2.ns) maxd = 1L << 40;
            else { const long d = long(z[0] - z2[0]); maxd = std::max(maxd, std::labs(d)); }
        }
        std::printf("%5ld | %9.1f %9.1f | %6.3f   (|new - old| low limb <= %ld)\n", n, bn, bo, bn / bo, maxd);
        std::fflush(stdout);
    }
}
