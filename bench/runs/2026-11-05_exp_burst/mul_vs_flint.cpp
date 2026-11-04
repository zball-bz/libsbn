// (README.md 7) n x n full products: v4 sbn4::mul, FLINT flint_mpn_mul, GMP mpn_mul (best of 9)
#include "api/mul.hpp"
#include "region/region.hpp"
extern "C" void flint_mpn_mul(unsigned long *, const unsigned long *, long, const unsigned long *, long);
#include <gmp.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 1; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<uint64_t> a(static_cast<size_t>(n)), b(static_cast<size_t>(n)), r(static_cast<size_t>(2 * n));
        for (auto &v : a) v = nx();
        for (auto &v : b) v = nx();
        double t4 = 1e30, tf = 1e30, tg = 1e30;
        for (int k = 0; k < 9; ++k) {
            double t0 = now(); (void)sbn4::mul(reg.exec(), r.data(), a.data(), size_t(n), b.data(), size_t(n)); t4 = std::min(t4, now() - t0);
            t0 = now(); flint_mpn_mul((unsigned long *)r.data(), (const unsigned long *)a.data(), n, (const unsigned long *)b.data(), n); tf = std::min(tf, now() - t0);
            t0 = now(); mpn_mul((mp_ptr)r.data(), (mp_srcptr)a.data(), n, (mp_srcptr)b.data(), n); tg = std::min(tg, now() - t0);
        }
        std::printf("n %6ld: v4 %8.1f us, FLINT %8.1f us (%.2f), GMP %8.1f us (%.2f)\n", n, t4 * 1e6, tf * 1e6, tf / t4, tg * 1e6, tg / t4);
    }
}
