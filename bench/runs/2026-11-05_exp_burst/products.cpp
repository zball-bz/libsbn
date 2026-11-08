// (README.md 2) the full product n x n (sbn4::mul) against the fp high product's top n limbs (fp::mul at k = n)
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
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
        std::vector<uint64_t> a(static_cast<size_t>(n)), b(static_cast<size_t>(n)), r(static_cast<size_t>(2 * n + 8));
        for (auto &v : a) v = nx();
        for (auto &v : b) v = nx();
        a.back() |= 1ull << 63; b.back() |= 1ull << 63;
        double tf = 1e30, th = 1e30, ts = 1e30;
        for (int rep = 0; rep < 7; ++rep) {
            double t0 = now();
            if (!sbn4::mul(reg.exec(), r.data(), a.data(), size_t(n), b.data(), size_t(n)).ok()) return 2;
            tf = std::min(tf, now() - t0);
            const sbn4::fp::fx A{a.data(), 0, uint64_t(n)}, B{b.data(), 0, uint64_t(n)};
            sbn4::fp::fxr out;
            t0 = now();
            if (!sbn4::fp::mul(reg.exec(), out, r.data(), A, B, -64 * n + 2).ok()) return 3;
            th = std::min(th, now() - t0);
            t0 = now();
            if (!sbn4::fp::sqr(reg.exec(), out, r.data(), A, -64 * n + 2).ok()) return 3;
            ts = std::min(ts, now() - t0);
        }
        std::printf("n %6ld: full %8.1f us, fp high %8.1f us (%.2f), fp high square %8.1f us (%.2f)\n", n, tf * 1e6, th * 1e6, th / tf, ts * 1e6, ts / tf);
    }
}
