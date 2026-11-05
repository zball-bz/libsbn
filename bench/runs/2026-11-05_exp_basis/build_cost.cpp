// (README.md 2) the basis's build at k limbs for n primes: best of R builds, the block's and the frame's size
// usage: build_cost R K N...
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 36; if (!reg.create(o).ok()) return 1;
    const int R = atoi(argv[1]);
    const int64_t k = atol(argv[2]);
    for (int i = 3; i < argc; ++i) {
        const unsigned n = unsigned(atoi(argv[i]));
        series::exp_basis_plan p;
        if (!series::exp_basis_query(n, k, {0, 1}, p).ok()) { std::printf("k %lld n %u: query failed\n", (long long)k, n); continue; }
        void *b = aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
        double best = 1e30;
        for (int r = 0; r < R; ++r) { const double t = now(); series::exp_basis_build(p, reg.exec(), b); best = std::min(best, now() - t); }
        plan::fp_exp_basis v;
        const bool ok = plan::fp_exp_basis_open(b, p.bytes, v).ok();
        std::printf("k %6lld n %2u: build %9.3f ms  block %8.3f MB  frame %7.3f MB  levels %3u  L %lld %s\n", (long long)k, n,
                    best * 1e3, double(p.bytes) / 1e6, double(p.frame_bytes) / 1e6, p.levels, (long long)p.L, ok ? "" : "OPEN FAILED");
        std::fflush(stdout);
        free(b);
    }
}
