// (README.md 7) the exact residual: fexp's dot against n submul_1/addmul_1 passes (same result checked), best of 7
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
extern "C" { void sb_babai(const sbn4::plan::fp_exp_basis *, const uint64_t *, int64_t, double, int64_t *);
void sb_dot(uint64_t *, const uint64_t *, int64_t, const int64_t *, const sbn4::plan::fp_exp_basis *);
void sb_dot2(uint64_t *, const uint64_t *, int64_t, const int64_t *, const sbn4::plan::fp_exp_basis *); }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 36; if (!reg.create(o).ok()) return 1;
    const int64_t k = atol(argv[1]);
    uint64_t rng = 0x9e3779b97f4a7c15ull ^ uint64_t(k); auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ai = 2; ai < argc; ++ai) {
        const unsigned n = unsigned(atoi(argv[ai]));
        series::exp_basis_plan p;
        if (!series::exp_basis_query(n, k, {0, 1}, p).ok()) return 2;
        void *b = aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
        series::exp_basis_build(p, reg.exec(), b);
        plan::fp_exp_basis v;
        if (!plan::fp_exp_basis_open(b, p.bytes, v).ok()) return 3;
        const int64_t Wd = k + 1;
        std::vector<uint64_t> tw(static_cast<size_t>(Wd)), a1(static_cast<size_t>(Wd) + 2), a2(static_cast<size_t>(Wd) + 2);
        for (auto &w : tw) w = nx();
        tw[size_t(Wd) - 1] %= 0xb333333333333300ull;
        int64_t c[64];
        sb_babai(&v, tw.data(), Wd, double(std::min<int64_t>(64 * Wd, plan::fp_exp_basis_wcap)), c);
        double t1 = 1e30, t2 = 1e30;
        for (int r = 0; r < 7; ++r) {
            double t = now();
            for (int i = 0; i < 4; ++i) sb_dot(a1.data(), tw.data(), Wd, c, &v);
            t1 = std::min(t1, (now() - t) / 4);
            t = now();
            for (int i = 0; i < 4; ++i) sb_dot2(a2.data(), tw.data(), Wd, c, &v);
            t2 = std::min(t2, (now() - t) / 4);
        }
        const bool same = std::memcmp(a1.data(), a2.data(), a1.size() * 8) == 0;
        std::printf("k %6lld n %2u: dot %8.1f us (%.2f ns/limb-row), mul_1 passes %8.1f us (%.2f ns), ratio %.3f, %s\n", (long long)k, n,
                    t1 * 1e6, t1 * 1e9 / (double(n) * Wd), t2 * 1e6, t2 * 1e9 / (double(n) * Wd), t2 / t1, same ? "same" : "DIFFER");
        free(b);
    }
}
