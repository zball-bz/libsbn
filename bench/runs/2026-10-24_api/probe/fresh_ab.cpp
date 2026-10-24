// Fresh-call A/B probe (2026-10-24, mul-api): one arm per build. OLD: plan::mul at dfb1fe40 (main); NEW: sbn4::mul /
// sbn4::sqr. Prints the median ns per call of 9 samples per (op, n), 4 operand sets in turn, W1.
#if OLD
#include "plan/mul.hpp"
#define MUL(e, r, a, n, b) sbn4::plan::mul(e, r, a, n, b, n)
#define SQR(e, r, a, n) sbn4::plan::mul(e, r, a, n, a, n)
#else
#include "api/mul.hpp"
#define MUL(e, r, a, n, b) sbn4::mul(e, r, a, n, b, n)
#define SQR(e, r, a, n) sbn4::sqr(e, r, a, n)
#endif
#include "region/region.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

using sbn4::core::limb;
static double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
static uint64_t st = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; }

int main(int argc, char **argv) {
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!reg.create(o).ok()) return 1;
    const sbn4::exec &e = reg.exec();
    for (int i = 1; i < argc; ++i) {
        const size_t n = size_t(atol(argv[i]));
        std::vector<limb> a(4 * n), b(4 * n), r(8 * n + 8);
        for (auto &x : a) x = rnd();
        for (auto &x : b) x = rnd();
        for (int sq = 0; sq < 2; ++sq) {
            const size_t calls = std::max<size_t>(20, size_t(4e6 / (double(n) * 12)));
            double s[9];
            for (int k = 0; k < 9 + 2; ++k) {
                const double t0 = now_ns();
                for (size_t c = 0; c < calls; ++c) {
                    limb *R = r.data() + (c & 3) * 2 * n;
                    const limb *A = a.data() + (c & 3) * n, *B = b.data() + (c & 3) * n;
                    if (sq) (void)SQR(e, R, A, n);
                    else (void)MUL(e, R, A, n, B);
                }
                if (k >= 2) s[k - 2] = (now_ns() - t0) / double(calls);
            }
            std::sort(s, s + 9);
            std::printf("%s %zu %.2f\n", sq ? "sqr" : "mul", n, s[4]);
        }
    }
    return 0;
}
