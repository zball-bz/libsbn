// scratch: FLINT 3.7's own exp kernels per method (read as a reference): _mp_real_exp_reduced(t < 2^-r, alg 1 rect,
// 2 sinh + sqrt, 3 one burst step, 4 full bit-burst, 0 auto), _mp_real_exp_notab (x in [0, 1), no tables), and the
// public mp_real_exp_bits (Diophantine reduction with the cached logs)
#include <flint/mp_real.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
extern "C" void _mp_real_exp_reduced(ulong *y, ulong *err, const ulong *t, slong n, flint_bitcnt_t r, int alg);
extern "C" void _mp_real_exp_notab(ulong *y, ulong *err, const ulong *x, slong n);
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(2L, long(3e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 3; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e6;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    std::printf("%6s | %9s | %9s | reduced r=64: %8s %8s %8s %8s %8s\n", "n", "exp_bits", "notab", "auto", "rect", "sinh", "1step", "burst");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<ulong> x(n + 4), t(n + 4), y(n + 8);
        for (long i = 0; i < n; ++i) x[i] = nx(), t[i] = nx();
        x[n - 1] >>= 1;   // x < 1/2 (in [0, 1))
        t[n - 1] = 0;     // t < 2^-64
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, x.data(), n, -64 * n);
        const double tb = best([&] { mp_real_exp_bits(yf, xf, 64 * n); });
        const double tn = best([&] { ulong e; _mp_real_exp_notab(y.data(), &e, x.data(), n); });
        double ta[5];
        for (int a = 0; a <= 4; ++a) ta[a] = best([&] { ulong e; _mp_real_exp_reduced(y.data(), &e, t.data(), n, 64, a); });
        std::printf("%6ld | %9.0f | %9.0f |               %8.0f %8.0f %8.0f %8.0f %8.0f\n", n, tb, tn, ta[0], ta[1], ta[2], ta[3], ta[4]);
        std::fflush(stdout);
        mp_real_clear(xf), mp_real_clear(yf);
    }
}
