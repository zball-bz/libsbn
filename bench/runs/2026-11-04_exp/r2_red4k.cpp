// scratch: exp_frac at the rule's parameters, 4096 arguments in turn (compiled with -DEXP_WINDOW_W=...)
#include "core/fp/exp.cpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(8L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 9; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    for (int ci = 1; ci < argc; ++ci) {
        const int W = atoi(argv[ci]);
        std::vector<std::vector<limb>> ts(4096, std::vector<limb>(W + 8));
        for (auto &t : ts) { for (int64_t i = 0; i < W; ++i) t[i] = nx(); t[W - 1] = nx() % 0xb17217f7d1cf79abull; }
        std::vector<limb> y(W + 8), ws(size_t(frac_ws(W, 32)) + 64);
        int k = 0;
        std::printf("%d %.1f\n", W, best([&] { asm volatile("" ::: "memory"); exp_frac(ts[k++ & 4095].data(), W, y.data(), ws.data()); }));
    }
}
