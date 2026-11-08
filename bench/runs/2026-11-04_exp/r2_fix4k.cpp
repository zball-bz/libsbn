// scratch: the fixed kernels (r_fixed, EXP_R_FIXED) vs exp_frac_rm under 4096 rotating inputs, W 5..12
#include "core/fp/exp.cpp"
#include <cstdio>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(8L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main() {
    for (int W = 5; W <= 12; ++W) {
        std::vector<std::vector<limb>> ts(4096, std::vector<limb>(W + 8));
        for (auto &t : ts) { for (int64_t i = 0; i < W; ++i) t[i] = nx(); t[W - 1] = nx() % 0xb17217f7d1cf79abull; }
        std::vector<limb> y(W + 8), ws(size_t(frac_ws(W, 32)) + 64);
        int k = 0;
        std::printf("W %2d:", W);
        if (W <= FIXED_W) std::printf(" fixed(R %d) %6.0f |", r_fixed(W), best([&] { asm volatile("" ::: "memory"); fixed_fns[size_t(W - 1)](ts[k++ & 4095].data(), y.data()); }));
        for (int R : {16, 24, 32}) for (int m : {4, 6}) {
            const frac_params p{R, terms_c(W, R), m, false};
            std::printf(" R%d m%d %6.0f", R, m, best([&] { asm volatile("" ::: "memory"); exp_frac_rm(ts[k++ & 4095].data(), W, p, y.data(), ws.data()); }));
        }
        std::printf("\n");
    }
}
