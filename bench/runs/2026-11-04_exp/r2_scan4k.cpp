// scratch: per-W timings of exp_frac_rm over R (around the band rule), m 3..8, both factor forms; machine-readable
#include "core/fp/exp.cpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(8L, long(1.0e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 5; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    const int Rs[] = {16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320};
    std::vector<int> Ws;
    for (int W = 11; W <= 96; ++W) Ws.push_back(W);
    for (int W = 112; W <= 513; W += 16) Ws.push_back(W);
    Ws.push_back(513);
    for (int W : Ws) {
        std::vector<std::vector<limb>> ts(4096, std::vector<limb>(W + 8));
        for (auto &t : ts) { for (int64_t i = 0; i < W; ++i) t[i] = nx(); t[W - 1] = nx() % 0xb17217f7d1cf79abull; }
        std::vector<limb> y(W + 8), ws(size_t(frac_ws(W, 32)) + 64);
        const frac_params d = params.p[W];
        int k = 0;
        for (int R : Rs) {
            if (R > 64 * (W - 1) || R > RMAX || 4 * R < d.R || R > 2 * d.R || (W <= 24 && R < 16)) continue;
            const int N = terms_c(W, R);
            for (int m = 3; m <= 8; ++m) {
                if (m > N + 1) continue;
                for (int pf = 0; pf < 2; ++pf) {
                    if (pf == 1 && W < 28) continue;
                    if (pf == 0 && W > 160) continue;
                    const frac_params p{R, N, m, pf == 1};
                    const double c = best([&] { asm volatile("" ::: "memory"); exp_frac_rm(ts[k++ & 4095].data(), W, p, y.data(), ws.data()); });
                    std::printf("%d %d %d %d %.1f\n", W, R, m, pf, c);
                }
            }
        }
        std::fflush(stdout);
    }
}
