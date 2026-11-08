// Scratch probe (bench/runs/2026-11-04_exp/README.md section 5): the table-free exp path split into series_rect and the h
// squarings, an (h, m) scan, and the series at u < 2^-r (as if tables reduced it). Includes src/core/fp/exp.cpp for its
// internals; built against build/native/libsbn4.a with -Wl,--allow-multiple-definition, run 72 128 256 511.
#include "core/fp/exp.cpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static int terms(int64_t Wg, int h) { int lf = 0, N = 1; for (;; ++N) { lf += int(std::bit_width(unsigned(N + 1))) - 1; if (int64_t(N + 1) * h + lf >= 64 * Wg + 3) break; } return N; }
int main(int argc, char **argv) {
    for (int ci = 1; ci < argc; ++ci) {
        const int64_t W = atol(argv[ci]), Wg = W + 1;
        std::vector<limb> t(W + 8), u(Wg + 8), y(Wg + 8), q(Wg + 8), f(Wg + 8), ws(size_t(40) * (Wg + 8) + 64);
        for (int64_t i = 0; i < W; ++i) t[i] = nx();
        t[W - 1] >>= 2;   // < log 2
        const notab_params np = notab_for(W);
        const double tot = best([&] { asm volatile("" ::: "memory"); exp_frac_notab(t.data(), W, y.data(), ws.data()); });
        const double mh = best([&] { asm volatile("" ::: "memory"); core::mulhigh(q.data(), t.data(), t.data(), size_t(Wg)); });
        auto sq = [&](int h) { return best([&] { for (int64_t i = 0; i < Wg; ++i) f[i] = t[i % W] >> 3;
            for (int j = 0; j < h; ++j) { core::mulhigh(q.data(), f.data(), f.data(), size_t(Wg));
                for (int64_t i = Wg - 1; i > 0; --i) f[i] = (f[i] << 1) | (f[i - 1] >> 63); f[0] <<= 1;
                core::add_n(f.data(), f.data(), q.data(), size_t(Wg)); f[Wg - 1] &= ~limb(0) >> 4; } asm volatile("" ::: "memory"); }); };
        auto se = [&](int h, int m) { const int N = terms(Wg, h);
            for (int64_t i = 0; i < Wg; ++i) u[i] = t[i % W]; for (int z = 0; z < h / 64; ++z) u[Wg - 1 - z] = 0; u[Wg - 1 - h / 64] >>= (h % 64);   // < 2^-h
            return best([&] { asm volatile("" ::: "memory"); series_rect(u.data(), Wg, h, N, m, y.data(), ws.data()); }); };
        const double s0 = se(np.h, np.m), q0 = sq(np.h);
        std::printf("W %4ld  total %9.0f ns = %5.1f mulhigh | default h %d N %d m %d: series %8.0f (%4.1f mh) squarings %8.0f (%4.1f mh) rest %6.0f\n",
                    W, tot, tot / mh, np.h, np.N, np.m, s0, s0 / mh, q0, q0 / mh, tot - s0 - q0);
        double bt = 1e30; int bh = 0, bm = 0;
        for (int h = 8; h <= 64; h += 4) for (int m : {8, 12, 16, 20, 24, 32}) {
            if (m * m > 3 * terms(Wg, h)) continue;
            const double c = se(h, m) + sq(h);
            if (c < bt) bt = c, bh = h, bm = m;
        }
        std::printf("        best scan h %d m %d N %d: series+squarings %8.0f (%4.1f mh) vs default %8.0f: %.3f\n", bh, bm, terms(Wg, bh), bt, bt / mh, s0 + q0, bt / (s0 + q0));
        for (int r : {64, 128, 256, 320}) {   // a reduction to u < 2^-r with no squarings (FLINT's bitwise tables): the series alone
            int bm2 = 2; double b2 = 1e30; for (int m : {4, 6, 8, 10, 12, 16, 20, 24}) { if (m * m > 3 * terms(Wg, r) + 3) continue; const double c = se(r, m); if (c < b2) b2 = c, bm2 = m; }
            std::printf("        if u < 2^-%d by tables: N %4d, series %8.0f (%4.1f mh, m %d)\n", r, terms(Wg, r), b2, b2 / mh, bm2);
        }
        std::fflush(stdout);
    }
}
