// Scratch probe (README section 5): series_rect's scalar part alone (addmul_1 per term, div1 on overflow, the same
// tapering) at the table-free parameters, and the 13..25 limb general path: exp_frac vs its series, m scanned.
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
int main() {
    // large: the scalar loop of series_rect alone (same tapering, same overflow rule), default notab params
    for (int64_t W : {72, 128, 256, 511}) {
        const int64_t Wg = W + 1;
        const notab_params np = notab_for(W);
        std::vector<limb> P(size_t(np.m + 1) * (Wg + 3)), T(Wg + 4), q(Wg + 4), a(Wg + 4);
        for (auto &x : P) x = nx() >> 8;
        for (auto &x : a) x = nx();
        const int m = np.m, N = np.N, R = np.h; const int nb = (N + 1 + m - 1) / m;
        long ndiv = 0, nlimbs = 0;
        auto scal = [&](bool dodiv, bool count) {
            limb d = 1;
            for (int b = nb - 1; b >= 0; --b) {
                const int64_t drop = (int64_t(b) * m * R) / 64, Wb = Wg - drop > 1 ? Wg - drop : 1, lo = Wg - Wb;
                for (int i = m - 1; i >= 0; --i) { const int j = b * m + i; if (j > N) continue;
                    const limb mult = limb(j + 1);
                    if ((u128(d) * mult) >> 64) { if (dodiv) div1(T.data() + lo, T.data() + lo, Wb + 2, d); d = 1; if (count) ++ndiv, nlimbs += Wb; }
                    d *= mult;
                    if (i) core::addmul_1(T.data() + lo, P.data() + i * (Wg + 3) + lo, size_t(Wb), d);
                }
            }
        };
        scal(true, true);
        const double mh = best([&] { asm volatile("" ::: "memory"); core::mulhigh(q.data(), a.data(), a.data(), size_t(Wg)); });
        const double tall = best([&] { asm volatile("" ::: "memory"); scal(true, false); });
        const double tmul = best([&] { asm volatile("" ::: "memory"); scal(false, false); });
        std::printf("W %4ld N %d m %d: scalar part %8.0f ns (%4.1f mh): addmul_1 %8.0f (%4.1f mh), div1 %8.0f (%4.1f mh, %ld calls, avg %ld limbs, %.2f c/limb)\n",
                    W, N, m, tall, tall / mh, tmul, tmul / mh, tall - tmul, (tall - tmul) / mh, ndiv, nlimbs / std::max(1L, ndiv), (tall - tmul) * 4.55 / double(nlimbs));
    }
    // 13..24 (+25): the general path's total vs its series part
    for (int64_t W : {13, 17, 21, 25}) {
        std::vector<limb> t(W + 8), u(W + 8), y(W + 8), q(W + 8), ws(size_t(40) * (W + 8) + 64);
        for (int64_t i = 0; i < W; ++i) t[i] = nx();
        t[W - 1] >>= 2;
        const frac_params fp = params.p[W];
        const double tot = best([&] { asm volatile("" ::: "memory"); exp_frac(t.data(), W, y.data(), ws.data()); });
        for (int64_t i = 0; i < W; ++i) u[i] = t[i]; for (int z = 0; z < fp.R / 64; ++z) u[W - 1 - z] = 0; u[W - 1 - fp.R / 64] >>= (fp.R % 64);
        const double ts = best([&] { asm volatile("" ::: "memory"); series_rect(u.data(), W, fp.R, fp.N, fp.m, y.data(), ws.data()); });
        const double mh = best([&] { asm volatile("" ::: "memory"); core::mulhigh(q.data(), t.data(), t.data(), size_t(W)); });
        double bm = 1e30; int bmm = 0;
        for (int m = 2; m <= 10; ++m) { const double c = best([&] { asm volatile("" ::: "memory"); series_rect(u.data(), W, fp.R, fp.N, m, y.data(), ws.data()); }); if (c < bm) bm = c, bmm = m; }
        std::printf("W %3ld R %d N %d m %d: exp_frac %7.0f ns (%4.1f mh), series %7.0f (%4.1f mh, %2.0f %%); best m %d: series %7.0f\n",
                    W, fp.R, fp.N, fp.m, tot, tot / mh, ts, ts / mh, 100 * ts / tot, bmm, bm);
    }
}
