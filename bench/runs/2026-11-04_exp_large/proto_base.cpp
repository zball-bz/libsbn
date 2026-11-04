// scratch: the building blocks above 512 limbs: FLINT exp at n limbs (64 n bits), v4 log 2 from the series (query +
// execute), v4 fp high product and square at n limbs (plan routes, fresh), the notab prototype (halving h, series_rect
// with core::mulhigh, h squarings) for W <= 1023
#include "core/fp/exp.cpp"
#include "plan/fp.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include <flint/mp_real.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(2L, long(3e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 5; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e6;   // us
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
// exp(t) for t (W limbs, < log 2) by halving h, the series at Wg = W + 1, h squarings (the deleted notab path, any m)
static void notab(const limb *t, int64_t W, int h, int m, limb *y, limb *ws) {
    const int64_t Wg = W + 1;
    int lf = 0, N = 1;
    for (;; ++N) { lf += int(std::bit_width(unsigned(N + 1))) - 1; if (int64_t(N + 1) * h + lf >= 64 * Wg + 3) break; }
    limb *u = ws, *yg = u + (Wg + 3), *q = yg + (Wg + 3), *sw = q + (Wg + 3);
    u[0] = t[0] << (64 - h);
    for (int64_t i = 1; i < Wg; ++i) u[i] = (t[i - 1] >> h) | (i < W ? t[i] << (64 - h) : 0);
    series_rect(u, Wg, h, N, m, yg, sw);
    limb *f = yg;
    for (int j = 0; j < h; ++j) {
        core::mulhigh(q, f, f, size_t(Wg));
        for (int64_t i = Wg - 1; i > 0; --i) f[i] = (f[i] << 1) | (f[i - 1] >> 63);
        f[0] <<= 1;
        core::add_n(f, f, q, size_t(Wg));
    }
    for (int64_t i = 0; i < W; ++i) y[i] = f[i + 1];
    y[W] = 1;
}
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 32; if (!reg.create(o).ok()) return 1;
    std::printf("%6s | %9s | %9s %9s %9s | %9s (h m)\n", "n", "FLINT exp", "v4 log2", "v4 mulhi", "v4 sqrhi", "notab");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<limb> m(size_t(n) + 4), z(2 * size_t(n) + 16);
        for (long i = 0; i < n; ++i) m[size_t(i)] = nx();
        m[size_t(n) - 1] |= uint64_t(1) << 63;
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(m.data()), n, -64 * n);
        const double tf = best([&] { mp_real_exp_bits(yf, xf, 64 * n); });
        // log 2 at 64 (n + 2) bits
        double tl = 0;
        {
            sbn4::series::constant_plan *cp = new sbn4::series::constant_plan;
            sbn4::series::series_limits sl{}; sbn4::series::series_switches sw{};
            const int64_t leps = -64 * (n + 2);
            if (sbn4::series::constant_query(sbn4::series::constant_id::log2, leps, sl, sw, *cp).ok()) {
                std::vector<limb> lz(size_t(cp->limbs) + 4);
                tl = best([&] {
                    sbn4::series::constant_plan *q = new sbn4::series::constant_plan;
                    (void)sbn4::series::constant_query(sbn4::series::constant_id::log2, leps, sl, sw, *q);
                    (void)sbn4::series::constant_execute(*q, reg.exec(), lz.data()); delete q; });
            }
            delete cp;
        }
        const sbn4::fp::fx a{m.data(), 0, uint64_t(n)};
        sbn4::fp::fxr out;
        const double tm = best([&] { (void)sbn4::plan::fp_mul_fresh(reg.exec(), out, z.data(), a, a, -64 * n, false); });
        const double ts = best([&] { (void)sbn4::plan::fp_mul_fresh(reg.exec(), out, z.data(), a, a, -64 * n, true); });
        double tn = 0; int bh = 0, bm = 0;
        if (n + 1 <= 1022) {
            const int64_t W = n + 1;
            std::vector<limb> t(W + 4), y(W + 8), ws(size_t(40) * (W + 8) + 64);
            for (int64_t i = 0; i < W; ++i) t[i] = nx();
            t[W - 1] = nx() % 0xb17217f7d1cf79abull;
            tn = 1e30;
            for (int h : {16, 24, 32, 40, 48, 56}) for (int mm : {8, 12, 16, 20, 24, 32}) {
                const double c = best([&] { notab(t.data(), W, h, mm, y.data(), ws.data()); });
                if (c < tn) tn = c, bh = h, bm = mm;
            }
        }
        std::printf("%6ld | %9.1f | %9.1f %9.2f %9.2f | %9.1f (%d %d)  notab/FLINT %.2f, FLINT = %.0f mulhi\n", n, tf, tl, tm, ts, tn, bh, bm, tn / tf, tf / tm);
        std::fflush(stdout);
        mp_real_clear(xf), mp_real_clear(yf);
    }
}
