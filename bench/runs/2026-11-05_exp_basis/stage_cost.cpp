// (README.md 7) fp::exp with a basis at k limbs, stage by stage (the copy stage_patch.py instruments): x in [1/2, 1), A inputs, R rounds, the
// round with the least total per input; then babai alone (sb_babai) and the exact residual alone, repeated
// usage: probe R A K N...
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
extern "C" { extern double sbt[8]; extern long sbc[4];
void sb_babai(const sbn4::plan::fp_exp_basis *, const uint64_t *, int64_t, double, int64_t *);
void sb_dot(uint64_t *, const uint64_t *, int64_t, const int64_t *, const sbn4::plan::fp_exp_basis *); }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 36; if (!reg.create(o).ok()) return 1;
    const int R = atoi(argv[1]), A = atoi(argv[2]);
    const int64_t k = atol(argv[3]);
    uint64_t rng = 0x243f6a8885a308d3ull ^ uint64_t(k); auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::vector<std::vector<uint64_t>> xd(A);
    std::vector<fp::fx> xs;
    for (int i = 0; i < A; ++i) {
        xd[i].resize(size_t(k) + 2);
        for (auto &w : xd[i]) w = nx();
        xd[i][size_t(k) - 1] |= uint64_t(1) << 63;
        xs.push_back({xd[i].data(), 0, uint64_t(k) | (i & 1 ? fp::sign_bit : 0)});
    }
    std::vector<uint64_t> z(size_t(k) + 16);
    const char *nm[8] = {"log2", "babai", "resid", "P,Q", "burst", "sinh", "mul", "div"};
    for (int ai = 4; ai < argc; ++ai) {
        const unsigned n = unsigned(atoi(argv[ai]));
        series::exp_basis_plan p;
        if (!series::exp_basis_query(n, k, {0, 1}, p).ok()) return 2;
        void *b = aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
        series::exp_basis_build(p, reg.exec(), b);
        plan::fp_exp_basis v;
        if (!plan::fp_exp_basis_open(b, p.bytes, v).ok()) return 3;
        double st[8] = {}, tot = 0; long lv[4] = {};
        for (int i = 0; i < A; ++i) {
            double bt = 1e30, bs[8];
            for (int r = 0; r < R; ++r) {
                for (double &d : sbt) d = 0;
                const fp::fx &x = xs[i];
                const int64_t leps = 64 * (fp::exp_top(x) - k) + 2;
                fp::fxr out;
                const double t = now();
                const status s = fp::exp(reg.exec(), out, z.data(), x, leps, v);
                const double d = now() - t;
                if (!s.ok()) return 4;
                if (d < bt) { bt = d; for (int j = 0; j < 8; ++j) bs[j] = sbt[j]; }
            }
            tot += bt / A;
            for (int j = 0; j < 8; ++j) st[j] += bs[j] / A;
            for (int j = 0; j < 4; ++j) lv[j] += sbc[j];
        }
        double sum = 0;
        for (double d : st) sum += d;
        std::printf("k %6lld n %2u levels %3u (bytes %.2f MB, levels %.0f KB): total %8.3f ms; visited %.1f kept %.1f weight %.0f P+Q %.0f limbs\n",
                    (long long)k, n, v.head->levels, p.bytes / 1e6,
                    v.head->levels * plan::fp_exp_basis_level_words(n) * 8 / 1e3, tot * 1e3,
                    double(lv[0]) / A, double(lv[1]) / A, double(lv[2]) / A, double(lv[3]) / A);
        std::printf("   ");
        for (int j = 0; j < 8; ++j) std::printf(" %s %.1f us (%.2f%%)", nm[j], st[j] * 1e6, 100 * st[j] / tot);
        std::printf(" other %.1f us\n", (tot - sum) * 1e6);
        // babai and the residual alone: T targets t < 0.7, Wd = k + 1, best of 5 batches
        const int64_t Wd = k + 1;
        const int T = 16;
        std::vector<uint64_t> tw(size_t(T) * Wd), acc(size_t(Wd) + 2);
        for (int t = 0; t < T; ++t) {
            for (int64_t i = 0; i < Wd; ++i) tw[size_t(t) * Wd + i] = nx();
            tw[size_t(t) * Wd + Wd - 1] %= 0xb3333333333333ull << 8;
        }
        const double maxw = double(std::min<int64_t>(64 * Wd, plan::fp_exp_basis_wcap));
        int64_t c[64];
        double bb = 1e30, bd = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            double t = now();
            for (int it = 0; it < 4; ++it)
                for (int u = 0; u < T; ++u) sb_babai(&v, tw.data() + size_t(u) * Wd, Wd, maxw, c);
            bb = std::min(bb, (now() - t) / (4 * T));
            t = now();
            for (int u = 0; u < T; ++u) {
                sb_babai(&v, tw.data() + size_t(u) * Wd, Wd, maxw, c);
                const double t2 = now();
                sb_dot(acc.data(), tw.data() + size_t(u) * Wd, Wd, c, &v);
                t -= now() - t2;   // (the dot only)
                t += 0;
            }
            (void)t;
        }
        // the residual alone: repeat on the last c
        for (int rep = 0; rep < 5; ++rep) {
            const double t = now();
            for (int it = 0; it < 8; ++it) sb_dot(acc.data(), tw.data(), Wd, c, &v);
            bd = std::min(bd, (now() - t) / 8);
        }
        std::printf("    alone: babai %.2f us, residual (Wd %lld) %.2f us\n", bb * 1e6, (long long)Wd, bd * 1e6);
        free(b);
    }
}
