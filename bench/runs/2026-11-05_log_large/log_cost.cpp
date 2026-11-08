// (README.md 2) fp::log above 511 limbs against fp::exp at the same k, and the variants of plan/flog.cpp a sweep
// compiles (patch.py: each copy's fp_log_fresh renamed to logv<i>_fresh by objcopy): inputs of a class (c 0: x in
// [1/2, 1); 1: x in [2, 1000); 2: log1p, x in [1/2, 1)), NI of them, each timed interleaved with every variant, best
// of R rounds; the geometric mean per variant and its ratio to the library's log (variant 0)
// usage: log_cost R NI CLASS NV K...   (NV: the variants linked, logv1_fresh .. logv<NV>_fresh)
#include "api/fp.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
using namespace sbn4;
using fresh_fn = status (*)(const exec &, fp::fxr &, fp::limb *, const fp::fx &, int64_t, bool, const plan::tuning &,
                            const plan::fp_exp_basis *) noexcept;
#define V(i) extern "C" [[gnu::weak]] status logv##i##_fresh(const exec &, fp::fxr &, fp::limb *, const fp::fx &, int64_t, \
                                                            bool, const plan::tuning &, const plan::fp_exp_basis *) noexcept;
#ifdef NVAR
V(1) V(2) V(3) V(4) V(5) V(6) V(7) V(8)
#endif
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 36; if (!reg.create(o).ok()) return 1;
    const int R = atoi(argv[1]), NI = atoi(argv[2]), cls = atoi(argv[3]), NV = atoi(argv[4]);
    std::vector<fresh_fn> fns;
#ifdef NVAR
    fresh_fn all[] = {logv1_fresh, logv2_fresh, logv3_fresh, logv4_fresh, logv5_fresh, logv6_fresh, logv7_fresh, logv8_fresh};
    for (int i = 0; i < NV && i < NVAR && all[i]; ++i) fns.push_back(all[i]);
#endif
    for (int a = 5; a < argc; ++a) {
        const int64_t k = atol(argv[a]);
        uint64_t rng = 0x243f6a8885a308d3ull ^ uint64_t(k) * 977; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        std::vector<std::vector<uint64_t>> xd(NI);
        std::vector<fp::fx> xs;
        for (int i = 0; i < NI; ++i) {
            xd[i].resize(size_t(k) + 2);
            for (auto &w : xd[i]) w = nx();
            if (cls == 1) { xd[i][size_t(k) + 1] = 2 + nx() % 998; xs.push_back({xd[i].data(), 1, uint64_t(k) + 2}); }
            else { xd[i][size_t(k) + 1] |= uint64_t(1) << 63; xs.push_back({xd[i].data(), 0, uint64_t(k) + 2}); }
        }
        const bool p1 = cls == 2;
        const size_t NVt = fns.size() + 2;   // 0: the library's log, 1: exp, 2..: variants
        std::vector<std::vector<double>> best(NVt, std::vector<double>(NI, 1e30));
        std::vector<uint64_t> z(size_t(k) + 16);
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < NI; ++i)
                for (size_t v = 0; v < NVt; ++v) {
                    const fp::fx &x = xs[i];
                    fp::fxr out;
                    status s;
                    double t;
                    if (v == 1 && std::getenv("LOGONLY")) { best[v][i] = 1; continue; }
                    if (v == 1) {
                        const fp::fx xe{x.d, 0, uint64_t(k) | (i & 1 ? fp::sign_bit : 0)};   // exp at k limbs: x in [1/2, 1)
                        const int64_t le = 64 * (fp::exp_top(xe) - k) + 2;
                        t = now();
                        s = fp::exp(reg.exec(), out, z.data(), xe, le);
                    } else {
                        const int64_t top = p1 ? fp::log1p_top(x) : fp::log_top(x), leps = 64 * (top - k) + 2;
                        t = now();
                        s = v == 0 ? (p1 ? fp::log1p(reg.exec(), out, z.data(), x, leps) : fp::log(reg.exec(), out, z.data(), x, leps))
                                   : fns[v - 2](reg.exec(), out, z.data(), x, leps, p1, plan::default_tuning(), nullptr);
                    }
                    const double d = now() - t;
                    if (!s.ok()) { std::printf("status %d at v %zu\n", int(s.c), v); return 4; }
                    best[v][i] = std::min(best[v][i], d);
                }
        auto gm = [&](size_t v) { double s = 0; for (int i = 0; i < NI; ++i) s += std::log(best[v][i]); return std::exp(s / NI); };
        std::printf("k %6lld  log %9.1f us  exp %9.1f us  log/exp %.3f", (long long)k, gm(0) * 1e6, gm(1) * 1e6, gm(0) / gm(1));
        for (size_t v = 2; v < NVt; ++v) std::printf("  v%zu %.3f", v - 1, gm(v) / gm(0));
        std::printf("\n");
        std::fflush(stdout);
    }
}
