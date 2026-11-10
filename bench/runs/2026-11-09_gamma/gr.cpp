// the table route against Stirling by |x| (bench/runs/2026-11-09_gamma): special::gamma_call compiled into this probe
// twice (-DSBN4_GAMMA_TAB_RMAX=1000000000: the table wherever it covers; -1: Stirling always), x = r + a random p-bit
// fraction, Gamma with a context (warm) and without; ns per call, the median of 15 rounds. Argument 2: arb's
// arb_hypgeom_gamma (warm) on the same x instead. GR_FN=3: psi (arb_digamma), leps = -p
#include <gmp.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>
#include "special/gamma.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4;
using namespace sbn4::special;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 5;
    const exec &e = reg.exec();
    const int mode = argc > 1 ? atoi(argv[1]) : 0;
    const gamma_fn fn = getenv("GR_FN") ? gamma_fn(atoi(getenv("GR_FN"))) : gamma_fn::gamma;   // (3: psi)
    const bool noctx = mode == 1, arbm = mode == 2;
    for (long p : {64L, 128L, 256L, 384L, 512L, 768L, 1024L, 1536L, 2048L, 2240L}) {
        gamma_ctx_plan cp;
        if (!gamma_ctx_query(p + 16, gamma_limits{}, cp).ok()) return 6;
        std::vector<uint64_t> cst(cp.storage_bytes / 8 + 1);
        gamma_ctx ctx;
        { frame_scope sc(e.stack); if (!gamma_ctx_execute(cp, e, cst.data(), ctx).ok()) return 7; }
        std::printf("%5ld", p);
        const bool big = getenv("GR_BIG") != nullptr;
        for (uint64_t r : {1ull, 4ull, 16ull, 32ull, 64ull, 100ull, 160ull, 250ull, 400ull, 1000ull, 2000ull, 4000ull, 8000ull, 16000ull}) {
            if (big != (r >= 1000)) continue;
            const size_t xl = size_t(p / 64) + 1;
            std::vector<uint64_t> xd(xl + 1);
            uint64_t s = 0x9E3779B97F4A7C15ull ^ r ^ uint64_t(p);
            for (size_t i = 0; i < xl; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; xd[i] = s; }
            xd[xl - 1] &= ~(1ull << 63);   // fraction below 1/2: round(x) = r
            xd[xl] = r;
            fx x{xd.data(), 1, uint64_t(xl + 1)};
            const double lg = std::lgamma(double(r) + 0.25) / 0.6931471805599453;
            const int64_t leps = fn == gamma_fn::digamma ? -p : int64_t(std::floor(lg)) - p;
            std::vector<uint64_t> z(size_t(gamma_need(x, leps, fn)) + 4);
            std::vector<double> tv;
            const int reps = noctx ? 1 : (p <= 256 ? 2000 : p <= 1024 ? 200 : 40);
            arb_t ax, ay;
            arb_init(ax), arb_init(ay);
            {
                fmpz_t m;
                fmpz_init(m);
                for (size_t i = xl + 1; i-- > 0;) fmpz_mul_2exp(m, m, 64), fmpz_add_ui(m, m, xd[i]);
                arb_set_fmpz(ax, m);
                arb_mul_2exp_si(ax, ax, -64 * long(xl));
                fmpz_clear(m);
            }
            if (arbm) { if (fn == gamma_fn::digamma) arb_digamma(ay, ax, p); else arb_hypgeom_gamma(ay, ax, p); }
            for (int round = 0; round < (noctx ? 5 : 15); ++round) {
                const double t0 = now();
                for (int k = 0; k < reps; ++k) {
                    if (arbm) {
                        if (fn == gamma_fn::digamma) arb_digamma(ay, ax, p);
                        else arb_hypgeom_gamma(ay, ax, p);
                        continue;
                    }
                    frame_scope sc(e.stack);
                    fxr out{0, 0};
                    if (!gamma_call(e, out, z.data(), x, leps, fn, noctx ? nullptr : &ctx).ok()) return 8;
                }
                tv.push_back((now() - t0) / reps);
            }
            arb_clear(ax), arb_clear(ay);
            std::sort(tv.begin(), tv.end());
            std::printf(" %8.0f", tv[tv.size() / 2] * 1e9);
        }
        std::printf("\n");
    }
}
