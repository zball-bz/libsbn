// small-precision timing: special::gamma_call (with a context) against arb_hypgeom_gamma and mpfr_gamma (both warm), per
// precision the median over x = a + a random p-bit fraction for a in {0, 1, 3, 10, 100}; ns per call
// usage: gs fn [p ...] (fn 0 Gamma, 1 1/Gamma, 2 log|Gamma|, 3 psi: arb_digamma, mpfr_digamma, leps = -p)
#include <gmp.h>
#include <mpfr.h>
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
    const int fn = argc > 1 ? atoi(argv[1]) : 0;
    std::vector<long> ps = {64L, 128L, 256L, 512L, 1024L, 2048L, 4096L};
    if (argc > 2) {
        ps.clear();
        for (int i = 2; i < argc; ++i) ps.push_back(atol(argv[i]));
    }
    for (long p : ps) {
        gamma_ctx_plan cp;
        if (!gamma_ctx_query(p + 16, gamma_limits{}, cp).ok()) return 6;
        std::vector<uint64_t> cst(cp.storage_bytes / 8 + 1);
        gamma_ctx ctx;
        { frame_scope sc(e.stack); if (!gamma_ctx_execute(cp, e, cst.data(), ctx).ok()) return 7; }
        std::vector<double> tv, ta, tm;
        for (uint64_t a : {0ull, 1ull, 3ull, 10ull, 100ull}) {
            const size_t xl = size_t(p / 64) + 1;
            std::vector<uint64_t> xd(xl + 1);
            uint64_t s = 0x9E3779B97F4A7C15ull ^ a ^ uint64_t(p);
            for (size_t i = 0; i < xl; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; xd[i] = s; }
            xd[xl] = a;
            fx x{xd.data(), a ? 1 : 0, a ? uint64_t(xl + 1) : uint64_t(xl)};
            mpfr_t mx, my; mpfr_init2(mx, mpfr_prec_t(64 * (xl + 1))); mpfr_init2(my, mpfr_prec_t(p));
            mpz_t zz; mpz_init(zz); mpz_import(zz, xl + 1, -1, 8, 0, 0, xd.data()); mpfr_set_z(mx, zz, MPFR_RNDN); mpfr_div_2ui(mx, mx, 64 * xl, MPFR_RNDN);
            const double lg = mpfr_get_d(mx, MPFR_RNDN);
            int sg; const int64_t lf = int64_t(std::floor(lgamma_r(lg, &sg) / 0.6931471805599453));
            const int64_t leps = fn == 3 ? -p : (fn == 2 ? int64_t(std::floor(std::log2(std::fabs(lgamma_r(lg, &sg)) + 1e-300))) : lf) - p;
            std::vector<uint64_t> z(size_t(gamma_need(x, leps, gamma_fn(fn))) + 4);
            auto best = [](auto &&f) { double b = 1e9; for (int r = 0; r < 5; ++r) { const int reps = 200; const double t0 = now(); for (int i = 0; i < reps; ++i) f(); b = std::min(b, (now() - t0) / reps); } return b; };
            tv.push_back(best([&] { fxr r; frame_scope sc(e.stack); (void)gamma_call(e, r, z.data(), x, leps, gamma_fn(fn), &ctx); }));
            arb_t ax, ay; arb_init(ax); arb_init(ay); arf_set_mpfr(arb_midref(ax), mx);
            ta.push_back(best([&] { if (fn == 0) arb_hypgeom_gamma(ay, ax, slong(p)); else if (fn == 1) arb_hypgeom_rgamma(ay, ax, slong(p)); else if (fn == 2) arb_hypgeom_lgamma(ay, ax, slong(p)); else arb_digamma(ay, ax, slong(p)); }));
            tm.push_back(best([&] { if (fn == 0) mpfr_gamma(my, mx, MPFR_RNDN); else if (fn == 1) { mpfr_gamma(my, mx, MPFR_RNDN); mpfr_ui_div(my, 1, my, MPFR_RNDN); } else if (fn == 2) mpfr_lngamma(my, mx, MPFR_RNDN); else mpfr_digamma(my, mx, MPFR_RNDN); }));
            arb_clear(ax); arb_clear(ay); mpfr_clear(mx); mpfr_clear(my); mpz_clear(zz);
        }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::printf("fn %d p %4ld: v4 %9.0f ns  arb %9.0f ns  mpfr %9.0f ns  v4/arb %.2f\n", fn, p, med(tv) * 1e9, med(ta) * 1e9, med(tm) * 1e9, med(tv) / med(ta));
    }
}
