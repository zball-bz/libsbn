// fp::exp above the prime logs (README.md 1) against FLINT 3.7 mp_real_exp_bits: top two limbs, times
#include "api/fp.hpp"
#include "region/region.hpp"
#include <flint/mp_real.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 35; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 3;
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        struct cs { uint64_t ip; bool neg; const char *nm; } C[] = {{0, false, "[1/2,1)"}, {2, false, "2.x"}, {5, false, "5.x"}, {40, false, "40.x"}, {0, true, "-[1/2,1)"}, {7, true, "-7.x"}};
        for (auto &cc : C) {
            std::vector<uint64_t> m(size_t(n) + 4);
            for (long i = 0; i < n; ++i) m[size_t(i)] = nx();
            m[size_t(n) - 1] |= uint64_t(1) << 63;
            if (cc.ip) m[size_t(n)] = cc.ip;
            const long nl = cc.ip ? n + 1 : n;
            const sbn4::fp::fx x{m.data(), cc.ip ? 1 : 0, uint64_t(nl) | (cc.neg ? sbn4::fp::sign_bit : 0)};
            const int64_t leps = 64 * (sbn4::fp::exp_top(x) - n) + 2;
            std::vector<uint64_t> z(size_t(sbn4::fp::exp_need(x, leps)) + 8);
            sbn4::fp::fxr out;
            sbn4::status st = sbn4::fp::exp(reg.exec(), out, z.data(), x, leps);
            double tv = 1e30;
            for (int r = 0; r < reps; ++r) { const double a = now(); st = sbn4::fp::exp(reg.exec(), out, z.data(), x, leps); tv = std::min(tv, now() - a); }
            mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
            _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(m.data()), nl, -64 * n);
            if (cc.neg) mp_real_neg(xf, xf);
            double tf = 1e30;
            for (int r = 0; r < reps; ++r) { const double a = now(); mp_real_exp_bits(yf, xf, 64 * n); tf = std::min(tf, now() - a); }
            const size_t zn = size_t(sbn4::fp::len(out.ns));
            bool ok = st.ok() && zn >= 3 && out.e == yf->exp && z[zn - 1] == yf->d[yf->size - 1] && (z[zn - 2] >> 8) == (yf->d[yf->size - 2] >> 8);
            std::printf("n %6ld %-9s: st %d k %zu e %ld/%ld v4 %9.1f us FLINT %9.1f us v4/FL %.3f %s\n", n, cc.nm, int(st.c), zn, long(out.e), long(yf->exp), tv * 1e6, tf * 1e6, tv / tf, ok ? "ok" : "MISMATCH");
            mp_real_clear(xf), mp_real_clear(yf);
        }
    }
}
