// fp::exp against FLINT 3.7 mp_real_exp_bits (top two limbs compared) at k = n + 1, the S kernel to 512 (README.md 4)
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
    sbn4::region reg; sbn4::region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<uint64_t> m(size_t(n) + 4);
        for (long i = 0; i < n; ++i) m[size_t(i)] = nx();
        m[size_t(n) - 1] |= uint64_t(1) << 63;
        const sbn4::fp::fx x{m.data(), 0, uint64_t(n)};   // [1/2, 1)
        const int64_t leps = -64 * n + 2;
        std::vector<uint64_t> z(size_t(sbn4::fp::exp_need(x, leps)) + 8);
        sbn4::fp::fxr out;
        sbn4::status st = sbn4::fp::exp(reg.exec(), out, z.data(), x, leps);
        double tv = 1e30;
        for (int r = 0; r < 7; ++r) { const double a = now(); st = sbn4::fp::exp(reg.exec(), out, z.data(), x, leps); tv = std::min(tv, now() - a); }
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(m.data()), n, -64 * n);
        double tf = 1e30;
        for (int r = 0; r < 7; ++r) { const double a = now(); mp_real_exp_bits(yf, xf, 64 * n); tf = std::min(tf, now() - a); }
        const size_t zn = size_t(sbn4::fp::len(out.ns));
        bool ok = st.ok() && zn >= 3;
        if (ok) { // align: z = out (limb exponent out.e), FLINT y->exp; compare top 2 limbs when the exponents agree
            ok = out.e == yf->exp && z[zn - 1] == yf->d[yf->size - 1] && z[zn - 2] == yf->d[yf->size - 2];
        }
        std::printf("n %5ld: status %d, k %ld, v4 %8.1f us, FLINT %8.1f us, v4/FL %.2f, %s\n", n, int(st.c), long(zn), tv * 1e6, tf * 1e6, tv / tf, ok ? "ok" : "MISMATCH");
        mp_real_clear(xf), mp_real_clear(yf);
    }
}
