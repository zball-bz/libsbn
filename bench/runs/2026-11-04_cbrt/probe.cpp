// The cbrt probe (bench/runs/2026-11-04_cbrt/README.md): built against build/native/libsbn4.a, FLINT 3.7 and MPFR 4.2 (README).
// cbrt timing probe: ns per call (least of 7 batches of >= 2 ms), x in [1, 2) with n limbs, leps = -64 n:
// v4 sbn4_fp_cbrt and sbn4_fp_sqrt (S entries, direct), MPFR cbrt / rootn_ui 3, FLINT mp_real root_ui 3.
#include "core/fp/kernel.hpp"
#include <flint/mp_real.h>
#include <mpfr.h>
#include <gmp.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f();
    double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9)));
    double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t next() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    const bool comp = getenv("NOCOMP") == nullptr;
    std::printf("%6s | %9s %9s %6s |", "limbs", "v4 cbrt", "v4 sqrt", "c/s");
    if (comp) std::printf(" %9s %9s %9s | %6s %6s", "mp cbrt", "mp root3", "fl root3", "v4/mp", "v4/fl");
    std::printf("\n");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<sbn4::fp::limb> m(size_t(n) + 4), z(size_t(3 * n) + 64);
        for (long i = 0; i < n; ++i) m[size_t(i)] = next();
        m[size_t(n) - 1] |= uint64_t(1) << 63;
        const sbn4::fp::fx x1{m.data(), 1, uint64_t(n)};
        // x1 = m 2^(1 - 64 n) in [1, 2): e = 1 with the top limb's bit 63 the units' bit? (m's top limb at 2^0's limb)
        const sbn4::fp::fx xs{m.data(), 1, uint64_t(n)};
        const int64_t leps = -64 * n;
        const double tc = best([&] { asm volatile("" ::: "memory"); (void)sbn4_fp_cbrt(z.data(), &xs, leps); });
        const double ts = best([&] { asm volatile("" ::: "memory"); (void)sbn4_fp_sqrt(z.data(), &xs, leps); });
        std::printf("%6ld | %9.1f %9.1f %6.2f |", n, tc, ts, tc / ts);
        if (comp) {
            mpz_t zm; mpz_init(zm); mpz_import(zm, size_t(n), -1, 8, 0, 0, m.data());
            const long bits = 64 * n;
            mpfr_t a, r; mpfr_inits2(mpfr_prec_t(bits), a, r, (mpfr_ptr)0);
            mpfr_set_z_2exp(a, zm, -64 * n + 64, MPFR_RNDN);
            const double tm = best([&] { mpfr_cbrt(r, a, MPFR_RNDN); });
            const double tr = best([&] { mpfr_rootn_ui(r, a, 3, MPFR_RNDN); });
            mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
            _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(m.data()), n, -64 * n + 64);
            const double tf = best([&] { mp_real_root_ui(yf, xf, 3, mp_real_prec_bits(bits)); });
            std::printf(" %9.1f %9.1f %9.1f | %6.2f %6.2f", tm, tr, tf, tc / std::min(tm, tr), tc / tf);
            mp_real_clear(xf), mp_real_clear(yf); mpfr_clears(a, r, (mpfr_ptr)0); mpz_clear(zm);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
}
