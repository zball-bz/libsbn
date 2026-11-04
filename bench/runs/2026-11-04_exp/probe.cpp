// The exp probe (bench/runs/2026-11-04_exp/README.md), built against build/native/libsbn4.a, FLINT 3.7, MPFR 4.2.
// exp timing: ns per call, x in [1/2, 1) with n limbs, v4 leps = -64 n + 2 (W = n + 1 limbs, FLINT's kernel width);
// FLINT mp_real_exp_bits(64 n), MPFR mpfr_exp at 64 n bits; v4 fp sqrt for scale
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
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t next() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    std::printf("%6s | %9s %9s %9s | %9s | %6s %6s\n", "limbs", "v4 exp", "fl exp", "mp exp", "v4 sqrt", "v4/fl", "v4/mp");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<uint64_t> m(size_t(n) + 4), z(size_t(n) + 16);
        for (long i = 0; i < n; ++i) m[size_t(i)] = next();
        m[size_t(n) - 1] |= uint64_t(1) << 63;
        const sbn4::fp::fx x{m.data(), 0, uint64_t(n)};   // [1/2, 1)
        const int64_t leps = -64 * n + 2;
        const double tv = best([&] { asm volatile("" ::: "memory"); (void)sbn4_fp_exp(z.data(), &x, leps); });
        const sbn4::fp::fx x1{m.data(), 1, uint64_t(n)};
        const double ts = best([&] { asm volatile("" ::: "memory"); (void)sbn4_fp_sqrt(z.data(), &x1, -64 * n + 2); });
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(m.data()), n, -64 * n);
        const double tf = best([&] { mp_real_exp_bits(yf, xf, 64 * n); });
        mpz_t zm; mpz_init(zm); mpz_import(zm, size_t(n), -1, 8, 0, 0, m.data());
        mpfr_t a, r; mpfr_inits2(mpfr_prec_t(64 * n), a, r, (mpfr_ptr)0);
        mpfr_set_z_2exp(a, zm, -64 * n, MPFR_RNDN);
        const double tm = best([&] { mpfr_exp(r, a, MPFR_RNDN); });
        std::printf("%6ld | %9.1f %9.1f %9.1f | %9.1f | %6.2f %6.2f\n", n, tv, tf, tm, ts, tv / tf, tv / tm);
        std::fflush(stdout);
        mpfr_clears(a, r, (mpfr_ptr)0); mpz_clear(zm); mp_real_clear(xf), mp_real_clear(yf);
    }
}
