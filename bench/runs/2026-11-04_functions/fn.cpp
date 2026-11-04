// Elementary-function targets: per call (us, least of 7 batches of >= 2 ms) at n limbs (64 n bits), full-mantissa
// random inputs: FLINT 3.7.0-dev mp_real (exp_bits, log_bits, sin_cos_bits, atan_bits, root_ui 3, sqrt) and MPFR 4.2.2
// (exp, log, sin_cos, atan, rootn_ui 3, sqrt), caches warm; v4's fp sqrt for reference. args: limbs...
#include "api/fp.hpp"
#include <flint/mp_real.h>
#include <mpfr.h>
#include <gmp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f();
    double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9)));
    const int R = one > 0.05 ? 3 : 7;
    double b = 1e30;
    for (int r = 0; r < R; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e6;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t next() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    const size_t rb = size_t(256) << 20;
    uint8_t *room = static_cast<uint8_t *>(mmap(nullptr, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    for (size_t i = 0; i < (size_t(64) << 20); i += 4096) room[i] = 0;
    std::printf("%6s %6s | %9s %9s %9s %9s %9s %9s | %9s %9s %9s %9s %9s %9s | %9s\n", "limbs", "digits", "fl exp", "fl log",
                "fl sincos", "fl atan", "fl root3", "fl sqrt", "mp exp", "mp log", "mp sincos", "mp atan", "mp root3", "mp sqrt", "v4 sqrt");
    for (int ci = 1; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        std::vector<ulong> m(static_cast<size_t>(n));
        for (auto &w : m) w = next();
        m[size_t(n) - 1] |= ulong(1) << 63;
        mp_real_t x, x1, y, z;   // x in [1/2, 1), x1 = x + 1/2 .. in [1, 2)
        mp_real_init(x), mp_real_init(x1), mp_real_init(y), mp_real_init(z);
        _mp_real_set_mpn_2exp(x, m.data(), n, -64 * n);
        _mp_real_set_mpn_2exp(x1, m.data(), n, -64 * n + 1);
        const slong bits = 64 * n;
        double t[13];
        t[0] = best([&] { mp_real_exp_bits(y, x, bits); });
        t[1] = best([&] { mp_real_log_bits(y, x1, bits); });
        t[2] = best([&] { mp_real_sin_cos_bits(y, z, x, bits); });
        t[3] = best([&] { mp_real_atan_bits(y, x, bits); });
        t[4] = best([&] { mp_real_root_ui(y, x1, 3, mp_real_prec_bits(bits)); });
        t[5] = best([&] { mp_real_sqrt(y, x1, mp_real_prec_bits(bits)); });
        mpz_t zm; mpz_init(zm); mpz_import(zm, size_t(n), -1, 8, 0, 0, m.data());
        mpfr_t a, a1, r, s;
        mpfr_inits2(mpfr_prec_t(bits), a, a1, r, s, (mpfr_ptr)0);
        mpfr_set_z_2exp(a, zm, -64 * n, MPFR_RNDN);
        mpfr_set_z_2exp(a1, zm, -64 * n + 1, MPFR_RNDN);
        t[6] = best([&] { mpfr_exp(r, a, MPFR_RNDN); });
        t[7] = best([&] { mpfr_log(r, a1, MPFR_RNDN); });
        t[8] = best([&] { mpfr_sin_cos(r, s, a, MPFR_RNDN); });
        t[9] = best([&] { mpfr_atan(r, a, MPFR_RNDN); });
        t[10] = best([&] { mpfr_rootn_ui(r, a1, 3, MPFR_RNDN); });
        t[11] = best([&] { mpfr_sqrt(r, a1, MPFR_RNDN); });
        // v4: sqrt(x1) within 2^-(64 n), x1 = m 2^(1 - 64 n)
        const fp::fx fx1{reinterpret_cast<const fp::limb *>(m.data()), 1, uint64_t(n)};
        const int64_t leps = -64 * n;
        std::vector<fp::limb> zz(size_t(fp::sqrt_need(fx1, leps)) + 4);
        t[12] = best([&] { frame f(room, rb); fp::fxr o; (void)fp::sqrt(exec{f, team_view{}}, o, zz.data(), fx1, leps); });
        std::printf("%6ld %6ld | %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f | %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f | %9.3f\n", n,
                    long(double(bits) * 0.30103), t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12]);
        std::fflush(stdout);
        mpfr_clears(a, a1, r, s, (mpfr_ptr)0); mpz_clear(zm);
        mp_real_clear(x), mp_real_clear(x1), mp_real_clear(y), mp_real_clear(z);
    }
}
