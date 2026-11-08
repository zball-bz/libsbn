// n-th roots for large n (us per call, least of 7 batches of >= 2 ms): FLINT root_ui(x, n), FLINT exp(log(x) / n)
// (log_bits at 64k bits, div_ui, exp_bits), MPFR rootn_ui, MPFR exp(log(x) / n); x in [1, 2) full mantissa.
// args: limbs...
#include <flint/mp_real.h>
#include <mpfr.h>
#include <gmp.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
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
int main(int argc, char **argv) {
    const ulong ns[] = {3, 5, 17, 257, 65537, 4294967311ul};
    std::printf("%6s %22s | %9s %9s %9s | %9s %9s %9s\n", "limbs", "n", "fl root", "fl explog", "fl log", "mp rootn", "mp explog", "mp log");
    for (int ci = 1; ci < argc; ++ci) {
        const long L = atol(argv[ci]);
        std::vector<ulong> m(static_cast<size_t>(L));
        ulong s = 0x9e3779b97f4a7c15ul;
        for (auto &w : m) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w = s; }
        m[size_t(L) - 1] |= ulong(1) << 63;
        mp_real_t x, y, t;
        mp_real_init(x), mp_real_init(y), mp_real_init(t);
        _mp_real_set_mpn_2exp(x, m.data(), L, -64 * L + 1);   // [1, 2)
        const slong bits = 64 * L;
        mpz_t zm; mpz_init(zm); mpz_import(zm, size_t(L), -1, 8, 0, 0, m.data());
        mpfr_t a, r, u;
        mpfr_inits2(mpfr_prec_t(bits), a, r, u, (mpfr_ptr)0);
        mpfr_set_z_2exp(a, zm, -64 * L + 1, MPFR_RNDN);
        const double flog = best([&] { mp_real_log_bits(t, x, bits); });
        const double mlog = best([&] { mpfr_log(u, a, MPFR_RNDN); });
        for (ulong n : ns) {
            const double t0 = best([&] { mp_real_root_ui(y, x, n, mp_real_prec_bits(bits)); });
            const double t1 = best([&] { mp_real_log_bits(t, x, bits); mp_real_div_ui(t, t, n, mp_real_prec_bits(bits)); mp_real_exp_bits(y, t, bits); });
            const double t2 = best([&] { mpfr_rootn_ui(r, a, n, MPFR_RNDN); });
            const double t3 = best([&] { mpfr_log(u, a, MPFR_RNDN); mpfr_div_ui(u, u, n, MPFR_RNDN); mpfr_exp(r, u, MPFR_RNDN); });
            std::printf("%6ld %22lu | %9.3f %9.3f %9.3f | %9.3f %9.3f %9.3f\n", L, n, t0, t1, flog, t2, t3, mlog);
            std::fflush(stdout);
        }
        mpfr_clears(a, r, u, (mpfr_ptr)0); mpz_clear(zm);
        mp_real_clear(x), mp_real_clear(y), mp_real_clear(t);
    }
}
