// FLINT 3.7's bernoulli_fmpq_vec for B_0 .. B_hi on one thread, the same hash of the even numerators in [lo, hi]
#include <gmp.h>
#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz.h>
#include <flint/bernoulli.h>
#include <gmp.h>
#include <flint/fmpz_vec.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const unsigned long lo = strtoul(argv[1], 0, 10) & ~1ul, hi = strtoul(argv[2], 0, 10) & ~1ul;
    flint_set_num_threads(argc > 3 ? atoi(argv[3]) : 1);
    fmpq *v = _fmpq_vec_init(hi + 1);
    const double t0 = now();
    bernoulli_fmpq_vec_no_cache(v, 0, hi + 1);
    const double t1 = now();
    unsigned long long h = 1469598103934665603ull;
    mpz_t z;
    mpz_init(z);
    for (unsigned long k = lo; k <= hi; k += 2) {
        fmpz_get_mpz(z, fmpq_numref(v + k));
        size_t cnt = 0;
        std::vector<unsigned long long> w(mpz_size(z) + 1);
        mpz_export(w.data(), &cnt, -1, 8, 0, 0, z);
        for (size_t i = 0; i < cnt; ++i) h = (h ^ w[i]) * 1099511628211ull;
    }
    std::printf("FLINT B_%lu..B_%lu: %.4f s, hash %016llx\n", lo, hi, t1 - t0, h);
}
