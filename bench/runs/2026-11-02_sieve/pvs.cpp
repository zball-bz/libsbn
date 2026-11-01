// scratch: v4's prime count against primesieve's (libprimesieve.so.12, C API declared here), alternated, min of rounds
#include "sieve/prime_sieve.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
extern "C" uint64_t primesieve_count_primes(uint64_t start, uint64_t stop);
extern "C" void primesieve_set_num_threads(int);
extern "C" void *primesieve_generate_primes(uint64_t start, uint64_t stop, size_t *size, int type);
extern "C" void primesieve_free(void *);
using namespace sbn4; using namespace sbn4::sieve;
static std::vector<uint8_t> room;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    primesieve_set_num_threads(1);
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;
    for (int i = 1; i < argc; ++i) {
        const double xa = strtod(argv[i], 0);
        uint64_t a = 0, b = uint64_t(xa);
        if (const char *w = getenv("WINDOW")) { a = uint64_t(xa); b = a + uint64_t(strtod(w, 0)); }
        prime_sieve_plan p{}; prime_sieve_query(a, b, prime_limits{}, p);
        if (room.size() < p.frame_bytes) room.resize(p.frame_bytes);
        frame f(room.data(), p.frame_bytes);
        double tv = 1e9, tp = 1e9; uint64_t cv = 0, cp = 0;
        for (int r = 0; r < rounds; ++r) {
            double t0 = now(); cv = prime_sieve_count(p, exec{f}); tv = std::min(tv, now() - t0);
            t0 = now(); cp = primesieve_count_primes(a, b - 1); tp = std::min(tp, now() - t0);
        }
        printf("[%.3g, %.3g): v4 %llu %.4f s  primesieve %llu %.4f s  v4/ps %.3f%s  (frame %.1f MB)\n", double(a), double(b),
               (unsigned long long)cv, tv, (unsigned long long)cp, tp, tv / tp, cv == cp ? "" : "  MISMATCH", p.frame_bytes / 1e6);
        if (getenv("GEN")) {   // generation into a caller buffer against primesieve's (its own allocation, UINT64_PRIMES = 13)
            std::vector<uint64_t> out(cv + 64);
            double gv = 1e9, gp = 1e9; uint64_t nv = 0; size_t np = 0; bool same = true;
            for (int r = 0; r < rounds; ++r) {
                double t0 = now(); nv = prime_sieve_generate(p, exec{f}, out.data(), out.size()); gv = std::min(gv, now() - t0);
                t0 = now(); auto *ps = static_cast<uint64_t *>(primesieve_generate_primes(a, b - 1, &np, 13)); gp = std::min(gp, now() - t0);
                same = np == nv && std::equal(ps, ps + np, out.data()); primesieve_free(ps);
            }
            printf("    generate: v4 %.4f s  primesieve %.4f s  v4/ps %.3f%s\n", gv, gp, gv / gp, same ? "" : "  MISMATCH");
        }
    }
}
