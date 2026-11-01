// scratch: v4's prime count on a team (SBN_PERF_CPUS, the caller on the first) against primesieve with as many threads
#include "sieve/prime_sieve.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <sstream>
#include <string>
#include <vector>
extern "C" uint64_t primesieve_count_primes(uint64_t start, uint64_t stop);
extern "C" void primesieve_set_num_threads(int);
using namespace sbn4; using namespace sbn4::sieve;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    std::vector<int> cpus;
    { std::istringstream in(getenv("SBN_PERF_CPUS") ? getenv("SBN_PERF_CPUS") : "3"); std::string it; while (std::getline(in, it, ',')) cpus.push_back(atoi(it.c_str())); }
    const unsigned W = unsigned(cpus.size());
    team *t = nullptr;
    std::vector<uint8_t> ts;
    cpu_set_t all, first; CPU_ZERO(&all); CPU_ZERO(&first);
    for (int c : cpus) CPU_SET(c, &all);
    CPU_SET(cpus[0], &first);
    if (W > 1) {
        sched_setaffinity(0, sizeof first, &first);
        team_options o; o.cpus = cpus.data(); o.width = W; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&t, o, ts.data(), ts.size()).ok()) return 1;
    }
    primesieve_set_num_threads(int(W));
    for (int i = 1; i < argc; ++i) {
        uint64_t a = 0, b = uint64_t(strtod(argv[i], 0));
        if (const char *w = getenv("WINDOW")) { a = b; b = a + uint64_t(strtod(w, 0)); }
        prime_sieve_plan p{}; prime_sieve_query(a, b, prime_limits{0, W}, p);
        std::vector<uint8_t> room(p.frame_bytes); frame f(room.data(), p.frame_bytes);
        const exec e{f, t ? team_view{t, 0, W} : team_view{}};
        double tv = 1e9, tp = 1e9; uint64_t cv = 0, cp = 0;
        const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;
        for (int r = 0; r < rounds; ++r) {
            sched_setaffinity(0, sizeof first, &first);   // v4: the caller on its rank 0 CPU
            double t0 = now(); cv = prime_sieve_count(p, e); tv = std::min(tv, now() - t0);
            sched_setaffinity(0, sizeof all, &all);       // primesieve's threads inherit the whole set
            t0 = now(); cp = primesieve_count_primes(a, b - 1); tp = std::min(tp, now() - t0);
        }
        printf("W%u [%.3g, %.3g): v4 %.4f s (%u ranks)  primesieve %.4f s  v4/ps %.3f%s\n", W, double(a), double(b), tv, p.width, tp, tv / tp, cv == cp ? "" : "  MISMATCH");
    }
    if (t) team_destroy(t);
}
