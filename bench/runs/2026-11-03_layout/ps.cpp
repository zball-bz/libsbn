// prime sieve A/B probe: count [1e12, 1e12 + 2e10) and generate [0, 1e9), best of 5 each
#include "nt/prime_sieve.hpp"
#include <cstdio>
#include <ctime>
#include <vector>
using namespace sbn4;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main() {
    double best[2] = {1e9, 1e9};
    uint64_t got[2] = {0, 0};
    std::vector<uint64_t> out(52000000);
    for (int rep = 0; rep < 5; ++rep)
        for (int m = 0; m < 2; ++m) {
            const uint64_t a = m ? 0 : 1000000000000ull, b = m ? 1000000000ull : a + 20000000000ull;
            nt::prime_sieve_plan p{};
            if (!nt::prime_sieve_query(a, b, {0, 1}, p).ok()) return 2;
            std::vector<uint8_t> room(p.frame_bytes + 64);
            frame f(room.data(), room.size());
            const exec e{f, team_view{}};
            const double t0 = now();
            got[m] = m ? nt::prime_sieve_generate(p, e, out.data(), out.size()) : nt::prime_sieve_count(p, e);
            best[m] = std::min(best[m], now() - t0);
        }
    printf("count %.4f s (%llu)  generate %.4f s (%llu)\n", best[0], (unsigned long long)got[0], best[1], (unsigned long long)got[1]);
}
