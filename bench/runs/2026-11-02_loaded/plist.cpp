// The cancellation's feed alone: a plan over [a, a + terms) of a catalog series, its tables, one feed walked term by
// term: the sieve and cancel_lists (sum of the list lengths kept), ns a term; args: name terms gcd
#include "series/cancel.hpp"
#include "series/catalog.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    series_term t = chudnovsky();
    if (!strcmp(argv[1], "zeta3")) t = zeta3_zuniga();
    if (!strcmp(argv[1], "log2")) t = log2_zuniga();
    if (!strcmp(argv[1], "catalan")) t = catalan_pilehrood();
    series_facts F{};
    if (!series_analyze(t, F).ok()) return 1;
    const uint64_t a = F.factored, b = a + strtoull(argv[2], 0, 10);
    cancel_plan p;
    if (!cancel_query(F, a, b, uint32_t(1) << atoi(argv[3]), p)) return 2;
    std::vector<uint8_t> tab(p.table_bytes + 64), fr(p.prepare_bytes + 4096), feed(p.feed_bytes + 64);
    frame f(fr.data(), fr.size());
    auto al = [](std::vector<uint8_t> &v) { return reinterpret_cast<void *>((uintptr_t(v.data()) + 63) & ~uintptr_t(63)); };
    const cancel_tables ct = cancel_prepare(p, exec{f}, al(tab));
    for (int mode = 0; mode < 2; ++mode) {
        cancel_feed *fd = cancel_open(p, ct, a, b, al(feed));
        uint16_t qi[cancel_max_list], qe[cancel_max_list], ri[cancel_max_list], re[cancel_max_list];
        unsigned nq = 0, nr = 0;
        uint64_t sum = 0;
        const double t0 = now();
        for (uint64_t k = a; k < b; ++k) {
            cancel_lists(fd, k, qi, qe, &nq, ri, re, &nr);
            sum += nq + nr;
            if (mode) for (unsigned i = 0; i < nq; ++i) sum += qe[i] * qi[i];
        }
        printf("%s %s terms gcd %s: %.1f ns a term (bound %llu, %u primes, list entries %.1f a term, %u groups)\n", argv[1], argv[2], argv[3],
               1e9 * (now() - t0) / double(b - a), (unsigned long long)p.bound, p.primes, double(sum) / double(b - a), p.groups);
    }
}
