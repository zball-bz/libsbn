// One exact node [a, a + terms) of a catalog series on one rank, cancelling with at most `vectors` 64-byte groups
// (series_tree::gcd_vectors): the plan (lanes by width, primes, progressions) and the time; vectors 0: no cancellation.
// args: name terms leaf gcd vectors [a]
#include "series/cancel.hpp"
#include "series/catalog.hpp"
#include "series/engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/mman.h>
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
    const uint64_t a = argc > 6 ? strtoull(argv[6], 0, 10) : F.term.begin, b = a + strtoull(argv[2], 0, 10);
    series_tree tr;
    const unsigned vec = unsigned(atoi(argv[5]));
    tr.leaf = uint32_t(atoi(argv[3])), tr.gcd = vec ? uint8_t(atoi(argv[4])) : 0, tr.forks = 0, tr.gcd_rule = 0;
    tr.gcd_vectors = uint8_t(vec);
    if (vec) {
        static cancel_plan p;
        if (cancel_query(F, std::max(a, F.factored), b, 1u << tr.gcd, vec, p))
            printf("plan: w16 %u w8 %u primes %u (largest %u, bound %llu) progressions %u\n", p.w16, p.w8, p.primes,
                   p.prime[p.primes > p.w16 ? p.w16 + (p.primes - std::min(p.primes, p.w16)) - 1 : p.primes - 1],
                   (unsigned long long)p.bound, p.progressions);
    }
    const unsigned need = need_t | need_d | need_u;
    const uint64_t qb = series_exact_bytes(F, a, b, need, tr, 1);
    auto *room = static_cast<uint8_t *>(mmap(nullptr, qb + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    madvise(room, qb + 4096, MADV_HUGEPAGE);
    for (size_t i = 0; i < qb + 4096; i += 4096) room[i] = 0;
    std::vector<uint64_t> tb(series_exact_room(F, part::t, a, b)), db(series_exact_room(F, part::d, a, b)), ub(series_exact_room(F, part::u, a, b));
    double best = 1e9;
    node_value o{};
    for (int r = 0; r < 2; ++r) {
        o = node_value{};
        o.t.p = tb.data(), o.d.p = db.data(), o.u.p = ub.data();
        frame f(room, qb);
        const double t0 = now();
        series_exact(F, a, b, need, tr, exec{f}, o);
        best = std::min(best, now() - t0);
    }
    printf("%s [%llu, %llu) leaf %u gcd %u vectors %u: %.4f s; T %llu D %llu U %llu limbs\n", argv[1], (unsigned long long)a,
           (unsigned long long)b, tr.leaf, tr.gcd, vec, best, (unsigned long long)o.t.n, (unsigned long long)o.d.n,
           (unsigned long long)o.u.n);
}
