// scratch probe: the exact engine on a whole node [begin, begin + N) (the root's T and D), by merge route
// args: series N...   series: chud | e | zeta3 | acoth26 | log2   env: ROUNDS, ROUTES (e.g. "1 0"), LEAF
#include "series/catalog.hpp"
#include "series/engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const char *name = argv[1];
    series_term t = !strcmp(name, "chud") ? chudnovsky() : !strcmp(name, "e") ? e_minus_one() : !strcmp(name, "zeta3") ? zeta3()
                    : !strcmp(name, "acoth26") ? acoth(26) : log2_binary();
    series_facts F{};
    if (!series_analyze(t, F).ok()) return 1;
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;
    const uint64_t leaf = getenv("LEAF") ? strtoull(getenv("LEAF"), 0, 10) : 16;
    std::vector<int> routes = {1, 0};
    if (getenv("ROUTES")) { routes.clear(); for (const char *p = getenv("ROUTES"); *p;) { routes.push_back(int(strtol(p, (char **)&p, 10))); while (*p == ' ') ++p; } }
    const char *rname[] = {"automatic", "products", "pq16", "ntt48"};
    for (int i = 2; i < argc; ++i) {
        const uint64_t N = uint64_t(strtod(argv[i], 0)), a = F.term.begin, b = a + N;
        std::vector<uint64_t> tb(series_exact_room(F, part::t, a, b)), db(series_exact_room(F, part::d, a, b));
        double base = 0;
        for (int r : routes) {
            const merge_route rt = merge_route(r);
            const uint64_t qb = series_exact_bytes(F, a, b, need_t | need_d, leaf, 1, rt);
            std::vector<uint8_t> room(qb);
            double best = 1e9;
            for (int k = 0; k < rounds; ++k) {
                frame f(room.data(), qb);
                node_value out{};
                out.t.p = tb.data(), out.d.p = db.data();
                const double t0 = now();
                series_exact(F, a, b, need_t | need_d, leaf, exec{f}, out, rt);
                best = std::min(best, now() - t0);
            }
            if (!base) base = best;
            printf("%s N %llu route %-9s %.4f s  / first %.3f  frame %.1f MB\n", name, (unsigned long long)N, rname[r], best,
                   best / base, qb / 1e6);
        }
    }
}
