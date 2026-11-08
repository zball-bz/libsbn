// W1 value time (us; query + execute, least of 7 batches of >= 2 ms) by the tree's leaf: auto, 8 .. 1024 (1024: one batch
// below 1024 terms). args: digits...
#include "series/constant.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/mman.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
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
    const size_t rb = size_t(512) << 20;
    uint8_t *room = static_cast<uint8_t *>(mmap(nullptr, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    for (size_t i = 0; i < (size_t(64) << 20); i += 4096) room[i] = 0;
    const char *names[5] = {"pi", "e", "log2", "zeta3", "catalan"};
    const uint32_t leaves[] = {0, 8, 16, 32, 64, 128};
    std::printf("%-8s %6s %6s %5s", "const", "digits", "terms", "auto");
    for (uint32_t L : leaves) std::printf(" %8u", L);
    std::printf("\n");
    for (int ci = 1; ci < argc; ++ci) {
        const uint64_t digits = strtoull(argv[ci], nullptr, 10);
        for (unsigned c = 0; c < 5; ++c) {
            const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623) + 64);
            constant_plan p0;
            if (!constant_query(constant_id(c), leps, series_limits{}, series_switches{}, p0).ok()) return 1;
            std::printf("%-8s %6llu %6llu %5u", names[c], (unsigned long long)digits, (unsigned long long)(p0.comp[0].end - p0.comp[0].F.term.begin), p0.comp[0].sw.tree.leaf);
            std::vector<fp::limb> z(size_t(p0.limbs) + 8);
            for (uint32_t L : leaves) {
                series_switches sw;
                sw.tree.leaf = L;
                const double t = best([&] { constant_plan q; constant_query(constant_id(c), leps, series_limits{}, sw, q); frame f(room, rb); constant_execute(q, exec{f, team_view{}}, z.data()); });
                std::printf(" %8.2f", t);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }
}
