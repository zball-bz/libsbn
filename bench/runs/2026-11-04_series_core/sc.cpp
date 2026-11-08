// W1 small constants: per call (us), least of 7 batches of >= 2 ms: q = constant_query, v = query + constant_execute,
// d = constant_digits_query + constant_digits. args: digits...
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
    double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e6;
}
int main(int argc, char **argv) {
    const size_t rb = size_t(512) << 20;
    uint8_t *room = static_cast<uint8_t *>(mmap(nullptr, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    madvise(room, rb, MADV_HUGEPAGE);
    for (size_t i = 0; i < (size_t(64) << 20); i += 4096) room[i] = 0;
    const constant_id ids[6] = {constant_id::pi, constant_id::e, constant_id::log2, constant_id::zeta3, constant_id::catalan, constant_id::gamma};
    const char *names[6] = {"pi", "e", "log2", "zeta3", "catalan", "gamma"};
    for (int ci = 1; ci < argc; ++ci) {
        const uint64_t digits = strtoull(argv[ci], nullptr, 10);
        for (unsigned c = 0; c < 6; ++c) {
            series_limits lim; lim.threads = 1; series_switches sw;
            const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623) + 64);
            constant_plan p; digits_plan d;
            if (!constant_query(ids[c], leps, lim, sw, p).ok() || !constant_digits_query(ids[c], digits, lim, sw, d).ok()) return 1;
            std::vector<fp::limb> z(size_t(p.limbs) + 4);
            std::vector<uint8_t> out(d.layout.bytes);
            const double tq = best([&] { constant_plan q; constant_query(ids[c], leps, lim, sw, q); });
            const double tv = best([&] { constant_plan q; constant_query(ids[c], leps, lim, sw, q); frame f(room, rb); constant_execute(q, exec{f, team_view{}}, z.data()); });
            const double td = best([&] { digits_plan q; constant_digits_query(ids[c], digits, lim, sw, q); frame f(room, rb); constant_digits(q, exec{f, team_view{}}, out.data()); });
            std::printf("%s %llu q %.3f v %.3f d %.3f\n", names[c], (unsigned long long)digits, tq, tv, td);
        }
    }
}
