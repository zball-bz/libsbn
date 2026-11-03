// a W1 serial subtree of pi's block 0 part size, alone and as 16 copies at once (each its own thread, CPU, frame)
// args: terms copies
#include "series/constant.hpp"
#include "series/engine.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const uint64_t terms = strtoull(argv[1], 0, 10);
    const unsigned copies = atoi(argv[2]);
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    series_limits lim; lim.threads = 1;
    constant_plan cp;
    const int64_t n = int64_t(std::ceil(1e9 * std::log2(10.0) / 64));
    if (!constant_query(constant_id::pi, -64 * n, lim, series_switches{}, cp).ok()) return 1;
    const series_plan &p = cp.comp[0];
    series_tree tr = p.sw.tree; tr.forks = 0;
    if (getenv("GCD")) tr.gcd = uint8_t(atoi(getenv("GCD")));
    const uint64_t a = getenv("OFF") ? strtoull(getenv("OFF"), 0, 10) : 0, b = a + terms;
    const unsigned need = 7;
    const uint64_t qb = series_exact_bytes(p.F, a, b, need, tr, 1);
    std::vector<double> dt(copies);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < copies; ++k)
        th.emplace_back([&, k] {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[k], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            uint8_t *room = huge(qb + 4096);
            std::vector<core::limb> t(series_exact_room(p.F, part::t, a, b)), d(series_exact_room(p.F, part::d, a, b)), u(series_exact_room(p.F, part::u, a, b));
            node_value o{}; o.t.p = t.data(), o.d.p = d.data(), o.u.p = u.data();
            for (int r = 0; r < 2; ++r) {   // the first warms the pages
                frame f(room, qb);
                const double t0 = now();
                series_exact(p.F, a, b, need, tr, exec{f}, o);
                dt[k] = now() - t0;
            }
        });
    for (auto &x : th) x.join();
    double s = 0, mx = 0; for (double x : dt) s += x, mx = std::max(mx, x);
    printf("%llu terms from %llu x %u copies, gcd %u: mean %.3f s, max %.3f s (frame %.1f MB)\n", (unsigned long long)terms, (unsigned long long)a, copies, tr.gcd, s / copies, mx, qb / 1e6);
}
