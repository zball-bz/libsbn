// 16 / w teams of w ranks at once, each running n x n products on its team: time per product and the throughput
// (time / teams) against 16 W1 copies. args: w n...
#include "api/mul.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
using namespace sbn4;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]), teams = 16 / w;
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    // team k: CPUs k*w .. k*w + w - 1 (0-7 one CCD, 8-15 the other)
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        for (unsigned conc : {1u, teams}) {
            std::vector<double> dt(conc);
            std::vector<std::thread> th;
            for (unsigned k = 0; k < conc; ++k)
                th.emplace_back([&, k] {
                    std::vector<int> mine(cpus.begin() + k * w, cpus.begin() + k * w + w);
                    cpu_set_t s; CPU_ZERO(&s); CPU_SET(mine[0], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
                    team *tm = nullptr; std::vector<uint8_t> ts;
                    if (w > 1) { team_options o; o.cpus = mine.data(); o.width = w; ts.resize(team_storage_bytes(o)); if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) abort(); }
                    const size_t fb = size_t(64) << 20 | (n * 300);
                    uint8_t *room = huge(fb);
                    std::vector<limb> a(n), b(n), r(2 * n);
                    uint64_t x = 88172645463325252ull + k;
                    for (size_t j = 0; j < n; ++j) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[j] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[j] = x; }
                    frame f(room, fb);
                    const exec e{f, tm ? team_view{tm, 0, w} : team_view{}};
                    (void)mul(e, r.data(), a.data(), n, b.data(), n);
                    const double t0 = now();
                    unsigned reps = 0;
                    do { (void)mul(e, r.data(), a.data(), n, b.data(), n); ++reps; } while (now() - t0 < 0.25);
                    dt[k] = (now() - t0) / reps;
                    if (tm) team_destroy(tm);
                    munmap(room, fb);
                });
            for (auto &t : th) t.join();
            double s = 0; for (double d : dt) s += d;
            printf("w %2u n %8zu: %2u team(s) at once: %9.1f us a product, throughput %9.1f us\n", w, n, conc, 1e6 * s / conc, 1e6 * s / conc / conc);
        }
    }
}
