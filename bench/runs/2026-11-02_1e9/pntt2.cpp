// NTT48 team candidates: 16 / w teams of w ranks at once, each its own n x n product by a forced candidate
// args: w n...
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
std::vector<int> cpus;
static double run(unsigned w, unsigned conc, size_t n, unsigned np, bool flat, bool deflt) {
    std::vector<double> dt(conc);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < conc; ++k)
        th.emplace_back([&, k] {
            std::vector<int> mine(cpus.begin() + k * w, cpus.begin() + k * w + w);
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(mine[0], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            team *tm = nullptr; std::vector<uint8_t> ts;
            team_options o; o.cpus = mine.data(); o.width = w; ts.resize(team_storage_bytes(o)); if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) abort();
            ntt48_plan p;
            if (deflt) { ntt48_limits l; l.threads = w; if (!ntt48_query(n, n, false, l, p).ok()) abort(); }
            else if (!ntt48_query_candidate(n, n, false, np, flat, p, flat ? 1 : w).ok()) { dt[k] = -1; team_destroy(tm); return; }
            const size_t fb = ntt48_frame_takes(p) + 4096;
            uint8_t *room = huge(fb);
            std::vector<core::limb> a(n), b(n), r(2 * n);
            uint64_t x = 88172645463325252ull + k;
            for (size_t i = 0; i < n; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
            frame f(room, fb);
            const team_view tv{tm, 0, w};
            const void *tab = ntt48_prepare(p, f, tv);
            void *work = f.take(p.work_bytes, p.work_alignment);
            ntt48_execute(p, tab, r.data(), a.data(), b.data(), work, tv);
            const double t0 = now();
            unsigned reps = 0;
            do { ntt48_execute(p, tab, r.data(), a.data(), b.data(), work, tv); ++reps; } while (now() - t0 < 0.2);
            dt[k] = (now() - t0) / reps;
            if (k == 0 && deflt) printf("   default: np %u %s width %u\n", p.np, p.flat ? "Flat" : "Bailey", p.width);
            munmap(room, fb);
            team_destroy(tm);
        });
    for (auto &t : th) t.join();
    double s = 0; for (double d : dt) { if (d < 0) return -1; s += d; }
    return s / conc;
}
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        printf("w %u n %zu (%u teams at once):\n", w, n, 16 / w);
        const double d = run(w, 16 / w, n, 0, false, true);
        printf("   default        : %9.1f us a product, throughput %8.1f us\n", 1e6 * d, 1e6 * d / (16 / w));
        for (unsigned np : {6u, 7u, 8u})
            for (bool flat : {false}) {
                const double t = run(w, 16 / w, n, np, flat, false);
                if (t > 0) printf("   np %u %-6s on %u: %9.1f us a product, throughput %8.1f us\n", np, flat ? "Flat" : "Bailey", w, 1e6 * t, 1e6 * t / (16 / w));
            }
    }
}
