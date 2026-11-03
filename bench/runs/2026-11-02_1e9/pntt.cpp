// NTT48 W1 candidates (np, Flat/Bailey) n x n, alone and 16 at once: per-call time
// args: copies n...
#include "plan/ntt48.hpp"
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
static double run(unsigned copies, const ntt48_plan &p, size_t n, unsigned reps) {
    std::vector<double> dt(copies);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < copies; ++k)
        th.emplace_back([&, k] {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[k], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            const size_t fb = ntt48_frame_takes(p) + 4096;
            uint8_t *room = huge(fb);
            std::vector<core::limb> a(n), b(n), r(2 * n);
            uint64_t x = 88172645463325252ull + k;
            for (size_t i = 0; i < n; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
            frame f(room, fb);
            const void *tab = ntt48_prepare(p, f);
            void *work = f.take(p.work_bytes, p.work_alignment);
            ntt48_execute(p, tab, r.data(), a.data(), b.data(), work);
            const double t0 = now();
            for (unsigned i = 0; i < reps; ++i) ntt48_execute(p, tab, r.data(), a.data(), b.data(), work);
            dt[k] = (now() - t0) / reps;
            munmap(room, fb);
        });
    for (auto &t : th) t.join();
    double s = 0; for (double d : dt) s += d;
    return s / copies;
}
int main(int argc, char **argv) {
    const unsigned copies = atoi(argv[1]);
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        ntt48_plan d;
        if (!ntt48_query(n, n, false, ntt48_limits{}, d).ok()) return 1;
        printf("n %zu: query np %u %s (trunk %u bits, rows 2^%u, cols 2^%u)\n", n, d.np, d.flat ? "Flat" : "Bailey", d.trunk_bits, d.row_log, d.column_log);
        for (unsigned np : {unsigned(d.np), unsigned(d.np + 1)})
            for (bool flat : {true, false}) {
                ntt48_plan p;
                if (!ntt48_query_candidate(n, n, false, np, flat, p).ok()) { printf("   np %u %s: unsupported\n", np, flat ? "Flat" : "Bailey"); continue; }
                const double one = run(1, p, n, 2);
                const unsigned reps = unsigned(std::max(2.0, 0.2 / one));
                const double t1 = run(1, p, n, reps), tk = run(copies, p, n, reps);
                printf("   np %u %-6s: alone %9.1f us, %u at once %9.1f us (%.2fx), work %.1f MB\n", np, flat ? "Flat" : "Bailey", 1e6 * t1, copies, 1e6 * tk, tk / t1, p.work_bytes / 1e6);
            }
    }
}
