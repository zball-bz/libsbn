// W1 products n x n, alone and `copies` at once (each its own thread, CPU, frame): per-call time and the ratio
// args: copies n...
#include "api/mul.hpp"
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
static double run(unsigned copies, const std::vector<int> &cpus, size_t n, unsigned reps) {
    std::vector<double> dt(copies);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < copies; ++k)
        th.emplace_back([&, k] {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[k], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            const size_t fb = size_t(64) << 20 | (n * 200);
            uint8_t *room = huge(fb);
            std::vector<limb> a(n), b(n), r(2 * n);
            uint64_t x = 88172645463325252ull + k;
            for (size_t i = 0; i < n; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
            frame f(room, fb);
            (void)mul(exec{f}, r.data(), a.data(), n, b.data(), n);
            const double t0 = now();
            for (unsigned i = 0; i < reps; ++i) (void)mul(exec{f}, r.data(), a.data(), n, b.data(), n);
            dt[k] = (now() - t0) / reps;
            munmap(room, fb);
        });
    for (auto &t : th) t.join();
    double s = 0; for (double d : dt) s += d;
    return s / copies;
}
int main(int argc, char **argv) {
    const unsigned copies = atoi(argv[1]);
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        const double one = run(1, cpus, n, 3);
        const unsigned reps = unsigned(std::max(2.0, 0.25 / one));
        const double t1 = run(1, cpus, n, reps), tk = run(copies, cpus, n, reps);
        mul_plan p;
        mul_limits lim;
        const bool okq = mul_query(n, n, false, lim, p).ok();
        printf("n %8zu: alone %10.1f us, %2u at once %10.1f us: %.2fx  (%s)\n", n, 1e6 * t1, copies, 1e6 * tk, tk / t1,
               okq ? mul_algorithm_name(mul_describe(p).algorithm) : "?");
    }
}
