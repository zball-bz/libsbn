// W1 products n x n by the loaded (fork part) rule, `copies` at once on SBN_PERF_CPUS: per-call time and the DRAM
// fills into L2 per call (each thread counts itself: perf l2_fill_rsp_src.dram_io_near, 64-byte lines), over the
// output's bytes (16 n). args: copies loaded(0/1) n...
#include "plan/exec.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
static int counter() {
    perf_event_attr a; memset(&a, 0, sizeof a);
    a.size = sizeof a, a.type = PERF_TYPE_RAW, a.config = 0x100000865ull, a.disabled = 0, a.exclude_hv = 1;
    return int(syscall(SYS_perf_event_open, &a, 0, -1, -1, 0));
}
static uint64_t rd(int fd) { uint64_t v = 0; if (read(fd, &v, 8) != 8) v = 0; return v; }
std::vector<int> cpus;
int main(int argc, char **argv) {
    const unsigned copies = atoi(argv[1]);
    const bool loaded = atoi(argv[2]);
    if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    const mul_rule rule{&default_tuning(), 1, false, loaded};
    for (int i = 3; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        const mul_need need = mul_need_of(n, n, false, rule);
        std::vector<double> dt(copies); std::vector<uint64_t> fills(copies); std::vector<unsigned> rp(copies);
        std::atomic<unsigned> ready{0};
        std::vector<std::thread> th;
        for (unsigned k = 0; k < copies; ++k)
            th.emplace_back([&, k] {
                cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[k], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
                const size_t fb = need.frame + (size_t(64) << 20);
                uint8_t *room = huge(fb);
                std::vector<core::limb> a(n), b(n), r(2 * n);
                uint64_t x = 88172645463325252ull + k;
                for (size_t j = 0; j < n; ++j) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[j] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[j] = x; }
                frame f(room, fb);
                const exec e{f, team_view{}};
                const double w0 = now();
                mul_by_rule(e, r.data(), a.data(), n, b.data(), n, false, rule);
                const double one = now() - w0;
                const unsigned reps = unsigned(std::max(3.0, 0.4 / one));
                ++ready; while (ready.load() < copies) {}
                const int fd = counter();
                const uint64_t c0 = rd(fd);
                const double t0 = now();
                for (unsigned j = 0; j < reps; ++j) mul_by_rule(e, r.data(), a.data(), n, b.data(), n, false, rule);
                dt[k] = (now() - t0) / reps;
                fills[k] = (rd(fd) - c0) / reps, rp[k] = reps;
                close(fd);
                munmap(room, fb);
            });
        for (auto &t : th) t.join();
        double s = 0, fsum = 0; for (unsigned k = 0; k < copies; ++k) s += dt[k], fsum += double(fills[k]);
        s /= copies, fsum /= copies;
        printf("n %8zu x%u %s: %9.1f us/call, DRAM reads %7.1f MB/call = %.2f x output, %.0f GB/s per copy (%.0f all)\n", n, copies, loaded ? "loaded" : "unloaded",
               1e6 * s, fsum * 64 / 1e6, fsum * 64 / (16.0 * n), fsum * 64 / s / 1e9, copies * fsum * 64 / s / 1e9);
    }
}
