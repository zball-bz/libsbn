// The machine's memory bandwidth: `copies` threads (SBN_PERF_CPUS in order), each over its own 512 MB, at once:
// read-only (a sum of 64-byte lines), write-only (stores), copy (memcpy halves); GB/s summed over the threads
#include <immintrin.h>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned copies = unsigned(atoi(argv[1]));
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS"))
        for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    const size_t bytes = size_t(512) << 20;
    std::barrier<> bar(copies);
    std::vector<double> t[3];
    for (auto &v : t) v.assign(copies, 0);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < copies; ++k)
        th.emplace_back([&, k] {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[k], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            auto *m = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            madvise(m, bytes, MADV_HUGEPAGE);
            memset(m, 1, bytes);
            __m512i acc = _mm512_setzero_si512();
            for (int round = 0; round < 3; ++round) {
                bar.arrive_and_wait();
                double t0 = now();
                for (size_t i = 0; i < bytes; i += 64) acc = _mm512_add_epi64(acc, _mm512_load_si512(m + i));
                t[0][k] = std::max(t[0][k], 0.0) + 0; const double r = now() - t0;
                bar.arrive_and_wait();
                t0 = now();
                const __m512i v = _mm512_set1_epi64(round);
                for (size_t i = 0; i < bytes; i += 64) _mm512_store_si512(m + i, v);
                const double wtime = now() - t0;
                bar.arrive_and_wait();
                t0 = now();
                memcpy(m, m + bytes / 2, bytes / 2);
                const double c = now() - t0;
                if (round == 2) t[0][k] = r, t[1][k] = wtime, t[2][k] = c;
            }
            volatile long long sink = _mm512_reduce_add_epi64(acc); (void)sink;
        });
    for (auto &x : th) x.join();
    const char *name[3] = {"read", "write", "copy"};
    for (int i = 0; i < 3; ++i) {
        double gbs = 0;
        for (unsigned k = 0; k < copies; ++k) gbs += (i == 2 ? double(bytes) : double(bytes)) / t[i][k] / 1e9;
        printf("%u threads %s: %.1f GB/s (bytes moved: %s)\n", copies, name[i], gbs, i == 2 ? "read + write" : "one way");
    }
}
