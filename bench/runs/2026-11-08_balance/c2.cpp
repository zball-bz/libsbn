#include "plan/fexp.hpp"
#include "team/team.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const int64_t k = atoll(argv[1]);
    const unsigned W = unsigned(atoi(argv[2]));
    const int reps = argc > 3 ? atoi(argv[3]) : 1;
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team_options o; o.cpus = cpus.data(); o.width = 16;
    const size_t sbytes = team_storage_bytes(o);
    uint8_t *store = static_cast<uint8_t *>(mmap(nullptr, sbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (getenv("HUGE")) madvise(store, sbytes, MADV_HUGEPAGE);
    std::fprintf(stderr, "team storage %.1f MB\n", sbytes / 1e6);
    team *t = nullptr;
    if (!team_prepare(&t, o, store, sbytes).ok()) return 1;
    std::vector<uint64_t> xd(k + 1), z(k + 8);
    uint64_t s = 88172645463325252ull;
    for (auto &w : xd) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w = s; }
    xd[k] = 25651000000ull;
    const fp::fx x{xd.data(), 1, uint64_t(k + 1)};
    const double V = 8.0 * double(k);
    plan::fp_exp_plan p;
    if (!plan::fp_exp_query(k, false, plan::mul_limits{0, W}, p).ok()) return 2;
    const double FX = getenv("FRAMEX") ? atof(getenv("FRAMEX")) : 1.0; const size_t FB = size_t(p.frame_bytes * FX); void *mem = mmap(nullptr, FB + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (getenv("HUGE")) madvise(mem, FB + 4096, MADV_HUGEPAGE);
    for (int r = 0; r < reps; ++r) {
        frame f(mem, FB);
        const double t0 = now();
        plan::fp_exp_execute(p, exec{f, team_view{W > 1 ? t : nullptr, 0, W}}, z.data(), x);
        std::fprintf(stderr, "== k %lld W%u: %.6f s, quote %.1f V\n", (long long)k, W, now() - t0, p.frame_bytes / V);
    }
    unsigned long long h = 0;
    for (int64_t i = 0; i < k; ++i) h = h * 1000003 + z[i];
    std::fprintf(stderr, "hash %llx\n", h);
    munmap(mem, FB + 4096);
    team_destroy(t);
}
