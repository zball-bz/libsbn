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
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team_options o; o.cpus = cpus.data(); o.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(o));
    team *t = nullptr;
    if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    for (int i = 1; i < argc; ++i) {
        const int64_t k = atoll(argv[i]);
        std::vector<uint64_t> xd(k + 1), z(k + 8);
        uint64_t s = 88172645463325252ull;
        for (auto &w : xd) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; w = s; }
        xd[k] = 25651000000ull;
        const fp::fx x{xd.data(), 1, uint64_t(k + 1)};
        const double V = 8.0 * double(k);
        for (int cfg = 0; cfg < 4; ++cfg) {
            if (cfg == 1) continue;
            const unsigned W = cfg == 0 ? 16 : cfg == 2 ? 8 : 4;
            const double lim = cfg == 1 ? 40 * V : 0;
            plan::fp_exp_plan p;
            if (!plan::fp_exp_query(k, false, plan::mul_limits{uint64_t(lim), W}, p).ok()) continue;
            void *mem = mmap(nullptr, p.frame_bytes + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            double best = 1e9;
            for (int r = 0; r < (k < 1000000 ? 3 : 1); ++r) {
                frame f(mem, p.frame_bytes);
                const double t0 = now();
                plan::fp_exp_execute(p, exec{f, team_view{W > 1 ? t : nullptr, 0, W}}, z.data(), x);
                best = std::min(best, now() - t0);
            }
            munmap(mem, p.frame_bytes + 4096);
            std::printf("k %lld W%-2u %s: %.3f s, quote %.1f V\n", (long long)k, W, p.method == 4 ? "lean " : "burst", best, p.frame_bytes / V);
            std::fflush(stdout);
        }
    }
    team_destroy(t);
}
