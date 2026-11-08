#include "partitions/pn.hpp"
#include "team/team.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::partitions;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team_options o; o.cpus = cpus.data(); o.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(o));
    team *t = nullptr;
    if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    for (int i = 1; i < argc; ++i) {
        const int e10 = atoi(argv[i]);
        u128 n = 1;
        for (int j = 0; j < e10; ++j) n *= 10;
        for (unsigned W : {16u, 8u, 4u}) {
            pn_limits lim; lim.threads = W;
            pn_plan p;
            if (!pn_query(n, lim, p).ok()) return 1;
            void *mem = mmap(nullptr, p.frame_bytes + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            std::vector<uint64_t> out(p.limbs);
            double best = 1e9; size_t peak = 0;
            for (int r = 0; r < (e10 <= 14 ? 3 : 1); ++r) {
                frame f(mem, p.frame_bytes);
                pn_report rep;
                const double t0 = now();
                pn_execute(p, exec{f, team_view{t, 0, W}}, out.data(), rep);
                best = std::min(best, now() - t0);
                peak = f.peak();
            }
            munmap(mem, p.frame_bytes + 4096);
            const double V = 8.0 * double(p.limbs);
            std::printf("10^%d W%-2u: %.3f s, quote %.1f MB (%.0f V), peak %.1f MB\n", e10, W, best, p.frame_bytes / 1e6, p.frame_bytes / V, peak / 1e6);
            std::fflush(stdout);
        }
    }
    team_destroy(t);
}
