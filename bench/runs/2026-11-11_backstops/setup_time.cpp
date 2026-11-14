// R2 setup timer (README.md here): region::create + destroy (64 MiB and 1 GiB without a team; 1 GiB with a team of the
// CPUs given; the default size, physical memory, without a team) and team_prepare + team_destroy in caller storage (the
// CPUs given), the caller pinned to the first CPU. Usage: setup_time REPS CPU0,CPU1,...: REPS calls each, round-robin over
// the cases; the median ns per create + destroy. Output: "case<TAB>ns" lines.
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sched.h>
#include <string>
#include <vector>

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const int REPS = std::atoi(argv[1]);
    std::vector<int> cpus;
    for (const char *p = argv[2]; *p;) {
        cpus.push_back(int(std::strtol(p, const_cast<char **>(&p), 10)));
        if (*p == ',') ++p;
    }
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    if (sched_setaffinity(0, sizeof self, &self)) return 3;
    const std::string W = "w" + std::to_string(cpus.size());
    struct tcase {
        std::string id;
        std::function<void()> f;
        std::vector<double> ns;
    };
    auto region_case = [&](uint64_t bytes, bool team) {
        return [&cpus, bytes, team] {
            sbn4::region r;
            sbn4::region_options o;
            o.bytes = bytes;
            if (team) o.team.cpus = cpus.data(), o.team.width = unsigned(cpus.size());
            if (!r.create(o).ok()) std::abort();
        };
    };
    sbn4::team_options to;
    to.cpus = cpus.data();
    to.width = unsigned(cpus.size());
    std::vector<uint8_t> store(sbn4::team_storage_bytes(to), 0);
    std::vector<tcase> cs;
    cs.push_back({"region k64M", region_case(uint64_t(64) << 20, false), {}});
    cs.push_back({"region k1G", region_case(uint64_t(1) << 30, false), {}});
    cs.push_back({"region kphys", region_case(0, false), {}});
    cs.push_back({"region_team k1G" + W, region_case(uint64_t(1) << 30, true), {}});
    cs.push_back({"team_prepare k" + W, [&] {
                      sbn4::team *t = nullptr;
                      if (!sbn4::team_prepare(&t, to, store.data(), store.size()).ok()) std::abort();
                      sbn4::team_destroy(t);
                  }, {}});
    for (tcase &c : cs) c.f();   // (warm)
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs) {
            const double t0 = now();
            c.f();
            c.ns.push_back(1e9 * (now() - t0));
        }
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.1f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
}
