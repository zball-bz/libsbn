// loop: args id digits reps mode (0 execute only, 1 query only)
#include "series/constant.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
int main(int argc, char **argv) {
    const constant_id id = constant_id(atoi(argv[1]));
    const uint64_t digits = strtoull(argv[2], nullptr, 10);
    const long reps = atol(argv[3]);
    const int mode = atoi(argv[4]);
    const size_t rb = size_t(256) << 20;
    uint8_t *room = static_cast<uint8_t *>(mmap(nullptr, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    for (size_t i = 0; i < rb; i += 4096) room[i] = 0;
    series_limits lim; lim.threads = 1; series_switches sw;
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623) + 64);
    constant_plan p;
    if (!constant_query(id, leps, lim, sw, p).ok()) return 1;
    std::vector<fp::limb> z(size_t(p.limbs) + 4);
    uint64_t s = 0;
    for (long r = 0; r < reps; ++r) {
        if (mode == 0) { frame f(room, rb); constant_execute(p, exec{f, team_view{}}, z.data()); s += z[0]; }
        else { constant_plan q; constant_query(id, leps, lim, sw, q); s += q.frame_bytes; }
    }
    std::printf("%llu\n", (unsigned long long)s);
}
