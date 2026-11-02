// Two n x n products on 16 ranks: one after the other on all 16 (the rule at 16), against both at once on the halves
// (ranks 0-7 and 8-15, one CCD each; the rule at 8). args: n...
#include "plan/exec.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
struct job { core::limb *r[2]; const core::limb *a[2], *b[2]; size_t n; };
static void part(void *p, unsigned k, const exec &e) {
    job &j = *static_cast<job *>(p);
    const mul_rule rule{&default_tuning(), e.team.t ? e.team.width : 1, false, false};
    mul_by_rule(e, j.r[k], j.a[k], j.n, j.b[k], j.n, false, rule);
}
int main(int argc, char **argv) {
    std::vector<int> cpus;
    for (int c = 0; c < 16; ++c) cpus.push_back(c);
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(0, &self); sched_setaffinity(0, sizeof self, &self);
    team_options o; o.cpus = cpus.data(); o.width = 16; o.stack_bytes = size_t(64) << 20;
    std::vector<uint8_t> ts(team_storage_bytes(o));
    team *tm = nullptr;
    if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    const team_view tv{tm, 0, 16};
    const size_t fb = size_t(24) << 30;
    uint8_t *room = huge(fb);
    for (int i = 1; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        std::vector<core::limb> x(n), y(n), s(n), r1(2 * n), r2(2 * n);
        uint64_t z = 88172645463325252ull + n;
        for (size_t q = 0; q < n; ++q) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; x[q] = z; z ^= z << 13; z ^= z >> 7; z ^= z << 17; y[q] = z; z ^= z << 13; z ^= z >> 7; z ^= z << 17; s[q] = z; }
        frame f(room, fb);
        const exec e{f, tv};
        const mul_rule r16{&default_tuning(), 16, false, false};
        const mul_rule r8{&default_tuning(), 8, false, false};
        const uint64_t need8 = mul_need_of(n, n, false, r8).frame + (size_t(1) << 20);
        job j{{r1.data(), r2.data()}, {x.data(), y.data()}, {s.data(), s.data()}, n};
        auto seq = [&] { mul_by_rule(e, r1.data(), x.data(), n, s.data(), n, false, r16); mul_by_rule(e, r2.data(), y.data(), n, s.data(), n, false, r16); };
        auto par = [&] { exec_fork(e, 8, need8, need8, part, &j); };
        seq(); par();
        double bs = 1e9, bp = 1e9;
        for (int k = 0; k < 4; ++k) {
            double t0 = now(); seq(); bs = std::min(bs, now() - t0);
            t0 = now(); par(); bp = std::min(bp, now() - t0);
        }
        printf("n %9zu: two on W16 %8.2f ms, both at once on 2 x W8 %8.2f ms = %.3f\n", n, 1e3 * bs, 1e3 * bp, bp / bs);
    }
    team_destroy(tm);
}
