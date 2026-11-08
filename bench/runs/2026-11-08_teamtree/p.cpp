// products alone vs with every other group of the team running the same product (contention)
#include "plan/mul.hpp"
#include "plan/tune.hpp"
#include "team/exec.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using core::limb;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct job {
    size_t n;
    unsigned w;
    bool loaded;
    int reps;
    size_t gbytes;
    limb *buf;   // per group 4n limbs: a, b (n each), r (2n)
    double t[16];
};
static void run_group(job &j, const exec &e) {
    const unsigned g = e.team.base / j.w;
    limb *a = j.buf + size_t(g) * 4 * j.n, *b = a + j.n, *r = b + j.n;
    double best = 1e9;
    for (int k = 0; k < j.reps; ++k) {
        const double t0 = now();
        plan::mul_by_rule(e, r, a, j.n, b, j.n, false, plan::mul_rule{&plan::default_tuning(), j.w, false, j.loaded});
        best = std::min(best, now() - t0);
    }
    j.t[g] = best;
}
static void part(void *p, unsigned, const exec &e) {
    auto &j = *static_cast<job *>(p);
    if (e.team.width > j.w) {
        const unsigned h = e.team.width / 2;
        exec_fork(e, h, e.stack.room(64) / 2 - 4096, e.stack.room(64) / 2 - 4096, part, p);
    } else
        run_group(j, e);
}
int main(int argc, char **argv) {
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team_options o; o.cpus = cpus.data(); o.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(o));
    team *t = nullptr;
    if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    const size_t maxn = 1830000;
    limb *buf = static_cast<limb *>(mmap(nullptr, 16 * 4 * maxn * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    for (size_t i = 0; i < 16 * 4 * maxn; ++i) buf[i] = 0x9E3779B97F4A7C15ull * (i + 1);
    const size_t FB = size_t(8) << 30;
    void *mem = mmap(nullptr, FB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (int i = 1; i < argc; ++i) {
        const size_t n = size_t(atoll(argv[i]));
        const int reps = n <= 20000 ? 40 : n <= 200000 ? 10 : 4;
        std::printf("n %zu:", n);
        for (unsigned w : {1u, 2u, 4u, 8u, 16u}) {
            const double est = plan::mul_cost_ns(plan::default_tuning(), n, n, w) / 1e6;
            job j{n, w, false, reps, 0, buf, {}};
            {   // alone: group 0 on ranks 0 .. w-1
                frame f(mem, FB);
                run_group(j, exec{f, team_view{w > 1 ? t : nullptr, 0, w}});
            }
            const double alone = j.t[0];
            double cmed = 0, lmed = 0;
            if (w < 16) {
                for (int L = 0; L < 2; ++L) {
                    j.loaded = L;
                    frame f(mem, FB);
                    part(&j, 0, exec{f, team_view{t, 0, 16}});
                    std::vector<double> v(j.t, j.t + 16 / w);
                    std::sort(v.begin(), v.end());
                    (L ? lmed : cmed) = v[v.size() / 2];
                }
            }
            std::printf("  w%u est %.2f alone %.2f all %.2f/%.2f (x%.2f/%.2f)", w, est, alone * 1e3, cmed * 1e3, lmed * 1e3, cmed / alone, lmed / alone);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    team_destroy(t);
}
