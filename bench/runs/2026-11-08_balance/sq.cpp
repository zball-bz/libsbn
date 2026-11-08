// squares against products by team width, unloaded (the tasks' squarings, docs/design/fp-team-tree.md 3f)
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using core::limb;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double timeit(const exec &e, limb *r, const limb *a, const limb *b, size_t n, bool sq, unsigned w) {
    const plan::mul_rule rl{&plan::default_tuning(), w, false, false};
    plan::mul_by_rule(e, r, a, n, sq ? a : b, n, sq, rl);
    double s[3];
    for (double &x : s) {
        int calls = 0;
        const double t0 = now();
        do { plan::mul_by_rule(e, r, a, n, sq ? a : b, n, sq, rl); ++calls; } while (now() - t0 < 0.03);
        x = (now() - t0) / calls;
    }
    std::sort(s, s + 3);
    return s[1];
}
int main(int argc, char **argv) {
    const int lo = atoi(argv[1]) * 2, hi = atoi(argv[2]) * 2;
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team_options o; o.cpus = cpus.data(); o.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(o));
    team *t = nullptr;
    if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    const size_t maxn = size_t(1) << (hi / 2);
    limb *buf = static_cast<limb *>(mmap(nullptr, 4 * maxn * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    for (size_t i = 0; i < 4 * maxn; ++i) buf[i] = 0x9E3779B97F4A7C15ull * (i + 1);
    const size_t FB = size_t(8) << 30;
    void *mem = mmap(nullptr, FB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (int q = lo; q <= hi; ++q) {
        const size_t n = size_t(std::llround(std::exp2(q / 2.0))) / 2;
        std::printf("total %8zu:", 2 * n);
        for (unsigned w : {1u, 4u, 8u, 16u}) {
            frame f(mem, FB);
            const exec e{f, team_view{w > 1 ? t : nullptr, 0, w}};
            const double m = timeit(e, buf + 2 * maxn, buf, buf + maxn, n, false, w), s = timeit(e, buf + 2 * maxn, buf, buf + maxn, n, true, w);
            std::printf("  w%u mul %.3f sqr %.3f (%.2f) model %.3f |", w, m * 1e3, s * 1e3, s / m,
                        plan::mul_cost_ns(plan::default_tuning(), n, n, w) / 1e6);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    team_destroy(t);
}
