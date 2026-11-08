// Products alone and under load per team width class (docs/design/fp-team-tree.md 3c): balanced x * x on a 1/4-octave
// grid of totals, one call's ns on w = 1, 2, 4, 8, 16 ranks with the other ranks idle, and on w = 1, 2, 4, 8 ranks with
// W / w copies at once on the team's first W = 4, 8, 16 ranks (bh's w16 order: 12-15, 8-11, 0-7), each on its own w ranks
// (the loaded rule, plan::mul_rule::loaded). Each point: one warm call, then calls for about 30 ms per sample, 3 samples,
// the median; under load the median over the copies. One JSON line per point on stdout.
//   lcost [lo_log2_total hi_log2_total]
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
struct job {
    size_t n;
    unsigned w;
    bool loaded;
    limb *buf;          // per group 4n limbs: a, b (n each), r (2n)
    double t[16];       // per group: the median sample, s per call
};
static void run_group(job &j, const exec &e) {
    const unsigned g = e.team.base / j.w;
    limb *a = j.buf + size_t(g) * 4 * j.n, *b = a + j.n, *r = b + j.n;
    const plan::mul_rule rl{&plan::default_tuning(), j.w, false, j.loaded};
    plan::mul_by_rule(e, r, a, j.n, b, j.n, false, rl);   // (warm)
    double s[3];
    for (double &x : s) {
        int calls = 0;
        const double t0 = now();
        do {
            plan::mul_by_rule(e, r, a, j.n, b, j.n, false, rl);
            ++calls;
        } while (now() - t0 < 0.03);
        x = (now() - t0) / calls;
    }
    std::sort(s, s + 3);
    j.t[g] = s[1];
}
static void part(void *p, unsigned, const exec &e) {
    auto &j = *static_cast<job *>(p);
    if (e.team.width > j.w) {   // (halves down to w ranks)
        const size_t half = e.stack.room(64) / 2 - 4096;
        exec_fork(e, e.team.width / 2, half, half, part, p);
    } else
        run_group(j, e);
}
int main(int argc, char **argv) {
    const int lo = argc > 2 ? atoi(argv[1]) * 4 : 11 * 4, hi = argc > 2 ? atoi(argv[2]) * 4 : 22 * 4;
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};   // (bh's w16 order)
    team_options o;
    o.cpus = cpus.data();
    o.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(o));
    team *t = nullptr;
    if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    const size_t maxn = size_t(1) << (hi / 4 - 1);
    limb *buf = static_cast<limb *>(mmap(nullptr, 16 * 4 * maxn * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    for (size_t i = 0; i < 16 * 4 * maxn; ++i) buf[i] = 0x9E3779B97F4A7C15ull * (i + 1);
    const size_t FB = size_t(8) << 30;
    void *mem = mmap(nullptr, FB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    std::printf("{\"t\":\"run\",\"driver\":\"lcost\",\"library\":\"%s\"}\n", getenv("LIBSHA") ? getenv("LIBSHA") : "");
    for (int q = lo; q <= hi; ++q) {
        const size_t total = size_t(std::llround(std::exp2(q / 4.0))), n = total / 2;
        for (unsigned w : {1u, 2u, 4u, 8u, 16u}) {
            job j{n, w, false, buf, {}};
            frame f(mem, FB);
            run_group(j, exec{f, team_view{w > 1 ? t : nullptr, 0, w}});
            std::printf("{\"t\":\"m\",\"total\":%zu,\"w\":%u,\"busy\":%u,\"ns\":%.1f}\n", total, w, w, j.t[0] * 1e9);
            std::fflush(stdout);
        }
        for (unsigned W : {4u, 8u, 16u})
            for (unsigned w = 1; w < W && w <= 8; w *= 2) {
                job j{n, w, true, buf, {}};
                frame f(mem, FB);
                part(&j, 0, exec{f, team_view{t, 0, W}});
                std::vector<double> v(j.t, j.t + W / w);
                std::sort(v.begin(), v.end());
                std::printf("{\"t\":\"m\",\"total\":%zu,\"w\":%u,\"busy\":%u,\"ns\":%.1f}\n", total, w, W, v[v.size() / 2] * 1e9);
                std::fflush(stdout);
            }
    }
    team_destroy(t);
}
