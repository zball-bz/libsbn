// scratch: gcd on a team (SBN_PERF_CPUS, the caller on the first) against the same call alone; interleaved, medians.
// usage: mtprobe OP N... (OP gcd | exgcd | jacobi)
#include "api/gcd.hpp"
#include "team/team.hpp"
#include "plan/gcd.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sstream>
#include <string>
#include <vector>
using limb = uint64_t;
static uint64_t seed = 0x51ed27a1;
static limb rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
int main(int argc, char **argv) {
    std::vector<int> cpus;
    { std::istringstream in(getenv("SBN_PERF_CPUS") ? getenv("SBN_PERF_CPUS") : ""); std::string it; while (std::getline(in, it, ',')) cpus.push_back(atoi(it.c_str())); }
    // no SBN_PERF_CPUS (one CPU): W1 alone
    const bool w1only = cpus.size() < 2;
    sbn4::team *t = nullptr;
    if (!w1only) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[0], &s); sched_setaffinity(0, sizeof s, &s);
        sbn4::team_options o; o.cpus = cpus.data(); o.width = unsigned(cpus.size());
        const size_t tb = sbn4::team_storage_bytes(o);
        void *ts = std::aligned_alloc(4096, (tb + 4095) & ~size_t(4095));
        if (!sbn4::team_prepare(&t, o, ts, tb).ok()) { puts("team prepare"); return 1; }
    }
    const std::string op = argv[1];
    std::vector<uint8_t> work(size_t(1) << 31);
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 0);
        const unsigned K = n >= 131072 ? 1 : n >= 32768 ? 2 : 4, reps = n <= 4096 ? 8 : n <= 16384 ? 2 : 1,
                       rounds = n <= 65536 ? 7 : n <= 262144 ? 5 : 3;
        std::vector<std::vector<limb>> A(K, std::vector<limb>(n)), B(K, std::vector<limb>(n));
        for (unsigned j = 0; j < K; ++j) { for (size_t k = 0; k < n; ++k) A[j][k] = rnd(), B[j][k] = rnd(); A[j][n - 1] |= limb(1) << 63; B[j][n - 1] |= limb(1) << 63; B[j][0] |= 1; }
        std::vector<limb> g(n + 4), x(n + 4), y(n + 4);
        long sink = 0;
        auto call = [&](bool team, unsigned j) {
            sbn4::frame f(work.data(), work.size());
            const sbn4::exec e{f, team ? sbn4::team_all(t) : sbn4::team_view{}};
            size_t gn = 0; int jj = 0;
            sbn4::signed_limbs xs{x.data(), 0, false}, ys{y.data(), 0, false};
            if (op == "gcd") (void)sbn4::gcd(e, g.data(), gn, A[j].data(), n, B[j].data(), n);
            else if (op == "exgcd") (void)sbn4::gcdext(e, g.data(), gn, &xs, &ys, A[j].data(), n, B[j].data(), n);
            else (void)sbn4::jacobi(e, jj, A[j].data(), n, false, B[j].data(), n);
            sink += long(gn) + jj;
        };
        std::vector<double> t1, tw;
        const bool now1 = getenv("NOW1") != nullptr;   // the team alone (no W1 side)
        const unsigned R0 = getenv("ROUNDS") ? unsigned(atoi(getenv("ROUNDS"))) : (now1 || w1only ? 3u : rounds);
        for (unsigned r = 0; r < R0; ++r)
            for (int side = 0; side < (w1only || now1 ? 1 : 2); ++side) {
                const bool team = w1only ? false : now1 ? true : ((r + side) & 1);
                const double t0 = now();
                for (unsigned rep = 0; rep < reps; ++rep) for (unsigned j = 0; j < K; ++j) call(team, j);
                (team ? tw : t1).push_back((now() - t0) / (reps * K) / 1e3);
            }
        if (getenv("QUOTE")) { sbn4::plan::gcd_plan p1{}, pw{}; sbn4::plan::mul_limits l1{}, lw{}; lw.threads = unsigned(cpus.size());
            sbn4::plan::gcd_query(n, n, l1, p1); sbn4::plan::gcd_query(n, n, lw, pw);
            printf("quote\t%zu\tW1 %.1f MB\tW%zu %.1f MB\n", n, p1.frame_bytes / 1e6, cpus.size(), pw.frame_bytes / 1e6); }
        std::sort(t1.begin(), t1.end()); std::sort(tw.begin(), tw.end());
        const double m1 = t1.empty() ? 0 : t1[t1.size() / 2], mw = tw.empty() ? 0 : tw[tw.size() / 2];
        printf("%s\t%zu\tW1 %.1f us\tW%zu %.1f us\tW/W1 %.3f\n", op.c_str(), n, m1, cpus.size(), mw, mw / m1);
        if (sink == 42) puts("");
    }
    if (t) sbn4::team_destroy(t);
}
