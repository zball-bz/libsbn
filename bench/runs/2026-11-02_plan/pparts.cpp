// the query's parts: the blocks, the chain's account (each block's tree: forks decided, accounted), the estimates
#include "series/catalog.hpp"
#include "series/plan.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const char *name = argv[2];
    series_term t = !strcmp(name, "chud") ? chudnovsky() : !strcmp(name, "e") ? e_minus_one() : !strcmp(name, "zeta3") ? zeta3()
                    : !strcmp(name, "acoth26") ? acoth(26) : log2_binary();
    series_facts F{}; series_analyze(t, F);
    const double bits = atof(argv[3]) * std::log2(10.0);
    series_limits lim; lim.threads = w;
    series_plan p;
    double t0 = now(); series_query(F, bits, lim, series_switches{}, p); const double tq = now() - t0;
    std::vector<uint64_t> cut(p.blocks + 1);
    t0 = now(); series_blocks(p, cut.data()); const double tb = now() - t0;
    t0 = now(); const uint64_t qb = series_limited_bytes(F, cut.data(), p.blocks, p.bits + 1, p.sw.tree, w); const double ta = now() - t0;
    double ns = 0;
    t0 = now();
    for (unsigned i = 0; i < p.blocks; ++i) ns += series_tree_ns(F, cut[i], cut[i + 1], need_t | need_d | need_u, p.sw.tree, w);
    const double te = now() - t0;
    series_tree serial = p.sw.tree; serial.forks = 0;
    t0 = now(); (void)series_limited_bytes(F, cut.data(), p.blocks, p.bits + 1, serial, w); const double ta1 = now() - t0;
    printf("w%u %s: query %.2f ms = blocks %.2f + chain account %.2f (no forks %.2f) + estimates %.2f ms; %u blocks, frame %.1f MB (%llu)\n",
           w, name, tq * 1e3, tb * 1e3, ta * 1e3, ta1 * 1e3, te * 1e3, p.blocks, p.frame_bytes / 1e6, (unsigned long long)qb);
}
