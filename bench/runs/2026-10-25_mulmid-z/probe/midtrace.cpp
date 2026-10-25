// probe: phases of the Bailey middle product (2n-1) x n against the Bailey product n x n on a team (fresh calls:
// query, prepare, execute; 2 MiB pages), np primes, WIDTH ranks of SBN_PERF_CPUS. Link the np objects and ntt48.cpp
// built with -DSBN4_NTT48_TEAM_TRACE before libsbn4.a. Per call the median over REPS; per phase the max over ranks
// (work) or the mean (waits).
//   midtrace N NP WIDTH REPS
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>

extern "C" {
uint64_t sbn4_ntt48_trace[64][8];
int sbn4_ntt48_knob[24];
}
using sbn4::core::limb;

namespace {
std::vector<int> cpulist(const char *s) {
    std::vector<int> v;
    while (*s) { char *e; long a = strtol(s, &e, 10), b = a; if (*e == '-') b = strtol(e + 1, &e, 10); for (long c = a; c <= b; ++c) v.push_back(int(c)); s = *e == ',' ? e + 1 : e; }
    return v;
}
uint64_t now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec); }
double calibrate() { const uint64_t a = now_ns(), c0 = __rdtsc(); usleep(20000); return double(__rdtsc() - c0) / double(now_ns() - a); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
}  // namespace

int main(int argc, char **argv) {
    const size_t n = strtoull(argv[1], nullptr, 10), an = 2 * n - 1, bn = n;
    const unsigned np = unsigned(atoi(argv[2])), width = unsigned(atoi(argv[3])), reps = unsigned(atoi(argv[4]));
    const char *env = getenv("SBN_PERF_CPUS");
    std::vector<int> cpus = cpulist(env && *env ? env : "3");
    cpus.resize(width);
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    sbn4::team *t = nullptr;
    std::vector<uint8_t> store;
    sbn4::team_options o; o.cpus = cpus.data(); o.width = width;
    store.resize(sbn4::team_storage_bytes(o));
    if (!sbn4::team_prepare(&t, o, store.data(), store.size()).ok()) { std::fprintf(stderr, "team prepare failed\n"); return 1; }
    const sbn4::team_view view{t, 0, width};
    std::vector<limb> a(an), b(bn), r(2 * n + 64);
    uint64_t x = 0x9e3779b97f4a7c15ull ^ n;
    for (auto &v : a) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : b) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    limb *out = r.data(); while (uintptr_t(out) & 63) ++out;
    const double ghz = calibrate(), ms = 1e-6 / ghz;
    const size_t huge = size_t(2) << 20, wspan = size_t(4) << 30;
    void *wm = mmap(nullptr, wspan, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    uint8_t *work = reinterpret_cast<uint8_t *>((uintptr_t(wm) + huge - 1) & ~uintptr_t(huge - 1));
    madvise(work, wspan - huge, MADV_HUGEPAGE);
    std::vector<uint8_t> tabmem(size_t(256) << 20);
    for (int middle = 1; middle >= 0; --middle) {
        sbn4::plan::ntt48_plan p;
        const auto st = middle ? sbn4::plan::ntt48_query_middle(an, bn, np, p, width, true)
                               : sbn4::plan::ntt48_query_candidate(bn, bn, false, np, false, p, width);
        if (!st.ok()) { std::printf("%s: no plan\n", middle ? "middle" : "product"); continue; }
        std::vector<double> wall, pre, run, join, rows, rwait, tile, twait, f, fmean, fwait, em, emean, sstrip, slong, rsum;
        for (unsigned k = 0; k < reps + 1; ++k) {
            std::memset(sbn4_ntt48_trace, 0, sizeof sbn4_ntt48_trace);
            const uint64_t t0 = now_ns();
            sbn4::plan::ntt48_plan q;
            if (middle) sbn4::plan::ntt48_query_middle(an, bn, np, q, width, true);
            else sbn4::plan::ntt48_query_candidate(bn, bn, false, np, false, q, width);
            sbn4::team_wake(view);
            sbn4::frame fr(tabmem.data(), tabmem.size());
            const void *h = sbn4::plan::ntt48_prepare(q, fr, view);
            sbn4::plan::ntt48_execute(q, h, out, middle ? a.data() : b.data(), b.data(), work, view);
            const uint64_t t1 = now_ns();
            if (!k) continue;
            wall.push_back(double(t1 - t0) * 1e-3);
            const auto &c = sbn4_ntt48_trace[63];
            pre.push_back(double(c[1] - c[0]) * ms * 1e3);
            run.push_back(double(c[2] - c[1]) * ms * 1e3);
            join.push_back(double(c[3] - c[2]) * ms * 1e3);
            double r_ = 0, rw = 0, tt = 0, tw = 0, fm = 0, fa = 0, fw = 0, e_ = 0, ea = 0, st = 0, sl = 0, rs = 0;
            for (unsigned w = 0; w < width; ++w) {
                const auto &s = sbn4_ntt48_trace[w];
                r_ = std::max(r_, double(s[1] - s[0]) * ms * 1e3);
                rs += double(s[1] - s[0]) * ms * 1e3;
                rw += double(s[2] - s[1]) * ms * 1e3 / width;
                tt += double(s[3]) * ms * 1e3 / width;
                tw += double(s[4] - s[2] - s[3]) * ms * 1e3 / width;
                fm = std::max(fm, double(s[5] - s[4]) * ms * 1e3);
                fa += double(s[5] - s[4]) * ms * 1e3 / width;
                if (middle && q.fused) st += double(s[6]) * ms * 1e3, sl += double(s[7]) * ms * 1e3;   // summed over ranks
                if (middle && !q.fused && s[7]) {
                    fw += double(s[6] - s[5]) * ms * 1e3 / width;
                    e_ = std::max(e_, double(s[7] - s[6]) * ms * 1e3);
                    ea += double(s[7] - s[6]) * ms * 1e3 / width;
                }
            }
            rows.push_back(r_); rwait.push_back(rw); tile.push_back(tt); twait.push_back(tw); f.push_back(fm); fmean.push_back(fa);
            fwait.push_back(fw); em.push_back(e_); emean.push_back(ea); sstrip.push_back(st); slong.push_back(sl); rsum.push_back(rs);
        }
        std::printf("%-8s n %8zu np %2u W%-2u T %u fused %u: wall %8.1f us | setup %6.1f team %8.1f join %6.1f | rows %7.1f wait %6.1f | tile %7.1f wait %6.1f | %s %7.1f (mean %7.1f)",
                    middle ? "middle" : "product", n, np, width, unsigned(p.trunk_bits), unsigned(p.fused), median(wall), median(pre), median(run),
                    median(join), median(rows), median(rwait), median(tile), median(twait), p.fused ? "fused" : "irow", median(f), median(fmean));
        if (middle && !p.fused) std::printf(" wait %6.1f | emit %7.1f (mean %7.1f)", median(fwait), median(em), median(emean));
        std::printf(" | rows summed over ranks %8.1f", median(rsum));
        if (middle && p.fused) std::printf(" | rows work over ranks: short strips %8.1f long rows %8.1f", median(sstrip), median(slong));
        std::printf("\n");
    }
    sbn4::team_destroy(t);
}
