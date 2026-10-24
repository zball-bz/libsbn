// SPDX-License-Identifier: LGPL-3.0-or-later
// Phase probe of NTT48 Bailey and Flat products on a team (2026-10-24; Flat team phases added for the W8 band). Link np4..np10 and ntt48.cpp built with
// -DSBN4_NTT48_TEAM_TRACE before libsbn4.a (build.sh). Fresh calls as the service runs them: query, prepare the
// tables, execute; the workspace on 2 MiB pages (MADV_HUGEPAGE). Prints per call the median over REPS of the wall
// time and of each phase (the caller's stamps, and per rank: rows, rows wait, tile work, tile wait, fused).
//
//   ntt48mt N NP WIDTH REPS [sqr] [flat]      CPUs from SBN_PERF_CPUS (ab.py pinned --cpus ... --driver-cpus-env),
//                                             else 3; WIDTH ranks of them (1: the serial path), flat: the Flat
//                                             candidate on the caller instead of Bailey.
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
int sbn4_ntt48_knob[24];   // from NK0..NK23 (instance.hpp: 0 tile grain, 1 fused items per rank, 2 skew us + 1)
}
using sbn4::core::limb;

namespace {

std::vector<int> cpulist(const char *s) {
    std::vector<int> out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        std::string part = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = part.find('-');
        int lo = atoi(part.c_str()), hi = d == std::string::npos ? lo : atoi(part.c_str() + d + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

uint64_t now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

double calibrate() {
    const uint64_t a = now_ns(), c0 = __rdtsc();
    usleep(20000);
    return double(__rdtsc() - c0) / double(now_ns() - a);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: ntt48mt N NP WIDTH REPS [sqr] [flat]\n");
        return 2;
    }
    const size_t n = strtoull(argv[1], nullptr, 10);
    const unsigned np = unsigned(atoi(argv[2])), width = unsigned(atoi(argv[3])), reps = unsigned(atoi(argv[4]));
    bool square = false, flat = false;
    for (int i = 5; i < argc; ++i) {
        if (!strcmp(argv[i], "sqr")) square = true;
        if (!strcmp(argv[i], "flat")) flat = true;
    }
    for (int k = 0; k < 24; ++k) {
        char name[8];
        snprintf(name, sizeof name, "NK%d", k);
        if (const char *v = getenv(name)) sbn4_ntt48_knob[k] = atoi(v);
    }
    const char *env = getenv("SBN_PERF_CPUS");
    std::vector<int> cpus = cpulist(env && *env ? env : "3");
    if (cpus.size() < width) {
        std::fprintf(stderr, "width %u > %zu CPUs\n", width, cpus.size());
        return 2;
    }
    cpus.resize(width);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    sbn4::team *t = nullptr;
    std::vector<uint8_t> store;
    if (width > 1) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = width;
        store.resize(sbn4::team_storage_bytes(o));
        if (!sbn4::team_prepare(&t, o, store.data(), store.size()).ok()) {
            std::fprintf(stderr, "team prepare failed\n");
            return 1;
        }
    }
    sbn4::plan::ntt48_plan p;
    if (!sbn4::plan::ntt48_query_candidate(n, n, square, np, flat, p, width).ok()) {
        std::printf("n %zu np %u: no candidate\n", n, np);
        return 0;
    }
    const size_t huge = size_t(2) << 20, span = (p.work_bytes + huge - 1) / huge * huge;
    void *work = std::aligned_alloc(huge, span);
    madvise(work, span, MADV_HUGEPAGE);
    std::memset(work, 0, p.work_bytes);
    void *tables = std::aligned_alloc(64, (p.table_bytes + 63) / 64 * 64);
    std::vector<limb> a(n), b(n), r(2 * n + 8);
    uint64_t x = 0x9e3779b97f4a7c15ull ^ n;
    for (size_t i = 0; i < n; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
    limb *out = r.data();
    while (uintptr_t(out) & 63) ++out;
    const double ghz = calibrate();
    const sbn4::team_view view{t, 0, width};
    std::vector<double> wall, pre, rows, rwait, tile, twait, fused, join, imb, fprime, fpmean, fwait, femit, femean;
    for (unsigned k = 0; k < reps + 1; ++k) {
        std::memset(sbn4_ntt48_trace, 0, sizeof sbn4_ntt48_trace);
        const uint64_t t0 = now_ns();
        sbn4::plan::ntt48_plan q;
        sbn4::plan::ntt48_query_candidate(n, n, square, np, flat, q, width);
        if (width > 1) sbn4::team_wake(view);
        sbn4::frame f(tables, p.table_bytes);
        const void *h = sbn4::plan::ntt48_prepare(q, f, view);
        sbn4::plan::ntt48_execute(q, h, out, a.data(), square ? nullptr : b.data(), work, view);
        const uint64_t t1 = now_ns();
        if (!k) continue;   // the first call faults the pages in
        wall.push_back(double(t1 - t0) * 1e-6);
        if (width > 1 && flat) {   // per rank: whole primes, barrier, emit chunks; the caller's emit_join
            const auto &c = sbn4_ntt48_trace[63];
            const double ms = 1e-6 / ghz;
            pre.push_back(double(c[1] - c[0]) * ms);
            join.push_back(double(c[3] - c[2]) * ms);
            double pm = 0, pa = 0, wa = 0, em = 0, ea = 0;
            for (unsigned w = 0; w < width; ++w) {
                const auto &s = sbn4_ntt48_trace[w];
                pm = std::max(pm, double(s[1] - s[0]) * ms);
                pa += double(s[1] - s[0]) * ms / width;
                wa += double(s[2] - s[1]) * ms / width;
                em = std::max(em, double(s[5] - s[4]) * ms);
                ea += double(s[5] - s[4]) * ms / width;
            }
            fprime.push_back(pm);
            fpmean.push_back(pa);
            fwait.push_back(wa);
            femit.push_back(em);
            femean.push_back(ea);
        }
        if (width > 1 && !flat) {
            const auto &c = sbn4_ntt48_trace[63];
            const double ms = 1e-6 / ghz;
            pre.push_back(double(c[1] - c[0]) * ms);
            join.push_back(double(c[3] - c[2]) * ms);
            double r_ = 0, rw = 0, tw = 0, tt = 0, fu = 0, fmax = 0;
            for (unsigned w = 0; w < width; ++w) {
                const auto &s = sbn4_ntt48_trace[w];
                r_ = std::max(r_, double(s[1] - s[0]) * ms);
                rw += double(s[2] - s[1]) * ms / width;
                tt += double(s[3]) * ms / width;
                tw += double(s[4] - s[2] - s[3]) * ms / width;
                fu += double(s[5] - s[4]) * ms / width;
                fmax = std::max(fmax, double(s[5] - s[4]) * ms);
            }
            rows.push_back(r_);
            rwait.push_back(rw);
            tile.push_back(tt);
            twait.push_back(tw);
            fused.push_back(fmax);
            imb.push_back(fu);
        }
    }
    if (getenv("PROBE_HASH")) {   // FNV-1a of the product (fused against unfused runs, NK16)
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < 2 * n; ++i) { h ^= out[i]; h *= 1099511628211ull; }
        std::printf("hash %016llx ", (unsigned long long)h);
    }
    if (getenv("PROBE_CHECK")) {   // the same product serially (width 1, the same layout and primes): bit-identical
        sbn4::plan::ntt48_plan s1;
        sbn4::plan::ntt48_query_candidate(n, n, square, np, flat, s1, 1);
        const size_t span1 = (s1.work_bytes + huge - 1) / huge * huge;
        void *work1 = std::aligned_alloc(huge, span1);
        std::memset(work1, 0, s1.work_bytes);
        void *tables1 = std::aligned_alloc(64, (s1.table_bytes + 63) / 64 * 64);
        std::vector<limb> r1(2 * n + 8);
        limb *out1 = r1.data();
        while (uintptr_t(out1) & 63) ++out1;
        sbn4::frame f1(tables1, s1.table_bytes);
        const void *h1 = sbn4::plan::ntt48_prepare(s1, f1);
        sbn4::plan::ntt48_execute(s1, h1, out1, a.data(), square ? nullptr : b.data(), work1);
        const bool same = !std::memcmp(out, out1, 2 * n * sizeof(limb));
        std::printf("check: %s ", same ? "identical" : "DIFFERENT");
        std::free(work1);
        std::free(tables1);
    }
    std::printf("n %zu %s np %u w %u T %u C %u M2 %u k %d,%d,%d: %.3f ms", n, square ? "sqr" : "mul", p.np, p.width,
                p.trunk_bits, 1u << p.column_log, 1u << p.row_log, sbn4_ntt48_knob[0], sbn4_ntt48_knob[1],
                sbn4_ntt48_knob[2], median(wall));
    if (width > 1 && flat)
        std::printf(" | pre %.3f primes max %.3f mean %.3f (wait %.3f) emit max %.3f mean %.3f join %.3f", median(pre),
                    median(fprime), median(fpmean), median(fwait), median(femit), median(femean), median(join));
    if (width > 1 && !flat)
        std::printf(" | pre %.3f rows %.3f (wait %.3f) tile %.3f (wait %.3f) fused max %.3f mean %.3f join %.3f",
                    median(pre), median(rows), median(rwait), median(tile), median(twait), median(fused), median(imb),
                    median(join));
    std::printf("\n");
    if (t) sbn4::team_destroy(t);
    std::free(work);
    std::free(tables);
    return 0;
}
