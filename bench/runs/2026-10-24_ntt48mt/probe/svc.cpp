// SPDX-License-Identifier: LGPL-3.0-or-later
// Service vs forced candidate on one team (2026-10-24): plan::mul with the team in a region's exec, against
// ntt48_query_candidate + team_wake + prepare + execute on a huge-page buffer (the bench's candidate path), alternating.
//   svc N WIDTH REPS [sqr]   (CPUs from SBN_PERF_CPUS); SVC_ONLY=1: the service alone
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <vector>
static uint64_t now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec; }
int main(int argc, char **argv) {
    const size_t n = strtoull(argv[1], nullptr, 10);
    const unsigned width = unsigned(atoi(argv[2])), reps = unsigned(atoi(argv[3]));
    const bool sqr = argc > 4 && !strcmp(argv[4], "sqr"), only = getenv("SVC_ONLY") != nullptr;
    std::vector<int> cpus;
    std::string s = getenv("SBN_PERF_CPUS");
    for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); cpus.push_back(atoi(s.c_str() + i)); if (j == std::string::npos) break; i = j + 1; }
    cpus.resize(width);
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    sbn4::team_options o; o.cpus = cpus.data(); o.width = width;
    std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
    sbn4::team *t = nullptr;
    if (!sbn4::team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    sbn4::region reg;
    sbn4::region_options ro; ro.bytes = uint64_t(4) << 30;
    if (!reg.create(ro).ok()) return 1;
    std::vector<uint64_t> a(n), b(n);
    uint64_t x = 88172645463325252ull;
    for (size_t i = 0; i < n; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = x; x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
    uint64_t *r = static_cast<uint64_t *>(std::aligned_alloc(128, (2 * n * 8 + 127) / 128 * 128));
    sbn4::plan::ntt48_plan p;
    sbn4::plan::ntt48_limits l; l.threads = width;
    sbn4::plan::ntt48_query(n, n, false, l, p);
    const size_t huge = size_t(2) << 20, span = (p.work_bytes + huge - 1) / huge * huge;
    void *work = std::aligned_alloc(huge, span); madvise(work, span, MADV_HUGEPAGE); memset(work, 0, p.work_bytes);
    void *tables = std::aligned_alloc(64, (p.table_bytes + 63) / 64 * 64);
    const sbn4::team_view v{t, 0, width};
    std::vector<double> svc, cand;
    for (unsigned k = 0; k < reps + 2; ++k) {
        uint64_t t0 = now_ns();
        sbn4::plan::mul(sbn4::exec{reg.stack(), v}, r, a.data(), n, sqr ? a.data() : b.data(), n);
        uint64_t t1 = now_ns();
        if (only) { if (k >= 2) { svc.push_back((t1 - t0) * 1e-3); cand.push_back(1); } continue; }
        sbn4::plan::ntt48_plan q;
        sbn4::plan::ntt48_query_candidate(n, n, false, p.np, false, q, p.width);
        sbn4::team_wake(v);
        sbn4::frame f(tables, p.table_bytes);
        const void *h = sbn4::plan::ntt48_prepare(q, f);
        sbn4::plan::ntt48_execute(q, h, r, a.data(), b.data(), work, v);
        uint64_t t2 = now_ns();
        if (k >= 2) { svc.push_back((t1 - t0) * 1e-3); cand.push_back((t2 - t1) * 1e-3); }
    }
    std::sort(svc.begin(), svc.end()); std::sort(cand.begin(), cand.end());
    if (only) std::printf("n %zu %s width %u: service %.1f us\n", n, sqr ? "sqr" : "mul", width, svc[svc.size() / 2]);
    else std::printf("n %zu np %u width %u: service %.1f us, candidate %.1f us (%.3f)\n", n, p.np, p.width, svc[svc.size() / 2],
                     cand[cand.size() / 2], svc[svc.size() / 2] / cand[cand.size() / 2]);
    sbn4::team_destroy(t);
}
