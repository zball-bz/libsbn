// the middle product's route and time against the n x n product at the fp ladders' shapes ((2n + 3) x n) on W ranks
// args: W n...
#include "api/mul.hpp"
#include "plan/mulmid.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
    const size_t room = size_t(20) << 30;
    uint8_t *mem = huge(room);
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10), an = 2 * n + 3;
        std::vector<core::limb> a(an + 2), b(n), r(an + 8), p(2 * n);
        uint64_t s = 99 + n;
        for (auto *v : {&a, &b}) for (auto &x : *v) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; x = s; }
        frame f(mem, room);
        const exec e{f, tv};
        mul_limits lim; lim.threads = w;
        mulmid_plan mp{};
        if (!mulmid_query(an, n, lim, mp).ok()) return 3;
        const mulmid_info inf = mulmid_describe(mp);
        double tm_ = 1e9, tp = 1e9;
        for (int k = 0; k < 2; ++k) {
            double t0 = now();
            if (!mulmid_fresh(e, r.data(), a.data(), an, b.data(), n).ok()) return 4;
            tm_ = std::min(tm_, now() - t0);
            t0 = now();
            if (!sbn4::mul(e, p.data(), a.data(), n, b.data(), n).ok()) return 5;
            tp = std::min(tp, now() - t0);
        }
        for (unsigned np = 8; np <= 10; ++np) {
            mulmid_plan fq{};
            if (!mulmid_query_method(an, n, mulmid_method{mulmid_tier::ntt48_middle_bailey, {}, np}, lim, fq).ok()) { printf("  np%u: unsupported\n", np); continue; }
            double tb = 1e9;
            for (int k = 0; k < 2; ++k) { frame g(mem, room); const exec e2{g, tv}; const double t0 = now(); mulmid_execute(fq, e2, r.data(), a.data(), b.data()); tb = std::min(tb, now() - t0); }
            printf("  forced Bailey middle np%u: %8.2f ms\n", np, 1e3 * tb);
        }
        printf("w%u n %9zu: mulmid (%zu x %zu) %s np %u width %u: %8.2f ms, mul n x n %8.2f ms (%s np %u width %u) = %.2f\n", w, n, an, n,
               mulmid_algorithm_name(inf.algorithm), inf.product.np, inf.product.width, 1e3 * tm_, 1e3 * tp,
               mul_algorithm_name(mul_describe([&] { mul_plan q{}; (void)mul_query(n, n, false, lim, q); return q; }()).algorithm),
               mul_describe([&] { mul_plan q{}; (void)mul_query(n, n, false, lim, q); return q; }()).np,
               mul_describe([&] { mul_plan q{}; (void)mul_query(n, n, false, lim, q); return q; }()).width, tm_ / tp);
    }
    if (tm) team_destroy(tm);
}
