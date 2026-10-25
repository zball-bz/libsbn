// probe: the middle product (2n-1) x n on a team: Bailey middle, Flat middle (whole primes per rank), and the Bailey
// product n x n of the same primes; fresh calls (query, prepare, execute), median of REPS; windows checked (c in {-1,0})
//   midmt N NP WIDTH REPS        CPUs from SBN_PERF_CPUS (pinrun_mt.py), else 3
#include "api/mul.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
using sbn4::core::limb;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) * 1e9 + double(t.tv_nsec); }
static std::vector<int> cpulist(const char *s) {
    std::vector<int> v;
    while (*s) { char *e; long a = strtol(s, &e, 10), b = a; if (*e == '-') b = strtol(e + 1, &e, 10); for (long c = a; c <= b; ++c) v.push_back(int(c)); s = *e == ',' ? e + 1 : e; }
    return v;
}
int main(int argc, char **argv) {
    const size_t n = strtoull(argv[1], nullptr, 10), an = 2 * n - 1, bn = n, len = n;
    const unsigned np = unsigned(atoi(argv[2])), width = unsigned(atoi(argv[3])), reps = unsigned(atoi(argv[4]));
    const char *env = getenv("SBN_PERF_CPUS");
    std::vector<int> cpus = cpulist(env && *env ? env : "3");
    cpus.resize(width);
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
    sbn4::team *t = nullptr;
    std::vector<uint8_t> store;
    if (width > 1) {
        sbn4::team_options o; o.cpus = cpus.data(); o.width = width;
        store.resize(sbn4::team_storage_bytes(o));
        if (!sbn4::team_prepare(&t, o, store.data(), store.size()).ok()) { std::fprintf(stderr, "team prepare failed\n"); return 1; }
    }
    const sbn4::team_view view{t, 0, width};
    std::vector<limb> a(an), b(bn), full(an + bn + 8);
    uint64_t x = 88172645463325252ull ^ n;
    for (auto &v : a) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : b) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    {
        sbn4::region reg; sbn4::region_options opt; opt.bytes = uint64_t(8) << 30;
        if (!reg.create(opt).ok()) return 2;
        if (sbn4::mul(reg.exec(), full.data(), a.data(), an, b.data(), bn).c != sbn4::code::ok) return 3;
    }
    const size_t huge = size_t(2) << 20, wspan = size_t(4) << 30;
    void *work = mmap(nullptr, wspan, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    uint8_t *wk = reinterpret_cast<uint8_t *>((uintptr_t(work) + huge - 1) & ~uintptr_t(huge - 1));
    madvise(wk, wspan - huge, MADV_HUGEPAGE);
    std::vector<uint8_t> tabmem(size_t(256) << 20);
    std::vector<limb> r(2 * n + 64);
    limb *out = r.data(); while (uintptr_t(out) & 63) ++out;
    auto check = [&](const char *what) {
        const limb *w = full.data() + (bn - 1);
        limb borrow = 0; bool zero = true, minus1 = true;
        for (size_t j = 0; j < len; ++j) { const limb tt = w[j] + borrow, c1 = tt < borrow, d = out[j] - tt; borrow = limb(out[j] < tt) | c1; zero &= d == 0; minus1 &= d == ~limb(0); }
        if (!zero && !minus1) std::printf("  %s: WRONG window\n", what);
    };
    auto timeit = [&](int kind) {   // 0 Bailey middle, 1 Flat middle, 2 Bailey product n x n
        std::vector<double> v;
        sbn4::plan::ntt48_plan p;
        for (unsigned k = 0; k < reps + 1; ++k) {
            const double t0 = now();
            const auto s = kind == 2 ? sbn4::plan::ntt48_query_candidate(bn, bn, false, np, false, p, width)
                                     : sbn4::plan::ntt48_query_middle(an, bn, np, p, width, kind == 0);
            if (!s.ok()) return -1.0;
            if (width > 1) sbn4::team_wake(view);
            sbn4::frame f(tabmem.data(), tabmem.size());
            const void *h = sbn4::plan::ntt48_prepare(p, f, view);
            sbn4::plan::ntt48_execute(p, h, out, kind == 2 ? b.data() : a.data(), b.data(), wk, view);
            const double t1 = now();
            if (k) v.push_back(t1 - t0);
            if (k == 0 && kind < 2) check(kind == 0 ? "bailey" : "flat");
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2] / 1e3;
    };
    const double tb = timeit(0), tf = timeit(1), tp = timeit(2);
    std::printf("n %8zu np %2u W%-2u: Bailey middle %9.1f us  Flat middle %9.1f us  Bailey product n x n %9.1f us | bm/fm %.3f bm/bp %.3f\n",
                n, np, width, tb, tf, tp, tf > 0 ? tb / tf : 0, tp > 0 ? tb / tp : 0);
    if (t) sbn4::team_destroy(t);
}
