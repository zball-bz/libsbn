// SPDX-License-Identifier: LGPL-3.0-or-later
// Phase times of the wide-codec (vx) product for the balanced 16-bit CT shapes, steady state, in-process:
// forward B, forward A, pointwise + inverse leaves, remaining inverse, emit; plus the branch transforms
// alone (re-run on A afterwards) to split the forward into input stage and transform. Includes the unit.
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>
#include <sys/mman.h>
using namespace sbn4;
using namespace sbn4::core;
using namespace sbn4::core::pq16;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * t.tv_sec + t.tv_nsec; }
static uint8_t *huge(size_t bytes) {   // 2 MB aligned, THP advised when HUGE is set (the region does the same)
    void *p = mmap(nullptr, bytes + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *q = reinterpret_cast<uint8_t *>((uintptr_t(p) + (2u << 20) - 1) & ~uintptr_t((2u << 20) - 1));
    if (getenv("HUGE")) madvise(q, bytes, MADV_HUGEPAGE);
    memset(q, 0, bytes);
    return q;
}
struct mem { uint8_t *p; size_t n; uint8_t *data() { return p; } size_t size() { return n; } };
static mem tmem{huge(64 << 20), 64 << 20}, smem{huge(256 << 20), 256 << 20};
static std::vector<uint64_t> A0(1 << 18), B0(1 << 18), R(1 << 19);
template <unsigned M> static void run(const Shape &s, size_t an, size_t bn, const char *name) {
    frame tf(tmem.data(), tmem.size());
    const Tables *tb = prepare(tf, s);
    const CtTables &t = *tb->ct;
    const unsigned n = s.branch, N = s.nfull;
    double *A, *D;
    pq16_spectra(smem.data(), N, false, &A, &D);
    uint64_t *tail = reinterpret_cast<uint64_t *>(smem.data() + 64 * size_t(N) + 65536);
    std::vector<double> v[6];
    for (int rep = 0; rep < 25; ++rep) {
        double t0 = now();
        vx_forward<M, 16, true>(D, B0.data(), bn, t);
        double t1 = now();
        vx_forward<M, 16, true>(A, A0.data(), an, t);
        double t2 = now();
        ct_pointwise<M>(A, D, t);
        double t3 = now();
        for (unsigned b = 0; b < M; ++b) { double *p = A + 2 * size_t(b) * n; if constexpr (M != 1) pq16_odd_inv(p, n, t.core); else pq16_inv_r8_only(p, n, t.core); }
        double t4 = now();
        const bool ok = vx_emit<M, 16, true, false>(R.data(), an + bn, A, t, tail, N);
        double t5 = now();
        for (unsigned b = 0; b < M; ++b) { double *p = A + 2 * size_t(b) * n; if constexpr (M != 1) pq16_odd_fwd(p, n, t.core); else pq16_fwd_core(p, n, t.core); }
        double t6 = now();
        if (!ok) { std::printf("emit failed\n"); return; }
        if (rep >= 5) { v[0].push_back(t1 - t0); v[1].push_back(t2 - t1); v[2].push_back(t3 - t2); v[3].push_back(t4 - t3); v[4].push_back(t5 - t4); v[5].push_back(t6 - t5); }
    }
    double m[6];
    for (int k = 0; k < 6; ++k) { std::sort(v[k].begin(), v[k].end()); m[k] = v[k][v[k].size() / 2]; }
    const double tot = m[0] + m[1] + m[2] + m[3] + m[4], nl = double(N) * __builtin_log2(double(N)) / 1000.0;
    // per-point cost in ps per N log2 N, so sizes compare directly
    std::printf("%-18s total %8.1f us | fwdB %7.1f fwdA %7.1f (xfm %7.1f) pw %7.1f inv %7.1f emit %7.1f | ps/NlogN fwdA %5.1f xfm %5.1f pw %5.1f inv %5.1f emit %5.1f\n",
                name, tot / 1e3, m[0] / 1e3, m[1] / 1e3, m[5] / 1e3, m[2] / 1e3, m[3] / 1e3, m[4] / 1e3,
                m[1] / nl, m[5] / nl, m[2] / nl, m[3] / nl, m[4] / nl);
}
int main(int argc, char **argv) {
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto *w : {&A0, &B0}) for (auto &y : *w) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; y = x; }
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &e = gen::pq16_envelope_worst[i];
        if (e.recipe != 1 || e.bits != 16 || !e.balanced || e.nfull < 4096) continue;
        if (argc > 1 && e.radix != unsigned(atoi(argv[1]))) continue;
        const Shape s{e.nfull, e.branch, e.radix, false, Recipe(e.recipe), e.bits, e.balanced};
        char name[32]; std::snprintf(name, sizeof name, "ct-16b-M%u-%u", e.radix, e.nfull);
        switch (e.radix) { case 1: run<1>(s, e.an, e.bn, name); break; case 3: run<3>(s, e.an, e.bn, name); break;
                           case 5: run<5>(s, e.an, e.bn, name); break; case 7: run<7>(s, e.an, e.bn, name); break; }
    }
}
