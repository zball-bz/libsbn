// Phases of the wide (17..20-bit) codec: run-time width (-DRTB, BT = 0) or the width as a template.
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4;
using namespace sbn4::core;
using namespace sbn4::core::pq16;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * t.tv_sec + t.tv_nsec; }
static std::vector<uint8_t> tmem(64 << 20), smem(256 << 20);
static std::vector<uint64_t> A0(1 << 18), B0(1 << 18), R(1 << 19);
template <unsigned M, unsigned BW, bool S> static void run(const Shape &s, size_t an, size_t bn, const char *name) {
#ifdef RTB
    constexpr unsigned BT = 0;
#else
    constexpr unsigned BT = BW;
#endif
    frame tf(tmem.data(), tmem.size()); const CtTables &t = *prepare(tf, s)->ct;
    const unsigned n = s.branch, N = s.nfull; double *A, *D; pq16_spectra(smem.data(), N, false, &A, &D);
    uint64_t *tail = reinterpret_cast<uint64_t *>(smem.data() + 64 * size_t(N) + 65536);
    std::vector<double> v[4];
    for (int rep = 0; rep < 2000; ++rep) {
        double t0 = now();
        vx_forward<M, BT, S>(D, B0.data(), bn, t); vx_forward<M, BT, S>(A, A0.data(), an, t);
        double t1 = now();
        ct_pointwise<M>(A, D, t);
        for (unsigned b = 0; b < M; ++b) { double *p = A + 2 * size_t(b) * n; if constexpr (M != 1) pq16_odd_inv(p, n, t.core); else pq16_inv_r8_only(p, n, t.core); }
        double t2 = now();
        if (!vx_emit<M, BT, S>(R.data(), an + bn, A, t, tail, N, false)) std::abort();
        double t3 = now();
        if (rep >= 200) { v[0].push_back(t1 - t0); v[1].push_back(t2 - t1); v[2].push_back(t3 - t2); }
    }
    double m[3];
    for (int k = 0; k < 3; ++k) { std::sort(v[k].begin(), v[k].end()); m[k] = v[k][v[k].size() / 2]; }
    std::printf("%-16s fwd %8.1f mid %8.1f emit %8.1f ns\n", name, m[0], m[1], m[2]);
}
int main() {
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto *w : {&A0, &B0}) for (auto &y : *w) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; y = x; }
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &e = gen::pq16_envelope_worst[i];
        if (e.recipe != 1 || e.bits < 18 || e.bits > 19 || e.nfull > 3072) continue;
        const Shape s{e.nfull, e.branch, e.radix, false, Recipe(e.recipe), e.bits, e.balanced};
        char name[32]; std::snprintf(name, sizeof name, "ct-%u%s-M%u-%u", e.bits, e.balanced ? "b" : "u", e.radix, e.nfull);
#define CASE(BB, SS) if (e.bits == BB && e.balanced == SS) switch (e.radix) { case 1: run<1, BB, SS>(s, e.an, e.bn, name); break; case 3: run<3, BB, SS>(s, e.an, e.bn, name); break; case 5: run<5, BB, SS>(s, e.an, e.bn, name); break; case 7: run<7, BB, SS>(s, e.an, e.bn, name); break; }
        CASE(18, true) CASE(18, false) CASE(19, true) CASE(19, false)
    }
}
