// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 phase times for one product (n x n at the shape's capacity), steady state, in-process:
// table preparation, forward B, forward A, pointwise, inverse, emit. Includes the production unit.
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <string>
#include <vector>
using namespace sbn4;
using namespace sbn4::core::pq16;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * t.tv_sec + t.tv_nsec; }
static std::vector<uint8_t> tmem(64 << 20), smem(256 << 20);
struct res { double v[6]; };
template <class F> res measure(F &&one) {
    std::vector<res> all;
    for (int rep = 0; rep < 25; ++rep) { res r; one(r); if (rep >= 5) all.push_back(r); }
    res m;
    for (int k = 0; k < 6; ++k) { std::vector<double> x; for (auto &r : all) x.push_back(r.v[k]); std::sort(x.begin(), x.end()); m.v[k] = x[x.size() / 2]; }
    return m;
}
static void print(const char *name, size_t n, const res &m) {
    double tot = 0; for (int k = 0; k < 6; ++k) tot += m.v[k];
    std::printf("%-22s n %6zu | prep %7.1f | fwdB %7.1f | fwdA %7.1f | pw %7.1f | inv %7.1f | emit %7.1f | sum %8.1f us | prep %4.1f%% fwd %4.1f%% pw %4.1f%% inv %4.1f%% emit %4.1f%%\n",
                name, n, m.v[0] / 1e3, m.v[1] / 1e3, m.v[2] / 1e3, m.v[3] / 1e3, m.v[4] / 1e3, m.v[5] / 1e3, tot / 1e3,
                100 * m.v[0] / tot, 100 * (m.v[1] + m.v[2]) / tot, 100 * m.v[3] / tot, 100 * m.v[4] / tot, 100 * m.v[5] / tot);
}
static std::vector<uint64_t> A(1 << 18), Bv(1 << 18), R(1 << 19);
static void fill() { uint64_t x = 0x9e3779b97f4a7c15ull; for (auto *v : {&A, &Bv}) for (auto &w : *v) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; w = x; } }
static const Tables *prep(Shape s, double &dt) {
    frame f(tmem.data(), tmem.size());
    const double t0 = now();
    const Tables *t = prepare(f, s);
    dt = now() - t0;
    return t;
}
static double *spectra(Shape s, double *&b) {
    frame f(smem.data(), smem.size());
    double *a = reinterpret_cast<double *>((uintptr_t(f.take(64 * size_t(s.nfull) + 4096)) + 127) & ~uintptr_t(127));
    b = a + 2 * size_t(s.nfull) + 32;
    return a;
}
template <unsigned M> void classic(Shape s, size_t n) {
    auto m = measure([&](res &r) {
        const Tables *t = prep(s, r.v[0]);
        double *b, *a = spectra(s, b);
        const unsigned br = s.branch;
        pq16_plan *pl = const_cast<pq16_plan *>(&t->plan);
        double t0 = now();
        if constexpr (M == 1) { pq16_input_stage_w(b, Bv.data(), int64_t(n), br, pl, 0, nullptr, 1); pq16_fwd_core_w(b, br, pl, nullptr, 1); }
        else pq16_pfa_fwd_w(b, Bv.data(), int64_t(n), br, M, pl, 0, nullptr, 1);
        double t1 = now();
        if constexpr (M == 1) { pq16_input_stage_w(a, A.data(), int64_t(n), br, pl, 0, nullptr, 1); pq16_fwd_core_w(a, br, pl, nullptr, 1); }
        else pq16_pfa_fwd_w(a, A.data(), int64_t(n), br, M, pl, 0, nullptr, 1);
        double t2 = now();
        double t3, t4;
        if constexpr (M == 1) {
            pq16_pointwise_ileaves(a, b, br, 1.0 / br, pq16_shape_of(br).leaf, pl); t3 = now();
            pq16_inv_r8_only(a, br, pl); t4 = now();
            pq16_inv_final_emit<true>(R.data(), int64_t(2 * n), a, br, pl, 0);
        } else {
            const double sc = 1.0 / s.nfull;
            const double *wrt = M == 3 ? PQ16_W3_RE : M == 5 ? PQ16_W5_RE : PQ16_W7_RE, *wit = M == 3 ? PQ16_W3_IM : M == 5 ? PQ16_W5_IM : PQ16_W7_IM;
            const uint32_t leaf = pq16_odd_leaf(br);
            pq16_pointwise_ileaves(a, b, br, sc, leaf, pl);
            for (uint32_t k = 1; k <= M / 2; ++k)
                pq16_pointwise_cross_ileaves(a + 2 * size_t(br) * k, a + 2 * size_t(br) * (M - k), b + 2 * size_t(br) * k, b + 2 * size_t(br) * (M - k), br, sc, wrt[k], wit[k], leaf, pl);
            t3 = now();
            for (uint32_t k = 0; k < M; ++k) pq16_odd_inv(a + 2 * size_t(br) * k, br, pl);
            t4 = now();
            pq16_pfa_emit<true>(R.data(), int64_t(2 * n), a, br, M, pl, 0);
        }
        double t5 = now();
        r.v[1] = t1 - t0; r.v[2] = t2 - t1; r.v[3] = t3 - t2; r.v[4] = t4 - t3; r.v[5] = t5 - t4;
    });
    char nm[64]; std::snprintf(nm, sizeof nm, "pfa-16u-M%u-%u", M, s.nfull); print(nm, n, m);
}
template <unsigned M> void ct16(Shape s, size_t n) {
    auto m = measure([&](res &r) {
        const Tables *t = prep(s, r.v[0]);
        double *b, *a = spectra(s, b);
        double t0 = now(); ct_forward<M>(b, Bv.data(), n, *t->ct); double t1 = now(); ct_forward<M>(a, A.data(), n, *t->ct); double t2 = now();
        ct_pointwise<M>(a, b, *t->ct); double t3 = now();
        for (unsigned k = 0; k < M; ++k) pq16_odd_inv(a + 2 * size_t(s.branch) * k, s.branch, t->ct->core); double t4 = now();
        ct_emit<M>(R.data(), 2 * n, a, *t->ct); double t5 = now();
        r.v[1] = t1 - t0; r.v[2] = t2 - t1; r.v[3] = t3 - t2; r.v[4] = t4 - t3; r.v[5] = t5 - t4;
    });
    char nm[64]; std::snprintf(nm, sizeof nm, "ct-16u-M%u-%u", M, s.nfull); print(nm, n, m);
}
template <unsigned M> void rac16(Shape s, size_t n) {
    auto m = measure([&](res &r) {
        const Tables *t = prep(s, r.v[0]);
        double *b, *a = spectra(s, b);
        double t0 = now(); rac_forward<M>(b, Bv.data(), n, *t->rac); double t1 = now(); rac_forward<M>(a, A.data(), n, *t->rac); double t2 = now();
        rac_pointwise<M>(a, b, *t->rac); double t3 = now();
        for (unsigned k = 0; k < M; ++k) pq16_odd_inv(a + 2 * size_t(s.branch) * k, s.branch, t->rac->core); double t4 = now();
        rac_emit<M>(R.data(), 2 * n, a, *t->rac); double t5 = now();
        r.v[1] = t1 - t0; r.v[2] = t2 - t1; r.v[3] = t3 - t2; r.v[4] = t4 - t3; r.v[5] = t5 - t4;
    });
    char nm[64]; std::snprintf(nm, sizeof nm, "rac-16u-M%u-%u", M, s.nfull); print(nm, n, m);
}
template <unsigned M, unsigned Bits, bool S> void vx(Shape s, size_t n) {
    static std::vector<uint64_t> tail(1 << 16);
    auto m = measure([&](res &r) {
        const Tables *t = prep(s, r.v[0]);
        double *b, *a = spectra(s, b);
        const CtTables &ct = *t->ct;
        double t0 = now(); vx_forward<M, Bits, S>(b, Bv.data(), n, ct); double t1 = now(); vx_forward<M, Bits, S>(a, A.data(), n, ct); double t2 = now();
        ct_pointwise<M>(a, b, ct); double t3 = now();
        for (unsigned k = 0; k < M; ++k) { double *p = a + 2 * size_t(s.branch) * k; if constexpr (M != 1) pq16_odd_inv(p, s.branch, ct.core); else pq16_inv_r8_only(p, s.branch, ct.core); }
        double t4 = now();
        vx_emit<M, Bits, S>(R.data(), 2 * n, a, ct, S ? tail.data() : nullptr, s.nfull, 0); double t5 = now();
        r.v[1] = t1 - t0; r.v[2] = t2 - t1; r.v[3] = t3 - t2; r.v[4] = t4 - t3; r.v[5] = t5 - t4;
    });
    char nm[64]; std::snprintf(nm, sizeof nm, "ct-%u%c-M%u-%u", Bits, S ? 'b' : 'u', M, s.nfull); print(nm, n, m);
}
template <unsigned M, unsigned Bits, bool S> void vxrac(Shape s, size_t n) {
    static std::vector<uint64_t> tail(1 << 16);
    auto m = measure([&](res &r) {
        const Tables *t = prep(s, r.v[0]);
        double *b, *a = spectra(s, b);
        const RacTables &rt = *t->rac;
        double t0 = now(); vx_rac_forward<M, Bits, S>(b, Bv.data(), n, rt); double t1 = now(); vx_rac_forward<M, Bits, S>(a, A.data(), n, rt); double t2 = now();
        rac_pointwise<M>(a, b, rt); double t3 = now();
        for (unsigned k = 0; k < M; ++k) pq16_odd_inv(a + 2 * size_t(s.branch) * k, s.branch, rt.core); double t4 = now();
        vx_rac_emit<M, Bits, S>(R.data(), 2 * n, a, rt, S ? tail.data() : nullptr); double t5 = now();
        r.v[1] = t1 - t0; r.v[2] = t2 - t1; r.v[3] = t3 - t2; r.v[4] = t4 - t3; r.v[5] = t5 - t4;
    });
    char nm[64]; std::snprintf(nm, sizeof nm, "rac-%u%c-M%u-%u", Bits, S ? 'b' : 'u', M, s.nfull); print(nm, n, m);
}
static Shape sh(unsigned N, unsigned M, Recipe r, unsigned bits, bool bal) { return Shape{N, N / M, M, false, r, bits, bal}; }
int main() {
    fill();
    // 16-bit unsigned: CT vs RAC vs classic PFA at the same N (n = N/M; CT's full cross table for n <= 4096)
    ct16<3>(sh(1536, 3, Recipe::CooleyTukeyPQ, 16, false), 384);  rac16<3>(sh(1536, 3, Recipe::RightAngle, 16, false), 384);  classic<3>(sh(1536, 3, Recipe::PfaPQ, 16, false), 384);
    ct16<5>(sh(2560, 5, Recipe::CooleyTukeyPQ, 16, false), 640);  rac16<5>(sh(2560, 5, Recipe::RightAngle, 16, false), 640);  classic<5>(sh(2560, 5, Recipe::PfaPQ, 16, false), 640);
    ct16<7>(sh(3584, 7, Recipe::CooleyTukeyPQ, 16, false), 896);  rac16<7>(sh(3584, 7, Recipe::RightAngle, 16, false), 896);  classic<7>(sh(3584, 7, Recipe::PfaPQ, 16, false), 896);
    ct16<3>(sh(6144, 3, Recipe::CooleyTukeyPQ, 16, false), 1536); rac16<3>(sh(6144, 3, Recipe::RightAngle, 16, false), 1536); classic<3>(sh(6144, 3, Recipe::PfaPQ, 16, false), 1536);
    ct16<5>(sh(10240, 5, Recipe::CooleyTukeyPQ, 16, false), 2560); rac16<5>(sh(10240, 5, Recipe::RightAngle, 16, false), 2560); classic<5>(sh(10240, 5, Recipe::PfaPQ, 16, false), 2560);
    ct16<7>(sh(14336, 7, Recipe::CooleyTukeyPQ, 16, false), 3584); rac16<7>(sh(14336, 7, Recipe::RightAngle, 16, false), 3584); classic<7>(sh(14336, 7, Recipe::PfaPQ, 16, false), 3584);
    ct16<5>(sh(20480, 5, Recipe::CooleyTukeyPQ, 16, false), 5120); rac16<5>(sh(20480, 5, Recipe::RightAngle, 16, false), 5120); classic<5>(sh(20480, 5, Recipe::PfaPQ, 16, false), 5120);
    // 16-bit balanced: vx CT vs wide RAC (n = 8192 > 4096 at 24576 and 40960: CT's factored cross roots)
    vx<3, 16, true>(sh(3072, 3, Recipe::CooleyTukeyPQ, 16, true), 767);    vxrac<3, 16, true>(sh(3072, 3, Recipe::RightAngle, 16, true), 767);
    vx<5, 16, true>(sh(5120, 5, Recipe::CooleyTukeyPQ, 16, true), 1279);   vxrac<5, 16, true>(sh(5120, 5, Recipe::RightAngle, 16, true), 1279);
    vx<7, 16, true>(sh(7168, 7, Recipe::CooleyTukeyPQ, 16, true), 1791);   vxrac<7, 16, true>(sh(7168, 7, Recipe::RightAngle, 16, true), 1791);
    vx<3, 16, true>(sh(12288, 3, Recipe::CooleyTukeyPQ, 16, true), 3071);  vxrac<3, 16, true>(sh(12288, 3, Recipe::RightAngle, 16, true), 3071);
    vx<3, 16, true>(sh(24576, 3, Recipe::CooleyTukeyPQ, 16, true), 6143);  vxrac<3, 16, true>(sh(24576, 3, Recipe::RightAngle, 16, true), 6143);
    vx<5, 16, true>(sh(40960, 5, Recipe::CooleyTukeyPQ, 16, true), 10239); vxrac<5, 16, true>(sh(40960, 5, Recipe::RightAngle, 16, true), 10239);
}
