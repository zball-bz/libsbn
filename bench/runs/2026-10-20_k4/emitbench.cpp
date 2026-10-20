// SPDX-License-Identifier: LGPL-3.0-or-later
// The emit alone, repeated on one inverse-transformed spectrum (the emit only reads it): the balanced
// 16-bit wide emit (vx_emit) of ct-16b shapes and the classic 16u emit of pfa-16u shapes at equal N.
// argv[1] = shape name, argv[2] = seconds. Includes the production unit.
#include "core/pq16.cpp"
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
template <class F> static void loop(const char *name, unsigned N, double secs, F &&emit) {
    for (int i = 0; i < 50; ++i) emit();
    long n = 0; const double t0 = now();
    while (now() - t0 < secs * 1e9) { for (int i = 0; i < 16; ++i) emit(); n += 16; }
    const double ns = (now() - t0) / n;
    std::printf("%-18s emit %8.1f ns  %6.2f ns per 64 digits\n", name, ns, ns / (2.0 * N / 64));
}
template <unsigned M> static void vx(const Shape &s, size_t an, size_t bn, const char *name, double secs) {
    frame tf(tmem.data(), tmem.size()); const CtTables &t = *prepare(tf, s)->ct;
    const unsigned n = s.branch, N = s.nfull; double *A, *D; pq16_spectra(smem.data(), N, false, &A, &D);
    uint64_t *tail = reinterpret_cast<uint64_t *>(smem.data() + 64 * size_t(N) + 65536);
    vx_forward<M, 16, true>(D, B0.data(), bn, t); vx_forward<M, 16, true>(A, A0.data(), an, t); ct_pointwise<M>(A, D, t);
    for (unsigned b = 0; b < M; ++b) { double *p = A + 2 * size_t(b) * n; if constexpr (M != 1) pq16_odd_inv(p, n, t.core); else pq16_inv_r8_only(p, n, t.core); }
    loop(name, N, secs, [&] { if (!vx_emit<M, 16, true, false>(R.data(), an + bn, A, t, tail, N)) std::abort(); });
}
static void classic(const Shape &s, size_t an, size_t bn, const char *name, double secs) {
    frame tf(tmem.data(), tmem.size()); const Tables *t = prepare(tf, s); pq16_plan *pl = const_cast<pq16_plan *>(&t->plan);
    const unsigned n = s.branch, M = s.radix, N = s.nfull; double *A, *D; pq16_spectra(smem.data(), N, false, &A, &D);
    if (M == 1) { pq16_input_stage_w(D, B0.data(), int64_t(bn), n, pl, nullptr, 1); pq16_fwd_core_w(D, n, pl, nullptr, 1);
                  pq16_input_stage_w(A, A0.data(), int64_t(an), n, pl, nullptr, 1); pq16_fwd_core_w(A, n, pl, nullptr, 1);
                  pq16_pointwise_ileaves(A, D, n, 1.0 / n, pq16_shape_of(n).leaf, pl); pq16_inv_r8_only(A, n, pl);
                  const bool narrow = N <= (1u << 16);
                  loop(name, N, secs, [&] { if (!(narrow ? pq16_inv_final_emit<true>(R.data(), int64_t(an + bn), A, n, pl, 0)
                                                         : pq16_inv_final_emit(R.data(), int64_t(an + bn), A, n, pl, 0))) std::abort(); });
    }
}
int main(int argc, char **argv) {
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto *w : {&A0, &B0}) for (auto &y : *w) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; y = x; }
    const double secs = argc > 2 ? atof(argv[2]) : 0.5;
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &e = gen::pq16_envelope_worst[i];
        char name[32]; std::snprintf(name, sizeof name, "%s-%u%s-M%u-%u", e.recipe ? "ct" : "pfa", e.bits, e.balanced ? "b" : "u", e.radix, e.nfull);
        if (argc > 1 && std::strcmp(argv[1], "all") && std::strcmp(name, argv[1])) continue;
        const Shape s{e.nfull, e.branch, e.radix, false, Recipe(e.recipe), e.bits, e.balanced};
        if (e.recipe == 1 && e.bits == 16 && e.balanced) {
            switch (e.radix) { case 1: vx<1>(s, e.an, e.bn, name, secs); break; case 3: vx<3>(s, e.an, e.bn, name, secs); break;
                               case 5: vx<5>(s, e.an, e.bn, name, secs); break; case 7: vx<7>(s, e.an, e.bn, name, secs); break; }
        } else if (e.recipe == 0 && e.radix == 1 && e.nfull >= 4096) classic(s, e.an, e.bn, name, secs);
    }
}
