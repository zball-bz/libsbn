// SPDX-License-Identifier: LGPL-3.0-or-later
// Leaf microbenchmark (owner 2026-10-21: optimize the leaves): the 64-point forward / inverse leaf
// over an L1-resident span, library kernels against variants written here. Every variant must
// give the library's result bit for bit (checked first).
// usage: leafbench VARIANT [seconds]     prints leaves per run and ns per leaf (perf stat for cycles)
//   f0 library forward      f1 two leaves interleaved      f2 roots as memory operands
//   f3 f1 + f2              i0 library inverse              i1 two inverse leaves interleaved
//   i3 i1 + roots as memory operands
//   g0/gi0 library 32x2 forward/inverse, g1/gi1 two batches interleaved
//   h0/hi0 library 128 forward/inverse,  h1/hi1 its two 32x2 batches interleaved
#include "core/pq16.cpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

using namespace sbn4::core::pq16;
namespace {
constexpr uint32_t SPAN = 2048;   // 32 KB of tiles: L1
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
// roots: lt[] preloaded (library), or reloaded per leaf through an opaque pointer (memory operands)
template<bool Mem> [[gnu::always_inline]] inline qcv root(const qcv *lt, const double *T, int s) {
    if constexpr (Mem) return q_ld(T + 16 * s); else return lt[s];
}
template<bool Mem> [[gnu::noinline]] void fwd1(double *d, uint32_t span) {
    qcv lt[7]; q_l64const(lt, nullptr);
    for (uint32_t g = 0; g < span / 64u; ++g) {
        const double *T = pq16_fixed.l64t;
        if constexpr (Mem) asm("" : "+r"(T));
        double *p = d + 128u * size_t(g);
        qcv v[8];
        for (int i = 0; i < 8; ++i) v[i] = q_ld(p + 16 * i);
        q_dft8(v);
        for (int s = 1; s < 8; ++s) v[s] = q_mul(v[s], root<Mem>(lt, T, s - 1));
        q_tr8cv(v);
        q_dft8(v);
        for (int i = 0; i < 8; ++i) q_st(p + 16 * i, v[i]);
    }
}
template<bool Mem> [[gnu::noinline]] void fwd2(double *d, uint32_t span) {
    qcv lt[7]; q_l64const(lt, nullptr);
    for (uint32_t g = 0; g < span / 64u; g += 2) {
        const double *T = pq16_fixed.l64t;
        if constexpr (Mem) asm("" : "+r"(T));
        double *p = d + 128u * size_t(g), *q = p + 128;
        qcv v[8], w[8];
        for (int i = 0; i < 8; ++i) { v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
        q_dft8(v); q_dft8(w);
        for (int s = 1; s < 8; ++s) { const qcv r = root<Mem>(lt, T, s - 1); v[s] = q_mul(v[s], r); w[s] = q_mul(w[s], r); }
        q_tr8cv(v); q_tr8cv(w);
        q_dft8(v); q_dft8(w);
        for (int i = 0; i < 8; ++i) { q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
    }
}
template<bool Mem> [[gnu::noinline]] void inv2(double *d, uint32_t span) {
    qcv lt[7]; q_l64const(lt, nullptr);
    for (uint32_t g = 0; g < span / 64u; g += 2) {
        const double *T = pq16_fixed.l64t;
        if constexpr (Mem) asm("" : "+r"(T));
        double *p = d + 128u * size_t(g), *q = p + 128;
        qcv v[8], w[8];
        for (int i = 0; i < 8; ++i) { v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
        q_idft8(v); q_idft8(w);
        q_tr8cv(v); q_tr8cv(w);
        for (int s = 1; s < 8; ++s) { const qcv r = root<Mem>(lt, T, s - 1); v[s] = q_mulc(v[s], r); w[s] = q_mulc(w[s], r); }
        q_idft8(v); q_idft8(w);
        for (int i = 0; i < 8; ++i) { q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
    }
}
// 32x2 leaves (8 tiles per pair of 32-point blocks): two batches interleaved
template<bool Inv> [[gnu::always_inline]] inline void l32x2_two(double *p, double *q, qcv W1, qcv W2, qcv W3) {
    qcv v[8], w[8];
    for (int i = 0; i < 8; ++i) { v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
    if constexpr (!Inv) {
        q_bf4r(v, W1, W2, W3); q_bf4r(w, W1, W2, W3); q_bf4r(v + 4, W1, W2, W3); q_bf4r(w + 4, W1, W2, W3);
        q_tr8cv(v); q_tr8cv(w); q_dft8(v); q_dft8(w);
    } else {
        q_idft8(v); q_idft8(w); q_tr8cv(v); q_tr8cv(w);
        q_ibf4r(v, W1, W2, W3); q_ibf4r(w, W1, W2, W3); q_ibf4r(v + 4, W1, W2, W3); q_ibf4r(w + 4, W1, W2, W3);
    }
    for (int i = 0; i < 8; ++i) { q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
}
template<bool Inv> [[gnu::noinline]] void l32x2_pairs(double *d, uint32_t span) {
    const qcv W1 = q_ld(pq16_fixed.l32w), W2 = q_ld(pq16_fixed.l32w + 16), W3 = q_ld(pq16_fixed.l32w + 32);
    for (uint32_t g = 0; g < span / 64u; g += 2) l32x2_two<Inv>(d + 128u * size_t(g), d + 128u * size_t(g + 1), W1, W2, W3);
}
// 128-point leaf: the r22 part unchanged, its two 32x2 batches interleaved
template<bool Inv> [[gnu::noinline]] void l128_two(double *d, uint32_t span) {
    const qcv W1_32 = q_ld(pq16_fixed.l32w), W2_32 = q_ld(pq16_fixed.l32w + 16), W3_32 = q_ld(pq16_fixed.l32w + 32);
    for (uint32_t g = 0; g < span / 128u; ++g) {
        double *p = d + 256u * size_t(g);
        if constexpr (Inv) l32x2_two<true>(p, p + 128, W1_32, W2_32, W3_32);
        for (int t = 0; t < 4; ++t) {
            qcv v[4] = { q_ld(p + 16 * t), q_ld(p + 16 * (t + 4)), q_ld(p + 16 * (t + 8)), q_ld(p + 16 * (t + 12)) };
            const qcv W1 = q_ld(pq16_fixed.l128w + 48 * t), W2 = q_ld(pq16_fixed.l128w + 48 * t + 16), W3 = q_ld(pq16_fixed.l128w + 48 * t + 32);
            if constexpr (Inv) q_ibf4r(v, W1, W2, W3); else q_bf4r(v, W1, W2, W3);
            q_st(p + 16 * t, v[0]); q_st(p + 16 * (t + 4), v[1]); q_st(p + 16 * (t + 8), v[2]); q_st(p + 16 * (t + 12), v[3]);
        }
        if constexpr (!Inv) l32x2_two<false>(p, p + 128, W1_32, W2_32, W3_32);
    }
}
using Fn = void (*)(double *, uint32_t);
void lib_f(double *d, uint32_t span) { pq16_leaf64_run(d, span, nullptr); }
void lib_i(double *d, uint32_t span) { pq16_ileaf64_run(d, span, nullptr); }
void lib_g(double *d, uint32_t span) { pq16_leaf32x2_run(d, span, nullptr); }
void lib_gi(double *d, uint32_t span) { pq16_ileaf32x2_run(d, span, nullptr); }
void lib_h(double *d, uint32_t span) { pq16_leaf128_run(d, span, nullptr); }
void lib_hi(double *d, uint32_t span) { pq16_ileaf128_run(d, span, nullptr); }
struct Variant { const char *name; Fn fn; Fn ref; };
const Variant variants[] = {
    { "f0", lib_f, lib_f }, { "f1", fwd2<false>, lib_f }, { "f2", fwd1<true>, lib_f }, { "f3", fwd2<true>, lib_f },
    { "i0", lib_i, lib_i }, { "i1", inv2<false>, lib_i }, { "i3", inv2<true>, lib_i },
    { "g0", lib_g, lib_g }, { "g1", l32x2_pairs<false>, lib_g }, { "gi0", lib_gi, lib_gi }, { "gi1", l32x2_pairs<true>, lib_gi },
    { "h0", lib_h, lib_h }, { "h1", l128_two<false>, lib_h }, { "hi0", lib_hi, lib_hi }, { "hi1", l128_two<true>, lib_hi },
};
}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: leafbench VARIANT [seconds]\n"); return 2; }
    const Variant *v = nullptr;
    for (const auto &x : variants) if (!std::strcmp(x.name, argv[1])) v = &x;
    if (!v) { std::fprintf(stderr, "unknown variant\n"); return 2; }
    const double seconds = argc > 2 ? std::atof(argv[2]) : 0.5;
    double *a = static_cast<double *>(std::aligned_alloc(4096, 2 * SPAN * 8)), *b = static_cast<double *>(std::aligned_alloc(4096, 2 * SPAN * 8));
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (uint32_t i = 0; i < 2 * SPAN; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[i] = b[i] = double(int64_t(x >> 40) - (1 << 23)); }
    v->fn(a, SPAN); v->ref(b, SPAN);
    if (std::memcmp(a, b, 2 * SPAN * 8)) { std::printf("%s: MISMATCH against the library\n", v->name); return 1; }
    // keep the values bounded: re-seed from b (an unchanged copy) before each block of runs
    long runs = 0;
    const double t0 = now_ns();
    while (now_ns() - t0 < seconds * 1e9) {
        std::memcpy(a, b, 2 * SPAN * 8);
        for (int k = 0; k < 64; ++k) v->fn(a, SPAN);
        runs += 64;
    }
    const double ns = now_ns() - t0;
    std::printf("%s: %ld runs of %u leaves, %.2f ns per leaf (memcpy every 64 runs included)\n", v->name, runs, SPAN / 64, ns / (runs * (SPAN / 64.0)));
    return 0;
}
