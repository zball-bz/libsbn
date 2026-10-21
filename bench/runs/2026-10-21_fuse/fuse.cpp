// SPDX-License-Identifier: LGPL-3.0-or-later
// The forward input pass (u16 decode + radix-2^2 at len N) fused with the first radix-2^3 stage
// (len N / 4), 2026-10-21. The library runs them as two passes over the spectrum: for N >= 16384
// the r8 stage is longer than the L1 tier and sweeps the whole span from L2 (49-50 cycles per
// group against 31-37 in L1, ../2026-10-21_ratio). Fused: per pair of r8 groups (t, t + 1), the
// eight input iterations those groups read (positions 8t + k N/32, k = 0..7, in every quarter)
// decode and run their r22 into an 8 KB L1 stage, then the 2 x 4 r8 butterflies read the stage and
// write the spectrum once. Same operations on the same values: bit-identical to the library.
// usage: fuse N VARIANT [seconds]
//   in8 / fin8 : input + first r8 stage (library / fused);  fwd / ffwd : the whole forward
//   check      : fused against the library, both forms
#include "core/pq16.cpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <sys/mman.h>

using namespace sbn4::core::pq16;
namespace {
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

// D > 0: prefetch (for writing) the 64 destination tiles and the source lines of the group pair D pairs ahead
template<unsigned D> __attribute__((noinline)) void fused_input_r8(double *data, const uint64_t *src, int64_t cnt, uint32_t N,
                                              const pq16_plan *pl) {
    const uint32_t l = N / 4u, E = l / 8u;
    const int twc22 = pq16_twc(N), twc8 = pq16_twc(l);
    const double *tw22 = pl->tw22[__builtin_ctz(N)], *tw8 = pl->tw8[__builtin_ctz(l)];
    const size_t s22 = pq16_tw_step(twc22), s8 = pq16_tw_step(twc8);
    const sb_vec *IDX = pq16_dec_idx();
    alignas(64) qcv stage[4][8][2];   // quarter (r8 block), row k, group t + h
    for (uint32_t t = 0; t < l / 64u; t += 2) {
        if constexpr (D > 0) {
            const uint32_t tp = t + 2 * D;
            if (tp < l / 64u)
                for (uint32_t q = 0; q < 4; ++q)
                    for (uint32_t k = 0; k < 8; ++k) {
                        const char *w = reinterpret_cast<const char *>(data + 2u * (size_t(q) * l + 8u * tp + size_t(k) * E));
                        for (unsigned c = 0; c < 256; c += 64) _mm_prefetch(w + c, _MM_HINT_ET0);
                        const size_t off = size_t(q) * (l / 2u) + (8u * tp + k * E) / 2u;
                        if (int64_t(off) < cnt) _mm_prefetch(reinterpret_cast<const char *>(src + off), _MM_HINT_T0);
                    }
        }
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t j = 8u * t + k * E;   // input iteration j / 16
            qcv a[4], b[4];
            for (uint32_t q = 0; q < 4; ++q) {
                const size_t off = size_t(q) * (l / 2u) + j / 2u;
                q_dec2(&a[q], &b[q], q_raw8(src + off, cnt - int64_t(off)), IDX);
            }
            qcv w1a, w2a, w1b, w2b;
            pq16_tw22_get(tw22 + size_t(j / 16u) * s22, twc22, &w1a, &w2a, &w1b, &w2b);
            q_bf4(a, w1a, w2a);
            q_bf4(b, w1b, w2b);
            for (uint32_t q = 0; q < 4; ++q) { stage[q][k][0] = a[q]; stage[q][k][1] = b[q]; }
        }
        for (uint32_t h = 0; h < 2; ++h) {
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(tw8 + size_t(t + h) * s8, twc8, &W1, &W1o, &W2, &W4);
            for (uint32_t q = 0; q < 4; ++q) {
                qcv v[8];
                for (uint32_t k = 0; k < 8; ++k) v[k] = stage[q][k][h];
                q_bf8(v, W1, W1o, W2, W4);
                double *p = data + 2u * (size_t(q) * l + 8u * (t + h));
                for (uint32_t k = 0; k < 8; ++k) q_st(p + 2u * size_t(k) * E, v[k]);
            }
        }
    }
}

// N = 16384 (lg 14) in two passes: the input decodes eight rows (N/8 apart) and runs a radix-2^3 at
// len N, so the blocks left are 2048 points, one L1 chunk: then per chunk an in-memory radix-2^2 at
// 2048, the r8 stage at 512 and the 64-point leaves. The same radix-2 levels with the same roots as
// the library's input r22 + r8 at N/4 + chunk r8 at 512 + leaf.
__attribute__((noinline)) void input_r8(double *data, const uint64_t *src, int64_t cnt, uint32_t N, const pq16_plan *pl) {
    const uint32_t E = N / 8u;
    const double *tw8 = pl->tw8[__builtin_ctz(N)];
    const int twc8 = pq16_twc(N);
    const size_t s8 = pq16_tw_step(twc8);
    const sb_vec *IDX = pq16_dec_idx();
    for (uint32_t j = 0; j < E; j += 16) {
        qcv a[8], b[8];
        for (uint32_t r = 0; r < 8; ++r) {
            const size_t off = (size_t(r) * E + j) / 2u;
            q_dec2(&a[r], &b[r], q_raw8(src + off, cnt - int64_t(off)), IDX);
        }
        qcv W1, W1o, W2, W4;
        pq16_tw8_get(tw8 + size_t(j / 8u) * s8, twc8, &W1, &W1o, &W2, &W4);
        q_bf8(a, W1, W1o, W2, W4);
        pq16_tw8_get(tw8 + size_t(j / 8u + 1) * s8, twc8, &W1, &W1o, &W2, &W4);
        q_bf8(b, W1, W1o, W2, W4);
        for (uint32_t r = 0; r < 8; ++r) {
            double *p = data + 2u * (size_t(r) * E + j);
            q_st(p, a[r]);
            q_st(p + 16, b[r]);
        }
    }
}
__attribute__((noinline)) void chunks_r4(double *data, uint32_t N, const pq16_plan *pl) {
    const double *t22 = pl->tw22[11], *t8 = pl->tw8[9];
    for (uint32_t base = 0; base < N; base += 2048) {
        double *d = data + 2u * size_t(base);
        pq16_mem_r22(d, 2048, t22);
        pq16_r8_stage(d, 2048, 512, t8);
        pq16_leaf_run(d, 2048, 64, pl);
    }
}
// the chunk as the odd plan's lg 11 branch: r8 at 2048, r8 at 256, 32-point leaves (no radix-4 pass)
__attribute__((noinline)) void chunks_r8(double *data, uint32_t N, const pq16_plan *pl) {
    const double *t11 = pl->tw8[11], *t8 = pl->tw8[8];
    for (uint32_t base = 0; base < N; base += 2048) {
        double *d = data + 2u * size_t(base);
        pq16_r8_stage(d, 2048, 2048, t11);
        pq16_r8_stage(d, 2048, 256, t8);
        pq16_leaf_run(d, 2048, 32, pl);
    }
}
// Owner's suggestion (2026-10-21): the fused pass with PAD bytes between the rows it writes. After the
// five fused levels every block is one row of E = N/32 points, and the remaining stages (the second r8
// stage has len E) and the leaves work inside a row: row g lives at data + g (2E + PAD/8) doubles, so the
// 32 rows of a group pair land in 32 different cache sets instead of one.
__attribute__((noinline)) void fused_pad(double *data, const uint64_t *src, int64_t cnt, uint32_t N, const pq16_plan *pl,
                                         size_t pad) {
    const uint32_t l = N / 4u, E = l / 8u;
    const size_t row = 2u * size_t(E) + pad / 8u;   // doubles per padded row
    const int twc22 = pq16_twc(N), twc8 = pq16_twc(l);
    const double *tw22 = pl->tw22[__builtin_ctz(N)], *tw8 = pl->tw8[__builtin_ctz(l)];
    const size_t s22 = pq16_tw_step(twc22), s8 = pq16_tw_step(twc8);
    const sb_vec *IDX = pq16_dec_idx();
    alignas(64) qcv stage[4][8][2];
    for (uint32_t t = 0; t < l / 64u; t += 2) {
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t j = 8u * t + k * E;
            qcv a[4], b[4];
            for (uint32_t q = 0; q < 4; ++q) {
                const size_t off = size_t(q) * (l / 2u) + j / 2u;
                q_dec2(&a[q], &b[q], q_raw8(src + off, cnt - int64_t(off)), IDX);
            }
            qcv w1a, w2a, w1b, w2b;
            pq16_tw22_get(tw22 + size_t(j / 16u) * s22, twc22, &w1a, &w2a, &w1b, &w2b);
            q_bf4(a, w1a, w2a);
            q_bf4(b, w1b, w2b);
            for (uint32_t q = 0; q < 4; ++q) { stage[q][k][0] = a[q]; stage[q][k][1] = b[q]; }
        }
        for (uint32_t h = 0; h < 2; ++h) {
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(tw8 + size_t(t + h) * s8, twc8, &W1, &W1o, &W2, &W4);
            for (uint32_t q = 0; q < 4; ++q) {
                qcv v[8];
                for (uint32_t k = 0; k < 8; ++k) v[k] = stage[q][k][h];
                q_bf8(v, W1, W1o, W2, W4);
                double *p = data + size_t(8u * q) * row + 16u * (t + h);
                for (uint32_t k = 0; k < 8; ++k) q_st(p + size_t(k) * row, v[k]);
            }
        }
    }
}
// the rest of the forward, row by row (stage 1 has len E; its span is one row)
__attribute__((noinline)) void rows_rest(double *data, uint32_t N, const pq16_shape *sh, const pq16_plan *pl, size_t pad) {
    const uint32_t E = N / 32u;
    const size_t row = 2u * size_t(E) + pad / 8u;
    for (uint32_t g = 0; g < 32; ++g) pq16_fwd_rec(data + g * row, E, sh, 1, 0, pl);
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: fuse N in8|fin8|fwd|ffwd|check [seconds]\n"); return 2; }
    const uint32_t n = uint32_t(std::atoi(argv[1]));
    const std::string var = argv[2];
    const double seconds = argc > 3 ? std::atof(argv[3]) : 0.5;
    const pq16_shape sh = pq16_shape_of(n);
    if (n < 16384 || !sh.cnt || sh.len[0] != n / 4) { std::fprintf(stderr, "N >= 16384 with a first r8 stage at N/4\n"); return 2; }
    std::vector<unsigned char> fmem(64u << 20);
    sbn4::frame fr(fmem.data(), fmem.size());
    pq16_plan pl{};
    pl.builder = &fr;
    pq16_plan_ensure(&pl, n, 0);
    pq16_build_tw22(&pl, 11);
    pq16_build_tw8(&pl, 14);
    pq16_build_tw8(&pl, 11);
    pq16_build_tw8(&pl, 8);
    const int64_t cnt = n / 4;   // a half-length operand (the linear product's case)
    std::vector<uint64_t> src(static_cast<size_t>(cnt));
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : src) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
    // the spectra on transparent huge pages, as the library's region gives them (region.cpp)
    const size_t huge = size_t(2) << 20, bytes = (32 * size_t(n) + 65536 + huge - 1) / huge * huge;
    char *raw = static_cast<char *>(mmap(nullptr, bytes + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    void *mem = reinterpret_cast<void *>((uintptr_t(raw) + huge - 1) & ~uintptr_t(huge - 1));
    if (!std::getenv("FUSE_SMALL_PAGES")) madvise(mem, bytes, MADV_HUGEPAGE);
    std::memset(mem, 0, bytes);
    double *A = pq16_page_at(uintptr_t(mem), 2048), *B = pq16_page_at(uintptr_t(A + 2 * size_t(n)), 2048 + 256);
    const double *t8 = pl.tw8[__builtin_ctz(n / 4)];
    const auto in8 = [&](double *d) { pq16_input_stage(d, src.data(), cnt, n, &pl); pq16_r8_stage(d, n, n / 4, t8); };
    const auto fin8 = [&](double *d) { fused_input_r8<0>(d, src.data(), cnt, n, &pl); };
    const auto fin8p = [&](double *d, unsigned D) { if (D == 1) fused_input_r8<1>(d, src.data(), cnt, n, &pl); else if (D == 2) fused_input_r8<2>(d, src.data(), cnt, n, &pl); else fused_input_r8<4>(d, src.data(), cnt, n, &pl); };
    const auto fwd = [&](double *d) { pq16_input_stage(d, src.data(), cnt, n, &pl); pq16_fwd_core(d, n, &pl); };
    const auto ffwd = [&](double *d) { fused_input_r8<0>(d, src.data(), cnt, n, &pl); pq16_fwd_rec(d, n, &sh, 1, 0, &pl); };
    const auto f8 = [&](double *d) { input_r8(d, src.data(), cnt, n, &pl); chunks_r4(d, n, &pl); };
    const auto f8in = [&](double *d) { input_r8(d, src.data(), cnt, n, &pl); };
    const auto f88 = [&](double *d) { input_r8(d, src.data(), cnt, n, &pl); chunks_r8(d, n, &pl); };
    const size_t PAD = std::getenv("FUSE_PAD") ? size_t(std::atol(std::getenv("FUSE_PAD"))) : 64;
    const auto fpad = [&](double *d) { fused_pad(d, src.data(), cnt, n, &pl, PAD); };
    const auto fpadfwd = [&](double *d) { fused_pad(d, src.data(), cnt, n, &pl, PAD); rows_rest(d, n, &sh, &pl, PAD); };
    if (var == "checkpad") {
        // un-pad B's rows into C, compare with the library's whole forward
        std::vector<double> C(2 * size_t(n));
        fwd(A); fpadfwd(B);
        const size_t row = 2u * size_t(n / 32u) + PAD / 8u;
        for (uint32_t g = 0; g < 32; ++g) std::memcpy(C.data() + 2u * size_t(g) * (n / 32u), B + g * row, 16 * size_t(n / 32u));
        std::printf("N=%u pad %zu: padded fused forward identical: %s\n", n, PAD, std::memcmp(A, C.data(), 16 * size_t(n)) ? "NO" : "yes");
        return 0;
    }
    if (var == "check8") {
        fwd(A); f8(B);
        double m = 0, e = 0;
        for (size_t i = 0; i < 2 * size_t(n); ++i) { m = std::max(m, std::fabs(A[i])); e = std::max(e, std::fabs(A[i] - B[i])); }
        std::printf("N=%u two-pass forward: identical %s, max |diff| / max |value| %.3g\n", n, std::memcmp(A, B, 16 * size_t(n)) ? "no" : "yes", e / m);
        f88(B);
        std::printf("N=%u two-pass forward, r8 chunks: identical %s\n", n, std::memcmp(A, B, 16 * size_t(n)) ? "no" : "yes");
        return 0;
    }
    if (var == "check") {
        in8(A); fin8(B);
        const bool s1 = !std::memcmp(A, B, 16 * size_t(n));
        for (unsigned D : {1u, 2u, 4u}) { std::memset(B, 0, 16 * size_t(n)); fin8p(B, D); in8(A);
            if (std::memcmp(A, B, 16 * size_t(n))) { std::printf("prefetch %u differs\n", D); return 1; } }
        fwd(A); ffwd(B);
        const bool s2 = !std::memcmp(A, B, 16 * size_t(n));
        std::printf("N=%u input+r8 identical: %s, whole forward identical: %s\n", n, s1 ? "yes" : "NO", s2 ? "yes" : "NO");
        return s1 && s2 ? 0 : 1;
    }
    std::vector<double> t;
    const double end = now_ns() + seconds * 1e9;
    for (int warm = 0; now_ns() < end || t.size() < 15;) {
        const double t0 = now_ns();
        for (int i = 0; i < 8; ++i) {
            if (var == "in8") in8(A);
            else if (var == "fin8") fin8(A);
            else if (var == "fwd") fwd(A);
            else if (var == "ffwd") ffwd(A);
            else if (var == "f8") f8(A);
            else if (var == "f8in") f8in(A);
            else if (var == "f88") f88(A);
            else if (var == "fpad") fpad(A);
            else if (var == "rest") pq16_fwd_rec(A, n, &sh, 1, 0, &pl);
            else if (var == "prest") rows_rest(A, n, &sh, &pl, PAD);
            else if (var == "fpadfwd") fpadfwd(A);
            else if (var == "in") pq16_input_stage(A, src.data(), cnt, n, &pl);
            else if (var == "p1") fin8p(A, 1);
            else if (var == "p2") fin8p(A, 2);
            else if (var == "p4") fin8p(A, 4);
            else { std::fprintf(stderr, "unknown variant\n"); return 2; }
        }
        const double dt = (now_ns() - t0) / 8;
        if (warm++ >= 3) t.push_back(dt);
    }
    std::sort(t.begin(), t.end());
    std::printf("%-5s N %6u  %9.1f ns  %7.1f k cycles @4.50\n", var.c_str(), n, t[t.size() / 2], t[t.size() / 2] * 4.5e-3);
    return 0;
}
