// SPDX-License-Identifier: LGPL-3.0-or-later
// Product schedules on the 16-bit M = 1 path (owner 2026-10-21, ../2026-10-21_pq16redesign/COMPARE.md 4.3):
//   L    the library: fwd(B), fwd(A), pointwise + inverse leaves over the whole spectrum, inverse r8, emit
//   F_a  full_A: fcol(A), frow(A) for every row, fcol(B), then per mirror row pair [frow(B) -> pw -> irow],
//        icol; the product overwrites A-hat (the library's operand order: bit-identical spectra)
//   F_b  the same with the product written into B, as the owner wrote it (pw(dst B, src A-hat): the
//        operands of the library's helper swap, so roundings may differ; the product must not)
//   C    col_A: fcol(A), fcol(B), then per mirror row pair [frow(A), frow(B) -> pw -> irow], icol
//   Lsq / Fsq / Csq   the square: library; fcol, frow all, per pair [pw -> irow]; per pair [frow -> pw -> irow]
// fcol = the input pass (u16 decode + radix-2^2 at N) and the radix-2^3 stage at N/4 (full span); a row is one
// block of C = N/32 points (the second r8 stage has len C); frow / irow = the remaining forward / inverse stages
// of one row (pq16_fwd_rec / pq16_inv_rec from stage 1); icol = the inverse r8 stage at N/4 and the fused inverse
// radix-2^2 + emit. Mirror rows in storage: rows 0 and 1 pair with themselves (their pointwise is the library's
// pointwise of a 2C-point spectrum); in the octave of rows [2^k, 2^(k+1)), row r pairs with 3 2^k - 1 - r and
// pq16_pw_rng restricted to row r's groups covers the pair (with both rows' inverse leaves).
// usage: sched N VARIANT [seconds]     VARIANT: L F_a F_b C Lsq Fsq Csq | check
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <sys/mman.h>
#include <vector>

using namespace sbn4::core::pq16;
namespace {
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

struct Ctx {
    uint32_t n, C, leaf;
    pq16_shape sh;
    pq16_plan pl{};
    const double *t8_0;
    bool narrow;
};

void fcol(double *d, const uint64_t *src, int64_t cnt, Ctx &c) {
    pq16_input_stage(d, src, cnt, c.n, &c.pl);
    pq16_r8_stage(d, c.n, c.n / 4u, c.t8_0);
}
inline double *row(double *d, uint32_t r, const Ctx &c) { return d + 2u * size_t(r) * c.C; }
void frow(double *d, uint32_t r, Ctx &c) { pq16_fwd_rec(row(d, r, c), c.C, &c.sh, 1, 0, &c.pl); }
void irow(double *d, uint32_t r, Ctx &c) { pq16_inv_rec(row(d, r, c), c.C, &c.sh, 1, 0, &c.pl); }
int icol(uint64_t *rp, int64_t rl, double *d, Ctx &c) {
    pq16_ir8_stage(d, c.n, c.n / 4u, c.t8_0);
    return c.narrow ? pq16_inv_final_emit<true>(rp, rl, d, c.n, &c.pl, 0) : pq16_inv_final_emit(rp, rl, d, c.n, &c.pl, 0);
}
// pointwise + inverse leaves of rows 0 and 1 (self-paired), then of the pair whose first row is r
template<bool Sq> void pw01(double *D, double *S, Ctx &c) {
    pq16_pointwise_ileaves_t<Sq>(D, S, 2u * c.C, 1.0 / double(c.n), c.leaf, &c.pl);
}
template<bool Sq> void pwpair(double *D, double *S, uint32_t r, uint32_t base_rows, Ctx &c) {
    const sb_dvec sc = sb_set1_d(1.0 / double(c.n)), qsc = sb_set1_d(0.25 / double(c.n));
    const uint32_t gpr = c.C / 64u;
    pq16_pw_rng<Sq>(D, S, &c.pl, sc, qsc, c.leaf, base_rows * c.C, r * gpr, (r + 1u) * gpr);
}
// visit rows 0/1, then every pair (r, r') in octave order
template<class F01, class FP> void pairs(F01 &&f01, FP &&fp) {
    f01();
    const uint32_t R = 32;
    for (uint32_t b = 2; b < R; b <<= 1)
        for (uint32_t r = b; r < b + b / 2u; ++r) fp(r, 3u * b - 1u - r, b);
}

int L(uint64_t *rp, const uint64_t *a, const uint64_t *b, int64_t an, double *A, double *B, Ctx &c) {
    pq16_input_stage(B, b, an, c.n, &c.pl); pq16_fwd_core(B, c.n, &c.pl);
    pq16_input_stage(A, a, an, c.n, &c.pl); pq16_fwd_core(A, c.n, &c.pl);
    return pq16_conv_emit(rp, 2 * an, A, B, c.n, 1, c.n, 0, &c.pl);
}
int F(uint64_t *rp, const uint64_t *a, const uint64_t *b, int64_t an, double *A, double *B, Ctx &c, bool into_b) {
    fcol(A, a, an, c);
    for (uint32_t r = 0; r < 32; ++r) frow(A, r, c);
    fcol(B, b, an, c);
    double *D = into_b ? B : A, *S = into_b ? A : B;
    pairs([&] { frow(B, 0, c); frow(B, 1, c); pw01<false>(D, S, c); irow(D, 0, c); irow(D, 1, c); },
          [&](uint32_t r, uint32_t r2, uint32_t base) {
              frow(B, r, c); frow(B, r2, c);
              pwpair<false>(D, S, r, base, c);
              irow(D, r, c); irow(D, r2, c);
          });
    return icol(rp, 2 * an, D, c);
}
int Cs(uint64_t *rp, const uint64_t *a, const uint64_t *b, int64_t an, double *A, double *B, Ctx &c) {
    fcol(A, a, an, c);
    fcol(B, b, an, c);
    pairs([&] { frow(A, 0, c); frow(A, 1, c); frow(B, 0, c); frow(B, 1, c); pw01<false>(A, B, c); irow(A, 0, c); irow(A, 1, c); },
          [&](uint32_t r, uint32_t r2, uint32_t base) {
              frow(A, r, c); frow(A, r2, c); frow(B, r, c); frow(B, r2, c);
              pwpair<false>(A, B, r, base, c);
              irow(A, r, c); irow(A, r2, c);
          });
    return icol(rp, 2 * an, A, c);
}
int Lsq(uint64_t *rp, const uint64_t *a, int64_t an, double *A, Ctx &c) {
    pq16_input_stage(A, a, an, c.n, &c.pl); pq16_fwd_core(A, c.n, &c.pl);
    return pq16_conv_emit(rp, 2 * an, A, A, c.n, 1, c.n, 0, &c.pl);
}
int Fsq(uint64_t *rp, const uint64_t *a, int64_t an, double *A, Ctx &c) {
    fcol(A, a, an, c);
    for (uint32_t r = 0; r < 32; ++r) frow(A, r, c);
    pairs([&] { pw01<true>(A, A, c); irow(A, 0, c); irow(A, 1, c); },
          [&](uint32_t r, uint32_t r2, uint32_t base) { pwpair<true>(A, A, r, base, c); irow(A, r, c); irow(A, r2, c); });
    return icol(rp, 2 * an, A, c);
}
int Csq(uint64_t *rp, const uint64_t *a, int64_t an, double *A, Ctx &c) {
    fcol(A, a, an, c);
    pairs([&] { frow(A, 0, c); frow(A, 1, c); pw01<true>(A, A, c); irow(A, 0, c); irow(A, 1, c); },
          [&](uint32_t r, uint32_t r2, uint32_t base) {
              frow(A, r, c); frow(A, r2, c);
              pwpair<true>(A, A, r, base, c);
              irow(A, r, c); irow(A, r2, c);
          });
    return icol(rp, 2 * an, A, c);
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: sched N L|F_a|F_b|C|Lsq|Fsq|Csq|check [seconds]\n"); return 2; }
    Ctx c;
    c.n = uint32_t(std::atoi(argv[1]));
    const std::string var = argv[2];
    const double seconds = argc > 3 ? std::atof(argv[3]) : 0.4;
    c.sh = pq16_shape_of(c.n);
    if (c.n < 8192 || c.n > 131072 || c.sh.cnt < 2 || c.sh.len[0] != c.n / 4 || c.sh.len[1] != c.n / 32) {
        std::fprintf(stderr, "N in 8192..131072 (two r8 stages at N/4 and N/32)\n");
        return 2;
    }
    c.C = c.n / 32u;
    c.leaf = c.sh.leaf;
    c.narrow = c.n <= (1u << 16);
    std::vector<unsigned char> fmem(64u << 20);
    sbn4::frame fr(fmem.data(), fmem.size());
    c.pl.builder = &fr;
    pq16_plan_ensure(&c.pl, c.n, 0);
    c.t8_0 = c.pl.tw8[__builtin_ctz(c.n / 4u)];
    const int64_t an = c.n / 4;   // 4 digits per limb, two per point: an + bn = N/2 limbs fill the transform
    std::vector<uint64_t> a(static_cast<size_t>(an)), b(static_cast<size_t>(an)), r0(2 * static_cast<size_t>(an)), r1(2 * static_cast<size_t>(an));
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (int64_t i = 0; i < an; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17; a[size_t(i)] = x;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[size_t(i)] = x;
    }
    // the spectra as the library's region gives them: 2 MiB aligned, transparent huge pages, pq16_spectra placement
    const size_t huge = size_t(2) << 20, bytes = (32 * size_t(c.n) + PQ16_SPECTRA_SLACK + huge - 1) / huge * huge;
    char *raw = static_cast<char *>(mmap(nullptr, bytes + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    void *mem = reinterpret_cast<void *>((uintptr_t(raw) + huge - 1) & ~uintptr_t(huge - 1));
    if (!std::getenv("SCHED_SMALL_PAGES")) madvise(mem, bytes, MADV_HUGEPAGE);
    std::memset(mem, 0, bytes);
    double *A, *B;
    pq16_spectra(mem, c.n, false, &A, &B);
    double *Q, *Qd;
    pq16_spectra(mem, c.n, true, &Q, &Qd);
    auto run = [&](const std::string &v, uint64_t *out) -> int {
        if (v == "L") return L(out, a.data(), b.data(), an, A, B, c);
        if (v == "F_a") return F(out, a.data(), b.data(), an, A, B, c, false);
        if (v == "F_b") return F(out, a.data(), b.data(), an, A, B, c, true);
        if (v == "C") return Cs(out, a.data(), b.data(), an, A, B, c);
        if (v == "Lsq") return Lsq(out, a.data(), an, Q, c);
        if (v == "Fsq") return Fsq(out, a.data(), an, Q, c);
        if (v == "Csq") return Csq(out, a.data(), an, Q, c);
        return -1;
    };
    if (var == "check") {
        int bad = 0;
        if (run("L", r0.data()) != 1) { std::printf("library product failed\n"); return 1; }
        for (const char *v : {"F_a", "F_b", "C"}) {
            std::fill(r1.begin(), r1.end(), 0);
            const int ok = run(v, r1.data());
            const bool same = ok == 1 && r0 == r1;
            bad += !same;
            std::printf("N=%u %-3s product identical to L: %s\n", c.n, v, same ? "yes" : "NO");
        }
        if (run("Lsq", r0.data()) != 1) { std::printf("library square failed\n"); return 1; }
        for (const char *v : {"Fsq", "Csq"}) {
            std::fill(r1.begin(), r1.end(), 0);
            const int ok = run(v, r1.data());
            const bool same = ok == 1 && r0 == r1;
            bad += !same;
            std::printf("N=%u %-3s square identical to Lsq: %s\n", c.n, v, same ? "yes" : "NO");
        }
        return bad ? 1 : 0;
    }
    if (run(var, r1.data()) < 0) { std::fprintf(stderr, "unknown variant\n"); return 2; }
    std::vector<double> t;
    const double end = now_ns() + seconds * 1e9;
    for (int warm = 0; now_ns() < end || t.size() < 15;) {
        const double t0 = now_ns();
        run(var, r1.data());
        const double dt = now_ns() - t0;
        if (warm++ >= 3) t.push_back(dt);
    }
    std::sort(t.begin(), t.end());
    std::printf("%-4s N %6u  %9.1f ns  %8.1f k cycles @4.50\n", var.c_str(), c.n, t[t.size() / 2], t[t.size() / 2] * 4.5e-3);
    return 0;
}
