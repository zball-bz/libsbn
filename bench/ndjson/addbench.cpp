// SPDX-License-Identifier: LGPL-3.0-or-later
// addbench: the smallest operations against GMP's mpn (bh NDJSON, harness v4-addbench-1; contract 01 "1–4 limb 的 mul、
// add 不慢于 GMP mpn", docs/contracts/checks.md 01-1). Same process, same operands, interleaved (v4 first at odd n):
//   add_n, sub_n: sbn4::core::add_n / sub_n (n limbs) against mpn_add_n / mpn_sub_n;
// both sides through a call in their own translation unit (bench/ndjson/addv4.cpp, addcomp.c): the same call sites;
//   mul, sqr: the public one calls sbn4::mul (n x n) / sbn4::sqr on the region's exec against mpn_mul / mpn_sqr.
// Series v4 (lib libsbn, ver and code from V4_VER, V4_CODE) and, built with ADDB_GMP (config/bench.json comp_env:
// GMP's include directory and libgmp.a named by ADDBENCH_COMP_INCLUDE, ADDBENCH_COMP_LINK; bench/ndjson/addcomp.c, the
// only file that sees gmp.h), gmp (lib gmp/mpn, ver from GMP_VER, default 6.3.0-zen3).
// Mode hot: calls over 16 operand sets in turn; a warm batch, then SAMPLES (7) batches of reps calls (reps for about
// TMIN cycles, 500000: shorter batches drifted by several percent at these sizes), APERF cycles per call; cyc = the median batch. n = 1 .. NMAX (16).
// usage: addbench time
#include "api/mul.hpp"
#include "core/word.hpp"
#include "region/region.hpp"
#include "addcomp.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <x86intrin.h>

namespace {

using limb = uint64_t;
double tsc_ghz;
inline uint64_t rdpru(uint32_t c) {
    uint32_t lo, hi;
    asm volatile("rdpru" : "=a"(lo), "=d"(hi) : "c"(c));
    return (uint64_t(hi) << 32) | lo;
}
inline uint64_t clk() {
    _mm_lfence();
    const uint64_t t = rdpru(1);
    _mm_lfence();
    return t;
}
void calib_tsc() {
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    _mm_lfence();
    const uint64_t t0 = __rdtsc();
    do clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    while ((b.tv_sec - a.tv_sec) * 1e9 + double(b.tv_nsec - a.tv_nsec) < 1e8);
    const uint64_t t1 = __rdtsc();
    tsc_ghz = double(t1 - t0) / ((b.tv_sec - a.tv_sec) * 1e9 + double(b.tv_nsec - a.tv_nsec));
}
const char *env_or(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}
uint64_t rs = 0x9e3779b97f4a7c15ull;
uint64_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
int g_samples = 7;
double g_tmin = 500000;
sbn4::region g_reg;
volatile limb g_sink;

constexpr int sets = 16;
struct operands {
    std::vector<limb> a, b, r;
    explicit operands(int n) : a(size_t(sets) * size_t(n)), b(size_t(sets) * size_t(n)), r(size_t(sets) * 2 * size_t(n) + 2) {
        for (auto &x : a) x = rnd();
        for (auto &x : b) x = rnd();
    }
};

void emit(const char *op, bool v4, int n, double cyc, double ghz, long calls, const std::vector<double> &reps, double cost) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",", v4 ? "v4" : "gmp", op);
    if (v4) std::printf("\"lib\":\"libsbn\",\"ver\":\"%s\",\"code\":\"%s\"}", env_or("V4_VER", "v4-add"), env_or("V4_CODE", "-"));
    else std::printf("\"lib\":\"gmp/mpn\",\"ver\":\"%s\"}", env_or("GMP_VER", "6.3.0-zen3"));
    std::printf(",\"x\":[%d],\"cyc\":%.3f,\"ghz\":%.4f,\"clk\":\"aperf\",\"k\":%ld,\"reps\":[", n, cyc, ghz, calls);
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.3f", i ? "," : "", reps[i]);
    std::printf("],\"cost_s\":%.6f}\n", cost);
    std::fflush(stdout);
}
// round(): one call on each of the sets
template <class F> void hot(const char *op, bool v4, int n, F &&round) {
    const uint64_t a0 = rdpru(1), m0 = rdpru(0), w0 = __rdtsc();
    uint64_t t0 = clk();
    round();
    const uint64_t one = clk() - t0;
    const long reps = std::max(1L, long(std::ceil(g_tmin / double(one ? one : 1))));
    for (long i = 0; i < reps; ++i) round();
    std::vector<double> per;
    for (int s = 0; s < g_samples; ++s) {
        t0 = clk();
        for (long i = 0; i < reps; ++i) round();
        per.push_back(double(clk() - t0) / double(reps * sets));
    }
    std::vector<double> sorted = per;
    std::sort(sorted.begin(), sorted.end());
    const double ghz = tsc_ghz * double(rdpru(1) - a0) / double(rdpru(0) - m0);
    emit(op, v4, n, sorted[sorted.size() / 2], ghz, reps * sets, per, double(__rdtsc() - w0) / (tsc_ghz * 1e9));
}

void point(int n) {
    operands o(n);
    const size_t N = size_t(n);
    auto A = [&](int s) { return o.a.data() + size_t(s) * N; };
    auto Bp = [&](int s) { return o.b.data() + size_t(s) * N; };
    auto Rp = [&](int s) { return o.r.data() + size_t(s) * 2 * N; };
    const sbn4::exec &e = g_reg.exec();
    for (int order = 0; order < 2; ++order) {
        const bool v4 = (order == 0) == (n & 1);
#if !ADDB_GMP
        if (!v4) continue;
#endif
        if (v4) {
            hot("add_n", true, n, [&] {
                limb c = 0;
                for (int s = 0; s < sets; ++s) c += av_add_n(Rp(s), A(s), Bp(s), long(N));
                g_sink = c;
            });
            hot("sub_n", true, n, [&] {
                limb c = 0;
                for (int s = 0; s < sets; ++s) c += av_sub_n(Rp(s), A(s), Bp(s), long(N));
                g_sink = c;
            });
            hot("mul", true, n, [&] {
                for (int s = 0; s < sets; ++s) av_mul(&e, Rp(s), A(s), long(N), Bp(s), long(N));
            });
            hot("sqr", true, n, [&] {
                for (int s = 0; s < sets; ++s) av_sqr(&e, Rp(s), A(s), long(N));
            });
        }
#if ADDB_GMP
        else {
            hot("add_n", false, n, [&] {
                limb c = 0;
                for (int s = 0; s < sets; ++s) c += ac_add_n(Rp(s), A(s), Bp(s), long(N));
                g_sink = c;
            });
            hot("sub_n", false, n, [&] {
                limb c = 0;
                for (int s = 0; s < sets; ++s) c += ac_sub_n(Rp(s), A(s), Bp(s), long(N));
                g_sink = c;
            });
            hot("mul", false, n, [&] {
                for (int s = 0; s < sets; ++s) ac_mul(Rp(s), A(s), long(N), Bp(s), long(N));
            });
            hot("sqr", false, n, [&] {
                for (int s = 0; s < sets; ++s) ac_sqr(Rp(s), A(s), long(N));
            });
        }
#endif
    }
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "time")) {
        std::fprintf(stderr, "usage: addbench time\n");
        return 2;
    }
    if (const char *v = getenv("SAMPLES")) g_samples = std::max(1, atoi(v));
    if (const char *v = getenv("TMIN")) g_tmin = std::max(1.0, atof(v));
    const int nmax = std::max(1, atoi(env_or("NMAX", "16")));
    {
        sbn4::region_options o;
        o.bytes = uint64_t(1) << 26;
        if (!g_reg.create(o).ok()) return 5;
    }
    calib_tsc();
    std::printf("{\"t\":\"run\",\"bench\":\"v4add\",\"harness\":\"v4-addbench-1\",\"timer\":\"aperf\",\"dims\":[\"n\"],"
                "\"units\":{\"ns\":\"ns\",\"cyc\":\"cyc\"},\"modes\":{\"hot\":\"back-to-back calls over 16 operand sets of n "
                "limbs (mul, sqr: n x n through the public one calls on the region; add_n, sub_n: the word kernels), "
                "APERF cycles per call, the median of %d batches\"}}\n", g_samples);
    for (int n = 1; n <= nmax; ++n) point(n);
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
