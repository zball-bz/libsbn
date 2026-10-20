// Cost of one route decision with the default tuning tables (plan/tuning.hpp), on CPU 12 under bh.
//   lookup.lat     tune_lookup, each total depending on the previous result (latency), totals
//                  log-uniform in [256, 2^18] from a table of 4096 (the interval walk mispredicts)
//   lookup.tput    the same totals, independent lookups (throughput)
//   lookup.fixed   one total over and over (every branch predicted), dependent
//   bsearch.lat    for comparison: a branchy binary search over the same interval bounds, dependent
//   route.lat      plan::route_mul (S-tier test, short-side bound, lookup) on random shapes
//                  an in [246, 2^17] log-uniform, bn in [1, an] log-uniform, dependent
//   clock          the core clock (a chain of dependent adds), GHz
// Median of 9 samples of 2^20 decisions; ns per decision. NDJSON for bh run.
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

namespace {
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
uint64_t s = 0x9e3779b97f4a7c15ull;
uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
double unit() { return double(next() >> 11) * 0x1p-53; }

constexpr size_t N = 4096, M = 4095, ITER = size_t(1) << 20;
std::vector<uint64_t> T(N), A(N), Bv(N);
const sbn4::plan::tune_route &R = sbn4::plan::default_tuning().mul;

__attribute__((noinline)) uint64_t lat() {
    uint64_t d = 0;
    for (size_t i = 0; i < ITER; ++i) d = sbn4::plan::tune_lookup(R, T[(i + d) & M]).nfull & 1;
    return d;
}
__attribute__((noinline)) uint64_t tput() {
    uint64_t sum = 0;
    for (size_t i = 0; i < ITER; ++i) sum += sbn4::plan::tune_lookup(R, T[i & M]).nfull;
    return sum;
}
__attribute__((noinline)) uint64_t fixed() {
    uint64_t d = 0;
    for (size_t i = 0; i < ITER; ++i) d = sbn4::plan::tune_lookup(R, 40000 + d).nfull & 1;
    return d;
}
__attribute__((noinline)) uint64_t bsearch_lat() {
    uint64_t d = 0;
    for (size_t i = 0; i < ITER; ++i) {
        const uint64_t t = T[(i + d) & M];
        uint32_t lo = 0, hi = R.count - 1;   // first interval whose bound reaches t
        while (lo < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (R.last[mid] >= t) hi = mid;
            else lo = mid + 1;
        }
        d = R.entry[lo].nfull & 1;
    }
    return d;
}
__attribute__((noinline)) uint64_t route_lat() {
    uint64_t d = 0;
    for (size_t i = 0; i < ITER; ++i) {
        const size_t j = (i + d) & M;
        d = uint64_t(sbn4::plan::route_mul(A[j], Bv[j], false)) & 1;
    }
    return d;
}
double ghz() {
    uint64_t x = 0;
    const double t0 = now_ns();
    for (int i = 0; i < 200000; ++i) asm volatile(".rept 200\n\taddq $1, %0\n\t.endr" : "+r"(x));
    return 200.0 * 200000 / (now_ns() - t0);
}
template <class F> void point(const char *name, F f) {
    std::vector<double> reps;
    volatile uint64_t sink = 0;
    sink = sink + f();
    for (int r = 0; r < 9; ++r) {
        const double t0 = now_ns();
        sink = sink + f();
        reps.push_back((now_ns() - t0) / double(ITER));
    }
    std::vector<double> s2 = reps;
    std::sort(s2.begin(), s2.end());
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"hot\",\"a\":{\"op\":\"tunelookup\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                "\"x\":[0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                name, name, s2[4], ITER);
    for (int i = 0; i < 9; ++i) std::printf("%s%.4f", i ? "," : "", reps[size_t(i)]);
    std::printf("]}\n");
}
}  // namespace

int main() {
    for (size_t i = 0; i < N; ++i) {
        T[i] = uint64_t(256 * std::exp2(10 * unit()));
        A[i] = uint64_t(246 * std::exp2(std::log2(131072.0 / 246) * unit()));
        Bv[i] = std::max<uint64_t>(1, uint64_t(std::exp2(std::log2(double(A[i])) * unit())));
    }
    std::printf("{\"t\":\"run\",\"bench\":\"tunelookup\",\"harness\":\"v4-tunelookup-1\",\"dims\":[\"x\"],\"units\":{},"
                "\"modes\":{\"hot\":\"median of 9 samples of 2^20 decisions, ns per decision\"}}\n");
    const double g0 = ghz();
    point("lookup.lat", lat);
    point("lookup.tput", tput);
    point("lookup.fixed", fixed);
    point("bsearch.lat", bsearch_lat);
    point("route.lat", route_lat);
    const double g1 = ghz();
    std::printf("{\"t\":\"m\",\"s\":\"clock\",\"mode\":\"hot\",\"a\":{\"op\":\"clock\",\"lib\":\"cpu\",\"ver\":\"ghz\"},"
                "\"x\":[0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":1,\"reps\":[%.4f,%.4f]}\n", (g0 + g1) / 2, g0, g1);
    std::printf("{\"t\":\"end\"}\n");
}
