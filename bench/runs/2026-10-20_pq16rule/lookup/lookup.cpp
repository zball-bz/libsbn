// Cost of one route decision with the default tuning tables (plan/tuning.hpp), on CPU 12 under bh:
// the route's u32 key table (format 3: prefix, groups of three scalar compares) against the u64
// vector query (format 2: 8 keys, one AVX-512 compare) and the format-1 lookup (a 16-class index,
// then a walk), both rebuilt here from the same intervals. Totals: 65536, log-uniform [256, 2^18].
//   *.lat    each total chosen by the previous result's tier (latency, unpredictable)
//   *.tput   independent lookups (throughput)
//   route.lat   plan::route_mul (S-tier test, short-side bound, query) on random shapes, an in
//               [246, 2^17] log-uniform, bn in [1, an] log-uniform, chained the same way
//   clock    the core clock (a chain of dependent adds), GHz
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

constexpr size_t N = 65536, M = N - 1, ITER = size_t(1) << 20;
std::vector<uint64_t> T(N), A(N), Bv(N);
const auto &K = sbn4::plan::default_tuning().mul.total;
std::vector<uint64_t> key64;
sbn4::plan::key_table<uint64_t, sbn4::plan::tune_entry> W;

// Format 1: 16 classes per octave, the first interval reaching the class, then a walk.
constexpr unsigned cls16(uint64_t t) { const unsigned e = 63 - unsigned(__builtin_clzll(t)); return 16 * e + unsigned((t >> (e - 4)) & 15); }
constexpr uint64_t cls16_first(unsigned c) { return uint64_t(16 + c % 16) << (c / 16 - 4); }
unsigned lo16, n16;
std::vector<uint16_t> idx16;
inline const sbn4::plan::tune_entry &old_lookup(uint64_t t) {
    const unsigned c = cls16(t);
    uint32_t i = c <= lo16 ? 0 : c - lo16 >= n16 ? idx16[n16 - 1] : idx16[c - lo16];
    while (K.key[i] < (t > UINT32_MAX ? UINT32_MAX : uint32_t(t))) ++i;
    return K.data[i];
}

__attribute__((noinline)) uint64_t old_lat() { uint64_t d = 0; for (size_t i = 0; i < ITER; ++i) d = old_lookup(T[(i + d) & M]).tier; return d; }
__attribute__((noinline)) uint64_t vec_lat() { uint64_t d = 0; for (size_t i = 0; i < ITER; ++i) d = sbn4::plan::query(W, T[(i + d) & M]).tier; return d; }
__attribute__((noinline)) uint64_t new_lat() { uint64_t d = 0; for (size_t i = 0; i < ITER; ++i) d = sbn4::plan::query(K, T[(i + d) & M]).tier; return d; }
__attribute__((noinline)) uint64_t old_tput() { uint64_t s2 = 0; for (size_t i = 0; i < ITER; ++i) s2 += old_lookup(T[i & M]).nfull; return s2; }
__attribute__((noinline)) uint64_t vec_tput() { uint64_t s2 = 0; for (size_t i = 0; i < ITER; ++i) s2 += sbn4::plan::query(W, T[i & M]).nfull; return s2; }
__attribute__((noinline)) uint64_t new_tput() { uint64_t s2 = 0; for (size_t i = 0; i < ITER; ++i) s2 += sbn4::plan::query(K, T[i & M]).nfull; return s2; }
__attribute__((noinline)) uint64_t route_lat() {
    uint64_t d = 0;
    for (size_t i = 0; i < ITER; ++i) {
        const size_t j = (i + d) & M;
        d = uint64_t(sbn4::plan::route_mul(A[j], Bv[j], false));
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
    for (uint32_t i = 0; i < K.count; ++i) key64.push_back(K.key[i] == UINT32_MAX ? UINT64_MAX : K.key[i]);
    key64.resize(K.count + sbn4::plan::key_pad<uint64_t>, UINT64_MAX);
    W = {K.offset, K.len, K.count, 8, 8, K.prefix, key64.data(), K.data};
    lo16 = cls16(256);
    n16 = cls16(K.key[K.count - 2]) - lo16 + 1;
    for (unsigned c = 0; c < n16; ++c) {
        uint16_t j = 0;
        while (K.key[j] < cls16_first(lo16 + c)) ++j;
        idx16.push_back(j);
    }
    for (size_t i = 0; i < N; ++i)   // both give the same entry
        if (&old_lookup(T[i]) != &sbn4::plan::query(K, T[i]) || &sbn4::plan::query(W, T[i]) != &sbn4::plan::query(K, T[i])) return 1;
    std::printf("{\"t\":\"run\",\"bench\":\"tunelookup\",\"harness\":\"v4-tunelookup-3\",\"dims\":[\"x\"],\"units\":{},"
                "\"modes\":{\"hot\":\"median of 9 samples of 2^20 decisions, ns per decision\"}}\n");
    const double g0 = ghz();
    point("old.lat", old_lat);
    point("vec64.lat", vec_lat);
    point("new.lat", new_lat);
    point("old.tput", old_tput);
    point("vec64.tput", vec_tput);
    point("new.tput", new_tput);
    point("route.lat", route_lat);
    const double g1 = ghz();
    std::printf("{\"t\":\"m\",\"s\":\"clock\",\"mode\":\"hot\",\"a\":{\"op\":\"clock\",\"lib\":\"cpu\",\"ver\":\"ghz\"},"
                "\"x\":[0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":1,\"reps\":[%.4f,%.4f]}\n", (g0 + g1) / 2, g0, g1);
    std::printf("{\"t\":\"end\"}\n");
}
