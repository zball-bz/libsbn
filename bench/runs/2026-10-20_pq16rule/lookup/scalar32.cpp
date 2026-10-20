// Scalar u32-key lookups against the u64 vector query (owner 2026-10-20), on CPU 12 under bh.
// Written against format 2 (27e0bc1: K.key is u64); bh run 7fe15a94. Format 3 took blk3.
// Same intervals (the default mul table by total), same 8-classes-per-octave prefix index; keys
// as u32 (UINT32_MAX = the open end, 3 padding keys). Totals: 65536, log-uniform [256, 2^18].
//   vec64     plan::query: 8 u64 keys at the prefix, one AVX-512 compare, popcount
//   walk      while (key[i] < k) ++i            (branchy: predicted exits are free, misses cost)
//   blk3      n = 3 compares summed; i += n; loop while n == 3
//   blk4      the same with 4 compares
//   fix4      4 compares, no loop (needs at most 3 keys in a class: true for this table)
// *.lat: each total chosen by the previous result's tier; *.tput: independent.
#include "plan/tuning.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

namespace {
double now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * double(t.tv_sec) + double(t.tv_nsec); }
uint64_t s = 0x9e3779b97f4a7c15ull;
uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
double unit() { return double(next() >> 11) * 0x1p-53; }
constexpr size_t N = 65536, M = N - 1, ITER = size_t(1) << 20;
std::vector<uint64_t> T(N);
const auto &K = sbn4::plan::default_tuning().mul.total;
std::vector<uint32_t> key32;
std::vector<uint16_t> pre;
unsigned off, len;

inline unsigned cls(uint64_t k) {
    unsigned c = sbn4::plan::key_class(k);
    return c < off ? 0 : c - off >= len ? len - 1 : c - off;
}
inline uint32_t walk(uint64_t k64) {
    const uint32_t k = uint32_t(std::min<uint64_t>(k64, UINT32_MAX));
    uint32_t i = pre[cls(k64)];
    while (key32[i] < k) ++i;
    return i;
}
inline uint32_t blk3(uint64_t k64) {
    const uint32_t k = uint32_t(std::min<uint64_t>(k64, UINT32_MAX));
    const uint32_t *q = key32.data();
    uint32_t i = pre[cls(k64)];
    for (;;) {
        const uint32_t n = uint32_t(q[i] < k) + uint32_t(q[i + 1] < k) + uint32_t(q[i + 2] < k);
        i += n;
        if (n < 3) return i;
    }
}
inline uint32_t blk4(uint64_t k64) {
    const uint32_t k = uint32_t(std::min<uint64_t>(k64, UINT32_MAX));
    const uint32_t *q = key32.data();
    uint32_t i = pre[cls(k64)];
    for (;;) {
        const uint32_t n = (uint32_t(q[i] < k) + uint32_t(q[i + 1] < k)) + (uint32_t(q[i + 2] < k) + uint32_t(q[i + 3] < k));
        i += n;
        if (n < 4) return i;
    }
}
inline uint32_t fix4(uint64_t k64) {
    const uint32_t k = uint32_t(std::min<uint64_t>(k64, UINT32_MAX));
    const uint32_t *q = key32.data();
    const uint32_t i = pre[cls(k64)];
    return i + (uint32_t(q[i] < k) + uint32_t(q[i + 1] < k)) + (uint32_t(q[i + 2] < k) + uint32_t(q[i + 3] < k));
}
inline uint32_t vec64(uint64_t k) { return uint32_t(&sbn4::plan::query(K, k) - K.data); }

#define VARIANT(F)                                                                                                     \
    __attribute__((noinline)) uint64_t F##_lat() {                                                                     \
        uint64_t d = 0;                                                                                                \
        for (size_t i = 0; i < ITER; ++i) d = K.data[F(T[(i + d) & M])].tier;                                        \
        return d;                                                                                                      \
    }                                                                                                                  \
    __attribute__((noinline)) uint64_t F##_tput() {                                                                    \
        uint64_t s2 = 0;                                                                                               \
        for (size_t i = 0; i < ITER; ++i) s2 += K.data[F(T[i & M])].nfull;                                            \
        return s2;                                                                                                     \
    }
VARIANT(vec64) VARIANT(walk) VARIANT(blk3) VARIANT(blk4) VARIANT(fix4)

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
                "\"x\":[0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[", name, name, s2[4], ITER);
    for (int i = 0; i < 9; ++i) std::printf("%s%.4f", i ? "," : "", reps[size_t(i)]);
    std::printf("]}\n");
}
}  // namespace

int main() {
    for (size_t i = 0; i < N; ++i) T[i] = uint64_t(256 * std::exp2(10 * unit()));
    off = K.offset, len = K.len;
    pre.assign(K.prefix, K.prefix + K.len);
    for (unsigned i = 0; i < K.count; ++i) key32.push_back(K.key[i] == UINT64_MAX ? UINT32_MAX : uint32_t(K.key[i]));
    for (int i = 0; i < 3; ++i) key32.push_back(UINT32_MAX);
    for (size_t i = 0; i < N; ++i) {   // every variant gives the same interval
        const uint32_t v = vec64(T[i]);
        if (walk(T[i]) != v || blk3(T[i]) != v || blk4(T[i]) != v || fix4(T[i]) != v) return 1;
    }
    std::printf("{\"t\":\"run\",\"bench\":\"tunelookup32\",\"harness\":\"v4-tunelookup32-1\",\"dims\":[\"x\"],\"units\":{},"
                "\"modes\":{\"hot\":\"median of 9 samples of 2^20 lookups, ns per lookup\"}}\n");
    const double g0 = ghz();
    point("vec64.lat", vec64_lat); point("walk.lat", walk_lat); point("blk3.lat", blk3_lat); point("blk4.lat", blk4_lat); point("fix4.lat", fix4_lat);
    point("vec64.tput", vec64_tput); point("walk.tput", walk_tput); point("blk3.tput", blk3_tput); point("blk4.tput", blk4_tput); point("fix4.tput", fix4_tput);
    const double g1 = ghz();
    std::printf("{\"t\":\"m\",\"s\":\"clock\",\"mode\":\"hot\",\"a\":{\"op\":\"clock\",\"lib\":\"cpu\",\"ver\":\"ghz\"},"
                "\"x\":[0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":1,\"reps\":[%.4f,%.4f]}\n", (g0 + g1) / 2, g0, g1);
    std::printf("{\"t\":\"end\"}\n");
}
