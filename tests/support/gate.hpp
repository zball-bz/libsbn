// SPDX-License-Identifier: LGPL-3.0-or-later
// Minimal gate framework: CHECK counts failures, finish() prints a summary line and
// the exit status. Gates must finish in 5 s (tools/build.py enforces the budget).
#pragma once
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define GATE_ASAN 1
#endif
#endif
#ifndef GATE_ASAN
#define GATE_ASAN 0
#endif
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GATE_TSAN 1
#endif
#endif
#ifndef GATE_TSAN
#define GATE_TSAN 0
#endif

namespace gate {

// Under AddressSanitizer, stack peaks and guard-page death tests are not meaningful
// (instrumented frames, the sanitizer's own SEGV handling); gates skip them there.
inline constexpr bool asan = GATE_ASAN;
// Under ThreadSanitizer every access is several times slower: gates over the budget there trim their cases.
inline constexpr bool tsan = GATE_TSAN;

inline uint64_t failures = 0, checks = 0;

inline double seconds() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9 * double(t.tv_nsec);
}

inline int finish(const char *name) {
    std::printf("%s: %llu checks, %llu failures\n", name, (unsigned long long)checks,
                (unsigned long long)failures);
    return failures ? 1 : 0;
}

// A deterministic generator (xoshiro256**), seeded per gate so failures reproduce.
struct rng {
    uint64_t s[4];
    explicit rng(uint64_t seed) {
        for (auto &x : s) {
            seed += 0x9e3779b97f4a7c15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            x = z ^ (z >> 31);
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t operator()() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    uint64_t below(uint64_t n) { return (*this)() % n; }
};

}  // namespace gate

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++::gate::checks;                                                             \
        if (!(cond)) {                                                                \
            ++::gate::failures;                                                       \
            if (::gate::failures <= 20)                                               \
                std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                             \
    } while (0)

#define CHECK_MSG(cond, ...)                                                          \
    do {                                                                              \
        ++::gate::checks;                                                             \
        if (!(cond)) {                                                                \
            ++::gate::failures;                                                       \
            if (::gate::failures <= 20) {                                             \
                std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);  \
                std::fprintf(stderr, __VA_ARGS__);                                    \
                std::fputc('\n', stderr);                                             \
            }                                                                         \
        }                                                                             \
    } while (0)

extern "C" void allocation_watch_start();
extern "C" uint64_t allocation_watch_stop();

namespace gate {
// f() with the allocation watch on (contract 01: the core and planned layers never allocate or map); its result. The
// gate links the allocation_watch support (config/tests.json).
template <class F> inline auto watched(F &&f, const char *what) {
    allocation_watch_start();
    if constexpr (std::is_void_v<decltype(f())>) {
        f();
        const uint64_t n = allocation_watch_stop();
        CHECK_MSG(n == 0, "%s: %llu allocation calls", what, (unsigned long long)n);
    } else {
        auto r = f();
        const uint64_t n = allocation_watch_stop();
        CHECK_MSG(n == 0, "%s: %llu allocation calls", what, (unsigned long long)n);
        return r;
    }
}
}  // namespace gate
