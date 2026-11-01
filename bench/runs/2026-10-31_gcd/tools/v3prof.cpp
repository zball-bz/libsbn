// scratch: v3 phase metrics, the same binning as gcdprof
#include "gcd/internal.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
using namespace sbn::v3::gcd;
static uint64_t seed = 0x51ed27a1;
static uint64_t rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static uint64_t clk() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static const char *names[] = {"leaf", "adjust", "cyclic", "compose", "middle", "finish"};
int main(int argc, char **argv) {
    const size_t N = strtoull(argv[1], 0, 0);
    const unsigned R = argc > 2 ? atoi(argv[2]) : 1;
    std::vector<uint64_t> a(N), b(N), g(N + 4);
    sbn3_gcd_info info{};
    policy_query(N, N, 1, info);
    std::vector<uint8_t> work(info.scratch_bytes + 4096);
    void *w = (void *)((uintptr_t(work.data()) + 4095) & ~uintptr_t(4095));
    const Policy pol = default_policy(1, false);
    Metrics m{};
    double total = 0;
    for (unsigned r = 0; r < R + 1; ++r) {
        for (size_t i = 0; i < N; ++i) a[i] = rnd(), b[i] = rnd();
        a[N - 1] |= uint64_t(1) << 63, b[N - 1] |= uint64_t(1) << 63;
        m = Metrics{};
        m.clock = r ? clk : nullptr;
        Metrics mm{}; mm.clock = clk;
        const uint64_t s = clk();
        policy_gcd(g.data(), Span{a.data(), N}, Span{b.data(), N}, w, info.scratch_bytes, pol, r ? &mm : nullptr, nullptr);
        if (r) { total += clk() - s; for (unsigned p = 0; p < 6; ++p) for (unsigned k = 0; k < 21; ++k) { static uint64_t T[6][21], C[6][21]; T[p][k] += mm.phase_ns[p][k]; C[p][k] += mm.phase_calls[p][k];
            if (r == R) { m.phase_ns[p][k] = T[p][k]; m.phase_calls[p][k] = C[p][k]; } } }
    }
    std::printf("v3 N=%zu total %.2f ms/call, quote %.1f MB\n", N, total / R / 1e6, info.scratch_bytes / 1e6);
    std::printf("%-7s", "bin");
    for (auto n : names) std::printf("%16s", n);
    std::printf("\n");
    double col[6] = {};
    for (unsigned k = 0; k < 21; ++k) {
        bool any = false;
        for (unsigned p = 0; p < 6; ++p) any |= m.phase_calls[p][k] != 0;
        if (!any) continue;
        std::printf("2^%-5u", k);
        for (unsigned p = 0; p < 6; ++p) {
            const double ms = m.phase_ns[p][k] / 1e6 / R; col[p] += ms;
            const uint64_t c = m.phase_calls[p][k] / R;
            if (c) std::printf(" %7.2f(%6llu)", ms, (unsigned long long)c); else std::printf(" %15s", "-");
        }
        std::printf("\n");
    }
    std::printf("%-7s", "sum");
    double all = 0;
    for (unsigned p = 0; p < 6; ++p) std::printf(" %15.2f", col[p]), all += col[p];
    std::printf("  = %.2f\n", all);
}
