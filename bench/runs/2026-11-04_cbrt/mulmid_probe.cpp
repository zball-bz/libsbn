// The residual shape (2H + 3) x H: full product, mulmid_u52, mulmid_basecase, mulhigh(H) (README section 3).
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
extern "C" void sbn4_fp_full(uint64_t *z, const uint64_t *a, int64_t an, const uint64_t *b, int64_t bn) noexcept;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
int main(int argc, char **argv) {
    std::vector<uint64_t> a(2048, 0x9e3779b97f4a7c15ull), b(2048, 0xdeadbeefcafef00dull), r(4096);
    for (size_t i = 0; i < a.size(); ++i) { a[i] *= i + 1; b[i] ^= a[i] >> 3; }
    std::printf("%5s %10s %10s %10s %10s\n", "H", "full", "mulmid52", "midbase", "mulhigh H");
    for (int ci = 1; ci < argc; ++ci) {
        const size_t H = size_t(atol(argv[ci])), an = 2 * H + 3, bn = H;
        const double t0 = best([&] { asm volatile("" ::: "memory"); sbn4_fp_full(r.data(), a.data(), 2 * H, b.data(), H); });
        const double t1 = sbn4::core::mulmid_u52_supported(an, bn) ? best([&] { asm volatile("" ::: "memory"); sbn4::core::mulmid_u52(r.data(), a.data(), an, b.data(), bn); }) : -1;
        const double t2 = best([&] { asm volatile("" ::: "memory"); sbn4::core::mulmid_basecase(r.data(), a.data(), an, b.data(), bn); });
        const double t3 = best([&] { asm volatile("" ::: "memory"); sbn4::core::mulhigh(r.data(), a.data(), b.data(), H); });
        std::printf("%5zu %10.1f %10.1f %10.1f %10.1f\n", H, t0, t1, t2, t3);
    }
}
