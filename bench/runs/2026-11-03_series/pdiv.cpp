// The cancellation's exact divisions alone: the IFMA Hensel kernel of fffba2dc (one chain; mk_pdiv.sh extracts it into
// namespace core_old) against core::bdiv_q_u52_many on one, two and three dividends of one divisor, and the 64-bit
// series::cancel_div_many on one and three (its kernels by the divisor's length); ns a dividend limb (best of 7
// repetitions, each about 2 ms; the dividends random: the same instructions as exact ones).
// args: none
#include "core/bdiv.hpp"
#include "series/cancel.hpp"
#include <cstdio>
#include <ctime>
#include <vector>
namespace sbn4::core_old { void bdiv_q_u52(sbn4::core::limb *q, size_t h, const sbn4::core::limb *b, size_t bn) noexcept; }
using namespace sbn4; using core::limb;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rng = 88172645463325252ull;
static limb rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
template <class F> double best(F f, double limbs) {
    double b = 1e9;
    for (int r = 0; r < 7; ++r) {
        const double t0 = now();
        f();
        b = std::min(b, now() - t0);
    }
    return 1e9 * b / limbs;
}
int main() {
    printf("%5s %4s | %8s %8s %8s %8s | %8s %8s\n", "h", "bn", "old 1", "new 1", "new 2", "new 3", "many 1", "many 3");
    for (size_t bn : {1, 2, 4, 8, 16, 32})
        for (size_t h : {12, 24, 64, 256}) {
            if (h < bn) continue;
            const size_t reps = std::max<size_t>(1, 2000000 / (h * 3));
            std::vector<limb> b(bn), a(3 * h * 64), w(3 * h * 64);
            for (auto &x : b) x = rnd();
            b[0] |= 1;
            for (auto &x : a) x = rnd() | 1;   // (no zero top limb: the trims stop at once)
            const double L = double(reps) * h * 3;
            auto run1 = [&](auto fn) {
                return best([&] {
                    for (size_t r = 0; r < reps; ++r) {
                        limb *p = w.data() + (r % 64) * 3 * h;
                        for (int j = 0; j < 3; ++j) fn(p + j * h);
                    }
                }, L);
            };
            w = a;
            const double o1 = run1([&](limb *p) { core_old::bdiv_q_u52(p, h, b.data(), bn); });
            const double n1 = run1([&](limb *p) { core::bdiv_q_u52(p, h, b.data(), bn); });
            const double n2 = best([&] {
                for (size_t r = 0; r < reps; ++r) {
                    limb *p = w.data() + (r % 64) * 3 * h;
                    limb *q[2] = {p, p + h};
                    const size_t hs[2] = {h, h};
                    core::bdiv_q_u52_many(q, hs, 2, b.data(), bn);
                    core::bdiv_q_u52(p + 2 * h, h, b.data(), bn);
                }
            }, L);
            const double n3 = best([&] {
                for (size_t r = 0; r < reps; ++r) {
                    limb *p = w.data() + (r % 64) * 3 * h;
                    limb *q[3] = {p, p + h, p + 2 * h};
                    const size_t hs[3] = {h, h, h};
                    core::bdiv_q_u52_many(q, hs, 3, b.data(), bn);
                }
            }, L);
            // cancel_div_many (bn 1: the 64-bit divexact; 2 .. cancel_small_bn: the 64-bit register window; else IFMA)
            const double d1 = best([&] {
                for (size_t r = 0; r < reps; ++r) {
                    limb *p = w.data() + (r % 64) * 3 * h;
                    for (int j = 0; j < 3; ++j) {
                        limb *q[1] = {p + j * h};
                        uint64_t n[1] = {h};
                        series::cancel_div_many(q, n, 1, b.data(), bn);
                    }
                }
            }, L);
            const double d3 = best([&] {
                for (size_t r = 0; r < reps; ++r) {
                    limb *p = w.data() + (r % 64) * 3 * h;
                    limb *q[3] = {p, p + h, p + 2 * h};
                    uint64_t n[3] = {h, h, h};
                    series::cancel_div_many(q, n, 3, b.data(), bn);
                }
            }, L);
            printf("%5zu %4zu | %8.3f %8.3f %8.3f %8.3f | %8.3f %8.3f\n", h, bn, o1, n1, n2, n3, d1, d3);
        }
}
