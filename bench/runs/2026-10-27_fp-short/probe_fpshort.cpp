// SPDX-License-Identifier: LGPL-3.0-or-later
// The S kernels against the short paths for 1- and 2-limb operands at k = 2 .. 512 (same process, best of 7):
//   inv: sbn4_fp_inv vs core::div_short (B^(k+nb-1) / D); div (a of k limbs): sbn4_fp_div vs div_short over a's limbs;
//   div (a of 1 limb): the same over a zero tail; sqrt: sbn4_fp_sqrt(k) vs sbn4_fp_rsqrt(k + 2) + x y (mul_1).
#include "core/div_short.hpp"
#include "core/word.hpp"
#include "fp/kernel.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using sbn4::core::limb;
using namespace sbn4::fp;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> double best(F f) {
    f();
    size_t reps = 1;
    for (double t0 = now(); now() - t0 < 2e5; ++reps) f();
    double b = 1e300;
    for (int k = 0; k < 7; ++k) { const double t0 = now(); for (size_t j = 0; j < reps; ++j) f(); b = std::min(b, (now() - t0) / double(reps)); }
    return b;
}
int main() {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { return s ^= s << 13, s ^= s >> 7, s ^= s << 17, s; };
    std::vector<limb> A(1024), Z(2048), Y(2048);
    for (auto &v : A) v = rnd() | 1;
    A[1023] |= limb(1) << 63;
    const limb b1[1] = {10005}, b2[2] = {0x123456789abcdefull, 0x2715};
    std::printf("%5s | %-26s | %-26s | %-26s | %-26s | %-26s\n", "k", "inv 1 limb: S / short ns", "inv 2 limbs", "div a k limbs / b 1 limb",
                "div a 1 / b 1", "sqrt x 1 limb: S / rsqrt+mul");
    for (int64_t k : {2, 3, 4, 8, 16, 20, 24, 28, 32, 40, 48, 56, 64, 96, 128, 200, 384}) {
        std::printf("%5lld |", (long long)k);
        for (int nb : {1, 2}) {
            const fx b{nb == 1 ? b1 : b2, 1, uint64_t(nb)};
            const int64_t leps = 64 * (1 - b.e - k) + 2;
            const double ts = best([&] { (void)sbn4_fp_inv(Z.data(), &b, leps); });
            const double tq = best([&] { limb r[2] = {0, 0}; if (nb == 1) r[0] = 1; else r[1] = 1; sbn4::core::div_short(Z.data(), r, nullptr, 0, size_t(k), b.d, size_t(nb)); });
            std::printf(" %8.1f %8.1f %6.2f |", ts, tq, tq / ts);
        }
        {   // div: a = top k limbs of A (k limbs, e = 1), b 1 limb
            const fx a{A.data() + (1024 - k), 1, uint64_t(k)}, b{b1, 1, 1};
            const int64_t leps = 64 * (a.e - b.e + 1 - k) + 2;
            const double ts = best([&] { (void)sbn4_fp_div(Z.data(), &a, &b, leps); });
            const double tq = best([&] { limb r[2] = {0, 0}; sbn4::core::div_short(Z.data(), r, a.d, size_t(k), 0, b.d, 1); });
            std::printf(" %8.1f %8.1f %6.2f |", ts, tq, tq / ts);
        }
        {   // div: a 1 limb, b 1 limb
            const limb a1[1] = {0x1234567890abcdefull};
            const fx a{a1, 1, 1}, b{b1, 1, 1};
            const int64_t leps = 64 * (a.e - b.e + 1 - k) + 2;
            const double ts = best([&] { (void)sbn4_fp_div(Z.data(), &a, &b, leps); });
            const double tq = best([&] { limb r[2] = {0, 0}; sbn4::core::div_short(Z.data(), r, a.d, 1, size_t(k - 1), b.d, 1); });
            std::printf(" %8.1f %8.1f %6.2f |", ts, tq, tq / ts);
        }
        {   // sqrt x 1 limb: S kernel vs rsqrt at k + 2 and x y
            const fx x{b1, 1, 1};
            const int64_t leps = 64 * (((x.e + 1) >> 1) - k) + 2;
            const double ts = best([&] { (void)sbn4_fp_sqrt(Z.data(), &x, leps); });
            const int64_t L2 = (leps - 2) >> 6, ly = 64 * (L2 - x.e) + 1;
            const double tq = best([&] { const fxr y = sbn4_fp_rsqrt(Y.data(), &x, ly); Z[len(y.ns)] = sbn4::core::mul_1(Z.data(), Y.data(), size_t(len(y.ns)), b1[0]); });
            std::printf(" %8.1f %8.1f %6.2f\n", ts, tq, tq / ts);
        }
        std::fflush(stdout);
    }
}
