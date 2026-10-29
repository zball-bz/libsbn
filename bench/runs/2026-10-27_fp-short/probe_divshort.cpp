// SPDX-License-Identifier: LGPL-3.0-or-later
// div_short ns per quotient limb: the dividend's limbs (serial) and the zero tail (chained), one and two limbs.
#include "core/div_short.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using sbn4::core::limb;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    uint64_t x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { return x ^= x << 13, x ^= x >> 7, x ^= x << 17, x; };
    std::vector<limb> n(1 << 20), q((1 << 20) + 8);
    for (auto &v : n) v = rnd();
    const limb d1[1] = {10005}, d2[2] = {0x123456789abcdefull, 0x2715};
    for (size_t m : {256u, 4096u, 65536u, 1u << 20}) {
        std::printf("%8zu:", m);
        for (int dn : {1, 2})
            for (int tail : {0, 1}) {
                const limb *d = dn == 1 ? d1 : d2;
                auto f = [&] { limb r[2] = {0, 0}; sbn4::core::div_short(q.data(), r, tail ? nullptr : n.data(), tail ? 0 : m, tail ? m : 0, d, size_t(dn)); };
                f();
                size_t reps = 1;
                for (double t0 = now(); now() - t0 < 1e6; ++reps) f();
                double best = 1e300;
                for (int k = 0; k < 7; ++k) { const double t0 = now(); for (size_t j = 0; j < reps; ++j) f(); best = std::min(best, (now() - t0) / double(reps)); }
                std::printf("  d%d %s %.3f ns/limb", dn, tail ? "tail" : "data", best / double(m));
            }
        std::printf("\n");
    }
}
