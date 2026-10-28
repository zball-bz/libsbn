// SPDX-License-Identifier: LGPL-3.0-or-later
// sqrt of a 1- / 2-limb x above the S range: the route (fp::sqrt) against fp::rsqrt at k + 2 (k + 1) limbs and x y.
#include "api/fp.hpp"
#include "core/word.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using sbn4::core::limb;
using namespace sbn4;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> double best(F f, int rounds) {
    f();
    size_t reps = 1;
    for (double t0 = now(); now() - t0 < 2e5; ++reps) f();
    double b = 1e300;
    for (int k = 0; k < rounds; ++k) { const double t0 = now(); for (size_t j = 0; j < reps; ++j) f(); b = std::min(b, (now() - t0) / double(reps)); }
    return b;
}
int main() {
    region reg;
    region_options o;
    o.bytes = uint64_t(8) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    std::vector<limb> Z((1 << 21) + 8), Y((1 << 21) + 8);
    const limb x1[1] = {10005}, x2[2] = {0x123456789abcdefull, 0x2715};
    for (int64_t k : {520, 544, 576, 608, 640, 672, 704, 736, 768, 900, 1019, 1020}) {
        std::printf("%8lld:", (long long)k);
        for (int nx : {1, 2}) {
            const fp::fx x{nx == 1 ? x1 : x2, 1, uint64_t(nx)};
            const int64_t leps = 64 * (((x.e + 1) >> 1) - k) + 2, L2 = (leps - 2) >> 6, ly = 64 * (L2 - x.e) + 1;
            fp::fxr out;
            const int rounds = k >= 262144 ? 3 : 7;
            const double ts = best([&] { if (!fp::sqrt(e, out, Z.data(), x, leps).ok()) std::abort(); }, rounds);
            const double tq = best([&] {
                fp::fxr y;
                if (!fp::rsqrt(e, y, Y.data(), x, ly).ok()) std::abort();
                const size_t ny = size_t(fp::len(y.ns));
                Z[ny] = core::mul_1(Z.data(), Y.data(), ny, x.d[0]);
                if (nx == 2) Z[ny + 1] = sbn4_addmul_1(Z.data() + 1, Y.data(), long(ny), x.d[1]);
            }, rounds);
            std::printf("  x %d limb: sqrt %10.1f us, x rsqrt %10.1f us, %.3f", nx, ts / 1e3, tq / 1e3, tq / ts);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
}
