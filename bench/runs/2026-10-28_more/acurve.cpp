// A shape's chunk cost against the short side (owner 2026-10-28, the direct chunks' bias): per bn, the blocked loop on
// the shape (mul_blocked_on, the tuner's timing) with chunks at 31/32 of the capacity at 2 and 6 chunks: A = (T6 - T2) / 4,
// F = T2 - 2 A, as tune costs takes them at bn = ring / 6.
// usage: acurve R nfull bits radix balanced bn ...   (bn < 0: -pad, the stack's take before the loop for the next bn's)
#include "core/pq16.hpp"
#include "gen/pq16_envelope.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using core::limb;

static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static unsigned R = 7;
template <class F> double timed(F &&call) {
    call();
    double t0 = now();
    call();
    const size_t k = std::max<size_t>(1, size_t(1e5 / std::max(now() - t0, 1.0)));
    double v[32];
    for (unsigned r = 0; r < R; ++r) {
        call();
        t0 = now();
        for (size_t i = 0; i < k; ++i) call();
        v[r] = (now() - t0) / double(k);
    }
    std::sort(v, v + R);
    return v[R / 2];
}

int main(int argc, char **argv) {
    if (argc < 7) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    R = unsigned(std::atoi(argv[1]));
    const unsigned nf = unsigned(std::atoi(argv[2])), bits = unsigned(std::atoi(argv[3])), radix = unsigned(std::atoi(argv[4]));
    const bool bal = std::atoi(argv[5]) != 0;
    int si = -1;
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &g = gen::pq16_envelope_worst[i];
        if (g.nfull == nf && g.bits == bits && g.radix == radix && g.balanced == bal) si = int(i);
    }
    if (si < 0) return 3;
    const auto &g = gen::pq16_envelope_worst[si];
    const core::pq16_shape s{g.nfull, g.branch, g.radix, false, core::pq16::Recipe(g.recipe), g.bits, g.balanced};
    region reg;
    region_options o;
    o.bytes = uint64_t(2) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    tuning W = default_tuning();
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    W.bcost = {};
    std::vector<limb> A(1 << 21), B(1 << 17), Rr((1 << 21) + (1 << 17));
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    std::printf("shape %d ring %zu\npad\tbn\tu\tc\tT2\tT6\tA\tF\tT8\n", si, core::pq16_ring_limbs(s));
    size_t pad = 0;
    for (int i = 6; i < argc; ++i) {
        if (argv[i][0] == '-') {
            pad = std::strtoull(argv[i] + 1, nullptr, 10);
            continue;
        }
        frame_scope scope(e.stack);
        if (pad) e.stack.take(pad, 64);
        const size_t bn = std::strtoull(argv[i], nullptr, 10), u = core::pq16_linear_capacity(s, bn), c = u - u / 32;
        double t[3];
        const unsigned qs[3] = {2, 6, 8};
        for (int k = 0; k < 3; ++k)
            t[k] = timed([&] { (void)mul_blocked_on(e, Rr.data(), A.data(), qs[k] * c, B.data(), bn, s, qs[k], W); });
        const double Ac = (t[1] - t[0]) / 4;
        std::printf("%zu\t%zu\t%zu\t%zu\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\n", pad, bn, u, c, t[0], t[1], Ac, t[0] - 2 * Ac, t[2]);
    }
    return 0;
}
