// probe: the middle product (2n-1) x n by the folded PQ16 rings that run it, the route's plan and mul n x n
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "gen/pq16_rest.hpp"
#include "plan/mulmid.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
using sbn4::core::limb;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) * 1e9 + double(t.tv_nsec); }
int main(int argc, char **argv) {
    sbn4::region reg; sbn4::region_options opt; opt.bytes = uint64_t(4) << 30;
    if (!reg.create(opt).ok()) return 2;
    for (int ai = 1; ai < argc; ++ai) {
        const size_t n = std::strtoull(argv[ai], nullptr, 10), an = 2 * n - 1, bn = n;
        std::vector<limb> a(an), b(bn), r(n + 8), p(an + bn);
        uint64_t x = 88172645463325252ull ^ n;
        for (auto &v : a) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
        for (auto &v : b) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
        auto t = [&](auto f) { f(); double best = 1e30; for (int k = 0; k < 9; ++k) { const double t0 = now(); f(); best = std::min(best, now() - t0); } return best / 1e3; };
        const double tm = t([&] { (void)sbn4::mulmid(reg.exec(), r.data(), a.data(), an, b.data(), bn); });
        const double tp = t([&] { (void)sbn4::mul(reg.exec(), p.data(), a.data(), bn, b.data(), bn); });
        sbn4::mulmid_plan q; (void)sbn4::plan::mulmid_query(an, bn, {}, q);
        std::printf("n %6zu: route %-22s %8.1f us  mul n x n %8.1f us (%.3f)", n, sbn4::plan::mulmid_algorithm_name(sbn4::plan::mulmid_describe(q).algorithm), tm, tp, tm / tp);
        double best = 1e30; unsigned bi = 0;
        for (unsigned i = 0; i < sbn4::gen::pq16_rest_count; ++i) {
            const auto &w = sbn4::gen::pq16_rest_worst[i];
            const sbn4::core::pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
            const sbn4::plan::mulmid_method m{sbn4::plan::mulmid_tier::pq16_fold, s, 0};
            sbn4::mulmid_plan f;
            if (!sbn4::plan::mulmid_query_method(an, bn, m, {}, f).ok()) continue;
            const double tf = t([&] { sbn4::plan::mulmid_execute(f, reg.exec(), r.data(), a.data(), b.data()); });
            if (tf < best) best = tf, bi = i;
        }
        if (best < 1e29) { const auto &w = sbn4::gen::pq16_rest_worst[bi]; std::printf(" | best fold ring %u (N %u M %u b%u%s) %8.1f us (%.3f)", w.ring, w.nfull, w.radix, w.bits, w.balanced ? "b" : "u", best, best / tp); }
        std::printf("\n");
    }
}
