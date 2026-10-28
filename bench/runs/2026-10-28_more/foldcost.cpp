// Feasibility of folded chunks in the cost-planned blocked PQ16 product (owner 2026-10-28, "你把这三个都做了吧": the
// folded chunks as candidates): per admitted shape with a fold range, at bn = ring / 6 and ring / 3, the blocked loop
// (tables, b's forward, q applications each added at its offset: plan/mul.cpp blocked_run) with chunks at 31/32 of the
// direct capacity and folded ones (total L + k, k = L/64 .. L/8: the ring's product, the low k limbs by mullo,
// fold_bnm1), at 2 and 6 chunks: A = (T6 - T2) / 4, F = T2 - 2 A; and mullo(c, bn, k) alone. The model: A(k) = A(direct)
// + mullo(k).
// usage: foldcost R [first_shape [last_shape]]
#include "core/pq16.hpp"
#include "gen/pq16_envelope.hpp"
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "plan/spectrum.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using core::limb;

static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static unsigned R = 5;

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
    if (argc < 2) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    R = std::min(31u, unsigned(std::atoi(argv[1])));
    const unsigned s0 = argc > 2 ? unsigned(std::atoi(argv[2])) : 0, s1 = argc > 3 ? unsigned(std::atoi(argv[3])) : 1000;
    region reg;
    region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    tuning W = default_tuning();
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    W.bcost = {};
    const size_t amax = size_t(1) << 21, bmax = size_t(1) << 17;
    std::vector<limb> A(amax), B(bmax), Rr(amax + bmax + 64);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    std::printf("i\tL\tnfull\tradix\tbits\tbal\tlo\thi\tbn\tk\tc\tT2\tT6\tA\tF\tM\n");
    for (unsigned si = s0; si < gen::pq16_envelope_count && si <= s1; ++si) {
        const auto &g = gen::pq16_envelope_worst[si];
        const core::pq16_shape s{g.nfull, g.branch, g.radix, false, core::pq16::Recipe(g.recipe), g.bits, g.balanced};
        const uint64_t L = core::pq16_ring_limbs(s);
        uint64_t lo = 0, hi = 0;
        if (!core::pq16_fold_range(s, lo, hi)) continue;
        for (uint64_t div : {6u, 3u}) {
            const uint64_t bn = L / div;
            const uint64_t u = core::pq16_linear_capacity(s, bn);
            if (!u || bn < 8) continue;
            for (int kk = -1; kk < 4; ++kk) {
                const uint64_t k = kk < 0 ? 0 : L / (64 >> kk);
                const uint64_t c = kk < 0 ? u - u / 32 : L + k - bn;
                if (kk >= 0 && (L + k > hi || k < 1 || k > L / 8 || c > L)) continue;
                if (6 * c > amax) continue;
                const spectrum_use uses[2] = {{c, bn, spectrum_mode::linear}, {c - 1, bn, spectrum_mode::linear}};
                spectrum_plan sp;
                if (!spectrum_query_on(s, uses, 2, sp, W, 1).ok() || (kk >= 0) != (sp.folds != 0)) continue;
                double T[2];
                for (unsigned qi = 0; qi < 2; ++qi) {
                    const size_t q = qi ? 6 : 2, an = q * c;
                    T[qi] = timed([&] {
                        frame_scope scope(e.stack);
                        const void *tab = spectrum_tables(sp, e.stack);
                        void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
                        spectrum_forward(sp, tab, e, spec, B.data(), bn);
                        limb *S = e.stack.take<limb>(bn);
                        size_t at = 0;
                        for (size_t i = 0; i < q; ++i) {
                            if (i) std::memcpy(S, Rr.data() + at, bn * sizeof(limb));
                            spectrum_apply(sp, tab, e, Rr.data() + at, A.data() + at, c, spec, B.data(), bn,
                                           spectrum_mode::linear, W);
                            if (i) {
                                const limb cy = core::add_n(Rr.data() + at, Rr.data() + at, S, bn);
                                if (cy) core::add_1(Rr.data() + at + bn, c, cy);
                            }
                            at += c;
                        }
                        (void)an;
                    });
                }
                const double Ac = (T[1] - T[0]) / 4, F = T[0] - 2 * Ac;
                double M = 0;
                if (k) M = timed([&] { mullo(e, Rr.data(), A.data(), c, B.data(), bn, k, W); });
                std::printf("%u\t%llu\t%u\t%u\t%u\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\n", si,
                            (unsigned long long)L, g.nfull, g.radix, unsigned(g.bits), int(g.balanced),
                            (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)bn,
                            (unsigned long long)k, (unsigned long long)c, T[0], T[1], Ac, F, M);
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
