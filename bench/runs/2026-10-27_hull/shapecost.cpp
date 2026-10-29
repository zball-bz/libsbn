// Feasibility of a cost-composed blocked PQ16 planner (owner 2026-10-27: per-shape measured costs, the hull tangent and
// the wedge): per test shape an x bn, every admitted PQ16 shape whose ring holds the evened chunks (q = ceil(an / (L -
// bn)), then q + 1), timed as the blocked loop runs it (tables, b's forward, q applications each with the previous
// chunk's top added back: plan/mul.cpp blocked_run), and its parts timed alone: F = tables + b's forward, A(c) = one
// application of c limbs (with its carry), at the evened chunk and at the full chunk L - bn; the prediction F + sum A.
// Also the library's route (mul_fresh, the default tables) and the route by the total (the tables without the
// unbalanced routes). One process, the tuner's protocol per timing (a sample calibrated to 100 us, an untimed call
// before each, median of R rounds), CPU 3.
// usage: shapecost R an:bn ...
// prints per test, then per shape: L q c  T(direct)  P(predicted)  P/T  A(c) A(full)  F
#include "core/pq16.hpp"
#include "gen/pq16_envelope.hpp"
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
    if (argc < 3) {
        std::fprintf(stderr, "usage: shapecost R an:bn ...\n");
        return 2;
    }
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    R = std::min(31u, unsigned(std::atoi(argv[1])));
    region reg;
    region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 1;
    const exec e = reg.exec();
    const tuning &D = default_tuning();
    tuning W = D;
    W.unbal = {};
    for (auto &w : W.unbal_w) w = {};
    W.bcost = {};   // (the cost planner too: the route by the total)
    const size_t amax = size_t(1) << 21, bmax = size_t(1) << 17;
    std::vector<limb> A(amax), B(bmax), Rr(amax + bmax + 64);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : A) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    for (auto &v : B) x ^= x << 13, x ^= x >> 7, x ^= x << 17, v = x;
    // the longest chunk the shape runs directly beside bn (its digit capacity: 98.7-99.6 % of the ring at 16 bits)
    auto capacity = [&](core::pq16_shape s, uint64_t L, uint64_t bn) -> uint64_t {
        uint64_t lo = 0, hi = L > bn ? L - bn : 0;
        while (lo < hi) {
            const uint64_t mid = (lo + hi + 1) / 2;
            uint64_t def = 0;
            if (spectrum_admits(s, spectrum_use{mid, bn, spectrum_mode::linear}, def) && !def) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    // per shape, its costs at a reference short side bn_ref = L / 6 (c its capacity there): the table a planner holds
    std::vector<double> Aref(gen::pq16_envelope_count, -1), Fref(gen::pq16_envelope_count, -1);
    auto reference = [&](unsigned si, core::pq16_shape s, uint64_t L) {
        if (Aref[si] >= 0) return;
        Aref[si] = Fref[si] = 0;
        const size_t br = L / 6, c = capacity(s, L, br);
        if (c < br) return;
        const spectrum_use u[1] = {{c, br, spectrum_mode::linear}};
        spectrum_plan sp;
        if (!spectrum_query_on(s, u, 1, sp, D, 1).ok() || sp.folds) return;
        Fref[si] = timed([&] {
            frame_scope scope(e.stack);
            const void *tab = spectrum_tables(sp, e.stack);
            void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
            spectrum_forward(sp, tab, e, spec, B.data(), br);
        });
        frame_scope scope(e.stack);
        const void *tab = spectrum_tables(sp, e.stack);
        void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
        spectrum_forward(sp, tab, e, spec, B.data(), br);
        limb *S = e.stack.take<limb>(br);
        Aref[si] = timed([&] {
            std::memcpy(S, Rr.data() + c, br * sizeof(limb));
            spectrum_apply(sp, tab, e, Rr.data() + br, A.data() + br, c, spec, B.data(), br, spectrum_mode::linear, D);
            const limb cy = core::add_n(Rr.data() + br, Rr.data() + br, S, br);
            if (cy) core::add_1(Rr.data() + 2 * br, c, cy);
        });
    };
    std::printf("an\tbn\tL\tq\tc\tT\tP\tPT\tAc\tAfull\tF\tnfull\tradix\tbits\tAref\tFref\n");
    for (int ai = 2; ai < argc; ++ai) {
        size_t an = 0, bn = 0;
        if (std::sscanf(argv[ai], "%zu:%zu", &an, &bn) != 2 || an > amax || bn > bmax || an < 2 * bn) continue;
        const double tlib = timed([&] { (void)mul_fresh(e, Rr.data(), A.data(), an, B.data(), bn, false, D); });
        const double tw = timed([&] { (void)mul_fresh(e, Rr.data(), A.data(), an, B.data(), bn, false, W); });
        mul_plan lp;
        (void)mul_query(an, bn, false, {}, lp, D);
        std::printf("# %zu x %zu: library %.0f ns (tier %u, chunk %llu, ring %zu), by the total %.0f ns\n", an, bn, tlib,
                    unsigned(lp.tier), (unsigned long long)lp.chunk,
                    lp.nfull ? core::pq16_ring_limbs(plan_shape(lp)) : size_t(0), tw);
        std::fflush(stdout);
        for (unsigned si = 0; si < gen::pq16_envelope_count; ++si) {
            const auto &g = gen::pq16_envelope_worst[si];
            const core::pq16_shape s{g.nfull, g.branch, g.radix, false, core::pq16::Recipe(g.recipe), g.bits, g.balanced};
            const uint64_t L = core::pq16_ring_limbs(s);
            if (L <= bn + bn / 2 || L > 16 * bn) continue;
            const uint64_t u = capacity(s, L, bn);
            if (u < bn / 2) continue;
            for (size_t extra = 0; extra < 2; ++extra) {
                const size_t q = (an + u - 1) / u + extra;
                if (q < 2) continue;
                const size_t c = (an + q - 1) / q, d = q * c - an;
                const spectrum_use uses[2] = {{c, bn, spectrum_mode::linear}, {c - 1, bn, spectrum_mode::linear}};
                spectrum_plan sp;
                if (!spectrum_query_on(s, uses, 2, sp, D, 1).ok() || sp.folds) continue;
                // the direct loop (plan/mul.cpp blocked_run, serial PQ16)
                auto loop = [&] {
                    frame_scope scope(e.stack);
                    const void *tab = spectrum_tables(sp, e.stack);
                    void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
                    spectrum_forward(sp, tab, e, spec, B.data(), bn);
                    limb *S = e.stack.take<limb>(bn);
                    size_t at = 0;
                    for (size_t i = 0; i < q; ++i) {
                        const size_t len = i < q - d ? c : c - 1;
                        if (i) std::memcpy(S, Rr.data() + at, bn * sizeof(limb));
                        spectrum_apply(sp, tab, e, Rr.data() + at, A.data() + at, len, spec, B.data(), bn, spectrum_mode::linear, D);
                        if (i) {
                            const limb cy = core::add_n(Rr.data() + at, Rr.data() + at, S, bn);
                            if (cy) core::add_1(Rr.data() + at + bn, len, cy);
                        }
                        at += len;
                    }
                };
                const double T = timed(loop);
                // the parts: F (tables + forward), A(c) and A(L - bn) (one application with its carry), timed alone
                const double F = timed([&] {
                    frame_scope scope(e.stack);
                    const void *tab = spectrum_tables(sp, e.stack);
                    void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
                    spectrum_forward(sp, tab, e, spec, B.data(), bn);
                });
                double Ac = 0, Af = 0;
                {
                    frame_scope scope(e.stack);
                    const void *tab = spectrum_tables(sp, e.stack);
                    void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
                    spectrum_forward(sp, tab, e, spec, B.data(), bn);
                    limb *S = e.stack.take<limb>(bn);
                    auto app = [&](size_t len) {
                        std::memcpy(S, Rr.data() + len, bn * sizeof(limb));
                        spectrum_apply(sp, tab, e, Rr.data() + bn, A.data() + bn, len, spec, B.data(), bn, spectrum_mode::linear, D);
                        const limb cy = core::add_n(Rr.data() + bn, Rr.data() + bn, S, bn);
                        if (cy) core::add_1(Rr.data() + 2 * bn, len, cy);
                    };
                    Ac = timed([&] { app(c); });
                    spectrum_plan fp;
                    const spectrum_use fu[1] = {{u, bn, spectrum_mode::linear}};
                    if (spectrum_query_on(s, fu, 1, fp, D, 1).ok() && !fp.folds && fp.apply_bytes <= sp.apply_bytes &&
                        fp.spectrum_bytes == sp.spectrum_bytes)
                        Af = timed([&] { app(u); });
                }
                const double P = F + double(q) * Ac;
                reference(si, s, L);
                std::printf("%zu\t%zu\t%llu\t%zu\t%zu\t%.0f\t%.0f\t%.4f\t%.0f\t%.0f\t%.0f\t%u\t%u\t%u\t%.0f\t%.0f\n", an, bn,
                            (unsigned long long)L, q, c, T, P, P / T, Ac, Af, F, g.nfull, g.radix, unsigned(g.bits),
                            Aref[si], Fref[si]);
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
