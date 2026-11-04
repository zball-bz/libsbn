// (README.md 7) a product an x bn (sbn4::mul) against spectrum_apply with b's spectrum stored (linear mode), and the forward
#include "plan/spectrum.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
using namespace sbn4;
int main(int argc, char **argv) {
    region reg; region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    uint64_t rng = 1; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int ci = 1; ci + 1 < argc; ci += 2) {
        const uint64_t an = atoll(argv[ci]), bn = atoll(argv[ci + 1]);
        std::vector<uint64_t> a(an), b(bn), r(an + bn + 8);
        for (auto &v : a) v = nx();
        for (auto &v : b) v = nx();
        double tm = 1e30;
        for (int k = 0; k < 9; ++k) { const double t0 = now(); if (!mul(reg.exec(), r.data(), a.data(), an, b.data(), bn).ok()) return 2; tm = std::min(tm, now() - t0); }
        plan::spectrum_use use{an, bn, plan::spectrum_mode::linear};
        plan::spectrum_plan sp;
        if (!plan::spectrum_query(an + bn, &use, 1, sp).ok()) { std::printf("%llu x %llu: no spectrum plan\n", (unsigned long long)an, (unsigned long long)bn); continue; }
        exec e = reg.exec();
        frame_scope scope(e.stack);
        const void *tab = plan::spectrum_tables(sp, e.stack);
        void *spec = e.stack.take<uint8_t>(sp.spectrum_bytes);
        double tf = 1e30, ta = 1e30;
        for (int k = 0; k < 9; ++k) {
            double t0 = now();
            plan::spectrum_forward(sp, tab, e, spec, b.data(), bn);
            tf = std::min(tf, now() - t0);
            t0 = now();
            plan::spectrum_apply(sp, tab, e, r.data(), a.data(), an, spec, b.data(), bn, plan::spectrum_mode::linear);
            ta = std::min(ta, now() - t0);
        }
        std::printf("%6llu x %6llu: mul %8.1f us, forward %8.1f, apply %8.1f (apply / mul %.2f), ring %llu\n", (unsigned long long)an, (unsigned long long)bn, tm * 1e6, tf * 1e6, ta * 1e6, ta / tm, (unsigned long long)sp.ring);
    }
}
