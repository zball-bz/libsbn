// P1 (docs/design/bsplit.md section 6): the paired exact division of GCD factorization against products.
// a1 = g q1, a2 = g q2 (n limbs each, g odd of s = f n limbs); pair: x = g^-1 mod B^h once (binvert, h = n - s + 1),
// q_i = a_i x mod B^h (two mullo); twice: bdiv_q twice (Karp-Markstein each). Unit: M(n) = one balanced product with
// an n-limb result (n/2 x n/2), so DC = t / (2 M(n)) is the division cost per dividend in the simulation's units
// (bench/runs/2026-11-01_bsplit/gcdsim.py). One CPU; min over rounds; each time at least ~20 ms of repetitions.
// usage: p1div F N...   (F = share of g in percent; N limbs)
#include "plan/bdiv.hpp"
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;
using limb = uint64_t;
static uint64_t seed = 0x9e3779b97f4a7c15ull;
static limb rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static std::vector<uint8_t> arena(size_t(3) << 30);
template <class F> static double best(F f, double min_ns = 2e7, int rounds = 5) {
    f();   // warm
    double t0 = now();
    f();
    const double one = std::max(now() - t0, 1.0);
    const int reps = std::max(1, int(min_ns / one));
    double b = 1e300;
    for (int r = 0; r < rounds; ++r) {
        t0 = now();
        for (int i = 0; i < reps; ++i) f();
        b = std::min(b, (now() - t0) / reps);
    }
    return b;
}
int main(int argc, char **argv) {
    const double f = atof(argv[1]) / 100;
    const mul_rule rule{&default_tuning(), 1, false};
    printf("%9s %4s %8s %12s %12s %12s %7s %7s %s\n", "n", "f%", "s", "M(n) ns", "pair ns", "2bdiv ns", "DCpair", "DCbdiv", "check");
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 0), s = std::max<size_t>(1, size_t(f * double(n))), qn = n - s,
                     h = qn + 1;
        std::vector<limb> g(s), q1(qn), q2(qn), a1(n + 1, 0), a2(n + 1, 0), x(h), r1(h + 1), r2(h + 1), m(n), u(n / 2),
            v(n - n / 2);
        for (auto &w : g) w = rnd();
        g[0] |= 1;
        g[s - 1] |= limb(1) << 63;
        for (auto *vv : {&q1, &q2, &u, &v})
            for (auto &w : *vv) w = rnd();
        frame fr(arena.data(), arena.size());
        const exec e{fr};
        mul_by_rule(e, a1.data(), q1.data(), qn, g.data(), s, false, rule);
        mul_by_rule(e, a2.data(), q2.data(), qn, g.data(), s, false, rule);
        // a_i has qn + s = n limbs (a1[n] stays 0)
        const double tm = best([&] { mul_by_rule(e, m.data(), u.data(), u.size(), v.data(), v.size(), false, rule); });
        const double tp = best([&] {
            binvert(e, x.data(), g.data(), s, h, rule);
            mullo(e, r1.data(), a1.data(), n + 1, x.data(), h, h, false, rule);
            mullo(e, r2.data(), a2.data(), n + 1, x.data(), h, h, false, rule);
        });
        bool ok = std::equal(q1.begin(), q1.end(), r1.begin()) && r1[qn] == 0 && std::equal(q2.begin(), q2.end(), r2.begin()) &&
                  r2[qn] == 0;
        const double tb = best([&] {
            bdiv_q(e, r1.data(), a1.data(), g.data(), s, h, rule);
            bdiv_q(e, r2.data(), a2.data(), g.data(), s, h, rule);
        });
        ok = ok && std::equal(q1.begin(), q1.end(), r1.begin()) && std::equal(q2.begin(), q2.end(), r2.begin());
        printf("%9zu %4.0f %8zu %12.0f %12.0f %12.0f %7.3f %7.3f %s\n", n, f * 100, s, tm, tp, tb, tp / (2 * tm),
               tb / (2 * tm), ok ? "ok" : "MISMATCH");
        fflush(stdout);
    }
}
