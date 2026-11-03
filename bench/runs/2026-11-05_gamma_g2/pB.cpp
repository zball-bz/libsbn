// SPDX-License-Identifier: LGPL-3.0-or-later
// Brent-McMillan's series B = sum_{k >= 0} (n^k / k!)^2 = I_0(2n) through the series engine as it is (owner
// 2026-11-04: does n's value matter with the leaves by differences? the first probe of the Euler-Mascheroni design):
// for k >= 1, term_k = P(k) / Q(k) prod_{j < k} R(j) / Q(j) with P = R = n^2 (constants) and Q = k^2, begin 1; B to
// relative precision 10^-digits (the absolute bits digits log2 10 - log2 B): series_query and series_execute (N / D),
// timed once after the frame is prefaulted; log2(N / D) against the asymptotic expansion of I_0(2n). Probe G2
// (docs/design/gamma.md 10, 2026-11-05): with the range bound (series_range_log2) the chain truncates; EXACT=1 forces
// one block (block_min_limbs 2^40: the exact tree, y-cruncher's way). One JSON line per n.
//   [EXACT=1] pB <digits> <n,n,...>
#include "nt/factor.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/plan.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::series;
static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9 * double(t.tv_nsec);
}
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const double digits = atof(argv[1]);
    for (const char *s = argv[2]; *s;) {
        const uint64_t n = strtoull(s, (char **)&s, 10);
        if (*s == ',') ++s;
        series_term t{};
        t.P.cofactor = t.Q.cofactor = t.R.cofactor = 1;
        t.a[0] = 1, t.a_degree = 0, t.begin = 1;
        nt::word_factor fs[nt::word_factor_max];
        const unsigned k = nt::factor_word(n, fs);
        for (unsigned i = 0; i < k; ++i)
            t.P.c[t.P.nc++] = pp(uint64_t(fs[i].p), 2 * fs[i].e), t.R.c[t.R.nc++] = pp(uint64_t(fs[i].p), 2 * fs[i].e);
        t.Q.f[t.Q.nf++] = lin(1, 0, 2);
        // log2 B = log2 I_0(2n): e^(2n) / sqrt(4 pi n) (1 + 1/(16n) + 9/(512 n^2) + ...)
        const long double N = (long double)n;
        const long double lB = 2 * N / logl(2.0L) - 0.5L * log2l(4 * 3.14159265358979323846L * N) +
                               log2l(1 + 1 / (16 * N) + 9 / (512 * N * N) + 225 / (24576 * N * N * N));
        const double bits = digits * std::log2(10.0) - double(lB);
        series_facts F;
        if (!series_analyze(t, F).ok()) return std::printf("refused %llu\n", (unsigned long long)n), 1;
        series_limits lim;
        series_plan c;
        const double tq = now();
        series_switches sw{};
        const bool exact = getenv("EXACT") && atoi(getenv("EXACT"));
        if (exact) sw.block_min_limbs = uint64_t(1) << 40;
        if (!series_query(F, bits, lim, sw, c).ok()) return std::printf("refused %llu\n", (unsigned long long)n), 1;
        const double query_s = now() - tq;
        void *m = mmap(nullptr, c.frame_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        madvise(m, c.frame_bytes, MADV_HUGEPAGE);
        uint8_t *room = static_cast<uint8_t *>(m);
        for (size_t i = 0; i < c.frame_bytes; i += 4096) room[i] = 0;
        frame fr(room, c.frame_bytes);
        const exec e{fr, team_view{}};
        std::vector<fp::limb> nb(c.n_room + 3), db(c.d_room + 3);
        value Nv{nb.data(), 0, 0, 0, 0}, Dv{db.data(), 0, 0, 0, 0};
        const double t0 = now();
        series_execute(c, e, Nv, Dv);
        const double t1 = now();
        auto lg = [](const value &v) {   // log2 of a value from its top two limbs
            const long double top = (long double)v.p[v.n - 1] + (v.n > 1 ? (long double)v.p[v.n - 2] / 18446744073709551616.0L : 0);
            return log2l(top) + 64.0L * (long double)(v.n - 1) + (long double)v.e2;
        };
        const long double got = lg(Nv) - lg(Dv);
        const bool right = fabsl(got - lB) < 1e-6L;
        const double t2 = t1;
        uint64_t odd = n >> __builtin_ctzll(n);
        std::printf("{\"exact\":%d,\"n\":%llu,\"odd_bits\":%.2f,\"digits\":%.0f,\"terms\":%llu,\"blocks\":%u,\"log2_B\":%.3Lf,\"series_s\":%.4f,"
                    "\"n_limbs\":%llu,\"d_limbs\":%llu,\"predicted_ns\":%.0f,\"query_s\":%.6f,\"value_ok\":%s}\n",
                    exact ? 1 : 0, (unsigned long long)n, std::log2(double(odd)), digits, (unsigned long long)(c.end - c.F.term.begin),
                    c.blocks, lB, t1 - t0, (unsigned long long)Nv.n, (unsigned long long)Dv.n, c.ns, query_s, right ? "true" : "false");
        (void)t2;
        std::fflush(stdout);
        munmap(m, c.frame_bytes);
        if (!right) return std::fprintf(stderr, "pB: log2 %.6Lf, expected %.6Lf\n", got, lB), 1;
    }
}
