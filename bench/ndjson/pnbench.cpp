// SPDX-License-Identifier: LGPL-3.0-or-later
// pnbench: the partition number p(n) (bh NDJSON, harness v4-pnbench-1; docs/design/partitions.md 6). One call each:
//   v4: partitions::pn_query on the region's room, then pn_execute (W1: the caller alone);
//   flint: partitions_fmpz_fmpz on one thread (built with PNB_FLINT: config/bench.json comp_env, FLINT's include and
//   libflint.a, MPFR, GMP named by PNBENCH_COMP_INCLUDE, PNBENCH_COMP_LINK; bench/ndjson/pncomp.c, the only file that
//   sees FLINT's headers).
// Mode fresh: a warm call, then SAMPLES (5) batches of reps calls (reps for about TMIN ns, 2e8), wall ns per call
// (CLOCK_MONOTONIC) and APERF cycles; cyc = the median batch. x = n on the 1/16-octave grid from NMIN (2^11) to NMAX
// (2^36). v4's facts: the phases' ns (pi, shared, big, rest), N, the nonzero terms, the distance, the quote.
// usage: pnbench time
#include "partitions/pn.hpp"
#include "region/region.hpp"
#include "pncomp.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <x86intrin.h>

namespace {

double tsc_ghz;
inline uint64_t rdpru(uint32_t c) {
    uint32_t lo, hi;
    asm volatile("rdpru" : "=a"(lo), "=d"(hi) : "c"(c));
    return (uint64_t(hi) << 32) | lo;
}
inline uint64_t ns_now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}
void calib_tsc() {
    const uint64_t a = ns_now();
    _mm_lfence();
    const uint64_t t0 = __rdtsc();
    while (ns_now() - a < 100000000u) {}
    const uint64_t t1 = __rdtsc();
    tsc_ghz = double(t1 - t0) / double(ns_now() - a);
}
const char *env_or(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}
int g_samples = 5;
double g_tmin = 2e8;
sbn4::region g_reg;

struct facts {
    sbn4::partitions::pn_report rep;
    uint64_t N = 0, quote = 0;
};

void emit(bool v4, uint64_t n, double ns, double cyc, double ghz, long calls, const std::vector<double> &reps,
          const facts *f, double cost) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"fresh\",\"a\":{\"op\":\"partitions\",", v4 ? "v4" : "flint");
    if (v4) std::printf("\"lib\":\"libsbn\",\"ver\":\"%s\",\"code\":\"%s\"}", env_or("V4_VER", "v4-pn"), env_or("V4_CODE", "-"));
    else std::printf("\"lib\":\"flint\",\"ver\":\"%s\"}", env_or("FLINT_VER", "3.7.0-dev-gmpzen3"));
    std::printf(",\"x\":[%llu],\"ns\":%.1f,\"cyc\":%.1f,\"ghz\":%.4f,\"clk\":\"aperf\",\"k\":%ld,\"reps\":[", (unsigned long long)n, ns,
                cyc, ghz, calls);
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.1f", i ? "," : "", reps[i]);
    std::printf("]");
    if (f)
        std::printf(",\"facts\":{\"terms\":%llu,\"nonzero\":%llu,\"pi_ns\":%llu,\"shared_ns\":%llu,\"big_ns\":%llu,"
                    "\"rest_ns\":%llu,\"distance\":%.3e,\"quote\":%llu},\"mem\":%llu",
                    (unsigned long long)f->N, (unsigned long long)f->rep.terms_nonzero, (unsigned long long)f->rep.ns_pi,
                    (unsigned long long)f->rep.ns_shared, (unsigned long long)f->rep.ns_big,
                    (unsigned long long)f->rep.ns_rest, double(f->rep.distance), (unsigned long long)f->quote,
                    (unsigned long long)f->quote);
    std::printf(",\"cost_s\":%.6f}\n", cost);
    std::fflush(stdout);
}

template <class F> void timed(bool v4, uint64_t n, const facts *f, F &&call) {
    const uint64_t w0 = ns_now();
    const uint64_t a0 = rdpru(1), m0 = rdpru(0);
    uint64_t t0 = ns_now();
    call();
    const uint64_t one = ns_now() - t0;
    const long reps = std::max(1L, long(g_tmin / double(one ? one : 1)));
    std::vector<double> per, cyc;
    for (int s = 0; s < g_samples; ++s) {
        const uint64_t c0 = rdpru(1);
        t0 = ns_now();
        for (long i = 0; i < reps; ++i) call();
        per.push_back(double(ns_now() - t0) / double(reps));
        cyc.push_back(double(rdpru(1) - c0) / double(reps));
    }
    std::vector<double> sp = per, sc = cyc;
    std::sort(sp.begin(), sp.end());
    std::sort(sc.begin(), sc.end());
    const double ghz = tsc_ghz * double(rdpru(1) - a0) / double(rdpru(0) - m0);
    emit(v4, n, sp[sp.size() / 2], sc[sc.size() / 2], ghz, reps * g_samples, per, f, double(ns_now() - w0) * 1e-9);
}

void point(uint64_t n) {
    using namespace sbn4::partitions;
    const sbn4::exec &e = g_reg.exec();
    for (int order = 0; order < 2; ++order) {
        const bool v4 = (order == 0) == ((n & 1) == 0);
#if !PNB_FLINT
        if (!v4) continue;
#endif
        if (v4) {
            facts f;
            std::vector<uint64_t> out;
            auto call = [&] {
                pn_limits lim;
                lim.memory_bytes = e.stack.room();
                pn_plan p;
                if (!pn_query(n, lim, p).ok()) std::abort();
                out.resize(p.limbs);
                if (!pn_execute(p, e, out.data(), f.rep).ok()) std::abort();
                f.N = p.N;
                f.quote = p.frame_bytes;
            };
            timed(true, n, &f, call);
        }
#if PNB_FLINT
        else {
            timed(false, n, nullptr, [&] { (void)pc_partitions(n, 0); });
        }
#endif
    }
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "time")) {
        std::fprintf(stderr, "usage: pnbench time\n");
        return 2;
    }
    if (const char *v = getenv("SAMPLES")) g_samples = std::max(1, atoi(v));
    if (const char *v = getenv("TMIN")) g_tmin = std::max(1.0, atof(v));
    const double nmin = atof(env_or("NMIN", "2048")), nmax = atof(env_or("NMAX", "68719476736"));
    {
        sbn4::region_options o;
        o.bytes = uint64_t(8) << 30;
        if (!g_reg.create(o).ok()) return 5;
    }
    calib_tsc();
    std::printf("{\"t\":\"run\",\"bench\":\"v4pn\",\"harness\":\"v4-pnbench-1\",\"timer\":\"aperf\",\"dims\":[\"n\"],"
                "\"units\":{\"ns\":\"ns\",\"cyc\":\"cyc\"},\"modes\":{\"fresh\":\"one call of p(n) (v4: query on the region's "
                "room and execute, one rank; flint: partitions_fmpz_fmpz, one thread), the median of %d batches\"}}\n",
                g_samples);
    for (int i = 0;; ++i) {
        const double nd = nmin * std::exp2(i / 16.0);
        if (nd > nmax * 1.0001) break;
        point(uint64_t(std::llround(nd)));
    }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
