// SPDX-License-Identifier: LGPL-3.0-or-later
// pnbench: the partition number p(n) (bh NDJSON; docs/design/partitions.md 6). One call each:
//   v4: partitions::pn_query, then pn_execute (W1: the caller alone; under bh's --cpuset a team on BH_CPUS in rank
//   order, the caller pinned to the first);
//   flint: partitions_fmpz_fmpz on BH_THREADS threads (flint_set_num_threads; the caller and FLINT's pool on the whole
//   set; built with PNB_FLINT: config/bench.json comp_env, FLINT's include and libflint.a, MPFR, GMP named by
//   PNBENCH_COMP_INCLUDE, PNBENCH_COMP_LINK; bench/ndjson/pncomp.c, the only file that sees FLINT's headers).
// Two grids:
//   harness v4-pnbench-1 (default): x = n on the 1/16-octave grid from NMIN (2^11) to NMAX (2^36); mode fresh (W1) or
//     fresh-wW: a warm call, then SAMPLES (5) batches of reps calls (reps for about TMIN ns, 2e8), wall ns per call
//     (CLOCK_MONOTONIC) and APERF cycles; cyc = the median batch; v4 queries on the region's room.
//   harness v4-pnbench-2 (NLIST, e.g. 1e13,1e14,...): single long calls, one per lib and point (a warm call at n = 10^6
//     first: the code's pages, FLINT's pool), v4 on a frame of its quote mapped for the call, FLINT in a child process
//     forked per point (its arenas keep memory between calls); rss =
//     the call's peak RSS growth (VmHWM reset by clear_refs 5, minus VmRSS before), both; v4 plans within BH_RAM_BUDGET
//     (its ladder, as a caller's limit; fact quote_free: the unlimited plan's quote), a skip record where nothing fits.
// W > 1: wall clocks (cyc = ns at the TSC's rate); before each point bh's point gate (BH_TEMP_PATH above BH_GATE_TEMP:
// wait until BH_COOL_LIMIT; cool_wait_s, tctl_start). v4's facts: the phases' ns (pi, shared, big, rest), N, the nonzero
// terms, the distance, the quote.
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
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>
#include "team/team.hpp"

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
unsigned g_width = 1;
std::vector<int> g_cpus;
sbn4::team *g_team = nullptr;
bool g_big = false;   // NLIST: single long calls (harness v4-pnbench-2)
char g_mode[32] = "fresh";
uint64_t g_ram_budget = 0;
double g_cool_wait = 0, g_tctl = -1;

long status_kb(const char *key) {
    FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    const size_t kl = std::strlen(key);
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, kl)) v = std::atol(line + kl);
    std::fclose(f);
    return v;
}
// the peak RSS reset to the current RSS (Linux >= 4.0); returns VmRSS in bytes
long rss_reset() {
    if (FILE *f = std::fopen("/proc/self/clear_refs", "w")) {
        std::fputs("5", f);
        std::fclose(f);
    }
    return status_kb("VmRSS:") * 1024;
}
long rss_peak() { return status_kb("VmHWM:") * 1024; }
double read_temp() {
    const char *p = getenv("BH_TEMP_PATH");
    if (!p || !*p) return -1;
    FILE *f = std::fopen(p, "r");
    if (!f) return -1;
    long v = -1;
    if (std::fscanf(f, "%ld", &v) != 1) v = -1;
    std::fclose(f);
    return v < 0 ? -1 : double(v) / 1000;
}
// bh's point gate (W > 1, never inside a timed window)
void point_gate() {
    g_cool_wait = 0, g_tctl = -1;
    if (g_width <= 1 || !getenv("BH_GATE_TEMP")) return;
    const double gate = atof(getenv("BH_GATE_TEMP")), lim = atof(env_or("BH_COOL_LIMIT", "58"));
    const double tmo = atof(env_or("BH_COOL_TIMEOUT", "600"));
    double T = read_temp();
    if (T < 0 || gate <= 0) return;
    if (T > gate) {
        const uint64_t w0 = ns_now();
        while (int(T) > int(lim)) {
            timespec d{0, 100000000};
            nanosleep(&d, nullptr);
            T = read_temp();
            if (double(ns_now() - w0) * 1e-9 > tmo) std::abort();
        }
        g_cool_wait = double(ns_now() - w0) * 1e-9;
    }
    g_tctl = T;
}
// the caller's affinity: CPU cpus[0] (v4's team) or the whole set (FLINT's caller and pool)
void pin_caller(bool whole) {
    if (g_width <= 1) return;
    cpu_set_t s;
    CPU_ZERO(&s);
    for (unsigned i = 0; i < (whole ? g_width : 1u); ++i) CPU_SET(g_cpus[i], &s);
    if (sched_setaffinity(0, sizeof s, &s) != 0) std::abort();
}

struct facts {
    sbn4::partitions::pn_report rep;
    uint64_t N = 0, quote = 0, quote_free = 0;   // quote_free: the unlimited plan's (long calls)
};

void labels(bool v4) {
    if (v4) std::printf("\"lib\":\"libsbn\",\"ver\":\"%s\",\"code\":\"%s\"}", env_or("V4_VER", "v4-pn"), env_or("V4_CODE", "-"));
    else std::printf("\"lib\":\"flint\",\"ver\":\"%s\"}", env_or("FLINT_VER", "3.7.0-dev-gmpzen3"));
}
void emit(bool v4, uint64_t n, double ns, double cyc, double ghz, long calls, const std::vector<double> &reps,
          const facts *f, double cost, long rss = -1) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"%s\",\"a\":{\"op\":\"partitions\",", v4 ? "v4" : "flint", g_mode);
    labels(v4);
    if (g_width > 1) cyc = ns * tsc_ghz, ghz = tsc_ghz;   // (on a team or FLINT's pool APERF of the caller's CPU means nothing)
    std::printf(",\"x\":[%llu],\"ns\":%.1f,\"cyc\":%.1f,\"ghz\":%.4f,\"clk\":\"%s\",\"k\":%ld,\"reps\":[", (unsigned long long)n, ns,
                cyc, ghz, g_width > 1 ? "wall" : "aperf", calls);
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.1f", i ? "," : "", reps[i]);
    std::printf("]");
    if (f)
        std::printf(",\"facts\":{\"terms\":%llu,\"nonzero\":%llu,\"pi_ns\":%llu,\"shared_ns\":%llu,\"big_ns\":%llu,"
                    "\"rest_ns\":%llu,\"distance\":%.3e,\"quote\":%llu",
                    (unsigned long long)f->N, (unsigned long long)f->rep.terms_nonzero, (unsigned long long)f->rep.ns_pi,
                    (unsigned long long)f->rep.ns_shared, (unsigned long long)f->rep.ns_big,
                    (unsigned long long)f->rep.ns_rest, double(f->rep.distance), (unsigned long long)f->quote);
    if (f && f->quote_free) std::printf(",\"quote_free\":%llu", (unsigned long long)f->quote_free);
    if (f) std::printf("},\"mem\":%llu", (unsigned long long)f->quote);
    if (rss >= 0) std::printf(",\"rss\":%ld", rss);
    if (g_width > 1 && g_tctl >= 0) std::printf(",\"cool_wait_s\":%.2f,\"tctl_start\":%.1f", g_cool_wait, g_tctl);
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

// one long call (harness v4-pnbench-2): wall ns, APERF cycles, the peak RSS growth
template <class F> void single(bool v4, uint64_t n, const facts *f, F &&call) {
    const long base = rss_reset();
    const uint64_t a0 = rdpru(1), m0 = rdpru(0), t0 = ns_now();
    call();
    const uint64_t dt = ns_now() - t0, a1 = rdpru(1), m1 = rdpru(0);
    const long rss = std::max(0L, rss_peak() - base);
    const double ghz = tsc_ghz * double(a1 - a0) / double(m1 - m0);
    emit(v4, n, double(dt), double(a1 - a0), ghz, 1, {double(dt)}, f, double(dt) * 1e-9, rss);
}

#if PNB_FLINT
// FLINT's long call in a child process: memory FLINT keeps in its malloc arenas after a call would sit in the next
// call's RSS before (and hide its growth); the child is forked from a parent that never ran FLINT (its pool made in
// the child, a warm call at 10^6 first), its wall ns, APERF deltas and peak RSS growth sent back through a pipe
void flint_child(uint64_t n) {
    int fd[2];
    if (pipe(fd) != 0) std::abort();
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) std::abort();
    if (pid == 0) {
        close(fd[0]);
        pin_caller(true);
        (void)pc_partitions(1000000, 0, int(g_width));
        double v[4];
        const long base = rss_reset();
        const uint64_t a0 = rdpru(1), m0 = rdpru(0), t0 = ns_now();
        (void)pc_partitions(n, 0, int(g_width));
        const uint64_t dt = ns_now() - t0, a1 = rdpru(1), m1 = rdpru(0);
        v[0] = double(dt), v[1] = double(a1 - a0), v[2] = double(m1 - m0), v[3] = double(std::max(0L, rss_peak() - base));
        if (write(fd[1], v, sizeof v) != ssize_t(sizeof v)) _exit(1);
        _exit(0);
    }
    close(fd[1]);
    double v[4];
    const bool got = read(fd[0], v, sizeof v) == ssize_t(sizeof v);
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!got || !WIFEXITED(st) || WEXITSTATUS(st)) std::abort();
    emit(false, n, v[0], v[1], tsc_ghz * v[1] / v[2], 1, {v[0]}, nullptr, v[0] * 1e-9, long(v[3]));
}
#endif

void point(uint64_t n) {
    using namespace sbn4::partitions;
    const sbn4::exec &e = g_reg.exec();
    for (int order = 0; order < 2; ++order) {
        const bool v4 = (order == 0) == ((n & 1) == 0);
#if !PNB_FLINT
        if (!v4) continue;
#endif
        point_gate();
        if (v4) {
            pin_caller(false);
            facts f;
            std::vector<uint64_t> out;
            if (g_big) {   // (within BH_RAM_BUDGET: the plan's own ladder below its unlimited quote, as a caller's limit)
                pn_limits lim;
                lim.threads = g_width;
                pn_plan p;
                if (!pn_query(n, lim, p).ok()) std::abort();
                f.quote_free = p.frame_bytes;
                lim.memory_bytes = g_ram_budget;
                if (g_ram_budget && !pn_query(n, lim, p).ok()) {
                    std::printf("{\"t\":\"m\",\"s\":\"v4\",\"mode\":\"%s\",\"a\":{\"op\":\"partitions\",", g_mode);
                    labels(true);
                    std::printf(",\"x\":[%llu],\"skip\":\"RAM budget: no plan within it (unlimited quote %llu bytes)\",\"mem\":%llu}\n", (unsigned long long)n,
                                (unsigned long long)f.quote_free, (unsigned long long)f.quote_free);
                    std::fflush(stdout);
                    continue;
                }
                auto call = [&] {
                    pn_limits l2;
                    l2.threads = g_width;
                    l2.memory_bytes = g_ram_budget;
                    pn_plan q;
                    if (!pn_query(n, l2, q).ok()) std::abort();
                    void *m = mmap(nullptr, q.frame_bytes + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (m == MAP_FAILED) std::abort();
                    out.assign(q.limbs, 0);
                    sbn4::frame fr(m, q.frame_bytes);
                    if (!pn_execute(q, sbn4::exec{fr, sbn4::team_view{g_team, 0, g_width}}, out.data(), f.rep).ok()) std::abort();
                    munmap(m, q.frame_bytes + 4096);
                    f.N = q.N;
                    f.quote = q.frame_bytes;
                };
                single(true, n, &f, call);
                continue;
            }
            auto call = [&] {
                pn_limits lim;
                lim.threads = g_width;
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
        else if (g_big) {
            flint_child(n);
        } else {
            pin_caller(true);
            timed(false, n, nullptr, [&] { (void)pc_partitions(n, 0, int(g_width)); });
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
    std::vector<uint64_t> nlist;
    for (const char *c = env_or("NLIST", ""); *c;) {
        char *e;
        const double v = strtod(c, &e);
        if (e == c) break;
        nlist.push_back(uint64_t(std::llround(v)));
        c = *e == ',' ? e + 1 : e;
    }
    g_big = !nlist.empty();
    g_ram_budget = strtoull(env_or("BH_RAM_BUDGET", "0"), nullptr, 10);
    {   // under bh's --cpuset: a team on BH_CPUS in rank order (the caller pinned to the first while v4 runs)
        const unsigned threads = unsigned(atoi(env_or("BH_THREADS", "1")));
        for (const char *c = env_or("BH_CPUS", ""); *c;) {
            char *e;
            const long v = strtol(c, &e, 10);
            if (e == c) break;
            g_cpus.push_back(int(v));
            c = *e == ',' ? e + 1 : e;
        }
        sbn4::region_options o;
        o.bytes = uint64_t(8) << 30;
        if (threads > 1 && g_cpus.size() >= threads) {
            g_width = threads;
            std::snprintf(g_mode, sizeof g_mode, "fresh-w%u", threads);
            pin_caller(false);
            o.team.cpus = g_cpus.data();
            o.team.width = threads;
        }
        if (!g_reg.create(o).ok()) return 5;
        g_team = g_width > 1 ? g_reg.team() : nullptr;
    }
    calib_tsc();
    if (g_big)
        std::printf("{\"t\":\"run\",\"bench\":\"v4pn\",\"harness\":\"v4-pnbench-2\",\"timer\":\"aperf\",\"dims\":[\"n\"],"
                    "\"units\":{\"s\":\"ns/1e9\",\"GB\":\"rss/1e9\"},\"modes\":{\"%s\":\"one long call of p(n) (v4: query, "
                    "a frame of the quote mapped for the call, execute; %u rank(s); flint: partitions_fmpz_fmpz on %u thread(s)), "
                    "wall time; rss the call's peak RSS growth\"}}\n",
                    g_mode, g_width, g_width);
    else
        std::printf("{\"t\":\"run\",\"bench\":\"v4pn\",\"harness\":\"v4-pnbench-1\",\"timer\":\"aperf\",\"dims\":[\"n\"],"
                    "\"units\":{\"ns\":\"ns\",\"cyc\":\"cyc\"},\"modes\":{\"%s\":\"one call of p(n) (v4: query on the region's "
                    "room and execute, %u rank(s); flint: partitions_fmpz_fmpz, %u thread(s)), the median of %d batches\"}}\n",
                    g_mode, g_width, g_width, g_samples);
    if (g_big) {   // (a warm call of v4 at n = 10^6 first, the code's pages; FLINT's in each child; not recorded)
        {
            using namespace sbn4::partitions;
            pin_caller(false);
            pn_limits lim;
            lim.threads = g_width;
            lim.memory_bytes = g_reg.exec().stack.room();
            pn_plan p;
            std::vector<uint64_t> out;
            pn_report rep;
            if (!pn_query(1000000, lim, p).ok()) return 6;
            out.resize(p.limbs);
            if (!pn_execute(p, g_reg.exec(), out.data(), rep).ok()) return 6;
        }
        for (const uint64_t n : nlist) point(n);
    }
    else
        for (int i = 0;; ++i) {
            const double nd = nmin * std::exp2(i / 16.0);
            if (nd > nmax * 1.0001) break;
            point(uint64_t(std::llround(nd)));
        }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
