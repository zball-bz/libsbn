// SPDX-License-Identifier: LGPL-3.0-or-later
// Team runtime costs (PLAN.md P0): an empty region (dispatch + join), one barrier, and the wake of a region after an
// idle gap (spinning, MWAITX, parked): time from the dispatch to the last rank's entry, and the whole region. Every
// rank pins itself; the main thread pins to cpus[0]. Built straight from the sources (teambench.cpp + team.cpp +
// check.cpp); -DTEAM_SPLIT for the split-team runtime (views and forks), without it for the runtime before it (whose
// barrier kinds are fixed to central here, the one kept). Results: results-v4.txt.
//
//   teambench CPUS [hot|barrier|wake|park|fork]
//
// park (v3, the parked-wake rework): regions after the workers parked: the whole width, half the width with the
// other half parked (every region, back to back after 5 us of caller work), and with team_wake 2-20 us of caller work
// ahead of the region (built with -DHAVE_TEAM_WAKE; the old runtime has no such call).
//
// fork (split runtime only): an empty fork at w/2, a tree of forks down to single ranks, two halves running barriers
// at once against one half alone, and regions led by a worker (a fork's part) against regions led by rank 0.
#include "team/team.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>

using namespace sbn4;

namespace {

std::vector<int> cpulist(const char *s) {
    std::vector<int> out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        std::string part = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = part.find('-');
        int lo = atoi(part.c_str()), hi = d == std::string::npos ? lo : atoi(part.c_str() + d + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

double tsc_ns;  // TSC ticks per ns
double calibrate() {
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    const uint64_t c0 = __rdtsc();
    usleep(20000);
    clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    const uint64_t c1 = __rdtsc();
    return double(c1 - c0) / double((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec));
}

struct made {
    std::vector<uint8_t> bytes;
    team *t = nullptr;
    made(const std::vector<int> &cpus, uint32_t spin_ns, uint32_t park_us) {
        team_options o;
        o.cpus = cpus.data();
        o.width = unsigned(cpus.size());
#ifndef TEAM_SPLIT
        o.barrier = team_barrier_kind::central;
#endif
        o.spin_ns = spin_ns;
        o.park_us = park_us;
        bytes.resize(team_storage_bytes(o));
        if (!team_prepare(&t, o, bytes.data(), bytes.size()).ok()) {
            std::fprintf(stderr, "team_prepare failed\n");
            std::exit(2);
        }
    }
    ~made() { team_destroy(t); }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[size_t(p * double(v.size() - 1))];
}

void empty_body(void *, unsigned, unsigned) {}

struct bars {
    team *t;
    unsigned k;
};
void barrier_body(void *p, unsigned rank, unsigned) {
    auto *b = static_cast<bars *>(p);
    for (unsigned i = 0; i < b->k; ++i) team_barrier(b->t, rank);
}

// hot: empty regions back to back, per width (prefix of the CPU list)
void hot(const std::vector<int> &cpus) {
    made m(cpus, 2000, 50000);
    for (unsigned w = 2; w <= cpus.size(); w *= 2) {
        std::vector<double> s;
        for (int rep = 0; rep < 2000; ++rep) team_run(m.t, w, empty_body, nullptr);  // warm
        for (int rep = 0; rep < 20; ++rep) {
            const uint64_t t0 = __rdtsc();
            for (int i = 0; i < 1000; ++i) team_run(m.t, w, empty_body, nullptr);
            s.push_back(double(__rdtsc() - t0) / tsc_ns / 1000.0);
        }
        std::printf("hot empty region  w=%2u: median %.0f ns, min %.0f ns (20 x 1000)\n", w, median(s),
                    *std::min_element(s.begin(), s.end()));
    }
}

// barrier: one region with 1000 barriers (central), per width
void barrier(const std::vector<int> &cpus) {
    made m(cpus, 2000, 50000);
    for (unsigned w = 2; w <= cpus.size(); w *= 2) {
        bars b{m.t, 1000};
        std::vector<double> s;
        for (int rep = 0; rep < 5; ++rep) team_run(m.t, w, barrier_body, &b);
        for (int rep = 0; rep < 20; ++rep) {
            const uint64_t t0 = __rdtsc();
            team_run(m.t, w, barrier_body, &b);
            s.push_back(double(__rdtsc() - t0) / tsc_ns / 1000.0);
        }
        std::printf("barrier central w=%2u: median %.0f ns, min %.0f ns (20 x 1000)\n", w, median(s),
                    *std::min_element(s.begin(), s.end()));
    }
}

// wake: after an idle gap, the dispatch-to-last-entry time and the whole region
uint64_t entry[team_max_width];
void stamp_body(void *, unsigned rank, unsigned) { entry[rank] = __rdtsc(); }

void wake(const std::vector<int> &cpus) {
    struct cfg {
        const char *name;
        uint32_t spin_ns, park_us, gap_us;
        int n;
        bool busy;  // the controller computes through the gap (rdtsc loop) instead of sleeping
    } cs[] = {{"back to back (spin)", 2000, 50000, 0, 400, false},
              {"busy 5 us, spin 2 us", 2000, 50000, 5, 400, true},
              {"busy 5 us, spin 50 us", 50000, 50000, 5, 400, true},
              {"busy 20 us, spin 2 us", 2000, 50000, 20, 400, true},
              {"busy 20 us, spin 50 us", 50000, 50000, 20, 400, true},
              {"busy 100 us, spin 50 us", 50000, 50000, 100, 400, true},
              {"gap 20 us (MWAITX)", 2000, 50000, 20, 400, false},
              {"gap 200 us (MWAITX)", 2000, 50000, 200, 400, false},
              {"gap 2 ms (MWAITX)", 2000, 50000, 2000, 200, false},
              {"gap 5 ms (parked)", 2000, 1000, 5000, 100, false}};
    const unsigned w = unsigned(cpus.size());
    for (auto &c : cs) {
        made m(cpus, c.spin_ns, c.park_us);
        std::vector<double> last, whole;
        for (int i = 0; i < c.n + 5; ++i) {
            if (c.gap_us && c.busy) {
                const uint64_t g0 = __rdtsc();
                while (double(__rdtsc() - g0) < 1000.0 * c.gap_us * tsc_ns) _mm_pause();
            } else if (c.gap_us) usleep(c.gap_us);
            const uint64_t t0 = __rdtsc();
            team_run(m.t, w, stamp_body, nullptr);
            const uint64_t t1 = __rdtsc();
            uint64_t mx = 0;
            for (unsigned r = 1; r < w; ++r) mx = std::max(mx, entry[r]);
            if (i < 5) continue;
            last.push_back(double(mx - t0) / tsc_ns);
            whole.push_back(double(t1 - t0) / tsc_ns);
        }
        std::printf("wake w=%2u %-24s last rank enters: median %6.0f ns, p90 %6.0f; region median %6.0f ns, p90 %6.0f (n %d)\n",
                    w, c.name, median(last), pct(last, 0.9), median(whole), pct(whole, 0.9), c.n);
    }
}

void busy_us(double us) {
    const uint64_t g0 = __rdtsc();
    while (double(__rdtsc() - g0) < 1000.0 * us * tsc_ns) _mm_pause();
}

void park(const std::vector<int> &cpus) {
    const unsigned w = unsigned(cpus.size());
    struct cfg {
        const char *name;
        unsigned width;
        double ahead_us;  // team_wake this long before the region (< 0: no team_wake)
    } cs[] = {{"parked, full width", w, -1},
#ifdef HAVE_TEAM_WAKE
              {"parked, team_wake 2 us ahead", w, 2},
              {"parked, team_wake 5 us ahead", w, 5},
              {"parked, team_wake 10 us ahead", w, 10},
              {"parked, team_wake 20 us ahead", w, 20},
#endif
              {"parked, half width", w / 2, -1}};
    for (auto &c : cs) {
        made m(cpus, 2000, 1000);
        std::vector<double> last, whole;
        for (int i = 0; i < 105; ++i) {
            usleep(5000);
            if (c.ahead_us >= 0) {
#ifdef HAVE_TEAM_WAKE
                team_wake(m.t, c.width);
#endif
                busy_us(c.ahead_us);
            }
            const uint64_t t0 = __rdtsc();
            team_run(m.t, c.width, stamp_body, nullptr);
            const uint64_t t1 = __rdtsc();
            uint64_t mx = 0;
            for (unsigned r = 1; r < c.width; ++r) mx = std::max(mx, entry[r]);
            if (i < 5) continue;
            last.push_back(double(mx - t0) / tsc_ns);
            whole.push_back(double(t1 - t0) / tsc_ns);
        }
        std::printf("park w=%2u %-30s last rank enters: median %6.0f ns, p90 %6.0f; region median %6.0f ns, p90 %6.0f (n 100)\n",
                    c.width, c.name, median(last), pct(last, 0.9), median(whole), pct(whole, 0.9));
    }
    // half width back to back (5 us of caller work between regions) while the other half stays parked
    made m(cpus, 2000, 1000);
    usleep(5000);
    std::vector<double> whole;
    for (int i = 0; i < 2005; ++i) {
        busy_us(5);
        const uint64_t t0 = __rdtsc();
        team_run(m.t, w / 2, empty_body, nullptr);
        const uint64_t t1 = __rdtsc();
        if (i >= 5) whole.push_back(double(t1 - t0) / tsc_ns);
    }
    std::printf("park w=%2u %-30s region median %6.0f ns, p90 %6.0f (n 2000; ranks %u-%u parked)\n", w / 2,
                "half width busy 5 us, rest parked", median(whole), pct(whole, 0.9), w / 2, w - 1);
}

#ifdef TEAM_SPLIT
void empty_part(void *, unsigned, team_view) {}
void tree_part(void *, unsigned, team_view v) {
    if (v.width >= 2) team_fork(v, v.width / 2, tree_part, nullptr);
}

struct view_bars {
    team_view v;
    unsigned k;
};
void view_barrier_body(void *p, unsigned rank, unsigned) {
    auto *b = static_cast<view_bars *>(p);
    for (unsigned i = 0; i < b->k; ++i) team_barrier(b->v, rank);
}
void half_barriers(void *p, unsigned part, team_view v) {
    auto *b = static_cast<view_bars *>(p) + part;
    b->v = v;
    team_run(v, view_barrier_body, b);
}
void one_half_barriers(void *p, unsigned part, team_view v) {
    if (part != 0) return;
    auto *b = static_cast<view_bars *>(p);
    b->v = v;
    team_run(v, view_barrier_body, b);
}
struct regions_arg {
    unsigned part, n;
};
void led_regions(void *p, unsigned part, team_view v) {
    auto *a = static_cast<regions_arg *>(p);
    if (part != a->part) return;
    for (unsigned i = 0; i < a->n; ++i) team_run(v, empty_body, nullptr);
}

template <class F> void timed(const char *what, int reps, int per, F &&f) {
    std::vector<double> s;
    for (int rep = 0; rep < 5; ++rep) f();
    for (int rep = 0; rep < reps; ++rep) {
        const uint64_t t0 = __rdtsc();
        f();
        s.push_back(double(__rdtsc() - t0) / tsc_ns / per);
    }
    std::printf("%-48s median %6.0f ns, min %6.0f ns (%d x %d)\n", what, median(s),
                *std::min_element(s.begin(), s.end()), reps, per);
}

void forks(const std::vector<int> &cpus) {
    made m(cpus, 2000, 50000);
    const unsigned w = unsigned(cpus.size()), h = w / 2;
    char what[96];
    std::snprintf(what, sizeof what, "fork w=%u at %u, empty parts", w, h);
    timed(what, 20, 1000, [&] {
        for (int i = 0; i < 1000; ++i) team_fork(team_all(m.t), h, empty_part, nullptr);
    });
    std::snprintf(what, sizeof what, "fork tree w=%u to single ranks, empty leaves", w);
    timed(what, 20, 1000, [&] {
        for (int i = 0; i < 1000; ++i) tree_part(nullptr, 0, team_all(m.t));
    });
    std::snprintf(what, sizeof what, "empty region w=%u led by rank 0", h);
    timed(what, 20, 1000, [&] {
        for (int i = 0; i < 1000; ++i) team_run(team_view{m.t, 0, h}, empty_body, nullptr);
    });
    regions_arg ra{1, 1000};
    std::snprintf(what, sizeof what, "empty region w=%u led by rank %u (in a fork)", w - h, h);
    timed(what, 20, 1000, [&] { team_fork(team_all(m.t), h, led_regions, &ra); });
    regions_arg rb{2, 1000};
    std::snprintf(what, sizeof what, "  the same fork, no regions");
    timed(what, 20, 1000, [&] { team_fork(team_all(m.t), h, led_regions, &rb); });
    view_bars one[1] = {{team_view{}, 1000}};
    std::snprintf(what, sizeof what, "barrier w=%u, one half alone (in a fork)", h);
    timed(what, 20, 1000, [&] { team_fork(team_all(m.t), h, one_half_barriers, one); });
    for (unsigned at : {h, 3u}) {  // a sub-team's own slot: led by rank 4 (an even slot) and rank 3 (an odd one)
        view_bars right[2] = {{team_view{}, 0}, {team_view{}, 1000}};
        std::snprintf(what, sizeof what, "barrier w=%u led by rank %u (in a fork)", w - at, at);
        timed(what, 20, 1000, [&] { team_fork(team_all(m.t), at, half_barriers, right); });
    }
    view_bars both[2] = {{team_view{}, 1000}, {team_view{}, 1000}};
    std::snprintf(what, sizeof what, "barrier w=%u, both halves at once (in a fork)", h);
    timed(what, 20, 1000, [&] { team_fork(team_all(m.t), h, half_barriers, both); });
}
#endif

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: teambench CPUS hot|barrier|wake\n");
        return 2;
    }
    const std::vector<int> cpus = cpulist(argv[1]);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    tsc_ns = calibrate();
    if (!std::strcmp(argv[2], "hot")) hot(cpus);
    else if (!std::strcmp(argv[2], "barrier")) barrier(cpus);
    else if (!std::strcmp(argv[2], "wake")) wake(cpus);
    else if (!std::strcmp(argv[2], "park")) park(cpus);
#ifdef TEAM_SPLIT
    else if (!std::strcmp(argv[2], "fork")) forks(cpus);
#endif
    return 0;
}
