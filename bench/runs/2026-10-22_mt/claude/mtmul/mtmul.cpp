// SPDX-License-Identifier: LGPL-3.0-or-later
// Same-shape scaling of PQ16 products on a team (PLAN.md P1a: W1 -> WN on one shape; prepared tables, so a
// diagnostic, not the fresh-call protocol). One team of the full width; regions of width 2, 4, 8 use its first ranks
// (idle ranks wait in MWAITX on their own CPUs). Variants interleave in 7 rounds of ~5 ms batches; the median of the
// per-product times is reported. Link with build/native/libsbn4.a.
//
//   mtmul CPUS [N ...]        (N: ct-16b-M1 transform lengths; default 4096 .. 131072)
#include "core/pq16.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <vector>
#include <x86intrin.h>

using sbn4::core::limb;
using sbn4::core::pq16_shape;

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

double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

size_t largest(pq16_shape s) {
    size_t lo = 0, hi = s.nfull;
    while (lo < hi) {
        const size_t mid = (lo + hi + 1) / 2;
        if (sbn4::core::pq16_supported(s, mid, mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: mtmul CPUS [N ...]\n");
        return 2;
    }
    const std::vector<int> cpus = cpulist(argv[1]);
    std::vector<unsigned> Ns;
    for (int i = 2; i < argc; ++i) Ns.push_back(unsigned(atoi(argv[i])));
    if (Ns.empty()) Ns = {4096, 8192, 16384, 32768, 65536, 131072};
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    sbn4::team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
    sbn4::team *tm = nullptr;
    if (!sbn4::team_prepare(&tm, o, store.data(), store.size()).ok()) {
        std::fprintf(stderr, "team_prepare failed\n");
        return 2;
    }
    std::vector<unsigned> widths = {1};
    for (unsigned w = 2; w <= o.width; w *= 2) widths.push_back(w);
    for (unsigned N : Ns)
        for (int square = 0; square < 2; ++square) {
            const pq16_shape s{N, N, 1, false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, 16, true};
            const size_t n = largest(s);
            if (!n) continue;
            std::vector<uint8_t> tb(sbn4::core::pq16_table_bytes(s) + (1 << 16));
            void *tbase = std::aligned_alloc(4096, (tb.size() + 4095) / 4096 * 4096);
            sbn4::frame tf(tbase, tb.size());
            const auto *t = sbn4::core::pq16_prepare(tf, s);
            std::vector<limb> a(n), b(n), r(2 * n), ref(2 * n);
            for (size_t i = 0; i < n; ++i) a[i] = 0x9e3779b97f4a7c15ull * (i + 1), b[i] = 0xbf58476d1ce4e5b9ull * (i + 3);
            const limb *bp = square ? a.data() : b.data();
            std::vector<uint8_t> scratch(sbn4::core::pq16_team_scratch_bytes(s, n, n, 8));
            auto once = [&](unsigned w) {
                if (w == 1) sbn4::core::mul_pq16(r.data(), a.data(), n, bp, n, *t, scratch.data(), scratch.size());
                else if (!sbn4::core::mul_pq16_team(r.data(), a.data(), n, bp, n, *t, scratch.data(), scratch.size(), tm, w))
                    std::abort();
            };
            once(1);
            ref = r;
            for (unsigned w : widths) {
                once(w);
                if (r != ref) {
                    std::fprintf(stderr, "N %u width %u differs\n", N, w);
                    return 1;
                }
            }
            // batch size: ~5 ms at W1
            const double t0 = now_ns();
            for (int i = 0; i < 4; ++i) once(1);
            const double one = (now_ns() - t0) / 4;
            const int k = std::max(1, int(5e6 / one));
            std::vector<std::vector<double>> per(widths.size());
            for (int round = 0; round < 7; ++round)
                for (size_t v = 0; v < widths.size(); ++v) {
                    const size_t vv = (v + round) % widths.size();
                    once(widths[vv]);
                    const double b0 = now_ns();
                    for (int i = 0; i < k; ++i) once(widths[vv]);
                    per[vv].push_back((now_ns() - b0) / k);
                }
            std::printf("N %6u %s n %6zu:", N, square ? "sqr" : "mul", n);
            double w1 = 0;
            for (size_t v = 0; v < widths.size(); ++v) {
                std::sort(per[v].begin(), per[v].end());
                const double m = per[v][per[v].size() / 2];
                if (v == 0) w1 = m;
                std::printf("  W%u %8.1f us", widths[v], m / 1e3);
                if (v) std::printf(" (%.2fx)", w1 / m);
            }
            std::printf("\n");
            std::fflush(stdout);
            std::free(tbase);
        }
    sbn4::team_destroy(tm);
    return 0;
}
