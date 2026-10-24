// SPDX-License-Identifier: LGPL-3.0-or-later
// Phase profile of PQ16 products on a team: link with a pq16.cpp object built with -DSBN4_MT_PROFILE (before
// libsbn4.a). Per width, the median over 200 products of each rank's phase times (rdtsc stamps of mt.hpp).
//
//   [MT_MODE=1|2|3] [MT_STAGED=1|2] [MT_RADIX=M] [MT_AN=n] mtprof CPUS N [sqr]   (MT_MODE forces quarters, shared or
//   rows where they apply; MT_STAGED rows in place or staged; MT_RADIX: the ct-16b-M shape of N points, branch N / M;
//   MT_AN: operands of n limbs instead of the largest; MT_BITS=17..20 [MT_UNSIGNED=1]: that codec instead of 16-bit
//   balanced)
#include "core/pq16.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sched.h>
#include <string>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>

extern "C" {
uint64_t sbn4_mt_stamp[64][16];
int sbn4_mt_mode;
int sbn4_mt_staged;
int sbn4_mt_chunk;
}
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

double calibrate() {
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    const uint64_t c0 = __rdtsc();
    usleep(20000);
    clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    return double(__rdtsc() - c0) / double((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec));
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
    if (argc < 3) return 2;
    const std::vector<int> cpus = cpulist(argv[1]);
    const unsigned N = unsigned(atoi(argv[2]));
    const bool square = argc > 3;
    if (const char *m = std::getenv("MT_MODE")) sbn4_mt_mode = atoi(m);
    if (const char *m = std::getenv("MT_STAGED")) sbn4_mt_staged = atoi(m);  // rows: 1 in place, 2 staged
    if (const char *m = std::getenv("MT_CHUNK")) sbn4_mt_chunk = atoi(m);    // rows in place: tiles per chunk
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    const double f = calibrate();
    sbn4::team_options o;
    o.cpus = cpus.data();
    o.width = unsigned(cpus.size());
    std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
    sbn4::team *tm = nullptr;
    if (!sbn4::team_prepare(&tm, o, store.data(), store.size()).ok()) return 2;
    const unsigned M = std::getenv("MT_RADIX") ? unsigned(atoi(std::getenv("MT_RADIX"))) : 1;
    const unsigned bits = std::getenv("MT_BITS") ? unsigned(atoi(std::getenv("MT_BITS"))) : 16;
    const bool balanced = !std::getenv("MT_UNSIGNED");
    const pq16_shape s{N, N / M, M, false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, bits, balanced};
    const size_t n = std::getenv("MT_AN") ? size_t(atol(std::getenv("MT_AN"))) : largest(s);  // MT_AN: equal operands
    void *tbase = std::aligned_alloc(4096, (sbn4::core::pq16_table_bytes(s) + (1 << 16) + 4095) / 4096 * 4096);
    sbn4::frame tf(tbase, sbn4::core::pq16_table_bytes(s) + (1 << 16));
    const auto *t = sbn4::core::pq16_prepare(tf, s);
    std::vector<limb> a(n), b(n), r(2 * n);
    for (size_t i = 0; i < n; ++i) a[i] = 0x9e3779b97f4a7c15ull * (i + 1), b[i] = 0xbf58476d1ce4e5b9ull * (i + 3);
    const limb *bp = square ? a.data() : b.data();
    std::vector<uint8_t> scratch(sbn4::core::pq16_team_scratch_bytes(s, n, n, 8));
    // stamps (mt.hpp): 2k at the start of phase k, 12 + k at its end, 2k + 1 after its barrier (k = 0..3), 9 after the
    // emit, 10 after the input (rows), 11 after the inverse stage 0 (rows: the emit part follows in phase 3); a skipped
    // phase leaves its stamps at zero
    const char *names[] = {"in+st0", "stage0", "units", "ph3"};
    {   // the serial product's phases (variable.hpp's profile stamps, row 63)
        std::vector<double> fw, pw, inv, em, all;
        for (int i = 0; i < 230; ++i) {
            for (auto &x : sbn4_mt_stamp[63]) x = 0;
            sbn4::core::mul_pq16(r.data(), a.data(), n, bp, n, *t, scratch.data(), scratch.size());
            const uint64_t *st = sbn4_mt_stamp[63];
            if (i < 30 || !st[4]) continue;
            fw.push_back((st[1] - st[0]) / f), pw.push_back((st[2] - st[1]) / f), inv.push_back((st[3] - st[2]) / f);
            em.push_back((st[4] - st[3]) / f), all.push_back((st[4] - st[0]) / f);
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0 : v[v.size() / 2];
        };
        if (!all.empty())
            std::printf("N %u %s n %zu serial: %.1f us: forward %.2f pointwise %.2f inverse %.2f emit %.2f\n", N,
                        square ? "sqr" : "mul", n, med(all) / 1e3, med(fw) / 1e3, med(pw) / 1e3, med(inv) / 1e3,
                        med(em) / 1e3);
    }
    for (unsigned w = 1; w <= o.width; w *= 2) {
        // per rank: work of each phase (start -> end) and its barrier wait (end -> after the barrier)
        std::vector<std::vector<std::vector<double>>> work(w, std::vector<std::vector<double>>(4)),
            wait(w, std::vector<std::vector<double>>(4));
        std::vector<std::vector<double>> emit(w), input(w), ist(w), fork(w), join(w);
        std::vector<double> whole;
        for (int i = 0; i < 230; ++i) {
            for (auto &row : sbn4_mt_stamp)
                for (auto &x : row) x = 0;
            const uint64_t t0 = __rdtsc();
            if (!sbn4::core::mul_pq16_team(r.data(), a.data(), n, bp, n, *t, scratch.data(), scratch.size(), tm, w)) {
                if (w != 1) break;  // no W1 split for this shape: the serial product (whole time only)
                sbn4::core::mul_pq16(r.data(), a.data(), n, bp, n, *t, scratch.data(), scratch.size());
            }
            const uint64_t t1 = __rdtsc();
            if (i < 30) continue;
            whole.push_back(double(t1 - t0) / f);
            for (unsigned k = 0; k < w; ++k) {
                const uint64_t *st = sbn4_mt_stamp[k];
                auto span = [&](int x0, int x1) { return st[x0] && st[x1] ? double(st[x1] - st[x0]) / f : 0.0; };
                for (int ph = 0; ph < 4; ++ph) {
                    work[k][ph].push_back(span(2 * ph, 12 + ph));
                    wait[k][ph].push_back(span(12 + ph, 2 * ph + 1));
                }
                emit[k].push_back(st[7] ? span(7, 9) : span(5, 9));  // rows: the repairs
                fork[k].push_back(double(int64_t(st[0] - t0)) / f);  // team_run called -> the rank starts
                join[k].push_back(double(int64_t(t1 - st[9])) / f);  // the rank done -> returned (rank 0: + the emit)
                input[k].push_back(span(0, 10));
                ist[k].push_back(span(6, 11));
            }
        }
        if (whole.empty()) continue;
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::printf("N %u %s n %zu W%u: whole %.1f us (median of 200; per phase: work/barrier wait)\n", N,
                    square ? "sqr" : "mul", n, w, med(whole) / 1e3);
        for (unsigned k = 0; k < w; ++k) {
            std::printf("  rank %u: fork %.2f", k, med(fork[k]) / 1e3);
            for (int ph = 0; ph < 4; ++ph)
                if (med(work[k][ph]) > 0 || med(wait[k][ph]) > 0)
                    std::printf(" %s %.2f/%.2f", names[ph], med(work[k][ph]) / 1e3, med(wait[k][ph]) / 1e3);
            std::printf(" tail %.2f join %.2f", med(emit[k]) / 1e3, med(join[k]) / 1e3);
            if (med(input[k]) > 0) std::printf(" | input %.2f", med(input[k]) / 1e3);
            if (med(ist[k]) > 0) std::printf(" istage0 %.2f", med(ist[k]) / 1e3);
            std::printf(" us\n");
        }
    }
    sbn4::team_destroy(tm);
    std::free(tbase);
    return 0;
}
