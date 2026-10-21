// SPDX-License-Identifier: LGPL-3.0-or-later
// Is the full-span r8 stage in L2 slow for its power-of-two row stride (all eight rows of a group in
// one L1 set) rather than for L2 bandwidth? The library's forward stage against the same loop with
// the row stride padded by PAD doubles (not a transform: the same work on a skewed layout), 2026-10-21.
// usage: skew LEN SPAN PAD [seconds]
#include "core/pq16.cpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4::core::pq16;
static double now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return 1e9 * double(t.tv_sec) + double(t.tv_nsec); }
__attribute__((noinline)) static void r8_skew(double *data, uint32_t n, uint32_t len, const double *tw, size_t pad) {
    const size_t st = 2u * size_t(len / 8u) + pad, blk = 8 * st;
    for (uint32_t base = 0; base < n / len; ++base) {
        double *p[8];
        p[0] = data + blk * base;
        for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = tw;
        for (uint32_t t = 0; t < len / 64u; ++t) {
            qcv v[8];
            for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(twp, 0, &W1, &W1o, &W2, &W4);
            twp += 64;
            q_bf8(v, W1, W1o, W2, W4);
            for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
        }
    }
}
int main(int argc, char **argv) {
    const uint32_t len = uint32_t(std::atoi(argv[1])), span = uint32_t(std::atoi(argv[2]));
    const size_t pad = size_t(std::atol(argv[3]));
    const double secs = argc > 4 ? std::atof(argv[4]) : 0.4;
    const double *tw = root_bank::twiddle<true>(unsigned(__builtin_ctz(len)), false);
    const size_t nd = (2u * size_t(len) + 8 * pad) * (span / len) + 64;
    double *src = static_cast<double *>(std::aligned_alloc(4096, (nd * 8 + 4095) / 4096 * 4096));
    double *d = static_cast<double *>(std::aligned_alloc(4096, (nd * 8 + 4095) / 4096 * 4096));
    for (size_t i = 0; i < nd; ++i) src[i] = double(rand()) / RAND_MAX - 0.5;
    std::vector<double> per;
    const double end = now_ns() + secs * 1e9;
    for (int warm = 0; now_ns() < end || per.size() < 15;) {
        std::memcpy(d, src, nd * 8);
        const double t0 = now_ns();
        for (int i = 0; i < 16; ++i) r8_skew(d, span, len, tw, pad);   // forward passes only scale by up to 8 each: 16 stay finite
        const double dt = (now_ns() - t0) / 16;
        if (warm++ >= 3) per.push_back(dt);
    }
    std::sort(per.begin(), per.end());
    std::printf("len %5u span %6u pad %3zu  %6.1f cycles/group @4.50\n", len, span, pad, per[per.size() / 2] / (span / 64) * 4.5);
}
