// SPDX-License-Identifier: LGPL-3.0-or-later
// NDJSON timer of the v4 multiplication service for bh (optimization sessions: bh try ABBA).
//   mulbench run [max]          series mul (n x n) and sqr through sbn4::mul / sbn4::sqr, n on the 1/16-octave
//                               grid 1..max (default 512)
//   mulbench u52 [min] [max]    series mul and sqr through core::mul_u52 directly (the Karatsuba /
//                               Toom band of the S tier), grid min..max (default 92..2048)
//   mulbench small [max]        every n in 1..max (default 24): mul (n x n), sqr, and mulr = the mean
//                               over k = 1..n-1 of the shapes n x k (k odd) and k x n (k even), each
//                               shape timed on its own (the basecase kernels' unbalanced shapes)
//   mulbench check [max]        every n in 1..max: service output against the schoolbook reference
// Mode hot: calls on 16 operand sets in turn; per n a 0.4 ms warm-up, then 7 samples of about
// 50 us; ns = median ns per call, reps = the samples. Only libsbn4.a is linked.
#include "core/u52.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <set>
#include <vector>

namespace {

using sbn4::core::limb;

double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

uint64_t state = 0x9e3779b97f4a7c15ull;
uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

std::vector<size_t> grid(size_t min, size_t max) {
    std::set<size_t> g;
    for (unsigned j = 0; j <= 16 * 40; ++j) {
        const size_t n = size_t(std::llround(std::exp2(j / 16.0)));
        if (n > max) break;
        if (n >= min) g.insert(n);
    }
    g.insert(min);
    g.insert(max);
    return {g.begin(), g.end()};
}

struct operands {
    std::vector<limb> a, b, r;
    size_t n;
    explicit operands(size_t n_) : a(16 * n_), b(16 * n_), r(16 * 2 * n_ + 8), n(n_) {
        for (auto &x : a) x = next();
        for (auto &x : b) x = next();
        for (unsigned i = 0; i < 16; ++i) {
            a[i * n + n - 1] |= limb(1) << 63;
            b[i * n + n - 1] |= limb(1) << 63;
        }
    }
};

sbn4::region reg;

bool kernel = false;   // u52 mode: core::mul_u52 instead of sbn4::mul

template <bool Square> void calls(operands &o, size_t count) {
    const size_t n = o.n;
    for (size_t c = 0; c < count; ++c) {
        const unsigned i = unsigned(c & 15);
        const limb *a = o.a.data() + i * n;
        if (kernel) sbn4::core::mul_u52(o.r.data() + i * 2 * n, a, n, Square ? a : o.b.data() + i * n, n);
        else if (Square) (void)sbn4::sqr(reg.exec(), o.r.data() + i * 2 * n, a, n);
        else (void)sbn4::mul(reg.exec(), o.r.data() + i * 2 * n, a, n, o.b.data() + i * n, n);
    }
}

// 7 samples of `run(count)` (count calls on the 16 operand sets in turn) after a warm-up of warm_ns:
// reps = ns per call; returns the calls per sample (about sample_ns each).
template <class F> size_t time7(F &&run, double warm_ns, double sample_ns, double reps[7]) {
    double t0 = now_ns();
    size_t warm = 0;
    while (now_ns() - t0 < warm_ns) { run(16); warm += 16; }
    const double per = (now_ns() - t0) / double(warm);
    const size_t k = std::max<size_t>(16, size_t(sample_ns / std::max(per, 1.0)) / 16 * 16);
    for (int i = 0; i < 7; ++i) {
        const double s = now_ns();
        run(k);
        reps[i] = (now_ns() - s) / double(k);
    }
    return k;
}

void emit(const char *op, size_t n, size_t k, const double reps[7]) {
    double sorted[7];
    std::copy(reps, reps + 7, sorted);
    std::sort(sorted, sorted + 7);
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn\",\"ver\":\"%s\"},\"x\":[%zu],"
                "\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                op, op, op, n, sorted[3], k);
    for (int i = 0; i < 7; ++i) std::printf("%s%.4f", i ? "," : "", reps[i]);
    std::printf("]}\n");
}

template <bool Square> void point(size_t n) {
    operands o(n);
    // Calls per sample for about 50 us.
    double reps[7];
    const size_t k = time7([&](size_t c) { calls<Square>(o, c); }, 4e5, 5e4, reps);
    emit(Square ? "sqr" : "mul", n, k, reps);
}

// mulr at n >= 2: each shape n x k (k odd) or k x n (k even), k = 1..n-1, timed on its own; per
// sample the mean over the shapes.
void point_rect(size_t n) {
    operands o(n);
    double mean[7] = {};
    size_t calls_per = 0;
    for (size_t k = 1; k < n; ++k) {
        const size_t an = k & 1 ? n : k, bn = k & 1 ? k : n;
        double reps[7];
        calls_per += time7(
            [&](size_t count) {
                for (size_t c = 0; c < count; ++c) {
                    const unsigned i = unsigned(c & 15);
                    (void)sbn4::mul(reg.exec(), o.r.data() + i * 2 * n, o.a.data() + i * n, an, o.b.data() + i * n, bn);
                }
            },
            1e5, 2e4, reps);
        for (int i = 0; i < 7; ++i) mean[i] += reps[i] / double(n - 1);
    }
    emit("mulr", n, calls_per, mean);
}

bool check(size_t max) {
    bool ok = true;
    for (size_t n = 1; n <= max && ok; ++n)
        for (int sq = 0; sq < 2 && ok; ++sq) {
            operands o(n);
            const limb *a = o.a.data(), *b = sq ? a : o.b.data();
            std::vector<limb> ref(2 * n, 0);
            for (size_t i = 0; i < n; ++i) {
                unsigned __int128 c = 0;
                for (size_t j = 0; j < n; ++j) {
                    c += (unsigned __int128)a[i] * b[j] + ref[i + j];
                    ref[i + j] = limb(c);
                    c >>= 64;
                }
                ref[i + n] = limb(c);
            }
            if (sq) (void)sbn4::sqr(reg.exec(), o.r.data(), a, n);
            else (void)sbn4::mul(reg.exec(), o.r.data(), a, n, b, n);
            if (std::memcmp(ref.data(), o.r.data(), 2 * n * 8)) {
                std::fprintf(stderr, "mulbench check: %s %zu wrong\n", sq ? "sqr" : "mul", n);
                ok = false;
            }
        }
    return ok;
}

}  // namespace

int main(int argc, char **argv) {
    sbn4::region_options opt;
    opt.bytes = uint64_t(1) << 30;
    if (!reg.create(opt).ok()) return 2;
    kernel = argc >= 2 && !std::strcmp(argv[1], "u52");
    size_t min = 1, max = argc >= 3 ? size_t(std::strtoull(argv[2], nullptr, 10)) : 512;
    if (kernel) {
        min = argc >= 3 ? size_t(std::strtoull(argv[2], nullptr, 10)) : 92;
        max = argc >= 4 ? size_t(std::strtoull(argv[3], nullptr, 10)) : 2048;
        if (min < 1 || max > sbn4::core::u52_max_limbs || min > max) return 2;
    }
    if (argc >= 2 && !std::strcmp(argv[1], "check")) {
        const bool ok = check(max);
        std::printf("mulbench check 1..%zu: %s\n", max, ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    }
    const bool small = argc >= 2 && !std::strcmp(argv[1], "small");
    if (small) max = argc >= 3 ? size_t(std::strtoull(argv[2], nullptr, 10)) : 24;
    std::printf("{\"t\":\"run\",\"bench\":\"v4mul\",\"harness\":\"v4-mulbench-1\",\"dims\":[\"n\"],"
                "\"units\":{\"ns/limb\":\"ns/n\"},\"modes\":{\"hot\":\"%s on 16 operand sets in turn, "
                "median of 7 samples of about 50 us, ns per call\"}}\n", kernel ? "core::mul_u52" : "sbn4::mul / sbn4::sqr");
    if (small) {
        for (size_t n = 1; n <= max; ++n) {
            point<false>(n);
            point<true>(n);
            if (n >= 2) point_rect(n);
        }
        std::printf("{\"t\":\"end\"}\n");
        return 0;
    }
    for (size_t n : grid(min, max)) {
        point<false>(n);
        point<true>(n);
    }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
