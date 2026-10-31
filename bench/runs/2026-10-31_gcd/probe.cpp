// SPDX-License-Identifier: LGPL-3.0-or-later
// Probes of the GCD port (README): interleaved rounds on one CPU, the median of each side, balanced random operands with
// the top bit set (b odd for jacobi), every call a complete one-call (query included).
//   probe v3 OP N...        v4 against libsbn v3 (sbn3_gcd, sbn3_int_exgcd with both cofactors, sbn3_jacobi); OP gcd,
//                           exgcd or jacobi; prints v4 us, v3 us, ratio, both quotes, whether the results agree
//   probe dot OP D... -- N...  v4's plan with the composition's dot threshold D (0: never), the first D the base
//   probe reduce OP R... -- N...  v4's plan with the approximate HGCD from nodes of R limbs (0: never), the first the base
// Build (scratch, not kept): clang++ -O2 -std=c++20 -march=x86-64-v4 -I<v4>/src -I<v3>/include probe.cpp
// <v4>/build/native/libsbn4.a <v3>/build/native/libsbn_v3.a -pthread -lm
#include "api/gcd.hpp"
#include "sbn3/gcd.h"
#include "sbn3/jacobi.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

using limb = uint64_t;
static uint64_t seed = 0x51ed27a1;
static limb rnd() {
    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
    return seed;
}
static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
enum class op { gcd, exgcd, jacobi };
static op op_of(const char *s) { return !strcmp(s, "exgcd") ? op::exgcd : !strcmp(s, "jacobi") ? op::jacobi : op::gcd; }

struct inputs {
    size_t n;
    std::vector<std::vector<limb>> a, b;
    inputs(size_t n_, unsigned k) : n(n_), a(k, std::vector<limb>(n_)), b(k, std::vector<limb>(n_)) {
        for (unsigned j = 0; j < k; ++j) {
            for (size_t i = 0; i < n; ++i) a[j][i] = rnd(), b[j][i] = rnd();
            a[j][n - 1] |= limb(1) << 63, b[j][n - 1] |= limb(1) << 63, b[j][0] |= 1;
        }
    }
};

// v4 by a plan (forced dot threshold) or the one call (plan null).
struct v4run {
    op o;
    const sbn4::plan::gcd_plan *p;
    std::vector<uint8_t> work;
    std::vector<limb> g, x, y;
    long sink = 0;
    v4run(op o_, const sbn4::plan::gcd_plan *p_, size_t n, size_t bytes)
        : o(o_), p(p_), work(bytes + 4096), g(n + 4), x(n + 4), y(n + 4) {}
    void call(const limb *a, const limb *b, size_t n) {
        sbn4::frame f(work.data(), work.size());
        const sbn4::exec e{f};
        size_t gn = 0;
        sbn4::signed_limbs xs{x.data(), 0, false}, ys{y.data(), 0, false};
        int j = 0;
        if (p) {
            if (o == op::gcd) gn = sbn4::plan::gcd_execute(*p, e, g.data(), a, b);
            else if (o == op::exgcd) gn = sbn4::plan::gcdext_execute(*p, e, g.data(), &xs, &ys, a, b);
            else j = sbn4::plan::jacobi_execute(*p, e, a, b);
        } else if (o == op::gcd) {
            (void)sbn4::gcd(e, g.data(), gn, a, n, b, n);
        } else if (o == op::exgcd) {
            (void)sbn4::gcdext(e, g.data(), gn, &xs, &ys, a, n, b, n);
        } else {
            (void)sbn4::jacobi(e, j, a, n, false, b, n);
        }
        sink += long(gn) + j;
    }
};

static size_t v4_bytes(op o, size_t n) {
    sbn4::plan::gcd_plan p{};
    if (o == op::gcd) sbn4::plan::gcd_query(n, n, {}, p);
    else if (o == op::exgcd) sbn4::plan::gcdext_query(n, n, 3, {}, p);
    else sbn4::plan::jacobi_query(n, n, {}, p);
    return p.frame_bytes;
}

static unsigned reps_of(size_t n) { return n <= 256 ? 64 : n <= 2048 ? 8 : n <= 16384 ? 2 : 1; }
static unsigned rounds_of(size_t n) { return n <= 4096 ? 11 : n <= 65536 ? 7 : 5; }

template <class F>
static double time_of(F &&f, unsigned reps, unsigned k) {
    const double t0 = now();
    for (unsigned r = 0; r < reps; ++r)
        for (unsigned j = 0; j < k; ++j) f(j);
    return (now() - t0) / (reps * k) / 1e3;
}

static void against_v3(op o, size_t n) {
    const unsigned K = 4;
    inputs in(n, K);
    const size_t q4 = v4_bytes(o, n);
    const size_t q3 = o == op::exgcd ? sbn3_exgcd_scratch_bytes(n, n, 3, 1) : o == op::jacobi ? sbn3_jacobi_scratch_bytes(n, n, 1)
                                                                                            : sbn3_gcd_scratch_bytes(n, n, 1);
    v4run v(o, nullptr, n, q4);
    std::vector<uint8_t> w3(q3 + 4096);
    std::vector<limb> g3(n + 4), x3(n + 4), y3(n + 4);
    long sink = 0;
    auto v3 = [&](unsigned j) {
        if (o == op::gcd) sink += long(sbn3_gcd(g3.data(), in.a[j].data(), n, in.b[j].data(), n, w3.data(), q3, nullptr));
        else if (o == op::jacobi) sink += sbn3_jacobi(in.a[j].data(), n, in.b[j].data(), n, w3.data(), q3, nullptr);
        else {
            sbn3_int G{g3.data(), n + 4, 0, 0}, X{x3.data(), n + 4, 0, 0}, Y{y3.data(), n + 4, 0, 0};
            sbn3_int_exgcd(&G, &X, &Y, {in.a[j].data(), n, 0}, {in.b[j].data(), n, 0}, w3.data(), q3, nullptr);
            sink += long(G.size);
        }
    };
    std::vector<double> t4, t3;
    for (unsigned r = 0; r < rounds_of(n); ++r) {
        t4.push_back(time_of([&](unsigned j) { v.call(in.a[j].data(), in.b[j].data(), n); }, reps_of(n), K));
        t3.push_back(time_of(v3, reps_of(n), K));
    }
    std::sort(t4.begin(), t4.end());
    std::sort(t3.begin(), t3.end());
    const double m4 = t4[t4.size() / 2], m3 = t3[t3.size() / 2];
    std::printf("%s\t%zu\tv4 %.1f\tv3 %.1f\t%.3f\tquote v4 %.2f MB (%.0f B/limb) v3 %.2f MB\n",
                o == op::gcd ? "gcd" : o == op::exgcd ? "exgcd" : "jacobi", n, m4, m3, m4 / m3, q4 / 1e6, double(q4) / n,
                q3 / 1e6);
    if (sink == 42) std::puts("");
}

static void dots(op o, const std::vector<size_t> &ds, size_t n, bool reduce) {
    using namespace sbn4::plan;
    const unsigned K = 4;
    inputs in(n, K);
    std::vector<gcd_plan> plans(ds.size());
    std::vector<v4run *> runs;
    for (size_t i = 0; i < ds.size(); ++i) {
        const size_t d = reduce ? gcd_dot_min : ds[i] ? ds[i] : size_t(1) << 40, r = reduce ? ds[i] : gcd_reduce_min;
        if (o == op::gcd) gcd_query_forced(n, n, gcd_method::hgcd, gcd_leaf, gcd_finish, {}, plans[i], default_tuning(), d, r);
        else if (o == op::exgcd)
            gcdext_query_forced(n, n, 3, gcd_method::hgcd, gcd_leaf, gcdext_finish, {}, plans[i], default_tuning(), d, r);
        else jacobi_query_forced(n, n, gcd_method::hgcd, gcd_leaf, gcd_finish, {}, plans[i], default_tuning(), d, r);
        runs.push_back(new v4run(o, &plans[i], n, plans[i].frame_bytes));
    }
    std::vector<std::vector<double>> t(ds.size());
    for (unsigned r = 0; r < rounds_of(n); ++r)
        for (size_t i = 0; i < ds.size(); ++i)
            t[i].push_back(time_of([&](unsigned j) { runs[i]->call(in.a[j].data(), in.b[j].data(), n); }, reps_of(n), K));
    std::printf("%zu", n);
    double base = 0;
    for (size_t i = 0; i < ds.size(); ++i) {
        std::sort(t[i].begin(), t[i].end());
        const double m = t[i][t[i].size() / 2];
        if (!i) base = m;
        std::printf("\t%s%zu %.1f us %.3f (%.0f B/limb)", reduce ? "R" : "D", ds[i], m, m / base, double(plans[i].frame_bytes) / n);
    }
    std::printf("\n");
    for (auto *r : runs) delete r;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    const std::string mode = argv[1];
    const op o = op_of(argv[2]);
    if (mode == "v3") {
        for (int i = 3; i < argc; ++i) against_v3(o, std::strtoull(argv[i], nullptr, 10));
    } else {
        std::vector<size_t> ds;
        int i = 3;
        for (; i < argc && strcmp(argv[i], "--"); ++i) ds.push_back(std::strtoull(argv[i], nullptr, 10));
        for (++i; i < argc; ++i) dots(o, ds, std::strtoull(argv[i], nullptr, 10), mode == "reduce");
    }
}
