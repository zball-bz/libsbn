// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion probe (docs/design/radix.md): per call (query + execute, the one-call path), median of 5 rounds of at
// least 100 us, CPU 3, run under ../2026-10-29_div/pinrun.py. Prints TSV: op n digits ns. n = the value's limbs (bh's x):
// parse_int digits = ceil(64 n / log2 10), decimal ASCII; format (format_fraction) digits = floor(64 n / log2 10) of a
// random fraction of n limbs.
// usage: probe parse|format N ...
#include "plan/radix_format.hpp"
#include "plan/radix_parse.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; return rs; }
template <class F> static double bench(F f) {
    f();
    size_t n = 1;
    for (;;) {
        const double t0 = now();
        for (size_t i = 0; i < n; ++i) f();
        const double t = now() - t0;
        if (t >= 1e5) break;
        n = std::max<size_t>(n + 1, size_t(double(n) * 1.2e5 / std::max(t, 1.0)));
    }
    double v[5];
    for (double &x : v) {
        const double t0 = now();
        for (size_t i = 0; i < n; ++i) f();
        x = (now() - t0) / double(n);
    }
    std::sort(v, v + 5);
    return v[2];
}
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(3, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    region reg;
    region_options o;
    o.bytes = uint64_t(1) << 32;
    if (!reg.create(o).ok()) return 3;
    const std::string op = argv[1];
    core::radix::DigitPlan dp;
    core::radix::digit_plan_init(dp, 10, reinterpret_cast<const uint8_t *>("0123456789"));
    const plan::mul_rule rule{&plan::default_tuning(), 1, false};
    for (int i = 2; i < argc; ++i) {
        const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
        if (op == "parse") {
            const uint64_t d = uint64_t(std::ceil(double(n) * 64 / std::log2(10.0)));
            std::vector<uint8_t> digits(d);
            for (auto &c : digits) c = uint8_t('0' + rnd() % 10);
            std::vector<core::limb> out(plan::radix_int_limbs(10, d));
            const double t = bench([&] {
                if (!plan::radix_parse_int(reg.exec(), out.data(), digits.data(), d, dp, rule)) std::abort();
            });
            std::printf("parse\t%zu\t%llu\t%.1f\n", n, (unsigned long long)d, t);
            std::fflush(stdout);
        } else if (op == "format") {
            const uint64_t d = uint64_t(double(n) * 64 / std::log2(10.0));
            std::vector<core::limb> y(n);
            for (auto &v : y) v = rnd();
            std::vector<uint8_t> out(64 * plan::radix_fragments(d));
            const double t = bench([&] { plan::radix_format_fraction(reg.exec(), out.data(), y.data(), n, d, dp, rule); });
            std::printf("format\t%zu\t%llu\t%.1f\n", n, (unsigned long long)d, t);
            std::fflush(stdout);
        }
    }
    return 0;
}
