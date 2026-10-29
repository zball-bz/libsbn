// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversions on 8 against 16 ranks of one team (owner 2026-10-30: "把1,2优化一下": the width radix takes at
// small and mid sizes). Per call (sbn4::format / sbn4::parse, the one-call path), median of 5 rounds of at least 100 us,
// the widths interleaved (3 passes, the best median). Team CPUs as bh's w16 set (12-15, 8-11, 0-7), the caller on 12,
// under ../2026-10-29_div/pinrun.py. Prints TSV: op n w4 w8 w16 (ns) w16/w8.
//   radixw N...   base 10, n limbs (format: M of n limbs; parse: the digits of n limbs, as bench/ops/radix.cpp)
#include "api/radix.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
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
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpus[0], &cs);
    sched_setaffinity(0, sizeof cs, &cs);
    region reg;
    region_options o;
    o.bytes = uint64_t(16) << 30;
    if (!reg.create(o).ok()) return 3;
    team *tm = nullptr;
    team_options to;
    to.cpus = cpus.data();
    to.width = 16;
    std::vector<uint8_t> store(team_storage_bytes(to));
    if (!team_prepare(&tm, to, store.data(), store.size()).ok()) return 4;
    const double l2_10 = std::log2(10.0);
    uint8_t alphabet[64];
    radix_alphabet(10, alphabet);   // ASCII, as bench/ops/radix.cpp (nullptr would be digit values)
    for (int i = 1; i < argc; ++i) {
        const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
        std::vector<limb> m(n);
        for (auto &v : m) v = rnd();
        m[n - 1] |= limb(1) << 63;
        const uint64_t digits = uint64_t(std::floor(64.0 * double(n) / l2_10));
        std::vector<uint8_t> text(digits);
        for (auto &c : text) c = uint8_t('0' + rnd() % 10);
        text[0] = '7';
        for (int op = 0; op < 4; ++op) {
            const char *name[] = {"format_int", "format_fraction", "parse_int", "parse_fraction"};
            format_shape fs{10, n, op == 1 ? -int64_t(64 * n) : 0, op == 1 ? digits : 0, radix_mode::exact};
            parse_shape ps{10, op == 3 ? 0 : digits, op == 3 ? digits : 0, op == 3 ? uint64_t(std::ceil(double(digits) * l2_10)) : 0};
            std::vector<uint8_t> out(op < 2 ? format_layout_of(fs).bytes : 8);
            std::vector<limb> words(op < 2 ? 1 : parse_limbs_of(ps));
            double best[3] = {0, 0, 0};
            const unsigned widths[3] = {4, 8, 16};
            for (int pass = 0; pass < 3; ++pass)
                for (int k = 0; k < 3; ++k) {
                    const exec ex{reg.stack(), team_view{tm, 0, widths[k]}};
                    const double t = bench([&] {
                        if (op < 2) {
                            format_result r;
                            if (!format(ex, out.data(), r, m.data(), fs, alphabet).ok()) std::abort();
                        } else {
                            uint64_t bad = 0;
                            if (!parse(ex, words.data(), bad, text.data(), ps, alphabet).ok() || bad != digits) std::abort();
                        }
                    });
                    if (!pass || t < best[k]) best[k] = t;
                }
            std::printf("%s\t%zu\t%.0f\t%.0f\t%.0f\t%.3f\n", name[op], n, best[0], best[1], best[2], best[2] / best[1]);
            std::fflush(stdout);
        }
    }
    team_destroy(tm);
    return 0;
}
