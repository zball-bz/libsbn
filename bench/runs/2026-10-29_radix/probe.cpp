// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion probe (docs/design/radix.md): per call (query + execute, the one-call path), median of 5 rounds of at
// least 100 us, CPU 3, run under ../2026-10-29_div/pinrun.py. Prints TSV: op n digits ns. n = the value's limbs (bh's x):
// parse_int digits = ceil(64 n / log2 10), decimal ASCII; format (format_fraction) digits = floor(64 n / log2 10) of a
// random fraction of n limbs.
// usage: probe parse|format N ...
// Method crossovers (step 6, direct methods): probe int|frac BASE N ...: per n, the one-call API (sbn4::format), the
// words method, the decimal ASCII kernel (base 10, where it applies) and the tree with its frame quote (what the one
// call does above the crossover). int: M of n limbs (top limb nonzero), exponent 0; frac: exponent -64 n, D = floor(64 n
// / log2 b). Prints TSV: op base n digits api words decimal tree serial (ns; 0 = not applicable; serial: int by
// radix_format_int_serial with its quote, frac by core::radix::serial_fraction_emit).
#include "api/radix.hpp"
#include "core/radix/decimal.hpp"
#include "plan/radix_format.hpp"
#include "plan/radix_parse.hpp"
#include "plan/radix_small.hpp"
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
    if (op == "treef" || op == "treei") {   // probe treef|treei BASE N ...: the tree alone (with its quote), per n
        const unsigned base = unsigned(std::strtoul(argv[2], nullptr, 10));
        uint8_t alphabet[64];
        sbn4::radix_alphabet(base, alphabet);
        core::radix::DigitPlan bp;
        core::radix::digit_plan_init(bp, base, alphabet);
        const bool fraction = op == "treef";
        for (int i = 3; i < argc; ++i) {
            const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
            const uint64_t D = uint64_t(double(n) * 64 / std::log2(double(base)));
            std::vector<core::limb> m(n);
            for (auto &v : m) v = rnd();
            m[n - 1] |= 1;
            std::vector<uint8_t> out(64 * (n * 64 / 1 + 128) / 64 + 4096);
            const double t = bench([&] {
                const exec e = reg.exec();
                if (fraction) {
                    if (plan::radix_format_fraction_bytes(base, D, n, rule) > e.stack.room(1)) std::abort();
                    (void)plan::radix_format_fraction(e, out.data(), m.data(), n, D, bp, rule);
                } else {
                    if (plan::radix_format_int_bytes(base, n, rule) > e.stack.room(1)) std::abort();
                    (void)plan::radix_format_int(e, out.data(), m.data(), n, bp, rule);
                }
            });
            std::printf("%s\t%u\t%zu\t%.1f\n", op.c_str(), base, n, t);
            std::fflush(stdout);
        }
        return 0;
    }
    if (op == "int" || op == "frac") {
        const unsigned base = unsigned(std::strtoul(argv[2], nullptr, 10));
        uint8_t alphabet[64];
        sbn4::radix_alphabet(base, alphabet);
        core::radix::DigitPlan bp;
        core::radix::digit_plan_init(bp, base, alphabet);
        const bool fraction = op == "frac";
        for (int i = 3; i < argc; ++i) {
            const size_t n = size_t(std::strtoull(argv[i], nullptr, 10));
            const uint64_t D = fraction ? uint64_t(double(n) * 64 / std::log2(double(base))) : 0;
            std::vector<core::limb> m(n);
            for (auto &v : m) v = rnd();
            m[n - 1] |= 1;
            const format_shape fs{base, n, fraction ? -int64_t(64 * n) : 0, D, radix_mode::exact};
            const format_layout l = format_layout_of(fs);
            std::vector<uint8_t> out(l.bytes + 64);
            const double api = bench([&] {
                format_result r;
                if (!sbn4::format(reg.exec(), out.data(), r, m.data(), fs, alphabet).ok()) std::abort();
            });
            double words = 0, dec = 0, tree = 0;
            if (n <= plan::radix_words_max_limbs && (!fraction || D <= plan::radix_words_max_digits))
                words = bench([&] {
                    if (fraction) plan::radix_format_fraction_words(out.data(), D, m.data(), n, bp);
                    else (void)plan::radix_format_int_words(out.data(), l.integer_digits, m.data(), n, bp);
                });
            if (base == 10 && n <= (fraction ? core::radix::decimal_fraction_write_limbs : core::radix::decimal_write_limbs))
                dec = bench([&] {
                    if (fraction) core::radix::decimal_fraction_write(out.data(), D, m.data(), n);
                    else (void)core::radix::decimal_write_padded(out.data(), l.integer_digits, m.data(), n);
                });
            tree = bench([&] {
                const exec e = reg.exec();
                if (fraction) {
                    if (plan::radix_format_fraction_bytes(base, D, n, rule) > e.stack.room(1)) std::abort();
                    (void)plan::radix_format_fraction(e, out.data(), m.data(), n, D, bp, rule);
                } else {
                    if (plan::radix_format_int_bytes(base, n, rule) > e.stack.room(1)) std::abort();
                    (void)plan::radix_format_int(e, out.data(), m.data(), n, bp, rule);
                }
            });
            std::vector<core::limb> work(core::radix::serial_fraction_words(n + 8, fraction ? D : l.integer_digits + 64, base));
            const double serial = bench([&] {
                if (fraction) {
                    core::radix::serial_fraction_emit(out.data(), nullptr, m.data(), n, D, 0, bp, work.data());
                } else {
                    const exec e = reg.exec();
                    if (plan::radix_format_int_serial_bytes(base, n, rule) > e.stack.room(1)) std::abort();
                    (void)plan::radix_format_int_serial(e, out.data(), m.data(), n, bp, rule);
                }
            });
            std::printf("%s\t%u\t%zu\t%llu\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\n", op.c_str(), base, n, (unsigned long long)D, api,
                        words, dec, tree, serial);
            std::fflush(stdout);
        }
        return 0;
    }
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
        } else if (op == "int" || op == "frac") {
            continue;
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
