// Contract 05 "一次规划" (owner 2026-11-07: measure the cost first): the share of a fresh call's time spent in public
// queries, against the qtime build (tools/build.py --variant qtime: each public query a timed scope, the outermost per
// nesting). own: the operation's own query (its planning, the sub-queries it makes inside counted with it); sub: the
// queries made outside it (an execution's sub-plans, a one call that plans no own L plan). One thread, pinned. Built
// without SBN4_QUERY_TIMING against the native library it times the same calls uninstrumented (call_us alone).
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "common/query_count.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>
using sbn4::core::limb;
namespace qd = sbn4::detail;
constexpr unsigned K = unsigned(qd::query_kind::count);
static uint64_t rs = 88172645463325252ull;
static limb rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static std::vector<limb> random(size_t n) { std::vector<limb> v(n); for (auto &w : v) w = rnd() | 1; v.back() |= limb(1) << 63; return v; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void measure(const char *op, size_t n, qd::query_kind own, const std::function<void()> &f) {
    f();   // warm
    unsigned reps = 0;
    double t = 0;
    uint64_t ns[K] = {}, counts[K] = {};
#if SBN4_QUERY_TIMING
    qd::query_reset();
#endif
    const double t0 = now();
    do { f(); ++reps; t = now() - t0; } while (t < 0.25 || reps < 3);
#if SBN4_QUERY_TIMING
    qd::query_times(ns);
    qd::query_counts(counts);
#endif
    double own_ns = double(ns[unsigned(own)]) / reps, sub_ns = 0;
    std::string top;
    for (unsigned i = 0; i < K; ++i) {
        if (i == unsigned(own)) continue;
        sub_ns += double(ns[i]) / reps;
        if (ns[i]) top += std::string(" ") + qd::query_kind_name[i] + ":" + std::to_string(counts[i] / reps);
    }
    const double call_ns = t * 1e9 / reps;
    std::printf("{\"op\":\"%s\",\"n\":%zu,\"call_us\":%.2f,\"own_us\":%.3f,\"sub_us\":%.3f,\"own_share\":%.4f,\"sub_share\":%.4f,"
                "\"sub_counts\":\"%s\"}\n", op, n, call_ns / 1e3, own_ns / 1e3, sub_ns / 1e3, own_ns / call_ns, sub_ns / call_ns,
                top.c_str());
    std::fflush(stdout);
}

int main() {
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(8) << 30;
    if (!reg.create(o).ok()) return 1;
    const sbn4::exec e = reg.exec();
    std::vector<limb> out1(1 << 22), out2(1 << 22);
    using qk = qd::query_kind;
    for (unsigned lg = 10; lg <= 20; lg += 2) {
        const size_t n = size_t(1) << lg;
        const auto a = random(2 * n), b = random(n);
        measure("mul", n, qk::mul, [&] { (void)sbn4::mul(e, out1.data(), a.data(), n, b.data(), n); });
        measure("divrem", n, qk::div, [&] { (void)sbn4::divrem(e, out1.data(), out2.data(), a.data(), 2 * n, b.data(), n); });
        measure("sqrtrem", n, qk::sqrt, [&] { (void)sbn4::sqrtrem(e, out1.data(), out2.data(), a.data(), 2 * n); });
        if (lg <= 18) {
            size_t gn = 0;
            measure("gcd", n, qk::gcd, [&] { (void)sbn4::gcd(e, out1.data(), gn, a.data(), n, b.data(), n - n / 16); });
        }
        const sbn4::format_shape fs{10, n, 0, 0, sbn4::radix_mode::exact};
        std::vector<uint8_t> text(sbn4::format_layout_of(fs).bytes);
        sbn4::format_result fr{};
        measure("format", n, qk::format, [&] { (void)sbn4::format(e, text.data(), fr, a.data(), fs); });
        uint64_t bad = 0;
        std::vector<limb> back(n + 8);
        measure("parse", n, qk::parse, [&] { (void)sbn4::parse(e, back.data(), bad, text.data(), {10, text.size(), 0, 0}); });
    }
    for (unsigned lg = 10; lg <= 16; lg += 2) {
        const int64_t k = int64_t(1) << lg;
        const auto da = random(size_t(k)), db = random(size_t(k));
        const sbn4::fp::fx x{da.data(), 0, uint64_t(k)}, y{db.data(), 0, uint64_t(k)};
        sbn4::fp::fxr r{};
        static const limb half = limb(1) << 63;
        const sbn4::fp::fx h{&half, 0, 1};
        measure("fp_div", size_t(k), qk::fp_div, [&] { (void)sbn4::fp::div(e, r, out1.data(), x, y, -64 * k); });
        measure("fp_exp", size_t(k), qk::fp_exp, [&] { (void)sbn4::fp::exp(e, r, out1.data(), h, -64 * k); });
        measure("fp_log", size_t(k), qk::fp_log, [&] { (void)sbn4::fp::log(e, r, out1.data(), x, -64 * k); });
        measure("fp_sin", size_t(k), qk::fp_trig, [&] { (void)sbn4::fp::sin(e, r, out1.data(), h, -64 * k); });
        measure("fp_pow", size_t(k), qk::fp_pow, [&] { (void)sbn4::fp::pow(e, r, out1.data(), x, h, -64 * k); });
    }
    for (unsigned lg = 12; lg <= 18; lg += 2) {
        const int64_t n = int64_t(1) << lg;
        auto cp = std::make_unique<sbn4::series::constant_plan>();
        measure("constant_pi", size_t(n), qk::constant, [&] {
            (void)sbn4::series::constant_query(sbn4::series::constant_id::pi, -64 * n, {}, {}, *cp);
            (void)sbn4::series::constant_execute(*cp, e, out1.data());
        });
    }
}
