// SPDX-License-Identifier: LGPL-3.0-or-later
// Peak composition: every op in a frame of its quote, the takes live at its peak by call site (file:line), B per limb.
// Needs a library built with frame_trace.patch (a scratch worktree: git apply, tools/build.py lib); usage: memtrace W N...
// SPDX-License-Identifier: LGPL-3.0-or-later
// usage: memaudit W N... (W ranks on CPUs 2..; link against build/native/libsbn4.a)
// Quote vs peak: every op runs in a frame of exactly its quote; prints TSV op width n quote_B/limb peak_B/limb peak/quote.
#include "plan/div.hpp"
#include "plan/fp.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/radix.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;
using core::limb;
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; return rs; }
static std::vector<limb> rv(size_t n) {
    std::vector<limb> v(n);
    for (auto &x : v) x = rnd();
    if (n) v[n - 1] |= limb(1) << 63;
    return v;
}

#include <algorithm>
#include <map>
#include <string>
struct live_take { size_t at, n; const char *file; unsigned line; };
static const void *trace_base = nullptr;
static std::vector<live_take> live, at_peak;
static size_t peak_top = 0;
extern "C" void sbn4_trace_take(const void *base, size_t at, size_t n, const char *file, unsigned line) {
    if (base != trace_base) return;
    while (!live.empty() && live.back().at >= at) live.pop_back();   // takes above the cursor were rewound
    live.push_back({at, n, file, line});
    if (at + n > peak_top) peak_top = at + n, at_peak = live;
}
extern "C" void sbn4_trace_rewind(const void *base, size_t to) {
    if (base != trace_base) return;
    while (!live.empty() && live.back().at >= to) live.pop_back();
}
static void trace_report(const char *op, unsigned w, size_t n) {
    std::printf("== %s W%u n %zu: peak %.1f B/limb\n", op, w, n, double(peak_top) / double(n));
    for (const auto &t : at_peak) {
        std::string f = t.file;
        const size_t k = f.find("/src/");
        if (k != std::string::npos) f = f.substr(k + 5);
        if (double(t.n) / double(n) < 0.5) continue;   // below half a byte per limb
        std::printf("   %8.1f  %s:%u\n", double(t.n) / double(n), f.c_str(), t.line);
    }
}

static region *reg;
static team *tm;
static void report(const char *op, unsigned w, size_t n, uint64_t quote, uint64_t peak) {
    std::printf("%s\t%u\t%zu\t%.1f\t%.1f\t%.3f\n", op, w, n, double(quote) / double(n), double(peak) / double(n),
                quote ? double(peak) / double(quote) : 0.0);
    std::fflush(stdout);
}
template <class F> static void in_frame(const char *op, unsigned w, size_t n, uint64_t quote, F f) {
    frame &st = reg->stack();
    frame_scope scope(st);
    void *base = st.take(size_t(quote), 4096);
    frame fr(base, size_t(quote));
    trace_base = fr.base(); live.clear(); at_peak.clear(); peak_top = 0;
    f(exec{fr, team_view{tm, 0, w > 1 ? w : 1u}});
    trace_base = nullptr;
    trace_report(op, w, n);
}
int main(int argc, char **argv) {
    const unsigned w = argc > 1 ? unsigned(std::atoi(argv[1])) : 1;
    std::vector<int> cpus = {2, 3, 4, 5, 6, 7, 8, 9};
    cpus.resize(w);
    region r;
    region_options o;
    o.bytes = uint64_t(24) << 30;
    if (!r.create(o).ok()) return 3;
    reg = &r;
    std::vector<uint8_t> store;
    if (w > 1) {
        team_options to;
        to.cpus = cpus.data();
        to.width = w;
        store.resize(team_storage_bytes(to));
        if (!team_prepare(&tm, to, store.data(), store.size()).ok()) return 4;
    }
    const mul_limits lim{0, w};
    std::vector<size_t> ns;
    for (int i = 2; i < argc; ++i) ns.push_back(size_t(std::strtoull(argv[i], nullptr, 10)));
    for (size_t n : ns) {
        auto a = rv(2 * n + 8), b = rv(n + 8);
        std::vector<limb> out(4 * n + 64);
        {
            mul_plan p;
            if (mul_query(n, n, false, lim, p).ok())
                in_frame("mul", w, n, p.frame_bytes, [&](const exec &e) { mul_execute(p, e, out.data(), a.data(), b.data()); });
            if (mul_query(n, n, true, lim, p).ok())
                in_frame("sqr", w, n, p.frame_bytes, [&](const exec &e) { mul_execute(p, e, out.data(), a.data(), a.data()); });
            if (mul_query(n, n / 3 + 1, false, lim, p).ok())
                in_frame("mul3", w, n, p.frame_bytes, [&](const exec &e) { mul_execute(p, e, out.data(), a.data(), b.data()); });
        }
        {
            mulmid_plan p;
            if (mulmid_query(2 * n - 1, n, lim, p).ok())
                in_frame("mulmid", w, n, p.frame_bytes, [&](const exec &e) { mulmid_execute(p, e, out.data(), a.data(), b.data()); });
        }
        {
            div_plan p;
            std::vector<limb> q(n + 8), rr(n + 8);
            if (div_query(2 * n, n, residue_want::remainder, lim, p).ok())
                in_frame("divrem", w, n, p.frame_bytes, [&](const exec &e) { div_execute(p, e, q.data(), rr.data(), a.data(), b.data()); });
            if (div_query(2 * n, n, residue_want::quotient, lim, p).ok())
                in_frame("div", w, n, p.frame_bytes, [&](const exec &e) { div_execute(p, e, q.data(), nullptr, a.data(), b.data()); });
        }
        {
            sqrt_plan p;
            std::vector<limb> s(n + 8), rr(n + 8);
            if (sqrt_query(2 * n, root_want::remainder, lim, p).ok())
                in_frame("sqrtrem", w, n, p.frame_bytes, [&](const exec &e) { sqrt_execute(p, e, s.data(), rr.data(), a.data()); });
        }
        {
            fp_plan p;
            const int64_t k = int64_t(n);
            if (fp_inv_query(k, k, lim, p).ok()) {
                const fp::fx x{b.data() + (n - size_t(p.kb)), 1, uint64_t(p.kb)};
                in_frame("inv", w, n, p.frame_bytes, [&](const exec &e) { (void)fp_inv_execute(p, e, out.data(), x); });
            }
            if (fp_div_query(k, k, lim, p).ok()) {
                const fp::fx x{b.data() + (n - size_t(p.kb)), 1, uint64_t(p.kb)}, y{a.data(), 3, uint64_t(n)};
                in_frame("fdiv", w, n, p.frame_bytes, [&](const exec &e) { (void)fp_div_execute(p, e, out.data(), y, x); });
            }
            if (fp_sqrt_query(k, k, lim, p).ok()) {
                const fp::fx x{b.data() + (n - size_t(p.kb)), 2, uint64_t(p.kb)};
                in_frame("fsqrt", w, n, p.frame_bytes, [&](const exec &e) { (void)fp_sqrt_execute(p, e, out.data(), x); });
            }
            if (fp_rsqrt_query(k, k, lim, p).ok()) {
                const fp::fx x{b.data() + (n - size_t(p.kb)), 2, uint64_t(p.kb)};
                in_frame("rsqrt", w, n, p.frame_bytes, [&](const exec &e) { (void)fp_rsqrt_execute(p, e, out.data(), x); });
            }
        }
        {
            format_shape s{10, n, 0, 0, radix_mode::exact};
            format_plan p;
            if (format_query(s, nullptr, lim, p).ok()) {
                std::vector<uint8_t> txt(format_layout_of(s).bytes + 64);
                in_frame("format", w, n, p.frame_bytes, [&](const exec &e) { (void)format_execute(p, e, txt.data(), a.data()); });
            }
            const uint64_t digits = uint64_t(double(n) * 64 * std::log10(2.0));
            parse_shape ps{10, digits, 0, 0};
            parse_plan pp;
            if (parse_query(ps, nullptr, lim, pp).ok()) {
                std::vector<uint8_t> txt(digits);
                for (auto &c : txt) c = uint8_t(rnd() % 10);
                std::vector<limb> m(pp.limbs + 8);
                in_frame("parse", w, n, pp.frame_bytes, [&](const exec &e) { (void)parse_execute(pp, e, m.data(), txt.data()); });
            }
        }
    }
    if (tm) team_destroy(tm);
}
