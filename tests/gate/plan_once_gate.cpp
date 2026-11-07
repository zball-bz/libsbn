// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 05 "一次规划": the test build counts the public queries (common/query_count.hpp, checked builds). Around a
// fresh one call: each operation's own query once, and every other operation's at most once; around an execution of a
// plan already made: none. Release builds have no counters: the gate says so and passes.
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "common/query_count.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include "support/gate.hpp"
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
namespace pl = sbn4::plan;
namespace qd = sbn4::detail;

#if SBN4_CHECKED
constexpr unsigned K = unsigned(qd::query_kind::count);
gate::rng R(0x6f6e6365);
bool report = false;

vec random(size_t n) {
    vec v(n);
    for (auto &w : v) w = R() | 1;
    v.back() |= limb(1) << 63;
    return v;
}
// the counts a call adds
std::vector<uint64_t> during(const std::function<void()> &f) {
    std::vector<uint64_t> a(K), b(K);
    qd::query_counts(a.data());
    f();
    qd::query_counts(b.data());
    for (unsigned i = 0; i < K; ++i) b[i] -= a[i];
    return b;
}
std::string listed(const std::vector<uint64_t> &d) {
    std::string s;
    for (unsigned i = 0; i < K; ++i)
        if (d[i]) s += std::string(" ") + qd::query_kind_name[i] + " " + std::to_string(d[i]);
    return s.empty() ? " none" : s;
}
unsigned fresh_cases = 0, fresh_bad = 0;
// a fresh one call: its operation's own query at most once (its sub-plans: the phases below)
void fresh(const char *what, qd::query_kind own, const std::function<void()> &f) {
    const auto d = during(f);
    const bool ok = d[unsigned(own)] <= 1;   // (S and M tier calls plan nothing: 0)
    ++fresh_cases;
    if (!ok) ++fresh_bad;
    if (report || !ok) std::printf("plan_once_gate: fresh %-28s:%s%s\n", what, listed(d).c_str(), ok ? "" : "   <- its own query again");
    if (!report) CHECK_MSG(ok, "%s: a fresh call queried its own operation again:%s", what, listed(d).c_str());
}
// one phase (a query, or an execution of a plan already made): no keyed sub-query twice (the same sub-plan computed
// once a phase: contract 05 as the owner wrote it 2026-11-07), and an execution never queries its own operation
unsigned phases = 0, phase_bad = 0;
void phase(const char *what, int own_kind, const std::function<void()> &f) {
    std::vector<uint64_t> rep(K);
    qd::query_mark(1);   // directly below the operation's own query or execution scope (SBN4_EXECUTION_SCOPE)
    const auto d = during(f);
    qd::query_repeats(rep.data());
    bool ok = own_kind < 0 || !d[unsigned(own_kind)];
    std::string r;
    for (unsigned i = 0; i < K; ++i)
        if (rep[i]) ok = false, r += std::string(" ") + qd::query_kind_name[i] + " " + std::to_string(rep[i]);
    ++phases;
    if (!ok) ++phase_bad;
    if (report || !ok) std::printf("plan_once_gate: %-30s: queries%s; repeated%s\n", what, listed(d).c_str(), r.empty() ? " none" : r.c_str());
    if (!report) CHECK_MSG(ok, "%s: a sub-plan computed twice (%s) or its own query again", what, r.c_str());
}
#endif

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
#if !SBN4_CHECKED
    (void)argc, (void)argv, (void)t0;
    std::printf("plan_once_gate: release build, no query counters (checked builds count)\n");
    return gate::finish("plan_once_gate");
#else
    report = argc > 1 && !std::strcmp(argv[1], "report");
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(4) << 30;
    CHECK(reg.create(o).ok());
    const sbn4::exec e = reg.exec();
    const pl::mul_limits lim{};
    vec out1(1 << 20), out2(1 << 20);
    using qk = qd::query_kind;
    // the integer one calls, through their tiers
    for (size_t n : {size_t(5), size_t(3000), size_t(30000), size_t(200000)}) {
        const vec a = random(2 * n), b = random(n);
        const std::string s = std::to_string(n);
        fresh(("mul " + s).c_str(), qk::mul, [&] { (void)sbn4::mul(e, out1.data(), a.data(), n, b.data(), n); });
        fresh(("divrem " + s).c_str(), qk::div, [&] { (void)sbn4::divrem(e, out1.data(), out2.data(), a.data(), 2 * n, b.data(), n); });
        fresh(("sqrtrem " + s).c_str(), qk::sqrt, [&] { (void)sbn4::sqrtrem(e, out1.data(), out2.data(), a.data(), 2 * n); });
        if (n <= 30000) {
            size_t gn = 0;
            fresh(("gcd " + s).c_str(), qk::gcd, [&] { (void)sbn4::gcd(e, out1.data(), gn, a.data(), n, b.data(), n - n / 16); });
        }
        if (n >= 3000) {
            fresh(("mulmid " + s).c_str(), qk::mulmid, [&] { (void)sbn4::mulmid(e, out1.data(), a.data(), 2 * n, b.data(), n); });
            const sbn4::format_shape fs{10, n, 0, 0, sbn4::radix_mode::exact};
            std::vector<uint8_t> text(sbn4::format_layout_of(fs).bytes);
            sbn4::format_result fr{};
            fresh(("format " + s).c_str(), qk::format, [&] { (void)sbn4::format(e, text.data(), fr, a.data(), fs); });
            uint64_t bad = 0;
            vec back(n + 8);
            fresh(("parse " + s).c_str(), qk::parse, [&] { (void)sbn4::parse(e, back.data(), bad, text.data(), {10, text.size(), 0, 0}); });
        }
    }
    // fp one calls (S tier and planned)
    for (int64_t k : {int64_t(100), int64_t(3000), int64_t(30000)}) {
        const vec da = random(size_t(k)), db = random(size_t(k));
        const sbn4::fp::fx x{da.data(), 0, uint64_t(k)}, y{db.data(), 0, uint64_t(k)};
        sbn4::fp::fxr r{};
        const std::string s = std::to_string(k);
        fresh(("fp div " + s).c_str(), qk::fp_div, [&] { (void)sbn4::fp::div(e, r, out1.data(), x, y, -64 * k); });
        fresh(("fp sqrt " + s).c_str(), qk::fp_sqrt, [&] { (void)sbn4::fp::sqrt(e, r, out1.data(), x, -64 * k); });
        fresh(("fp exp " + s).c_str(), qk::fp_exp, [&] { (void)sbn4::fp::exp(e, r, out1.data(), x, -64 * k); });
        fresh(("fp log " + s).c_str(), qk::fp_log, [&] { (void)sbn4::fp::log(e, r, out1.data(), x, -64 * k); });
        fresh(("fp sin " + s).c_str(), qk::fp_trig, [&] { (void)sbn4::fp::sin(e, r, out1.data(), x, -64 * k); });
        fresh(("fp pow " + s).c_str(), qk::fp_pow, [&] { (void)sbn4::fp::pow(e, r, out1.data(), x, y, -64 * k); });
    }
    // each composite's query, then its execution, as two phases
    const int none = -1;
    for (size_t n : {size_t(1024), size_t(16384), size_t(200000)}) {
        const vec a = random(2 * n), b = random(n);
        const std::string s = " " + std::to_string(n);
        pl::mul_plan mp;
        phase(("mul query" + s).c_str(), none, [&] { CHECK(pl::mul_query(n, n, false, lim, mp).ok()); });
        phase(("mul execute" + s).c_str(), int(qk::mul), [&] { pl::mul_execute(mp, e, out1.data(), a.data(), b.data()); });
        pl::div_plan dp;
        phase(("div query" + s).c_str(), none, [&] { CHECK(pl::div_query(2 * n, n, pl::residue_want::remainder, lim, dp).ok()); });
        phase(("div execute" + s).c_str(), int(qk::div), [&] { pl::div_execute(dp, e, out1.data(), out2.data(), a.data(), b.data()); });
        pl::sqrt_plan sp;
        phase(("sqrt query" + s).c_str(), none, [&] { CHECK(pl::sqrt_query(2 * n, pl::root_want::remainder, lim, sp).ok()); });
        phase(("sqrt execute" + s).c_str(), int(qk::sqrt), [&] { pl::sqrt_execute(sp, e, out1.data(), out2.data(), a.data()); });
        if (n <= 16384) {
            pl::gcd_plan gp;
            phase(("gcd query" + s).c_str(), none, [&] { CHECK(pl::gcd_query(n, n - n / 16, lim, gp).ok()); });
            phase(("gcd execute" + s).c_str(), int(qk::gcd), [&] { (void)pl::gcd_execute(gp, e, out1.data(), a.data(), b.data()); });
        }
        const sbn4::format_shape fs{10, n, 0, 0, sbn4::radix_mode::exact};
        pl::format_plan fp;
        phase(("format query" + s).c_str(), none, [&] { CHECK(pl::format_query(fs, nullptr, lim, fp).ok()); });
        std::vector<uint8_t> text(fp.layout.bytes);
        phase(("format execute" + s).c_str(), int(qk::format), [&] { (void)pl::format_execute(fp, e, text.data(), a.data()); });
        pl::parse_plan pp;
        phase(("parse query" + s).c_str(), none, [&] { CHECK(pl::parse_query({10, text.size(), 0, 0}, nullptr, lim, pp).ok()); });
        vec back(pp.limbs + 1);
        phase(("parse execute" + s).c_str(), int(qk::parse), [&] { (void)pl::parse_execute(pp, e, back.data(), text.data()); });
    }
    for (int64_t k : {int64_t(1024), int64_t(16384)}) {
        const vec da = random(size_t(k)), db = random(size_t(k));
        const sbn4::fp::fx x{da.data(), 0, uint64_t(k)}, y{db.data(), 0, uint64_t(k)};
        static const limb half = limb(1) << 63;
        const sbn4::fp::fx h{&half, 0, 1};
        const std::string s = " " + std::to_string(k);
        pl::fp_plan p;
        phase(("fp div query" + s).c_str(), none, [&] { CHECK(pl::fp_div_query(k, k, lim, p).ok()); });
        phase(("fp div execute" + s).c_str(), int(qk::fp_div), [&] { (void)pl::fp_div_execute(p, e, out1.data(), x, y); });
        pl::fp_exp_plan ep;
        phase(("fp exp query" + s).c_str(), none, [&] { CHECK(pl::fp_exp_query(k, false, lim, ep).ok()); });
        phase(("fp exp execute" + s).c_str(), int(qk::fp_exp), [&] { (void)pl::fp_exp_execute(ep, e, out1.data(), h); });
        pl::fp_log_plan lp;
        phase(("fp log query" + s).c_str(), none, [&] { CHECK(pl::fp_log_query(k, false, lim, lp).ok()); });
        phase(("fp log execute" + s).c_str(), int(qk::fp_log), [&] { (void)pl::fp_log_execute(lp, e, out1.data(), x); });
        pl::fp_trig_plan tp;
        phase(("fp sin query" + s).c_str(), none, [&] { CHECK(pl::fp_trig_query(k, pl::fp_trig_fn::sin, lim, tp).ok()); });
        phase(("fp sin execute" + s).c_str(), int(qk::fp_trig), [&] { (void)pl::fp_trig_execute(tp, e, out1.data(), h); });
        pl::fp_pow_plan wp;
        phase(("fp pow query" + s).c_str(), none, [&] { CHECK(pl::fp_pow_query(k, h, lim, wp).ok()); });
        phase(("fp pow execute" + s).c_str(), int(qk::fp_pow), [&] { (void)pl::fp_pow_execute(wp, e, out1.data(), x, h); });
    }
    {
        auto cp = std::make_unique<sbn4::series::constant_plan>();
        phase("constant query pi 20000", none, [&] { CHECK(sbn4::series::constant_query(sbn4::series::constant_id::pi, -64 * 20000, {}, {}, *cp).ok()); });
        phase("constant execute pi 20000", int(qk::constant), [&] { (void)sbn4::series::constant_execute(*cp, e, out1.data()); });
    }
    std::printf("plan_once_gate: %u fresh calls (%u queried an operation more than once), %u phases (%u repeated a sub-plan), %.2f s\n",
                fresh_cases, fresh_bad, phases, phase_bad, gate::seconds() - t0);
    return gate::finish("plan_once_gate");
#endif
}
