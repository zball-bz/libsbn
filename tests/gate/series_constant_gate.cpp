// SPDX-License-Identifier: LGPL-3.0-or-later
// The constants (series/constant.hpp): decimal digits of pi, e, log 2, zeta(3) and Catalan's constant against
// y-cruncher's check digits (its Binaries/Digits: the ten digits ending at fraction digit 50, 100 and 10,000; the
// integer parts), every value's fp result against an independent formula (pi by Machin's 16 acot 5 - 4 acot 239, log 2
// by 18 acoth 26 - 2 acoth 4801 + 8 acoth 8749, zeta(3) by Amdeberhan and Zeilberger's series) to the bound at several
// precisions, on frames of exactly the quotes and
// without allocation, alone and on a team of up to 4 ranks (the same digits), with the leaf chains' cancellation in
// every tree as well (the same digits).
#include "series/constant.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;

namespace {
struct check {
    constant_id id;
    const char *integer;
    const char *at50, *at100, *at10000;
};
// y-cruncher v0.8.7 Binaries/Digits (Pi.txt, e.txt, Log(2).txt, Zeta(3).txt, Catalan.txt)
const check checks[] = {
    {constant_id::pi, "3", "6939937510", "3421170679", "5256375678"},
    {constant_id::e, "2", "4709369995", "5251664274", "9465536788"},
    {constant_id::log2, "0", "0013436025", "9964186875", "1359655560"},
    {constant_id::zeta3, "1", "8629234049", "6093352581", "1895042350"},
    {constant_id::catalan, "0", "4937428167", "9261151062", "9537871503"},
};

// the fraction digits [from, from + 10) (1-based digit from) and the integer part of a digits run
struct digits_out {
    std::string integer, fraction;
    uint64_t proven = 0;
};
digits_out run_digits(constant_id id, uint64_t digits, team_view tv, bool &frame_ok, bool cancel_everywhere = false,
                      bool tables = true) {
    series_limits lim;
    lim.threads = tv.t ? tv.width : 1;
    digits_plan d;
    series_switches sw;
    sw.tree.gcd_rule = cancel_everywhere ? 0 : 1;   // (the rule cancels from trees of 2^19 terms only)
    sw.tables = tables ? 1 : 0;
    CHECK(constant_digits_query(id, digits, lim, sw, d).ok());
    std::vector<uint8_t> room(d.frame_bytes), out(d.layout.bytes);
    frame f(room.data(), room.size());
    allocation_watch_start();
    const plan::format_result r = constant_digits(d, exec{f, tv}, out.data());
    frame_ok = frame_ok && allocation_watch_stop() == 0 && f.peak() <= d.frame_bytes;
    digits_out o;
    std::string all(out.begin(), out.begin() + long(d.layout.integer_digits));
    const size_t first = all.find_first_not_of("0\x00", 0, 2);
    o.integer = first == std::string::npos ? "0" : all.substr(first);
    o.fraction.assign(out.begin() + long(d.layout.integer_digits), out.begin() + long(d.layout.integer_digits + r.fraction_digits));
    o.proven = r.fraction_digits;
    return o;
}
}  // namespace

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    unsigned width = 1;
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            sched_setaffinity(0, sizeof self, &self);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&tm, o, ts.data(), ts.size()).ok());
            width = o.width;
        }
    }
    bool digits_ok = true, frame_ok = true, team_ok = true, cancel_ok = true;
    for (const check &c : checks) {
        for (uint64_t n : {uint64_t(120), uint64_t(slow ? 2000 : 10010)}) {
            const digits_out o = run_digits(c.id, n, team_view{}, frame_ok, false, false);   // (the series: the tables below)
            bool good = o.integer == c.integer && o.proven >= n && o.fraction.substr(40, 10) == c.at50 &&
                        o.fraction.substr(90, 10) == c.at100;
            if (n > 10000) good = good && o.fraction.substr(9990, 10) == c.at10000;
            if (!good)
                std::fprintf(stderr, "%s: %llu digits: integer %s, proven %llu, at 50 %s, at 100 %s\n", constant_name(c.id),
                             (unsigned long long)n, o.integer.c_str(), (unsigned long long)o.proven,
                             o.fraction.substr(40, 10).c_str(), o.fraction.substr(90, 10).c_str());
            digits_ok = digits_ok && good;
            if (tm && n > 1000) {
                const digits_out t = run_digits(c.id, n, team_view{tm, 0, width}, frame_ok, false, false);
                team_ok = team_ok && t.fraction == o.fraction && t.integer == o.integer;
            }
            // the leaf chains' cancellation in every tree (series/cancel.hpp), alone and on the team: the same digits
            for (bool on_team : {false, true}) {
                if (on_team && !tm) continue;
                const digits_out x = run_digits(c.id, n, on_team ? team_view{tm, 0, width} : team_view{}, frame_ok, true, false);
                cancel_ok = cancel_ok && x.fraction == o.fraction && x.integer == o.integer;
            }
        }
    }
    // fp values against the independent formulas: |z1 - z2| < 2^(leps + 1)
    bool cross_ok = true;
    unsigned crosses = 0;
    for (int64_t leps : {int64_t(-60), int64_t(-64 * 30), int64_t(-64 * 300), int64_t(slow ? -64 * 600 : -64 * 4000)})
        for (auto pair : {std::pair{constant_id::pi, constant_id::pi_machin}, std::pair{constant_id::log2, constant_id::log2_machin},
                          std::pair{constant_id::zeta3, constant_id::zeta3_az}}) {
            fp::fxr r[2];
            std::vector<fp::limb> z[2];
            for (unsigned k = 0; k < 2; ++k) {
                constant_plan p;
                CHECK(constant_query(k ? pair.second : pair.first, leps, series_limits{}, series_switches{}, p).ok());
                std::vector<uint8_t> room(p.frame_bytes);
                frame f(room.data(), room.size());
                z[k].assign(size_t(p.limbs), 0);
                allocation_watch_start();
                r[k] = constant_execute(p, exec{f}, z[k].data());
                frame_ok = frame_ok && allocation_watch_stop() == 0;
            }
            std::vector<fp::limb> dz(size_t(std::max(fp::len(r[0].ns), fp::len(r[1].ns)) + 4));
            const fp::fx a{z[0].data(), r[0].e, r[0].ns}, b{z[1].data(), r[1].e, r[1].ns};
            const fp::fxr d = core::fp::sub(dz.data(), a, b, leps - 128);
            // |d| < 2^(leps + 1): its top limb at most at exponent floor((leps + 1) / 64) + 1, and below 2^(leps + 1)
            bool good = true;
            if (fp::len(d.ns)) {
                const int64_t top = 64 * (d.e - 1) + (64 - __builtin_clzll(dz[size_t(fp::len(d.ns) - 1)]));
                good = top <= leps + 1;
            }
            if (!good) std::fprintf(stderr, "%s against %s at leps %lld: apart\n", constant_name(pair.first),
                                    constant_name(pair.second), (long long)leps);
            cross_ok = cross_ok && good;
            ++crosses;
        }
    // the tables (series/gen/constant_tables.hpp, bsplit.md 9.3): every entry at its 8192 bits against the series (the
    // tables off) at 2^-8256, |table - series| < 2^-8191; the digits from a table equal the series' (30 .. 2400
    // digits); a table plan exactly where the table holds the precision, never for the independent formulas
    bool table_ok = true;
    const constant_id tabled[6] = {constant_id::pi, constant_id::e, constant_id::log2, constant_id::zeta3,
                                   constant_id::catalan, constant_id::gamma};
    for (constant_id id : tabled) {
        fp::fxr r[2];
        std::vector<fp::limb> z[2];
        for (unsigned k = 0; k < 2; ++k) {
            series_switches sw;
            sw.tables = k ? 0 : 1;
            constant_plan p;
            CHECK(constant_query(id, k ? -8256 : 1 - 8192, series_limits{}, sw, p).ok());
            table_ok = table_ok && (p.kind == terminal::table) == (k == 0);
            std::vector<uint8_t> room(p.frame_bytes);
            frame f(room.data(), room.size());
            z[k].assign(size_t(p.limbs), 0);
            r[k] = constant_execute(p, exec{f}, z[k].data());
        }
        std::vector<fp::limb> dz(size_t(std::max(fp::len(r[0].ns), fp::len(r[1].ns)) + 4));
        const fp::fx a{z[0].data(), r[0].e, r[0].ns}, b{z[1].data(), r[1].e, r[1].ns};
        const fp::fxr d = core::fp::sub(dz.data(), a, b, -8400);
        bool good = true;
        if (fp::len(d.ns)) {
            const int64_t top = 64 * (d.e - 1) + (64 - __builtin_clzll(dz[size_t(fp::len(d.ns) - 1)]));
            good = top <= -8191;
        }
        if (!good) std::fprintf(stderr, "%s: the table apart from the series\n", constant_name(id));
        table_ok = table_ok && good;
        for (uint64_t n : {uint64_t(30), uint64_t(120), uint64_t(1000), uint64_t(2400)}) {
            const digits_out t = run_digits(id, n, team_view{}, frame_ok, false, true);
            const digits_out s = run_digits(id, n, team_view{}, frame_ok, false, false);
            const uint64_t m = std::min(t.proven, s.proven);
            const bool same = t.integer == s.integer && m >= n && t.fraction.substr(0, m) == s.fraction.substr(0, m);
            if (!same) std::fprintf(stderr, "%s: %llu digits from the table differ from the series'\n", constant_name(id), (unsigned long long)n);
            table_ok = table_ok && same;
        }
        // the plan kinds at the table's edge (a digits plan's own guard: 2445 digits read it, 2460 do not)
        digits_plan dp;
        CHECK(constant_digits_query(id, 2445, series_limits{}, series_switches{}, dp).ok());
        table_ok = table_ok && dp.value.kind == terminal::table;
        CHECK(constant_digits_query(id, 2460, series_limits{}, series_switches{}, dp).ok());
        table_ok = table_ok && dp.value.kind != terminal::table;
    }
    for (constant_id id : {constant_id::pi_machin, constant_id::log2_machin, constant_id::zeta3_az}) {
        constant_plan p;
        CHECK(constant_query(id, -100, series_limits{}, series_switches{}, p).ok());
        table_ok = table_ok && p.kind != terminal::table;
    }
    CHECK(table_ok);
    CHECK(digits_ok);
    CHECK(cross_ok && crosses == 12);
    CHECK(frame_ok);
    CHECK(team_ok);
    CHECK(cancel_ok);
    if (tm) team_destroy(tm);
    std::printf("series_constant_gate: pi, e, log 2, zeta(3), Catalan against y-cruncher's check digits to %u digits, "
                "pi, log 2 and zeta(3) against independent formulas at 4 precisions, the six tables against the series, "
                "team %u; %.2f s\n",
                slow ? 2000u : 10010u, width, gate::seconds() - t0);
    return gate::finish("series_constant_gate");
}
