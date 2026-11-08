// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 constants adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/bsplit.md 3.7): operations
// const_pi, const_e, const_log2, const_zeta3, const_catalan, const_gamma, const_log = the constant's decimal digits, x = the
// fraction digits
// (bh's digits, the request's n), protocol fresh_operation (every timed call is one complete computation: the query,
// the series, the terminal and the decimal digits, every one proven):
//   v4.digits  sbn4::series::constant_digits_query + constant_digits on the region's value stack and the process team's
//              first `workers` ranks
// The check: per point, outside the timed window, the digits' integer part and y-cruncher 0.8.7's check digits (its
// Binaries/Digits: the ten digits ending at fraction digit 50, 100, 10^4 .. 10^8) at every position the point reaches,
// and every timed call's output fingerprint equal to the first's.
// const_log: log(m) for the word m in the request's second size field (bh's arg), its formula by series/logn.hpp (the
// timed call: the formula's query, log_constant, the digits' query and the digits); the check: the primary's digits
// equal the secondary formula's (no series in common) at every point, outside the timed window.
#include "../perf/perf.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include "series/logn.hpp"
#include "team/team.hpp"
#include <optional>
#include <string>
#include <vector>

namespace perf {

namespace {

constexpr uint64_t region_bytes = uint64_t(32) << 30;
using namespace sbn4::series;

struct reference {
    const char *operation;
    constant_id id;
    const char *integer;
    const char *at[7];   // the ten digits ending at fraction digit 50, 100, 10^4, 10^5, 10^6, 10^7, 10^8
};
constexpr uint64_t positions[7] = {50, 100, 10000, 100000, 1000000, 10000000, 100000000};
const reference references[] = {
    {"const_pi", constant_id::pi, "3",
     {"6939937510", "3421170679", "5256375678", "5493624646", "5779458151", "5348955897", "0187751592"}},
    {"const_e", constant_id::e, "2",
     {"4709369995", "5251664274", "9465536788", "1004271658", "7694228188", "1396705376", "4492118202"}},
    {"const_log2", constant_id::log2, "0",
     {"0013436025", "9964186875", "1359655560", "7696859273", "6808836541", "2465385883", "0712912477"}},
    {"const_zeta3", constant_id::zeta3, "1",
     {"8629234049", "6093352581", "1895042350", "5937250931", "9345707332", "2791929459", "1384169574"}},
    {"const_catalan", constant_id::catalan, "0",
     {"4937428167", "9261151062", "9537871503", "8605391277", "2596534797", "3119773010", "4839787820"}},
    {"const_gamma", constant_id::gamma, "0",
     {"5933593992", "2917467495", "4679858165", "1811093897", "9175027262", "5442285800", "7900236813"}},
};
const reference *reference_of(const std::string &op) {
    for (const reference &r : references)
        if (op == r.operation) return &r;
    return nullptr;
}

struct Constant : Case {
    const reference *ref;
    const uint64_t digits;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    Buffer out;
    U first = 0, got = 0;

    U run() {
        sbn4::series::series_limits lim;
        lim.memory_bytes = region_bytes;
        lim.threads = request.workers;
        digits_plan d;
        if (!constant_digits_query(ref->id, digits, lim, series_switches{}, d).ok()) fail("v4.digits refused");
        const sbn4::plan::format_result r = constant_digits(d, *ex, out.digits());
        if (r.fraction_digits < digits) fail("v4.digits: fewer digits proven than asked", r.fraction_digits, digits);
        return hash(out.digits(), size_t(d.layout.integer_digits + digits));
    }
    static void batch(void *p, size_t calls) {
        auto &c = *static_cast<Constant *>(p);
        for (size_t i = 0; i < calls; ++i) c.got = c.run();
    }

    explicit Constant(const Request &r) : Case(r), ref(reference_of(r.operation)), digits(r.n) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = digits;
            if (!ref || digits < 1) {
                a.status = "unsupported", a.reason = "no such constant, or no digits";
            } else if (sel.name == "v4.digits") {
                j.batch = batch;
                sbn4::series::series_limits lim;
                lim.memory_bytes = region_bytes;
                lim.threads = r.workers;
                digits_plan d;
                if (!constant_digits_query(ref->id, digits, lim, series_switches{}, d).ok()) {
                    a.status = "unsupported";
                    a.reason = "the query refused within the driver's region";
                } else {
                    a.storage = d.frame_bytes;
                    a.output = d.layout.bytes;
                    const series_plan &c = d.value.comp[0];
                    if (d.value.kind == terminal::table)   // the catalog's table (series/gen/constant_tables.hpp)
                        a.geometry = "{\"algorithm\":\"table\",\"limbs\":" + std::to_string(d.value.room[0]) + "}";
                    else if (ref->id == constant_id::gamma)   // Brent-McMillan: n, the harmonic sums' terms and blocks
                        a.geometry = "{\"algorithm\":\"brent-mcmillan\",\"n\":" + std::to_string(d.value.bm_n) +
                                     ",\"terms\":" + std::to_string(d.value.h.terms) + ",\"blocks\":" +
                                     std::to_string(d.value.h.blocks) + ",\"leaf\":" + std::to_string(d.value.h.leaf) +
                                     ",\"ranks\":" + std::to_string(d.value.h.threads) + "}";
                    else
                        a.geometry = "{\"algorithm\":\"" + std::string(constant_name(ref->id)) + "\",\"terms\":" +
                                     std::to_string(c.end - c.F.term.begin) + ",\"blocks\":" + std::to_string(c.blocks) +
                                     ",\"leaf\":" + std::to_string(c.sw.tree.leaf) + ",\"ranks\":" +
                                     std::to_string(c.threads) + "}";
                }
            } else {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            }
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("constants region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("constants team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        sbn4::series::series_limits lim;
        lim.memory_bytes = region_bytes;
        lim.threads = request.workers;
        digits_plan d;
        if (!constant_digits_query(ref->id, digits, lim, series_switches{}, d).ok()) return;
        out.reset(d.layout.bytes);
        first = run();
        // the integer part and the check digits the point reaches
        const char *o = reinterpret_cast<const char *>(out.digits());
        const std::string integer(o, d.layout.integer_digits);
        const size_t nz = integer.find_first_not_of('0');
        if ((nz == std::string::npos ? std::string("0") : integer.substr(nz)) != ref->integer) fail("constants: the integer part");
        for (unsigned k = 0; k < 7; ++k)
            if (positions[k] <= digits && std::memcmp(o + d.layout.integer_digits + positions[k] - 10, ref->at[k], 10))
                fail("constants: y-cruncher's check digits", positions[k]);
    }
    void poison() override { got = ~U(0); }
    bool verify() override { return got == first; }
    U output_fingerprint() const override { return got; }
    U input_fingerprint() const override { return hash(&digits, sizeof digits); }
};

struct LogN : Case {
    const uint64_t arg, digits;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    Buffer out;
    U first = 0, got = 0;

    // the digits of the formula f (fewer proven than asked: fail)
    U digits_of(const log_formula &f, Buffer &into) {
        series_limits lim;
        lim.memory_bytes = region_bytes;
        lim.threads = request.workers;
        digits_plan d;
        if (!constant_digits_query(log_constant(f), digits, lim, series_switches{}, d).ok()) fail("v4.digits refused");
        if (into.bytes < d.layout.bytes) into.reset(d.layout.bytes);
        const sbn4::plan::format_result r = constant_digits(d, *ex, into.digits());
        if (r.fraction_digits < digits) fail("v4.digits: fewer digits proven than asked", r.fraction_digits, digits);
        return hash(into.digits(), size_t(d.layout.integer_digits + digits));
    }
    U run() {
        log_formula p, s;
        if (!log_formula_query(arg, p, s).ok()) fail("v4.digits: no formula", arg);
        return digits_of(p, out);
    }
    static void batch(void *p, size_t calls) {
        auto &c = *static_cast<LogN *>(p);
        for (size_t i = 0; i < calls; ++i) c.got = c.run();
    }

    explicit LogN(const Request &r) : Case(r), arg(r.nn), digits(r.n) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = digits;
            log_formula p, s;
            if (arg < 2 || digits < 1 || !log_formula_query(arg, p, s).ok() || !s.count) {
                a.status = "unsupported", a.reason = "no argument >= 2 with two formulas, or no digits";
            } else if (sel.name == "v4.digits") {
                j.batch = batch;
                series_limits lim;
                lim.memory_bytes = region_bytes;
                lim.threads = r.workers;
                digits_plan d;
                if (!constant_digits_query(log_constant(p), digits, lim, series_switches{}, d).ok()) {
                    a.status = "unsupported";
                    a.reason = "the query refused within the driver's region";
                } else {
                    a.storage = d.frame_bytes;
                    a.output = d.layout.bytes;
                    std::string pairs;
                    for (unsigned i = 0; i < p.count; ++i)
                        pairs += (i ? "," : "") + std::string("\"") + std::to_string(p.term[i].u) + "/" +
                                 std::to_string(p.term[i].v) + (p.term[i].kind ? "a" : "z") + "\"";
                    a.geometry = "{\"algorithm\":\"logn\",\"series\":" + std::to_string(p.count) + ",\"cost\":" +
                                 std::to_string(p.cost) + ",\"pairs\":[" + pairs + "],\"ranks\":" + std::to_string(r.workers) + "}";
                }
            } else {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            }
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("constants region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("constants team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        log_formula p, s;
        if (!log_formula_query(arg, p, s).ok() || !s.count) return;
        first = run();
        // the secondary formula (none of the primary's series) gives the same digits
        Buffer other;
        if (digits_of(s, other) != first) fail("const_log: the primary's digits differ from the secondary's", arg, digits);
    }
    void poison() override { got = ~U(0); }
    bool verify() override { return got == first; }
    U output_fingerprint() const override { return got; }
    U input_fingerprint() const override {
        const uint64_t k[2] = {arg, digits};
        return hash(k, sizeof k);
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    if (r.operation == "const_log") return std::make_unique<LogN>(r);
    return reference_of(r.operation) ? std::make_unique<Constant>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"constants-v4\",\"operations\":[\"const_pi\",\"const_e\",\"const_log2\",\"const_zeta3\","
           "\"const_catalan\",\"const_gamma\",\"const_log\"],\"protocols\":[\"fresh_operation\"],\"implementations\":[\"v4.digits\"]}";
}

}  // namespace perf
