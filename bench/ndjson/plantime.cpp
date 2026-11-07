// SPDX-License-Identifier: LGPL-3.0-or-later
// plantime: the planned entries' query, execution and one call apart (bh NDJSON, harness v4-plantime-1; contracts 01
// "查询加 prepare 单独显示", 02 "报价紧度", 05 "规划时间" and "报价 / 峰值", docs/contracts/checks.md 01-2, 02-2, 05-6, 05-9).
// For each operation (bh labels below, series v4: lib libsbn, ver and code from V4_VER, V4_CODE) at n limbs:
//   mode query: the operation's plan-layer query alone, with the limits the one call uses (the region's room, one rank);
//   mode execute: its execution of that plan (every prepare inside it: tables, sub-plans by rule) on the region;
//   mode fresh: the public one call (query + execute; for the constant, query then execute).
// Facts on every record of a point: quote (the plan's frame bytes), peak (the frame's high-water mark in a frame of
// exactly the quote), touched (the highest byte written there: a poison scan), route (the plan's method or algorithm).
//   ops: plan_mul (n x n), plan_sqr, plan_mulmid ((2n - 1) x n), plan_divrem (2n / n), plan_sqrtrem (2n limbs),
//   plan_gcd (n, 15n/16), plan_gcdext (x and y), plan_format (n limbs, base 10 exact), plan_parse (its digits back),
//   plan_fdiv, plan_fsqrt, plan_fexp, plan_flog, plan_fsin (k = n limbs), plan_pi (n limbs).
// Timing: APERF cycles per call (rdpru), one sizing call, WARM untimed batches, the best of BEST batches of
// reps = ceil(TMIN / one call) calls, two operand slots alternating. One rank (W1).
// usage: plantime time [n ...] (default: the 1/16-octave grid from 16 to each operation's max); env OPS (bh labels),
// NMAX (a cap), BEST (3), WARM (1), TMIN (2e6 cycles).
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "plan/div.hpp"
#include "plan/fexp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/ftrig.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/radix.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <string>
#include <vector>
#include <x86intrin.h>

namespace {

using limb = uint64_t;
namespace pl = sbn4::plan;

// ---- timing (ballbench's) ----
double tsc_ghz;
int g_best = 3, g_warm = 1;
double g_tmin = 2e6;
inline uint64_t rdpru(uint32_t c) {
    uint32_t lo, hi;
    asm volatile("rdpru" : "=a"(lo), "=d"(hi) : "c"(c));
    return (uint64_t(hi) << 32) | lo;
}
inline uint64_t clk() {
    _mm_lfence();
    const uint64_t t = rdpru(1);
    _mm_lfence();
    return t;
}
void calib_tsc() {
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    _mm_lfence();
    const uint64_t t0 = __rdtsc();
    do clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    while ((b.tv_sec - a.tv_sec) * 1e9 + double(b.tv_nsec - a.tv_nsec) < 1e8);
    const uint64_t t1 = __rdtsc();
    tsc_ghz = double(t1 - t0) / ((b.tv_sec - a.tv_sec) * 1e9 + double(b.tv_nsec - a.tv_nsec));
}
const char *env_or(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}
bool want(const char *name) {
    const char *r = getenv("OPS");
    if (!r || !*r) return true;
    const size_t k = strlen(name);
    for (const char *q = r; (q = strstr(q, name)); q += k)
        if ((q == r || q[-1] == ',') && (q[k] == 0 || q[k] == ',')) return true;
    return false;
}
uint64_t rs = 0x2545f4914f6cdd1dull;
uint64_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
sbn4::region g_reg;
const sbn4::exec &E() { return g_reg.exec(); }
pl::mul_limits limits() { return {g_reg.stack().room(1), 1}; }

struct point_facts {
    uint64_t quote = 0, peak = 0, touched = 0;
    std::string route;
};
// the plan's execution in a frame of exactly its quote, poisoned: the frame's high-water mark and the highest byte
// written (bytes written with the poison's own value are not seen: 1 in 256 at the very top)
template <class X> void scan(point_facts &f, uint64_t quote, X &&run_in) {
    f.quote = quote;
    if (!quote) return;
    std::vector<uint8_t> room(quote + 128);
    uint8_t *base = room.data() + (64 - uintptr_t(room.data()) % 64) % 64;
    std::memset(base, 0xa5, quote);
    sbn4::frame fr(base, quote);
    run_in(sbn4::exec{fr});
    f.peak = fr.peak();
    uint64_t t = quote;
    while (t && base[t - 1] == 0xa5) --t;
    f.touched = t;
}

void emit(const char *op, const char *mode, int64_t n, double cyc, double ghz, long calls, const std::vector<double> &reps,
          const point_facts &f, double cost) {
    std::printf("{\"t\":\"m\",\"s\":\"v4\",\"mode\":\"%s\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn\",\"ver\":\"%s\",\"code\":\"%s\"},"
                "\"x\":[%lld],\"cyc\":%.3f,\"ghz\":%.4f,\"clk\":\"aperf\",\"k\":%ld,\"reps\":[",
                mode, op, env_or("V4_VER", "v4-plan"), env_or("V4_CODE", "-"), (long long)n, cyc, ghz, calls);
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.2f", i ? "," : "", reps[i]);
    std::printf("],\"facts\":{\"quote\":%llu,\"peak\":%llu,\"touched\":%llu,\"route\":\"%s\"},\"mem\":%llu,\"cost_s\":%.6f}\n",
                (unsigned long long)f.quote, (unsigned long long)f.peak, (unsigned long long)f.touched, f.route.c_str(),
                (unsigned long long)f.quote, cost);
    std::fflush(stdout);
}
// one mode: call() repeated (it alternates the slots itself)
template <class F> void measure(const char *op, const char *mode, int64_t n, const point_facts &f, F &&call) {
    const uint64_t a0 = rdpru(1), m0 = rdpru(0), w0 = __rdtsc();
    uint64_t t0 = clk();
    call();
    const uint64_t one = clk() - t0;
    const long reps = std::max(1L, long(std::ceil(g_tmin / double(one ? one : 1))));
    for (int w = 0; w < g_warm; ++w)
        for (long i = 0; i < reps; ++i) call();
    std::vector<double> per;
    for (int b = 0; b < g_best; ++b) {
        t0 = clk();
        for (long i = 0; i < reps; ++i) call();
        per.push_back(double(clk() - t0) / double(reps));
    }
    const double ghz = tsc_ghz * double(rdpru(1) - a0) / double(rdpru(0) - m0);
    emit(op, mode, n, *std::min_element(per.begin(), per.end()), ghz, reps, per, f, double(__rdtsc() - w0) / (tsc_ghz * 1e9));
}

struct slots {
    std::vector<limb> v[2];
    void fill(size_t n) {
        for (auto &x : v) {
            x.resize(n);
            for (auto &w : x) w = rnd();
            x.back() |= limb(1) << 63;
        }
    }
};

// ---- the operations ----
void op_mul(int64_t n, bool square) {
    const char *op = square ? "plan_sqr" : "plan_mul";
    slots a, b;
    a.fill(size_t(n)), b.fill(size_t(n));
    std::vector<limb> r(2 * size_t(n));
    pl::mul_plan p;
    if (!pl::mul_query(size_t(n), size_t(n), square, limits(), p).ok()) return;
    point_facts f;
    f.route = sbn4::mul_algorithm_name(sbn4::mul_describe(p).algorithm);
    scan(f, p.frame_bytes, [&](const sbn4::exec &e) { pl::mul_execute(p, e, r.data(), a.v[0].data(), square ? a.v[0].data() : b.v[0].data()); });
    unsigned s = 0;
    measure(op, "query", n, f, [&] { pl::mul_plan q; (void)pl::mul_query(size_t(n), size_t(n), square, limits(), q); });
    measure(op, "execute", n, f, [&] {
        s ^= 1;
        pl::mul_execute(p, E(), r.data(), a.v[s].data(), square ? a.v[s].data() : b.v[s].data());
    });
    measure(op, "fresh", n, f, [&] {
        s ^= 1;
        (void)(square ? sbn4::sqr(E(), r.data(), a.v[s].data(), size_t(n))
                      : sbn4::mul(E(), r.data(), a.v[s].data(), size_t(n), b.v[s].data(), size_t(n)));
    });
}
void op_mulmid(int64_t n) {
    slots a, b;
    const size_t an = 2 * size_t(n) - 1, bn = size_t(n);
    a.fill(an), b.fill(bn);
    std::vector<limb> r(an - bn + 3);
    pl::mulmid_plan p;
    if (!pl::mulmid_query(an, bn, limits(), p).ok()) return;
    point_facts f;
    f.route = "mulmid";
    scan(f, p.frame_bytes, [&](const sbn4::exec &e) { pl::mulmid_execute(p, e, r.data(), a.v[0].data(), b.v[0].data()); });
    unsigned s = 0;
    measure("plan_mulmid", "query", n, f, [&] { pl::mulmid_plan q; (void)pl::mulmid_query(an, bn, limits(), q); });
    measure("plan_mulmid", "execute", n, f, [&] { s ^= 1; pl::mulmid_execute(p, E(), r.data(), a.v[s].data(), b.v[s].data()); });
    measure("plan_mulmid", "fresh", n, f, [&] { s ^= 1; (void)sbn4::mulmid(E(), r.data(), a.v[s].data(), an, b.v[s].data(), bn); });
}
void op_divrem(int64_t n) {
    slots a, b;
    const size_t na = 2 * size_t(n), nb = size_t(n);
    a.fill(na), b.fill(nb);
    std::vector<limb> q(na - nb + 1), r(nb);
    pl::div_plan p;
    if (!pl::div_query(na, nb, pl::residue_want::remainder, limits(), p).ok()) return;
    point_facts f;
    f.route = "div_method " + std::to_string(unsigned(p.method));
    scan(f, p.frame_bytes, [&](const sbn4::exec &e) { pl::div_execute(p, e, q.data(), r.data(), a.v[0].data(), b.v[0].data()); });
    unsigned s = 0;
    measure("plan_divrem", "query", n, f, [&] { pl::div_plan t; (void)pl::div_query(na, nb, pl::residue_want::remainder, limits(), t); });
    measure("plan_divrem", "execute", n, f, [&] { s ^= 1; pl::div_execute(p, E(), q.data(), r.data(), a.v[s].data(), b.v[s].data()); });
    measure("plan_divrem", "fresh", n, f, [&] {
        s ^= 1;
        (void)sbn4::divrem(E(), q.data(), r.data(), a.v[s].data(), na, b.v[s].data(), nb);
    });
}
void op_sqrtrem(int64_t n) {
    slots a;
    const size_t na = 2 * size_t(n), m = size_t(n);
    a.fill(na);
    std::vector<limb> s_(m + 1), r(m + 2);
    pl::sqrt_plan p;
    if (!pl::sqrt_query(na, pl::root_want::remainder, limits(), p).ok()) return;
    point_facts f;
    f.route = "sqrt_method " + std::to_string(unsigned(p.method));
    scan(f, p.frame_bytes, [&](const sbn4::exec &e) { pl::sqrt_execute(p, e, s_.data(), r.data(), a.v[0].data()); });
    unsigned s = 0;
    measure("plan_sqrtrem", "query", n, f, [&] { pl::sqrt_plan t; (void)pl::sqrt_query(na, pl::root_want::remainder, limits(), t); });
    measure("plan_sqrtrem", "execute", n, f, [&] { s ^= 1; pl::sqrt_execute(p, E(), s_.data(), r.data(), a.v[s].data()); });
    measure("plan_sqrtrem", "fresh", n, f, [&] { s ^= 1; (void)sbn4::sqrtrem(E(), s_.data(), r.data(), a.v[s].data(), na); });
}
void op_gcd(int64_t n, bool ext) {
    const char *op = ext ? "plan_gcdext" : "plan_gcd";
    slots a, b;
    const size_t na = size_t(n), nb = std::max<size_t>(1, size_t(n) - size_t(n) / 16);
    a.fill(na), b.fill(nb);
    std::vector<limb> g(na + 1), xs(nb + 2), ys(na + 2);
    pl::gcd_plan p;
    const unsigned want = pl::gcdext_x | pl::gcdext_y;
    if (!(ext ? pl::gcdext_query(na, nb, want, limits(), p) : pl::gcd_query(na, nb, limits(), p)).ok()) return;
    point_facts f;
    f.route = "gcd_method " + std::to_string(unsigned(p.method));
    auto run = [&](const sbn4::exec &e, unsigned s) {
        if (ext) {
            pl::signed_limbs x{xs.data(), 0, false}, y{ys.data(), 0, false};
            (void)pl::gcdext_execute(p, e, g.data(), &x, &y, a.v[s].data(), b.v[s].data());
        } else {
            (void)pl::gcd_execute(p, e, g.data(), a.v[s].data(), b.v[s].data());
        }
    };
    scan(f, p.frame_bytes, [&](const sbn4::exec &e) { run(e, 0); });
    unsigned s = 0;
    measure(op, "query", n, f, [&] {
        pl::gcd_plan t;
        (void)(ext ? pl::gcdext_query(na, nb, want, limits(), t) : pl::gcd_query(na, nb, limits(), t));
    });
    measure(op, "execute", n, f, [&] { s ^= 1; run(E(), s); });
    measure(op, "fresh", n, f, [&] {
        s ^= 1;
        size_t gn = 0;
        if (ext) {
            sbn4::signed_limbs x{xs.data(), 0, false}, y{ys.data(), 0, false};
            (void)sbn4::gcdext(E(), g.data(), gn, &x, &y, a.v[s].data(), na, b.v[s].data(), nb);
        } else {
            (void)sbn4::gcd(E(), g.data(), gn, a.v[s].data(), na, b.v[s].data(), nb);
        }
    });
}
void op_radix(int64_t n, bool parse) {
    slots a;
    a.fill(size_t(n));
    const pl::format_shape fs{10, uint64_t(n), 0, 0, pl::radix_mode::exact};
    pl::format_plan fp;
    if (!pl::format_query(fs, nullptr, limits(), fp).ok()) return;
    std::vector<uint8_t> text[2];
    for (unsigned s = 0; s < 2; ++s) {
        text[s].resize(fp.layout.bytes);
        pl::format_execute(fp, E(), text[s].data(), a.v[s].data());
    }
    const uint64_t digits = fp.layout.integer_digits;
    std::vector<limb> back(size_t(n) + 8);
    unsigned s = 0;
    point_facts f;
    if (!parse) {
        f.route = "format";
        scan(f, fp.frame_bytes, [&](const sbn4::exec &e) { (void)pl::format_execute(fp, e, text[0].data(), a.v[0].data()); });
        measure("plan_format", "query", n, f, [&] { pl::format_plan t; (void)pl::format_query(fs, nullptr, limits(), t); });
        measure("plan_format", "execute", n, f, [&] { s ^= 1; (void)pl::format_execute(fp, E(), text[s].data(), a.v[s].data()); });
        measure("plan_format", "fresh", n, f, [&] {
            s ^= 1;
            sbn4::format_result r{};
            (void)sbn4::format(E(), text[s].data(), r, a.v[s].data(), fs);
        });
        return;
    }
    const pl::parse_shape ps{10, digits, 0, 0};
    pl::parse_plan pp;
    if (!pl::parse_query(ps, nullptr, limits(), pp).ok()) return;
    back.resize(pp.limbs + 8);
    f.route = "parse";
    scan(f, pp.frame_bytes, [&](const sbn4::exec &e) { (void)pl::parse_execute(pp, e, back.data(), text[0].data()); });
    measure("plan_parse", "query", n, f, [&] { pl::parse_plan t; (void)pl::parse_query(ps, nullptr, limits(), t); });
    measure("plan_parse", "execute", n, f, [&] { s ^= 1; (void)pl::parse_execute(pp, E(), back.data(), text[s].data()); });
    measure("plan_parse", "fresh", n, f, [&] {
        s ^= 1;
        uint64_t bad = 0;
        (void)sbn4::parse(E(), back.data(), bad, text[s].data(), ps);
    });
}
// fp: k = n limbs, operands in [1/2, 1) of k limbs, leps = -64 k
template <class Plan, class Q, class X, class F>
void fp_op(const char *op, int64_t k, Q &&query, X &&execute, F &&fresh) {
    slots a, b;
    a.fill(size_t(k)), b.fill(size_t(k));
    std::vector<limb> z(size_t(k) + 16);
    Plan p{};
    if (!query(p).ok()) return;
    point_facts f;
    if constexpr (requires { p.method; }) f.route = "method " + std::to_string(unsigned(p.method));
    else f.route = "trig";
    auto fx = [&](slots &v, unsigned s) { return sbn4::fp::fx{v.v[s].data(), 0, uint64_t(k)}; };
    scan(f, p.frame_bytes, [&](const sbn4::exec &e) { (void)execute(p, e, z.data(), fx(a, 0), fx(b, 0)); });
    unsigned s = 0;
    measure(op, "query", k, f, [&] { Plan t{}; (void)query(t); });
    measure(op, "execute", k, f, [&] { s ^= 1; (void)execute(p, E(), z.data(), fx(a, s), fx(b, s)); });
    measure(op, "fresh", k, f, [&] { s ^= 1; (void)fresh(z.data(), fx(a, s), fx(b, s)); });
}
void op_fp(const char *op, int64_t k) {
    namespace F = sbn4::fp;
    const int64_t leps = -64 * k;
    using fx = F::fx;
    sbn4::fp::fxr o{};
    if (!strcmp(op, "plan_fdiv"))
        fp_op<pl::fp_plan>(op, k, [&](pl::fp_plan &p) { return pl::fp_div_query(k, k, limits(), p); },
                           [&](const pl::fp_plan &p, const sbn4::exec &e, limb *z, const fx &a, const fx &b) { return pl::fp_div_execute(p, e, z, a, b); },
                           [&](limb *z, const fx &a, const fx &b) { return F::div(E(), o, z, a, b, leps); });
    else if (!strcmp(op, "plan_fsqrt"))
        fp_op<pl::fp_plan>(op, k, [&](pl::fp_plan &p) { return pl::fp_sqrt_query(k, k, limits(), p); },
                           [&](const pl::fp_plan &p, const sbn4::exec &e, limb *z, const fx &a, const fx &) { return pl::fp_sqrt_execute(p, e, z, a); },
                           [&](limb *z, const fx &a, const fx &) { return F::sqrt(E(), o, z, a, leps); });
    else if (!strcmp(op, "plan_fexp"))
        fp_op<pl::fp_exp_plan>(op, k, [&](pl::fp_exp_plan &p) { return pl::fp_exp_query(k, false, limits(), p); },
                               [&](const pl::fp_exp_plan &p, const sbn4::exec &e, limb *z, const fx &a, const fx &) { return pl::fp_exp_execute(p, e, z, a); },
                               [&](limb *z, const fx &a, const fx &) { return F::exp(E(), o, z, a, leps); });
    else if (!strcmp(op, "plan_flog"))
        fp_op<pl::fp_log_plan>(op, k, [&](pl::fp_log_plan &p) { return pl::fp_log_query(k, false, limits(), p); },
                               [&](const pl::fp_log_plan &p, const sbn4::exec &e, limb *z, const fx &a, const fx &) { return pl::fp_log_execute(p, e, z, a); },
                               [&](limb *z, const fx &a, const fx &) { return F::log(E(), o, z, a, leps); });
    else
        fp_op<pl::fp_trig_plan>(op, k, [&](pl::fp_trig_plan &p) { return pl::fp_trig_query(k, pl::fp_trig_fn::sin, limits(), p); },
                                [&](const pl::fp_trig_plan &p, const sbn4::exec &e, limb *z, const fx &a, const fx &) { return pl::fp_trig_execute(p, e, z, a); },
                                [&](limb *z, const fx &a, const fx &) { return F::sin(E(), o, z, a, leps); });
}
void op_pi(int64_t n) {
    namespace se = sbn4::series;
    const int64_t leps = -64 * n;
    auto p = std::make_unique<se::constant_plan>(), t = std::make_unique<se::constant_plan>();
    const se::series_limits lim{g_reg.stack().room(1), 1};
    if (!se::constant_query(se::constant_id::pi, leps, lim, {}, *p).ok()) return;
    std::vector<limb> z(size_t(n) + 16);
    point_facts f;
    f.route = "pi";
    scan(f, p->frame_bytes, [&](const sbn4::exec &e) { (void)se::constant_execute(*p, e, z.data()); });
    measure("plan_pi", "query", n, f, [&] { (void)se::constant_query(se::constant_id::pi, leps, lim, {}, *t); });
    measure("plan_pi", "execute", n, f, [&] { (void)se::constant_execute(*p, E(), z.data()); });
    measure("plan_pi", "fresh", n, f, [&] {
        (void)se::constant_query(se::constant_id::pi, leps, lim, {}, *t);
        (void)se::constant_execute(*t, E(), z.data());
    });
}

struct op_entry {
    const char *label;
    int64_t nmax;
};
// the maxima: about two minutes a method on the 1/16-octave grid (bh's budget)
const op_entry ops[] = {
    {"plan_mul", 1 << 18},     {"plan_sqr", 1 << 18},   {"plan_mulmid", 1 << 17}, {"plan_divrem", 1 << 17},
    {"plan_sqrtrem", 1 << 17}, {"plan_gcd", 1 << 15},   {"plan_gcdext", 1 << 14}, {"plan_format", 1 << 16},
    {"plan_parse", 1 << 16},   {"plan_fdiv", 1 << 16},  {"plan_fsqrt", 1 << 16},  {"plan_fexp", 1 << 14},
    {"plan_flog", 1 << 14},    {"plan_fsin", 1 << 13},  {"plan_pi", 1 << 15},
};
void run_op(const char *label, int64_t n) {
    if (!strcmp(label, "plan_mul") || !strcmp(label, "plan_sqr")) op_mul(n, !strcmp(label, "plan_sqr"));
    else if (!strcmp(label, "plan_mulmid")) op_mulmid(n);
    else if (!strcmp(label, "plan_divrem")) op_divrem(n);
    else if (!strcmp(label, "plan_sqrtrem")) op_sqrtrem(n);
    else if (!strcmp(label, "plan_gcd") || !strcmp(label, "plan_gcdext")) op_gcd(n, !strcmp(label, "plan_gcdext"));
    else if (!strcmp(label, "plan_format") || !strcmp(label, "plan_parse")) op_radix(n, !strcmp(label, "plan_parse"));
    else if (!strcmp(label, "plan_pi")) op_pi(n);
    else op_fp(label, n);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "time")) {
        std::fprintf(stderr, "usage: plantime time [n ...]\n");
        return 2;
    }
    std::vector<int64_t> given;
    for (int i = 2; i < argc; ++i) given.push_back(atoll(argv[i]));
    const int64_t cap = atoll(env_or("NMAX", "0"));
    if (const char *v = getenv("BEST")) g_best = std::max(1, atoi(v));
    if (const char *v = getenv("WARM")) g_warm = std::max(0, atoi(v));
    if (const char *v = getenv("TMIN")) g_tmin = std::max(1.0, atof(v));
    {
        sbn4::region_options o;
        o.bytes = uint64_t(16) << 30;
        if (!g_reg.create(o).ok()) return 5;
    }
    calib_tsc();
    std::printf("{\"t\":\"run\",\"bench\":\"v4plan\",\"harness\":\"v4-plantime-1\",\"timer\":\"aperf\",\"dims\":[\"n\"],"
                "\"units\":{\"ns\":\"ns\",\"us\":\"ns/1000\",\"cyc/limb\":\"cyc/n\"},\"modes\":{"
                "\"query\":\"the plan-layer query alone, with the one call's limits (the region's room, one rank)\","
                "\"execute\":\"the plan's execution (its prepare and sub-plans inside) on the region\","
                "\"fresh\":\"the public one call (query and execution)\"},"
                "\"facts\":{\"quote\":{\"kind\":\"num\",\"desc\":\"the plan's frame bytes (its quote)\"},"
                "\"peak\":{\"kind\":\"num\",\"desc\":\"the frame's high-water mark in a frame of exactly the quote\"},"
                "\"touched\":{\"kind\":\"num\",\"desc\":\"the highest byte written there (a poison scan)\"},"
                "\"route\":{\"kind\":\"cat\",\"desc\":\"the plan's method or algorithm\"}}}\n");
    for (const op_entry &o : ops) {
        if (!want(o.label)) continue;
        std::vector<int64_t> ns = given;
        if (ns.empty())
            for (int i = 0;; ++i) {
                const int64_t n = int64_t(std::lround(16.0 * std::exp2(double(i) / 16.0)));
                if (n > o.nmax || (cap && n > cap)) break;
                if (ns.empty() || ns.back() != n) ns.push_back(n);
            }
        for (int64_t n : ns) run_op(o.label, n);
    }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
