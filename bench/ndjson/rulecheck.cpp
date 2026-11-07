// SPDX-License-Identifier: LGPL-3.0-or-later
// rulecheck: the rules' choices against every candidate they choose from (bh NDJSON, harness v4-rulecheck-2; contract
// 05 "规则质量" and "阈值处的平滑", docs/contracts/checks.md 05-7, 05-8). At each n of the 1/16-octave grid, each
// candidate's fresh cost (its query, forced, and its execution in one timed call) and the rule's (the default query and
// execution): series v4 (lib libsbn, ver V4_VER) is the rule, lib libsbn/diag ver V4_VER.<candidate> each candidate.
// In bh, rq_X:libsbn:V / rq_X:*best* is the rule's choice over the best candidate per shape (05-7); where the rule's
// choice changes between neighbouring points (the route fact), both candidates are timed on both sides (05-8).
//   rq_divrem (2n / n, remainder): school, single, blocks, each residue low / ring / split where it differs;
//   rq_sqrtrem (2n limbs): word (to 4 limbs), single with residue low / ring;
//   rq_gcd (n, 15n/16): small (Lehmer), hgcd (the default switches); rq_jacobi the same for the symbol (a / m), m odd;
//   rq_finv, rq_fdiv, rq_fsqrt, rq_frsqrt (k = n limbs): every fp_method the forced query admits.
// A candidate slower than CAP cycles (2e8: 50 ms) a call stops at that n (a skip record) and is not tried above it.
// Timing: APERF cycles, one sizing call, a warm batch, then BEST (3) rounds of one batch (about TMIN, 2e6 cycles) per
// candidate in a rotated order; each candidate's fastest batch.
// usage: rulecheck time [n ...]; env OPS (bh labels), NMAX, BEST, TMIN, CAP.
#include "plan/div.hpp"
#include "plan/fp.hpp"
#include "plan/gcd.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <string>
#include <vector>
#include <x86intrin.h>

namespace {

using limb = uint64_t;
namespace pl = sbn4::plan;

double tsc_ghz;
int g_best = 3;
double g_tmin = 2e6, g_cap = 2e8;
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

void labels(const char *op, const std::string &cand) {
    if (cand.empty())
        std::printf("\"op\":\"%s\",\"lib\":\"libsbn\",\"ver\":\"%s\",\"code\":\"%s\"", op, env_or("V4_VER", "v4-rule"),
                    env_or("V4_CODE", "-"));
    else
        std::printf("\"op\":\"%s\",\"lib\":\"libsbn/diag\",\"ver\":\"%s.%s\",\"code\":\"%s\"", op, env_or("V4_VER", "v4-rule"),
                    cand.c_str(), env_or("V4_CODE", "-"));
}
void emit(const char *op, const std::string &cand, int64_t n, double cyc, double ghz, long calls, const std::vector<double> &reps,
          const std::string &route, double cost) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"fresh\",\"a\":{", cand.empty() ? "rule" : cand.c_str());
    labels(op, cand);
    std::printf("},\"x\":[%lld],\"cyc\":%.3f,\"ghz\":%.4f,\"clk\":\"aperf\",\"k\":%ld,\"reps\":[", (long long)n, cyc, ghz, calls);
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.2f", i ? "," : "", reps[i]);
    std::printf("],\"facts\":{\"route\":\"%s\"},\"cost_s\":%.6f}\n", route.c_str(), cost);
    std::fflush(stdout);
}
void emit_skip(const char *op, const std::string &cand, int64_t n, const char *why) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"fresh\",\"a\":{", cand.empty() ? "rule" : cand.c_str());
    labels(op, cand);
    std::printf("},\"x\":[%lld],\"skip\":\"%s\"}\n", (long long)n, why);
}
std::vector<limb> randv(size_t n) {
    std::vector<limb> v(n);
    for (auto &x : v) x = rnd();
    v.back() |= limb(1) << 63;
    return v;
}

// One operation: its candidates (a name and a forced query) and the rule's (an empty name), each timed as query +
// execution; `dead` the candidates past the cap at a smaller n. Interleaved (2026-11-07: measured one after the other,
// the first, the rule, read 3-10 % slower than a forced candidate with a byte-identical plan): every candidate sized
// and warmed, then BEST rounds of one batch each, the round's order rotated; each candidate's fastest batch.
template <class P> struct candidate {
    std::string name;
    std::function<sbn4::status(P &)> query;
};
template <class P, class X>
void run_op(const char *op, int64_t n, std::vector<candidate<P>> &cands, std::vector<std::string> &dead,
            std::function<std::string(const P &)> route, X &&execute) {
    struct live {
        const candidate<P> *c;
        std::string route;
        long reps = 1;
        std::vector<double> per;
        uint64_t a0 = 0, m0 = 0, w0 = 0;
    };
    std::vector<live> L;
    for (const candidate<P> &c : cands) {
        if (std::find(dead.begin(), dead.end(), c.name) != dead.end()) continue;
        P p{};
        if (!c.query(p).ok()) continue;   // (this candidate does not run this shape)
        live l{};
        l.c = &c, l.route = route(p);
        L.push_back(l);
    }
    auto call = [&](const live &l) {
        P q{};
        (void)l.c->query(q);
        execute(q);
    };
    std::vector<live> T;
    for (live &l : L) {   // size each (one call above the cap: stop it here and above)
        l.a0 = rdpru(1), l.m0 = rdpru(0), l.w0 = __rdtsc();
        const uint64_t t0 = clk();
        call(l);
        const uint64_t one = clk() - t0;
        if (double(one) > g_cap) {
            emit_skip(op, l.c->name, n, "one call above the cap (CAP cycles)");
            if (!l.c->name.empty()) dead.push_back(l.c->name);
            continue;
        }
        l.reps = std::max(1L, long(std::ceil(g_tmin / double(one ? one : 1))));
        T.push_back(l);
    }
    for (live &l : T)
        for (long i = 0; i < l.reps; ++i) call(l);   // warm
    for (int b = 0; b < g_best; ++b)
        for (size_t j = 0; j < T.size(); ++j) {
            live &l = T[(j + size_t(b)) % T.size()];
            const uint64_t t0 = clk();
            for (long i = 0; i < l.reps; ++i) call(l);
            l.per.push_back(double(clk() - t0) / double(l.reps));
        }
    for (live &l : T) {
        const double ghz = tsc_ghz * double(rdpru(1) - l.a0) / double(rdpru(0) - l.m0);
        emit(op, l.c->name, n, *std::min_element(l.per.begin(), l.per.end()), ghz, l.reps, l.per, l.route,
             double(__rdtsc() - l.w0) / (tsc_ghz * 1e9));
    }
}

const char *div_name(pl::div_method m) {
    static const char *n[] = {"word", "school", "single", "blocks", "halves", "hensel"};
    return n[unsigned(m)];
}
const char *fp_name(unsigned m) {
    static const char *n[] = {"s_kernel", "full", "middle", "newton", "km", "halley", "km_root", "newton_spec", "km_spec", "short_div", "short_root"};
    return m < 11 ? n[m] : "?";
}

std::vector<std::string> dead_div, dead_sqrt, dead_gcd, dead_fp[4];

void op_divrem(int64_t n) {
    const size_t na = 2 * size_t(n), nb = size_t(n);
    const std::vector<limb> a = randv(na), b = randv(nb);
    std::vector<limb> q(na - nb + 1), r(nb);
    std::vector<candidate<pl::div_plan>> c;
    c.push_back({"", [&](pl::div_plan &p) { return pl::div_query(na, nb, pl::residue_want::remainder, limits(), p); }});
    for (pl::div_method m : {pl::div_method::school, pl::div_method::single, pl::div_method::blocks})
        for (int res : {-1, 0, 1, 2}) {
            if (m == pl::div_method::school && res != -1) continue;
            const std::string name = std::string(div_name(m)) + (res < 0 ? "" : res == 0 ? ".low" : res == 1 ? ".ring" : ".split");
            c.push_back({name, [=](pl::div_plan &p) {
                             return pl::div_query_method(na, nb, pl::residue_want::remainder, m, 0, limits(), p, pl::default_tuning(), res);
                         }});
        }
    run_op<pl::div_plan>("rq_divrem", n, c, dead_div,
                         [](const pl::div_plan &p) { return std::string(div_name(pl::div_method(p.method))); },
                         [&](const pl::div_plan &p) { pl::div_execute(p, E(), q.data(), r.data(), a.data(), b.data()); });
}
void op_sqrtrem(int64_t n) {
    const size_t na = 2 * size_t(n), m = size_t(n);
    const std::vector<limb> a = randv(na);
    std::vector<limb> s(m + 1), r(m + 2);
    std::vector<candidate<pl::sqrt_plan>> c;
    c.push_back({"", [&](pl::sqrt_plan &p) { return pl::sqrt_query(na, pl::root_want::remainder, limits(), p); }});
    if (na <= pl::sqrt_word_max)
        c.push_back({"word", [&](pl::sqrt_plan &p) { return pl::sqrt_query_method(na, pl::root_want::remainder, pl::sqrt_method::word, limits(), p); }});
    for (int res : {0, 1})
        c.push_back({res ? "single.ring" : "single.low", [=](pl::sqrt_plan &p) {
                         return pl::sqrt_query_method(na, pl::root_want::remainder, pl::sqrt_method::single, limits(), p,
                                                      pl::default_tuning(), res);
                     }});
    run_op<pl::sqrt_plan>("rq_sqrtrem", n, c, dead_sqrt,
                          [](const pl::sqrt_plan &p) { return std::string(p.method ? "single" : "word"); },
                          [&](const pl::sqrt_plan &p) { pl::sqrt_execute(p, E(), s.data(), r.data(), a.data()); });
}
void op_gcd(int64_t n) {
    const size_t na = size_t(n), nb = std::max<size_t>(1, size_t(n) - size_t(n) / 16);
    const std::vector<limb> a = randv(na), b = randv(nb);
    std::vector<limb> g(na + 1);
    static pl::gcd_plan big{};   // the default switches (an hgcd plan at a large size)
    if (!big.leaf) (void)pl::gcd_query(200000, 190000, limits(), big);
    std::vector<candidate<pl::gcd_plan>> c;
    c.push_back({"", [&](pl::gcd_plan &p) { return pl::gcd_query(na, nb, limits(), p); }});
    c.push_back({"small", [&](pl::gcd_plan &p) { return pl::gcd_query_forced(na, nb, pl::gcd_method::small, big.leaf, big.finish, limits(), p); }});
    c.push_back({"hgcd", [&](pl::gcd_plan &p) { return pl::gcd_query_forced(na, nb, pl::gcd_method::hgcd, big.leaf, big.finish, limits(), p); }});
    run_op<pl::gcd_plan>("rq_gcd", n, c, dead_gcd, [](const pl::gcd_plan &p) { return std::string(p.method ? "hgcd" : "small"); },
                         [&](const pl::gcd_plan &p) { (void)pl::gcd_execute(p, E(), g.data(), a.data(), b.data()); });
}
std::vector<std::string> dead_jacobi;
void op_jacobi(int64_t n) {   // (a / m), m odd, n and 15n/16 limbs
    const size_t na = size_t(n), nm = std::max<size_t>(1, size_t(n) - size_t(n) / 16);
    const std::vector<limb> a = randv(na);
    std::vector<limb> m = randv(nm);
    m[0] |= 1;
    static pl::gcd_plan big{};
    if (!big.leaf) (void)pl::jacobi_query(200000, 190000, limits(), big);
    std::vector<candidate<pl::gcd_plan>> c;
    c.push_back({"", [&](pl::gcd_plan &p) { return pl::jacobi_query(na, nm, limits(), p); }});
    c.push_back({"small", [&](pl::gcd_plan &p) { return pl::jacobi_query_forced(na, nm, pl::gcd_method::small, big.leaf, big.finish, limits(), p); }});
    c.push_back({"hgcd", [&](pl::gcd_plan &p) { return pl::jacobi_query_forced(na, nm, pl::gcd_method::hgcd, big.leaf, big.finish, limits(), p); }});
    run_op<pl::gcd_plan>("rq_jacobi", n, c, dead_jacobi, [](const pl::gcd_plan &p) { return std::string(p.method ? "hgcd" : "small"); },
                         [&](const pl::gcd_plan &p) { (void)pl::jacobi_execute(p, E(), a.data(), m.data()); });
}
// fp: which 0 inv, 1 div, 2 sqrt, 3 rsqrt; operands k limbs in [1/2, 1)
void op_fp(int which, int64_t k) {
    static const char *ops[] = {"rq_finv", "rq_fdiv", "rq_fsqrt", "rq_frsqrt"};
    const std::vector<limb> av = randv(size_t(k)), bv = randv(size_t(k));
    const sbn4::fp::fx a{av.data(), 0, uint64_t(k)}, b{bv.data(), 0, uint64_t(k)};
    std::vector<limb> z(size_t(k) + 16);
    auto rule = [=](pl::fp_plan &p) {
        return which == 0 ? pl::fp_inv_query(k, k, limits(), p) : which == 1 ? pl::fp_div_query(k, k, limits(), p)
               : which == 2 ? pl::fp_sqrt_query(k, k, limits(), p) : pl::fp_rsqrt_query(k, k, limits(), p);
    };
    std::vector<candidate<pl::fp_plan>> c;
    c.push_back({"", rule});
    for (unsigned m = 0; m < 11; ++m)
        c.push_back({fp_name(m), [=](pl::fp_plan &p) {
                         const pl::fp_method fm = pl::fp_method(m);
                         return which == 0 ? pl::fp_inv_query_method(k, k, fm, limits(), p)
                                : which == 1 ? pl::fp_div_query_method(k, k, fm, limits(), p)
                                : which == 2 ? pl::fp_sqrt_query_method(k, k, fm, limits(), p)
                                             : pl::fp_rsqrt_query_method(k, k, fm, limits(), p);
                     }});
    run_op<pl::fp_plan>(ops[which], k, c, dead_fp[which], [](const pl::fp_plan &p) { return std::string(fp_name(p.method)); },
                        [&](const pl::fp_plan &p) {
                            if (which == 0) (void)pl::fp_inv_execute(p, E(), z.data(), b);
                            else if (which == 1) (void)pl::fp_div_execute(p, E(), z.data(), a, b);
                            else if (which == 2) (void)pl::fp_sqrt_execute(p, E(), z.data(), a);
                            else (void)pl::fp_rsqrt_execute(p, E(), z.data(), a);
                        });
}

struct op_entry {
    const char *label;
    int64_t nmax;
};
const op_entry table[] = {{"rq_divrem", 1 << 16}, {"rq_sqrtrem", 1 << 16}, {"rq_gcd", 1 << 14},  {"rq_jacobi", 1 << 14}, {"rq_finv", 1 << 16},
                          {"rq_fdiv", 1 << 16},   {"rq_fsqrt", 1 << 16},  {"rq_frsqrt", 1 << 16}};

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "time")) {
        std::fprintf(stderr, "usage: rulecheck time [n ...]\n");
        return 2;
    }
    std::vector<int64_t> given;
    for (int i = 2; i < argc; ++i) given.push_back(atoll(argv[i]));
    const int64_t cap = atoll(env_or("NMAX", "0"));
    if (const char *v = getenv("BEST")) g_best = std::max(1, atoi(v));
    if (const char *v = getenv("TMIN")) g_tmin = std::max(1.0, atof(v));
    if (const char *v = getenv("CAP")) g_cap = std::max(1.0, atof(v));
    {
        sbn4::region_options o;
        o.bytes = uint64_t(8) << 30;
        if (!g_reg.create(o).ok()) return 5;
    }
    calib_tsc();
    std::printf("{\"t\":\"run\",\"bench\":\"v4rule\",\"harness\":\"v4-rulecheck-2\",\"timer\":\"aperf\",\"dims\":[\"n\"],"
                "\"units\":{\"ns\":\"ns\",\"us\":\"ns/1000\"},\"modes\":{\"fresh\":\"one query (the rule's, or a candidate's "
                "forced) and its execution per call, one rank\"},\"facts\":{\"route\":{\"kind\":\"cat\",\"desc\":\"the plan's "
                "method\"}}}\n");
    for (const op_entry &o : table) {
        if (!want(o.label)) continue;
        std::vector<int64_t> ns = given;
        if (ns.empty())
            for (int i = 0;; ++i) {
                const int64_t n = int64_t(std::lround(16.0 * std::exp2(double(i) / 16.0)));
                if (n > o.nmax || (cap && n > cap)) break;
                if (ns.empty() || ns.back() != n) ns.push_back(n);
            }
        for (int64_t n : ns) {
            if (!strcmp(o.label, "rq_divrem")) op_divrem(n);
            else if (!strcmp(o.label, "rq_sqrtrem")) op_sqrtrem(n);
            else if (!strcmp(o.label, "rq_gcd")) op_gcd(n);
            else if (!strcmp(o.label, "rq_jacobi")) op_jacobi(n);
            else op_fp(!strcmp(o.label, "rq_finv") ? 0 : !strcmp(o.label, "rq_fdiv") ? 1 : !strcmp(o.label, "rq_fsqrt") ? 2 : 3, n);
        }
    }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
