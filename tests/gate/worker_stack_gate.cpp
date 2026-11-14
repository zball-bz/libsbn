// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 01 "工作线程" / 02 "线程" (refactor R2, bench/runs/2026-11-11_backstops): what every entry that can run parts on a
// team takes of a worker's stack. stack_gate measures the caller's machine stack; nothing measured the workers', whose
// default is team_options::stack_bytes (256 KiB) and below which there is a guard (team.cpp). Each tier C entry (the
// products, mulmid, division, square root, the gcd family, radix both ways, the fp one calls and their team planner, the
// constants and series, the sieves, Bernoulli, Gamma, p(n)) runs through an exec whose team has painted stacks, at the
// 1/2-octave sizes of stack_gate's gate maxima on 2 and 4 ranks (`extended`: 4 ranks on to the extended maxima, and 8
// and 16 at the gate's sizes where the process has that many CPUs: WSG_CPUS names them, in rank order), its queries made
// with the team's width; the peak per entry and width is the largest team_stack_used over the workers. The stacks are
// 1 MiB, so a chain past the default is measured instead of stopped at the guard; the check is against the default.
// For plans that declare worker_stack_bytes (mul, sqr, mulmid, gcd, gcdext, jacobi, the constants, series, harmonic) a
// fresh team per size, and that size's peak against its plan's declaration (a declaration of 0: the plan uses no team,
// and no worker may have run). Each entry and width gets a fresh team (team_prepare paints its stacks). Entries over the
// default or over their declaration are findings (refactor R2's README lists them); the gate fails on them.
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "gen/entries.hpp"
#include "nt/poly_sieve.hpp"
#include "nt/prime_sieve.hpp"
#include "partitions/pn.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "region/region.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/harmonic.hpp"
#include "series/plan.hpp"
#include "special/bernoulli.hpp"
#include "special/gamma.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <sched.h>
#include <set>
#include <string>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
namespace se = sbn4::series;
using job = std::function<void()>;
// A run at size n on w ranks: the job (operands and plans made first), and the declaration of its plan's workers' stack
// (declares: the entry's plan has one; 0 there: the plan takes no team; none: the query refused, nothing declared).
constexpr uint64_t none = ~uint64_t(0);
struct made {
    job run;
    uint64_t declared = none;
};
struct runner {
    const char *name;
    size_t gate_max, extended_max;
    bool declares;
    std::function<made(size_t n, unsigned w)> make;
};

constexpr size_t default_stack = size_t(256) << 10;   // team_options::stack_bytes' default
constexpr size_t measure_stack = size_t(1) << 20;     // the painted stacks the runs take

gate::rng R(0x776f726b);
vec pool, out1, out2;
std::vector<uint8_t> text, digits;
const sbn4::exec *E = nullptr;

void sizes_for(size_t top) {
    pool.resize(4 * top + 64), out1.resize(4 * top + 64), out2.resize(4 * top + 64);
    for (auto &w : pool) w = R() | 1 | (limb(1) << 63);
    text.resize(24 * top + 4096);
    digits.assign(20 * top + 64, '7');
}
const limb *A() { return pool.data(); }
const limb *B(size_t n) { return pool.data() + 2 * n + 8; }
sbn4::fp::fx frac(size_t n) { return {pool.data(), 0, n}; }
sbn4::fp::fx frac2(size_t n) { return {pool.data() + n + 4, 0, n}; }
sbn4::fp::fx big(size_t n) { return {pool.data(), 1, n}; }
uint64_t room() { return E->stack.room(1); }

using fp1 = sbn4::status (*)(const sbn4::exec &, sbn4::fp::fxr &, limb *, const sbn4::fp::fx &, int64_t);
#define FP1(fn) [](const sbn4::exec &e, sbn4::fp::fxr &o, limb *z, const sbn4::fp::fx &x, int64_t l) { return sbn4::fp::fn(e, o, z, x, l); }
runner fp_unary(const char *name, fp1 f, bool large_x = false) {
    return {name, 4096, 65536, false, [f, large_x](size_t n, unsigned) -> made {
                return {[f, large_x, n] {
                    sbn4::fp::fxr o{};
                    (void)f(*E, o, out1.data(), large_x ? big(n) : frac(n), -64 * int64_t(n));
                }};
            }};
}
uint64_t mul_declared(size_t an, size_t bn, bool square, unsigned w) {
    sbn4::plan::mul_plan p;
    return sbn4::plan::mul_query(an, bn, square, sbn4::plan::mul_limits{room(), w}, p).ok() ? p.worker_stack_bytes : none;
}

std::vector<runner> runners() {
    namespace fp = sbn4::fp;
    namespace pl = sbn4::plan;
    std::vector<runner> r;
    const size_t I = 1 << 17, X = 1 << 20;
    r.push_back({"mul", I, X, true, [](size_t n, unsigned w) -> made {
                     return {[n] { (void)sbn4::mul(*E, out1.data(), A(), n, B(n), n); }, mul_declared(n, n, false, w)};
                 }});
    r.push_back({"sqr", I, X, true, [](size_t n, unsigned w) -> made {
                     return {[n] { (void)sbn4::sqr(*E, out1.data(), A(), n); }, mul_declared(n, n, true, w)};
                 }});
    r.push_back({"mulmid", I, X, true, [](size_t n, unsigned w) -> made {
                     pl::mulmid_plan p;
                     const uint64_t d = pl::mulmid_query(2 * n, n, pl::mul_limits{room(), w}, p).ok() ? p.product.worker_stack_bytes : none;
                     return {[n] { (void)sbn4::mulmid(*E, out1.data(), A(), 2 * n, B(n), n); }, d};
                 }});
    r.push_back({"divrem", I, X, false, [](size_t n, unsigned) -> made {
                     return {[n] { (void)sbn4::divrem(*E, out1.data(), out2.data(), A(), 2 * n, B(n), n); }};
                 }});
    r.push_back({"div", I, X, false, [](size_t n, unsigned) -> made {
                     return {[n] { (void)sbn4::div(*E, out1.data(), A(), 2 * n, B(n), n); }};
                 }});
    r.push_back({"divexact", I, X, false, [](size_t n, unsigned) -> made {
                     return {[n] { (void)sbn4::divexact(*E, out1.data(), A(), 2 * n, B(n), n); }};
                 }});
    r.push_back({"sqrtrem", I, X, false, [](size_t n, unsigned) -> made {
                     return {[n] { (void)sbn4::sqrtrem(*E, out1.data(), out2.data(), A(), 2 * n); }};
                 }});
    r.push_back({"sqrt", I, X, false, [](size_t n, unsigned) -> made { return {[n] { (void)sbn4::sqrt(*E, out1.data(), A(), 2 * n); }}; }});
    r.push_back({"sqrtexact", I, X, false, [](size_t n, unsigned) -> made {
                     return {[n] { (void)sbn4::sqrtexact(*E, out1.data(), A(), 2 * n); }};
                 }});
    r.push_back({"gcd", I / 2, X / 2, true, [](size_t n, unsigned w) -> made {
                     pl::gcd_plan p;
                     const uint64_t d = pl::gcd_query(n, n, pl::mul_limits{room(), w}, p).ok() ? p.worker_stack_bytes : none;
                     return {[n] {
                                 size_t gn = 0;
                                 (void)sbn4::gcd(*E, out1.data(), gn, A(), n, B(n), n);
                             },
                             d};
                 }});
    r.push_back({"gcdext", I / 8, X / 16, true, [](size_t n, unsigned w) -> made {
                     pl::gcd_plan p;
                     const uint64_t d = pl::gcdext_query(n, n, pl::gcdext_x | pl::gcdext_y, pl::mul_limits{room(), w}, p).ok()
                                            ? p.worker_stack_bytes : none;
                     return {[n] {
                                 size_t gn = 0;
                                 sbn4::signed_limbs x{out2.data(), 0, false}, y{out2.data() + n + 4, 0, false};
                                 (void)sbn4::gcdext(*E, out1.data(), gn, &x, &y, A(), n, B(n), n);
                             },
                             d};
                 }});
    r.push_back({"jacobi", I / 2, X / 2, true, [](size_t n, unsigned w) -> made {
                     pl::gcd_plan p;
                     const uint64_t d = pl::jacobi_query(n, n, pl::mul_limits{room(), w}, p).ok() ? p.worker_stack_bytes : none;
                     return {[n] {
                                 int s = 0;
                                 (void)sbn4::jacobi(*E, s, A(), n, false, B(n), n);
                             },
                             d};
                 }});
    r.push_back({"format", I / 2, X / 2, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         sbn4::format_result fr{};
                         (void)sbn4::format(*E, text.data(), fr, A(), {10, n, 0, 0, sbn4::radix_mode::exact});
                     }};
                 }});
    r.push_back({"parse", I / 2, X / 2, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         uint64_t bad = 0;
                         (void)sbn4::parse(*E, out1.data(), bad, digits.data(), {10, 19 * n, 0, 0});
                     }};
                 }});
    r.push_back({"fp_mul_call", 4096, 1 << 18, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         fp::fxr o{};
                         (void)fp::mul(*E, o, out1.data(), frac(n), frac2(n), -64 * int64_t(n));
                     }};
                 }});
    r.push_back(fp_unary("fp_sqr_call", FP1(sqr)));
    r.push_back(fp_unary("fp_inv_call", FP1(inv)));
    r.push_back({"fp_div_call", 4096, 1 << 18, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         fp::fxr o{};
                         (void)fp::div(*E, o, out1.data(), frac(n), frac2(n), -64 * int64_t(n));
                     }};
                 }});
    r.push_back(fp_unary("fp_sqrt_call", FP1(sqrt)));
    r.push_back(fp_unary("fp_rsqrt_call", FP1(rsqrt)));
    r.push_back(fp_unary("fp_cbrt_call", FP1(cbrt)));
    r.push_back(fp_unary("fp_exp_call", FP1(exp)));
    r.push_back(fp_unary("fp_expm1_call", FP1(expm1)));
    r.push_back(fp_unary("fp_log_call", FP1(log)));
    r.push_back(fp_unary("fp_log1p_call", FP1(log1p)));
    for (auto [name, f] : {std::pair<const char *, fp1>{"fp_sin_call", FP1(sin)}, {"fp_cos_call", FP1(cos)},
                           {"fp_tan_call", FP1(tan)}, {"fp_atan_call", FP1(atan)}, {"fp_asin_call", FP1(asin)},
                           {"fp_acos_call", FP1(acos)}, {"fp_sinh_call", FP1(sinh)}, {"fp_cosh_call", FP1(cosh)},
                           {"fp_tanh_call", FP1(tanh)}, {"fp_asinh_call", FP1(asinh)}, {"fp_atanh_call", FP1(atanh)}})
        r.push_back(fp_unary(name, f));
    r.push_back(fp_unary("fp_acosh_call", FP1(acosh), true));
    r.push_back({"fp_atan2_call", 4096, 65536, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         fp::fxr o{};
                         (void)fp::atan2(*E, o, out1.data(), frac(n), frac2(n), -64 * int64_t(n));
                     }};
                 }});
    r.push_back({"fp_pow_call", 4096, 65536, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         static const limb half = limb(1) << 63;
                         fp::fxr o{};
                         (void)fp::pow(*E, o, out1.data(), frac(n), {&half, 0, 1}, -64 * int64_t(n));
                     }};
                 }});
    r.push_back({"fp_root_call", 4096, 65536, false, [](size_t n, unsigned) -> made {
                     return {[n] {
                         fp::fxr o{};
                         (void)fp::root(*E, o, out1.data(), frac(n), 7, -64 * int64_t(n));
                     }};
                 }});
    // constants and series (n: the precision's limbs), queried for w ranks
    r.push_back({"constant", 16384, 1 << 19, true, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<se::constant_plan>();
                     if (!se::constant_query(se::constant_id::pi, -64 * int64_t(n), {0, w}, {}, *p).ok()) return {};
                     return {[p] { (void)se::constant_execute(*p, *E, out1.data()); }, p->worker_stack_bytes};
                 }});
    r.push_back({"constant_digits", 8192, 1 << 18, true, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<se::digits_plan>();
                     if (!se::constant_digits_query(se::constant_id::e, 19 * n, {0, w}, {}, *p).ok()) return {};
                     return {[p] { (void)se::constant_digits(*p, *E, text.data()); }, p->value.worker_stack_bytes};
                 }});
    r.push_back({"series", 16384, 1 << 19, true, [](size_t n, unsigned w) -> made {
                     auto F = std::make_shared<se::series_facts>();
                     auto p = std::make_shared<se::series_plan>();
                     if (!se::series_analyze(se::chudnovsky(), *F).ok() || !se::series_query(*F, 64.0 * double(n), {0, w}, {}, *p).ok())
                         return {};
                     return {[p] {
                                 se::value vn{out1.data(), 0, 0, 0, 0}, vd{out2.data(), 0, 0, 0, 0};
                                 se::series_execute(*p, *E, vn, vd);
                             },
                             p->worker_stack_bytes};
                 }});
    r.push_back({"harmonic", 8192, 1 << 17, true, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<se::harmonic_plan>();
                     uint64_t h = 16;
                     while (h < 64 * uint64_t(n) / 11) h *= 2;
                     if (!se::harmonic_query(h, se::harmonic_terms(h, 64.0 * double(n)), 64.0 * double(n), {0, w}, {}, *p).ok())
                         return {};
                     return {[p] {
                                 const size_t q = out1.size() / 4;
                                 se::harmonic_value v{{out1.data(), 0, 0, 0, 0}, {out1.data() + q, 0, 0, 0, 0},
                                                      {out1.data() + 2 * q, 0, 0, 0, 0}, {out1.data() + 3 * q, 0, 0, 0, 0}};
                                 se::harmonic_execute(*p, *E, v);
                             },
                             p->worker_stack_bytes};
                 }});
    // the sieves (n: thousands of numbers, at 2^40)
    // (sizes to 2^14: the prime sieve gives a rank 2^22 numbers at least, so 2^24 reach four ranks)
    r.push_back({"prime_sieve_count", 1 << 14, 1 << 16, false, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<sbn4::nt::prime_sieve_plan>();
                     const uint64_t a = uint64_t(1) << 40;
                     if (!sbn4::nt::prime_sieve_query(a, a + 1000 * uint64_t(n), {0, w}, *p).ok()) return {};
                     return {[p] { (void)sbn4::nt::prime_sieve_count(*p, *E); }};
                 }});
    r.push_back({"prime_sieve_generate", 1 << 14, 1 << 16, false, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<sbn4::nt::prime_sieve_plan>();
                     const uint64_t a = uint64_t(1) << 40;
                     if (!sbn4::nt::prime_sieve_query(a, a + 1000 * uint64_t(n), {0, w}, *p).ok()) return {};
                     return {[p] { (void)sbn4::nt::prime_sieve_generate(*p, *E, out1.data(), out1.size()); }};
                 }});
    r.push_back({"poly_sieve", 1 << 13, 1 << 15, false, [](size_t n, unsigned w) -> made {
                     struct state {
                         sbn4::nt::poly_form f[2] = {sbn4::nt::linear_form(6, 1), sbn4::nt::linear_form(6, 5)};
                         sbn4::nt::poly_sieve_plan plan{};
                         std::vector<uint8_t> table, prep;
                         sbn4::nt::poly_roots roots{};
                     };
                     auto s = std::make_shared<state>();
                     const sbn4::nt::poly_sieve_spec spec{s->f, 2, 1, 1 + 1000 * uint64_t(n), 0};
                     if (!sbn4::nt::poly_sieve_query(spec, {0, w}, s->plan).ok()) return {};
                     s->table.resize(s->plan.table_bytes + 64), s->prep.resize(s->plan.prepare_bytes + 64);
                     auto align = [](std::vector<uint8_t> &v) { return v.data() + ((64 - uintptr_t(v.data()) % 64) % 64); };
                     sbn4::frame f(align(s->prep), s->plan.prepare_bytes);
                     s->roots = sbn4::nt::poly_sieve_prepare(s->plan, sbn4::exec{f}, align(s->table));
                     return {[s] {
                         sbn4::nt::poly_sieve_run(s->plan, s->roots, *E, [](void *, unsigned, const sbn4::nt::poly_chunk &) {}, nullptr);
                     }};
                 }});
    r.push_back({"partitions", 1 << 12, 1 << 18, false, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<sbn4::partitions::pn_plan>();
                     if (!sbn4::partitions::pn_query(1000 * uint64_t(n) + 1, {0, w, 0}, *p).ok()) return {};
                     return {[p] {
                         sbn4::partitions::pn_report rep;
                         (void)sbn4::partitions::pn_execute(*p, *E, out1.data(), rep);
                     }};
                 }});
    r.push_back({"bernoulli", 1 << 12, 1 << 15, false, [](size_t n, unsigned w) -> made {
                     auto p = std::make_shared<sbn4::special::bernoulli_plan>();
                     if (!sbn4::special::bernoulli_query(0, n, {0, w}, *p).ok()) return {};
                     auto st = std::make_shared<vec>(p->table_bytes / 8 + 1);
                     return {[p, st] {
                         sbn4::special::bernoulli_table t;
                         (void)sbn4::special::bernoulli_execute(*p, *E, st->data(), t);
                     }};
                 }});
    r.push_back({"gamma", 64, 1024, false, [](size_t n, unsigned) -> made {
                     auto xs = std::make_shared<vec>(n + 1);
                     std::memcpy(xs->data(), pool.data(), n * 8);
                     (*xs)[n] = 3000;
                     return {[n, xs] {
                         sbn4::fp::fxr o{};
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), frac(n), -64 * int64_t(n), sbn4::special::gamma_fn::gamma);
                         const sbn4::fp::fx xn{xs->data(), 1, uint64_t(n + 1) | sbn4::fp::sign_bit};
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), xn, 14 - 64 * int64_t(n), sbn4::special::gamma_fn::lgamma);
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), frac(n), -64 * int64_t(n), sbn4::special::gamma_fn::digamma);
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), xn, -64 * int64_t(n), sbn4::special::gamma_fn::digamma);
                     }};
                 }});
    return r;
}

std::vector<int> allowed;   // the process's CPUs at the start (before the caller pins itself to the first)
std::vector<int> team_cpus(unsigned width) {
    std::vector<int> c;
    for (unsigned r = 0; r < width; ++r) c.push_back(allowed[r % allowed.size()]);   // (more ranks than CPUs: shared)
    return c;
}

// A team of w ranks with painted measure_stack stacks in caller storage, prepared fresh (team_prepare paints).
struct painted_team {
    std::vector<int> cpus;
    std::vector<uint8_t> store;
    sbn4::team *t = nullptr;
    explicit painted_team(unsigned w) : cpus(team_cpus(w)) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = w;
        o.stack_bytes = measure_stack;
        o.paint_stacks = true;
        store.resize(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&t, o, store.data(), store.size()).ok());
        if (t) sbn4::team_run(sbn4::team_all(t), [](void *, unsigned, unsigned) {}, nullptr);   // (every worker in its wait)
    }
    ~painted_team() { sbn4::team_destroy(t); }
    size_t peak() const {
        size_t p = 0;
        for (unsigned r = 1; t && r < t->width; ++r) p = std::max(p, sbn4::team_stack_used(t, r));
        return p;
    }
};

struct row {
    std::string entry;
    unsigned width;
    size_t base, peak, at, declared_max;   // base: an idle worker's (worker_main, its wait, the thread's descriptor); at: 0
                                           // if no run went deeper than that
    unsigned runs;
    uint64_t regions;                      // regions and forks the runs led on the team (0: no part ran on a worker)
};

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    if (gate::asan || gate::tsan) {   // (as stack_gate: instrumented frames, fake stacks)
        std::printf("worker_stack_gate: skipped under a sanitizer\n");
        return gate::finish("worker_stack_gate");
    }
    struct pass {
        unsigned w;
        bool large;   // from the gate's maximum to the extended one (else 1 .. the gate's maximum)
    };
    std::vector<pass> passes = extended ? std::vector<pass>{{8, false}, {16, false}, {4, true}}
                                        : std::vector<pass>{{2, false}, {4, false}};
    {   // the caller runs on cpus[0] (team.hpp; a floating caller shares a CPU with a spinning worker: every wait a yield)
        cpu_set_t s;
        if (const char *order = std::getenv("WSG_CPUS")) {   // (a probe on more CPUs: their rank order, e.g. bh's w16)
            for (const char *p = order; *p;) {
                allowed.push_back(int(std::strtol(p, const_cast<char **>(&p), 10)));
                if (*p == ',') ++p;
            }
        } else if (sched_getaffinity(0, sizeof s, &s) == 0) {
            for (int i = 0; i < CPU_SETSIZE; ++i)
                if (CPU_ISSET(i, &s)) allowed.push_back(i);
        }
        if (allowed.empty()) allowed.push_back(0);
        CPU_ZERO(&s);
        CPU_SET(allowed[0], &s);
        CHECK(sched_setaffinity(0, sizeof s, &s) == 0);
    }
    for (int i = 2; i < argc; ++i) passes.push_back({unsigned(std::atoi(argv[i])), false});   // (probes: more widths)
    const std::vector<runner> rs = runners();
    size_t top = 0;
    for (const runner &r : rs) top = std::max(top, extended ? r.extended_max : r.gate_max);
    sizes_for(std::max<size_t>(top, 1 << 17));
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(extended ? 48 : 4) << 30;
    CHECK(reg.create(o).ok());
    // every tier C entry has a runner
    std::set<std::string> have;
    for (const runner &r : rs) have.insert(r.name);
    for (const sbn4::spec::entry *x : sbn4::spec::all)
        if (x->t == sbn4::spec::tier::C) CHECK_MSG(have.count(x->name), "entry %s (tier C): no runner in worker_stack_gate", x->name);
    std::vector<row> rows;   // (a pass of the extended maxima: its rows' n past the gate's)
    size_t runs = 0;
    for (const pass &ps : passes) {
        if (ps.w > allowed.size()) {   // (more ranks than CPUs: every barrier a yield, a pass of minutes; the probe in
                                       // the run's README gives WSG_CPUS its 16 CPUs)
            std::printf("worker_stack_gate: width %u skipped: %zu CPUs (WSG_CPUS names more)\n", ps.w, allowed.size());
            continue;
        }
        for (const runner &r : rs) {
            const unsigned w = ps.w;
            row out{r.name, w, SIZE_MAX, 0, 0, 0, 0, 0};
            const double tr = gate::seconds();
            const size_t lo = ps.large ? r.gate_max : 1, hi = ps.large ? r.extended_max : r.gate_max;
            std::unique_ptr<painted_team> shared;
            if (!r.declares) shared = std::make_unique<painted_team>(w);
            for (double s = double(lo); s <= double(hi) * 1.0001; s *= 1.41421356237) {
                const size_t n = size_t(s + 0.5);
                std::unique_ptr<painted_team> own;
                if (r.declares) own = std::make_unique<painted_team>(w);
                painted_team &T = r.declares ? *own : *shared;
                const sbn4::exec e{reg.stack(), sbn4::team_all(T.t)};
                E = &e;
                const made m = r.make(n, w);
                if (!m.run) continue;
                const size_t before = T.peak();
                out.base = std::min(out.base, before);
                const uint64_t regions = sbn4::team_regions(T.t);
                m.run();
                out.regions += sbn4::team_regions(T.t) - regions;
                ++runs, ++out.runs;
                const size_t p = T.peak();
                if (p > out.peak) out.peak = p, out.at = p > before ? n : 0;
                if (r.declares && m.declared != none) {
                    out.declared_max = std::max<size_t>(out.declared_max, size_t(m.declared));
                    // (the peak includes what the worker had before the run, worker_main's frames and the thread's
                    // descriptor: a declaration covers them, as team-api.md 9 measured it; one of 0, no team: no worker ran)
                    if (m.declared)
                        CHECK_MSG(p <= m.declared, "%s n %zu w %u: workers' stack %zu B > the plan's worker_stack_bytes %llu",
                                  r.name, n, w, p, (unsigned long long)m.declared);
                    else
                        CHECK_MSG(p == before, "%s n %zu w %u: the plan declares no team, the workers' stack grew %zu -> %zu B",
                                  r.name, n, w, before, p);
                }
            }
            CHECK_MSG(out.peak <= default_stack, "%s w %u: workers' stack %zu B at %zu > the default %zu", r.name, w, out.peak,
                      out.at, default_stack);
            if (std::getenv("WSG_TRACE")) std::printf("trace %-22s w %u %.3f s, peak %zu\n", r.name, w, gate::seconds() - tr, out.peak);
            rows.push_back(out);
        }
    }
    // the table (bench/runs/2026-11-11_backstops/worker_stack.txt): entry, width, peak, at n (none: no part ran on a
    // worker), an idle worker's bytes, the runs, the plans' largest declaration
    std::printf("worker_stack_gate%s: entry width peak_B at_n idle_B runs team_regions declared_B\n", extended ? " extended" : "");
    for (const row &x : rows)
        std::printf("worker_stack_gate: %-22s %2u %7zu %8s %6zu %3u %8llu %s\n", x.entry.c_str(), x.width, x.peak,
                    x.at ? std::to_string(x.at).c_str() : "none", x.base, x.runs, (unsigned long long)x.regions,
                    x.declared_max ? std::to_string(x.declared_max).c_str() : "-");
    std::printf("worker_stack_gate%s: %zu entries x %zu passes, %zu runs, %.2f s\n", extended ? " extended" : "", rs.size(),
                passes.size(), runs, gate::seconds() - t0);
    return gate::finish("worker_stack_gate");
}
