// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 01 "栈": every composite entry (spec/entries.json tier C: the integer and fp one calls, the constants and
// series, the sieves) runs on a guarded thread stack and its machine-stack peak stays within the entry's declared
// bound (stack_const: the NTT48 kernel's 160 KiB included). The gate: the 1/2-octave sizes to each runner's gate
// maximum; `extended` (config/extended.json): on to its extended maximum, where the products reach NTT48's plans of 9
// primes (about 144 KB of the kernel's stack, past 1.4M-limb products). Every tier C entry must have a runner here.
// The bounds' margins (2026-11-07, measured to 2^23 limbs, the constants to 2^21): the series trees grow about 1.6 KB
// a doubling (pi 205184 B at 2^21 limbs), NTT48's 10 primes add 1.4 KB over 9. Bernoulli and Gamma (2026-11-09): the
// pi plan's query (series::constant_query, about 255-265 KB from 10^4 bits) nests inside their quotes: bernoulli
// 265872 B (B_32768), gamma 449616 B (65536 bits, no context); declared 288 and 480 KiB.
// Operands and plans are made before each measured run (the queries' own stack is the one calls').
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "gen/entries.hpp"
#include "nt/poly_sieve.hpp"
#include "partitions/pn.hpp"
#include "nt/prime_sieve.hpp"
#include "region/region.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/harmonic.hpp"
#include "series/plan.hpp"
#include "special/bernoulli.hpp"
#include "special/gamma.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
namespace se = sbn4::series;
using job = std::function<void()>;
struct runner {
    const char *name;
    size_t gate_max, extended_max;              // sizes (limbs, or the entry's unit) of the gate and the extended layer
    std::function<job(size_t n)> make;          // operands and plans for size n, then the measured call
};

gate::rng R(0x737461636b);
vec pool, out1, out2;                           // operands (every limb odd and nonzero), outputs
std::vector<uint8_t> text, digits;
const sbn4::exec *E = nullptr;

void sizes_for(size_t extended_top) {
    pool.resize(4 * extended_top + 64), out1.resize(4 * extended_top + 64), out2.resize(4 * extended_top + 64);
    for (auto &w : pool) w = R() | 1 | (limb(1) << 63);
    text.resize(24 * extended_top + 4096);
    digits.assign(20 * extended_top + 64, '7');
}
const limb *A() { return pool.data(); }
const limb *B(size_t n) { return pool.data() + 2 * n + 8; }

sbn4::fp::fx frac(size_t n) { return {pool.data(), 0, n}; }   // in [1/2, 1)
sbn4::fp::fx frac2(size_t n) { return {pool.data() + n + 4, 0, n}; }
sbn4::fp::fx big(size_t n) { return {pool.data(), 1, n}; }    // in [2^63, 2^64): acosh's domain

using fp1 = sbn4::status (*)(const sbn4::exec &, sbn4::fp::fxr &, limb *, const sbn4::fp::fx &, int64_t);
// (the entries have defaulted tuning arguments and basis overloads: each call wrapped)
#define FP1(fn) [](const sbn4::exec &e, sbn4::fp::fxr &o, limb *z, const sbn4::fp::fx &x, int64_t l) { return sbn4::fp::fn(e, o, z, x, l); }
runner fp_unary(const char *name, fp1 f, bool large_x = false) {
    return {name, 4096, 65536, [f, large_x](size_t n) -> job {
                return [f, large_x, n] {
                    sbn4::fp::fxr o{};
                    (void)f(*E, o, out1.data(), large_x ? big(n) : frac(n), -64 * int64_t(n));
                };
            }};
}

std::vector<runner> runners() {
    namespace fp = sbn4::fp;
    std::vector<runner> r;
    const size_t I = 1 << 17, X = 1 << 22;   // integer entries: gate and extended maxima (limbs)
    r.push_back({"mul", I, X, [](size_t n) -> job { return [n] { (void)sbn4::mul(*E, out1.data(), A(), n, B(n), n); }; }});
    r.push_back({"sqr", I, X, [](size_t n) -> job { return [n] { (void)sbn4::sqr(*E, out1.data(), A(), n); }; }});
    r.push_back({"mulmid", I, X, [](size_t n) -> job { return [n] { (void)sbn4::mulmid(*E, out1.data(), A(), 2 * n, B(n), n); }; }});
    r.push_back({"divrem", I, X, [](size_t n) -> job {
                     return [n] { (void)sbn4::divrem(*E, out1.data(), out2.data(), A(), 2 * n, B(n), n); };
                 }});
    r.push_back({"div", I, X, [](size_t n) -> job { return [n] { (void)sbn4::div(*E, out1.data(), A(), 2 * n, B(n), n); }; }});
    r.push_back({"divexact", I, X, [](size_t n) -> job { return [n] { (void)sbn4::divexact(*E, out1.data(), A(), 2 * n, B(n), n); }; }});
    r.push_back({"sqrtrem", I, X, [](size_t n) -> job { return [n] { (void)sbn4::sqrtrem(*E, out1.data(), out2.data(), A(), 2 * n); }; }});
    r.push_back({"sqrt", I, X, [](size_t n) -> job { return [n] { (void)sbn4::sqrt(*E, out1.data(), A(), 2 * n); }; }});
    r.push_back({"sqrtexact", I, X, [](size_t n) -> job { return [n] { (void)sbn4::sqrtexact(*E, out1.data(), A(), 2 * n); }; }});
    r.push_back({"gcd", I / 2, X / 2, [](size_t n) -> job {
                     return [n] {
                         size_t gn = 0;
                         (void)sbn4::gcd(*E, out1.data(), gn, A(), n, B(n), n);
                     };
                 }});
    r.push_back({"gcdext", I / 8, X / 16, [](size_t n) -> job {
                     return [n] {
                         size_t gn = 0;
                         sbn4::signed_limbs x{out2.data(), 0, false}, y{out2.data() + n + 4, 0, false};
                         (void)sbn4::gcdext(*E, out1.data(), gn, &x, &y, A(), n, B(n), n);
                     };
                 }});
    r.push_back({"jacobi", I / 2, X / 2, [](size_t n) -> job {
                     return [n] {
                         int s = 0;
                         (void)sbn4::jacobi(*E, s, A(), n, false, B(n), n);
                     };
                 }});
    r.push_back({"format", I / 2, X / 2, [](size_t n) -> job {
                     return [n] {
                         sbn4::format_result fr{};
                         (void)sbn4::format(*E, text.data(), fr, A(), {10, n, 0, 0, sbn4::radix_mode::exact});
                     };
                 }});
    r.push_back({"parse", I / 2, X / 2, [](size_t n) -> job {
                     return [n] {
                         uint64_t bad = 0;
                         (void)sbn4::parse(*E, out1.data(), bad, digits.data(), {10, 19 * n, 0, 0});
                     };
                 }});
    // the fp one calls (k = n limbs)
    r.push_back({"fp_mul_call", 4096, 1 << 20, [](size_t n) -> job {
                     return [n] {
                         fp::fxr o{};
                         (void)fp::mul(*E, o, out1.data(), frac(n), frac2(n), -64 * int64_t(n));
                     };
                 }});
    r.push_back(fp_unary("fp_sqr_call", FP1(sqr)));
    r.push_back(fp_unary("fp_inv_call", FP1(inv)));
    r.push_back({"fp_div_call", 4096, 1 << 20, [](size_t n) -> job {
                     return [n] {
                         fp::fxr o{};
                         (void)fp::div(*E, o, out1.data(), frac(n), frac2(n), -64 * int64_t(n));
                     };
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
    r.push_back({"fp_atan2_call", 4096, 65536, [](size_t n) -> job {
                     return [n] {
                         fp::fxr o{};
                         (void)fp::atan2(*E, o, out1.data(), frac(n), frac2(n), -64 * int64_t(n));
                     };
                 }});
    r.push_back({"fp_pow_call", 4096, 65536, [](size_t n) -> job {
                     return [n] {
                         static const limb half = limb(1) << 63;
                         fp::fxr o{};
                         (void)fp::pow(*E, o, out1.data(), frac(n), {&half, 0, 1}, -64 * int64_t(n));
                     };
                 }});
    r.push_back({"fp_root_call", 4096, 65536, [](size_t n) -> job {
                     return [n] {
                         fp::fxr o{};
                         (void)fp::root(*E, o, out1.data(), frac(n), 7, -64 * int64_t(n));
                     };
                 }});
    // constants and series (n: the precision's limbs)
    r.push_back({"constant", 16384, 1 << 19, [](size_t n) -> job {
                     auto p = std::make_shared<se::constant_plan>();
                     if (!se::constant_query(se::constant_id::pi, -64 * int64_t(n), {}, {}, *p).ok()) return {};
                     return [p] { (void)se::constant_execute(*p, *E, out1.data()); };
                 }});
    r.push_back({"constant_digits", 8192, 1 << 18, [](size_t n) -> job {
                     auto p = std::make_shared<se::digits_plan>();
                     if (!se::constant_digits_query(se::constant_id::e, 19 * n, {}, {}, *p).ok()) return {};
                     return [p] { (void)se::constant_digits(*p, *E, text.data()); };
                 }});
    r.push_back({"series", 16384, 1 << 19, [](size_t n) -> job {
                     auto F = std::make_shared<se::series_facts>();
                     auto p = std::make_shared<se::series_plan>();
                     if (!se::series_analyze(se::chudnovsky(), *F).ok() || !se::series_query(*F, 64.0 * double(n), {}, {}, *p).ok())
                         return {};
                     return [p] {
                         se::value vn{out1.data(), 0, 0, 0, 0}, vd{out2.data(), 0, 0, 0, 0};
                         se::series_execute(*p, *E, vn, vd);
                     };
                 }});
    r.push_back({"harmonic", 8192, 1 << 17, [](size_t n) -> job {
                     auto p = std::make_shared<se::harmonic_plan>();
                     uint64_t h = 16;   // n as gamma takes it for the precision (about P / 11.5, a power of two)
                     while (h < 64 * uint64_t(n) / 11) h *= 2;
                     if (!se::harmonic_query(h, se::harmonic_terms(h, 64.0 * double(n)), 64.0 * double(n), {}, {}, *p).ok()) return {};
                     return [p] {
                         const size_t q = out1.size() / 4;
                         se::harmonic_value v{{out1.data(), 0, 0, 0, 0}, {out1.data() + q, 0, 0, 0, 0},
                                              {out1.data() + 2 * q, 0, 0, 0, 0}, {out1.data() + 3 * q, 0, 0, 0, 0}};
                         se::harmonic_execute(*p, *E, v);
                     };
                 }});
    // the sieves (n: thousands of numbers, at 2^40)
    r.push_back({"prime_sieve_count", 4096, 1 << 16, [](size_t n) -> job {
                     auto p = std::make_shared<sbn4::nt::prime_sieve_plan>();
                     const uint64_t a = uint64_t(1) << 40;
                     if (!sbn4::nt::prime_sieve_query(a, a + 1000 * uint64_t(n), {}, *p).ok()) return {};
                     return [p] { (void)sbn4::nt::prime_sieve_count(*p, *E); };
                 }});
    r.push_back({"prime_sieve_generate", 4096, 1 << 16, [](size_t n) -> job {
                     auto p = std::make_shared<sbn4::nt::prime_sieve_plan>();
                     const uint64_t a = uint64_t(1) << 40;
                     if (!sbn4::nt::prime_sieve_query(a, a + 1000 * uint64_t(n), {}, *p).ok()) return {};
                     return [p] { (void)sbn4::nt::prime_sieve_generate(*p, *E, out1.data(), out1.size()); };
                 }});
    r.push_back({"poly_sieve", 1024, 1 << 14, [](size_t n) -> job {
                     struct state {
                         sbn4::nt::poly_form f[2] = {sbn4::nt::linear_form(6, 1), sbn4::nt::linear_form(6, 5)};
                         sbn4::nt::poly_sieve_plan plan{};
                         std::vector<uint8_t> table, prep;
                         sbn4::nt::poly_roots roots{};
                     };
                     auto s = std::make_shared<state>();
                     const sbn4::nt::poly_sieve_spec spec{s->f, 2, 1, 1 + 1000 * uint64_t(n), 0};
                     if (!sbn4::nt::poly_sieve_query(spec, {}, s->plan).ok()) return {};
                     s->table.resize(s->plan.table_bytes + 64), s->prep.resize(s->plan.prepare_bytes + 64);
                     auto align = [](std::vector<uint8_t> &v) { return v.data() + ((64 - uintptr_t(v.data()) % 64) % 64); };
                     sbn4::frame f(align(s->prep), s->plan.prepare_bytes);
                     s->roots = sbn4::nt::poly_sieve_prepare(s->plan, sbn4::exec{f}, align(s->table));
                     return [s] {
                         sbn4::nt::poly_sieve_run(s->plan, s->roots, *E, [](void *, unsigned, const sbn4::nt::poly_chunk &) {}, nullptr);
                     };
                 }});
    // p(n) (n: thousands, from 1000: the series)
    r.push_back({"partitions", 1 << 12, 1 << 18, [](size_t n) -> job {
                     auto p = std::make_shared<sbn4::partitions::pn_plan>();
                     if (!sbn4::partitions::pn_query(1000 * uint64_t(n) + 1, {}, *p).ok()) return {};
                     return [p] {
                         sbn4::partitions::pn_report rep;
                         (void)sbn4::partitions::pn_execute(*p, *E, out1.data(), rep);
                     };
                 }});
    // Bernoulli numbers B_0 .. B_n (n: the index)
    r.push_back({"bernoulli", 1 << 12, 1 << 15, [](size_t n) -> job {
                     auto p = std::make_shared<sbn4::special::bernoulli_plan>();
                     if (!sbn4::special::bernoulli_query(0, n, {}, *p).ok()) return {};
                     auto st = std::make_shared<vec>(p->table_bytes / 8 + 1);
                     return [p, st] {
                         sbn4::special::bernoulli_table t;
                         (void)sbn4::special::bernoulli_execute(*p, *E, st->data(), t);
                     };
                 }});
    // Gamma (n: limbs of precision; no context, so each call builds one on its frame): x in [1/2, 1) (the table route,
    // Stirling past its bits) and x = -(3000 + f) (the reflection over Stirling); psi at both
    r.push_back({"gamma", 64, 1024, [](size_t n) -> job {
                     auto xs = std::make_shared<vec>(n + 1);
                     std::memcpy(xs->data(), pool.data(), n * 8);
                     (*xs)[n] = 3000;
                     return [n, xs] {
                         sbn4::fp::fxr o{};
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), frac(n), -64 * int64_t(n), sbn4::special::gamma_fn::gamma);
                         const sbn4::fp::fx xn{xs->data(), 1, uint64_t(n + 1) | sbn4::fp::sign_bit};
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), xn, 14 - 64 * int64_t(n), sbn4::special::gamma_fn::lgamma);   // (log|Gamma| about -2^14.5)
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), frac(n), -64 * int64_t(n), sbn4::special::gamma_fn::digamma);
                         (void)sbn4::special::gamma_call(*E, o, out1.data(), xn, -64 * int64_t(n), sbn4::special::gamma_fn::digamma);
                     };
                 }});
    return r;
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    if (gate::asan || gate::tsan) {   // stack peaks are not meaningful under ASan (its redzones and fake stacks) nor TSan
                                      // (its instrumented frames: a peak below the empty call, 2026-11-08)
        std::printf("stack_gate: skipped under a sanitizer\n");
        return gate::finish("stack_gate");
    }
    const std::vector<runner> rs = runners();
    size_t top = 0;
    for (const runner &r : rs) top = std::max(top, extended ? r.extended_max : r.gate_max);
    sizes_for(std::max<size_t>(top, 1 << 17));
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(extended ? 48 : 4) << 30;
    CHECK(reg.create(o).ok());
    const sbn4::exec e = reg.exec();
    E = &e;
    // every tier C entry has a runner
    std::set<std::string> have;
    for (const runner &r : rs) have.insert(r.name);
    unsigned entries = 0;
    for (const sbn4::spec::entry *x : sbn4::spec::all) {
        if (x->t != sbn4::spec::tier::C) continue;
        ++entries;
        CHECK_MSG(have.count(x->name), "entry %s (tier C): no runner in stack_gate", x->name);
    }
    unsigned runs = 0;
    for (const runner &r : rs) {
        const sbn4::spec::entry *x = nullptr;
        for (const sbn4::spec::entry *y : sbn4::spec::all)
            if (!std::strcmp(y->name, r.name)) x = y;
        CHECK_MSG(x, "runner %s: no such entry", r.name);
        if (!x) continue;
        const size_t lo = extended ? r.gate_max : 1, hi = extended ? r.extended_max : r.gate_max;
        size_t worst = 0, at = 0;
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        for (double s = double(lo); s <= double(hi) * 1.0001; s *= 1.41421356237) {
            const size_t n = size_t(s + 0.5);
            const job j = r.make(n);
            if (!j) continue;
            const size_t peak = gate::on_guarded_stack(x->stack_const, j) - base;
            ++runs;
            if (peak > worst) worst = peak, at = n;
        }
        CHECK_MSG(worst <= x->stack_const, "%s: machine stack %zu B at %zu > declared %llu", r.name, worst, at,
                  (unsigned long long)x->stack_const);
        if (extended || worst * 4 > x->stack_const * 3)
            std::printf("stack_gate: %-22s %7zu B at %8zu (declared %llu)\n", r.name, worst, at,
                        (unsigned long long)x->stack_const);
    }
    std::printf("stack_gate%s: %u entries of tier C, %u runs on guarded stacks, %.2f s\n", extended ? " extended" : "",
                entries, runs, gate::seconds() - t0);
    return gate::finish("stack_gate");
}
