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
// The S-tier fp entries (R1, 2026-11-11): every one whose operands go to fp_length limbs, with 10^5-limb operands at k = 4
// and 200 against stack_const plus its formula at the result's need (s_cases below).
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "core/fp/kernel.hpp"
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
#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <tuple>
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

// ---- the S-tier fp entries with long operands ----
// spec/entries.json takes these entries' operands to fp_length limbs at a machine-stack bound of k alone (stack_const plus
// the entry's formula at the result's need k). Each one here at k = 4 and 200 with operands of SN limbs (in [1/2, 1),
// negative, tiny, near each function's special points), every call in a forked child on a guarded stack with SGUARD bytes
// of PROT_NONE below it (a frame that grows with the operand faults there instead of jumping one guard page), its peak
// against that bound; a death or an excess names the entry and the shape; the tiny paths also with k + 1 limbs. Until R1
// expm1's and log1p's tiny path took 6 (3 (n + k) + 16) limbs of the machine stack: SIGSEGV from n = 60000 on an 8 MiB
// stack, and expm1 1.09-1.17 of its bound with k + 1 limbs from k = 64 (bench/runs/2026-11-11_tiny).
namespace sfp = sbn4::core::fp;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using sfn = fxr (*)(limb *, const fx &, const fx &, int64_t);
struct scase {
    const char *entry, *shape;
    sfn f;
    fx a, b;
    int64_t leps, k;   // k: the result's need (the formula's argument)
};
constexpr int64_t SN = 100000;
constexpr size_t SGUARD = size_t(64) << 20;
vec sp1, sp2, sbig, sup, sones;   // random limbs (top bit set); top limb 9000; 1 then k zero limbs; k all-ones limbs on top

size_t s_formula(sbn4::spec::stack_formula f, int64_t k, bool &known) {
    using sf = sbn4::spec::stack_formula;
    known = true;
    switch (f) {
    case sf::none: return 0;
    case sf::fp_mul_stack: return sfp::mul_stack_bytes(k);
    case sf::fp_inv_stack: return sfp::inv_stack_bytes(k);
    case sf::fp_div_stack: return sfp::div_stack_bytes(k);
    case sf::fp_rsqrt_stack: return sfp::rsqrt_stack_bytes(k);
    case sf::fp_sqrt_stack: return sfp::sqrt_stack_bytes(k);
    case sf::fp_cbrt_stack: return sfp::cbrt_stack_bytes(k);
    case sf::fp_exp_stack: return sfp::exp_stack_bytes(k);
    case sf::fp_log_stack: return sfp::log_stack_bytes(k);
    case sf::fp_trig_stack: return sfp::trig_stack_bytes(k);
    default: known = false; return 0;
    }
}
// (one lambda type for the runs and the base: the call's own frames cancel)
size_t s_peak(const scase &c, limb *z, size_t bound, size_t guard) {
    return gate::on_guarded_stack(bound, [&] { (void)c.f(z, c.a, c.b, c.leps); }, guard);
}
fx sx(const vec &v, int64_t e, int64_t n, bool neg = false) {
    return {v.data() + (v.size() - size_t(n)), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
}

std::vector<scase> s_cases(int64_t K) {
    namespace fp = sbn4::fp;
    sup = sp1, sones = sp1;
    sup.back() = 1;
    for (int64_t i = 1; i <= K; ++i) sup[sup.size() - 1 - size_t(i)] = 0;
    for (int64_t i = 0; i < K; ++i) sones[sones.size() - 1 - size_t(i)] = ~limb(0);
    auto L = [K](int64_t top) { return 64 * (top - K) + 2; };
    const fx a = sx(sp1, 0, SN), an = sx(sp1, 0, SN, true), b = sx(sp2, 0, SN), b1 = sx(sp2, 0, 1), bn = sx(sp2, 0, SN, true);
    const fx t1 = sx(sp1, -K, SN), t1n = sx(sp1, -K, SN, true);               // expm1's, log1p's tiny at k = K
    const fx t2 = sx(sp1, -K / 2, SN), m4 = sx(sp1, -K / 4, SN), m8 = sx(sp1, -K / 8, SN);   // trig's tiny; not tiny
    // (the tiny paths with k + 1 limbs too: expm1's old frame, 6 (3 (n + k) + 16) limbs, passed its bound there from k = 64)
    const fx t1s = sx(sp1, -K, K + 1), t2s = sx(sp1, -K / 2, K + 1);
    const fx e1 = sx(sp1, 1, SN), e3 = sx(sp1, 3, SN), e5 = sx(sp1, 5, SN), x9 = sx(sbig, 1, SN);
    const fx up = sx(sup, 1, SN), on = sx(sones, 0, SN), onn = sx(sones, 0, SN, true);
    std::vector<scase> c;
    // add, sub: the bound is the const
    const sfn fadd = [](limb *z, const fx &x, const fx &y, int64_t l) { return sfp::add(z, x, y, l); };
    const sfn fsub = [](limb *z, const fx &x, const fx &y, int64_t l) { return sfp::sub(z, x, y, l); };
    c.push_back({"fp_add", "a, b long", fadd, a, b, L(1), K});
    c.push_back({"fp_add", "a long, b 1 limb", fadd, a, b1, L(1), K});
    c.push_back({"fp_add", "a long, -a cut (cancel)", fadd, a, sx(sp1, 0, SN - 3, true), L(1), K});
    c.push_back({"fp_sub", "a, b long", fsub, a, b, L(1), K});
    c.push_back({"fp_sub", "a long, a cut (cancel)", fsub, a, sx(sp1, 0, SN - 3), L(1), K});
    c.push_back({"fp_sub", "a 1 limb, b long", fsub, b1, b, L(1), K});
    const sfn fmul = [](limb *z, const fx &x, const fx &y, int64_t l) { return sfp::mul(z, x, y, l); };
    const sfn fsqr = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::sqr(z, x, l); };
    c.push_back({"fp_mul", "a, b long", fmul, a, b, L(0), fp::mul_shape(a, b, L(0)).k});
    c.push_back({"fp_mul", "a long, b 1 limb", fmul, a, b1, L(0), fp::mul_shape(a, b1, L(0)).k});
    c.push_back({"fp_sqr", "a long", fsqr, a, a, L(0), fp::mul_shape(a, a, L(0)).k});
    const sfn fdiv = [](limb *z, const fx &x, const fx &y, int64_t l) { return sfp::div(z, x, y, l); };
    const sfn finv = [](limb *z, const fx &, const fx &y, int64_t l) { return sfp::inv(z, y, l); };
    c.push_back({"fp_div", "a, b long", fdiv, a, b, L(1), fp::div_need(a, b, L(1))});
    c.push_back({"fp_div", "a long, b 1 limb", fdiv, a, b1, L(1), fp::div_need(a, b1, L(1))});
    c.push_back({"fp_div", "a 1 limb, b long", fdiv, b1, b, L(1), fp::div_need(b1, b, L(1))});
    c.push_back({"fp_inv", "b long", finv, b, b, L(1), fp::inv_need(b, L(1))});
    const sfn fsqrt = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::sqrt(z, x, l); };
    const sfn frsqrt = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::rsqrt(z, x, l); };
    const sfn fcbrt = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::cbrt(z, x, l); };
    c.push_back({"fp_sqrt", "x long, e 0", fsqrt, a, a, L(0), fp::sqrt_need(a, L(0))});
    c.push_back({"fp_sqrt", "x long, e 1", fsqrt, e1, e1, L(1), fp::sqrt_need(e1, L(1))});
    c.push_back({"fp_rsqrt", "x long, e 0", frsqrt, a, a, L(1), fp::rsqrt_need(a, L(1))});
    c.push_back({"fp_rsqrt", "x long, e 1", frsqrt, e1, e1, L(0), fp::rsqrt_need(e1, L(0))});
    const fx cn = sx(sp1, -1, SN, true);
    c.push_back({"fp_cbrt", "x long, e 0", fcbrt, a, a, L(0), fp::cbrt_need(a, L(0))});
    c.push_back({"fp_cbrt", "x long, e -1, negative", fcbrt, cn, cn, L(0), fp::cbrt_need(cn, L(0))});
    // the elementary functions: x at its function's top, leps for k = K
    using top_fn = int64_t (*)(const fx &);
    using need_fn = int64_t (*)(const fx &, int64_t);
    auto unary = [&](const char *e, const char *shape, sfn f, top_fn top, need_fn need, const fx &x) {
        c.push_back({e, shape, f, x, x, L(top(x)), need(x, L(top(x)))});
    };
    const sfn ex = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::exp(z, x, l); };
    const sfn em = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::expm1(z, x, l); };
    for (auto [shape, x] : {std::pair<const char *, fx>{"x long in [1/2, 1)", a}, {"x long, negative", an},
                            {"x long, e 1 (top 9000)", x9}, {"x long, e -k", t1}})
        unary("fp_exp", shape, ex, [](const fx &x) { return fp::exp_top(x); }, [](const fx &x, int64_t l) { return fp::exp_need(x, l); }, x);
    for (auto [shape, x] : {std::pair<const char *, fx>{"x long in [1/2, 1)", a}, {"x long, negative", an},
                            {"x long, tiny (e -k)", t1}, {"x long, tiny, negative", t1n}, {"x long, e -k/4 (not tiny)", m4},
                            {"x of k + 1 limbs, tiny (e -k)", t1s}})
        unary("fp_expm1", shape, em, [](const fx &x) { return fp::expm1_top(x); }, [](const fx &x, int64_t l) { return fp::expm1_need(x, l); }, x);
    const sfn lg = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::log(z, x, l); };
    const sfn lp = [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::log1p(z, x, l); };
    for (auto [shape, x] : {std::pair<const char *, fx>{"x long in [1/2, 1)", a}, {"x long, e 5", e5},
                            {"x long, 1 + below B^-k", up}, {"x long, 1 - below B^-k", on}})
        unary("fp_log", shape, lg, [](const fx &x) { return fp::log_top(x); }, [](const fx &x, int64_t l) { return fp::log_need(x, l); }, x);
    for (auto [shape, x] : {std::pair<const char *, fx>{"x long in [1/2, 1)", a}, {"x long, tiny (e -k)", t1},
                            {"x long, tiny, negative", t1n}, {"x long, e -k/4 (not tiny)", m4}, {"x long, -1 + below B^-k", onn},
                            {"x of k + 1 limbs, tiny (e -k)", t1s}})
        unary("fp_log1p", shape, lp, [](const fx &x) { return fp::log1p_top(x); }, [](const fx &x, int64_t l) { return fp::log1p_need(x, l); }, x);
    struct tf {
        const char *e;
        sfn f;
        top_fn top;
        need_fn need;
        bool unit;   // |x| <= 1 (asin, acos)
    };
    const tf trig[] = {
        {"fp_sin", [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::sin(z, x, l); },
         [](const fx &x) { return fp::sin_top(x); }, [](const fx &x, int64_t l) { return fp::sin_need(x, l); }, false},
        {"fp_cos", [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::cos(z, x, l); },
         [](const fx &x) { return fp::cos_top(x); }, [](const fx &x, int64_t l) { return fp::cos_need(x, l); }, false},
        {"fp_tan", [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::tan(z, x, l); },
         [](const fx &x) { int64_t lz = 0; return sbn4_fp_tan_top(&x, &lz); }, [](const fx &x, int64_t l) { return sfp::tan_need(x, l); }, false},
        {"fp_atan", [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::atan(z, x, l); },
         [](const fx &x) { return fp::atan_top(x); }, [](const fx &x, int64_t l) { return fp::atan_need(x, l); }, false},
        {"fp_asin", [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::asin(z, x, l); },
         [](const fx &x) { return fp::asin_top(x); }, [](const fx &x, int64_t l) { return fp::asin_need(x, l); }, true},
        {"fp_acos", [](limb *z, const fx &x, const fx &, int64_t l) { return sfp::acos(z, x, l); },
         [](const fx &x) { return fp::acos_top(x); }, [](const fx &x, int64_t l) { return fp::acos_need(x, l); }, true}};
    for (const tf &t : trig)
        for (auto [shape, x] : {std::pair<const char *, fx>{"x long in [1/2, 1)", a}, {"x long, negative", an},
                                {"x long, tiny (e -k/2)", t2}, {"x long, e -k/8", m8},
                                {t.unit ? "x long, 1 - below B^-k" : "x long, e 3", t.unit ? on : e3},
                                {"x of k + 1 limbs, tiny (e -k/2)", t2s}})
            unary(t.e, shape, t.f, t.top, t.need, x);
    const sfn a2 = [](limb *z, const fx &y, const fx &x, int64_t l) { return sfp::atan2(z, y, x, l); };
    for (auto [shape, y, x] : {std::tuple<const char *, fx, fx>{"y, x long", a, b}, {"y, x long, x < 0", a, bn},
                               {"y long, tiny / x (small angle)", t2, b}, {"y, x long, x at e -k/2", a, sx(sp2, -K / 2, SN)},
                               {"y long at e -k/8, x long", m8, b}})
        c.push_back({"fp_atan2", shape, a2, y, x, L(fp::atan2_top(y, x)), fp::atan2_need(y, x, L(fp::atan2_top(y, x)))});
    return c;
}

// The sweep: each case in a forked child (a death is reported, not fatal); returns the runs
unsigned s_sweep(limb *z, double &worst, std::string &where) {
    const size_t base = s_peak({"", "", [](limb *, const fx &, const fx &, int64_t) { return fxr{0, 0}; }, {}, {}, 0, 0},
                               z, 1 << 20, 0);
    std::set<std::string> covered;
    unsigned runs = 0;
    for (int64_t K : {int64_t(4), int64_t(200)})
        for (const scase &c : s_cases(K)) {
            const sbn4::spec::entry *x = nullptr;
            for (const sbn4::spec::entry *y : sbn4::spec::all)
                if (!std::strcmp(y->name, c.entry)) x = y;
            CHECK_MSG(x && x->t == sbn4::spec::tier::S && x->fp, "long case %s: no S-tier fp entry", c.entry);
            if (!x) continue;
            bool known = false;
            const size_t bound = x->stack_const + s_formula(x->stack_size, c.k, known);
            CHECK_MSG(known, "%s: its stack formula has no case in stack_gate's s_formula", c.entry);
            covered.insert(c.entry);
            int fd[2];
            if (pipe(fd)) {
                CHECK_MSG(false, "pipe");
                continue;
            }
            const pid_t pid = fork();
            if (pid == 0) {
                (void)prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);   // (an expected death writes no core)
                close(fd[0]);
                const size_t p = s_peak(c, z, bound, SGUARD);
                (void)!write(fd[1], &p, sizeof p);
                _exit(0);
            }
            close(fd[1]);
            size_t p = SIZE_MAX;
            const bool got = pid > 0 && read(fd[0], &p, sizeof p) == ssize_t(sizeof p);
            close(fd[0]);
            int st = 0;
            if (pid > 0) waitpid(pid, &st, 0);
            ++runs;
            CHECK_MSG(got && WIFEXITED(st) && WEXITSTATUS(st) == 0 && p != SIZE_MAX,
                      "%s k %lld (%s, %lld limbs): died (signal %d) on a guarded stack of %zu B", c.entry, (long long)K,
                      c.shape, (long long)sbn4::fp::len(c.a.ns), WIFSIGNALED(st) ? WTERMSIG(st) : 0, bound);
            if (!got || p == SIZE_MAX) continue;
            CHECK_MSG(p - base <= bound, "%s k %lld (%s, %lld limbs): machine stack %zu B > declared %zu (k %lld)", c.entry,
                      (long long)K, c.shape, (long long)sbn4::fp::len(c.a.ns), p - base, bound, (long long)c.k);
            const double r = double(p - base) / double(bound);
            if (r > worst) worst = r, where = std::string(c.entry) + " k " + std::to_string(K) + " (" + c.shape + ")";
        }
    // every S-tier fp entry whose operands go to fp_length limbs has its cases here
    for (const sbn4::spec::entry *x : sbn4::spec::all) {
        if (x->t != sbn4::spec::tier::S || !x->fp) continue;
        bool longs = false;
        for (unsigned j = 0; j < x->size_count; ++j)
            longs |= x->sizes[j].max + 1 >= sbn4::spec::limit_fp_length.bound;
        CHECK_MSG(!longs || covered.count(x->name), "entry %s (S, fp, operands to fp_length): no long-operand case in stack_gate",
                  x->name);
    }
    return runs;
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
    // the S-tier fp entries with long operands (s_cases)
    const double ts = gate::seconds();
    sp1.resize(size_t(SN) + 8), sp2.resize(size_t(SN) + 8);
    for (auto &w : sp1) w = R() | 1 | (limb(1) << 63);
    for (auto &w : sp2) w = R() | 1 | (limb(1) << 63);
    sbig = sp1;
    sbig.back() = 9000;
    double sworst = 0;
    std::string swhere;
    const unsigned sruns = s_sweep(out1.data(), sworst, swhere);
    std::printf("stack_gate: S-tier fp entries with %lld-limb operands (and tiny ones of k + 1 limbs): %u runs in children, "
                "%.2f s; the largest peak %.2f of the bound (%s)\n", (long long)SN, sruns, gate::seconds() - ts, sworst, swhere.c_str());
    std::printf("stack_gate%s: %u entries of tier C, %u runs on guarded stacks, %.2f s\n", extended ? " extended" : "",
                entries, runs, gate::seconds() - t0);
    return gate::finish("stack_gate");
}
