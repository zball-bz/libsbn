// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 05 "预算阶梯" and contract 02 "开工后不失败": every L-tier entry (an operation with a query that takes a
// memory limit) walks its whole budget ladder and runs every step.
// - The walk: the query without a limit gives the first step; then the limit one byte below the last step's need,
//   again and again: each answer is either the next step (its need within the limit) or insufficient
//   (subject::memory_bytes, limit as given, needed = the last step's need: the least need of the ladder). A limit of
//   exactly a step's need gives that step's plan. The ladder is of constant length (at most 64 steps here).
// - Each step runs in a frame of exactly its need that ends at a PROT_NONE page (the limit is never passed), with the
//   allocation watch on, and gives the first step's result (byte for byte: a step changes where the temporaries go,
//   never the value; a series' N / D by its quotient, quotient_digest). Plans compare byte for byte.
// - Random limits (02 "开工后不失败"): between the least need and above the first, the query succeeds with the step
//   whose need is the largest within the limit and runs in a frame of exactly the limit to the same result; below the
//   least need, insufficient with the least need.
// The entries: products (W1 and on a team of 4: PQ16, folds, blocked, NTT48), NTT48 itself (the frame-taking query),
// middle products, division (three wants and a short quotient), roots, gcd / gcdext / jacobi, format and parse, every
// fp route that plans (mul, inv, div, sqrt, rsqrt, cbrt, exp, log, the trig and hyperbolic functions, root, pow),
// series, constants, constant digits, harmonic sums, the exp and trig bases, both sieves; the gate's shapes plus
// random ones. `extended` (config/extended.json): larger shapes and more random ones.
#include "api/fp.hpp"
#include "nt/poly_sieve.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/div.hpp"
#include "plan/fexp.hpp"
#include "plan/fhyp.hpp"
#include "plan/flog.hpp"
#include "plan/fp.hpp"
#include "plan/fpow.hpp"
#include "plan/ftrig.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/ntt48.hpp"
#include "plan/radix.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include "series/catalog.hpp"
#include "series/constant.hpp"
#include "series/exp_basis.hpp"
#include "series/harmonic.hpp"
#include "series/plan.hpp"
#include "series/trig_basis.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstring>
#include "partitions/pn.hpp"
#include <memory>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::status;
using vec = std::vector<limb>;
namespace pl = sbn4::plan;
namespace se = sbn4::series;
namespace nt = sbn4::nt;
namespace fp = sbn4::fp;

gate::rng R(0x6c6164646572);
bool report = false, extended = false;
constexpr bool slow_build = gate::asan || gate::tsan;
uint8_t *guard = nullptr;   // a frame of exactly a need ends at guard + room, a PROT_NONE page
size_t room = 0;
sbn4::team *teams[5];       // by width (4 when the gate has the CPUs)
vec pool, out1, out2;       // operands (top limbs set), outputs
std::vector<uint8_t> text;

sbn4::frame exact_frame(uint64_t bytes) {
    SBN4_REQUIRE(bytes <= room, "a need within the guarded room");
    return sbn4::frame(guard + room - bytes, bytes);
}
sbn4::team_view view(unsigned w) { return w > 1 ? sbn4::team_view{teams[w], 0, w} : sbn4::team_view{}; }

uint64_t hash(uint64_t h, const void *p, size_t bytes) {
    const uint8_t *c = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ c[i]) * 0x100000001b3ull;
    return h;
}
uint64_t hash_limbs(const limb *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) { return hash(h, p, n * sizeof(limb)); }
uint64_t hash_fp(const fp::fxr &r, const limb *z) {
    uint64_t h = hash(0xcbf29ce484222325ull, &r, sizeof r);
    return hash_limbs(z, size_t(fp::len(r.ns)), h);
}

const limb *A() { return pool.data(); }
limb *aligned_out() { return out1.data() + (64 - uintptr_t(out1.data()) % 64) % 64 / 8; }   // (the bases: 64-byte aligned)
const limb *B(size_t n) { return pool.data() + n + 64; }
fp::fx frac(size_t n) { return {pool.data(), 0, n}; }   // in [1/2, 1)
fp::fx frac2(size_t n) { return {pool.data() + n + 64, 0, n}; }

size_t first_diff(const void *x, const void *y, size_t n) {
    const uint8_t *a = static_cast<const uint8_t *>(x), *b = static_cast<const uint8_t *>(y);
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) return i;
    return n;
}

// ---- the walk ----
template <class P> uint64_t need_of(const P &p) { return p.frame_bytes; }
uint64_t need_of(const pl::ntt48_plan &p) { return pl::ntt48_frame_takes(p); }
uint64_t need_of(const nt::poly_sieve_plan &p) { return p.table_bytes + std::max(p.prepare_bytes, p.frame_bytes); }

unsigned walks = 0, steps_total = 0, longest = 0, multi = 0, random_limits = 0;
std::string longest_name;
// The same plan: byte for byte (contract 05: no plan has padding, common/plan_shape.hpp; owner 2026-11-07)
template <class P> bool same_plan(const P &a, const P &b) {
    static_assert(std::has_unique_object_representations_v<P>, "a plan with padding");
    return !std::memcmp(&a, &b, sizeof a);
}

// query(limit, plan) -> status (limit 0: none); run(plan, exec) -> the result's hash (the exec's frame: exactly the
// need, or the limit)
template <class P, class Q, class X> void walk(const std::string &name, unsigned w, Q query, X run) {
    if (w > 1 && !teams[w]) return;
    const double t_walk = gate::seconds();
    std::vector<P> ladder(1);   // (value-initialized: every byte defined before a query writes it)
    auto exec_in = [&](const P &p, uint64_t bytes) {
        sbn4::frame f = exact_frame(bytes);
        const uint64_t h = gate::watched([&] { return run(p, sbn4::exec{f, view(w)}); }, name.c_str());
        CHECK_MSG(f.used() == 0, "%s: the frame not rewound", name.c_str());
        return h;
    };
    status st = query(0, ladder[0]);
    if (!st.ok()) {
        CHECK_MSG(false, "%s w%u: no plan without a limit (code %u)", name.c_str(), w, unsigned(st.c));
        return;
    }
    const uint64_t want = exec_in(ladder[0], need_of(ladder[0]));
    std::string needs = std::to_string(need_of(ladder[0]));
    for (;;) {
        const uint64_t last = need_of(ladder.back());
        P p{};
        // the limit at a step's need: that step's plan
        st = query(last, p);
        CHECK_MSG(st.ok() && same_plan(p, ladder.back()), "%s w%u: the limit at step %zu's need %llu gives another plan (byte %zu of %zu)",
                  name.c_str(), w, ladder.size(), (unsigned long long)last, first_diff(&p, &ladder.back(), sizeof p), sizeof p);
        if (last == 0) break;   // (no limit below 0 bytes: 0 means none)
        st = query(last - 1, p);
        if (!st.ok()) {
            CHECK_MSG(st.c == sbn4::code::insufficient && st.about == sbn4::subject::memory_bytes && st.limit == last - 1 &&
                          st.needed == last,
                      "%s w%u: below the last step (%llu bytes): code %u about %u needed %llu limit %llu", name.c_str(), w,
                      (unsigned long long)last, unsigned(st.c), unsigned(st.about), (unsigned long long)st.needed,
                      (unsigned long long)st.limit);
            break;
        }
        const uint64_t q = need_of(p);
        if (q >= last) {
            CHECK_MSG(false, "%s w%u: the step after %llu bytes needs %llu", name.c_str(), w, (unsigned long long)last,
                      (unsigned long long)q);
            break;
        }
        CHECK_MSG(exec_in(p, q) == want, "%s w%u: step %zu (%llu bytes) gives another result", name.c_str(), w,
                  ladder.size() + 1, (unsigned long long)q);
        ladder.push_back(p);
        needs += " " + std::to_string(q);
        if (ladder.size() > 64) {
            CHECK_MSG(false, "%s w%u: a ladder of more than 64 steps", name.c_str(), w);
            break;
        }
    }
    // random limits: within the ladder's range, above it, below it
    const uint64_t first = need_of(ladder.front()), least = need_of(ladder.back());
    for (unsigned i = 0; i < (extended ? 6u : 2u) && first; ++i) {
        const unsigned kind = i % 3;
        uint64_t lim = kind == 0 ? least + R.below(first - least + 1)
                       : kind == 1 ? first + 1 + R.below(first / 8 + 1)
                                   : (least > 1 ? 1 + R.below(least - 1) : 0);
        if (!lim || lim > room) continue;
        P p{};
        st = query(lim, p);
        ++random_limits;
        if (lim < least) {
            CHECK_MSG(st.c == sbn4::code::insufficient && st.needed == least && st.limit == lim,
                      "%s w%u: limit %llu below the least need %llu: code %u needed %llu", name.c_str(), w,
                      (unsigned long long)lim, (unsigned long long)least, unsigned(st.c), (unsigned long long)st.needed);
            continue;
        }
        // the step: the first (the largest need) within the limit
        size_t s = 0;
        while (need_of(ladder[s]) > lim) ++s;
        CHECK_MSG(st.ok() && same_plan(p, ladder[s]), "%s w%u: limit %llu: not step %zu (%llu bytes)",
                  name.c_str(), w, (unsigned long long)lim, s + 1, (unsigned long long)need_of(ladder[s]));
        if (st.ok()) CHECK_MSG(exec_in(p, lim) == want, "%s w%u: limit %llu gives another result", name.c_str(), w, (unsigned long long)lim);
    }
    ++walks;
    steps_total += unsigned(ladder.size());
    if (ladder.size() > 1) ++multi;
    if (ladder.size() > longest) longest = unsigned(ladder.size()), longest_name = name;
    if (report)
        std::printf("ladder_gate: %-34s w%u: %zu step%s: %s (%.3f s)\n", name.c_str(), w, ladder.size(), ladder.size() > 1 ? "s" : "",
                    needs.c_str(), gate::seconds() - t_walk);
}

std::string sz(size_t a) { return std::to_string(a); }
std::string sz(size_t a, size_t b) { return std::to_string(a) + "x" + std::to_string(b); }

// ---- the entries ----
void products(size_t an, size_t bn, bool square, unsigned w) {
    const limb *a = A(), *b = square ? A() : B(an);
    walk<pl::mul_plan>((square ? "sqr " : "mul ") + sz(an, bn), w,
                       [=](uint64_t m, pl::mul_plan &p) { return pl::mul_query(an, bn, square, {m, w}, p); },
                       [=](const pl::mul_plan &p, const sbn4::exec &e) {
                           pl::mul_execute(p, e, out1.data(), a, b);
                           return hash_limbs(out1.data(), an + bn);
                       });
}
void ntt48(size_t an, size_t bn, unsigned w) {
    const limb *a = A(), *b = B(an);
    walk<pl::ntt48_plan>("ntt48 " + sz(an, bn), w,
                         [=](uint64_t m, pl::ntt48_plan &p) { return pl::ntt48_query(an, bn, false, {m, w, true}, p); },
                         [=](const pl::ntt48_plan &p, const sbn4::exec &e) {
                             const auto mark = e.stack.save();
                             const void *t = pl::ntt48_prepare(p, e.stack, e.team);
                             void *work = e.stack.take(p.work_bytes, p.work_alignment > 64 ? p.work_alignment : 64);
                             pl::ntt48_execute(p, t, out1.data(), a, b, work, e.team);
                             e.stack.rewind(mark);
                             return hash_limbs(out1.data(), an + bn);
                         });
}
void middle(size_t an, size_t bn, unsigned w) {
    const limb *a = A(), *b = B(an);
    walk<pl::mulmid_plan>("mulmid " + sz(an, bn), w,
                          [=](uint64_t m, pl::mulmid_plan &p) { return pl::mulmid_query(an, bn, {m, w}, p); },
                          [=](const pl::mulmid_plan &p, const sbn4::exec &e) {
                              pl::mulmid_execute(p, e, out1.data(), a, b);
                              return hash_limbs(out1.data(), an - bn + 1);
                          });
}
void division(size_t na, size_t nb, pl::residue_want want, unsigned w) {
    const limb *a = A(), *b = B(na);
    const bool rem = want == pl::residue_want::remainder;
    walk<pl::div_plan>(std::string(rem ? "divrem " : "div ") + sz(na, nb), w,
                       [=](uint64_t m, pl::div_plan &p) { return pl::div_query(na, nb, want, {m, w}, p); },
                       [=](const pl::div_plan &p, const sbn4::exec &e) {
                           pl::div_execute(p, e, out1.data(), rem ? out2.data() : nullptr, a, b);
                           const uint64_t h = hash_limbs(out1.data(), na - nb + 1);
                           return rem ? hash_limbs(out2.data(), nb, h) : h;
                       });
}
void exact_division(size_t na, size_t nb, unsigned w) {
    // a = q b (q of na - nb + 1 limbs from the pool, b's top limb set): a's top limb may be zero, so a is na or na - 1
    // limbs; the exact query takes its true length
    static vec a;
    a.assign(na + 1, 0);
    {
        pl::mul_plan mp;
        CHECK(pl::mul_query(na - nb + 1, nb, false, {}, mp).ok());
        sbn4::frame f = exact_frame(mp.frame_bytes);
        pl::mul_execute(mp, sbn4::exec{f}, a.data(), B(na), A());
    }
    size_t n = na + 1;
    while (n && !a[n - 1]) --n;
    const limb *b = A();
    walk<pl::div_plan>("divexact " + sz(n, nb), w,
                       [=](uint64_t m, pl::div_plan &p) { return pl::div_query(n, nb, pl::residue_want::exact, {m, w}, p); },
                       [=](const pl::div_plan &p, const sbn4::exec &e) {
                           pl::div_execute(p, e, out1.data(), nullptr, a.data(), b);
                           return hash_limbs(out1.data(), n - nb + 1);
                       });
}
void root(size_t na, pl::root_want want, unsigned w) {
    const limb *a = A();
    const bool rem = want == pl::root_want::remainder;
    const size_t m = (na + 1) / 2;
    walk<pl::sqrt_plan>(std::string(rem ? "sqrtrem " : "sqrt ") + sz(na), w,
                        [=](uint64_t lim, pl::sqrt_plan &p) { return pl::sqrt_query(na, want, {lim, w}, p); },
                        [=](const pl::sqrt_plan &p, const sbn4::exec &e) {
                            pl::sqrt_execute(p, e, out1.data(), rem ? out2.data() : nullptr, a);
                            const uint64_t h = hash_limbs(out1.data(), m);
                            return rem ? hash_limbs(out2.data(), m + 1, h) : h;
                        });
}
void gcds(size_t na, size_t nb, unsigned w) {
    const limb *a = A(), *b = B(na);
    walk<pl::gcd_plan>("gcd " + sz(na, nb), w, [=](uint64_t m, pl::gcd_plan &p) { return pl::gcd_query(na, nb, {m, w}, p); },
                       [=](const pl::gcd_plan &p, const sbn4::exec &e) {
                           const size_t gn = pl::gcd_execute(p, e, out1.data(), a, b);
                           return hash_limbs(out1.data(), gn, gn);
                       });
    walk<pl::gcd_plan>("gcdext " + sz(na, nb), w,
                       [=](uint64_t m, pl::gcd_plan &p) { return pl::gcdext_query(na, nb, pl::gcdext_x | pl::gcdext_y, {m, w}, p); },
                       [=](const pl::gcd_plan &p, const sbn4::exec &e) {
                           pl::signed_limbs x{out2.data(), 0, false}, y{out2.data() + nb + 8, 0, false};
                           const size_t gn = pl::gcdext_execute(p, e, out1.data(), &x, &y, a, b);
                           uint64_t h = hash_limbs(out1.data(), gn, gn);
                           h = hash_limbs(x.p, x.n, h ^ x.n ^ (uint64_t(x.negative) << 40));
                           return hash_limbs(y.p, y.n, h ^ y.n ^ (uint64_t(y.negative) << 40));
                       });
    // jacobi (a / n): n odd
    static vec n;
    n.assign(B(na), B(na) + nb);
    n[0] |= 1;
    walk<pl::gcd_plan>("jacobi " + sz(na, nb), w, [=](uint64_t m, pl::gcd_plan &p) { return pl::jacobi_query(na, nb, {m, w}, p); },
                       [=](const pl::gcd_plan &p, const sbn4::exec &e) { return uint64_t(pl::jacobi_execute(p, e, a, n.data()) + 2); });
}
void radix(size_t n, unsigned w) {
    const limb *a = A();
    const pl::format_shape fs{10, n, 0, 0, pl::radix_mode::exact};
    uint64_t digits = 0;
    walk<pl::format_plan>("format " + sz(n), w, [=](uint64_t m, pl::format_plan &p) { return pl::format_query(fs, nullptr, {m, w}, p); },
                          [&digits, a](const pl::format_plan &p, const sbn4::exec &e) {
                              const pl::format_result r = pl::format_execute(p, e, text.data(), a);
                              digits = p.layout.integer_digits;
                              return hash(hash(0xcbf29ce484222325ull, &r, sizeof r), text.data(), p.layout.integer_digits);
                          });
    if (!digits) return;
    static std::vector<uint8_t> in;
    in.assign(text.begin(), text.begin() + std::ptrdiff_t(digits));
    walk<pl::parse_plan>("parse " + sz(digits), w,
                         [=](uint64_t m, pl::parse_plan &p) { return pl::parse_query({10, digits, 0, 0}, nullptr, {m, w}, p); },
                         [=](const pl::parse_plan &p, const sbn4::exec &e) {
                             const uint64_t r = pl::parse_execute(p, e, out1.data(), in.data());
                             return hash_limbs(out1.data(), p.limbs, r);
                         });
}

template <class P, class Q, class X> void fp_walk(const char *what, int64_t k, unsigned w, Q query, X run) {
    walk<P>(std::string("fp ") + what + " " + sz(size_t(k)), w, query,
            [run](const P &p, const sbn4::exec &e) { return hash_fp(run(p, e), out1.data()); });
}
void fps(int64_t k, unsigned w, bool functions) {
    const fp::fx x = frac(size_t(k)), y = frac2(size_t(k));
    const int64_t leps = -64 * k;
    const fp::mulshape ms = fp::mul_shape(x, y, leps);
    fp_walk<pl::fp_plan>("mul", k, w, [=](uint64_t m, pl::fp_plan &p) { return pl::fp_mul_query(ms, false, {m, w}, p); },
                         [=](const pl::fp_plan &p, const sbn4::exec &e) { return pl::fp_mul_execute(p, e, out1.data(), x, y); });
    fp_walk<pl::fp_plan>("inv", k, w, [=](uint64_t m, pl::fp_plan &p) { return pl::fp_inv_query(k, k, {m, w}, p); },
                         [=](const pl::fp_plan &p, const sbn4::exec &e) { return pl::fp_inv_execute(p, e, out1.data(), y); });
    fp_walk<pl::fp_plan>("div", k, w, [=](uint64_t m, pl::fp_plan &p) { return pl::fp_div_query(k, k, {m, w}, p); },
                         [=](const pl::fp_plan &p, const sbn4::exec &e) { return pl::fp_div_execute(p, e, out1.data(), x, y); });
    fp_walk<pl::fp_plan>("sqrt", k, w, [=](uint64_t m, pl::fp_plan &p) { return pl::fp_sqrt_query(k, k, {m, w}, p); },
                         [=](const pl::fp_plan &p, const sbn4::exec &e) { return pl::fp_sqrt_execute(p, e, out1.data(), x); });
    fp_walk<pl::fp_plan>("rsqrt", k, w, [=](uint64_t m, pl::fp_plan &p) { return pl::fp_rsqrt_query(k, k, {m, w}, p); },
                         [=](const pl::fp_plan &p, const sbn4::exec &e) { return pl::fp_rsqrt_execute(p, e, out1.data(), x); });
    fp_walk<pl::fp_plan>("cbrt", k, w, [=](uint64_t m, pl::fp_plan &p) { return pl::fp_cbrt_query(k, k, {m, w}, p); },
                         [=](const pl::fp_plan &p, const sbn4::exec &e) { return pl::fp_cbrt_execute(p, e, out1.data(), x); });
    if (!functions) return;
    fp_walk<pl::fp_exp_plan>("exp", k, w, [=](uint64_t m, pl::fp_exp_plan &p) { return pl::fp_exp_query(k, false, {m, w}, p); },
                             [=](const pl::fp_exp_plan &p, const sbn4::exec &e) { return pl::fp_exp_execute(p, e, out1.data(), x); });
    fp_walk<pl::fp_log_plan>("log", k, w, [=](uint64_t m, pl::fp_log_plan &p) { return pl::fp_log_query(k, false, {m, w}, p); },
                             [=](const pl::fp_log_plan &p, const sbn4::exec &e) { return pl::fp_log_execute(p, e, out1.data(), x); });
    for (auto [name, fn] : {std::pair<const char *, pl::fp_trig_fn>{"sin", pl::fp_trig_fn::sin}, {"atan", pl::fp_trig_fn::atan},
                            {"asin", pl::fp_trig_fn::asin}})
        fp_walk<pl::fp_trig_plan>(name, k, w, [=](uint64_t m, pl::fp_trig_plan &p) { return pl::fp_trig_query(k, fn, {m, w}, p); },
                                  [=](const pl::fp_trig_plan &p, const sbn4::exec &e) { return pl::fp_trig_execute(p, e, out1.data(), x); });
    fp_walk<pl::fp_trig_plan>("atan2", k, w, [=](uint64_t m, pl::fp_trig_plan &p) { return pl::fp_trig_query(k, pl::fp_trig_fn::atan2, {m, w}, p); },
                              [=](const pl::fp_trig_plan &p, const sbn4::exec &e) { return pl::fp_atan2_execute(p, e, out1.data(), x, y); });
    for (auto [name, fn] : {std::pair<const char *, pl::fp_hyp_fn>{"sinh", pl::fp_hyp_fn::sinh}, {"atanh", pl::fp_hyp_fn::atanh}})
        fp_walk<pl::fp_hyp_plan>(name, k, w, [=](uint64_t m, pl::fp_hyp_plan &p) { return pl::fp_hyp_query(k, fn, {m, w}, p); },
                                 [=](const pl::fp_hyp_plan &p, const sbn4::exec &e) { return pl::fp_hyp_execute(p, e, out1.data(), x); });
    fp_walk<pl::fp_root_plan>("root7", k, w, [=](uint64_t m, pl::fp_root_plan &p) { return pl::fp_root_query(k, 7, {m, w}, p); },
                              [=](const pl::fp_root_plan &p, const sbn4::exec &e) { return pl::fp_root_execute(p, e, out1.data(), x); });
    fp_walk<pl::fp_pow_plan>("pow", k, w, [=](uint64_t m, pl::fp_pow_plan &p) { return pl::fp_pow_query(k, y, {m, w}, p); },
                             [=](const pl::fp_pow_plan &p, const sbn4::exec &e) { return pl::fp_pow_execute(p, e, out1.data(), x, y); });
}

// A series' N / D is not unique (a ladder step cuts the chain elsewhere: other N and D within the same bound), its
// value is: |N / D - S| <= 2^-bits. The digest: the quotient (the library's fp division, 64 bits past the bound),
// normalized, its top bits - 128 bits (two values within 2^(1 - bits) of each other share them but for a cut within
// 2^-120 of them), its binary exponent and sign.
sbn4::region *aux = nullptr;
vec qz, qm;   // the quotient and its shifted copy (sized in main: no allocation inside the watched runs)
uint64_t quotient_digest(const se::value &n, const se::value &d, double bits) {
    size_t nn = n.n, nd = d.n;
    while (nn && !n.p[nn - 1]) --nn;
    while (nd && !d.p[nd - 1]) --nd;
    if (!nn || !nd) return 0x2e70 ^ nn ^ (nd << 1);
    const int64_t prec = int64_t(bits) + 64;
    CHECK_MSG(size_t(prec / 64 + 16) <= qz.size(), "a quotient past the gate's buffer");
    std::fill(qz.begin(), qz.end(), 0);
    fp::fxr r{};
    CHECK(fp::div(aux->exec(), r, qz.data(), {n.p, 0, nn}, {d.p, 0, nd}, -prec).ok());
    const size_t len = size_t(fp::len(r.ns));
    if (!len || !qz[len - 1]) return 0x2e71;
    const unsigned c = unsigned(__builtin_clzll(qz[len - 1]));
    const int64_t E = 64 * r.e - c + 64 * (int64_t(nn) - int64_t(nd)) + n.e2 - d.e2;
    for (size_t i = len; i-- > 0;) qm[i] = c ? qz[i] << c | (i ? qz[i - 1] >> (64 - c) : 0) : qz[i];   // the top bit set
    const size_t T = size_t(std::max<int64_t>(64, int64_t(bits) - 128));
    const size_t keep = std::min(len, (T + 63) / 64);
    limb *top = qm.data() + len - keep;
    if (T % 64 && keep == (T + 63) / 64) top[0] &= ~limb(0) << (64 - T % 64);
    uint64_t h = hash(0xcbf29ce484222325ull, &E, sizeof E);
    const uint32_t neg = n.neg ^ d.neg;
    h = hash(h, &neg, sizeof neg);
    return hash_limbs(top, keep, h);
}

uint64_t hash_value(const se::value &v, uint64_t h) {
    h = hash(h, &v.n, sizeof v.n);
    h = hash(h, &v.e2, sizeof v.e2);
    h = hash(h, &v.neg, sizeof v.neg);
    return hash_limbs(v.p, v.n, h);
}
void constants(size_t n, unsigned w) {
    const int64_t leps = -64 * int64_t(n);
    walk<se::constant_plan>("constant pi " + sz(n), w,
                            [=](uint64_t m, se::constant_plan &p) { return se::constant_query(se::constant_id::pi, leps, {m, w}, {}, p); },
                            [=](const se::constant_plan &p, const sbn4::exec &e) { return hash_fp(se::constant_execute(p, e, out1.data()), out1.data()); });
    walk<se::constant_plan>("constant log2 " + sz(n), w,
                            [=](uint64_t m, se::constant_plan &p) { return se::constant_query(se::constant_id::log2, leps, {m, w}, {}, p); },
                            [=](const se::constant_plan &p, const sbn4::exec &e) { return hash_fp(se::constant_execute(p, e, out1.data()), out1.data()); });
    const uint64_t digits = 19 * n / 2;
    walk<se::digits_plan>("digits e " + sz(digits), w,
                          [=](uint64_t m, se::digits_plan &p) { return se::constant_digits_query(se::constant_id::e, digits, {m, w}, {}, p); },
                          [=](const se::digits_plan &p, const sbn4::exec &e) {
                              const pl::format_result r = se::constant_digits(p, e, text.data());
                              // (the digits that hold: the integer area and r.fraction_digits after it)
                              return hash(hash(0xcbf29ce484222325ull, &r, sizeof r), text.data(), p.layout.integer_digits + r.fraction_digits);
                          });
    static se::series_facts F;
    CHECK(se::series_analyze(se::chudnovsky(), F).ok());
    walk<se::series_plan>("series chudnovsky " + sz(n), w,
                          [=](uint64_t m, se::series_plan &p) { return se::series_query(F, 64.0 * double(n), {m, w}, {}, p); },
                          [=](const se::series_plan &p, const sbn4::exec &e) {
                              se::value vn{out1.data(), 0, 0, 0, 0}, vd{out2.data(), 0, 0, 0, 0};
                              se::series_execute(p, e, vn, vd);
                              return quotient_digest(vn, vd, p.bits);
                          });
    uint64_t h = 16;   // n as gamma takes it for the precision (about P / 11.5, a power of two)
    while (h < 64 * uint64_t(n) / 11) h *= 2;
    const double bits = 64.0 * double(n);
    const uint64_t terms = se::harmonic_terms(h, bits);
    walk<se::harmonic_plan>("harmonic " + sz(h), w,
                            [=](uint64_t m, se::harmonic_plan &p) { return se::harmonic_query(h, terms, bits, {m, w}, {}, p); },
                            [=](const se::harmonic_plan &p, const sbn4::exec &e) {
                                const size_t q = out1.size() / 4;
                                se::harmonic_value v{{out1.data(), 0, 0, 0, 0}, {out1.data() + q, 0, 0, 0, 0},
                                                     {out1.data() + 2 * q, 0, 0, 0, 0}, {out1.data() + 3 * q, 0, 0, 0, 0}};
                                se::harmonic_execute(p, e, v);
                                uint64_t g = 0xcbf29ce484222325ull;
                                for (const se::value *x : {&v.d, &v.t, &v.e, &v.m}) g = hash_value(*x, g);
                                return g;
                            });
}
void bases(unsigned primes, int64_t k, unsigned w) {
    walk<se::exp_basis_plan>("exp basis " + sz(primes, size_t(k)), w,
                             [=](uint64_t m, se::exp_basis_plan &p) { return se::exp_basis_query(primes, k, {m, w}, p); },
                             [=](const se::exp_basis_plan &p, const sbn4::exec &e) {
                                 limb *o = aligned_out();
                                 se::exp_basis_build(p, e, o);
                                 return hash(0xcbf29ce484222325ull, o, p.bytes);
                             });
    walk<se::trig_basis_plan>("trig basis " + sz(primes, size_t(k)), w,
                              [=](uint64_t m, se::trig_basis_plan &p) { return se::trig_basis_query(primes, k, {m, w}, p); },
                              [=](const se::trig_basis_plan &p, const sbn4::exec &e) {
                                  limb *o = aligned_out();
                                  se::trig_basis_build(p, e, o);
                                  return hash(0xcbf29ce484222325ull, o, p.bytes);
                              });
}
void sieves(uint64_t a, uint64_t span, uint64_t terms, unsigned w) {
    walk<nt::prime_sieve_plan>("prime sieve " + sz(span), w,
                               [=](uint64_t m, nt::prime_sieve_plan &p) { return nt::prime_sieve_query(a, a + span, {m, w}, p); },
                               [=](const nt::prime_sieve_plan &p, const sbn4::exec &e) { return nt::prime_sieve_count(p, e); });
    static nt::poly_form f[2];
    f[0] = nt::linear_form(6, 1), f[1] = nt::linear_form(6, 5);
    const nt::poly_sieve_spec spec{f, 2, 1, 1 + terms, 0};
    walk<nt::poly_sieve_plan>("poly sieve " + sz(terms), w,
                              [=](uint64_t m, nt::poly_sieve_plan &p) { return nt::poly_sieve_query(spec, {m, w}, p); },
                              [=](const nt::poly_sieve_plan &p, const sbn4::exec &e) {
                                  // the table and the run from the one frame of the limit (the table first, kept)
                                  const auto mark = e.stack.save();
                                  void *table = e.stack.take(p.table_bytes, 64);
                                  const nt::poly_roots roots = nt::poly_sieve_prepare(p, e, table);
                                  uint64_t sum = 0;
                                  nt::poly_sieve_run(
                                      p, roots, e,
                                      [](void *ctx, unsigned, const nt::poly_chunk &c) {
                                          uint64_t s = 0;
                                          for (uint32_t j = 0; j < c.terms; ++j)
                                              for (uint32_t i = 0; i < c.forms; ++i)
                                                  s += (nt::poly_cofactor(c, j, i) ^ (c.k + j) * 0x9e3779b97f4a7c15ull) * (i + 1);
                                          __atomic_fetch_add(static_cast<uint64_t *>(ctx), s, __ATOMIC_RELAXED);
                                      },
                                      &sum);
                                  e.stack.rewind(mark);
                                  return sum;
                              });
}

// p(n): the result's limbs hashed (the ladder halves the width)
void partitions(uint64_t n, unsigned w) {
    walk<sbn4::partitions::pn_plan>("p(" + sz(n) + ")", w,
                                    [=](uint64_t m, sbn4::partitions::pn_plan &p) { return sbn4::partitions::pn_query(n, {m, w}, p); },
                                    [=](const sbn4::partitions::pn_plan &p, const sbn4::exec &e) {
                                        static std::vector<limb> out;
                                        out.assign(p.limbs, 0);
                                        sbn4::partitions::pn_report rep;
                                        const sbn4::status s = sbn4::partitions::pn_execute(p, e, out.data(), rep);
                                        CHECK_MSG(s.ok(), "p(%llu): status %u", (unsigned long long)n, unsigned(s.c));
                                        return hash_limbs(out.data(), rep.limbs);
                                    });
}

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &s)) out.push_back(c);
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    for (int i = 1; i < argc; ++i) {
        report = report || !std::strcmp(argv[i], "report");
        extended = extended || !std::strcmp(argv[i], "extended");
    }
    const bool slow = slow_build;
    const size_t shrink = gate::tsan ? 4 : gate::asan ? 2 : 1;   // the random sizes under the sanitizers
    const size_t top = extended ? 1200000 : 400000;
    pool.resize(4 * top + 256), out1.resize(4 * top + 256), out2.resize(4 * top + 256);
    for (auto &x : pool) x = R() | 1 | (limb(1) << 63);
    text.resize(24 * top + 4096);
    room = size_t(extended ? 3 : 1) << 30;
    guard = static_cast<uint8_t *>(mmap(nullptr, room + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + room, 4096, PROT_NONE) == 0);
    std::vector<int> cpus = allowed_cpus();
    if (cpus.size() > 4) cpus.resize(4);
    std::vector<std::vector<uint8_t>> store;
    if (cpus.size() >= 4) {
        cpu_set_t self;   // the caller leads the team from its first CPU (not floating over the workers' CPUs)
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = 4;
        o.park_us = 200;
        store.emplace_back(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&teams[4], o, store.back().data(), store.back().size()).ok());
    }
    sbn4::region helper;   // the series' quotients (outside the frames under test)
    CHECK(helper.create({}).ok());
    aux = &helper;
    qz.resize(70000 + 16), qm.resize(70000 + 16);
    const pl::residue_want rem = pl::residue_want::remainder, quo = pl::residue_want::quotient;
    // the fixed shapes: every tier of the products (W1 and on the team), each composite's routes
    for (unsigned w : {1u, 4u}) {
        products(5000, 5000, false, w);
        products(5000, 5000, true, w);
        products(37316, 37316, false, w);
        if (w == 1) products(120000, 3000, false, w);
        if (!slow) products(300000, 300000, false, w), ntt48(300000, 300000, w);
    }
    for (size_t n : {size_t(3000), size_t(30000)}) middle(2 * n - 1, n, 1);
    middle(199999, 100000, 4);
    for (size_t n : {size_t(3000), size_t(30000)}) {
        division(2 * n, n, rem, 1);
        root(2 * n, pl::root_want::remainder, 1);
        radix(n, 1);
    }
    division(60000, 30000, quo, 1);
    division(112500, 100000, rem, 1);
    exact_division(60000, 30000, 1);
    division(200000, 100000, rem, 4);
    root(200000, pl::root_want::root, 4);
    radix(100000, 4);
    gcds(4000, 3750, 1);
    gcds(20000, 18750, 4);
    fps(3000, 1, true);
    if (!slow) fps(10000, 1, true);
    fps(30000, 4, false);
    if (!slow) fps(10000, 4, true);
    constants(slow ? 2048 : 4096, 1);
    constants(slow ? 2048 : 8192, 4);
    bases(8, slow ? 1024 : 4096, 1);
    bases(16, slow ? 1024 : 4096, 4);
    sieves(uint64_t(1) << 40, 4000000, 1000000, 1);
    sieves(uint64_t(1) << 40, 4000000, 1000000, 4);
    partitions(1000, 1);
    partitions(30000, 1);
    partitions(slow ? 100000 : 10000000, 1);
    partitions(slow ? 100000 : 10000000, 4);
    if (extended) {   // the larger shapes: NTT48 plans of more primes, the composites over them
        for (unsigned w : {1u, 4u}) {
            products(1000000, 1000000, false, w);
            products(1000000, 1000000, true, w);
            ntt48(1000000, 1000000, w);
            middle(799999, 400000, w);
            division(1000000, 500000, rem, w);
            root(1000000, pl::root_want::remainder, w);
            radix(400000, w);
            gcds(100000, 93750, w);
            fps(100000, w, false);
            fps(40000, w, true);
            constants(65536, w);
            bases(24, 16000, w);
            sieves(uint64_t(1) << 50, 100000000, 10000000, w);
            partitions(1000000000, w);
        }
        products(1200000, 60000, false, 1);
    }
    // random shapes (contract 02 "开工后不失败"): every kind of entry, a random size, width and the random limits above
    struct kind {
        const char *name;
        size_t hi, hi_extended;   // sizes in [hi / 64, hi]
        void (*run)(size_t n, unsigned w);
    };
    const kind kinds[] = {
        {"mul", 60000, 1000000, [](size_t n, unsigned w) { products(n, 1 + R.below(n), false, w); }},
        {"sqr", 60000, 1000000, [](size_t n, unsigned w) { products(n, n, true, w); }},
        {"ntt48", 400000, 1000000, [](size_t n, unsigned w) { ntt48(n, n / 2 + R.below(n / 2), w); }},
        {"mulmid", 60000, 600000, [](size_t n, unsigned w) { middle(n + R.below(n), n, w); }},
        {"divrem", 60000, 600000, [](size_t n, unsigned w) { division(n + 1 + R.below(n), n, pl::residue_want::remainder, w); }},
        {"div", 60000, 600000, [](size_t n, unsigned w) { division(n + 1 + R.below(n), n, pl::residue_want::quotient, w); }},
        {"divexact", 60000, 600000, [](size_t n, unsigned w) { exact_division(n + 1 + R.below(n), n, w); }},
        {"sqrtrem", 120000, 1000000, [](size_t n, unsigned w) { root(n, pl::root_want::remainder, w); }},
        {"sqrt", 120000, 1000000, [](size_t n, unsigned w) { root(n, pl::root_want::root, w); }},
        {"gcd", 16000, 100000, [](size_t n, unsigned w) { gcds(n, 1 + R.below(n), w); }},
        {"radix", 60000, 400000, [](size_t n, unsigned w) { radix(n, w); }},
        {"fp", 30000, 200000, [](size_t n, unsigned w) { fps(int64_t(n), w, false); }},
        {"fp functions", 8000, 40000, [](size_t n, unsigned w) { fps(int64_t(n), w, true); }},
        {"constants", 8192, 65536, [](size_t n, unsigned w) { constants(n, w); }},
        {"bases", 4096, 16000, [](size_t n, unsigned w) { bases(1 + unsigned(R.below(slow_build ? 12 : 24)), int64_t(n), w); }},
        {"sieves", 4000000, 100000000, [](size_t n, unsigned w) {
             sieves((uint64_t(1) << (20 + R.below(40))) + R.below(1u << 30), n, n / 4, w);
         }},
        {"partitions", 10000000, 1000000000, [](size_t n, unsigned w) { partitions(1001 + n, w); }},
    };
    for (unsigned round = 0; round < (extended ? 3u : 1u); ++round)
        for (const kind &k : kinds) {
            const size_t hi = extended ? k.hi_extended : k.hi / shrink;
            const size_t n = hi / 64 + R.below(hi - hi / 64 + 1);
            k.run(n, R.below(2) ? 4 : 1);
        }
    munmap(guard, room + 4096);
    if (teams[4]) sbn4::team_destroy(teams[4]);   // (its workers stopped and joined before their storage goes)
    std::printf("ladder_gate: %u ladders walked (%u with more than one step, %u steps in all, the longest %u: %s), %u random "
                "limits, %.2f s\n",
                walks, multi, steps_total, longest, longest_name.c_str(), random_limits, gate::seconds() - t0);
    CHECK(walks > (teams[4] ? 100u : 60u) && multi > (teams[4] ? 8u : 0u));
    return gate::finish("ladder_gate");
}
