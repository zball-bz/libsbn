// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sinh, cosh, tanh, asinh, acosh, atanh (plan/fhyp.hpp, api/fp.hpp; docs/proofs/fp-hyp.md): |z - f(x)| < 2^leps decided
// by tests/support/hyp_checks.hpp on the gate's own exp reference; z normalized on grid L2 within its need, no write past
// it, the input unchanged, the same bits twice; nothing allocated. Contract 04 "fp 误差": k on the 1/16-octave grid 1 ..
// 512 (the pieces' S kernels and their plans), every input kind at every point:
//   - sinh, cosh, tanh: [1/2, 1), below B^-1, below 2^-40, [1, 40), both signs; one limb; long (2k + 3 limbs); large |x|
//     where e^-|x| leaves the grid (sinh's exp / 2, cosh without 1 / Y, tanh's 1 - B^L2) and just short of it;
//   - asinh: the same and B^3 .. B^5; acosh: 1 + t with t below B^-1 .. B^-2k, [2, 1000), B^3, x = 1 (zero), one limb, long
//     x; atanh: [1/2, 1), small, one limb, long, 1 - delta with delta below B^-1 .. B^-4k (the all-ones limbs), both signs;
//   - the format's exponent ends (x.e to -(2^55 - 64) and 2^55, k 1 .. 20): sinh, tanh, asinh, atanh of tiny x within
//     |x|^3 of x, cosh within x^2 of 1, tanh of huge |x| within e^-2|x| of +-1, asinh and acosh of huge x by log(2x)
//     (hyp_checks.hpp's exact checks), sinh and cosh past the products' limbs: size_limit 507, z and out untouched;
//   - the domains (acosh x < 1, atanh |x| >= 1): subject::domain, z and out untouched;
//   - the plan at 600 and 1100: the exact quote (a frame ending at a PROT_NONE page; one byte below insufficient);
//   - with an exp basis (7 primes, k 4200, built for fp_hyp_basis_k(4200)): the results within 2 2^leps of the ones without.
// The gate: every variant to k 24, every kind (one variant, in turn) at every point to 128, one case a point (the kinds
// in turn) to 512. `extended` (config/extended.json): every kind at every point 129 .. 1024, one case a point to the cap
// (argument 2, default 8192).
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include "support/gate.hpp"
#include "support/hyp_checks.hpp"
#include "gen/entries.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace hypchk;
namespace pl = sbn4::plan;
gate::rng R(0x4b7e19c3);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
uint64_t cases[6], end_cases = 0;
const char *names[] = {"sinh", "cosh", "tanh", "asinh", "acosh", "atanh"};
int64_t kcap = 4000;   // (the largest k a case may reach: the grid's top plus the inputs' margins)

// the value's decision: hyp_checks.hpp's exact checks at the format's exponent ends, the exp reference elsewhere
bool decided(fn f, const fx &x, const fx &z, int64_t leps) {
    if (tiny_applies(f, x, leps)) return tiny_ok(f, x, z, leps);
    if (f == TANH && x.e >= 2) return tanh_huge_ok(x, z, leps);
    if ((f == ASINH || f == ACOSH) && x.e >= 9) {
        CHECK_MSG(log2x_applies(x, leps), "%s: x.e %lld at leps %lld: no reference", names[f], (long long)x.e, (long long)leps);
        return log2x_ok(f, x, z, leps);
    }
    return value_ok(f, x, z, leps);
}

int64_t top_of(fn f, const fx &x) {
    switch (f) {
    case SINH: return sbn4::fp::sinh_top(x);
    case COSH: return sbn4::fp::cosh_top(x);
    case TANH: return sbn4::fp::tanh_top(x);
    case ASINH: return sbn4::fp::asinh_top(x);
    case ACOSH: return sbn4::fp::acosh_top(x);
    default: return sbn4::fp::atanh_top(x);
    }
}
sbn4::status call(fn f, fxr &r, limb *z, const fx &x, int64_t leps, const pl::fp_exp_basis *b = nullptr) {
    const auto e = reg.exec();
    if (b) switch (f) {
        case SINH: return sbn4::fp::sinh(e, r, z, x, leps, *b);
        case COSH: return sbn4::fp::cosh(e, r, z, x, leps, *b);
        case TANH: return sbn4::fp::tanh(e, r, z, x, leps, *b);
        case ASINH: return sbn4::fp::asinh(e, r, z, x, leps, *b);
        case ACOSH: return sbn4::fp::acosh(e, r, z, x, leps, *b);
        default: return sbn4::fp::atanh(e, r, z, x, leps, *b);
        }
    switch (f) {
    case SINH: return sbn4::fp::sinh(e, r, z, x, leps);
    case COSH: return sbn4::fp::cosh(e, r, z, x, leps);
    case TANH: return sbn4::fp::tanh(e, r, z, x, leps);
    case ASINH: return sbn4::fp::asinh(e, r, z, x, leps);
    case ACOSH: return sbn4::fp::acosh(e, r, z, x, leps);
    default: return sbn4::fp::atanh(e, r, z, x, leps);
    }
}

// the one call: ok, nothing allocated, normalized within the need, no write past it, deterministic, within 2^leps
void one(fn f, const fx &x, int64_t leps, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2;
    CHECK_MSG(k <= kcap, "%s %s: k %lld past the gate's %lld (a case built wrong)", names[f], what, (long long)k, (long long)kcap);
    if (k > kcap) return;
    if (std::getenv("HYP_TRACE")) std::printf("  %.3f %s %s k %lld x.e %lld leps %lld\n", gate::seconds(), names[f], what, (long long)k,
                                             (long long)x.e, (long long)leps), std::fflush(stdout);
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 8, 0xa5a5a5a5a5a5a5a5ull), z2(z.size());
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{7, 7}, r2{7, 7};
    allocation_watch_start();
    const sbn4::status st = call(f, r, z.data(), x, leps), st2 = call(f, r2, z2.data(), x, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(st.ok() && st2.ok(), "%s %s: status %d (k %lld)", names[f], what, int(st.c), (long long)k);
    if (!st.ok()) return;
    ++cases[f];
    const int64_t nz = sbn4::fp::len(r.ns);
    for (size_t i = size_t(std::max<int64_t>(k, 0)); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK_MSG(nz <= std::max<int64_t>(k, 0) && (nz == 0 ? r.e == 0 && r.ns == 0 : z[size_t(nz - 1)] != 0 && r.e - nz == L2),
              "%s %s: not normalized on grid L2 (k %lld, n %lld, e %lld)", names[f], what, (long long)k, (long long)nz,
              (long long)r.e);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z.data(), z2.data(), size_t(nz) * 8) == 0, "%s %s: not deterministic",
              names[f], what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(decided(f, x, fx{z.data(), r.e, r.ns}, leps), "%s %s: |error| >= 2^%lld (k %lld, x.e %lld, n %lld, neg %d)",
              names[f], what, (long long)leps, (long long)k, (long long)x.e, (long long)sbn4::fp::len(x.ns),
              int(bool(x.ns & sbn4::fp::sign_bit)));
}
// the plan at its exact quote (a frame ending at the guard page); one byte below insufficient
void planned(fn f, const fx &x, int64_t leps, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2;
    if (k <= 0) return;
    const auto fnp = pl::fp_hyp_fn(int(f));
    pl::fp_hyp_plan p;
    allocation_watch_start();
    const sbn4::status s = pl::fp_hyp_query(k, fnp, {0, 1}, p);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok() && p.frame_bytes <= guard_room, "%s %s: query code %d", names[f], what, int(s.c));
    if (!s.ok()) return;
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = pl::fp_hyp_execute(p, sbn4::exec{fr}, z.data(), x);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    ++cases[f];
    CHECK_MSG(value_ok(f, x, fx{z.data(), r.e, r.ns}, leps), "%s %s (planned): |error| >= 2^%lld (k %lld)", names[f], what,
              (long long)leps, (long long)k);
    pl::fp_hyp_plan q;
    const sbn4::status s3 = pl::fp_hyp_query(k, fnp, {p.frame_bytes - 1, 1}, q);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s %s: one byte below the quote", names[f], what);
}

struct operand {
    big d;
    fx v;
};
operand make(size_t n, int64_t e, limb top, bool neg) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}
// 1 + t (sub 0) or 1 - t (sub 1), t in [B^-(d + 1), B^-d) on n = d + 3 fraction limbs
operand near_one(int64_t d, bool sub) {
    const int64_t n = d + 3;
    big T(size_t(n - d), 0);
    for (auto &w : T) w = R();
    T.back() = R() | 1;
    big X = sub ? subb(shl(big{1}, 64 * n), T) : addb(shl(big{1}, 64 * n), T);
    operand o;
    o.d = X;
    while (!o.d.empty() && !o.d.back()) o.d.pop_back();
    o.v = {o.d.data(), int64_t(o.d.size()) - n, uint64_t(o.d.size())};
    return o;
}
int64_t leps_for(fn f, const fx &x, int64_t k) { return 64 * (top_of(f, x) - k) + 2 + int64_t(R.below(64)); }

// The cases at k, grouped by input kind (each group's variants: its functions and sub-cases). all: every variant of every
// group; else one variant of each group, the point's turn (every kind at every point, each variant every few points).
using group = std::vector<std::function<void()>>;
std::vector<group> groups_at(int64_t k) {
    const size_t uk = size_t(k);
    std::vector<group> g;
    auto add = [&](group v) { g.push_back(std::move(v)); };
    auto each = [&](std::initializer_list<fn> fs, std::function<void(fn)> c) {
        group v;
        for (fn f : fs) v.push_back([c, f] { c(f); });
        add(std::move(v));
    };
    each({SINH, COSH, TANH, ASINH, ATANH}, [=](fn f) {
        operand a = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
        one(f, a.v, leps_for(f, a.v, k), "[1/2, 1)");
    });
    each({SINH, COSH, TANH, ASINH, ATANH}, [=](fn f) {
        operand m = make(uk + 1, -1 - int64_t(R.below(2)), R(), R.below(2));
        one(f, m.v, leps_for(f, m.v, k), "below B^-1");
    });
    each({SINH, COSH, TANH, ASINH, ATANH}, [=](fn f) {
        operand s = make(uk + 1, 0, R() >> (40 + R.below(20)), R.below(2));
        one(f, s.v, leps_for(f, s.v, k), "below 2^-40");
    });
    each({SINH, COSH, TANH, ASINH}, [=](fn f) {
        operand b = make(uk + 2, 1, 1 + R.below(40), R.below(2));
        one(f, b.v, leps_for(f, b.v, k), "[1, 40)");
    });
    each({SINH, COSH, TANH, ASINH, ACOSH, ATANH}, [=](fn f) {   // the shortest operand
        operand o = f == ACOSH ? make(1, 1, 2 + (R() >> R.below(62)), false)
                    : f == ATANH ? make(1, -int64_t(R.below(3)), R() | 1, R.below(2))
                    : R.below(2) ? make(1, 1, 1 + R.below(40), R.below(2)) : make(1, -int64_t(R.below(3)), R() | 1, R.below(2));
        one(f, o.v, leps_for(f, o.v, k), "one limb");
    });
    each({SINH, COSH, TANH, ASINH, ACOSH, ATANH}, [=](fn f) {   // the longest: 2k + 3 limbs
        operand o = f == ACOSH ? make(2 * uk + 3, 1, 2 + R.below(998), false)
                    : f == ATANH || R.below(2) ? make(2 * uk + 3, 0, R() | 1, R.below(2)) : make(2 * uk + 3, 1, 1 + R.below(40), R.below(2));
        if (f == ACOSH) o.v.ns &= ~sbn4::fp::sign_bit;
        one(f, o.v, leps_for(f, o.v, k), "long");
    });
    {   // large |x|: e^-|x| below the grid L2 - 3 from s ~ 32 ln 2 (k + 3) (sinh's L2 ~ s / (64 ln 2) - k), and short of it
        group v;
        for (int c : {-2, 3})
            for (fn f : {SINH, COSH, TANH})
                v.push_back([=] {
                    operand b = make(uk + 2, 1, limb(22.1807 * double(k + 3 + c)), R.below(2));
                    one(f, b.v, leps_for(f, b.v, k), c > 0 ? "e^-x below the grid" : "e^-x near the grid");
                });
        add(std::move(v));
    }
    {   // acosh: 1 + t, t below B^-1 .. B^-2k
        group v;
        for (int64_t d : {int64_t(0), int64_t(1), k / 2 + 1, k, 2 * k})
            v.push_back([=] {
                operand o = near_one(d, false);
                one(ACOSH, o.v, leps_for(ACOSH, o.v, k), "1 + t");
            });
        add(std::move(v));
    }
    {   // acosh: [2, 1000), B^3, long 1 + t, x = 1
        group v;
        v.push_back([=] {
            operand b = make(uk + 2, 1, 2 + R.below(998), false);
            one(ACOSH, b.v, leps_for(ACOSH, b.v, k), "[2, 1000)");
        });
        v.push_back([=] {
            operand h = make(uk / 2 + 1, 3, R(), false);
            one(ACOSH, h.v, leps_for(ACOSH, h.v, k), "B^3");
        });
        v.push_back([=] {
            operand l = make(3 * uk + 4, 1, 1, false);   // (long: 1 + t with 3k limbs of t)
            one(ACOSH, l.v, leps_for(ACOSH, l.v, k), "long 1 + t");
        });
        v.push_back([=] {
            static const limb one_l = 1;
            const fx u{&one_l, 1, 1};
            one(ACOSH, u, 64 * (1 - k) + 2, "1");   // (acosh_top(1) is -2^60: the grid of k limbs from the units)
        });
        add(std::move(v));
    }
    {   // atanh near 1 (j all-ones limbs): delta below B^-1 .. B^-2k, B^-4k to 64 limbs
        group v;
        for (int64_t d : {int64_t(0), int64_t(1), k / 2 + 1, k, 2 * k, 4 * k}) {
            if (d == 4 * k && k > 64) continue;
            v.push_back([=] {
                operand o = near_one(d, true);
                if (R.below(2)) o.v.ns |= sbn4::fp::sign_bit;
                one(ATANH, o.v, leps_for(ATANH, o.v, k), "1 - delta");
            });
        }
        add(std::move(v));
    }
    {   // asinh: B^3 .. B^5
        group v;
        for (int64_t e : {int64_t(3), int64_t(5)})
            v.push_back([=] {
                operand h = make(uk / 2 + 1, e, R(), R.below(2));
                one(ASINH, h.v, leps_for(ASINH, h.v, k), "B^3 .. B^5");
            });
        add(std::move(v));
    }
    return g;
}
unsigned point = 0;
// mode 0: every variant of every kind; 1: one variant of each kind (every kind at the point); 2: one case (the kinds in
// turn from point to point)
void cases_k(int64_t k, int mode) {
    std::vector<group> g = groups_at(k);
    if (mode == 2) {
        group &v = g[point % g.size()];
        v[size_t(R.below(v.size()))]();
    } else {
        for (group &v : g) {
            if (mode == 0)
                for (auto &c : v) c();
            else
                v[(point + size_t(R.below(v.size()))) % v.size()]();
        }
    }
    ++point;
}

// The format's exponent ends (contract 04: x.e to +-2^55; leps within +-2^61)
void ends() {
    static const int64_t tiny_e[] = {-3, -1000, -(int64_t(1) << 40), -(int64_t(1) << 54), -((int64_t(1) << 55) - 64)};
    static const int64_t huge_e[] = {2, 9, 1000, int64_t(1) << 40, int64_t(1) << 54, int64_t(1) << 55};
    for (int64_t k : {1, 2, 3, 5, 8, 20}) {
        const size_t uk = size_t(k);
        for (int64_t e : tiny_e)
            for (size_t nl : {size_t(1), uk + 1})
                for (fn f : {SINH, COSH, TANH, ASINH, ATANH}) {
                    operand o = make(nl, e, R() | 1, R.below(2));
                    one(f, o.v, leps_for(f, o.v, k), "tiny x");
                    ++end_cases;
                }
        for (int64_t e : huge_e)
            for (size_t nl : {size_t(1), uk + 1}) {
                operand t = make(nl, e, R() | 1, R.below(2));
                one(TANH, t.v, leps_for(TANH, t.v, k), "huge |x|");
                for (fn f : {ASINH, ACOSH}) {
                    operand o = make(nl, e, R() | 1, f == ASINH && R.below(2));
                    const int64_t leps = leps_for(f, o.v, k);
                    if (e >= 9 && !log2x_applies(o.v, leps)) continue;   // (x.e 9 at k 20: past the log 2x check's reach)
                    one(f, o.v, leps, "huge x");
                    end_cases += 2;
                }
                // sinh, cosh past the products' limbs: size_limit 507, z and out untouched
                for (fn f : {SINH, COSH}) {
                    operand o = make(nl, e, R() | 1, R.below(2));
                    limb zz[4] = {9, 9, 9, 9};
                    fxr r{7, 7};
                    const sbn4::status st = call(f, r, zz, o.v, int64_t(1) << 61);
                    CHECK_MSG(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit &&
                                  st.value == sbn4::spec::limit_fp_hyp_limbs.id && r.e == 7 && r.ns == 7 && zz[0] == 9,
                              "%s of x.e %lld: code %d about %d value %u", names[f], (long long)e, int(st.c), int(st.about), st.value);
                    ++end_cases;
                }
            }
    }
    // x.e = 1, |x| near 2^63: e^|x| past the format at every leps within 2^61: size_limit 507
    for (fn f : {SINH, COSH}) {
        operand o = make(2, 1, (limb(1) << 62) | R(), R.below(2));
        limb zz[4] = {9, 9, 9, 9};
        fxr r{7, 7};
        const sbn4::status st = call(f, r, zz, o.v, int64_t(1) << 61);
        CHECK_MSG(st.c == sbn4::code::unsupported && st.value == sbn4::spec::limit_fp_hyp_limbs.id && zz[0] == 9, "%s of |x| ~ 2^63", names[f]);
        ++end_cases;
    }
}

void domains() {
    static const limb half_l = limb(1) << 63, one_l = 1, three = 3;
    const fx h{&half_l, 0, 1}, u{&one_l, 1, 1}, um{&one_l, 1, 1 | sbn4::fp::sign_bit}, t{&three, 1, 1};
    limb z[4] = {9, 9, 9, 9};
    fxr r{7, 7};
    CHECK(sbn4::fp::acosh(reg.exec(), r, z, h, -64).about == sbn4::subject::domain && r.e == 7 && z[0] == 9);
    CHECK(sbn4::fp::acosh(reg.exec(), r, z, um, -64).about == sbn4::subject::domain && r.e == 7);
    CHECK(sbn4::fp::atanh(reg.exec(), r, z, u, -64).about == sbn4::subject::domain && r.e == 7);
    CHECK(sbn4::fp::atanh(reg.exec(), r, z, t, -64).about == sbn4::subject::domain && r.e == 7);
}

// sinh and tanh whose expm1 piece is an expm1 plan of k 384 .. 512 run outside the S kernel's tier (plan/fexp.cpp, the
// planned path quoted there; docs/proofs/fp-exp.md 14; before 2026-11-11 (R1b) that plan ran the S kernel for every
// argument: SIGSEGV): s = |x| < 1 below B^-E, top limb in [2^62, 2^63), both signs, at the largest E whose piece is off the
// tiny path (sinh: expm1(s) on grid L2 - 2; tanh: expm1(2 s) to N = k + 3 limbs, 2 s from s fitted to N); the one call and
// the plan at its exact quote
uint64_t gap_cases = 0;
bool piece_gap(fn f, const fx &x, int64_t leps) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2, n = sbn4::fp::len(x.ns);
    const limb top = x.d[n - 1], next = n > 1 ? x.d[n - 2] : 0;
    limb t2[2] = {(top << 1) | (next >> 63), top >> 63};   // (2 s's top limbs: tanh_run's T2 from s fitted to N)
    const fx a = f == SINH ? fx{x.d, x.e, uint64_t(n)} : t2[1] ? fx{t2, x.e + 1, 2} : fx{t2, x.e, 1};
    const int64_t kk = f == SINH ? sbn4::fp::expm1_top(a) - (L2 - 2) : k + 3;
    return kk <= sbn4::core::fp::exp_max_limbs && !sbn4::core::fp::expm1_s_tier(a, 64 * (sbn4::fp::expm1_top(a) - kk) + 2);
}
void gap_pieces(bool slow) {
    for (int64_t k : {384, 450, 508}) {
        if (slow && k == 450) continue;
        for (fn f : {SINH, TANH})
            for (int neg = 0; neg < 2; ++neg) {
                const limb top = (R() >> 2) | limb(1) << 62;
                int64_t E = 0;
                for (int64_t e = 1; e <= k; ++e) {   // (the piece turns tiny at about k / 3)
                    const operand o = make(size_t(k) + 1, -e, top, neg);
                    if (piece_gap(f, o.v, 64 * (top_of(f, o.v) - k) + 2)) E = e;
                }
                CHECK_MSG(E > 0, "%s at k %lld: no x below 1 whose expm1 piece leaves the S tier", names[f], (long long)k);
                if (!E) continue;
                operand o = make(size_t(k) + 1, -E, top, neg);
                const int64_t leps = leps_for(f, o.v, k);
                CHECK(piece_gap(f, o.v, leps));
                one(f, o.v, leps, "expm1 piece outside the S tier");
                planned(f, o.v, leps, "expm1 piece outside the S tier");
                ++gap_cases;
            }
    }
}

// with an exp basis of exactly plan::fp_hyp_basis_k(k) limbs (fhyp.cpp basis_serves: it serves every exp / log piece): the same
// function within 2 2^leps of the call without (both within 2^leps)
void with_basis() {
    sbn4::series::exp_basis_plan bp;
    const int64_t KB = pl::fp_hyp_basis_k(4200);
    CHECK(sbn4::series::exp_basis_query(7, KB, {0, 1}, bp).ok());
    std::unique_ptr<limb, decltype(&std::free)> blk(static_cast<limb *>(std::aligned_alloc(64, (bp.bytes + 63) & ~uint64_t(63))),
                                                    &std::free);
    sbn4::series::exp_basis_build(bp, reg.exec(), blk.get());
    pl::fp_exp_basis b;
    CHECK(pl::fp_exp_basis_open(blk.get(), bp.bytes, b).ok());
    const int64_t k = 4200;
    for (fn f : {SINH, COSH, TANH, ASINH, ACOSH, ATANH}) {
        operand a = f == ACOSH ? make(size_t(k) + 2, 1, 1 + R.below(30), false) : make(size_t(k) + 1, 0, R() | limb(1) << 63, R.below(2));
        const int64_t leps = 64 * (top_of(f, a.v) - k) + 2;
        std::vector<limb> z1(size_t(k) + 8), z2(size_t(k) + 8);
        fxr r1{}, r2{};
        CHECK(call(f, r1, z1.data(), a.v, leps).ok() && call(f, r2, z2.data(), a.v, leps, &b).ok());
        const sv A = at_bits(fx{z1.data(), r1.e, r1.ns}, 64 * k), Bv = at_bits(fx{z2.data(), r2.e, r2.ns}, 64 * k);
        const sv D = sadd(A, sneg(Bv));
        CHECK_MSG(below(D.m, leps + 64 * k + 1), "%s with an exp basis: the two calls differ by 2^%lld", names[f],
                  (long long)(bitlen(D.m) - 64 * k));
        ++cases[f];
    }
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const int64_t extended_cap = argc > 2 ? std::atoll(argv[2]) : 8192;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 32;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    const bool progress = std::getenv("HYP_PROGRESS");
    // the 1/16-octave grid: every k to 16, then round(16 2^(i / 16))
    std::vector<int64_t> grid;
    for (int64_t k = 1; k <= 16; ++k) grid.push_back(k);
    for (int i = 1; i <= 16 * 12; ++i) {
        const int64_t k = int64_t(std::lround(16 * std::exp2(i / 16.0)));
        if (k > grid.back()) grid.push_back(k);
    }
    if (!extended) {   // every variant to 24 (16), every kind at every point to 128 (64), one case a point to 512 (128)
        const int64_t all = slow ? 16 : 24, kinds = slow ? 64 : 128, top = slow ? 128 : 512;
        for (int64_t k : grid) {
            if (k > top) break;
            cases_k(k, k <= all ? 0 : k <= kinds ? 1 : 2);
            if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
        }
        ends();
        if (progress) std::printf("  ends at %.2f s\n", gate::seconds() - t0);
    } else {   // every kind at every point from 129 to 1024, then one case a point to the cap
        kcap = 1 << 15;
        for (int64_t k : grid) {
            if (k <= 128 || k > extended_cap) continue;
            cases_k(k, k <= 1024 ? 1 : 2);
            if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
        }
        std::printf("fp_hyp_gate (extended): the 1/16-octave grid 129 .. %lld, %.2f s\n", (long long)extended_cap, gate::seconds() - t0);
        return gate::finish("fp_hyp_gate");
    }
    for (int64_t k : {600, 1100}) {
        if (slow && k > 600) continue;
        for (fn f : {SINH, COSH, TANH, ASINH, ACOSH, ATANH}) {
            operand a = f == ACOSH ? make(size_t(k) + 2, 1, 1 + R.below(30), false) : make(size_t(k) + 1, 0, R() | limb(1) << 63, R.below(2));
            planned(f, a.v, leps_for(f, a.v, k), "planned");
        }
    }
    {
        const double tg = gate::seconds();
        gap_pieces(slow);
        std::printf("fp_hyp_gate: %llu sinh / tanh cases with the expm1 piece outside the S tier (k 384 .. 508), %.2f s\n",
                    (unsigned long long)gap_cases, gate::seconds() - tg);
    }
    domains();
    if (!slow) with_basis();
    if (progress) std::printf("  basis at %.2f s\n", gate::seconds() - t0);
    std::printf("fp_hyp_gate: sinh %llu, cosh %llu, tanh %llu, asinh %llu, acosh %llu, atanh %llu cases (%llu at the exponent "
                "ends), %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)cases[1], (unsigned long long)cases[2],
                (unsigned long long)cases[3], (unsigned long long)cases[4], (unsigned long long)cases[5], (unsigned long long)end_cases,
                gate::seconds() - t0);
    return gate::finish("fp_hyp_gate");
}
