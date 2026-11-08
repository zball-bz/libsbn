// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sin, cos, tan, atan, asin, acos, atan2 (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_sin ..
// fp_atan2, docs/proofs/fp-trig.md): against tests/support/trig_ref.hpp (the gate's own pi, sin and cos: no tables),
// |z - f(x)| < 2^leps decided on integers with the reference's error counted:
//   - sin, cos: z against the reference directly; tan: z cos x - sin x against 2^leps |cos x| (the reference at a
//     precision raised by cos x's leading zeros);
//   - atan2(y, x) (atan: (x, 1); asin: (x, c); acos: (c, x), c = sqrt(1 - x^2) as an integer root): |x sin z - y cos z|
//     = r |sin(z - theta)| below 2^leps r (1 - 2^-8) with r >= max(|x|, |y|), and x cos z + y sin z > 0 (the branch);
// z normalized within its need on grid L2, no write past need or below z, the input unchanged, the same bits twice.
// The 1/16-octave grid of k: every k to 16, then round(16 2^(i/16)) to 504 (28 .. 33: atan's levels); at every point one
// operand per kind for sin, cos and tan together (one reference evaluation, trig_ref.hpp's cache): [1/2, 1), [1, 1000),
// exponents to 30 limbs, small, moderately small and tiny x, 1-limb x and x of 2k + 3 limbs, near multiples of pi / 2
// (tan's poles), x.e 400 .. 511; atan, asin, acos of the same kinds, |x| near 1 (asin, acos: 1 - delta to B^-(2k + 2)),
// +-1; atan2 in every quadrant, zero operands, exponent gaps +-(k + 3), +-(2k + 5), 1-limb and long operands. Cases
// outside the S kernel (tan near a pole: its need past the tier) go through the exec entry, counted, against the same
// reference (or tan's registered pole limit). extremes(): exponents to +-2^54 through the exec entries (sin, cos, tan
// past x.e 512: the registered argument limit; tiny x: x itself, cos 1, acos pi / 2; atan of huge x: +-pi / 2; atan2 at
// exponent gaps of 2^20 and 2^54: +-pi / 2, +-pi or y / x), decided on exact integers rescaled; the exec entries (api/fp.hpp:
// the S tier, the plan's one call above it, the domains); the stack within the entries' declared bound, no allocation.
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/trig_checks.hpp"
#include "support/trig_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace trigref;
gate::rng R(0x9e3779b9);
sbn4::region reg;
bool slow = false;

constexpr size_t out_cap = 4096;
gate::guarded<limb> out1(out_cap), out2(out_cap);
constexpr limb canary = 0x5ca1ab1e0ddba11ull;
limb *place(gate::guarded<limb> &g, int64_t need) {
    limb *z = g.data() + out_cap - size_t(need);
    for (int i = 1; i <= 4; ++i) z[-i] = canary;
    return z;
}
bool below_intact(const limb *z) { return z[-1] == canary && z[-2] == canary && z[-3] == canary && z[-4] == canary; }

enum fn { SIN, COS, TAN, ATAN, ASIN, ACOS, ATAN2 };
const char *names[] = {"sin", "cos", "tan", "atan", "asin", "acos", "atan2"};
uint64_t cases[7];

int64_t need_of(fn f, const fx &x, const fx &y, int64_t leps) {
    switch (f) {
    case SIN: return sbn4::fp::sin_need(x, leps);
    case COS: return sbn4::fp::cos_need(x, leps);
    case TAN: return sbn4::core::fp::tan_need(x, leps);
    case ATAN: return sbn4::fp::atan_need(x, leps);
    case ASIN: return sbn4::fp::asin_need(x, leps);
    case ACOS: return sbn4::fp::acos_need(x, leps);
    default: return sbn4::fp::atan2_need(y, x, leps);
    }
}
fxr call(fn f, limb *z, const fx &x, const fx &y, int64_t leps) {
    switch (f) {
    case SIN: return sbn4::core::fp::sin(z, x, leps);
    case COS: return sbn4::core::fp::cos(z, x, leps);
    case TAN: return sbn4::core::fp::tan(z, x, leps);
    case ATAN: return sbn4::core::fp::atan(z, x, leps);
    case ASIN: return sbn4::core::fp::asin(z, x, leps);
    case ACOS: return sbn4::core::fp::acos(z, x, leps);
    default: return sbn4::core::fp::atan2(z, y, x, leps);
    }
}
int64_t top_of(fn f, const fx &x, const fx &y) {
    switch (f) {
    case SIN: return sbn4::fp::sin_top(x);
    case COS: return 0;
    case TAN: return sbn4_fp_tan_top(&x, nullptr);
    case ATAN: return sbn4::fp::atan_top(x);
    case ASIN: return sbn4::fp::asin_top(x);
    case ACOS: return 1;
    default: return sbn4::fp::atan2_top(y, x);
    }
}
sbn4::status api(fn f, fxr &r, limb *z, const fx &x, const fx &y, int64_t leps) {
    switch (f) {
    case SIN: return sbn4::fp::sin(reg.exec(), r, z, x, leps);
    case COS: return sbn4::fp::cos(reg.exec(), r, z, x, leps);
    case TAN: return sbn4::fp::tan(reg.exec(), r, z, x, leps);
    case ATAN: return sbn4::fp::atan(reg.exec(), r, z, x, leps);
    case ASIN: return sbn4::fp::asin(reg.exec(), r, z, x, leps);
    case ACOS: return sbn4::fp::acos(reg.exec(), r, z, x, leps);
    default: return sbn4::fp::atan2(reg.exec(), r, z, y, x, leps);
    }
}
uint64_t routed_cases = 0, pole_limits = 0;
// A case outside the S kernel (its need past the tier, tan near a pole) through the exec entry: the plan's value against
// the same reference, or tan's registered pole limit (the pole's distance past the plan's need)
void routed(fn f, const fx &x, const fx &y, int64_t leps, const char *what) {
    const int64_t need = need_of(f, x, y, leps);
    std::vector<limb> z(size_t(std::max<int64_t>(need, 1)) + 8);
    fxr r{7, 7};
    const sbn4::status st = api(f, r, z.data(), x, y, leps);
    ++routed_cases;
    if (f == TAN && st.c == sbn4::code::unsupported) {
        int64_t lz = 0;
        (void)sbn4::core::fp::tan_need(x, leps, &lz);
        CHECK_MSG(st.about == sbn4::subject::size_limit && st.value == sbn4::spec::limit_fp_tan_pole.id && lz > need &&
                      r.e == 7,
                  "tan %s (routed): unsupported, value %u, lz %lld, need %lld", what, unsigned(st.value), (long long)lz, (long long)need);
        ++pole_limits;
        return;
    }
    CHECK_MSG(st.ok(), "%s %s (routed, need %lld): code %d", names[f], what, (long long)need, int(st.c));
    if (!st.ok()) return;
    CHECK_MSG(trigchk::value_ok(trigchk::fn(f), x, y, fx{z.data(), r.e, r.ns}, leps), "%s %s (routed): |error| >= 2^%lld", names[f],
              what, (long long)leps);
}
// One call checked
void one(fn f, const fx &x, const fx &y, int64_t leps, const char *what) {
    const int64_t need = need_of(f, x, y, leps), L2 = (leps - 2) >> 6;
    namespace cf = sbn4::core::fp;
    const bool s = f == SIN ? cf::sin_s_tier(x, leps) : f == COS ? cf::cos_s_tier(x, leps) : f == TAN ? cf::tan_s_tier(x, leps)
                 : f == ATAN ? cf::atan_s_tier(x, leps) : f == ASIN ? cf::asin_s_tier(x, leps) : f == ACOS ? cf::acos_s_tier(x, leps)
                                                                                                  : cf::atan2_s_tier(y, x, leps);
    if (!s) {   // outside the S kernel (its need, or its working limbs past trig_max_width off the tiny paths): the exec
        routed(f, x, y, leps, what);   // entry, counted
        return;
    }
    limb *z = place(out1, need > 0 ? need : 1), *z2 = place(out2, need > 0 ? need : 1);
    const big keepx(x.d, x.d + sbn4::fp::len(x.ns)), keepy(y.d, y.d + sbn4::fp::len(y.ns));
    const fxr r = call(f, z, x, y, leps), r2 = call(f, z2, x, y, leps);
    const int64_t nz = sbn4::fp::len(r.ns);
    ++cases[f];
    const char *nm = names[f];
    CHECK_MSG(nz >= 0 && nz <= std::max<int64_t>(need, 0) && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", nm,
              what, (long long)nz, (long long)need);
    if (nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2, "%s %s: not normalized on grid L2", nm, what);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(nz) * 8) == 0, "%s %s: not deterministic", nm, what);
    CHECK(std::equal(keepx.begin(), keepx.end(), x.d) && std::equal(keepy.begin(), keepy.end(), y.d));
    const fx zf{z, r.e, r.ns};
    const bool ok = trigchk::value_ok(trigchk::fn(f), x, y, zf, leps);
    CHECK_MSG(ok, "%s %s: |error| >= 2^%lld (k %lld, x.e %lld, n %lld, neg %d)", nm, what, (long long)leps, (long long)need,
              (long long)x.e, (long long)sbn4::fp::len(x.ns), int(bool(x.ns & sbn4::fp::sign_bit)));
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
int64_t leps_for(fn f, const fx &x, const fx &y, int64_t k) { return 64 * (top_of(f, x, y) - k) + 2 + int64_t(R.below(64)); }

// sin, cos and tan of one x (one reference evaluation through trig_ref.hpp's cache)
void trio(const fx &x, int64_t k, const char *what) {
    for (fn f : {SIN, COS, TAN}) one(f, x, x, leps_for(f, x, x, k), what);
}
// 1 - delta, delta in [B^-(d + 1), B^-d) on d + 4 fraction limbs
operand near_one(int64_t d, bool neg) {
    const int64_t n = d + 4;
    big D(size_t(n - d), 0);
    for (auto &w : D) w = R();
    D.back() = R() | 1;
    operand o;
    o.d = subb(shl(big{1}, 64 * n), D);
    trim(o.d);
    o.v = {o.d.data(), int64_t(o.d.size()) - n, uint64_t(o.d.size()) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}

void cases_k(int64_t k, unsigned reps) {
    const size_t uk = size_t(k);
    static const limb one_l = 1;
    const fx unit{&one_l, 1, 1};
    for (unsigned i = 0; i < reps; ++i) {
        const bool ng = i & 1;
        {
            operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
            trio(a.v, k, "[1/2, 1)");
            operand b = make(uk + 2, 1, 1 + R.below(1000), ng);
            trio(b.v, k, "[1, 1000)");
            operand c = make(uk / 2 + 1, 1 + int64_t(R.below(30)), R(), ng);
            trio(c.v, k, "to B^30");
            operand d = make(uk + 1, -int64_t(R.below(3)), R(), ng);
            trio(d.v, k, "small");
            operand m = make(uk + 1, -3 - int64_t(R.below(uk / 4 + 1)), R(), ng);   // between small and the tiny path
            trio(m.v, k, "B^-3 .. B^-(k/4 + 3)");
            operand e = make(uk + 1, -int64_t(uk) / 4 - 1, R(), ng);
            trio(e.v, k, "moderately small");
            operand t = make(2, -int64_t(uk) / 2 - 2, R(), ng);
            trio(t.v, k, "tiny");
            operand tl = make(2 * uk + 3, -int64_t(uk) / 2 - 2, R(), ng);
            trio(tl.v, k, "tiny, 2k + 3 limbs");
            operand s1 = make(1, int64_t(R.below(2)), R() | 1, ng);   // the shortest: one limb, below 1 or an integer
            trio(s1.v, k, "1 limb");
            operand l = make(2 * uk + 3, int64_t(R.below(2)), R() | 1, ng);   // the longest: 2k + 3 limbs
            trio(l.v, k, "2k + 3 limbs");
        }
        if (i == 0) {   // near a multiple of pi / 2: x = floor(q pi / 2 B^n) B^-n +- a unit (the folds; tan's poles)
            const int64_t n = int64_t(uk) + 3, q = 1 + int64_t(R.below(7));
            int64_t pe;
            big P = shr(mulb(pi_ref(64 * n + 64, pe), big{limb(q)}), 65);   // q pi / 2 B^n
            P = addb(P, big{limb(R.below(3))});
            const fx x{P.data(), int64_t(P.size()) - n, uint64_t(P.size()) | (ng ? sbn4::fp::sign_bit : 0)};
            trio(x, k, "near q pi / 2");
            operand h = make(4, 400 + int64_t(R.below(112)), R(), ng);   // x.e to 512 (the reduction's whole pi table)
            trio(h.v, k, "x.e to 512");
        }
        for (fn f : {ATAN, ASIN, ACOS}) {
            operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
            one(f, a.v, a.v, leps_for(f, a.v, a.v, k), "[1/2, 1)");
            operand d = make(uk + 1, -int64_t(R.below(3)), R(), ng);
            one(f, d.v, d.v, leps_for(f, d.v, d.v, k), "small");
            operand m = make(uk + 1, -3 - int64_t(R.below(uk / 4 + 1)), R(), ng);
            one(f, m.v, m.v, leps_for(f, m.v, m.v, k), "B^-3 .. B^-(k/4 + 3)");
            operand e = make(uk + 1, -int64_t(uk) / 4 - 1, R(), ng);
            one(f, e.v, e.v, leps_for(f, e.v, e.v, k), "moderately small");
            operand t = make(2, -int64_t(uk) / 2 - 2, R(), ng);
            one(f, t.v, t.v, leps_for(f, t.v, t.v, k), "tiny");
            operand tl = make(2 * uk + 3, -int64_t(uk) / 2 - 2, R(), ng);
            one(f, tl.v, tl.v, leps_for(f, tl.v, tl.v, k), "tiny, 2k + 3 limbs");
            operand s1 = make(1, 0, R() | 1, ng);
            one(f, s1.v, s1.v, leps_for(f, s1.v, s1.v, k), "1 limb");
            operand l = make(2 * uk + 3, 0, R() | limb(1) << 63, ng);
            one(f, l.v, l.v, leps_for(f, l.v, l.v, k), "2k + 3 limbs");
            if (f == ATAN && i == 0 && k <= 32) {   // the table levels' digits at their boundaries: x = d 2^-8 + e 2^-16 exactly (the
                // rest after level 1 or 2 zero) and one unit of B^-(k + 1) either side (the exact checks' corrections)
                for (const limb d : {limb(1), limb(64), limb(128), limb(255)})
                    for (const int sg : {-1, 0, 1}) {
                        big xd(uk + 1, 0);
                        xd[uk] = d << 56 | (d & 1 ? limb(R.below(256)) << 48 : 0);
                        if (sg > 0) xd[0] += 1;
                        if (sg < 0) xd = subb(xd, big{1});
                        trim(xd);
                        const fx xb{xd.data(), 0, uint64_t(xd.size()) | (ng ? sbn4::fp::sign_bit : 0)};
                        one(f, xb, xb, leps_for(f, xb, xb, k), "digit boundary");
                    }
            }
            if (f == ATAN) {
                operand b = make(uk + 2, 1 + int64_t(R.below(3)), R(), ng);
                one(f, b.v, b.v, leps_for(f, b.v, b.v, k), "large");
                operand h = make(uk + 1, 2 * int64_t(uk) + 5 + int64_t(R.below(3)), R(), ng);   // 1 / x below the result's grid
                one(f, h.v, h.v, leps_for(f, h.v, h.v, k), "huge");
                const fx o = {unit.d, 1, 1 | (ng ? sbn4::fp::sign_bit : 0)};
                one(f, o, o, leps_for(f, o, o, k), "+-1");
            } else {
                operand n1 = make(uk + 3, 0, ~limb(0), ng);   // |x| within B^-2 of 1
                n1.d[uk + 1] = ~limb(0);
                one(f, n1.v, n1.v, leps_for(f, n1.v, n1.v, k), "near 1");
                if (i == 0)
                    for (int64_t d : {int64_t(1), k / 2 + 1, k, 2 * k + 2}) {   // 1 - delta deeper (d >= k: past the window)
                        operand o1 = near_one(d, (d & 1) != ng);
                        one(f, o1.v, o1.v, leps_for(f, o1.v, o1.v, k), "1 - delta");
                    }
                const fx o = {unit.d, 1, 1 | (ng ? sbn4::fp::sign_bit : 0)};
                one(f, o, o, leps_for(f, o, o, k), "+-1");
            }
        }
        for (int q = 0; q < 4; ++q) {
            operand yy = make(uk + 1, int64_t(R.below(3)) - 1, R(), q & 1), xx = make(uk + 1, int64_t(R.below(3)) - 1, R(), q & 2);
            one(ATAN2, xx.v, yy.v, leps_for(ATAN2, xx.v, yy.v, k), "quadrants");
        }
        {
            operand yy = make(uk, 0, R(), ng);
            const fx zx{nullptr, 0, 0};
            one(ATAN2, zx, yy.v, leps_for(ATAN2, zx, yy.v, k), "x = 0");
            operand xx = make(uk, 0, R(), true);
            const fx zy{nullptr, 0, 0};
            one(ATAN2, xx.v, zy, leps_for(ATAN2, xx.v, zy, k), "y = 0, x < 0");
            operand ys = make(uk, -3, R(), ng), xb = make(uk, 1, R(), false);
            one(ATAN2, xb.v, ys.v, leps_for(ATAN2, xb.v, ys.v, k), "y / x small");
            // exponent gaps: y.e - x.e = +-(3 .. k/4 + 3), +-(k + 3), +-(2k + 5), x of either sign (near +-pi / 2, 0 or +-pi)
            for (int64_t g : {3 + int64_t(R.below(uk / 4 + 1)), int64_t(uk) + 3, 2 * int64_t(uk) + 5}) {
                const bool xn = R.below(2);
                operand y1 = make(uk + 1, g, R(), ng), x1 = make(uk + 1, 0, R(), xn);
                one(ATAN2, x1.v, y1.v, leps_for(ATAN2, x1.v, y1.v, k), "y.e - x.e above 2k");
                operand y2 = make(uk + 1, -g, R(), ng), x2 = make(uk + 1, 0, R(), xn);
                one(ATAN2, x2.v, y2.v, leps_for(ATAN2, x2.v, y2.v, k), "x.e - y.e above 2k");
            }
            operand y1 = make(1, 0, R() | 1, ng), x1 = make(1, int64_t(R.below(3)) - 1, R() | 1, !ng);   // 1-limb operands
            one(ATAN2, x1.v, y1.v, leps_for(ATAN2, x1.v, y1.v, k), "1 limb");
            operand yl = make(2 * uk + 3, 0, R() | 1, ng), xl = make(2 * uk + 4, 0, R() | 1, R.below(2));
            one(ATAN2, xl.v, yl.v, leps_for(ATAN2, xl.v, yl.v, k), "2k + 3 limbs");
        }
    }
}

// ---- exponents to +-2^54 (contract 04: the boundary exponents), through the exec entries ----
uint64_t extreme_cases = 0;
// |z - v| < 2^leps with one unit of the common grid to spare (f(x) - v far below it: x's cubic terms, cos's x^2 / 2)
bool close_to(const fx &z, const fx &v, int64_t leps) {
    const int64_t gz = sbn4::fp::len(z.ns) ? z.e - sbn4::fp::len(z.ns) : INT64_MAX, gv = v.e - sbn4::fp::len(v.ns);
    const int64_t F = -64 * std::min(gz, gv);
    const sv d = ssub(sbn4::fp::len(z.ns) ? trigchk::at_bits(z, F) : sv{}, trigchk::at_bits(v, F));
    return leps + F >= 0 && trigchk::below_pow2(addb(d.m, big{1}), leps + F);
}
// |z - c pi / 2| < 2^leps (the correction, e.g. atan(1 / x) of a huge x, far below a unit of z's grid)
bool close_to_pi(const fx &z, int64_t c, int64_t leps) {
    const int64_t n = sbn4::fp::len(z.ns);
    if (!n) return false;
    const int64_t F = -64 * (z.e - n) + 64;
    int64_t pe;
    const big P = pi_ref(F, pe);
    const sv want{shr(mulb(P, big{limb(c < 0 ? -c : c)}), 1), c < 0};
    const sv d = ssub(trigchk::at_bits(z, F), want);
    return leps + F >= 0 && trigchk::below_pow2(addb(d.m, big{limb(pe + 2)}), leps + F);
}
// atan2(y, x) for x > 0 and |y / x| far below 1: |z x - y| < 2^leps |x| (1 - 2^-8) on x's and z's grids (y exact there)
bool ratio_ok(const fx &z, const fx &y, const fx &x, int64_t leps) {
    const int64_t nz = sbn4::fp::len(z.ns), nx = sbn4::fp::len(x.ns), ny = sbn4::fp::len(y.ns);
    const int64_t Fz = -64 * (nz ? z.e - nz : (leps - 2) >> 6), Fx = -64 * (x.e - nx);   // (z = 0: |y / x| below 2^leps)
    if (64 * (y.e - ny) < -(Fz + Fx)) return false;
    const sv Z = nz ? trigchk::at_bits(z, Fz) : sv{}, X = trigchk::at_bits(x, Fx), Y = trigchk::at_bits(y, Fz + Fx);
    const sv d = ssub(smul(Z, X), Y);
    const bool ok = leps + Fz >= 0 && cmpb(shl(d.m, 8), shl(mulb(X.m, big{255}), leps + Fz)) < 0;
    if (!ok && std::getenv("TRIG_DEBUG"))
        std::printf("  ratio: |zx - y| %lld bits, x %lld bits, leps + Fz %lld; z.e %lld n %lld z0 %016llx; y.e %lld n %lld; x.e %lld n %lld\n",
                    (long long)bitlen(d.m), (long long)bitlen(X.m), (long long)(leps + Fz), (long long)z.e, (long long)nz,
                    (unsigned long long)z.d[0], (long long)y.e, (long long)ny, (long long)x.e, (long long)nx);
    return ok;
}
void extremes() {
    static const limb one_l = 1;
    const fx one_v{&one_l, 1, 1};
    for (int64_t k : {int64_t(1), int64_t(40), int64_t(504), int64_t(600)}) {
        const size_t uk = size_t(k);
        for (const int64_t E : {int64_t(1) << 20, int64_t(1) << 54}) {
            const bool ng = R.below(2);
            std::vector<limb> z(uk + 16);
            // sin, cos, tan past x.e 512: the registered argument limit, z untouched
            for (const int64_t e : {int64_t(513), E}) {
                operand h = make(uk + 1, e, R(), ng);
                for (fn f : {SIN, COS, TAN}) {
                    fxr r{7, 7};
                    const sbn4::status st = api(f, r, z.data(), h.v, h.v, -64 * k);
                    CHECK_MSG(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit &&
                                  st.value == sbn4::spec::limit_fp_trig_argument.id && r.e == 7,
                              "%s at x.e %lld: code %d about %d value %u", names[f], (long long)e, int(st.c), int(st.about), unsigned(st.value));
                    ++extreme_cases;
                }
            }
            // tiny x (x.e = -E): sin, tan, atan, asin x itself; cos 1; acos pi / 2
            operand t = make(uk + 1, -E, R(), ng);
            for (fn f : {SIN, TAN, ATAN, ASIN, COS, ACOS}) {
                const int64_t leps = leps_for(f, t.v, t.v, k);
                fxr r{};
                const sbn4::status st = api(f, r, z.data(), t.v, t.v, leps);
                const fx zf{z.data(), r.e, r.ns};
                const bool ok = st.ok() && (f == COS ? close_to(zf, one_v, leps) : f == ACOS ? close_to_pi(zf, 1, leps) : close_to(zf, t.v, leps));
                CHECK_MSG(ok, "%s of tiny x (x.e -%lld, k %lld): code %d, z.e %lld n %lld", names[f], (long long)E, (long long)k,
                          int(st.c), (long long)r.e, (long long)sbn4::fp::len(r.ns));
                ++extreme_cases;
            }
            // atan of a huge x: +-pi / 2; asin, acos: the domain
            operand h = make(uk + 1, E, R(), ng);
            {
                const int64_t leps = leps_for(ATAN, h.v, h.v, k);
                fxr r{};
                const sbn4::status st = api(ATAN, r, z.data(), h.v, h.v, leps);
                CHECK_MSG(st.ok() && close_to_pi(fx{z.data(), r.e, r.ns}, ng ? -1 : 1, leps), "atan of huge x (x.e %lld, k %lld)",
                          (long long)E, (long long)k);
                for (fn f : {ASIN, ACOS}) {
                    fxr r2{7, 7};
                    CHECK(api(f, r2, z.data(), h.v, h.v, -64 * k).about == sbn4::subject::domain && r2.e == 7);
                }
                extreme_cases += 3;
            }
            // atan2 across an exponent gap of E: y far below x (x > 0: y / x; x < 0: +-pi), y far above x (+-pi / 2), x far below
            const bool yn = R.below(2);
            operand yb = make(uk, 0, R(), yn), ys = make(uk, -E, R(), yn), xp = make(uk + 1, 0, R(), false), xm = make(uk + 1, 0, R(), true);
            operand xh = make(uk + 1, E, R(), false), xhn = make(uk + 1, E, R(), true), yh = make(uk, E, R(), yn), xs = make(uk + 1, -E, R(), R.below(2));
            struct g {
                const fx *y, *x;
                int kind;   // 0: y / x, 1: pi / 2 sign y, 2: pi sign y
            };
            for (const g c : {g{&ys.v, &xp.v, 0}, g{&yb.v, &xh.v, 0}, g{&ys.v, &xm.v, 2}, g{&yb.v, &xhn.v, 2}, g{&yh.v, &xp.v, 1},
                              g{&yh.v, &xm.v, 1}, g{&yb.v, &xs.v, 1}}) {
                const int64_t leps = leps_for(ATAN2, *c.x, *c.y, k);
                fxr r{};
                const sbn4::status st = api(ATAN2, r, z.data(), *c.x, *c.y, leps);
                const fx zf{z.data(), r.e, r.ns};
                const int64_t sg = yn ? -1 : 1;
                const bool ok = st.ok() && (c.kind == 0 ? ratio_ok(zf, *c.y, *c.x, leps) : close_to_pi(zf, c.kind * sg, leps));
                CHECK_MSG(ok, "atan2 at a gap of %lld (kind %d, k %lld): code %d", (long long)E, c.kind, (long long)k, int(st.c));
                ++extreme_cases;
            }
        }
    }
}

// The exec entries (api/fp.hpp, plan/ftrig.hpp): the S kernel's bits, size_limit above it, the domains
void api_calls() {
    big d(600);
    for (auto &w : d) w = R();
    d.back() = 3;
    const fx x{d.data() + 595, 1, 5};   // x in [3, 4)
    limb *z = out1.data(), *z2 = out2.data();
    for (int64_t k : {int64_t(1), int64_t(504), int64_t(505)}) {
        const int64_t leps = 64 * (0 - k) + 2;
        fxr r{7, 7}, r2{};
        const sbn4::status st = sbn4::fp::sin(reg.exec(), r, z, x, leps);
        if (k <= 504) {
            r2 = sbn4::core::fp::sin(z2, x, leps);
            CHECK(st.ok() && r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(sbn4::fp::len(r.ns)) * 8) == 0);
        } else {   // (the plan above the S tier: plan/ftrig.cpp, its own gate fp_trig_large_gate; here one call)
            CHECK(st.ok() && trigchk::value_ok(trigchk::SIN, x, x, fx{z, r.e, r.ns}, leps));
        }
    }
    {   // x.e above 512: size_limit
        const fx xb{d.data() + 595, 600, 5};
        fxr r{7, 7};
        CHECK(sbn4::fp::cos(reg.exec(), r, z, xb, -64).about == sbn4::subject::size_limit && r.e == 7);
    }
    {   // the domains: asin(3), acos(-3), atan2(0, 0)
        const fx xn{d.data() + 595, 1, 5 | sbn4::fp::sign_bit};
        fxr r{7, 7};
        CHECK(sbn4::fp::asin(reg.exec(), r, z, x, -64).about == sbn4::subject::domain && r.e == 7);
        CHECK(sbn4::fp::acos(reg.exec(), r, z, xn, -64).about == sbn4::subject::domain && r.e == 7);
        const fx zero{nullptr, 0, 0};
        CHECK(sbn4::fp::atan2(reg.exec(), r, z, zero, zero, -64).about == sbn4::subject::domain && r.e == 7);
    }
}

void stack_and_allocation() {
    big d(8200);
    for (auto &w : d) w = R();
    // (the last two: an 8192-limb x, below 1 and tiny: the frame is k's whatever the operands' length)
    for (fn f : {SIN, COS, TAN, ATAN, ASIN, ACOS, ATAN2})
        for (int64_t k : {int64_t(1), int64_t(4), int64_t(12), int64_t(13), int64_t(64), int64_t(256), int64_t(504), int64_t(-64), int64_t(-65)}) {
            const bool lng = k < 0;
            const int64_t n = lng ? 8192 : k + 1;
            d[size_t(n - 1)] = R() | limb(1) << 63;
            const fx x{d.data(), k == -65 ? -40 : 0, uint64_t(n)}, y{d.data() + 1, 0, uint64_t(lng ? 8191 : k)};
            if (lng) k = 64;
            const int64_t leps = leps_for(f, x, y, k);
            limb *z = out1.data();
            allocation_watch_start();
            call(f, z, x, y, leps);
            CHECK(allocation_watch_stop() == 0);
            if (gate::asan || gate::tsan) continue;
            const size_t bound = sbn4::spec::fp_sin.stack_const + sbn4::core::fp::trig_stack_bytes(k);
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t p = gate::on_guarded_stack(bound, [&] { call(f, z, x, y, leps); });
            CHECK_MSG(p - base <= bound, "%s k %lld: stack %zu > %zu", names[f], (long long)k, p - base, bound);
            if (f == SIN && (k == 12 || k == 64 || k == 504))
                std::printf("fp_trig_gate: sin k %lld stack %zu B (bound %zu)\n", (long long)k, p - base, bound);
        }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    slow = gate::asan || gate::tsan || SBN4_CHECKED;
    // the 1/16-octave grid: every k to 16, then round(16 2^(i/16)) to 504 (28 .. 33, atan's levels, on it)
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 16; ++k) ks.push_back(k);
    for (int i = 1;; ++i) {
        const int64_t k = std::llround(16 * std::exp2(i / 16.0));
        if (k >= sbn4::core::fp::trig_max_limbs) break;
        if (k > ks.back()) ks.push_back(k);
    }
    ks.push_back(sbn4::core::fp::trig_max_limbs);
    unsigned points = 0;
    for (size_t j = 0; j < ks.size(); ++j) {
        const int64_t k = ks[j];
        if (slow && k > 64 && j % 6 && k != sbn4::core::fp::trig_max_limbs) continue;   // (sanitizers, checked: every 6th point)
        const double tk = gate::seconds();
        cases_k(k, k <= 16 ? 4 : k <= 64 ? 2 : 1);
        ++points;
        if (std::getenv("TRIG_PROGRESS")) std::printf("  k %lld: %.2f s\n", (long long)k, gate::seconds() - tk);
    }
    extremes();
    api_calls();
    stack_and_allocation();
    std::printf("fp_trig_gate: %u grid points; sin %llu, cos %llu, tan %llu, atan %llu, asin %llu, acos %llu, atan2 %llu cases; "
                "%llu through the exec entry (%llu tan pole limits), %llu at exponents to 2^54; %.2f s\n",
                points, (unsigned long long)cases[SIN], (unsigned long long)cases[COS], (unsigned long long)cases[TAN],
                (unsigned long long)cases[ATAN], (unsigned long long)cases[ASIN], (unsigned long long)cases[ACOS],
                (unsigned long long)cases[ATAN2], (unsigned long long)routed_cases, (unsigned long long)pole_limits,
                (unsigned long long)extreme_cases, gate::seconds() - t0);
    CHECK(points >= (slow ? 25u : 80u) && extreme_cases > 100);
    return gate::finish("fp_trig_gate");
}
