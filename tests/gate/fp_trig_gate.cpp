// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sin, cos, tan, atan, asin, acos, atan2 (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_sin ..
// fp_atan2, docs/proofs/fp-trig.md): against tests/support/trig_ref.hpp (the gate's own pi, sin and cos: no tables),
// |z - f(x)| < 2^leps decided on integers with the reference's error counted:
//   - sin, cos: z against the reference directly; tan: z cos x - sin x against 2^leps |cos x| (the reference at a
//     precision raised by cos x's leading zeros);
//   - atan2(y, x) (atan: (x, 1); asin: (x, c); acos: (c, x), c = sqrt(1 - x^2) as an integer root): |x sin z - y cos z|
//     = r |sin(z - theta)| below 2^leps r (1 - 2^-8) with r >= max(|x|, |y|), and x cos z + y sin z > 0 (the branch);
// z normalized within its need on grid L2, no write past need or below z, the input unchanged, the same bits twice.
// Every k to 16, then 20 .. 504; x of exponents to 30 limbs (and 512 for sin / cos / tan), near multiples of pi / 2 (tan's
// poles), tiny and moderately small x, |x| near 1 for asin / acos, all quadrants and zero operands for atan2; the exec
// entries (api/fp.hpp: the S tier, size_limit above it, the domains); the stack within the entries' declared bound, no
// allocation.
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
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
// a value at F fraction bits from an fx (exact when F covers its grid)
sv at_bits(const fx &v, int64_t F) {
    big X;
    int64_t sx;
    bool neg;
    fx_parts(v, X, sx, neg);
    sv r{sx + F >= 0 ? shl(X, sx + F) : shr(X, -(sx + F)), neg};
    if (r.m.empty()) r.neg = false;
    return r;
}
// |d| < 2^b (units of the scale)
bool below_pow2(const big &d, int64_t b) { return b >= 0 && (b >= bitlen(d) + 1 || cmpb(d, pow2(b)) < 0); }

// the inverse functions' check: (Yc, Xc) the point at some bits (atan2's y, x; atan: (x, 1); asin: (x, c); acos: (c, x)),
// errp their error in units, z the angle
bool inverse_ok(const sv &Yc, const sv &Xc, int64_t errp, const fx &zf, int64_t leps) {
    if (!sbn4::fp::len(zf.ns)) {   // z = 0: y must be within 2^leps r and x > 0
        const big rr = cmpb(Xc.m, Yc.m) >= 0 ? Xc.m : Yc.m;
        return (Xc.neg ? false : true) && (leps >= 0 || cmpb(shl(Yc.m, -leps + 1), rr) < 0);
    }
    const int64_t F = std::max<int64_t>(64, -leps + 40);   // the reference at 2^-F, far below 2^leps
    int64_t e;
    const sv S = sin_cos_x(zf, F, true, e), C = sin_cos_x(zf, F, false, e);
    // D = X S - Y C, E = X C + Y S at bits Fp + F (errors: |X|, |Y| <= 2^(Fp + 2) times e, plus errp times 1)
    const sv D = ssub(smul(Xc, S), smul(Yc, C)), E = sadd(smul(Xc, C), smul(Yc, S));
    const big rr = cmpb(Xc.m, Yc.m) >= 0 ? Xc.m : Yc.m;   // r >= max(|X|, |Y|)
    const big errD = addb(mulb(addb(Xc.m, Yc.m), big{limb(e)}), shl(big{limb(errp + 1)}, F + 1));
    if (E.neg || cmpb(E.m, errD) <= 0) return false;   // cos(z - theta) > 0
    if (leps >= -8) return true;                         // (|sin(z - theta)| <= 1: any z within pi / 2 of theta)
    // |D| + errD < 2^leps r (1 - 2^-8): (|D| + errD) 2^8 < (2^8 - 1) r 2^(F + leps)
    const big lhs = shl(addb(D.m, errD), 8), rhs = mulb(rr, big{255});
    const bool ok = F + leps >= 0 && cmpb(lhs, shl(rhs, F + leps)) < 0;
    if (!ok && std::getenv("TRIG_DEBUG"))
        std::printf("  inverse: |D| %lld bits, errD %lld bits, r %lld bits, F %lld, leps %lld, E %lld bits, e %lld, errp %lld\n",
                    (long long)bitlen(D.m), (long long)bitlen(errD), (long long)bitlen(rr), (long long)F, (long long)leps,
                    (long long)bitlen(E.m), (long long)e, (long long)errp);
    return ok;
}

// One call checked
void one(fn f, const fx &x, const fx &y, int64_t leps, const char *what) {
    const int64_t need = need_of(f, x, y, leps), L2 = (leps - 2) >> 6;
    if (need > sbn4::core::fp::trig_max_limbs) return;
    if (f == TAN && !sbn4::core::fp::tan_s_tier(x, leps)) return;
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
    bool ok;
    if (f == SIN || f == COS) {
        const int64_t F = -64 * L2 + 80;
        int64_t e;
        const sv ref = sin_cos_x(x, F, f == SIN, e);
        const sv d = ssub(at_bits(zf, F), ref);
        ok = below_pow2(addb(d.m, big{limb(e)}), leps + F);
    } else if (f == TAN) {
        // z cos x - sin x vs 2^leps |cos x|: at F bits, raised by cos x's leading zeros c
        // c >= cos x's leading zero bits: the reference at doubling bits until cos x has 64 significant ones
        int64_t F = std::max<int64_t>(80, -64 * L2 + 80), e, c = 0;   // (near a pole L2 > 0: 2^leps above 1)
        for (int64_t Fc = 128;; Fc *= 2) {
            const sv C0 = sin_cos_x(x, Fc, false, e);
            if (bitlen(C0.m) >= 64) {
                c = Fc - bitlen(C0.m) + 1;
                break;
            }
        }
        const int64_t Ft = F + 2 * c + 64;
        int64_t es, ec;
        const sv S = sin_cos_x(x, Ft, true, es), C = sin_cos_x(x, Ft, false, ec);
        const int64_t Fz = std::max<int64_t>(0, -64 * L2);   // z exact at Fz bits (its grid at or above 1 otherwise)
        const sv Z = at_bits(zf, Fz);
        const sv D = ssub(smul(Z, C), shl(S.m, Fz).empty() ? sv{} : sv{shl(S.m, Fz), S.neg});   // scale Fz + Ft
        const big err = addb(mulb(Z.m, big{limb(ec)}), shl(big{limb(es)}, Fz));
        // |D| + err < 2^leps |C| 2^Fz (1 - 2^-8), |C| >= C.m - ec
        const big Cl = cmpb(C.m, big{limb(ec)}) > 0 ? subb(C.m, big{limb(ec)}) : big{};
        ok = leps + Fz >= 0 && cmpb(shl(addb(D.m, err), 8), shl(mulb(Cl, big{255}), leps + Fz)) < 0;
    } else {
        // the point (Yc, Xc) at Fp bits
        const int64_t Fp = -64 * L2 + 80 + 64 * std::max<int64_t>(0, std::max(x.e, y.e));
        sv Yc, Xc;
        int64_t errp = 0;
        if (f == ATAN) {
            Yc = at_bits(x, Fp), Xc = sv{pow2(Fp), false};
        } else if (f == ATAN2) {
            Yc = sbn4::fp::len(y.ns) ? at_bits(y, Fp) : sv{}, Xc = sbn4::fp::len(x.ns) ? at_bits(x, Fp) : sv{};
        } else {   // c = sqrt(1 - x^2) at Fp bits: isqrt((2^2Fp - X^2)), X = |x| 2^Fp exactly (x's grid above 2^-Fp here)
            const sv Xv = at_bits(x, Fp);
            const big one2 = pow2(2 * Fp), x2 = mulb(Xv.m, Xv.m);
            const big cm = cmpb(one2, x2) > 0 ? isqrt(subb(one2, x2)) : big{};
            errp = 2;
            if (f == ASIN) Yc = Xv, Xc = sv{cm, false};
            else Yc = sv{cm, false}, Xc = Xv;
        }
        ok = inverse_ok(Yc, Xc, errp, zf, leps);
    }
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

void cases_k(int64_t k, unsigned reps) {
    const size_t uk = size_t(k);
    static const limb one_l = 1;
    const fx unit{&one_l, 1, 1};
    for (unsigned i = 0; i < reps; ++i) {
        const bool ng = i & 1;
        for (fn f : {SIN, COS, TAN}) {
            operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
            one(f, a.v, a.v, leps_for(f, a.v, a.v, k), "[1/2, 1)");
            operand b = make(uk + 2, 1, 1 + R.below(1000), ng);
            one(f, b.v, b.v, leps_for(f, b.v, b.v, k), "[1, 1000)");
            operand c = make(uk / 2 + 1, 1 + int64_t(R.below(30)), R(), ng);
            one(f, c.v, c.v, leps_for(f, c.v, c.v, k), "to B^30");
            operand d = make(uk + 1, -int64_t(R.below(3)), R(), ng);
            one(f, d.v, d.v, leps_for(f, d.v, d.v, k), "small");
            operand e = make(uk + 1, -int64_t(uk) / 4 - 1, R(), ng);
            one(f, e.v, e.v, leps_for(f, e.v, e.v, k), "moderately small");
            operand t = make(2, -int64_t(uk) / 2 - 2, R(), ng);
            one(f, t.v, t.v, leps_for(f, t.v, t.v, k), "tiny");
            if (i == 0) {   // near a multiple of pi / 2: x = floor(q pi / 2 B^n) B^-n +- a unit (the folds; tan's poles)
                const int64_t n = int64_t(uk) + 3, q = 1 + int64_t(R.below(7));
                int64_t pe;
                big P = shr(mulb(pi_ref(64 * n + 64, pe), big{limb(q)}), 65);   // q pi / 2 B^n
                P = addb(P, big{limb(R.below(3))});
                big pd = P;
                const fx x{pd.data(), int64_t(pd.size()) - n, uint64_t(pd.size()) | (ng ? sbn4::fp::sign_bit : 0)};
                one(f, x, x, leps_for(f, x, x, k), "near q pi / 2");
            }
        }
        if (i == 0 && k <= 64) {   // x.e to 512 (the reduction's whole pi table)
            for (fn f : {SIN, COS}) {
                operand h = make(4, 400 + int64_t(R.below(112)), R(), ng);
                one(f, h.v, h.v, leps_for(f, h.v, h.v, k), "x.e to 512");
            }
        }
        for (fn f : {ATAN, ASIN, ACOS}) {
            operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
            one(f, a.v, a.v, leps_for(f, a.v, a.v, k), "[1/2, 1)");
            operand d = make(uk + 1, -int64_t(R.below(3)), R(), ng);
            one(f, d.v, d.v, leps_for(f, d.v, d.v, k), "small");
            operand e = make(uk + 1, -int64_t(uk) / 4 - 1, R(), ng);
            one(f, e.v, e.v, leps_for(f, e.v, e.v, k), "moderately small");
            operand t = make(2, -int64_t(uk) / 2 - 2, R(), ng);
            one(f, t.v, t.v, leps_for(f, t.v, t.v, k), "tiny");
            if (f == ATAN && i == 0 && k <= 32) {   // the table levels' digits at their boundaries: x = d 2^-8 + e 2^-16 exactly (the
                // rest after level 1 or 2 zero) and one unit of B^-(k + 1) either side (the exact checks' corrections)
                for (const limb d : {limb(1), limb(64), limb(128), limb(255)})
                    for (const int s : {-1, 0, 1}) {
                        big xd(uk + 1, 0);
                        xd[uk] = d << 56 | (d & 1 ? limb(R.below(256)) << 48 : 0);
                        if (s > 0) xd[0] += 1;
                        if (s < 0) xd = subb(xd, big{1});
                        trim(xd);
                        const fx xb{xd.data(), 0, uint64_t(xd.size()) | (ng ? sbn4::fp::sign_bit : 0)};
                        one(f, xb, xb, leps_for(f, xb, xb, k), "digit boundary");
                    }
            }
            if (f == ATAN) {
                operand b = make(uk + 2, 1 + int64_t(R.below(3)), R(), ng);
                one(f, b.v, b.v, leps_for(f, b.v, b.v, k), "large");
                const fx o = {unit.d, 1, 1 | (ng ? sbn4::fp::sign_bit : 0)};
                one(f, o, o, leps_for(f, o, o, k), "+-1");
            } else {
                operand n1 = make(uk + 3, 0, ~limb(0), ng);   // |x| within B^-2 of 1
                n1.d[uk + 1] = ~limb(0);
                one(f, n1.v, n1.v, leps_for(f, n1.v, n1.v, k), "near 1");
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
        } else {
            CHECK(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit && r.e == 7 && r.ns == 7);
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
    big d(600);
    for (auto &w : d) w = R();
    for (fn f : {SIN, COS, TAN, ATAN, ASIN, ACOS, ATAN2})
        for (int64_t k : {int64_t(1), int64_t(4), int64_t(12), int64_t(13), int64_t(64), int64_t(256), int64_t(504)}) {
            d[size_t(k)] = R() | limb(1) << 63;
            const fx x{d.data(), 0, uint64_t(k) + 1}, y{d.data() + 1, 0, uint64_t(k)};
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
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 16; ++k) ks.push_back(k);
    for (int64_t k : {20, 24, 28, 31, 32, 33, 48, 64, 100, 150, 230, 330, 504}) ks.push_back(k);   // (28 .. 32: atan's levels)
    for (int64_t k : ks) {
        if (slow && k > 64 && k != 504) continue;
        const double tk = gate::seconds();
        cases_k(k, k <= 16 ? 6 : k <= 64 ? 2 : 1);
        if (std::getenv("TRIG_PROGRESS")) std::printf("  k %lld: %.2f s\n", (long long)k, gate::seconds() - tk);
    }
    api_calls();
    stack_and_allocation();
    std::printf("fp_trig_gate: sin %llu, cos %llu, tan %llu, atan %llu, asin %llu, acos %llu, atan2 %llu cases, %.2f s\n",
                (unsigned long long)cases[SIN], (unsigned long long)cases[COS], (unsigned long long)cases[TAN],
                (unsigned long long)cases[ATAN], (unsigned long long)cases[ASIN], (unsigned long long)cases[ACOS],
                (unsigned long long)cases[ATAN2], gate::seconds() - t0);
    return gate::finish("fp_trig_gate");
}
