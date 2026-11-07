// SPDX-License-Identifier: LGPL-3.0-or-later
// The hyperbolic gate's decisions (tests/gate/fp_hyp_gate.cpp; docs/proofs/fp-hyp.md 9): |z - f(x)| < 2^leps on
// integers against tests/support/exp_ref.hpp's exp (no tables, no fp kernels), its errors counted:
//   - sinh, cosh: 2 Z - (E+ -+ E-) at F bits within 2 2^(leps + F), E+- = e^(+-x) 2^F (ref_exp, each within its err);
//   - tanh: |Z S - T| + |Z| errS + errT < 2^(leps + F) (S - errS), T = E+ - E-, S = E+ + E-;
//   - asinh, acosh, atanh (f^-1 = sinh, cosh, tanh increasing): f^-1(z - d) < x < f^-1(z + d), d = 2^min(leps, 64 L2 +
//     8) (above the kernels' 4 units of grid L2), each side decided with the reference's error (acosh: the lower side
//     holds by itself where z - d <= 0).
#pragma once
#include "support/exp_ref.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace hypchk {

using namespace expref;
using sbn4::fp::fx;
using sbn4::fp::limb;
enum fn { SINH, COSH, TANH, ASINH, ACOSH, ATANH };

struct sv {   // (-1)^neg m
    big m;
    bool neg = false;
};
inline sv sadd(const sv &a, const sv &b) {
    if (a.neg == b.neg) return sv{addb(a.m, b.m), a.neg};
    if (cmpb(a.m, b.m) >= 0) return sv{subb(a.m, b.m), a.neg && cmpb(a.m, b.m) != 0};
    return sv{subb(b.m, a.m), b.neg};
}
inline sv sneg(sv a) {
    a.neg = !a.neg && !a.m.empty();
    return a;
}
inline sv smulb(const sv &a, const big &b) {
    sv r{mulb(a.m, b), a.neg};
    if (r.m.empty()) r.neg = false;
    return r;
}
// v exactly at F fraction bits (F >= v's own fraction bits), signed
inline sv at_bits(const fx &v, int64_t F) {
    const int64_t n = sbn4::fp::len(v.ns);
    if (!n) return {};
    big X(v.d, v.d + n);
    const int64_t sh = 64 * (v.e - n) + F;
    sv r{sh >= 0 ? shl(X, sh) : shr(X, -sh), bool(v.ns & sbn4::fp::sign_bit)};
    trim(r.m);
    if (r.m.empty()) r.neg = false;
    return r;
}
// fraction bits that hold v exactly
inline int64_t frac_bits(const fx &v) {
    const int64_t n = sbn4::fp::len(v.ns);
    return n ? std::max<int64_t>(0, 64 * (n - v.e)) : 0;
}
// e^v 2^F within err at a common F (>= nb, the exact bits of z and x), both signs of v: Ep = e^v, Em = e^-v
struct pair_ref {
    big Ep, Em, ep, em;
    int64_t F;
};
inline pair_ref exp_pair(const fx &v, int64_t nb) {
    pair_ref r;
    if (!sbn4::fp::len(v.ns)) {
        r.F = nb + 96;
        r.Ep = r.Em = pow2(r.F);
        return r;
    }
    const fx mv{v.d, v.e, v.ns ^ sbn4::fp::sign_bit};
    const int64_t he = std::max<int64_t>(10, int64_t(std::sqrt(double(nb))));   // (more halvings, fewer terms: log_checks.hpp's)
    refv a = ref_exp(v, nb, he), b = ref_exp(mv, nb, he);
    const int64_t F = std::max(a.F, b.F);   // (scale both to F)
    r.F = F;
    r.Ep = shl(a.E, F - a.F), r.ep = addb(shl(a.err, F - a.F), big{1});
    r.Em = shl(b.E, F - b.F), r.em = addb(shl(b.err, F - b.F), big{1});
    return r;
}
// |a| < 2^b
inline bool below(const big &a, int64_t b) { return b >= 0 && (a.empty() || bitlen(a) <= b); }

// the forward functions: z (on grid L2 = (leps - 2) >> 6) = f(x) within 2^leps
inline bool forward_ok(fn f, const fx &x, const fx &zf, int64_t leps) {
    const int64_t nb = std::max<int64_t>({-leps + 40, frac_bits(zf) + 8, frac_bits(x) + 8, 64});
    const pair_ref p = exp_pair(x, nb);
    const int64_t F = p.F;
    const sv Ep{p.Ep, false}, Em{p.Em, false};
    const sv Z = at_bits(zf, F);
    if (f == SINH || f == COSH) {   // |2 Z - (Ep -+ Em)| + ep + em < 2^(leps + F + 1)
        const sv V = f == SINH ? sadd(Ep, sneg(Em)) : sadd(Ep, Em);
        const sv D = sadd(sv{shl(Z.m, 1), Z.neg}, sneg(V));
        return below(addb(D.m, addb(p.ep, p.em)), leps + F + 1);
    }
    // tanh: |Z S - T| + |Z| errS + errT < 2^(leps + F) (S - errS), T = Ep - Em, S = Ep + Em (errS = errT = ep + em)
    const sv T = sadd(Ep, sneg(Em));
    const big S = addb(p.Ep, p.Em), eS = addb(p.ep, p.em);
    const sv ZS = smulb(Z, S);   // scale 2F
    const sv D = sadd(ZS, sneg(sv{shl(T.m, F), T.neg}));
    const big lhs = addb(D.m, addb(mulb(Z.m, eS), shl(eS, F)));
    const big Sl = cmpb(S, eS) > 0 ? subb(S, eS) : big{};
    return leps + F >= 0 && cmpb(lhs, shl(Sl, leps + F)) < 0;
}

// sinh / cosh / tanh of w against x: sign of (g(w) - x) where it is decided by the reference, 0 where not
inline int side(fn g, const fx &w, const fx &x, int64_t nb) {
    const pair_ref p = exp_pair(w, nb);
    const int64_t F = p.F;
    const sv X = at_bits(x, F + 1);   // x 2^(F + 1)
    const big e = addb(p.ep, p.em);
    if (g == SINH || g == COSH) {   // 2 g(w) 2^F = Ep -+ Em within e
        const sv V = g == SINH ? sadd(sv{p.Ep, false}, sv{p.Em, true}) : sadd(sv{p.Ep, false}, sv{p.Em, false});
        const sv D = sadd(V, sneg(X));   // 2^(F + 1) (g(w) - x), within e
        if (cmpb(D.m, e) <= 0) return 0;
        return D.neg ? -1 : 1;
    }
    // tanh(w) - x: the sign of (Ep - Em) - x (Ep + Em), at scale 2^(2F + 1): (Ep - Em) 2^(F + 1) - X (Ep + Em)
    const sv T = sadd(sv{p.Ep, false}, sv{p.Em, true});
    const big S = addb(p.Ep, p.Em);
    const sv D = sadd(sv{shl(T.m, F + 1), T.neg}, sneg(smulb(X, S)));
    const big err = addb(shl(e, F + 1), mulb(X.m, e));
    if (cmpb(D.m, err) <= 0) return 0;
    return D.neg ? -1 : 1;
}
// the inverse functions: g(z - d) < x < g(z + d), d = 2^leps (z - d, z + d exact on their grid)
inline bool inverse_ok(fn f, const fx &x, const fx &zf, int64_t leps) {
    const fn g = f == ASINH ? SINH : f == ACOSH ? COSH : TANH;
    const int64_t L2 = (leps - 2) >> 6;
    // d = 2^la, la = min(leps, 64 L2 + 8): the kernels' 4 units of grid L2 are 2^(64 L2 + 2) <= 2^leps (a large leps would
    // put g(z +- 2^leps) beyond any reference)
    const int64_t la = std::min<int64_t>(leps, 64 * L2 + 8);
    const int64_t gz = std::min<int64_t>(L2, la >= 0 ? la / 64 : -((-la + 63) / 64));   // a grid holding z and d
    // the reference within the margin g'(w) d: sinh' = cosh >= 1; cosh'(w) = sinh w >= w (z's bits below 1 more);
    // tanh'(w) >= 4 e^(-2|w|) (2.9 |z| bits more)
    const int64_t nz = sbn4::fp::len(zf.ns);
    const double za = nz ? std::ldexp(double(zf.d[nz - 1]) + 1.0, int(64 * (zf.e - 1))) : 0.0;
    // (acosh z = 0, x = 1: the upper side's margin cosh d - 1 ~ d^2 / 2: twice d's bits)
    const int64_t extra = f == ACOSH ? 64 * std::max<int64_t>(0, nz ? -zf.e : 0) + 64 + (nz ? 0 : std::max<int64_t>(0, -la))
                        : f == ATANH ? int64_t(2.9 * za) + 64 : 0;
    const int64_t nb = std::max<int64_t>({-64 * gz + 40 + extra, frac_bits(x) + 8, 64});
    const big Zb = [&] {
        big zz(zf.d, zf.d + sbn4::fp::len(zf.ns));
        big s = shl(zz, 64 * (zf.e - int64_t(sbn4::fp::len(zf.ns)) - gz));
        trim(s);
        return s;
    }();
    const bool zneg = sbn4::fp::len(zf.ns) && (zf.ns & sbn4::fp::sign_bit);
    const big dd = pow2(la - 64 * gz);
    bool ok = true;
    for (int s = 0; s < 2 && ok; ++s) {   // s 0: w = z - d (g(w) < x), 1: w = z + d (g(w) > x)
        sv W = sadd(sv{Zb, zneg}, s ? sv{dd, false} : sv{dd, true});
        if (f == ACOSH && s == 0 && (W.neg || W.m.empty())) continue;   // (z - d <= 0: acosh x >= 0 > z - d)
        big wl = W.m;
        trim(wl);
        const fx w = wl.empty() ? fx{nullptr, 0, 0}
                                : fx{wl.data(), gz + int64_t(wl.size()), uint64_t(wl.size()) | (W.neg ? sbn4::fp::sign_bit : 0)};
        const int c = side(g, w, x, nb);
        ok = s == 0 ? c < 0 : c > 0;
        if (!ok && std::getenv("HYP_DEBUG")) std::printf("  inverse: side %d undecided or wrong (c %d)\n", s, c);
    }
    return ok;
}

inline bool value_ok(fn f, const fx &x, const fx &zf, int64_t leps) {
    return f <= TANH ? forward_ok(f, x, zf, leps) : inverse_ok(f, x, zf, leps);
}

// ---- the format's exponent ends (x.e near +-2^55: no exp reference reaches them) ----

// v - w exactly at a common base 2^G (G at or below both grids and below `floor`): sign and |v - w| 2^-G; v, w signed
struct diffv {
    big m;      // |v - w| 2^-G
    int64_t G;
};
inline diffv diff_at(const fx &v, const fx &w, int64_t floor) {
    const int64_t nv = sbn4::fp::len(v.ns), nw = sbn4::fp::len(w.ns);
    int64_t G = floor;
    if (nv) G = std::min(G, 64 * (v.e - nv));
    if (nw) G = std::min(G, 64 * (w.e - nw));
    auto mag = [&](const fx &a, int64_t n) {
        big A(a.d, a.d + n);
        trim(A);
        return n ? shl(A, 64 * (a.e - n) - G) : big{};
    };
    const sv a{mag(v, nv), nv && (v.ns & sbn4::fp::sign_bit)}, b{mag(w, nw), nw && (w.ns & sbn4::fp::sign_bit)};
    return diffv{sadd(a, sneg(b)).m, G};
}
// |d 2^G| <= 2^leps - 2^(leps - 64): the room left for a remainder below 2^(leps - 64)
inline bool within_less(const diffv &d, int64_t leps) {
    const int64_t s = leps - 64 - d.G;   // (G <= leps - 64)
    return cmpb(d.m, subb(pow2(s + 64), pow2(s))) <= 0;
}
// tiny |x| (x.e <= -1): sinh, tanh, asinh, atanh within |x|^3 of x (|f(x) - x| <= |x|^3 / 3 for |x| <= 1/2), cosh
// within x^2 of 1; |x| < B^x.e. Applies where that remainder is below 2^(leps - 64): f's value is then x (resp. 1)
// within the rest of the bound, |z - x| <= 2^leps - 2^(leps - 64), decided exactly at any exponent.
inline bool tiny_applies(fn f, const fx &x, int64_t leps) {
    if (x.e > -1 || f == ACOSH) return false;
    const int64_t p = f == COSH ? 2 : 3;   // the remainder below B^(p x.e)
    return 64 * p * x.e <= leps - 64;
}
inline bool tiny_ok(fn f, const fx &x, const fx &zf, int64_t leps) {
    static const limb one_l = 1;
    const fx one{&one_l, 1, 1};
    return within_less(diff_at(zf, f == COSH ? one : x, leps - 64), leps);
}
// tanh of |x| >= B (x.e >= 2): 1 - |tanh x| < 2 e^(-2|x|) < 2^(-2^65): |z -+ 1| <= 2^leps - 2^(leps - 64)
inline bool tanh_huge_ok(const fx &x, const fx &zf, int64_t leps) {
    static const limb one_l = 1;
    const fx s1{&one_l, 1, 1 | (x.ns & sbn4::fp::sign_bit)};
    return within_less(diff_at(zf, s1, leps - 64), leps);
}
// asinh, acosh of x with |x| >= B^(x.e - 1), x.e >= 2: f(|x|) = log(2|x|) + c, |c| < x^-2 <= 2^(-128 (x.e - 1)) (asinh:
// c = log((1 + sqrt(1 + x^-2)) / 2) in (0, x^-2 / 4); acosh: c = log((1 + sqrt(1 - x^-2)) / 2) in (-x^-2 / 2, 0)). Applies
// where |c| <= 2^(la - 64), la = min(leps, 64 L2 + 8) (as inverse_ok: the kernels' 4 units of grid L2 are within it; a
// large leps would put e^(v +- 2^leps) beyond any reference). With 2|x| = m 2^E (m in [1, 2)): v = |z| - E log 2 at F
// fraction bits from log 2's series (within eps), |z| - f = (v - log m) - c, decided by e^(V - A) < m < e^(V + A) on
// exp_ref, A = 2^la - 2^(la - 40) (eps + |c| below 2^(la - 40)); and z's sign (asinh: x's).
inline int64_t log2x_la(int64_t leps) { return std::min<int64_t>(leps, 64 * ((leps - 2) >> 6) + 8); }
inline bool log2x_applies(const fx &x, int64_t leps) { return x.e >= 2 && 128 * (x.e - 1) >= -log2x_la(leps) + 64; }
inline bool log2x_ok(fn f, const fx &x, const fx &zf, int64_t leps) {
    const int64_t n = sbn4::fp::len(x.ns), nz = sbn4::fp::len(zf.ns);
    if (!nz || bool(zf.ns & sbn4::fp::sign_bit) != (f == ASINH && bool(x.ns & sbn4::fp::sign_bit))) return false;
    big X(x.d, x.d + n);
    trim(X);
    const int64_t b = bitlen(X), E = 64 * (x.e - n) + b;   // 2|x| = (X / 2^(b - 1)) 2^E
    const int64_t la = log2x_la(leps);
    int64_t F = -la + 64 + 64 + 64;   // eps = (E units + 1) 2^-F <= 2^(la - 100)
    F = (F + 63) / 64 * 64;
    // log 2 2^F within lu units: sum_(j >= 1) floor(2^F / (j 2^j))
    big L, t = pow2(F);
    int64_t lu = 1;
    for (;; ++lu) {
        t = shr(t, 1);
        if (t.empty()) break;
        L = addb(L, divsmall(t, limb(lu)));
    }
    const big C = mulb(L, big{limb(E)});   // E log 2 2^F within E lu units (E > 0 here)
    const sv W = sadd(at_bits(fx{zf.d, zf.e, uint64_t(nz)}, F), sv{C, true});   // V 2^F (|z|; E log 2 within E lu units)
    const big A = subb(pow2(la + F), pow2(la + F - 40));
    for (int s = 0; s < 2; ++s) {   // s 0: e^(V - A) < m; 1: e^(V + A) > m
        sv B = sadd(W, s ? sv{A} : sv{A, true});
        big bm = B.m;
        trim(bm);
        const fx w = bm.empty() ? fx{nullptr, 0, 0}
                                : fx{bm.data(), -F / 64 + int64_t(bm.size()), uint64_t(bm.size()) | (B.neg ? sbn4::fp::sign_bit : 0)};
        refv r;
        if (bm.empty()) r.F = 64, r.E = pow2(64), r.err = {};
        else r = ref_exp(w, F + 64, std::max<int64_t>(10, int64_t(std::sqrt(double(F)))));
        // m against (r.E -+ r.err) 2^-r.F: X 2^(r.F) against (r.E -+ err) 2^(b - 1)
        const big lhs = shl(X, r.F), Eh = shl(addb(r.E, r.err), b - 1);
        const big El = shl(cmpb(r.E, r.err) >= 0 ? subb(r.E, r.err) : big{}, b - 1);
        if (s == 0 ? cmpb(Eh, lhs) >= 0 : cmpb(El, lhs) <= 0) return false;
    }
    return true;
}

}  // namespace hypchk
