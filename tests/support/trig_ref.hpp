// SPDX-License-Identifier: LGPL-3.0-or-later
// The trig reference for the gates (tests/gate/fp_trig_gate.cpp; docs/proofs/fp-trig.md): pi by Machin's formula on
// naturals, sin and cos of a fixed-point t (|t| <= 1) by h halvings, the Taylor series and h doublings with every floor
// counted, the reduction of x mod pi / 2 on that pi; no tables and no fp kernels. Products by exp_ref.hpp's mulb (sbn4::mul
// above its schoolbook range: its own gate), quotients and roots by sbn4's integer divrem / sqrtrem (their gates).
#pragma once
#include "api/div.hpp"
#include "api/sqrt.hpp"
#include "support/exp_ref.hpp"
#include <algorithm>
#include <cmath>

namespace trigref {

using namespace expref;
using sbn4::fp::fx;
using sbn4::fp::limb;

struct sv {   // a signed value (-1)^neg m
    big m;
    bool neg = false;
};
inline sv sadd(const sv &a, const sv &b) {
    if (a.neg == b.neg) return sv{addb(a.m, b.m), a.neg};
    if (cmpb(a.m, b.m) >= 0) return sv{subb(a.m, b.m), a.neg};
    return sv{subb(b.m, a.m), b.neg};
}
inline sv sneg(sv a) {
    a.neg = !a.neg && !a.m.empty();
    return a;
}
inline sv ssub(const sv &a, const sv &b) { return sadd(a, sneg(b)); }
inline sv smul(const sv &a, const sv &b) {
    sv r{mulb(a.m, b.m), a.neg != b.neg};
    if (r.m.empty()) r.neg = false;
    return r;
}
inline sv sshr(const sv &a, int64_t s) {   // floor(|a| / 2^s), the sign kept (truncation toward zero)
    sv r{shr(a.m, s), a.neg};
    if (r.m.empty()) r.neg = false;
    return r;
}
// floor(a / b), b > 0 (sbn4::divrem on exp_ref_region's exec)
inline big divb(const big &a, const big &b) {
    CHECK(!b.empty());
    if (cmpb(a, b) < 0) return {};
    big q(a.size() - b.size() + 1), r(b.size());
    CHECK(sbn4::divrem(exp_ref_region->exec(), q.data(), r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    trim(q);
    return q;
}
// floor(sqrt(a))
inline big isqrt(const big &a) {
    if (a.empty()) return {};
    big s((a.size() + 1) / 2);
    CHECK(sbn4::sqrt(exp_ref_region->exec(), s.data(), a.data(), a.size()).ok());
    trim(s);
    return s;
}

// atan(1/m) 2^P within err ulps (the alternating series on floored terms: two floors per term, the tail below one)
inline big atan_inv(limb m, int64_t P, int64_t &err) {
    big t = divsmall(pow2(P), m), pos, neg;
    int64_t j = 0;
    while (!t.empty()) {
        const big q = divsmall(t, limb(2 * j + 1));
        if (j & 1) neg = addb(neg, q);
        else pos = addb(pos, q);
        t = divsmall(t, m * m);
        ++j;
    }
    err = 2 * j + 2;
    return subb(pos, neg);
}
// pi 2^P within err ulps: 16 atan(1/5) - 4 atan(1/239), computed once at the largest P asked, shifted down
inline big pi_ref(int64_t P, int64_t &err) {
    static big cache;
    static int64_t cP = -1, cerr = 0;
    if (P > cP) {
        const int64_t Q = std::max<int64_t>(P, 2 * cP) + 64;
        int64_t e5, e239;
        const big a5 = atan_inv(5, Q, e5), a239 = atan_inv(239, Q, e239);
        cache = subb(shl(a5, 4), shl(a239, 2));
        cP = Q, cerr = 16 * e5 + 4 * e239;
    }
    err = (cerr >> (cP - P)) + 2;
    return shr(cache, cP - P);
}

// sin t, cos t for t = (-1)^neg tm 2^-F, |t| <= 1: S, C at F fraction bits within err units each (C > 0)
inline void sincos_ref(const sv &t, int64_t F, sv &S, sv &C, int64_t &err) {
    const int64_t h = std::clamp<int64_t>(int64_t(std::sqrt(double(F) / 2)), 4, 60);
    const int64_t g = 2 * h + 48, F2 = F + g;
    const big a = shl(t.m, g - h);   // |t| 2^(F2 - h): exact
    const big a2 = shr(mulb(a, a), F2);
    // Taylor at F2: sin a = sum (-1)^j a^(2j+1) / (2j+1)!, cos a = sum (-1)^j a^(2j) / (2j)! (each term two floors)
    big ts = a, tc = pow2(F2), sp = a, sn, cp = pow2(F2), cn;
    int64_t terms = 0;
    for (int64_t j = 1; !ts.empty() || !tc.empty(); ++j, ++terms) {
        ts = divsmall(shr(mulb(ts, a2), F2), limb(2 * j) * limb(2 * j + 1));
        tc = divsmall(shr(mulb(tc, a2), F2), limb(2 * j - 1) * limb(2 * j));
        if (j & 1) sn = addb(sn, ts), cn = addb(cn, tc);
        else sp = addb(sp, ts), cp = addb(cp, tc);
    }
    sv s{subb(sp, sn), t.neg}, c{subb(cp, cn), false};
    if (s.m.empty()) s.neg = false;
    const int64_t e0 = 3 * terms + 8;   // (a2's floor shifts a^(2j) by j a^(2j - 2) units: below the terms' own floors)
    for (int64_t i = 0; i < h; ++i) {   // sin 2a = 2 sin a cos a, cos 2a = 1 - 2 sin^2 a: the error e <- 4 e + 3
        const sv s2 = sshr(smul(s, c), F2 - 1);
        const big ss = shr(mulb(s.m, s.m), F2 - 1);
        c = sv{subb(pow2(F2), ss), false};
        s = s2;
    }
    S = sshr(s, g), C = sshr(c, g);
    // after h doublings e_h < 4^h (e0 + 1): at 2^-F (g = 2h + 48 bits lower) below (e0 + 1) 2^-48, plus the shifts' floor
    err = ((e0 + 1) >> 48) + 2;
}

// x = (-1)^neg X 2^sx exactly from an fx
inline void fx_parts(const fx &x, big &X, int64_t &sx, bool &neg) {
    const int64_t n = sbn4::fp::len(x.ns);
    X.assign(x.d, x.d + n);
    trim(X);
    sx = 64 * (x.e - n);
    neg = x.ns & sbn4::fp::sign_bit;
}
// |x| = q pi / 2 + t, t in [-pi / 4, pi / 4] at F fraction bits within terr units (pi at G = F + the integer bits + 80)
inline sv reduce(const big &X, int64_t sx, int64_t F, int64_t &q4, int64_t &terr) {
    const int64_t ib = std::max<int64_t>(0, bitlen(X) + sx), G = F + ib + 80;
    int64_t perr;
    const big P = shr(pi_ref(G + 1, perr), 2);   // pi / 2 2^G within perr / 4 + 1
    const big xG = sx + G >= 0 ? shl(X, sx + G) : shr(X, -(sx + G));
    const big q = divb(addb(shl(xG, 1), P), shl(P, 1));   // round(x / (pi / 2))
    const sv r = ssub(sv{xG, false}, sv{mulb(q, P), false});
    q4 = q.empty() ? 0 : int64_t(q[0] & 3);
    terr = 2;   // (the shift's floor and q (perr / 4 + 1) < 2^(ib + 2) (perr + 4) / 4 units of 2^-G: far below 2^(G - F))
    return sshr(r, G - F);
}
// sin x (want_sin) or cos x at F fraction bits within err units
inline sv sin_cos_x(const fx &x, int64_t F, bool want_sin, int64_t &err) {
    big X;
    int64_t sx, q4, terr;
    bool neg;
    fx_parts(x, X, sx, neg);
    const sv t = reduce(X, sx, F + 8, q4, terr);
    sv S, C;
    int64_t e;
    sincos_ref(t, F + 8, S, C, e);
    // sin |x| = [S, C, -S, -C][q4], cos |x| = [C, -S, -C, S][q4]; sin of x < 0 flipped
    sv r;
    if (want_sin) r = q4 == 0 ? S : q4 == 1 ? C : q4 == 2 ? sneg(S) : sneg(C);
    else r = q4 == 0 ? C : q4 == 1 ? sneg(S) : q4 == 2 ? sneg(C) : S;
    if (want_sin && neg) r = sneg(r);
    err = ((e + terr) >> 8) + 2;
    return sshr(r, 8);
}

}  // namespace trigref
