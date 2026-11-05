// SPDX-License-Identifier: LGPL-3.0-or-later
// The trig gates' decisions (tests/gate/fp_trig_gate.cpp, fp_trig_large_gate.cpp; docs/proofs/fp-trig.md 9): |z - f(x)|
// < 2^leps on integers against tests/support/trig_ref.hpp with the reference's error counted:
//   - sin, cos: z against the reference directly; tan: z cos x - sin x against 2^leps |cos x| (the reference at a
//     precision raised by cos x's leading zeros);
//   - atan2(y, x) (atan: (x, 1); asin: (x, c); acos: (c, x), c = sqrt(1 - x^2) as an integer root): |x sin z - y cos z|
//     = r |sin(z - theta)| below 2^leps r (1 - 2^-8) with r >= max(|x|, |y|), and x cos z + y sin z > 0 (the branch).
#pragma once
#include "support/trig_ref.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace trigchk {

using namespace trigref;
using sbn4::fp::fx;
using sbn4::fp::limb;
enum fn { SIN, COS, TAN, ATAN, ASIN, ACOS, ATAN2 };

// a value at F fraction bits from an fx (exact when F covers its grid)
inline sv at_bits(const fx &v, int64_t F) {
    big X;
    int64_t sx;
    bool neg;
    fx_parts(v, X, sx, neg);
    sv r{sx + F >= 0 ? shl(X, sx + F) : shr(X, -(sx + F)), neg};
    if (r.m.empty()) r.neg = false;
    return r;
}
// |d| < 2^b (units of the scale)
inline bool below_pow2(const big &d, int64_t b) { return b >= 0 && (b >= bitlen(d) + 1 || cmpb(d, pow2(b)) < 0); }

// the inverse functions' check: (Yc, Xc) the point at some bits (atan2's y, x; atan: (x, 1); asin: (x, c); acos: (c, x)),
// errp their error in units, z the angle
inline bool inverse_ok(const sv &Yc, const sv &Xc, int64_t errp, const fx &zf, int64_t leps) {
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

// z (on grid L2 = floor((leps - 2) / 64)) = f(x) (atan2: f(y, x)) within 2^leps
inline bool value_ok(fn f, const fx &x, const fx &y, const fx &zf, int64_t leps) {
    const int64_t L2 = (leps - 2) >> 6;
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
    return ok;
}

}  // namespace trigchk
