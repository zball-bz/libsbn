// SPDX-License-Identifier: LGPL-3.0-or-later
// Exact signed values m 2^-F for the ball gates (ball_gate, ball_elem_gate): conversions from fp values and mags (exact),
// sums, products, comparisons of magnitudes; to an fp value (exact: the grid a multiple of 64 bits).
#pragma once
#include "ball/mag.hpp"
#include "support/exp_ref.hpp"
#include <algorithm>
#include <vector>

namespace ballnum {

using expref::big;
using sbn4::ball::mag;
using sbn4::ball::mag_bits;
using sbn4::fp::fx;
using sbn4::fp::limb;
using namespace expref;

// ---- signed values m 2^-F ----
struct num {
    bool neg = false;
    big m;
    int64_t F = 0;
};
inline num at(const num &a, int64_t F) { return num{a.neg, shl(a.m, F - a.F), F}; }
inline num addn(const num &x, const num &y) {
    const int64_t F = std::max(x.F, y.F);
    num a = at(x, F), b = at(y, F);
    if (a.neg == b.neg) return num{a.neg, addb(a.m, b.m), F};
    const int c = cmpb(a.m, b.m);
    if (c == 0) return num{false, {}, F};
    return c > 0 ? num{a.neg, subb(a.m, b.m), F} : num{b.neg, subb(b.m, a.m), F};
}
inline num negn(num a) {
    a.neg = !a.neg && !a.m.empty();
    return a;
}
inline num muln(const num &a, const num &b) {
    num r{a.neg != b.neg, mulb(a.m, b.m), a.F + b.F};
    if (r.m.empty()) r.neg = false;
    return r;
}
inline int cmpabs(const num &x, const num &y) {
    const int64_t F = std::max(x.F, y.F);
    return cmpb(at(x, F).m, at(y, F).m);
}
inline num of_fx(const fx &x) {
    const int64_t n = sbn4::fp::len(x.ns);
    if (!n) return {};
    big X(x.d, x.d + n);
    trim(X);
    const int64_t g = x.e - n;
    if (g >= 0) return num{bool(x.ns >> 63), shl(X, 64 * g), 0};
    return num{bool(x.ns >> 63), X, -64 * g};
}
inline num of_fxr(const sbn4::fp::fxr &r, const limb *z) { return of_fx(fx{z, r.e, r.ns}); }
inline num of_mag(const mag &a) {
    if (!a.m) return {};
    const int64_t t = a.e - mag_bits;
    if (t >= 0) return num{false, shl(big{a.m}, t), 0};
    return num{false, big{a.m}, -t};
}
inline num of_int(int64_t v) { return num{v < 0, v ? big{limb(v < 0 ? -v : v)} : big{}, 0}; }

// v as an fp value in d (its limbs; the grid a multiple of 64 bits: exact)
inline fx to_fx(const num &v, std::vector<limb> &d) {
    if (v.m.empty()) return d.assign(1, 0), fx{d.data(), 0, 0};
    const int64_t s = (64 - v.F % 64) % 64, F = v.F + s;   // F a multiple of 64
    d = shl(v.m, s);
    const int64_t n = int64_t(d.size());
    return fx{d.data(), n - F / 64, uint64_t(n) | (v.neg ? sbn4::fp::sign_bit : 0)};
}

}  // namespace ballnum
