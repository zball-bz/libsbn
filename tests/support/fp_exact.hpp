// SPDX-License-Identifier: LGPL-3.0-or-later
// Exact signed values on the limb grid for the fp gates (tests/gate/fp_gate.cpp, fp_newton_gate.cpp): an fp value's exact
// meaning, sums, products, powers of two and comparisons, all by the reference integer kernels (tests/support/oracle).
#pragma once
#include "core/fp/kernel.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace fpx {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using vec = std::vector<limb>;

// (-1)^neg * sum m[i] 2^(64 (g + i)), m without leading zero limbs (empty: zero).
struct exact {
    vec m;
    int64_t g = 0;
    bool neg = false;
};
inline exact of(const fx &x) {
    exact v;
    v.m.assign(x.d, x.d + sbn4::fp::len(x.ns));
    v.g = x.e - int64_t(v.m.size());
    v.neg = (x.ns >> 63) != 0;
    return v;
}
inline exact of(const limb *z, const fxr &r) { return of(fx{z, r.e, r.ns}); }
inline void strip(exact &v) {
    while (!v.m.empty() && v.m.back() == 0) v.m.pop_back();
    if (v.m.empty()) v.neg = false;
}
// The magnitude on [g, g + n) limbs.
inline vec on(const exact &v, int64_t g, size_t n) {
    vec out(n, 0);
    for (size_t i = 0; i < v.m.size(); ++i) {
        const int64_t at = v.g + int64_t(i) - g;
        if (at >= 0 && size_t(at) < n) out[size_t(at)] = v.m[i];
    }
    return out;
}
// x + (negate_y ? -y : y), exact.
inline exact sum(const exact &x, const exact &y, bool negate_y) {
    const bool yneg = y.neg != negate_y;
    if (x.m.empty()) {
        exact r = y;
        r.neg = yneg;
        strip(r);
        return r;
    }
    if (y.m.empty()) return x;
    const int64_t g = std::min(x.g, y.g), top = std::max(x.g + int64_t(x.m.size()), y.g + int64_t(y.m.size()));
    const size_t n = size_t(top - g) + 1;
    vec a = on(x, g, n), b = on(y, g, n);
    exact r;
    r.g = g;
    r.m.assign(n, 0);
    if (x.neg == yneg) {
        oracle::add_n(r.m.data(), a.data(), b.data(), n, 0);
        r.neg = x.neg;
    } else {
        size_t k = n;
        while (k > 0 && a[k - 1] == b[k - 1]) --k;
        const bool abig = k > 0 && a[k - 1] > b[k - 1];
        if (abig) oracle::sub_n(r.m.data(), a.data(), b.data(), n, 0);
        else oracle::sub_n(r.m.data(), b.data(), a.data(), n, 0);
        r.neg = abig ? x.neg : yneg;
    }
    strip(r);
    return r;
}
// x * y, exact.
inline exact prod(const exact &x, const exact &y) {
    exact r;
    if (x.m.empty() || y.m.empty()) return r;
    r.m.assign(x.m.size() + y.m.size(), 0);
    oracle::mul(r.m.data(), x.m.data(), x.m.size(), y.m.data(), y.m.size());
    r.g = x.g + y.g;
    r.neg = x.neg != y.neg;
    strip(r);
    return r;
}
// 2^s, exact.
inline exact pow2(int64_t s) {
    exact r;
    const int64_t q = s >= 0 ? s / 64 : -((-s + 63) / 64);
    r.m.assign(1, limb(1) << (s - 64 * q));
    r.g = q;
    return r;
}
// |v| < 2^leps.
inline bool below(const exact &v, int64_t leps) {
    if (v.m.empty()) return true;
    const int64_t bits = 64 * int64_t(v.m.size()) - __builtin_clzll(v.m.back());
    return bits + 64 * v.g <= leps;
}
// Contract 04 "边界指数": exponents at the format's ends (|e| <= max_exponent = 2^55, core/fp/format.hpp), next to them,
// halfway and near 0, for the gates' edge cases (the grids above stay int64: 64 g within 2^62). A case whose leps on the
// result's scale is outside |leps| <= max_leps (2^61) is not a call contract 04 admits: the gates count it, never make it.
inline constexpr int64_t edge_max = sbn4::fp::max_exponent;
inline constexpr int64_t edge_exponents[] = {edge_max,      edge_max - 1,      edge_max - 2,  edge_max / 2, edge_max / 2 + 1,
                                             3,             2,                 1,             0,            -1,
                                             -2,            -3,                -edge_max / 2, -edge_max / 2 - 1,
                                             -edge_max + 2, -edge_max + 1,     -edge_max};
inline bool leps_admitted(__int128 leps) { return leps <= sbn4::fp::max_leps && leps >= -sbn4::fp::max_leps; }

// sign(|x| - |y|).
inline int cmp_abs(const exact &x, const exact &y) {
    exact ax = x, ay = y;
    ax.neg = ay.neg = false;
    const exact d = sum(ax, ay, true);
    return d.m.empty() ? 0 : d.neg ? -1 : 1;
}

}  // namespace fpx
