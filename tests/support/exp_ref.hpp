// SPDX-License-Identifier: LGPL-3.0-or-later
// exp's reference for the gates (tests/gate/fp_exp_gate.cpp, fp_exp_large_gate.cpp): naturals as limb vectors and
// ref_exp, no tables and no log 2: y = x / 2^h (|y| < 2^-(h - bx)), the Taylor series in fixed point at F fraction bits
// (every term floored: within 2N + 4 units), then h squarings E <- floor(E^2 / 2^F); the bound 2^h (2N + 8) 2^-F
// relative plus the floors' 2^(h+1) 2^-F / exp(-|x|) (F covers exp's range). Products by the reference kernels to
// 250000 limb^2, sbn4::mul above (its own gate) on *exp_ref_region's exec.
#pragma once
#include "api/mul.hpp"
#include "core/fp/kernel.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace expref {

using sbn4::fp::fx;
using sbn4::fp::limb;
using big = std::vector<limb>;
inline sbn4::region *exp_ref_region = nullptr;

// ---- naturals (low limb first, trimmed) ----
inline void trim(big &a) {
    while (!a.empty() && !a.back()) a.pop_back();
}
inline big mulb(const big &a, const big &b) {
    if (a.empty() || b.empty()) return {};
    big r(a.size() + b.size());
    if (a.size() * b.size() <= 250000) oracle::mul(r.data(), a.data(), a.size(), b.data(), b.size());
    else CHECK(sbn4::mul(exp_ref_region->exec(), r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    trim(r);
    return r;
}
inline big shr(const big &a, int64_t s) {   // floor(a / 2^s), s >= 0
    const int64_t q = s >> 6, n = int64_t(a.size()) - q;
    const unsigned b = unsigned(s & 63);
    if (n <= 0) return {};
    big r(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const limb lo = a[size_t(i + q)], hi = i + q + 1 < int64_t(a.size()) ? a[size_t(i + q + 1)] : 0;
        r[size_t(i)] = b ? (lo >> b) | (hi << (64 - b)) : lo;
    }
    trim(r);
    return r;
}
inline big shl(const big &a, int64_t s) {   // a 2^s, s >= 0
    if (a.empty()) return {};
    const int64_t q = s >> 6;
    const unsigned b = unsigned(s & 63);
    big r(a.size() + size_t(q) + 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        r[i + size_t(q)] |= b ? a[i] << b : a[i];
        if (b) r[i + size_t(q) + 1] |= a[i] >> (64 - b);
    }
    trim(r);
    return r;
}
inline big pow2(int64_t s) {
    big r(size_t(s / 64) + 1, 0);
    r[size_t(s / 64)] = limb(1) << (s % 64);
    return r;
}
inline int cmpb(const big &a, const big &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
inline big addb(const big &a, const big &b) {
    big r(std::max(a.size(), b.size()) + 1, 0);
    limb c = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const unsigned __int128 s = (unsigned __int128)(i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0) + c;
        r[i] = limb(s);
        c = limb(s >> 64);
    }
    trim(r);
    return r;
}
inline big subb(const big &a, const big &b) {   // a >= b
    big r(a.size());
    limb c = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned __int128 s = (unsigned __int128)a[i] - (i < b.size() ? b[i] : 0) - c;
        r[i] = limb(s);
        c = limb(s >> 64) & 1;
    }
    trim(r);
    return r;
}
inline big divsmall(const big &a, limb d) {
    big r(a.size());
    unsigned __int128 rem = 0;
    for (size_t i = a.size(); i-- > 0;) {
        const unsigned __int128 cur = (rem << 64) | a[i];
        r[i] = limb(cur / d);
        rem = cur % d;
    }
    trim(r);
    return r;
}
inline int64_t bitlen(const big &a) { return a.empty() ? 0 : 64 * int64_t(a.size() - 1) + 64 - __builtin_clzll(a.back()); }

// exp(x) 2^F within err (both integers) at F fraction bits, F >= need_bits (the absolute precision asked: 2^-need_bits)
struct refv {
    big E, err;
    int64_t F;
};
inline refv ref_exp(const fx &x, int64_t need_bits, int64_t h_extra = 10) {
    const int64_t n = sbn4::fp::len(x.ns);
    const bool neg = x.ns & sbn4::fp::sign_bit;
    const int64_t bx = 64 * x.e - __builtin_clzll(x.d[n - 1]);   // |x| < 2^bx
    const int64_t h = bx + h_extra > 0 ? bx + h_extra : 0;
    const double xu = std::ldexp(double(x.d[n - 1]) + 2.0, int(64 * (x.e - 1)));   // > |x|
    const int64_t range = neg ? int64_t(xu * 1.4426950408889634) + 2 : 0;           // exp(x) >= 2^-range
    const int64_t mag = neg ? 0 : int64_t(xu * 1.4426950408889634) + 2;             // exp(x) < 2^mag
    const int64_t F = need_bits + mag + range + h + 96;
    // Y = floor(|x| 2^(F - h))
    big X(x.d, x.d + n);
    const int64_t sh = 64 * (x.e - n) + F - h;
    big Y = sh >= 0 ? shl(X, sh) : shr(X, -sh);
    big S = pow2(F), T = pow2(F), neg_sum;
    int64_t N = 0;
    for (int64_t j = 1;; ++j) {
        T = divsmall(shr(mulb(T, Y), F), limb(j));
        if (T.empty()) break;
        N = j;
        if (neg && (j & 1)) neg_sum = addb(neg_sum, T);
        else S = addb(S, T);
    }
    if (!neg_sum.empty()) S = subb(S, neg_sum);
    big E = S;
    for (int64_t i = 0; i < h; ++i) E = shr(mulb(E, E), F);
    // relative error <= 2^h (2N + 8) 2^-F + 2^(h+1) 2^(range - F): err = E 2^-(F - h - lg(2N + 8) - range - 2) + 2
    const int64_t lg = 64 - __builtin_clzll(uint64_t(2 * N + 8));
    big err = addb(shr(E, F - h - lg - range - 2), big{2});
    return {E, err, F};
}

}  // namespace expref
