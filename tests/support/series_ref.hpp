// SPDX-License-Identifier: LGPL-3.0-or-later
// Exact series nodes for the gates (series_facts_gate, series_engine_gate): a small sign-magnitude bigint and a node
// [a, b) computed leaf by leaf (T = T Q(k) + U P(k), D = D Q(k), U = U R(k); binary T = T Q(k) 2^stride + D P(k)).
#pragma once
#include "series/facts.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace series_ref {
using namespace sbn4::series;
using u128 = unsigned __int128;

struct big {   // sign and magnitude, little-endian words
    std::vector<uint64_t> w;
    bool neg = false;
    void trim() { while (!w.empty() && !w.back()) w.pop_back(); if (w.empty()) neg = false; }
    static big of(u128 v, bool n = false) {
        big b;
        b.w = {uint64_t(v), uint64_t(v >> 64)};
        b.neg = n;
        b.trim();
        return b;
    }
    unsigned long long bits() const { return w.empty() ? 0 : (w.size() - 1) * 64 + (64 - __builtin_clzll(w.back())); }
    double log2() const {   // of the magnitude
        if (w.empty()) return -1e300;
        const size_t n = w.size();
        long double top = (long double)w[n - 1];
        if (n >= 2) top = top * 18446744073709551616.0L + (long double)w[n - 2];
        if (n >= 3) top = top * 18446744073709551616.0L + (long double)w[n - 3];
        return double(std::log2(top) + 64.0L * (long double)(n > 3 ? n - 3 : 0));
    }
};
inline big mul(const big &a, const big &b) {
    big r;
    if (a.w.empty() || b.w.empty()) return r;
    r.w.assign(a.w.size() + b.w.size(), 0);
    for (size_t i = 0; i < a.w.size(); ++i) {
        u128 c = 0;
        for (size_t j = 0; j < b.w.size(); ++j) {
            const u128 t = u128(a.w[i]) * b.w[j] + r.w[i + j] + c;
            r.w[i + j] = uint64_t(t), c = t >> 64;
        }
        r.w[i + b.w.size()] = uint64_t(c);
    }
    r.neg = a.neg != b.neg;
    r.trim();
    return r;
}
inline int cmp_mag(const big &a, const big &b) {
    if (a.w.size() != b.w.size()) return a.w.size() < b.w.size() ? -1 : 1;
    for (size_t i = a.w.size(); i-- > 0;)
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    return 0;
}
inline big add(const big &a, const big &b) {
    if (a.neg == b.neg) {
        big r;
        r.w.assign(std::max(a.w.size(), b.w.size()) + 1, 0);
        u128 c = 0;
        for (size_t i = 0; i < r.w.size(); ++i) {
            const u128 t = u128(i < a.w.size() ? a.w[i] : 0) + (i < b.w.size() ? b.w[i] : 0) + c;
            r.w[i] = uint64_t(t), c = t >> 64;
        }
        r.neg = a.neg;
        r.trim();
        return r;
    }
    const bool a_big = cmp_mag(a, b) >= 0;
    const big &x = a_big ? a : b, &y = a_big ? b : a;
    big r;
    r.w.assign(x.w.size(), 0);
    uint64_t borrow = 0;
    for (size_t i = 0; i < x.w.size(); ++i) {
        const uint64_t yi = i < y.w.size() ? y.w[i] : 0;
        const u128 t = u128(x.w[i]) - yi - borrow;
        r.w[i] = uint64_t(t), borrow = uint64_t(t >> 64) ? 1 : 0;
    }
    r.neg = x.neg;
    r.trim();
    return r;
}
inline big shl(const big &a, unsigned s) {
    big r = a;
    if (r.w.empty() || !s) return r;
    r.w.insert(r.w.begin(), s / 64, 0);
    if (s % 64) {
        uint64_t c = 0;
        for (auto &x : r.w) {
            const uint64_t nx = (x << (s % 64)) | c;
            c = x >> (64 - s % 64);
            x = nx;
        }
        if (c) r.w.push_back(c);
    }
    return r;
}

// a product's exact value at k
inline big eval(const product &x, uint64_t k) {
    big v = big::of(x.cofactor, (x.sign0 + x.sign1 * (k & 1)) & 1);
    for (unsigned i = 0; i < x.nc; ++i)
        for (uint32_t e = 0; e < x.c[i].e; ++e) v = mul(v, big::of(x.c[i].p));
    for (unsigned i = 0; i < x.nf; ++i) {
        const __int128 f = __int128(u128(x.f[i].alpha) * k) + x.f[i].beta;
        for (uint32_t e = 0; e < x.f[i].power; ++e) v = mul(v, big::of(u128(f)));
    }
    return v;
}
inline big eval_p(const series_term &t, uint64_t k) {
    big a = big::of(0);
    for (int i = int(t.a_degree); i >= 0; --i) {   // (wide coefficients: their limbs)
        uint64_t w[max_a_limbs];
        bool neg = false;
        const unsigned n = a_coefficient(t, unsigned(i), w, neg);
        big c;
        c.w.assign(w, w + n);
        c.neg = neg;
        c.trim();
        a = add(mul(a, big::of(k)), c);
    }
    return mul(eval(t.P, k), a);
}
struct node {
    big T, D, U;
};
inline node exact(const series_facts &F, uint64_t a, uint64_t b) {
    const series_term &t = F.term;
    node n;
    uint64_t k = a;
    if (t.first.present && a == t.begin) {
        n = {big::of(t.first.t, t.first.t_negative), big::of(t.first.d), big::of(t.first.u)};
        ++k;
    } else {
        n = {big::of(0), big::of(1), big::of(1)};
        // the leaf a itself
        n.T = eval_p(t, k), n.D = eval(t.Q, k), n.U = F.kind == recipe::common ? eval(t.R, k) : big::of(1);
        ++k;
    }
    for (; k < b; ++k) {
        const big P = eval_p(t, k), Q = eval(t.Q, k);
        if (F.kind == recipe::binary) n.T = add(shl(mul(n.T, Q), t.stride), mul(n.D, P));
        else n.T = add(mul(n.T, Q), mul(n.U, P));
        n.D = mul(n.D, Q);
        if (F.kind == recipe::common) n.U = mul(n.U, eval(t.R, k));
    }
    return n;
}


}  // namespace series_ref
