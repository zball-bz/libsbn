// SPDX-License-Identifier: LGPL-3.0-or-later
// exp's reference for the gates (tests/gate/fp_exp_gate.cpp, fp_exp_large_gate.cpp): naturals as limb vectors and
// ref_exp, no tables and no log 2: y = x / 2^h (|y| < 2^-(h - bx)), the Taylor series in fixed point at F fraction bits
// (every term floored: within 2N + 4 units), then h squarings E <- floor(E^2 / 2^F); the bound 2^h (2N + 8) 2^-F
// relative plus the floors' 2^(h+1) 2^-F / exp(-|x|) (F covers exp's range). Products by the reference kernels to
// 250000 limb^2, sbn4::mul above (its own gate) on *exp_ref_region's exec.
#pragma once
#include "api/div.hpp"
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

// floor(a / b), b > 0 (sbn4::divrem on exp_ref_region's exec: its own gates)
inline big exact_div(const big &a, const big &b) {
    CHECK(!b.empty());
    if (cmpb(a, b) < 0) return {};
    big q(a.size() - b.size() + 1), r(b.size());
    CHECK(sbn4::divrem(exp_ref_region->exec(), q.data(), r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    trim(q);
    return q;
}
// acoth(n) = sum_j 1 / ((2j + 1) n^(2j+1)) by binary splitting: over [a, b), U = sum_j n^(2(b-1-j)) prod_(i != j) (2i +
// 1), B = prod (2i + 1), N = n^(2(b - a)): the sum is U / (n^(2b-1) B); merged U(a, c) = U(a, b) N(b, c) B(b, c) + U(b,
// c) B(a, b)
struct acoth_part {
    big U, B, N;
};
inline acoth_part acoth_split(uint64_t n2, uint64_t a, uint64_t b) {
    if (b - a == 1) return {big{1}, big{2 * a + 1}, big{n2}};
    const uint64_t m = (a + b) / 2;
    const acoth_part l = acoth_split(n2, a, m), r = acoth_split(n2, m, b);
    return {addb(mulb(mulb(l.U, r.N), r.B), mulb(r.U, l.B)), mulb(l.B, r.B), mulb(l.N, r.N)};
}
// floor(acoth(n) 2^F) - (0 or 1): J terms with n^(2J+1) > 2^(F+2) (the tail below a unit), then one division
inline big acoth_floor(uint64_t n, int64_t F) {
    const uint64_t J = uint64_t(double(F + 2) / (2 * std::log2(double(n)))) + 2;
    const acoth_part s = acoth_split(n * n, 0, J);
    return exact_div(shl(mulb(s.U, big{n}), F), mulb(s.N, s.B));   // n U / (N B) = the sum to J
}
// log 2 2^F within `units` (below it), no tables, no fp: 18 acoth(26) - 2 acoth(4801) + 8 acoth(8749) (each floored
// within two units below: L = 18 A1 - 2 A2 + 8 A3 - 4 is below log 2 2^F by 0 .. 56); the largest computed kept,
// smaller F by its floor (one unit more)
inline big ln2_series(int64_t F, int64_t &units) {
    static big cache;
    static int64_t cache_F = 0;
    if (F <= cache_F) {
        units = 57;
        return shr(cache, cache_F - F);
    }
    const int64_t Fc = std::max<int64_t>(F, cache_F + cache_F / 2);
    const big A1 = acoth_floor(26, Fc), A2 = acoth_floor(4801, Fc), A3 = acoth_floor(8749, Fc);
    const big pos = addb(mulb(A1, big{18}), mulb(A3, big{8}));
    cache = subb(pos, addb(mulb(A2, big{2}), big{4}));
    cache_F = Fc;
    units = Fc > F ? 57 : 56;
    return Fc > F ? shr(cache, Fc - F) : cache;
}

// exp(x) for any |x| < 2^64 (where ref_exp's F, about 1.44 |x| bits, is out of reach): x = q log 2 + t, q an integer
// near x / log 2 (binary64, then refined until |t| <= 1), t exact up to log 2's error: T = X 2^(Fp + g) - q L with L =
// log 2 2^Fp - (0 .. units) (ln2_series), t* = (T + q (log 2 2^Fp - L)) / 2^Fp within eta = |q| units 2^-Fp of T / 2^Fp;
// exp(x) = 2^q exp(t*), exp(t*) = exp(t) (1 + d), |d| <= 2 eta; exp(t) 2^F = E within err (ref_exp at rel + 64
// absolute bits, exp(t) >= 1/e). So exp(x) = E 2^(q - F) within err2 2^(q - F), err2 = err + 2 eta (E + err) + 1.
struct refq {
    big E, err;
    int64_t F, q;   // exp(x) = E 2^(q - F) within err 2^(q - F)
};
// (-1)^an a + (-1)^bn b
inline big sadd(const big &a, bool an, const big &b, bool bn, bool &rn) {
    if (an == bn) return rn = an, addb(a, b);
    if (cmpb(a, b) >= 0) return rn = an, subb(a, b);
    return rn = bn, subb(b, a);
}
inline refq ref_exp_reduced(const fx &x, int64_t rel) {
    const int64_t n = sbn4::fp::len(x.ns), g = 64 * (x.e - n);   // x = X 2^g
    const bool neg = x.ns & sbn4::fp::sign_bit;
    double xd = 0;   // |x| in binary64
    for (int64_t i = n; i-- > 0 && i >= n - 2;) xd += std::ldexp(double(x.d[i]), int(64 * (x.e - n + i)));
    int64_t q = int64_t(std::floor(xd / 0.6931471805599453));
    if (neg) q = -q;
    // Fp: q L's error |q| units 2^-Fp below 2^-(rel + 80); x's grid on the scale (Fp + g >= 0)
    int64_t Fp = rel + 80 + 64 + 64 + 8;
    if (Fp + g < 0) Fp = -g;
    Fp = (Fp + 63) / 64 * 64;
    int64_t units;
    const big L = ln2_series(Fp, units);
    const big Xs = shl(big(x.d, x.d + n), Fp + g);
    big T;
    bool tneg = false;
    for (int it = 0; it < 6; ++it) {
        const uint64_t aq = uint64_t(q < 0 ? -q : q);
        T = sadd(Xs, neg, mulb(L, big{aq}), q >= 0, tneg);   // x - q log 2
        trim(T);
        double td = 0;
        for (size_t i = T.size(); i-- > 0 && i + 2 >= T.size();) td += std::ldexp(double(T[i]), int(64 * int64_t(i) - Fp));
        if (td <= 1.0) break;
        const int64_t dq = int64_t(std::floor(td / 0.6931471805599453 + 0.5));
        q += tneg ? -dq : dq;
    }
    refq r;
    r.q = q;
    if (T.empty()) {   // t = 0 (within eta): exp(t) = 1
        r.F = rel + 96;
        r.E = pow2(r.F);
        r.err = {};
    } else {
        // t = T 2^-Fp as fx (Fp a multiple of 64)
        const fx t{T.data(), int64_t(T.size()) - Fp / 64, uint64_t(T.size()) | (tneg ? sbn4::fp::sign_bit : 0)};
        const int64_t nb = rel + 64;
        const refv e = ref_exp(t, nb, std::max<int64_t>(10, int64_t(std::sqrt(double(nb)))));
        r.E = e.E, r.F = e.F, r.err = e.err;
    }
    // + 2 eta (E + err) + 1: eta 2^Fp = |q| units
    const uint64_t aq = uint64_t(q < 0 ? -q : q);
    const big Ee = addb(r.E, r.err);
    r.err = addb(addb(r.err, shr(mulb(mulb(Ee, big{aq ? aq : 1}), big{uint64_t(2 * units)}), Fp)), big{1});
    return r;
}

// A signed dyadic sum against z: |z - sum(terms)| + sum(errs) < 2^leps, decided on integers. z = Z 2^zexp (Z: nz limbs,
// sign zneg); a term m 2^e (sign), an error m 2^e (a bound). Terms and errors below 2^floor (floor = zexp - 128 when z's
// grid is given, else leps - 128) count as one unit 2^floor each: the common scale stays within the result's reach
// (2^(q - F) of a reduced exp may be 2^62 bits off zero; 1 beside a result B^(2^54) up). ratio: |z - sum| / 2^leps.
struct dyadic {
    big m;
    int64_t e;
    bool neg;
};
inline bool sum_within(const limb *z, int64_t nz, bool zneg, int64_t zexp, std::vector<dyadic> terms, std::vector<dyadic> errs,
                       int64_t leps, double *ratio = nullptr) {
    const int64_t floor = std::min(zexp, leps) - 128;
    int64_t tiny = 0;
    std::vector<dyadic> T, Eb;
    for (auto &t : terms) {
        trim(t.m);
        if (t.m.empty()) continue;
        if (bitlen(t.m) + t.e < floor) ++tiny;
        else T.push_back(t);
    }
    for (auto &t : errs) {
        trim(t.m);
        if (t.m.empty()) continue;
        if (bitlen(t.m) + t.e < floor) ++tiny;
        else Eb.push_back(t);
    }
    int64_t c = floor;
    for (const auto &t : T) c = std::min(c, t.e);
    for (const auto &t : Eb) c = std::min(c, t.e);
    if (nz) c = std::min(c, zexp);
    // S = sum(terms) - z (signed, at scale 2^c)
    big pos, negs;
    for (const auto &t : T) (t.neg ? negs : pos) = addb(t.neg ? negs : pos, shl(t.m, t.e - c));
    if (nz) {
        big Z(z, z + nz);
        trim(Z);
        (zneg ? pos : negs) = addb(zneg ? pos : negs, shl(Z, zexp - c));
    }
    const big D = cmpb(pos, negs) >= 0 ? subb(pos, negs) : subb(negs, pos);
    big err = mulb(big{uint64_t(tiny)}, pow2(floor - c));
    for (const auto &t : Eb) err = addb(err, shl(t.m, t.e - c));
    const big bound = pow2(leps - c);
    if (ratio) *ratio = D.empty() ? 0.0 : std::exp2(double(bitlen(D) - bitlen(bound)));
    return cmpb(addb(D, err), bound) < 0;
}

// exp(x) or expm1(x) for any x as terms and errors (the checks' f): x tiny (x^2 far below 2^leps) by 1 + x (exp), x
// (expm1) within x^2 (|x| <= 1/2); |x| >= 2^14 or x.e >= 2 by the reduced reference (x.e >= 2, x < 0: exp(x) < 2^-(2^64) as one error
// unit at 2^-(2^62)); else ref_exp at `rel` relative bits. leps: the bound (the terms' absolute reach).
inline void exp_terms(bool m1, const fx &x, int64_t leps, std::vector<dyadic> &terms, std::vector<dyadic> &errs) {
    const int64_t n = sbn4::fp::len(x.ns), g = 64 * (x.e - n);
    const bool neg = x.ns & sbn4::fp::sign_bit;
    terms.clear(), errs.clear();
    if (!n) {
        if (!m1) terms.push_back({big{1}, 0, false});
        return;
    }
    if (x.e <= 0 && 128 * x.e + 8 < leps) {   // x^2 < B^(2 x.e) far below 2^leps
        if (!m1) terms.push_back({big{1}, 0, false});
        terms.push_back({big(x.d, x.d + n), g, neg});
        errs.push_back({big{1}, 128 * x.e, false});
        return;
    }
    if (m1) terms.push_back({big{1}, 0, true});
    if (x.e >= 2) {
        if (!neg) CHECK_MSG(false, "exp_terms: x >= 2^64 has no value in the format");
        errs.push_back({big{1}, -(int64_t(1) << 62), false});
        return;
    }
    const bool huge = x.e == 1 && x.d[n - 1] >= (limb(1) << 14);
    if (huge) {
        // relative bits: the result's bits above 2^leps, plus margins (exp(x) 2^-leps < 2^(q + 2 - leps))
        const double xd = double(x.d[n - 1]);   // |x| in [xd, xd + 1)
        const int64_t top = neg ? 1 - int64_t(xd * 1.4426950408889634 * (1 - 0x1p-40))   // exp(x) <= 2^-(1.44 xd)
                                : int64_t((xd + 1) * 1.4426950408889634 * (1 + 0x1p-40)) + 2;   // exp(x) < 2^top
        const int64_t rel = std::max<int64_t>(64, top - leps + 64);
        if (rel > (int64_t(1) << 26)) {   // (far below the grid: a unit there)
            errs.push_back({big{1}, top, false});
            return;
        }
        const refq r = ref_exp_reduced(x, rel);
        terms.push_back({r.E, r.q - r.F, false});
        errs.push_back({r.err, r.q - r.F, false});
        return;
    }
    const refv r = ref_exp(x, std::max<int64_t>(64, -leps + 24),
                           std::max<int64_t>(10, int64_t(std::sqrt(double(std::max<int64_t>(64, -leps + 24))))));
    terms.push_back({r.E, -r.F, false});
    errs.push_back({r.err, -r.F, false});
}

}  // namespace expref
