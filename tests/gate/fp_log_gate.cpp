// SPDX-License-Identifier: LGPL-3.0-or-later
// fp log / log1p (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_log / fp_log1p, docs/proofs/fp-log.md):
// against exp_ref.hpp's exp (the gate's own: no tables, no log 2), |z - f(x)| < 2^leps decided on integers with the
// reference's error counted: delta = Y e^-z - 1 (Y = x, resp. 1 + x, exactly), |log(1 + delta)| <= |delta| (1 + 2^-7)
// for |delta| <= 2^-8; above (leps near or above zero) the interval e^(z - a) < Y < e^(z + a), a = 2^leps. z normalized
// within its need on grid L2 (the top limb nonzero, at most need limbs, the sign that of f), no write past need (a
// guard page) or below z (canaries), input unchanged, the same bits twice, no allocation, the stack within the entry's
// declared bound. Every k to 24, the 1/16-octave grid to 511; x of exponents to +-200 limbs, near 1 on both sides at
// every closeness class (the reduction's start, the pre-factor, the direct path at R), x = products of table factors
// (+-1 unit: the decisions' equal cases) and of the table levels' factors (their digits' boundaries), short and long; huge exponents (to 2^55 limbs) by log(x B^m) - log(x) = 64 m
// log 2 against log 2's series (sum 1 / (j 2^j)); log1p's tiny path (|x| < 2^-z, 4 z >= -64 L2 + 8), x near -1 and
// above 1; checked builds stop k > 511 and x outside the domain.
#include "api/fp.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/exp_ref.hpp"
#include "support/log_checks.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using big = std::vector<limb>;
using namespace expref;
gate::rng R(0x3c6ef372);
sbn4::region reg;

constexpr size_t out_cap = 2 * 4096;
gate::guarded<limb> out1(out_cap), out2(out_cap);
constexpr limb canary = 0x5ca1ab1e0ddba11ull;
limb *place(gate::guarded<limb> &g, int64_t need) {
    limb *z = g.data() + out_cap - size_t(need);
    for (int i = 1; i <= 4; ++i) z[-i] = canary;
    return z;
}
bool below_intact(const limb *z) { return z[-1] == canary && z[-2] == canary && z[-3] == canary && z[-4] == canary; }

uint64_t cases[2], zero_results[2], tiny_cases;

int64_t need_of(bool p1, const fx &x, int64_t leps) { return p1 ? sbn4::fp::log1p_need(x, leps) : sbn4::fp::log_need(x, leps); }
fxr call(bool p1, limb *z, const fx &x, int64_t leps) {
    return p1 ? sbn4::core::fp::log1p(z, x, leps) : sbn4::core::fp::log(z, x, leps);
}

// the inputs checked: near 1 (log's top <= 0; log1p: |x| < 1 below one limb), |x.e| <= 1, x.e 2 .. 200 in size, huge
// (|x.e| >= 2^40)
uint64_t by_class[2][4];
unsigned class_of(bool p1, const fx &x) {
    const int64_t ae = x.e < 0 ? -x.e : x.e;
    if (ae >= (int64_t(1) << 40)) return 3;
    if (p1 ? x.e <= -1 : sbn4::fp::log_top(x) <= 0) return 0;
    return ae <= 1 ? 1 : 2;
}

// One call checked
void one(bool p1, const fx &x, int64_t leps, const char *what) {
    const int64_t need = need_of(p1, x, leps);
    const int64_t L2 = (leps - 2) >> 6;
    limb *z = place(out1, need > 0 ? need : 1), *z2 = place(out2, need > 0 ? need : 1);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    const fxr r = call(p1, z, x, leps);
    const fxr r2 = call(p1, z2, x, leps);
    const int64_t nz = sbn4::fp::len(r.ns);
    ++cases[p1];
    tiny_cases += p1 && sbn4::fp::log1p_tiny(x, leps);
    const char *nm = p1 ? "log1p" : "log";
    CHECK_MSG(nz >= 0 && nz <= (need > 0 ? need : 0) && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", nm,
              what, (long long)nz, (long long)need);
    if (nz < 0 || nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2, "%s %s: not normalized on grid L2 (n %lld, "
              "e %lld, L2 %lld)", nm, what, (long long)nz, (long long)r.e, (long long)L2);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(nz) * 8) == 0, "%s %s: not deterministic", nm, what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    zero_results[p1] += nz == 0;
    logchk::value(p1, z, r, x, leps, need, what);
    ++by_class[p1][class_of(p1, x)];
}

big digits(size_t n, unsigned pattern) {
    big d(n);
    for (size_t i = 0; i < n; ++i) d[i] = pattern % 4 == 1 ? ~limb(0) : pattern % 4 == 2 ? 0 : R();
    if (pattern % 4 == 3 && n > 1) d[0] = 1;
    return d;
}

// the shapes left out, by reason: the result zero at that leps (need 0), past the S tier (the large gate's)
uint64_t skipped_zero, skipped_planned;
bool s_ok(bool p1, const fx &x, int64_t leps) {
    const int64_t nd = need_of(p1, x, leps);
    if (nd < 1) ++skipped_zero;
    if (nd > sbn4::core::fp::log_max_limbs) ++skipped_planned;
    return nd >= 1 && nd <= sbn4::core::fp::log_max_limbs;
}
int64_t top_of(bool p1, const fx &x) { return p1 ? sbn4::fp::log1p_top(x) : sbn4::fp::log_top(x); }

// x at k result limbs: class c (0 near 1 above, 1 near 1 below, 2 in [1/2, 2), 3 moderate exponents, 4 up to +-200
// limbs), length n, pattern
void case_k(bool p1, int64_t k, unsigned c, size_t n, unsigned pattern) {
    big d = digits(n + 8, pattern);
    int64_t e = 1;
    bool neg = false;
    const int64_t cl = int64_t(R.below(uint64_t(std::min<int64_t>(64 * k + 128, 4000))));   // a closeness in bits
    if (!p1) {
        switch (c) {
        case 0: {   // 1 + f, f < 2^-cl
            const int64_t q = cl / 64;
            d.assign(size_t(q) + n + 1, 0);
            for (size_t i = 0; i < n; ++i) d[i] = R();
            d[n - 1] = (R() | 1) >> (cl % 64);
            if (!d[n - 1]) d[n - 1] = 1;
            d.back() = 1;
            break;
        }
        case 1: {   // 1 - g: cl leading ones
            const int64_t q = cl / 64;
            d.assign(size_t(q) + n, ~limb(0));
            for (size_t i = 0; i < n; ++i) d[i] = R();
            d[n - 1] = ~(R() >> (cl % 64)) & ~limb(0);
            if (cl % 64 == 0) d[n - 1] = R() & ~(limb(1) << 63);   // not all ones below the q limbs
            if (q == 0) d[n - 1] |= limb(1) << 63;
            e = 0;
            break;
        }
        case 2: e = R.below(2) ? 1 : 0; d.resize(n); d[n - 1] = e ? 1 : (R() | (limb(1) << 63)); break;
        case 3: e = 1 - int64_t(R.below(17)) + 8; d.resize(n); d[n - 1] = R() >> R.below(64); break;
        default: {
            const int64_t em = k <= 64 ? 200 : 16;
            e = int64_t(R.below(uint64_t(2 * em + 1))) - em;
            d.resize(n);
            d[n - 1] = R() >> R.below(64);
            break;
        }
        }
    } else {
        neg = R.below(2);
        switch (c) {
        case 0: e = -int64_t(R.below(uint64_t(std::max<int64_t>(1, k + 4)))); d.resize(n); d[n - 1] = R() >> R.below(64); break;
        case 1: {   // near -1: x = -(1 - g), cl leading ones
            const int64_t q = cl / 64;
            d.assign(size_t(q) + n, ~limb(0));
            for (size_t i = 0; i < n; ++i) d[i] = R();
            d[n - 1] = ~(R() >> (cl % 64));
            if (cl % 64 == 0) d[n - 1] = R() & ~(limb(1) << 63);
            if (q == 0) d[n - 1] |= limb(1) << 63;
            e = 0;
            neg = true;
            break;
        }
        case 2: e = 0; d.resize(n); d[n - 1] = R() | (R.below(2) ? limb(1) << 63 : 0); break;
        case 3: e = 1 + int64_t(R.below(8)); d.resize(n); d[n - 1] = R() >> R.below(64); neg = false; break;
        default: e = 1 + int64_t(R.below(k <= 64 ? 200 : 16)); d.resize(n); d[n - 1] = R() >> R.below(64); neg = false; break;
        }
    }
    trim(d);
    if (d.empty()) return;
    const fx x{d.data(), e, uint64_t(d.size()) | (neg ? sbn4::fp::sign_bit : 0)};
    if (!(p1 ? sbn4::fp::log1p_domain(x) : sbn4::fp::log_domain(x))) return;
    const int64_t leps = 64 * (top_of(p1, x) - k) + 2 + int64_t(R.below(64));
    if (!s_ok(p1, x, leps)) return;
    one(p1, x, leps, "shape");
}

// x = prod_(i in S) (1 + 2^-i) 2^E (+- a unit at x's grid): the decisions' equal cases
void products(bool p1, int64_t k) {
    namespace tab = sbn4::core::fp::gen;
    for (int rep = 0; rep < (k <= 200 ? 6 : 2); ++rep) {
        const int64_t bits = 64 * (k + 4);
        big P = pow2(bits);
        int i = 1 + int(R.below(40));
        for (int t = 0; t < 4 && i <= tab::log1p2_count; ++t, i += 1 + int(R.below(60))) P = addb(P, shr(P, i));
        if (rep & 1) P = addb(P, big{1});
        if (rep & 2) P = subb(P, big{1});
        trim(P);
        // x = P 2^-bits, on limbs: P has bits + 2 bits
        const int64_t n = int64_t(P.size());
        const int64_t e = n - bits / 64;
        const fx x{P.data(), e + (rep >= 4 ? int64_t(R.below(5)) - 2 : 0), uint64_t(n)};
        if (p1 && !sbn4::fp::log1p_domain(x)) continue;
        const int64_t leps = 64 * (top_of(p1, x) - k) + 2 + int64_t(R.below(64));
        if (!s_ok(p1, x, leps)) continue;
        one(p1, x, leps, "products");
    }
}

// x = prod_(l <= L) (1 + d_l 2^-8l) 2^E exactly (+- a unit at x's grid), L = 1 .. 6: the table levels' digits at their
// boundaries (the binary64 estimate and the two exact checks), the digit 255
void level_products(bool p1, int64_t k) {
    for (int rep = 0; rep < 6; ++rep) {
        const int L = 1 + int(R.below(6));
        const int64_t bits = 64 * (k + 4) > 8 * 6 * 7 / 2 * 2 ? 64 * (k + 4) : 192;   // (>= the product's 168 bits)
        big P = pow2(bits);
        for (int l = 1; l <= L; ++l) {
            const limb d = R.below(4) == 0 ? 255 : R.below(256);
            P = addb(P, shr(mulb(P, big{d}), 8 * l));   // exact: bits >= 4 L (L + 1)
        }
        if (rep & 1) P = addb(P, big{1});
        if (rep & 2) P = subb(P, big{1});
        trim(P);
        const int64_t n = int64_t(P.size());
        const fx x{P.data(), n - bits / 64 + (rep >= 4 ? int64_t(R.below(3)) - 1 : 0), uint64_t(n)};
        if (p1 && !sbn4::fp::log1p_domain(x)) continue;
        const int64_t leps = 64 * (top_of(p1, x) - k) + 2 + int64_t(R.below(64));
        if (!s_ok(p1, x, leps)) continue;
        one(p1, x, leps, "level products");
    }
}

// 1 +- 2^-c (+- a unit) at the closeness classes: R's boundaries, the pre-factor (c = 1, 2, 3)
void closeness(bool p1, int64_t k) {
    static const int cs[] = {1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 319, 320, 321, 400};
    for (int c : cs) {
        if (c > 64 * k + 400) continue;
        if (k > 200 && c != 2 && c != 255 && c != 256 && c != 319 && c != 320 && c != 321) continue;   // (R's at k > 200)
        for (int side = 0; side < 2; ++side) {
            const int64_t q = c / 64;
            big d(size_t(q + 2 + R.below(3)), 0);
            limb *lo = d.data();
            if (!p1) {   // 1 + 2^-c (side 0) or 1 - 2^-c (side 1), a random tail below
                const size_t n = d.size();
                for (size_t i = 0; i + q + 1 < n; ++i) lo[i] = R.below(2) ? R() : 0;
                if (side == 0) {
                    d[n - 1] = 1;
                    const limb bit = limb(1) << (63 - c % 64);
                    d[n - 2 - size_t(q)] = (d[n - 2 - size_t(q)] & (bit - 1)) | bit;
                    const fx x{d.data(), 1, uint64_t(n)};
                    const int64_t leps = 64 * (top_of(false, x) - k) + 2 + int64_t(R.below(64));
                    if (s_ok(false, x, leps)) one(false, x, leps, "closeness above");
                } else {
                    big g = pow2(64 * int64_t(n) - c);   // 1 - 2^-c on n limbs (e = 0)
                    big one_ = pow2(64 * int64_t(n));
                    big v = subb(one_, g);
                    v.resize(n);
                    for (size_t i = 0; i + q + 1 < n; ++i) v[i] ^= R.below(2) ? R() : 0;
                    trim(v);
                    const fx x{v.data(), 0, uint64_t(v.size())};
                    if (v.size() != n) continue;
                    const int64_t leps = 64 * (top_of(false, x) - k) + 2 + int64_t(R.below(64));
                    if (s_ok(false, x, leps)) one(false, x, leps, "closeness below");
                }
            } else {   // x = +-2^-c (+ a tail)
                const size_t n = d.size();
                for (size_t i = 0; i + 1 < n; ++i) lo[i] = R.below(2) ? R() : 0;
                d[n - 1] = limb(1) << (63 - c % 64);
                const fx x{d.data(), -q, uint64_t(n) | (side ? sbn4::fp::sign_bit : 0)};
                const int64_t leps = 64 * (top_of(true, x) - k) + 2 + int64_t(R.below(64));
                if (s_ok(true, x, leps)) one(true, x, leps, side ? "closeness -" : "closeness +");
            }
        }
    }
}

using logchk::log2_ref;

// huge exponents: x1 = x0 B^m, log x1 - log x0 = 64 m log 2 (z0 checked by one(), on a grid 8 bits finer). log1p
// (p1): m > 0: log1p(x1) = log(x1) + log1p(1 / x1), the last below B^-m (one unit more); m < 0: x1 tiny, |log1p(x1)
// - x1| <= x1^2 (exp_ref.hpp sum_within)
void huge(int64_t k, bool p1) {
    for (int rep = 0; rep < 4; ++rep) {
        // (log1p: m > 0 at least k + 2, so that log1p(1 / x1) <= B^-m stays below a unit of the scale; m < 0 at most -2^20:
        // x1 tiny, its square far below 2^leps)
        int64_t m = rep == 0 ? int64_t(1) << 54 : rep == 1 ? -(int64_t(1) << 54) : int64_t(R.below(uint64_t(1) << 40)) - (int64_t(1) << 39);
        if (p1 && m > 0 && m < k + 2) m += k + 2;
        if (p1 && m < 0 && m > -(int64_t(1) << 20)) m -= int64_t(1) << 20;
        big d = digits(size_t(k) + 2, unsigned(R.below(4)));
        d.back() = R() | 1;
        if (p1 && m < 0) {   // tiny
            const fx x1{d.data(), 1 + m, uint64_t(d.size()) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            const int64_t leps = 64 * (sbn4::fp::log1p_top(x1) - k) + 2 + int64_t(R.below(64));
            if (!s_ok(true, x1, leps)) continue;
            const int64_t n1 = sbn4::fp::log1p_need(x1, leps), L2 = (leps - 2) >> 6;
            limb *z1 = place(out2, n1);
            const fxr r1 = sbn4::core::fp::log1p(z1, x1, leps);
            ++cases[1];
            std::vector<dyadic> terms{{big(x1.d, x1.d + d.size()), 64 * (x1.e - int64_t(d.size())), bool(x1.ns & sbn4::fp::sign_bit)}},
                errs{{big{1}, 128 * x1.e, false}};
            CHECK_MSG(sum_within(z1, sbn4::fp::len(r1.ns), r1.ns & sbn4::fp::sign_bit, 64 * L2, terms, errs, leps),
                      "log1p huge m %lld (tiny): |error| >= 2^%lld", (long long)m, (long long)leps);
            ++by_class[1][3];
            continue;
        }
        const fx x0{d.data(), 1, uint64_t(d.size())}, x1{d.data(), 1 + m, uint64_t(d.size())};
        const int64_t leps1 = 64 * (top_of(p1, x1) - k) + 2 + int64_t(R.below(64)), leps0 = leps1 - 8;
        if (!s_ok(p1, x1, leps1) || !s_ok(false, x0, leps0)) continue;
        one(false, x0, leps0, "huge base");
        const int64_t n0 = sbn4::fp::log_need(x0, leps0), n1 = need_of(p1, x1, leps1);
        limb *z0 = place(out1, n0), *z1 = place(out2, n1);
        const fxr r0 = sbn4::core::fp::log(z0, x0, leps0), r1 = call(p1, z1, x1, leps1);
        ++cases[p1];
        // |z1 - z0 - 64 m log 2| + 64 |m| err_L + 2^leps0 (+ a unit: log1p(1 / x1)) < 2^leps1 on the scale 2^-F
        const int64_t F = -leps0 + 72;
        int64_t units;
        const big L = log2_ref(F, units);
        const uint64_t am = uint64_t(m < 0 ? -m : m);
        big Lm = mulb(L, big{am * 64});
        const int64_t L20 = (leps0 - 2) >> 6, L21 = (leps1 - 2) >> 6;
        auto scaled = [&](const limb *zz, const fxr &r, int64_t L2x) {
            big v(zz, zz + sbn4::fp::len(r.ns));
            trim(v);
            return shl(v, 64 * L2x + F);
        };
        const big Z0 = scaled(z0, r0, L20), Z1 = scaled(z1, r1, L21);
        // V = Z1 - Z0 - sign(m) Lm (signed arithmetic on (neg, mag))
        auto sadd = [](big a, bool an, big b, bool bn, bool &rn) {
            if (an == bn) { rn = an; return addb(a, b); }
            if (cmpb(a, b) >= 0) { rn = an; return subb(a, b); }
            rn = bn;
            return subb(b, a);
        };
        bool n1s = r1.ns & sbn4::fp::sign_bit, n0s = !(r0.ns & sbn4::fp::sign_bit), vn;
        big V = sadd(Z1, n1s, Z0, n0s, vn);
        V = sadd(V, vn, Lm, m >= 0, vn);
        const big tot = addb(addb(V, mulb(big{limb(units)}, big{am * 64 + 1})), addb(pow2(leps0 + F), big{p1 ? 1u : 0u}));
        CHECK_MSG(cmpb(tot, pow2(leps1 + F)) < 0, "%s huge k %lld m %lld: |error| >= 2^%lld", p1 ? "log1p" : "log", (long long)k,
                  (long long)m, (long long)leps1);
        if (m >= (int64_t(1) << 40) || m <= -(int64_t(1) << 40)) ++by_class[p1][3];
    }
}

// The exec entries (api/fp.hpp, plan/flog.hpp): the S kernel's bits to 511 limbs, the plan's at 512; outside the domain
// unsupported (domain), z and out untouched then
void api_calls() {
    big d = digits(520, 0);
    d.back() = 7;
    for (int p1 = 0; p1 < 2; ++p1)
        for (int64_t k : {int64_t(1), int64_t(200), int64_t(201), int64_t(511), int64_t(512)}) {
            const fx x{d.data() + (520 - (k + 2)), 1, uint64_t(k) + 2};
            const int64_t leps = 64 * (top_of(p1, x) - k) + 2;
            limb *z = out1.data(), *z2 = out2.data();
            for (int64_t i = 0; i < 600; ++i) z[i] = z2[i] = canary;
            fxr r{}, r2{7, 7};
            const sbn4::status st = p1 ? sbn4::fp::log1p(reg.exec(), r2, z2, x, leps) : sbn4::fp::log(reg.exec(), r2, z2, x, leps);
            if (k <= sbn4::core::fp::log_max_limbs) {
                r = call(p1, z, x, leps);
                CHECK(st.ok() && r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(sbn4::fp::len(r.ns)) * 8) == 0);
            } else {   // (the plan above: tests/gate/fp_log_large_gate.cpp)
                CHECK(st.ok());
                if (st.ok()) logchk::check(p1 != 0, z2, r2, x, leps, "the plan at 512");
            }
        }
    const fx xn{d.data(), 1, 3 | sbn4::fp::sign_bit};   // log: x < 0; log1p: x <= -1
    for (int p1 = 0; p1 < 2; ++p1) {
        fxr r{7, 7};
        out2.data()[0] = canary;
        const sbn4::status st = p1 ? sbn4::fp::log1p(reg.exec(), r, out2.data(), xn, -64) : sbn4::fp::log(reg.exec(), r, out2.data(), xn, -64);
        CHECK(st.c == sbn4::code::unsupported && st.about == sbn4::subject::domain && r.e == 7 && out2.data()[0] == canary);
    }
    static const limb mone[1] = {1};
    const fx m1{mone, 1, 1 | sbn4::fp::sign_bit};   // log1p(-1)
    fxr r{7, 7};
    CHECK(sbn4::fp::log1p(reg.exec(), r, out2.data(), m1, -64).about == sbn4::subject::domain);
}

void stack_and_allocation() {
    big d = digits(600, 0);
    for (int p1 = 0; p1 < 2; ++p1)
        for (int64_t k : {int64_t(1), int64_t(3), int64_t(12), int64_t(13), int64_t(24), int64_t(25), int64_t(71),
                          int64_t(72), int64_t(73), int64_t(256), int64_t(511)}) {
            d[size_t(k) + 1] = 5;
            const fx x{d.data(), 1, uint64_t(k) + 2};
            const int64_t leps = 64 * (top_of(p1, x) - k) + 2;
            limb *z = out1.data();
            allocation_watch_start();
            call(p1, z, x, leps);
            CHECK(allocation_watch_stop() == 0);
            if (gate::asan || gate::tsan) continue;
            const size_t bound = (p1 ? sbn4::spec::fp_log1p.stack_const : sbn4::spec::fp_log.stack_const) +
                                 sbn4::core::fp::log_stack_bytes(k);
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t p = gate::on_guarded_stack(bound, [&] { call(p1, z, x, leps); });
            CHECK_MSG(p - base <= bound, "%s k %lld: stack %zu > %zu", p1 ? "log1p" : "log", (long long)k, p - base, bound);
            if (!p1 && (k == 12 || k == 72 || k == 511))
                std::printf("fp_log_gate: k %lld stack %zu B (bound %zu)\n", (long long)k, p - base, bound);
        }
#if SBN4_CHECKED
    const fx x{d.data(), 1, 600};
    CHECK(gate::dies([&] { sbn4::core::fp::log(out1.data(), x, 64 * (1 - 600) + 2); }));   // k > 511 (contract 03)
    const fx xn{d.data(), 1, 3 | sbn4::fp::sign_bit};
    CHECK(gate::dies([&] { sbn4::core::fp::log(out1.data(), xn, -64); }));     // x < 0
    CHECK(gate::dies([&] { sbn4::core::fp::log1p(out1.data(), xn, -64); }));   // x <= -1
#endif
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;   // (checked: about 2.7 times slower)
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 24; ++k) ks.push_back(k);
    for (int i = 74; i <= 144; ++i) {   // 1/16 octave from 24 to 511
        const int64_t k = std::min<int64_t>(511, int64_t(std::exp2(double(i) / 16.0) + 0.5));
        if (k > ks.back()) ks.push_back(k);
    }
    double band[2][5] = {};
    for (int p1 = 0; p1 < 2; ++p1)
        for (const int64_t &k : ks) {
            const double tk0 = gate::seconds();
            if (slow && k > 24 && k % (gate::tsan ? 8 : 4)) continue;   // (TSan: about 3 times ASan's time)
            // every class at every k to 200; above, two a point, rotated (three neighbouring points: all five)
            const unsigned reps = k <= 12 ? (slow ? 25 : 50) : k <= 72 ? 10 : k <= 200 ? 5 : 2;
            const unsigned ki = unsigned(&k - ks.data());
            for (unsigned i = 0; i < reps; ++i) {
                const size_t lens[] = {1, 2, size_t(k), size_t(k) + 2, 1 + R.below(size_t(k) + 3), 2 * size_t(k) + 1, 3 * size_t(k)};
                case_k(p1, k, (i + 2 * ki) % 5, lens[R.below(7)], unsigned(R.below(4)));
            }
            if (k <= 24 || k % 3 == 0 || k == 511) products(p1, k);
            if (k <= 33) level_products(p1, k);
            if (k <= 12 || k == 16 || k == 64 || k == 128 || k == 256 || k == 511) closeness(p1, k);
            band[p1][k <= 12 ? 0 : k <= 72 ? 1 : k <= 200 ? 2 : k < 511 ? 3 : 4] += gate::seconds() - tk0;
        }
    if (std::getenv("LOGGATE_TIMES"))
        for (int p1 = 0; p1 < 2; ++p1)
            std::printf("%s: <=12 %.2f, 13..72 %.2f, 73..200 %.2f, 201..510 %.2f, 511 %.2f s\n", p1 ? "log1p" : "log", band[p1][0],
                        band[p1][1], band[p1][2], band[p1][3], band[p1][4]);
    const double th = gate::seconds();
    for (int64_t k : {1, 2, 5, 20, 100, 300, 511})
        for (bool p1 : {false, true}) huge(k, p1);
    api_calls();
    if (std::getenv("LOGGATE_TIMES")) std::printf("huge %.2f s\n", gate::seconds() - th);
    stack_and_allocation();
    std::printf("fp_log_gate: log %llu cases (%llu zero, worst |error| / 2^leps %.3f), log1p %llu (%llu zero, %llu tiny, "
                "worst %.3f), %llu on the interval check; by x (near 1, |e| <= 1, e to 200, huge): log %llu %llu %llu %llu, "
                "log1p %llu %llu %llu %llu; left out: %llu zero results, %llu past the S tier; %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)zero_results[0], logchk::worst[0], (unsigned long long)cases[1],
                (unsigned long long)zero_results[1], (unsigned long long)tiny_cases, logchk::worst[1],
                (unsigned long long)logchk::wide_cases, (unsigned long long)by_class[0][0], (unsigned long long)by_class[0][1],
                (unsigned long long)by_class[0][2], (unsigned long long)by_class[0][3], (unsigned long long)by_class[1][0],
                (unsigned long long)by_class[1][1], (unsigned long long)by_class[1][2], (unsigned long long)by_class[1][3],
                (unsigned long long)skipped_zero, (unsigned long long)skipped_planned, gate::seconds() - t0);
    for (int p1 = 0; p1 < 2; ++p1)
        for (uint64_t c : by_class[p1]) CHECK(c > 0);
    return gate::finish("fp_log_gate");
}
