// SPDX-License-Identifier: LGPL-3.0-or-later
// p(n) by the Hardy-Ramanujan-Rademacher series (partitions/pn.hpp; docs/design/partitions.md, docs/proofs/partitions.md).
#include "partitions/pn.hpp"
#include "partitions/cospi.hpp"
#include "partitions/fixed.hpp"
#include "partitions/pn_double.hpp"
#include "api/fp.hpp"
#include "common/check.hpp"
#include "gen/entries.hpp"
#include "core/word.hpp"
#include "nt/hrr.hpp"
#include "nt/poly_sieve.hpp"
#include "plan/fexp.hpp"
#include "plan/fp.hpp"
#include "plan/fpow.hpp"
#include "plan/ftrig.hpp"
#include "series/constant.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <ctime>
#if defined(PN_SWITCHES)
#include <cstdlib>
#endif

namespace sbn4::partitions {

namespace {

using namespace detail;
constexpr double ln2 = 0.69314718055994530942;
constexpr size_t cdiv64(int64_t b) noexcept { return b <= 0 ? 0 : size_t((b + 63) / 64); }

// ---------------------------------------------------------------------------------------------------------------
// The plan's numbers (docs/proofs/partitions.md 1, 3)

// Rademacher's bound (Johansson 2012 eq. 1.8; constants rounded up): A / sqrt N + B sqrt(N / (n - 1)) sinh(c sqrt n / N),
// A = 44 pi^2 / (225 sqrt 3), B = pi sqrt 2 / 75, c = pi sqrt(2 / 3)
double rademacher(double n, double N) noexcept {
    const double A = 1.1143183348516376904 + 1e-12, B = 0.0592384391754448833 + 1e-12, c = 2.5650996603237281911 + 1e-12;
    const double z = c * std::sqrt(n) / N;
    const double lsinh = z > 20 ? z - ln2 : std::log(std::sinh(z));
    const double second = std::exp(std::log(B) + 0.5 * (std::log(N) - std::log(n - 1)) + lsinh);
    return A / std::sqrt(N) + second;
}
// the smallest N with the bound at most 0.24 (the bound decreases in N)
uint64_t terms_for(double n) noexcept {
    uint64_t lo = 1, hi = uint64_t(1) << 62;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (rademacher(n, double(mid)) <= 0.24) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

struct numbers {
    double nd, Cd, log2g[2][2];   // n, C, log2 G[r3][r2] (G = 4 sqrt(3^r3 / 2^r2) / (24 n - 1)), rounded up
};
numbers numbers_of(u128 n) noexcept {
    numbers v;
    v.nd = double(n);
    const double m = 24.0 * v.nd - 1.0;
    v.Cd = 3.14159265358979323846 * std::sqrt(m) / 6.0;
    for (int r3 = 0; r3 < 2; ++r3)
        for (int r2 = 0; r2 < 2; ++r2) v.log2g[r3][r2] = 2.0 + 0.5 * (r3 ? std::log2(3.0) : 0.0) - 0.5 * r2 - std::log2(m) + 1e-6;
    return v;
}
// log2 of a term's bound M e^X (M = 2^twos G, X = C / k), rounded up with 2 bits to spare
double log2_bound(const numbers &v, uint64_t k, unsigned twos, unsigned r3, unsigned r2) noexcept {
    return double(twos) + v.log2g[r3][r2] + v.Cd / double(k) / ln2 + 2.0;
}
// the work limbs of term k (any twos, r3, r2): a bound on its values' limbs at the term's grid
int64_t work_limbs(const numbers &v, uint64_t k, int64_t e) noexcept {
    const double L = log2_bound(v, k, 16, 1, 0);
    return int64_t((L + double(e) + 80.0 + v.Cd / double(k) / ln2) / 64.0) + 2;
}

// the phase B term's shapes (proofs 4b): all from k, its A_k(n)'s twos, r3, r2, count and the plan
struct bigshape {
    int64_t L, rho, lE, ehi;
    size_t fx, nef, fw, fc, fq;
};
bigshape big_shape(const numbers &v, int64_t T, uint64_t k, unsigned twos, unsigned r3, unsigned r2, unsigned count) noexcept {
    bigshape h;
    h.L = int64_t(std::ceil(log2_bound(v, k, twos, r3, r2)));
    h.rho = h.L - T + 8;
    h.lE = T - int64_t(std::ceil(double(twos) + v.log2g[r3][r2])) - 6;
    h.ehi = int64_t(std::floor(v.Cd / double(k) * (1 + 1e-9) / (64 * ln2))) + 1;
    const int64_t lk = 64 - __builtin_clzll(k);
    int64_t lm = 0;
    while ((int64_t(1) << lm) < int64_t(count) + 1) ++lm;
    h.fx = cdiv64(h.rho + 8) + 1;
    h.nef = cdiv64(h.rho) + 3;
    h.fw = cdiv64(h.rho + 4 + lk) + 1;
    h.fc = cdiv64(h.rho + 4 + lm) + 1;
    h.fq = cdiv64(h.rho + 80) + 1;
    return h;
}

constexpr int64_t floor_div64(int64_t a) noexcept { return a >> 6; }

// x truncated to its limbs at grid >= floor((leps - 1) / 64): error < 2^(leps - 1)
fx trunc(const fx &x, int64_t leps) noexcept {
    const int64_t n = fp::len(x.ns), g = floor_div64(leps - 1), keep = x.e - g;
    if (keep >= n) return x;
    SBN4_REQUIRE(keep >= 1, "pn: a shared value truncated to nothing");
    return fx{x.d + (n - keep), x.e, (x.ns & fp::sign_bit) | uint64_t(keep)};
}

// ---------------------------------------------------------------------------------------------------------------
// Integers: round(D 2^s) into a buffer, accumulators

// r = round(D 2^sh) for D = d[0 .. n) (half up); returns its limbs (room: n + max(sh, 0) / 64 + 2)
uint64_t round_shift(limb *r, const limb *d, int64_t n, int64_t sh) noexcept {
    while (n && !d[n - 1]) --n;
    if (!n) return 0;
    if (sh >= 0) {
        const int64_t q = sh >> 6, b = sh & 63;
        for (int64_t i = 0; i < q; ++i) r[i] = 0;
        limb carry = 0;
        for (int64_t i = 0; i < n; ++i) {
            r[q + i] = (d[i] << b) | carry;
            carry = b ? d[i] >> (64 - b) : 0;
        }
        r[q + n] = carry;
        return uint64_t(q + n + 1);
    }
    const int64_t drop = -sh, q = drop >> 6, b = drop & 63;
    if (q >= n) {   // D 2^sh < 1: rounds to 1 when its top bit is the half
        r[0] = q == n && b == 0 && (d[n - 1] >> 63) ? 1 : 0;
        return 1;
    }
    const int64_t hb = drop - 1;
    const bool up = (d[hb >> 6] >> (hb & 63)) & 1;
    const int64_t m = n - q;
    for (int64_t i = 0; i < m; ++i) {
        const limb lo = d[q + i] >> b, hi = (b && q + i + 1 < n) ? d[q + i + 1] << (64 - b) : 0;
        r[i] = lo | hi;
    }
    r[m] = 0;
    if (up)
        for (int64_t i = 0; i <= m; ++i)
            if (++r[i]) break;
    return uint64_t(m + 1);
}
// round(|t| 2^s) of an fp value
uint64_t round_scaled(limb *r, const fx &t, int64_t s) noexcept {
    const int64_t n = fp::len(t.ns);
    return n ? round_shift(r, t.d, n, 64 * (t.e - n) + s) : 0;
}

void acc_add(limb *acc, uint64_t acc_limbs, const limb *a, uint64_t n) noexcept {
    while (n && !a[n - 1]) --n;
    if (!n) return;
    SBN4_REQUIRE(n < acc_limbs, "pn: a term within its accumulator");
    limb c = core::add_n(acc, acc, a, n);
    for (uint64_t i = n; c && i < acc_limbs; ++i) c = ++acc[i] == 0;
    SBN4_REQUIRE(!c, "pn: an accumulator without overflow");
}

uint64_t now_ns() noexcept {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}

// k's factorization by trial division
nt::hrr_factors factor_small(uint64_t k) noexcept {
    nt::hrr_factors f;
    for (uint64_t p = 2; p * p <= k; p += p == 2 ? 1 : 2)
        if (k % p == 0) {
            unsigned c = 0;
            while (k % p == 0) k /= p, ++c;
            f.p[f.count] = p, f.e[f.count++] = uint8_t(c);
        }
    if (k > 1) f.p[f.count] = k, f.e[f.count++] = 1;
    return f;
}

// the small n: Euler's pentagonal recurrence in 128-bit integers (p(1000) < 2^105)
u128 small_p(uint64_t n, u128 *tab) noexcept {
    tab[0] = 1;
    for (uint64_t m = 1; m <= n; ++m) {
        __int128 s = 0;
        for (uint64_t j = 1;; ++j) {
            const uint64_t g1 = j * (3 * j - 1) / 2, g2 = j * (3 * j + 1) / 2;
            if (g1 > m) break;
            const __int128 t = __int128(tab[m - g1]) + (g2 <= m ? __int128(tab[m - g2]) : 0);
            s += (j & 1) ? t : -t;
        }
        tab[m] = u128(s);
    }
    return tab[n];
}

void must(const status &s) noexcept {
    SBN4_REQUIRE(s.ok(), "pn: an fp call within the planned frame");
    (void)s;
}

// ---------------------------------------------------------------------------------------------------------------
// The shared values (phase A, fixed point: proofs 3)

struct shared {
    numbers v;
    u128 n;
    limb m24[2];   // 24 n - 1
    int64_t e, T;
    limb *C, *Ci, *pi, *R3, *R2, *Gs[2][2];   // 1 + fc, fci, 1 + fpk, 1 + fr, 1 + fr, fqs limbs
    size_t fc, fci, fpk, fr, fqs;
    fx E1{nullptr, 0, 0};
    fx mfx() const noexcept { return fx{m24, m24[1] ? 2 : 1, uint64_t(m24[1] ? 2 : 1)}; }
    // (a metering pass has no values: the views are shapes then)
    fx C_fx() const noexcept { return C ? view(C, 1 + fc, 1) : fx{nullptr, 1, uint64_t(1 + fc)}; }
    fx Ci_fx() const noexcept { return Ci ? view(Ci, fci, 0) : fx{nullptr, 0, uint64_t(fci)}; }
    fx pi_fx() const noexcept { return pi ? view(pi, 1 + fpk, 1) : fx{nullptr, 1, uint64_t(1 + fpk)}; }
};

// exp's result limbs for x = C / k (x.e = 1) at leps: the largest over x's top limb floor(Cd / k) - 1 .. + 1
int64_t exp_need_max(double xd, int64_t leps) noexcept {
    int64_t k = 0;
    const double t0 = std::floor(xd);
    for (double t = t0 - 1; t <= t0 + 1; t += 1) {
        if (t < 1) continue;
        limb tw = limb(t);
        k = std::max(k, fp::exp_need(fx{&tw, 1, 1}, leps));
    }
    return k;
}
uint64_t exp_frame(int64_t k, unsigned threads) noexcept {
    if (k <= plan::fp_inline_max) return 0;
    plan::mul_limits ml;
    ml.threads = threads;
    plan::fp_exp_plan ep;
    return plan::fp_exp_query(k, false, ml, ep).ok() ? ep.frame_bytes : UINT64_MAX / 4;
}

// A mid term's exp, root and trig calls run at class limbs (docs/proofs/partitions.md 6c): k itself to 64 limbs, above
// it the smallest of sixteen steps per octave, ceil(2^o 2^(j / 16)) (j = 0 .. 16), at or above k; more limbs give a
// finer grid, so each call stays within its bound, and the plans of the classes bound every mid term's frame
constexpr uint64_t class_steps[16] = {4294967296u, 4482910208u, 4679089987u, 4883835055u, 5097496064u, 5320434964u,
                                      5553042631u, 5795719296u, 6048888998u, 6312996151u, 6588531124u, 6876018893u,
                                      7176021029u, 7489140010u, 7816017866u, 8157338131u};   // ceil(2^32 2^(j / 16))
int64_t class_up(int64_t k) noexcept {
    if (k <= 64) return k;
    const int o = 63 - __builtin_clzll(uint64_t(k));
    for (const uint64_t m : class_steps) {
        const int64_t c = int64_t(((u128(m) << o) + 0xffffffffu) >> 32);
        if (c >= k) return c;
    }
    return int64_t(1) << (o + 1);
}

template <bool M> bool phase_a(ctx<M> &c, shared &S, const pn_plan &p, unsigned width) noexcept {
    // the kept values (rewound only at the run's end): C and pi's kept part first, exp(C) right after them (only they and
    // its result live through its frame, the run's largest), then the rest
    S.C = c.take(1 + S.fc);
    S.pi = c.take(1 + S.fpk);
    plan::mul_limits ml;
    ml.threads = width;
    // C = pi sqrt(24 n - 1) / 6 (one integer limb, fc fraction limbs), pi's kept part
    {
        const auto m = c.save();
        series::series_limits sl;
        sl.threads = width;
        series::series_switches sw;
        // pi's plan (62 KB): in the frame for the run, on the machine stack for the meter (the query's)
        series::constant_plan *cpp = reinterpret_cast<series::constant_plan *>(c.take(sizeof(series::constant_plan) / 8 + 1));
        series::constant_plan meter_plan;
        series::constant_plan &cp = M ? meter_plan : *cpp;
        if constexpr (M) (void)cpp;
        if (!series::constant_query(series::constant_id::pi, -64 * int64_t(S.fc + 2), sl, sw, cp).ok()) return false;
        limb *zp = c.take(size_t(cp.limbs));
        fx pi{zp, 0, 0};
        if constexpr (M) c.sub(cp.frame_bytes);
        else {
            const fxr r = series::constant_execute(cp, c.e, zp);
            pi = fx{zp, r.e, r.ns};
        }
        const fx mf = S.mfx();
        const int64_t ls = -64 * int64_t(S.fc + 2) - 8, ks = fp::sqrt_need(mf, ls);
        limb *zs = c.take(size_t(ks) + 1);
        fx s{zs, 0, 0};
        if constexpr (M) {
            if (ks > plan::fp_inline_max) {
                plan::fp_plan fq;
                if (!plan::fp_sqrt_query(ks, fp::len(mf.ns), ml, fq).ok()) return false;
                c.sub(fq.frame_bytes);
            }
        } else {
            fxr r;
            must(fp::sqrt(c.e, r, zs, mf, ls));
            s = fx{zs, r.e, r.ns};
        }
        const size_t w = S.fc + 2;   // one integer limb, fc + 1 fraction limbs
        limb *pf = c.take(w), *sf = c.take(w), *pr = c.take(2 * w), *q6 = c.take(2 * w);
        if constexpr (!M) {
            align_copy(pf, w, 1, pi);
            align_copy(sf, w, 1, s);
        }
        c.mul(pr, pf, w, sf, w);
        if constexpr (!M) {
            div_word(q6, pr, 2 * w, 6);
            std::memcpy(S.C, q6 + (S.fc + 2), (1 + S.fc) * 8);   // weights B^(-fc) .. B^0 of B^(-2(fc+1)) units
            std::memcpy(S.pi, pf + (S.fc + 1 - S.fpk), (1 + S.fpk) * 8);
        }
        c.rewind(m);
    }
    // exp(C) for the roots (its plan within what the takes leave of the query's limit: the exp's ladder)
    if (p.root_max) {
        const int64_t kE = exp_need_max(S.v.Cd, p.leps_e1);
        limb *zE = c.take(size_t(kE) + 1);
        if constexpr (M) {
            limb t = limb(std::floor(S.v.Cd));
            uint64_t f = 0;
            for (const int64_t kk : {kE, fp::exp_need(fx{&t, 1, 1}, p.leps_e1)}) {
                if (kk <= plan::fp_inline_max) continue;
                plan::fp_exp_plan ep;
                const status st = plan::fp_exp_query(kk, false, plan::mul_limits{c.left(), width}, ep);
                if (st.ok()) f = std::max(f, ep.frame_bytes);
                else if (st.c == code::insufficient) f = std::max(f, st.needed);
                else return false;
            }
            c.sub(f);
            S.E1 = fx{nullptr, int64_t(kE), uint64_t(kE)};   // the shape: e at most kE limbs above the grid
        } else {
            fxr r;
            must(fp::exp(c.e, r, zE, S.C_fx(), p.leps_e1));
            S.E1 = fx{zE, r.e, r.ns};
        }
    }
    S.Ci = c.take(S.fci);
    S.R3 = c.take(1 + S.fr);
    S.R2 = c.take(1 + S.fr);
    for (auto &row : S.Gs)
        for (auto &g : row) g = c.take(S.fqs);
    // 1 / C (fci fraction limbs)
    {
        const auto m = c.save();
        limb top = 81;   // a shape for the meter: C's top limb is floor(C) >= 81
        const fx cf = M ? fx{&top, 1, uint64_t(1 + S.fc)} : S.C_fx();
        const int64_t li = -64 * int64_t(S.fci) - 8, ki = fp::inv_need(cf, li);
        limb *zi = c.take(size_t(ki) + 1);
        if constexpr (M) {
            if (ki > plan::fp_inline_max) {
                plan::fp_plan fq;
                if (!plan::fp_inv_query(ki, int64_t(1 + S.fc), ml, fq).ok()) return false;
                c.sub(fq.frame_bytes);
            }
        } else {
            fxr r;
            must(fp::inv(c.e, r, zi, cf, li));
            align_copy(S.Ci, S.fci, 0, fx{zi, r.e, r.ns});
        }
        c.rewind(m);
    }
    // sqrt 3, sqrt 2 (one integer limb, fr fraction limbs)
    for (int j = 0; j < 2; ++j) {
        const auto m = c.save();
        static const limb three = 3, two = 2;
        const fx a{j ? &two : &three, 1, 1};
        const int64_t lr = -64 * int64_t(S.fr) - 8, kr = fp::sqrt_need(a, lr);
        limb *zr = c.take(size_t(kr) + 1);
        if constexpr (M) {
            if (kr > plan::fp_inline_max) {
                plan::fp_plan fq;
                if (!plan::fp_sqrt_query(kr, 1, ml, fq).ok()) return false;
                c.sub(fq.frame_bytes);
            }
        } else {
            fxr r;
            must(fp::sqrt(c.e, r, zr, a, lr));
            align_copy(j ? S.R2 : S.R3, 1 + S.fr, 1, fx{zr, r.e, r.ns});
        }
        c.rewind(m);
    }
    // phase C's prefactors q R (q = 4 / (24 n - 1); R = 1, sqrt 3, sqrt 2, sqrt 6), fqs fraction limbs
    {
        const auto m = c.save();
        const size_t f = S.fqs, w = f + 1;
        limb *q = c.take(w), *r6 = c.take(2 * w), *pr = c.take(2 * w);
        SBN4_REQUIRE(f <= S.fr, "pn: the prefactors' window within sqrt 3's limbs");
        const limb *r3 = S.R3 + (S.fr - f), *r2 = S.R2 + (S.fr - f);   // top 1 + f limbs
        if constexpr (!M) {
            limb rem[2] = {0, 0};
            static const limb four = 4;
            core::div_short(q, rem, &four, 1, f, S.m24, S.m24[1] ? 2 : 1);   // floor(4 B^f / m): f + 1 limbs
            std::memcpy(S.Gs[0][0], q, f * 8);
        }
        c.mul(r6, r3, w, r2, w);   // sqrt 6 at [f, 2f + 1)
        c.mul(pr, q, w, r3, w);
        if constexpr (!M) std::memcpy(S.Gs[1][0], pr + f, f * 8);
        c.mul(pr, q, w, r2, w);
        if constexpr (!M) std::memcpy(S.Gs[0][1], pr + f, f * 8);
        c.mul(pr, q, w, r6 + f, w);
        if constexpr (!M) std::memcpy(S.Gs[1][1], pr + f, f * 8);
        c.rewind(m);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Phase B: one large term in fixed point (proofs 4b)

// acc_limbs: the accumulators' (phase B's, or a rank's for a mid term); hb (a mid bound's meter): the shapes to take
template <bool M> bool big_term(ctx<M> &c, const shared &S, const pn_plan &p, uint64_t k, const nt::hrr_value &hv,
                                limb *pos, limb *neg, uint64_t acc_limbs, const bigshape *hb = nullptr) noexcept {
    const bigshape h = hb ? *hb : big_shape(S.v, p.T, k, hv.twos, hv.r3, hv.r2, hv.count);
    const unsigned width = c.threads;
    plan::mul_limits ml;
    ml.threads = width;
    const auto m0 = c.save();
    limb *Z = c.take(h.nef);
    {
        const auto m1 = c.save();
        limb *E = c.take(h.nef), *W = c.take(h.fw), *Wt = c.take(h.fw + 1);
        {
            const auto m2 = c.save();
            const int64_t lE = h.lE - 1;
            if (k <= p.root_max && k == 1) {
                if constexpr (!M) align_copy(E, h.nef, h.ehi, S.E1);
            } else if (k <= p.root_max) {
                // E = exp(C)^(1/k): exp(C)'s error enters divided by k exp(C) / E_k (proofs 4.(b))
                const int64_t lk = 64 - __builtin_clzll(k);
                const int64_t gap = int64_t(std::floor(S.v.Cd / ln2 * (1.0 - 1.0 / double(k)))) - 1 + lk - 1;
                const int64_t lt = lE - 1 + gap;
                // E1's exponent: its top, or one less (the top limb stripped); the root's limbs follow it
                int64_t kr = 0;
                fx E1t{nullptr, 0, 0};
                if constexpr (M) {
                    const int64_t e1 = exp_need_max(S.v.Cd, p.leps_e1) + ((p.leps_e1 - 2) >> 6);   // its top bound
                    for (int64_t d = 0; d < 2; ++d) kr = std::max(kr, fp::root_need(fx{nullptr, e1 - d, 1}, k, lE));
                } else {
                    E1t = trunc(S.E1, lt);
                    kr = fp::root_need(E1t, k, lE);
                }
                limb *zE = c.take(size_t(c.mid ? class_up(kr) : kr) + 1);
                if constexpr (M) {
                    if (c.mid) c.sub(c.mid->sub_max);
                    else
                        for (int64_t kk = std::max<int64_t>(kr - 1, 1); kk <= kr; ++kk) {
                            plan::fp_root_plan rp;
                            if (!plan::fp_root_query(kk, k, ml, rp).ok()) return false;
                            c.sub(rp.frame_bytes);
                        }
                } else if (c.mid) {   // (at its class limbs, on the rank)
                    plan::fp_root_plan rp;
                    must(plan::fp_root_query(class_up(fp::root_need(E1t, k, lE)), k, plan::mul_limits{0, 1}, rp));
                    const fxr r = plan::fp_root_execute(rp, c.e, zE, E1t);
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                } else {
                    fxr r;
                    must(fp::root(c.e, r, zE, E1t, k, lE));
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                }
            } else {
                // x = C / k (one integer limb, fx fraction limbs), E = exp(x)
                limb *X = c.take(h.fx + 1);
                SBN4_REQUIRE(h.fx <= S.fc, "pn: x's window within C's limbs");
                if constexpr (!M) div_word(X, S.C + (S.fc - h.fx), h.fx + 1, k);
                const int64_t kx = exp_need_max(S.v.Cd / double(k), lE);
                limb *zE = c.take(size_t(c.mid ? class_up(kx) : kx) + 1);
                if constexpr (M) {
                    if (c.mid) {
                        c.sub(c.mid->sub_max);
                    } else {
                        limb t = limb(std::floor(S.v.Cd / double(k)));
                        uint64_t f = 0;
                        int64_t seen[3] = {-1, -1, -1};   // (x's top limb t - 1 .. t + 1: their limbs, each once)
                        for (limb d = 0; d < 3; ++d) {
                            limb tt = t + d - 1;
                            if (!tt) continue;
                            const int64_t kk = fp::exp_need(fx{&tt, 1, 1}, lE);
                            if (kk != seen[0] && kk != seen[1]) f = std::max(f, exp_frame(kk, width));
                            seen[d] = kk;
                        }
                        c.sub(f);
                    }
                } else if (c.mid) {   // (at its class limbs, on the rank)
                    const fx xv = view(X, h.fx + 1, 1);
                    plan::fp_exp_plan ep;
                    must(plan::fp_exp_query(class_up(fp::exp_need(xv, lE)), false, plan::mul_limits{0, 1}, ep));
                    const fxr r = plan::fp_exp_execute(ep, c.e, zE, xv);
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                } else {
                    fxr r;
                    must(fp::exp(c.e, r, zE, view(X, h.fx + 1, 1), lE));
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                }
            }
            c.rewind(m2);
        }
        // W = 1 - k (1 / C) (fw fraction limbs)
        if constexpr (!M) {
            SBN4_REQUIRE(h.fw <= S.fci, "pn: w's window within 1 / C's limbs");
            const limb carry = core::mul_1(Wt, S.Ci + (S.fci - h.fw), h.fw, k);
            SBN4_REQUIRE(!carry, "pn: k / C < 1");
            (void)carry;
            for (size_t i = 0; i < h.fw; ++i) W[i] = ~Wt[i];
            core::add_1(W, h.fw, 1);   // B^fw - Wt (0 < Wt < B^fw)
        }
        // V = E W: the top nef limbs (scale B^(ehi - nef))
        limb *pv = c.take(h.nef + h.fw);
        c.mul(pv, E, h.nef, W, h.fw);
        const limb *V = pv + h.fw;
        if (hv.count) {
            // P = prod cos (fc fraction limbs)
            limb *P = c.take(h.fc), *cb = c.take(h.fc), *pp = c.take(2 * h.fc);
            for (unsigned i = 0; i < hv.count; ++i) {
                const uint64_t a = hv.angle[i].num, b = hv.angle[i].den;
                // (b <= 12 k <= 12 N < 2^40 for n <= pn_n_max: the fp trig only below cospi's switch, fc < 1024)
                SBN4_REQUIRE(b < (uint64_t(1) << 40), "pn: an angle's denominator below 2^40");
                if (int64_t(h.fc) >= cospi_min_limbs(b)) {
                    cospi_run<M>(c, cb, h.fc, S.pi_fx(), a, b);
                } else {
                    // theta = pi a / b (or pi (b - 2a) / 2b for the sine), fc + 1 fraction limbs; the fp cosine
                    const bool use_cos = 4 * a <= b;
                    const limb nw = use_cos ? a : b - 2 * a, dw = use_cos ? b : 2 * b;
                    const auto mt = c.save();
                    const size_t w = h.fc + 2;
                    limb *t1 = c.take(w + 1), *th = c.take(w + 1);
                    const int64_t lc = -64 * int64_t(h.fc) - 4;
                    // theta < 1: e = 0 and its top limb nonzero (theta >= pi / 2b > 2^-42)
                    const int64_t kc = -((lc - 2) >> 6);
                    limb *zc = c.take(size_t(c.mid ? class_up(kc) : kc) + 1);
                    if constexpr (M) {
                        if (c.mid) {
                            if (class_up(kc) > plan::fp_inline_max) c.sub(c.mid->sub_max);
                        } else if (kc > plan::fp_inline_max) {
                            plan::fp_trig_plan tp;
                            if (!plan::fp_trig_query(kc, use_cos ? plan::fp_trig_fn::cos : plan::fp_trig_fn::sin, ml, tp).ok())
                                return false;
                            c.sub(tp.frame_bytes);
                        }
                    } else {
                        SBN4_REQUIRE(w - 1 <= S.fpk, "pn: theta's window within pi's kept limbs");
                        const limb carry = core::mul_1(t1, S.pi + (S.fpk - (w - 1)), w, nw);
                        t1[w] = carry;
                        div_word(th, t1, w + 1, dw);
                        const fx thf = view(th, w + 1, 2);
                        fxr r;
                        if (c.mid) {   // (at its class limbs, on the rank)
                            const plan::fp_trig_fn fn = use_cos ? plan::fp_trig_fn::cos : plan::fp_trig_fn::sin;
                            plan::fp_trig_plan tp;
                            must(plan::fp_trig_query(class_up(use_cos ? fp::cos_need(thf, lc) : fp::sin_need(thf, lc)), fn,
                                                     plan::mul_limits{0, 1}, tp));
                            r = plan::fp_trig_execute(tp, c.e, zc, thf);
                        } else {
                            must(use_cos ? fp::cos(c.e, r, zc, thf, lc) : fp::sin(c.e, r, zc, thf, lc));
                        }
                        align_copy(cb, h.fc, 0, fx{zc, r.e, r.ns});
                    }
                    c.rewind(mt);
                }
                if (i) {
                    c.mul(pp, P, h.fc, cb, h.fc);
                    if constexpr (!M) std::memcpy(P, pp + h.fc, h.fc * 8);
                } else if constexpr (!M) {
                    std::memcpy(P, cb, h.fc * 8);
                }
            }
            // Z = P V: the top nef limbs (P < 1)
            limb *pz = c.take(h.fc + h.nef);
            c.mul(pz, P, h.fc, V, h.nef);
            if constexpr (!M) std::memcpy(Z, pz + h.fc, h.nef * 8);
        } else if constexpr (!M) {
            std::memcpy(Z, V, h.nef * 8);
        }
        c.rewind(m1);
    }
    // t' = q R Z, t = sign 2^(twos - r2 - 1) t'
    {
        const auto m3 = c.save();
        const size_t f = h.fq, w = f + 1;
        limb *q = c.take(w);
        if constexpr (!M) {
            limb rem[2] = {0, 0};
            static const limb four = 4;
            core::div_short(q, rem, &four, 1, f, S.m24, S.m24[1] ? 2 : 1);   // floor(4 B^f / m), f + 1 limbs
        }
        const limb *qr = q;
        if (hv.r3 || hv.r2) {
            limb *pr = c.take(2 * w);
            SBN4_REQUIRE(f <= S.fr, "pn: q R's window within sqrt 3's limbs");
            const limb *r3 = S.R3 + (S.fr - f), *r2 = S.R2 + (S.fr - f);
            const limb *R = hv.r3 ? r3 : r2;
            if (hv.r3 && hv.r2) {
                limb *r6 = c.take(2 * w);
                c.mul(r6, r3, w, r2, w);
                R = r6 + f;   // sqrt 6: one integer limb, f fraction limbs
            }
            c.mul(pr, q, w, R, w);
            qr = pr + f;   // q R < 1: f + 1 limbs at scale B^-f
        }
        limb *pt = c.take(w + h.nef);
        c.mul(pt, qr, w, Z, h.nef);
        limb *r = c.take(w + h.nef + 2);
        if constexpr (!M) {
            const int64_t sh = 64 * (h.ehi - int64_t(h.nef) - int64_t(f)) + p.e + int64_t(hv.twos) - int64_t(hv.r2) - 1;
            const uint64_t rn = round_shift(r, pt, int64_t(w + h.nef), sh);
            acc_add(hv.sign < 0 ? neg : pos, acc_limbs, r, rn);
        }
        c.rewind(m3);
    }
    c.rewind(m0);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// The mid terms' bound (proofs 6c): k = kbt + 1 .. kb on the ranks

// the shapes of every mid term at most: k = kbt + 1's (each shape decreases in k), the largest twos (16), any r3 and r2,
// fifteen angles, k's bit length 64 in fw; lE the least (the finest exp and root)
bigshape mid_shape(const numbers &v, const pn_plan &p) noexcept {
    bigshape h = big_shape(v, p.T, p.kbt + 1, 16, 1, 0, 15);
    for (unsigned r3 = 0; r3 < 2; ++r3)
        for (unsigned r2 = 0; r2 < 2; ++r2) {
            const bigshape b = big_shape(v, p.T, p.kbt + 1, 16, r3, r2, 15);
            h.L = std::max(h.L, b.L), h.rho = std::max(h.rho, b.rho), h.lE = std::min(h.lE, b.lE);
            h.ehi = std::max(h.ehi, b.ehi), h.fx = std::max(h.fx, b.fx), h.nef = std::max(h.nef, b.nef);
            h.fw = std::max(h.fw, b.fw), h.fc = std::max(h.fc, b.fc), h.fq = std::max(h.fq, b.fq);
        }
    h.fw = std::max(h.fw, cdiv64(h.rho + 4 + 64) + 1);
    return h;
}
// the mid terms' slot: their products' operands at most (E W, P V, q R, its Z; cospi's x, T, U, s at fc + 6 limbs)
plan::slot mid_slot(const pn_plan &p) noexcept {
    const bigshape h = mid_shape(numbers_of((u128(p.n_hi) << 64) | p.n_lo), p);
    const size_t L = std::max({h.nef, h.fw, h.fc + 6, h.fq + 1});
    return plan::slot_of(L, L, mid_rule());
}
// the largest frame of a class plan a mid term may take: exp, roots (sqrt, cbrt, Newton's) and cos, sin at every class
// from fp_inline_max + 1 up to the bound shape's limbs
uint64_t mid_sub_max(const pn_plan &p, const bigshape &h, const numbers &v) noexcept {
    const plan::mul_limits ml{0, 1};
    const int64_t lE = h.lE - 1;
    const uint64_t k_exp = std::max<uint64_t>(p.kbt + 1, p.root_max + 1), k_root = std::max<uint64_t>(p.kbt + 1, 2);
    const int64_t kx = k_exp <= p.kb ? exp_need_max(v.Cd / double(k_exp), lE) : 0;
    int64_t kr = 0;
    if (k_root <= p.root_max) {
        const int64_t e1 = exp_need_max(v.Cd, p.leps_e1) + ((p.leps_e1 - 2) >> 6);
        for (int64_t d = 0; d < 2; ++d) kr = std::max(kr, fp::root_need(fx{nullptr, e1 - d, 1}, k_root, lE));
    }
    // (the fp trig runs below cospi's largest switch alone: fc < 1024)
    const int64_t kc = -((-64 * std::min<int64_t>(int64_t(h.fc), 1023) - 4 - 2) >> 6);
    const int64_t top = class_up(std::max({kx, kr, kc}));
    uint64_t m = 0;
    auto at = [&](const status &s, uint64_t f) { m = std::max(m, s.ok() ? f : UINT64_MAX / 8); };
    for (int64_t K = class_up(plan::fp_inline_max + 1); K <= top; K = class_up(K + 1)) {
        if (K <= class_up(kx)) {
            plan::fp_exp_plan ep;
            at(plan::fp_exp_query(K, false, ml, ep), ep.frame_bytes);
        }
        if (K <= class_up(kr))
            for (uint64_t n : {uint64_t(2), uint64_t(3), uint64_t(4), uint64_t(p.root_max)}) {
                plan::fp_root_plan rp;
                if (n <= p.root_max) at(plan::fp_root_query(K, n, ml, rp), rp.frame_bytes);
            }
        if (K <= class_up(kc))
            for (plan::fp_trig_fn fn : {plan::fp_trig_fn::cos, plan::fp_trig_fn::sin}) {
                plan::fp_trig_plan tp;
                at(plan::fp_trig_query(K, fn, ml, tp), tp.frame_bytes);
            }
    }
    return m;
}
// a rank's frame for the mid terms: the meter of the bound shape on each branch they take (k = 1's copy of exp(C), the
// root of exp(C), exp(C / k)) with the optional takes all taken (sqrt 3 and sqrt 2, angles) and every angle's kind
// (cospi at the largest b of each switch's band, the trig path): their products by the slot, the calls by sub_max
uint64_t mid_frame(const pn_plan &p, const shared &S) noexcept {
    if (p.kbt >= p.kb) return 0;
    const bigshape h = mid_shape(S.v, p);
    mid_mode mm;
    mm.S = mid_slot(p);
    mm.sub_max = mid_sub_max(p, h, S.v);
    nt::hrr_value hv{};
    hv.sign = 1, hv.twos = 16, hv.r3 = 1, hv.r2 = 1;
    const uint64_t bs[4] = {31, 1023, 65535, (uint64_t(1) << 39) + 1};   // (the largest b of cospi's bands)
    hv.count = 4;
    for (unsigned i = 0; i < 4; ++i) hv.angle[i].num = 1, hv.angle[i].den = bs[i];
    // the fp trig's path (fc < 1024, the angle past cospi's switch there): the bound shape with fc at most 1023
    bigshape ht = h;
    ht.fc = std::min<size_t>(h.fc, 1023);
    nt::hrr_value hvt = hv;
    hvt.count = 1, hvt.angle[0].den = 65537;
    uint64_t peak = 0;
    for (uint64_t k : {p.kbt + 1, std::max<uint64_t>(p.kbt + 1, 2), std::max<uint64_t>(p.kbt + 1, p.root_max + 1)}) {
        if (k > p.kb) continue;
        for (int trig = 0; trig < 2; ++trig) {
            ctx<true> c{1};
            c.mid = &mm;
            if (!big_term<true>(c, S, p, k, trig ? hvt : hv, nullptr, nullptr, p.rank_acc_limbs, trig ? &ht : &h) || c.failed)
                return UINT64_MAX / 8;
            peak = std::max(peak, c.peak);
        }
    }
    return peak;
}

// ---------------------------------------------------------------------------------------------------------------
// Phase C: one small term in fp with the kernels inline (proofs 4: every call at most fp_inline_max limbs, no frame)

// The fp operations take nonzero inputs; a value rounded to zero (|value| < 2^leps of its own call) makes the product
// zero and the sum the other term, with the errors the analysis already counts
constexpr bool zero(const fx &x) noexcept { return !fp::len(x.ns); }
struct small_ctx {
    const exec &e;
    size_t cap;   // a take's limbs at most (the rank frame's bound)
    limb *take(int64_t n) const noexcept {
        SBN4_REQUIRE(n >= 0 && size_t(n) <= cap, "pn: a phase C value within the bound");
        return e.stack.take<limb>(size_t(n));
    }
};
inline void inline_only(int64_t k) noexcept {
    SBN4_REQUIRE(k <= plan::fp_inline_max, "pn: a phase C call inline");
    (void)k;
}
fx mul0(const small_ctx &s, const fx &a, const fx &b, int64_t leps) noexcept {
    if (zero(a) || zero(b)) return fx{a.d, 0, 0};
    const int64_t k = fp::mul_need(a, b, leps);
    inline_only(fp::mul_shape(a, b, leps).k);
    limb *z = s.take(k + 1);
    fxr r;
    must(fp::mul(s.e, r, z, a, b, leps));
    return fx{z, r.e, r.ns};
}
fx add0(const small_ctx &s, const fx &a, const fx &b, int64_t leps, bool subtract) noexcept {
    if (zero(b)) return a;
    if (zero(a)) return subtract ? fx{b.d, b.e, b.ns ^ (fp::len(b.ns) ? fp::sign_bit : 0)} : b;
    limb *z = s.take(fp::addsub_need(a, b, leps) + 1);
    const fxr r = subtract ? core::fp::sub(z, a, b, leps) : core::fp::add(z, a, b, leps);
    return fx{z, r.e, r.ns};
}

void small_term(const shared &S, const exec &ex, size_t cap, uint64_t k, const nt::hrr_value &hv, limb *pos, limb *neg,
                uint64_t acc_limbs) noexcept {
    frame &st = ex.stack;
    frame_scope scope(st);
    const small_ctx sc{ex, cap};
    const double xd = S.v.Cd / double(k);
    const double L2 = log2_bound(S.v, k, hv.twos, hv.r3, hv.r2);
    const double lm2 = double(hv.twos) + S.v.log2g[hv.r3][hv.r2] + 1.0;   // log2 M, rounded up
    const int64_t T = S.T, L = int64_t(std::ceil(L2)), lm = int64_t(std::ceil(lm2));
    const int64_t lx = T - L - 1, lE = T - lm - 2, ly = T - L - 1;
    const int64_t lk = 64 - __builtin_clzll(k);   // 2^(lk - 1) <= k < 2^lk
    limb kw = k;
    const fx kf{&kw, 1, 1};
    // x = C / k within 2^lx
    const fx Ct = trunc(S.C_fx(), lx - 2 + lk);
    inline_only(fp::div_need(Ct, kf, lx - 1));
    limb *zx = sc.take(fp::div_need(Ct, kf, lx - 1) + 1);
    fxr rx;
    must(fp::div(ex, rx, zx, Ct, kf, lx - 1));
    const fx x{zx, rx.e, rx.ns};
    // E = exp(x) within 2^lE
    inline_only(fp::exp_need(x, lE));
    limb *zE = sc.take(fp::exp_need(x, lE) + 1);
    fxr rE;
    must(fp::exp(ex, rE, zE, x, lE));
    const fx E{zE, rE.e, rE.ns};
    // y = k (1 / C) within 2^(ly - 1); w = 1 - y within 2^ly
    const fx Cit = trunc(S.Ci_fx(), ly - 2 - lk);
    const fx y = mul0(sc, Cit, kf, ly - 2);
    static const limb one_w = 1;
    const fx one{&one_w, 1, 1};
    const fx w = add0(sc, one, y, ly - 1, true);
    // V = E w (+ exp(-x) (1 + y) where it matters) within 2^lE each: V = 2 U
    fx V = mul0(sc, E, w, lE);
    if (lm2 - xd / ln2 + std::log2(1.0 + 1.0 / xd) + 1.0 > double(T - 3)) {
        const fx xn{x.d, x.e, x.ns ^ fp::sign_bit};
        inline_only(fp::exp_need(xn, lE));
        limb *zF = sc.take(fp::exp_need(xn, lE) + 1);
        fxr rF;
        must(fp::exp(ex, rF, zF, xn, lE));
        const fx F{zF, rF.e, rF.ns};
        const fx w2 = add0(sc, one, y, ly - 1, false);
        const fx F2 = mul0(sc, F, w2, lE);
        V = add0(sc, V, F2, lE, false);
    }
    // P = prod cos(pi a / b) within 2^(lc + ceil(log2 (count + 1)))
    fx Z = V;
    if (hv.count) {
        int64_t lc = T - L - 1;
        for (unsigned c = hv.count + 1; c > 1; c = (c + 1) / 2) --lc;
        const fx pit = trunc(S.pi_fx(), lc - 4);
        fx P{nullptr, 0, 0};
        for (unsigned i = 0; i < hv.count; ++i) {
            const uint64_t a = hv.angle[i].num, b = hv.angle[i].den;
            fx cv;
            const int64_t fz = (2 - (lc - 1) + 63) / 64;   // cospi within 2 B^-fz <= 2^(lc - 1)
            if (fz >= cospi_min_limbs(b) && b < (uint64_t(1) << 40)) {
                limb *zc = sc.take(fz);
                ctx<false> cc{ex, 1};
                cospi_run<false>(cc, zc, size_t(fz), S.pi_fx(), a, b);
                cv = view(zc, size_t(fz), 0);
            } else {
                const bool use_cos = 4 * a <= b;   // else cos(pi a / b) = sin(pi (b - 2a) / 2b)
                limb nw = use_cos ? a : b - 2 * a, dw = use_cos ? b : 2 * b;
                const fx nf{&nw, 1, 1}, df{&dw, 1, 1};
                const int64_t ld = 64 - __builtin_clzll(dw);
                const fx t1 = mul0(sc, pit, nf, lc - 4 + ld);
                fx th{t1.d, 0, 0};
                if (!zero(t1)) {
                    inline_only(fp::div_need(t1, df, lc - 4));
                    limb *zth = sc.take(fp::div_need(t1, df, lc - 4) + 1);
                    fxr rth;
                    must(fp::div(ex, rth, zth, t1, df, lc - 4));
                    th = fx{zth, rth.e, rth.ns};
                }
                if (zero(th)) {   // theta < 2^(lc - 3): sin theta within 2^(lc - 3) of 0, cos theta within theta^2 / 2 of 1
                    static const limb one_c = 1;
                    cv = use_cos ? fx{&one_c, 1, 1} : fx{th.d, 0, 0};
                } else {
                    const int64_t kc = use_cos ? fp::cos_need(th, lc - 2) : fp::sin_need(th, lc - 2);
                    inline_only(kc);
                    limb *zc = sc.take(kc + 1);
                    fxr rc;
                    must(use_cos ? fp::cos(ex, rc, zc, th, lc - 2) : fp::sin(ex, rc, zc, th, lc - 2));
                    cv = fx{zc, rc.e, rc.ns};
                }
            }
            P = i ? mul0(sc, P, cv, lc - 1) : cv;
        }
        Z = mul0(sc, P, V, lE);
    }
    // t' = q R Z within 2^(T - 1 - twos + r2); t = sign 2^(twos - r2 - 1) t' (V = 2 U)
    const fx G = view(S.Gs[hv.r3][hv.r2], S.fqs, 0);
    const int64_t lt = T - 1 - int64_t(hv.twos) + int64_t(hv.r2);
    const fx t = mul0(sc, G, Z, lt);
    if (zero(t)) return;
    const int64_t s = S.e + int64_t(hv.twos) - int64_t(hv.r2) - 1;
    limb *r = sc.take(fp::len(t.ns) + (s > 0 ? s / 64 : 0) + 3);
    const uint64_t rn = round_scaled(r, t, s);
    const bool negative = (hv.sign < 0) != bool(t.ns & fp::sign_bit);
    acc_add(negative ? neg : pos, acc_limbs, r, rn);
}

// phase C's rank frame: 80 takes of at most wc + 8 limbs (the small term's), cospi's frame for fz <= wc + 2
constexpr size_t small_cap(int64_t wc) noexcept { return size_t(wc + 8); }
uint64_t rank_frame_of(int64_t wc) noexcept {
    return 80 * (small_cap(wc) * 8 + 63) + cospi_frame_bound(size_t(wc + 2), 1);
}

// phase C: the ranks' shared state
struct phase_c {
    const shared *S;
    const pn_plan *P;
    mid_mode mid;               // the mid terms' slot
    const nt::poly_sieve_plan *sp;
    nt::poly_roots roots;
    uint8_t *rank_mem;          // per rank: frame, accumulators, cursor
    uint64_t rank_stride;
    std::atomic<uint64_t> next;
    std::atomic<uint64_t> nonzero;
    nt::hrr_roots rt;           // sqrt(1 - 24 n) mod the primes to rt.pmax (hrr_roots_fill)
    pn_dconst dc;               // the double terms' shared values
    double dmax;                // a small term with its bound lambda <= dmax (T + pn_double_bits) in doubles
};
#if defined(PN_SWITCHES)   // (measurement builds: PN_DOUBLE_BITS=-10000 turns the double terms off)
inline int64_t pn_dbits() noexcept {
    static const int64_t v = std::getenv("PN_DOUBLE_BITS") ? std::atoll(std::getenv("PN_DOUBLE_BITS")) : pn_double_bits;
    return v;
}
#define PN_DOUBLE_BITS (pn_dbits())
#else
#define PN_DOUBLE_BITS pn_double_bits
#endif
// the double terms' values of one n (docs/proofs/partitions.md 4d): C's top two limbs, q R's top two
pn_dconst dconst_of(const shared &S) noexcept {
    pn_dconst D;
    pn_split(S.C[S.fc], S.fc ? S.C[S.fc - 1] : 0, -64, D.Ch, D.Cl);
    for (int r3 = 0; r3 < 2; ++r3)
        for (int r2 = 0; r2 < 2; ++r2) {
            const limb *g = S.Gs[r3][r2];
            int64_t h = int64_t(S.fqs) - 1;
            while (h > 0 && !g[h]) --h;
            double lo;
            pn_split(g[h], h ? g[h - 1] : 0, 64 * (h - 1 - int64_t(S.fqs)), D.G[r3][r2], lo);
        }
    return D;
}
// the double terms' sums (each round(t 2^e) < 2^40), into the rank's accumulators at a chunk's end
struct dsums {
    unsigned __int128 pos = 0, neg = 0;
    void flush(limb *P, limb *N, uint64_t acc_limbs) noexcept {
        const limb a[2] = {limb(pos), limb(pos >> 64)}, b[2] = {limb(neg), limb(neg >> 64)};
        acc_add(P, acc_limbs, a, 2);
        acc_add(N, acc_limbs, b, 2);
        pos = neg = 0;
    }
};
// a small term: in doubles where its bound allows (round(t' 2^s) exactly: < 2^40), else small_term
inline void small_any(const phase_c &C, const exec &ex, size_t cap, uint64_t k, const nt::hrr_value &hv, limb *pos,
                      limb *neg, uint64_t acc_limbs, dsums &ds) noexcept {
    const shared &S = *C.S;
    if (log2_bound(S.v, k, hv.twos, hv.r3, hv.r2) <= C.dmax) {
        const double t = pn_double_term(C.dc, k, hv);
        const uint64_t r = uint64_t(std::llrint(t * pn_pow2(S.e + int64_t(hv.twos) - int64_t(hv.r2) - 1)));
        (hv.sign < 0 ? ds.neg : ds.pos) += r;
        return;
    }
    small_term(S, ex, cap, k, hv, pos, neg, acc_limbs);
}
// the roots' table: the primes to min(N, pn_root_max), filled in slices on the ranks before phase C (docs/design/
// partitions.md 4.6); a larger prime's root (at most one per k past sqrt N) by sqrtmod as before
constexpr uint64_t pn_root_max = uint64_t(1) << 22;
constexpr uint64_t root_entries(uint64_t N) noexcept { return std::min(N, pn_root_max) / 2 + 1; }
struct roots_job {
    uint32_t *root;
    uint64_t entries;
    u128 n;
};
void roots_rank(void *ctx_, unsigned rank, unsigned width) {
    const roots_job &J = *static_cast<const roots_job *>(ctx_);
    nt::hrr_roots_fill(J.root, J.entries * rank / width, J.entries * (rank + 1) / width, J.n);
}

uint64_t rank_stride_of(const pn_plan &p) noexcept {
    return (p.rank_frame + 2 * 8 * p.rank_acc_limbs + p.cursor_bytes + 63) & ~uint64_t(63);
}

void phase_c_rank(void *ctx_, unsigned rank, unsigned) {
    phase_c &C = *static_cast<phase_c *>(ctx_);
    const pn_plan &P = *C.P;
    uint8_t *mem = C.rank_mem + uint64_t(rank) * C.rank_stride;
    frame fr(mem, P.rank_frame);
    limb *pos = reinterpret_cast<limb *>(mem + P.rank_frame), *neg = pos + P.rank_acc_limbs;
    void *cursor_mem = neg + P.rank_acc_limbs;
    const exec ex{fr, team_view{}};
    const size_t cap = small_cap(P.wc);
    ctx<false> mc{ex, 1};   // the mid terms: fixed point on this rank, products through the slot
    mc.mid = &C.mid;
    uint64_t nonzero = 0;
    for (;;) {
        uint64_t a = C.next.load(std::memory_order_relaxed), b;
        do {
            if (a > P.N) {
                C.nonzero.fetch_add(nonzero, std::memory_order_relaxed);
                SBN4_FRAME_RETIRED(fr);
                return;
            }
            // (mid terms in chunks of about a / 256, never past the last; small ones of a / 32, at least 256)
            const uint64_t size = a <= P.kb ? std::max<uint64_t>(a / 256, 4) : std::max<uint64_t>(a / 32, 256);
            b = a + size > P.N + 1 ? P.N + 1 : a + size;
            if (a <= P.kb && b > P.kb + 1) b = P.kb + 1;
        } while (!C.next.compare_exchange_weak(a, b, std::memory_order_relaxed));
        if (a <= P.kb) {   // mid terms (k factored by trial division)
            for (uint64_t k = a; k < b; ++k) {
                const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), C.S->n, C.rt);
                if (!hv.sign) continue;
                ++nonzero;
                const bool ok = big_term<false>(mc, *C.S, P, k, hv, pos, neg, P.rank_acc_limbs);
                SBN4_REQUIRE(ok, "pn: a mid term as planned");
                (void)ok;
            }
            continue;
        }
        dsums ds;
        if (!C.sp) {   // a short range: k factored by trial division (the sieve's table costs more)
            for (uint64_t k = a; k < b; ++k) {
                const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), C.S->n, C.rt);
                if (!hv.sign) continue;
                ++nonzero;
                small_any(C, ex, cap, k, hv, pos, neg, P.rank_acc_limbs, ds);
            }
            ds.flush(pos, neg, P.rank_acc_limbs);
            continue;
        }
        nt::poly_cursor *cur = nt::poly_cursor_open(*C.sp, C.roots, a, b, cursor_mem);
        nt::poly_chunk ch;
        while (nt::poly_cursor_next(cur, ch))
            for (uint32_t j = 0; j < ch.terms; ++j) {
                const uint64_t k = ch.k + j;
                nt::hrr_factors f;
                const unsigned cnt = nt::poly_count(ch, j, 0);
                for (unsigned s = 0; s < cnt; ++s) f.p[s] = nt::poly_prime(ch, j, 0, s), f.e[s] = uint8_t(nt::poly_exponent(ch, j, 0, s));
                f.count = cnt;
                const uint64_t cof = nt::poly_cofactor(ch, j, 0);
                if (cof > 1) f.p[f.count] = cof, f.e[f.count++] = 1;
                for (unsigned s = 1; s < f.count; ++s)   // ascending (2 and 3 first)
                    for (unsigned t = s; t > 0 && f.p[t - 1] > f.p[t]; --t) {
                        std::swap(f.p[t - 1], f.p[t]);
                        std::swap(f.e[t - 1], f.e[t]);
                    }
                const nt::hrr_value hv = nt::hrr_eval(k, f, C.S->n, C.rt);
                if (!hv.sign) continue;
                ++nonzero;
                small_any(C, ex, cap, k, hv, pos, neg, P.rank_acc_limbs, ds);
            }
        ds.flush(pos, neg, P.rank_acc_limbs);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The run (ctx<false>) and its meter (ctx<true>): the same takes in the same order

template <bool M> bool run(const pn_plan &p, ctx<M> &c, limb *out, pn_report *rep) noexcept {
    const u128 n = (u128(p.n_hi) << 64) | p.n_lo;
    const unsigned width = c.threads;
    const auto m0 = c.save();
    shared S;
    S.v = numbers_of(n);
    S.n = n;
    {
        const u128 m = n * 24 - 1;
        S.m24[0] = uint64_t(m), S.m24[1] = uint64_t(m >> 64);
    }
    S.e = p.e, S.T = p.T;
    S.fc = p.fc, S.fci = p.fci, S.fpk = p.fpk, S.fr = p.fr, S.fqs = p.fqs;
    const uint64_t t0 = M ? 0 : now_ns();
    if (!phase_a<M>(c, S, p, width)) return false;
    limb *pos = c.take(p.acc_limbs), *neg = c.take(p.acc_limbs);
    if constexpr (!M) {
        std::memset(pos, 0, p.acc_limbs * 8);
        std::memset(neg, 0, p.acc_limbs * 8);
    }
    const uint64_t t1 = M ? 0 : now_ns();
    uint64_t nonzero = 0;
    // phase B's large terms
    for (uint64_t k = 1; k <= p.kbt; ++k) {
        const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), n);
        if (!hv.sign) continue;
        ++nonzero;
        if (!big_term<M>(c, S, p, k, hv, pos, neg, p.acc_limbs)) return false;
    }
    const uint64_t t2 = M ? 0 : now_ns();
    // phase B's mid terms and phase C on the ranks
    if (p.kbt < p.N) {
        const auto mc = c.save();
        nt::poly_sieve_plan sp;
        if (p.sieve) {
            const nt::poly_form form = nt::linear_form(1, 0);
            nt::poly_sieve_spec spec{&form, 1, p.kb + 1, p.N + 1, 0};
            nt::poly_sieve_limits sl;
            sl.threads = width;
            if (!nt::poly_sieve_query(spec, sl, sp).ok()) return false;
        }
        limb *table = p.sieve ? c.take(size_t((sp.table_bytes + 7) / 8)) : nullptr;
        nt::poly_roots roots{};
        if (p.sieve) {   // (its frame before the ranks' memory, as the meter counts it)
            if constexpr (M) c.sub(sp.prepare_bytes);
            else roots = nt::poly_sieve_prepare(sp, c.e, table);
        }
        const uint64_t nroot = root_entries(p.N);
        uint32_t *root = reinterpret_cast<uint32_t *>(c.take(size_t((nroot * 4 + 7) / 8)));
        if constexpr (!M) {
            roots_job J{root, nroot, n};
            if (width > 1) team_run(c.e.team, roots_rank, &J);
            else roots_rank(&J, 0, 1);
        }
        const uint64_t stride = rank_stride_of(p);
        limb *rank_mem = c.take(size_t(stride * width / 8) + 8);
        if constexpr (!M) {
            phase_c C;
            C.S = &S;
            C.P = &p;
            C.sp = nullptr;
            C.mid.S = mid_slot(p);
            if (p.sieve) {
                C.roots = roots;
                C.sp = &sp;
            }
            uint8_t *rm = reinterpret_cast<uint8_t *>((uintptr_t(rank_mem) + 63) & ~uintptr_t(63));
            C.rank_mem = rm;
            C.rank_stride = stride;
            for (unsigned r = 0; r < width; ++r) std::memset(rm + r * stride + p.rank_frame, 0, 2 * 8 * p.rank_acc_limbs);
            C.next.store(p.kbt + 1);
            C.nonzero.store(0);
            C.rt = nt::hrr_roots{root, std::min(p.N, pn_root_max)};
            C.dc = dconst_of(S);
            C.dmax = double(p.T + PN_DOUBLE_BITS);
            if (width > 1) team_run(c.e.team, phase_c_rank, &C);
            else phase_c_rank(&C, 0, 1);
            nonzero += C.nonzero.load();
            for (unsigned r = 0; r < width; ++r) {
                const limb *rp = reinterpret_cast<const limb *>(rm + r * stride + p.rank_frame);
                acc_add(pos, p.acc_limbs, rp, p.rank_acc_limbs);
                acc_add(neg, p.acc_limbs, rp + p.rank_acc_limbs, p.rank_acc_limbs);
            }
        }
        c.rewind(mc);
    }
    if constexpr (!M) {
        rep->ns_shared = t1 - t0;
        rep->ns_big = t2 - t1;
        rep->ns_rest = now_ns() - t2;
        rep->terms_nonzero = nonzero;
        // the sum: pos - neg = S 2^e; p(n) = round(S); the check |S - p(n)| <= radius
        const limb borrow = core::sub_n(pos, pos, neg, size_t(p.acc_limbs));
        SBN4_REQUIRE(!borrow, "pn: a positive sum");
        (void)borrow;
        const int64_t q = p.e >> 6, b = p.e & 63;
        const limb frac_top = b ? (pos[q] << (64 - b)) | (q ? pos[q - 1] >> b : 0) : (q ? pos[q - 1] : 0);
        const bool up = frac_top >> 63;
        const double frac = std::ldexp(double(frac_top >> 11), -53);
        rep->distance = up ? 1.0 - frac : frac;
        rep->radius = p.radius;
        const uint64_t rl = p.acc_limbs - uint64_t(q);
        std::memset(out, 0, p.limbs * 8);
        for (uint64_t i = 0; i < rl && i < p.limbs; ++i) {
            const limb lo = pos[q + i] >> b, hi = (b && q + i + 1 < p.acc_limbs) ? pos[q + i + 1] << (64 - b) : 0;
            out[i] = lo | hi;
        }
        if (up)
            for (uint64_t i = 0; i < p.limbs; ++i)
                if (++out[i]) break;
        uint64_t ol = p.limbs;
        while (ol && !out[ol - 1]) --ol;
        rep->limbs = ol;
    }
    c.rewind(m0);
    (void)nonzero;
    return true;
}

// the plan at one width (without the frame): the shapes and the bounds
void shape_plan(u128 n, unsigned width, pn_plan &p, int64_t team_limbs = pn_team_limbs) noexcept {
    std::memset(&p, 0, sizeof p);
    p.n_lo = uint64_t(n), p.n_hi = uint64_t(n >> 64);
    p.threads = width;
    const numbers v = numbers_of(n);
    p.N = terms_for(v.nd);
    p.r_bound = rademacher(v.nd, double(p.N)) * (1 + 1e-9);
    int64_t lgN = 0;
    while ((uint64_t(1) << lgN) < p.N) ++lgN;
    p.e = lgN + 5;
    p.T = -p.e - 6;
    p.radius = double(p.r_bound) + double(p.N) * (std::ldexp(1.0, int(-p.e - 3)) + std::ldexp(1.0, int(-p.e - 1)));
    // phase B: the terms above pn_small_limbs work limbs, its large ones above pn_team_limbs (work_limbs decreases in k)
    auto last_above = [&](int64_t limbs) {
        uint64_t lo = 0, hi = p.N;   // the largest k <= N with work_limbs(k) > limbs, or 0
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo + 1) / 2;
            if (work_limbs(v, mid, p.e) > limbs) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    p.kb = last_above(pn_small_limbs);
    p.kbt = std::min(last_above(team_limbs), p.kb);
    p.root_max = std::min<uint64_t>(p.kb, pn_root_max);
    p.wc = p.kb < p.N ? work_limbs(v, p.kb + 1, p.e) : 0;
    // the shared values (proofs 3): from the first term's shapes (the largest), pi's kept part from the third's
    const bigshape b1 = big_shape(v, p.T, 1, 0, 1, 0, 0), b3 = big_shape(v, p.T, 3, 16, 1, 0, 15);
    p.fc = b1.fx + 2;
    p.fci = b1.fw + 1;
    p.fpk = std::min<uint64_t>(std::max<uint64_t>(b3.fc + 2, 5), p.fc + 1);
    p.fqs = size_t(p.wc + 6);
    p.fr = std::max<uint64_t>(b1.fq + 1, p.fqs);   // sqrt 3, sqrt 2 serve phase C's prefactors too (fqs limbs)
    p.leps_e1 = b1.lE - 3;
    // the result: p(n) < 2^(L1 + e)
    p.limbs = uint64_t((b1.L + 2) / 64 + 2);
    p.acc_limbs = uint64_t((b1.L + p.e + 16 + 64) / 64 + 2);
    // a rank's accumulators: its largest term's (a mid term's, else a small one's) and their sum
    const int64_t wr = p.kbt < p.kb ? work_limbs(v, p.kbt + 1, p.e) : p.wc;
    p.rank_acc_limbs = (uint64_t((double(wr) * 64 + double(p.e) + 128) / 64) + 3 + 7) & ~uint64_t(7);
    p.rank_frame = p.kb < p.N ? (rank_frame_of(p.wc) + 63) & ~uint64_t(63) : 0;   // (pn_query: the mid terms' too)
    p.sieve = p.N - p.kb > pn_sieve_min;
    if (p.sieve) {
        nt::poly_sieve_plan sp;
        const nt::poly_form form = nt::linear_form(1, 0);
        nt::poly_sieve_spec spec{&form, 1, p.kb + 1, p.N + 1, 0};
        nt::poly_sieve_limits sl;
        sl.threads = width;
        if (nt::poly_sieve_query(spec, sl, sp).ok()) {
            p.sieve_bytes = sp.table_bytes + sp.prepare_bytes;
            p.cursor_bytes = sp.cursor_bytes;
        }
    }
}

}  // namespace

namespace {
// the exp's range bounds the first term and exp(C) (fp_exp_kmax: 2^30 limbs, n to about 3.4e20)
bool exp_in_range(u128 n) noexcept {
    const numbers v = numbers_of(n);
    const uint64_t N = terms_for(v.nd);
    int64_t lgN = 0;
    while ((uint64_t(1) << lgN) < N) ++lgN;
    const bigshape b1 = big_shape(v, -(lgN + 5) - 6, 1, 0, 1, 0, 0);
    return exp_need_max(v.Cd, b1.lE - 3) <= plan::fp_exp_kmax(false);
}
}  // namespace

u128 pn_n_max() noexcept {
    u128 lo = pn_small_max, hi = u128(1) << 70;   // exp_in_range(lo), !exp_in_range(hi)
    while (hi - lo > 1) {
        const u128 mid = lo + (hi - lo) / 2;
        (exp_in_range(mid) ? lo : hi) = mid;
    }
    return lo;
}

status pn_query(u128 n, const pn_limits &lim, pn_plan &p) noexcept {
    const unsigned threads = lim.threads ? lim.threads : 1;
    if (n <= pn_small_max) {
        std::memset(&p, 0, sizeof p);
        p.n_lo = uint64_t(n), p.n_hi = uint64_t(n >> 64);
        p.threads = 1;
        p.small = 1;
        p.limbs = 2;
        p.frame_bytes = (pn_small_max + 1) * 16 + 63;
        if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes)
            return status{code::insufficient, subject::memory_bytes, 0, p.frame_bytes, lim.memory_bytes};
        return ok_status();
    }
    if (!exp_in_range(n)) return status{code::unsupported, subject::size_limit, spec::limit_fp_exp_limbs.id, 0, 0};
    // the budget ladder: the width halved down to one rank (each step's quote metered)
    uint64_t last = 0;
    for (unsigned w = threads;; w = w / 2) {
        pn_plan q;
        shape_plan(n, w, q, lim.team_limbs > 0 ? lim.team_limbs : pn_team_limbs);
        {   // a rank's frame holds a mid term's too (its bound: the meter of the bound shape)
            shared S;
            S.v = numbers_of(n);
            S.n = n;
            S.e = q.e, S.T = q.T;
            S.fc = q.fc, S.fci = q.fci, S.fpk = q.fpk, S.fr = q.fr, S.fqs = q.fqs;
            S.C = S.Ci = S.pi = S.R3 = S.R2 = nullptr;
            const uint64_t mf = mid_frame(q, S);
            if (mf >= UINT64_MAX / 8) return status{code::unsupported, subject::size_limit, spec::limit_ntt48_root_order.id, 0, 0};
            q.rank_frame = std::max<uint64_t>(q.rank_frame, (mf + 63) & ~uint64_t(63));
        }
        ctx<true> c{w};
        c.budget = lim.memory_bytes;
        if (!run<true>(q, c, nullptr, nullptr) || c.failed)
            return status{code::unsupported, subject::size_limit, spec::limit_ntt48_root_order.id, 0, 0};
        q.frame_bytes = c.peak;
        if (last && q.frame_bytes >= last) {   // no saving at this width: not a step
            if (w == 1) break;
            continue;
        }
        last = q.frame_bytes;
        if (!lim.memory_bytes || q.frame_bytes <= lim.memory_bytes) {
            p = q;
            return ok_status();
        }
        if (w == 1) break;
    }
    return status{code::insufficient, subject::memory_bytes, 0, last, lim.memory_bytes};
}

status pn_execute(const pn_plan &p, const exec &e, limb *out, pn_report &rep) noexcept {
    std::memset(&rep, 0, sizeof rep);
    const u128 n = (u128(p.n_hi) << 64) | p.n_lo;
    if (p.small) {
        frame_scope scope(e.stack);
        u128 *tab = e.stack.take<u128>(pn_small_max + 1);
        const u128 v = small_p(uint64_t(n), tab);
        out[0] = uint64_t(v), out[1] = uint64_t(v >> 64);
        rep.limbs = out[1] ? 2 : 1;
        return ok_status();
    }
    const unsigned width = p.threads;
    const exec ex{e.stack, width > 1 ? team_part(e.team, 0, width) : team_view{}};
    ctx<false> c{ex, width};
    const bool ok = run<false>(p, c, out, &rep);
    SBN4_REQUIRE(ok, "pn: the run as planned");
    (void)ok;
    if (!(double(rep.distance) <= double(p.radius))) return status{code::integrity, subject::none, 0, 0, 0};
    return ok_status();
}

}  // namespace sbn4::partitions
