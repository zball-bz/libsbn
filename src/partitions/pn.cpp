// SPDX-License-Identifier: LGPL-3.0-or-later
// p(n) by the Hardy-Ramanujan-Rademacher series (partitions/pn.hpp; docs/design/partitions.md, docs/proofs/partitions.md).
#include "partitions/pn.hpp"
#include "partitions/cospi.hpp"
#include "api/fp.hpp"
#include "common/check.hpp"
#include "gen/entries.hpp"
#include "core/word.hpp"
#include "nt/hrr.hpp"
#include "nt/poly_sieve.hpp"
#include "series/constant.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <ctime>

namespace sbn4::partitions {

namespace {

using fp::fx;
using fp::fxr;
constexpr double ln2 = 0.69314718055994530942;

// ---------------------------------------------------------------------------------------------------------------
// The plan's numbers (docs/proofs/partitions.md 2, 3)

// log of Rademacher's bound (Johansson 2012 eq. 1.8; constants rounded up): A / sqrt N + B sqrt(N / (n - 1))
// sinh(c sqrt n / N), A = 44 pi^2 / (225 sqrt 3), B = pi sqrt 2 / 75, c = pi sqrt(2 / 3)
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
// log2 of a term's bound M U (M = 2^twos G, U < e^x, x = C / k), rounded up with 2 bits to spare
double log2_bound(const numbers &v, uint64_t k, unsigned twos, unsigned r3, unsigned r2) noexcept {
    return double(twos) + v.log2g[r3][r2] + v.Cd / double(k) / ln2 + 2.0;
}
// the work limbs of term k (its largest values: x, E, y at the term's grid), for the phase split and the frames
int64_t work_limbs(const numbers &v, uint64_t k, int64_t e) noexcept {
    const double L = log2_bound(v, k, 16, 1, 0);
    return int64_t((L + double(e) + 80.0 + v.Cd / double(k) / ln2) / 64.0) + 2;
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
// Integers: round(t 2^s) into a buffer, accumulators

// r = round(|t| 2^s) (t's magnitude, half up); returns its limbs (room: len(t) + s / 64 + 2)
uint64_t round_scaled(limb *r, const fx &t, int64_t s) noexcept {
    const int64_t n = fp::len(t.ns);
    if (!n) return 0;
    const int64_t sh = 64 * (t.e - n) + s;   // the bit position of t.d[0]'s lowest bit
    if (sh >= 0) {
        const int64_t q = sh >> 6, b = sh & 63;
        for (int64_t i = 0; i < q; ++i) r[i] = 0;
        limb carry = 0;
        for (int64_t i = 0; i < n; ++i) {
            r[q + i] = (t.d[i] << b) | carry;
            carry = b ? t.d[i] >> (64 - b) : 0;
        }
        r[q + n] = carry;
        return uint64_t(q + n + 1);
    }
    const int64_t drop = -sh, q = drop >> 6, b = drop & 63;
    if (q >= n) {   // |t| 2^s < 1: rounds to 1 when its top bit is the half
        const bool half = q == n && b == 0 && (t.d[n - 1] >> 63);
        r[0] = half ? 1 : 0;
        return 1;
    }
    // the half bit: bit (drop - 1)
    const int64_t hb = drop - 1;
    const bool up = (t.d[hb >> 6] >> (hb & 63)) & 1;
    const int64_t m = n - q;
    for (int64_t i = 0; i < m; ++i) {
        const limb lo = t.d[q + i] >> b, hi = (b && q + i + 1 < n) ? t.d[q + i + 1] << (64 - b) : 0;
        r[i] = lo | hi;
    }
    r[m] = 0;
    if (up)
        for (int64_t i = 0; i <= m; ++i)
            if (++r[i]) break;
    return uint64_t(m + 1);
}

void acc_add(limb *acc, uint64_t acc_limbs, const limb *a, uint64_t n) noexcept {
    while (n && !a[n - 1]) --n;
    if (!n) return;
    SBN4_REQUIRE(n < acc_limbs, "pn: a term within its accumulator");
    limb c = core::add_n(acc, acc, a, n);
    for (uint64_t i = n; c && i < acc_limbs; ++i) c = ++acc[i] == 0;
    SBN4_REQUIRE(!c, "pn: an accumulator without overflow");
}

// ---------------------------------------------------------------------------------------------------------------
// The shared values and one term

struct shared {
    numbers v;
    fx pi, C, Cinv, G[2][2];
    fx E1{nullptr, 0, 0};    // exp(C) within 2^leps_e1 (phase B's roots), or none
    uint64_t root_max = 0;
    bool cospi_on = true;    // cosines by cospi where cospi_min_limbs(b) says
    int64_t e, T;
    u128 n;
};

void must(const status &s) noexcept { SBN4_REQUIRE(s.ok(), "pn: an fp call within the planned frame"); }

// The fp operations take nonzero inputs; a value rounded to zero (|value| < 2^leps of its own call) makes the product
// zero and the sum the other term, with the errors the analysis already counts (docs/proofs/partitions.md 4)
constexpr bool zero(const fx &x) noexcept { return !fp::len(x.ns); }
fx mul0(const exec &ex, const fx &a, const fx &b, int64_t leps) noexcept {
    if (zero(a) || zero(b)) return fx{a.d, 0, 0};
    limb *z = ex.stack.take<limb>(size_t(fp::mul_need(a, b, leps)) + 1);
    fxr r;
    must(fp::mul(ex, r, z, a, b, leps));
    return fx{z, r.e, r.ns};
}
fx add0(const exec &ex, const fx &a, const fx &b, int64_t leps, bool subtract) noexcept {
    if (zero(b)) return a;
    if (zero(a)) return subtract ? fx{b.d, b.e, b.ns ^ (fp::len(b.ns) ? fp::sign_bit : 0)} : b;
    limb *z = ex.stack.take<limb>(size_t(fp::addsub_need(a, b, leps)) + 1);
    const fxr r = subtract ? core::fp::sub(z, a, b, leps) : core::fp::add(z, a, b, leps);
    return fx{z, r.e, r.ns};
}

// t_k (docs/proofs/partitions.md 4): round(t_k 2^e) into pos or neg (acc_limbs each). ex.stack is rewound.
void term(const shared &S, const exec &ex, uint64_t k, const nt::hrr_value &hv, limb *pos, limb *neg,
          uint64_t acc_limbs) noexcept {
    frame &st = ex.stack;
    frame_scope scope(st);
    const double xd = S.v.Cd / double(k);
    const double L2 = log2_bound(S.v, k, hv.twos, hv.r3, hv.r2);
    const double lm2 = double(hv.twos) + S.v.log2g[hv.r3][hv.r2] + 1.0;   // log2 M, rounded up
    const int64_t T = S.T, L = int64_t(std::ceil(L2)), lm = int64_t(std::ceil(lm2));
    const int64_t lx = T - L - 1, lE = T - lm - 2, ly = T - L - 1;
    const int64_t lk = 64 - __builtin_clzll(k);   // 2^(lk - 1) <= k < 2^lk
    limb kw = k;
    const fx kf{&kw, 1, 1};
    // x = C / k within 2^lx
    const fx Ct = trunc(S.C, lx - 2 + lk);
    limb *zx = st.take<limb>(size_t(fp::div_need(Ct, kf, lx - 1)) + 1);
    fxr rx;
    must(fp::div(ex, rx, zx, Ct, kf, lx - 1));
    const fx x{zx, rx.e, rx.ns};
    // E = exp(x) within 2^lE: from E1 = exp(C) by a k-th root where the plan says so (k <= root_max; proofs 4.2), else
    // its own exp
    fx E;
    if (S.E1.d && k <= S.root_max) {
        if (k == 1) {
            E = trunc(S.E1, lE - 1);
        } else {
            // E1's error enters E1^(1/k) divided by k E1 / E_k >= 2^(lk - 1 + (C / ln 2)(1 - 1/k) - 1)
            const int64_t gap = int64_t(std::floor(S.v.Cd / ln2 * (1.0 - 1.0 / double(k)))) - 1 + lk - 1;
            const fx E1t = trunc(S.E1, lE - 2 + gap);
            limb *zE = st.take<limb>(size_t(fp::root_need(E1t, k, lE - 1)) + 1);
            fxr rE;
            must(fp::root(ex, rE, zE, E1t, k, lE - 1));
            E = fx{zE, rE.e, rE.ns};
        }
    } else {
        limb *zE = st.take<limb>(size_t(fp::exp_need(x, lE)) + 1);
        fxr rE;
        must(fp::exp(ex, rE, zE, x, lE));
        E = fx{zE, rE.e, rE.ns};
    }
    // y = k (1 / C) within 2^(ly - 1); w = 1 - y within 2^ly
    const fx Cit = trunc(S.Cinv, ly - 2 - lk);
    const fx y = mul0(ex, Cit, kf, ly - 2);
    static const limb one_w = 1;
    const fx one{&one_w, 1, 1};
    const fx w = add0(ex, one, y, ly - 1, true);
    // V = E w (+ exp(-x) (1 + y) where it matters) within 2^lE each: V = 2 U
    fx V = mul0(ex, E, w, lE);
    if (lm2 - xd / ln2 + std::log2(1.0 + 1.0 / xd) + 1.0 > double(T - 3)) {
        const fx xn{x.d, x.e, x.ns ^ fp::sign_bit};
        limb *zF = st.take<limb>(size_t(fp::exp_need(xn, lE)) + 1);
        fxr rF;
        must(fp::exp(ex, rF, zF, xn, lE));
        const fx F{zF, rF.e, rF.ns};
        const fx w2 = add0(ex, one, y, ly - 1, false);
        const fx F2 = mul0(ex, F, w2, lE);
        V = add0(ex, V, F2, lE, false);
    }
    // P = prod cos(pi a / b) within 2^(lc + ceil(log2 (count + 1)))
    fx Z = V;
    if (hv.count) {
        int64_t lc = T - L - 1;
        for (unsigned c = hv.count + 1; c > 1; c = (c + 1) / 2) --lc;
        const fx pit = trunc(S.pi, lc - 4);
        fx P{nullptr, 0, 0};
        for (unsigned i = 0; i < hv.count; ++i) {
            const uint64_t a = hv.angle[i].num, b = hv.angle[i].den;
            if (S.cospi_on && -(lc - 2) / 64 >= cospi_min_limbs(b) && b < (uint64_t(1) << 40)) {   // (partitions/cospi.hpp)
                limb *zc = st.take<limb>(size_t(-((lc - 3) >> 6)) + 2);
                const fxr rc = cospi(ex, zc, S.pi, a, b, lc - 1);
                const fx cv{zc, rc.e, rc.ns};
                P = i ? mul0(ex, P, cv, lc - 1) : cv;
                continue;
            }
            const bool use_cos = 4 * a <= b;   // else cos(pi a / b) = sin(pi (b - 2a) / 2b)
            limb nw = use_cos ? a : b - 2 * a, dw = use_cos ? b : 2 * b;
            const fx nf{&nw, 1, 1}, df{&dw, 1, 1};
            const int64_t ld = 64 - __builtin_clzll(dw);
            const fx t1 = mul0(ex, pit, nf, lc - 4 + ld);
            fx th{t1.d, 0, 0};
            if (!zero(t1)) {
                limb *zth = st.take<limb>(size_t(fp::div_need(t1, df, lc - 4)) + 1);
                fxr rth;
                must(fp::div(ex, rth, zth, t1, df, lc - 4));
                th = fx{zth, rth.e, rth.ns};
            }
            fx cv;
            if (zero(th)) {   // theta < 2^(lc - 3): sin theta within 2^(lc - 3) of 0, cos theta within theta^2 / 2 of 1
                static const limb one_c = 1;
                cv = use_cos ? fx{&one_c, 1, 1} : fx{th.d, 0, 0};
            } else {
                limb *zc = st.take<limb>(size_t(use_cos ? fp::cos_need(th, lc - 2) : fp::sin_need(th, lc - 2)) + 1);
                fxr rc;
                must(use_cos ? fp::cos(ex, rc, zc, th, lc - 2) : fp::sin(ex, rc, zc, th, lc - 2));
                cv = fx{zc, rc.e, rc.ns};
            }
            P = i ? mul0(ex, P, cv, lc - 1) : cv;
        }
        Z = mul0(ex, P, V, lE);
    }
    // t' = G Z within 2^(T - 1 - twos); t = sign 2^(twos - 1) t' (V = 2 U)
    const fx &G = S.G[hv.r3][hv.r2];
    const int64_t lt = T - 1 - int64_t(hv.twos);
    const fx t = mul0(ex, G, Z, lt);
    if (zero(t)) return;
    const int64_t s = S.e + int64_t(hv.twos) - 1;
    limb *r = st.take<limb>(size_t(fp::len(t.ns) + (s > 0 ? s / 64 : 0) + 3));
    const uint64_t rn = round_scaled(r, t, s);
    const bool negative = (hv.sign < 0) != bool(t.ns & fp::sign_bit);
    acc_add(negative ? neg : pos, acc_limbs, r, rn);
}

uint64_t now_ns() noexcept {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}

// k's factorization by trial division (phase B: small k)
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

// phase C: the ranks' shared state
struct phase_c {
    const shared *S;
    const pn_plan *P;
    const nt::poly_sieve_plan *sp;
    nt::poly_roots roots;
    uint8_t *rank_mem;          // per rank: frame, accumulators, cursor
    uint64_t rank_stride;
    std::atomic<uint64_t> next;
    std::atomic<uint64_t> nonzero;
};

uint64_t rank_stride_of(const pn_plan &p) noexcept {
    return (p.rank_frame + 2 * 8 * p.rank_acc_limbs + p.cursor_bytes + 63) & ~uint64_t(63);
}

void phase_c_rank(void *ctx, unsigned rank, unsigned) {
    phase_c &C = *static_cast<phase_c *>(ctx);
    const pn_plan &P = *C.P;
    uint8_t *mem = C.rank_mem + uint64_t(rank) * C.rank_stride;
    frame fr(mem, P.rank_frame);
    limb *pos = reinterpret_cast<limb *>(mem + P.rank_frame), *neg = pos + P.rank_acc_limbs;
    void *cursor_mem = neg + P.rank_acc_limbs;
    const exec ex{fr, team_view{}};
    uint64_t nonzero = 0;
    for (;;) {
        uint64_t a = C.next.load(std::memory_order_relaxed), b;
        do {
            if (a > P.N) {
                C.nonzero.fetch_add(nonzero, std::memory_order_relaxed);
                return;
            }
            const uint64_t size = a / 32 > P.chunk_min ? a / 32 : P.chunk_min;
            b = a + size > P.N + 1 ? P.N + 1 : a + size;
        } while (!C.next.compare_exchange_weak(a, b, std::memory_order_relaxed));
        if (!C.sp) {   // a short range: k factored by trial division (the sieve's table costs more)
            for (uint64_t k = a; k < b; ++k) {
                const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), C.S->n);
                if (!hv.sign) continue;
                ++nonzero;
                term(*C.S, ex, k, hv, pos, neg, P.rank_acc_limbs);
            }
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
                const nt::hrr_value hv = nt::hrr_eval(k, f, C.S->n);
                if (!hv.sign) continue;
                ++nonzero;
                term(*C.S, ex, k, hv, pos, neg, P.rank_acc_limbs);
            }
    }
}

// a term's frame in limbs at work limbs W (its outputs, at most 14 values of W + 2 limbs, and the largest fp call's
// frame: exp at W limbs; div, mul, sin, cos stay within it): a bound, not yet the exact quote
uint64_t term_frame_bytes(int64_t W, unsigned threads) noexcept {
    plan::mul_limits ml;
    ml.threads = threads;
    plan::fp_exp_plan ep;
    uint64_t f = 0;
    if (W > plan::fp_inline_max && plan::fp_exp_query(W, false, ml, ep).ok()) f = ep.frame_bytes;
    return uint64_t(16 * (W + 4)) * 8 * 2 + 4 * f + (uint64_t(1) << 20);
}

}  // namespace

status pn_query(u128 n, const pn_limits &lim, pn_plan &p) noexcept {
    std::memset(&p, 0, sizeof p);
    p.n_lo = uint64_t(n), p.n_hi = uint64_t(n >> 64);
    p.threads = lim.threads ? lim.threads : 1;
    if (n <= pn_small_max) {
        p.small = 1;
        p.limbs = 2;
        p.frame_bytes = (pn_small_max + 1) * 16 + 64;
        p.radius = 0.0;
        if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes)
            return status{code::insufficient, subject::memory_bytes, 0, p.frame_bytes, lim.memory_bytes};
        return ok_status();
    }
    const numbers v = numbers_of(n);
    p.N = terms_for(v.nd);
    p.r_bound = rademacher(v.nd, double(p.N)) * (1 + 1e-9);
    int64_t lgN = 0;
    while ((uint64_t(1) << lgN) < p.N) ++lgN;
    p.e = lgN + 5;
    p.T = -p.e - 6;
    p.radius = double(p.r_bound) + double(p.N) * (std::ldexp(1.0, int(-p.e - 3)) + std::ldexp(1.0, int(-p.e - 1)));
    const double l1 = log2_bound(v, 1, 0, 1, 0);
    p.l1 = int64_t(std::ceil(l1));
    // the shared values (proofs 3): C and 1 / C within 2^(T - l1 - 64 - lgN), pi tighter by sqrt(24 n - 1)'s bits
    p.leps_ci = p.T - p.l1 - 64 - lgN;
    p.leps_c = p.leps_ci - 1;
    const int64_t ls = int64_t(std::ceil(0.5 * std::log2(24.0 * v.nd))) + 1;
    p.leps_pi = p.leps_c - ls - 3;
    p.leps_s = p.leps_c - 4;
    p.leps_g = int64_t(std::floor(v.log2g[0][1])) + p.T - p.l1 - 64;
    // the result: p(n) < 2^(l1 + e)
    p.limbs = uint64_t((p.l1 + 2) / 64 + 2);
    p.acc_limbs = uint64_t((p.l1 + p.e + 16 + 64) / 64 + 2);
    // phase B: terms of more than 2048 work limbs; exp's range bounds the first (fp_exp_kmax)
    p.kb = 0;
    while (p.kb < p.N && work_limbs(v, p.kb + 1, p.e) > 2048) ++p.kb;
    const int64_t W1 = work_limbs(v, 1, p.e);
    if (W1 > plan::fp_exp_kmax(false))
        return status{code::unsupported, subject::size_limit, spec::limit_fp_exp_limbs.id, 0, 0};
    const int64_t Wc = p.kb < p.N ? work_limbs(v, p.kb + 1, p.e) : 0;
    p.rank_acc_limbs = ((uint64_t((double(Wc) * 64 + double(p.e) + 128) / 64) + 3) + 7) & ~uint64_t(7);
    p.chunk_min = 256;
    p.root_max = p.kb;
    p.leps_e1 = p.T - int64_t(std::ceil(v.log2g[1][0] + 1.0)) - 2;
    // memory (a bound; the exact quote is the next step: docs/design/partitions.md 7)
    const unsigned th = p.threads;
    const uint64_t shared_bytes = uint64_t(10 * (W1 + 8)) * 8;
    uint64_t bphase = 0;
    for (uint64_t k = 1; k <= p.kb; k = k < 64 ? k + 1 : k + k / 8) {
        const uint64_t f = term_frame_bytes(work_limbs(v, k, p.e), th);
        if (f > bphase) bphase = f;
    }
    p.rank_frame = Wc ? (term_frame_bytes(Wc, 1) + 63) & ~uint64_t(63) : 0;
    p.sieve = p.N - p.kb > pn_sieve_min;
    if (p.sieve) {
        nt::poly_sieve_plan sp;
        const nt::poly_form form = nt::linear_form(1, 0);
        nt::poly_sieve_spec spec{&form, 1, p.kb + 1, p.N + 1, 0};
        nt::poly_sieve_limits sl;
        sl.threads = th;
        const status s = nt::poly_sieve_query(spec, sl, sp);
        if (!s.ok()) return s;
        p.sieve_bytes = sp.table_bytes + sp.prepare_bytes;
        p.cursor_bytes = sp.cursor_bytes;
    }
    const uint64_t cphase = p.kb < p.N ? th * ((p.rank_frame + 2 * 8 * p.rank_acc_limbs + p.cursor_bytes + 63) & ~uint64_t(63)) + p.sieve_bytes + (uint64_t(64) << 10) : 0;
    p.frame_bytes = shared_bytes + 2 * p.acc_limbs * 8 + (bphase > cphase ? bphase : cphase) + (uint64_t(4) << 20);
    // pi's own frame (the constants engine) before the rest exists
    {
        series::series_limits sl;
        sl.threads = th;
        series::series_switches sw;
        series::constant_plan cp;   // 62 KB on the machine stack (as the ball layer's constants)
        const status s = series::constant_query(series::constant_id::pi, p.leps_pi, sl, sw, cp);
        if (!s.ok()) return s;
        const uint64_t pf = cp.frame_bytes + uint64_t(cp.limbs) * 8 + sizeof(series::constant_plan) + 4096;
        if (pf > p.frame_bytes) p.frame_bytes = pf;
    }
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes)
        return status{code::insufficient, subject::memory_bytes, 0, p.frame_bytes, lim.memory_bytes};
    return ok_status();
}

status pn_execute(const pn_plan &p, const exec &e, limb *out, pn_report &rep) noexcept {
    std::memset(&rep, 0, sizeof rep);
    const u128 n = (u128(p.n_hi) << 64) | p.n_lo;
    frame &st = e.stack;
    frame_scope scope(st);
    if (p.small) {
        u128 *tab = st.take<u128>(pn_small_max + 1);
        const u128 v = small_p(uint64_t(n), tab);
        out[0] = uint64_t(v), out[1] = uint64_t(v >> 64);
        rep.limbs = out[1] ? 2 : 1;
        return ok_status();
    }
    shared S;
    S.v = numbers_of(n);
    S.e = p.e, S.T = p.T, S.n = n;
    const unsigned width = e.team.width ? (e.team.width < p.threads ? e.team.width : p.threads) : 1;
    const exec ex{st, width > 1 ? team_part(e.team, 0, width) : team_view{}};
    const uint64_t t0 = now_ns();
    // phase A: pi
    {
        series::series_limits sl;
        sl.threads = width;
        series::series_switches sw;
        series::constant_plan *cp = st.take<series::constant_plan>(1);
        must(series::constant_query(series::constant_id::pi, p.leps_pi, sl, sw, *cp));
        limb *z = st.take<limb>(size_t(cp->limbs));
        const fxr r = series::constant_execute(*cp, ex, z);
        S.pi = fx{z, r.e, r.ns};
    }
    rep.ns_pi = now_ns() - t0;
    // sqrt(24 n - 1), C = pi s / 6, 1 / C
    limb m24[2];
    {
        const u128 m = n * 24 - 1;
        m24[0] = uint64_t(m), m24[1] = uint64_t(m >> 64);
    }
    const fx mf{m24, m24[1] ? 2 : 1, uint64_t(m24[1] ? 2 : 1)};
    limb *zs = st.take<limb>(size_t(fp::sqrt_need(mf, p.leps_s)) + 1);
    fxr rs;
    must(fp::sqrt(ex, rs, zs, mf, p.leps_s));
    const fx s{zs, rs.e, rs.ns};
    limb *zps = st.take<limb>(size_t(fp::mul_need(S.pi, s, p.leps_c - 2)) + 1);
    fxr rps;
    must(fp::mul(ex, rps, zps, S.pi, s, p.leps_c - 2));
    const fx ps{zps, rps.e, rps.ns};
    static const limb six_w = 6;
    const fx six{&six_w, 1, 1};
    limb *zC = st.take<limb>(size_t(fp::div_need(ps, six, p.leps_c - 1)) + 1);
    fxr rC;
    must(fp::div(ex, rC, zC, ps, six, p.leps_c - 1));
    S.C = fx{zC, rC.e, rC.ns};
    limb *zCi = st.take<limb>(size_t(fp::inv_need(S.C, p.leps_ci - 1)) + 1);
    fxr rCi;
    must(fp::inv(ex, rCi, zCi, S.C, p.leps_ci - 1));
    S.Cinv = fx{zCi, rCi.e, rCi.ns};
    // G[r3][r2] = 4 sqrt(3^r3 / 2^r2) / (24 n - 1)
    {
        static const limb four_w = 4, three_w = 3, two_w = 2;
        const fx four{&four_w, 1, 1}, three{&three_w, 1, 1}, two{&two_w, 1, 1};
        const int64_t lg = p.leps_g - 8;
        limb *zq = st.take<limb>(size_t(fp::div_need(four, mf, lg)) + 1);
        fxr rq;
        must(fp::div(ex, rq, zq, four, mf, lg));
        const fx q{zq, rq.e, rq.ns};
        limb *z3 = st.take<limb>(size_t(fp::sqrt_need(three, lg)) + 1), *z2 = st.take<limb>(size_t(fp::sqrt_need(two, lg)) + 1);
        fxr r3, r2;
        must(fp::sqrt(ex, r3, z3, three, lg));
        must(fp::sqrt(ex, r2, z2, two, lg));
        const fx q3{z3, r3.e, r3.ns}, q2{z2, r2.e, r2.ns};
        // sqrt(1/2) = sqrt 2 / 2: the same limbs one bit lower: take sqrt 2 times q, then halve by the shift below
        S.G[0][0] = q;
        limb *zg10 = st.take<limb>(size_t(fp::mul_need(q, q3, p.leps_g)) + 1);
        fxr rg10;
        must(fp::mul(ex, rg10, zg10, q, q3, p.leps_g));
        S.G[1][0] = fx{zg10, rg10.e, rg10.ns};
        limb *zh = st.take<limb>(size_t(fp::div_need(q2, two, lg)) + 1);
        fxr rh;
        must(fp::div(ex, rh, zh, q2, two, lg));
        const fx h{zh, rh.e, rh.ns};   // sqrt(1/2)
        limb *zg01 = st.take<limb>(size_t(fp::mul_need(q, h, p.leps_g)) + 1);
        fxr rg01;
        must(fp::mul(ex, rg01, zg01, q, h, p.leps_g));
        S.G[0][1] = fx{zg01, rg01.e, rg01.ns};
        limb *zg11 = st.take<limb>(size_t(fp::mul_need(S.G[1][0], h, p.leps_g)) + 1);
        fxr rg11;
        must(fp::mul(ex, rg11, zg11, S.G[1][0], h, p.leps_g));
        S.G[1][1] = fx{zg11, rg11.e, rg11.ns};
    }
    // the accumulators
    limb *pos = st.take<limb>(size_t(p.acc_limbs)), *neg = st.take<limb>(size_t(p.acc_limbs));
    std::memset(pos, 0, p.acc_limbs * 8);
    std::memset(neg, 0, p.acc_limbs * 8);
    uint64_t nonzero = 0;
    if (p.root_max) {
        limb *zE = st.take<limb>(size_t(fp::exp_need(S.C, p.leps_e1)) + 1);
        fxr rE;
        must(fp::exp(ex, rE, zE, S.C, p.leps_e1));
        S.E1 = fx{zE, rE.e, rE.ns};
        S.root_max = p.root_max;
    }
    const uint64_t t1 = now_ns();
    rep.ns_shared = t1 - t0;
    // phase B
    for (uint64_t k = 1; k <= p.kb; ++k) {
        const nt::hrr_value hv = nt::hrr_eval(k, factor_small(k), n);
        if (!hv.sign) continue;
        ++nonzero;
        term(S, ex, k, hv, pos, neg, p.acc_limbs);
    }
    const uint64_t t2 = now_ns();
    rep.ns_big = t2 - t1;
    // phase C
    if (p.kb < p.N) {
        frame_scope cs(st);
        phase_c C;
        C.S = &S;
        C.P = &p;
        C.sp = nullptr;
        if (p.sieve) {
            nt::poly_sieve_plan *sp = st.take<nt::poly_sieve_plan>(1);
            const nt::poly_form form = nt::linear_form(1, 0);
            nt::poly_sieve_spec spec{&form, 1, p.kb + 1, p.N + 1, 0};
            nt::poly_sieve_limits sl;
            sl.threads = width;
            must(nt::poly_sieve_query(spec, sl, *sp));
            void *table = st.take(size_t(sp->table_bytes), 64);
            C.roots = nt::poly_sieve_prepare(*sp, ex, table);
            C.sp = sp;
        }
        C.rank_stride = rank_stride_of(p);
        C.rank_mem = static_cast<uint8_t *>(st.take(size_t(C.rank_stride * width), 64));
        for (unsigned r = 0; r < width; ++r)
            std::memset(C.rank_mem + r * C.rank_stride + p.rank_frame, 0, 2 * 8 * p.rank_acc_limbs);
        C.next.store(p.kb + 1);
        C.nonzero.store(0);
        if (width > 1) team_run(ex.team, phase_c_rank, &C);
        else phase_c_rank(&C, 0, 1);
        nonzero += C.nonzero.load();
        for (unsigned r = 0; r < width; ++r) {
            const limb *rp = reinterpret_cast<const limb *>(C.rank_mem + r * C.rank_stride + p.rank_frame);
            acc_add(pos, p.acc_limbs, rp, p.rank_acc_limbs);
            acc_add(neg, p.acc_limbs, rp + p.rank_acc_limbs, p.rank_acc_limbs);
        }
    }
    rep.ns_rest = now_ns() - t2;
    // the sum: pos - neg = S 2^e; p(n) = round(S); the check |S - p(n)| <= radius
    const limb borrow = core::sub_n(pos, pos, neg, size_t(p.acc_limbs));
    SBN4_REQUIRE(!borrow, "pn: a positive sum");
    (void)borrow;
    const int64_t q = p.e >> 6, b = p.e & 63;
    // the fraction's top 64 bits and the half
    const limb frac_top = b ? (pos[q] << (64 - b)) | (q ? pos[q - 1] >> b : 0) : (q ? pos[q - 1] : 0);
    const bool up = frac_top >> 63;
    const double frac = std::ldexp(double(frac_top >> 11), -53);
    rep.distance = up ? 1.0 - frac : frac;
    rep.radius = p.radius;
    rep.terms_nonzero = nonzero;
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
    rep.limbs = ol;
    if (!(double(rep.distance) <= double(p.radius)))
        return status{code::integrity, subject::none, 0, 0, 0};
    return ok_status();
}

}  // namespace sbn4::partitions
