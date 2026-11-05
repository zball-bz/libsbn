// SPDX-License-Identifier: LGPL-3.0-or-later
// exp's basis (series/exp_basis.hpp; docs/proofs/fp-exp.md 21-23).
#include "series/exp_basis.hpp"
#include "common/check.hpp"
#include "core/fp/exp_parts.hpp"
#include "core/word.hpp"
#include "series/gen/exp_basis_pairs.hpp"
#include "series/logn.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sbn4::series {
namespace {

using fp::fxr;
using fp::limb;
using i128 = __int128;
constexpr unsigned NMAX = plan::fp_exp_basis_primes_max;
constexpr unsigned TB = gen::exp_basis_table_primes;   // the table's primes (to 97)
constexpr uint64_t take_bytes(uint64_t bytes) noexcept { return bytes + 63; }

status unsupported(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.needed = needed, s.limit = limit;
    return s;
}
status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}

void first_primes(unsigned n, uint64_t *p) noexcept {
    unsigned m = 0;
    for (uint64_t c = 2; m < n; ++c) {
        bool prime = true;
        for (unsigned i = 0; i < m && p[i] * p[i] <= c; ++i)
            if (c % p[i] == 0) prime = false;
        if (prime) p[m++] = c;
    }
}
int64_t omega_of(unsigned j, uint64_t p) noexcept { return j == 0 ? 8 : std::lround(16 * std::log2(double(p))); }

// ---- the pairs and their exponents ----
struct pairs {
    unsigned n;
    uint64_t u[NMAX], v[NMAX];
    uint32_t kind[NMAX];
    int8_t e[NMAX][NMAX];   // row i: u_i / v_i's exponents over the primes
};
// m's exponents over p[0 .. n) into e (sign s); false if another prime divides it
bool exps(uint64_t m, const uint64_t *p, unsigned n, int s, int8_t *e) noexcept {
    for (unsigned j = 0; j < n && m > 1; ++j)
        while (m % p[j] == 0) m /= p[j], e[j] = int8_t(e[j] + s);
    return m == 1;
}
bool pairs_of(unsigned n, const uint64_t *p, pairs &P) noexcept {
    P.n = n;
    std::memset(P.e, 0, sizeof P.e);
    const unsigned nb = std::min(n, TB);
    for (unsigned i = 0; i < nb; ++i) {
        const gen::exp_basis_pair &t = gen::exp_basis_pairs[gen::exp_basis_first[nb - 1] + i];
        P.u[i] = t.u, P.v[i] = t.v;
    }
    for (unsigned j = nb; j < n; ++j) {   // a prime above 97: the cheapest relation within the n primes
        log_term c[24];
        const unsigned m = log_prime_relations(p[j], c, 24);
        double best = 0;
        bool found = false;
        for (unsigned i = 0; i < m; ++i) {
            int8_t t[NMAX] = {};
            if (!exps(c[i].u, p, n, 1, t) || !exps(c[i].v, p, n, -1, t) || !t[j]) continue;
            uint32_t kind;
            const double cost = log_pair_cost(c[i].u, c[i].v, kind);
            if (!found || cost < best) best = cost, found = true, P.u[j] = c[i].u, P.v[j] = c[i].v;
        }
        if (!found) return false;
    }
    for (unsigned i = 0; i < n; ++i) {
        if (!exps(P.u[i], p, n, 1, P.e[i]) || !exps(P.v[i], p, n, -1, P.e[i])) return false;
        (void)log_pair_cost(P.u[i], P.v[i], P.kind[i]);
    }
    for (unsigned j = nb; j < n; ++j)   // (the substitution's: row j on the primes before j and itself only)
        for (unsigned l = j + 1; l < n; ++l)
            if (P.e[j][l]) return false;
    return true;
}

// ---- the exact inverse of the first nb pairs' exponents: log p_j = sum_i (num_ji / den_j) log(u_i / v_i) ----
struct rat {
    i128 n, d;   // d > 0, lowest terms
};
constexpr i128 rat_limit = i128(1) << 100;
i128 gcd128(i128 a, i128 b) noexcept {
    a = a < 0 ? -a : a, b = b < 0 ? -b : b;
    while (b) {
        const i128 t = a % b;
        a = b, b = t;
    }
    return a;
}
bool make(i128 n, i128 d, rat &r) noexcept {
    if (d < 0) n = -n, d = -d;
    const i128 g = n ? gcd128(n, d) : d;
    n /= g, d /= g;
    if (n >= rat_limit || n <= -rat_limit || d >= rat_limit) return false;
    r = rat{n, d};
    return true;
}
// a - f b
bool sub_mul(const rat &a, const rat &f, const rat &b, rat &out) noexcept {
    rat fb;
    {
        const i128 g1 = f.n ? gcd128(f.n, b.d) : 1, g2 = b.n ? gcd128(b.n, f.d) : 1;
        if (!make((f.n / g1) * (b.n / g2), (f.d / g2) * (b.d / g1), fb)) return false;
    }
    const i128 g = gcd128(a.d, fb.d), l = a.d / g;
    if (l > rat_limit / (fb.d > 0 ? fb.d : 1)) return false;
    return make(a.n * (fb.d / g) - fb.n * l, l * fb.d, out);
}
struct inverse {
    unsigned nb;
    int64_t num[TB][TB], den[TB];
};
// Gauss-Jordan on [E | I] (pivot: the first nonzero at or below the row; the generator replays it), then each row of
// E^-1 over its least common denominator; false outside the 128-bit rationals or the words
bool inverse_of(const pairs &P, unsigned nb, rat (*A)[2 * TB], inverse &X) noexcept {
    X.nb = nb;
    for (unsigned i = 0; i < nb; ++i)
        for (unsigned j = 0; j < 2 * nb; ++j) A[i][j] = rat{j < nb ? P.e[i][j] : i128(j - nb == i), 1};
    for (unsigned c = 0; c < nb; ++c) {
        unsigned piv = c;
        while (piv < nb && A[piv][c].n == 0) ++piv;
        if (piv == nb) return false;
        if (piv != c)
            for (unsigned j = 0; j < 2 * nb; ++j) std::swap(A[c][j], A[piv][j]);
        const rat pv = A[c][c];
        for (unsigned j = 0; j < 2 * nb; ++j)   // row c / pv
            if (!make(A[c][j].n * pv.d, A[c][j].d * pv.n, A[c][j])) return false;
        for (unsigned i = 0; i < nb; ++i) {
            if (i == c || A[i][c].n == 0) continue;
            const rat f = A[i][c];
            for (unsigned j = 0; j < 2 * nb; ++j)
                if (!sub_mul(A[i][j], f, A[c][j], A[i][j])) return false;
        }
    }
    for (unsigned j = 0; j < nb; ++j) {
        i128 l = 1;
        for (unsigned i = 0; i < nb; ++i) {
            const i128 d = A[j][nb + i].d;
            l = l / gcd128(l, d) * d;
            if (l >= (i128(1) << 62)) return false;
        }
        X.den[j] = int64_t(l);
        for (unsigned i = 0; i < nb; ++i) {
            const i128 v = A[j][nb + i].n * (l / A[j][nb + i].d);
            if (v >= (i128(1) << 62) || v <= -(i128(1) << 62)) return false;
            X.num[j][i] = int64_t(v);
        }
    }
    return true;
}

// ---- the plan's derived quantities (the query and the build: the same) ----
struct shape {
    uint64_t p[NMAX];
    int64_t omega[NMAX];
    unsigned nb;
    int64_t gl, L, leps, wmax, sigma_max, wl;
    uint32_t levels;
};
// the error bound (units of B^-L) of each log after the combination: the series' 2^-2 and the truncation's 1 per
// pair, the divisions' 1
bool shape_of(unsigned n, int64_t k, const pairs &P, const inverse &X, shape &S) noexcept {
    double mx = 0, err[NMAX];
    for (unsigned j = 0; j < S.nb; ++j) {
        double s = 0;
        for (unsigned i = 0; i < S.nb; ++i) s += std::fabs(double(X.num[j][i]));
        err[j] = 1.25 * s / double(X.den[j]) + 1;
        mx = std::max(mx, err[j]);
    }
    for (unsigned j = S.nb; j < n; ++j) {
        double s = 1.25;
        for (unsigned l = 0; l < j; ++l) s += std::fabs(double(P.e[j][l])) * err[l];
        err[j] = s / std::fabs(double(P.e[j][j])) + 1;
        mx = std::max(mx, err[j]);
    }
    if (!(mx < 0x1p500)) return false;
    // within 2^-10 B^(L - k - 4): gl guard limbs with 2^(64 gl - 10) > mx
    S.gl = 1;
    while (std::ldexp(1.0, int(64 * S.gl - 10)) <= mx) ++S.gl;
    S.L = k + 4 + S.gl;
    S.leps = -64 * S.L - 2;
    S.wmax = std::min<int64_t>(64 * (k + 2), plan::fp_exp_basis_wcap);
    // the levels: to sigma_max = n log2(16 wmax / sqrt(n)) - sum_j log2 omega_j + 32 (the lattice's determinant at
    // sigma is about 2^sigma prod_j omega_j: its reduced vectors' length 2^(sigma / n) (prod omega)^(1 / n) reaches a
    // weight of wmax there; docs/proofs/fp-exp.md 22), within the residuals' limbs
    double lo = 0;
    for (unsigned j = 0; j < n; ++j) lo += std::log2(double(S.omega[j]));
    double sm = double(n) * std::log2(16.0 * double(S.wmax) / std::sqrt(double(n))) - lo + 32;
    sm = std::min(sm, 64.0 * 22 - 128);
    const int64_t st = plan::fp_exp_basis_step;
    S.levels = uint32_t(std::max<int64_t>(1, (int64_t(std::ceil(sm)) + st - 1) / st));
    S.sigma_max = int64_t(S.levels) * st;
    S.wl = std::min<int64_t>(S.L, (S.sigma_max + 127) / 64 + 2);
    return true;
}

// the build's own buffers (bytes, in order)
struct own {
    uint64_t plan, z, A, X, U, E, v, mu, Bn;
};
own own_of(unsigned n, unsigned nb, int64_t zroom, int64_t wl) noexcept {
    own o;
    o.plan = sizeof(constant_plan);
    o.z = uint64_t(zroom) * 8;
    o.A = uint64_t(nb) * 2 * TB * sizeof(rat);
    o.X = sizeof(inverse);
    o.U = uint64_t(n) * n * 8;
    o.E = uint64_t(n) * uint64_t(wl + 2) * 8;
    o.v = uint64_t(n) * (n + 1) * 8 * 2;   // the vectors and their Gram-Schmidt
    o.mu = uint64_t(n) * n * 8;
    o.Bn = uint64_t(n) * 8;
    return o;
}
uint64_t own_bytes(const own &o) noexcept {
    return take_bytes(o.plan) + take_bytes(o.z) + take_bytes(o.A) + take_bytes(o.X) + take_bytes(o.U) +
           take_bytes(o.E) + take_bytes(o.v) + take_bytes(o.mu) + take_bytes(o.Bn);
}

// the constant layer's formula of log(u / v)
constant_formula pair_formula(uint64_t u, uint64_t v, uint32_t kind) noexcept {
    log_formula f{};
    f.n = 0, f.count = 1, f.d = 1;
    f.term[0] = log_term{u, v, 1, kind, 0};
    constant_formula c = log_constant(f);
    c.log2_value = std::log2(std::log(double(u) / double(v))) + 1e-6;
    return c;
}

// ---- the combination into the rows (L + 1 limbs, two's complement during it) ----
// row += a A (a signed word), A = r's value (z) on the row's grid B^-L, truncated below it
void add_scaled(limb *row, int64_t L, const limb *z, const fxr &r, int64_t a) noexcept {
    const int64_t nz = int64_t(fp::len(r.ns));
    const int64_t at = L + r.e - nz;   // z[0]'s position in the row
    const int64_t s = at < 0 ? -at : 0, o = at < 0 ? 0 : at;
    const int64_t m = std::min<int64_t>(nz - s, L + 1 - o);
    if (m <= 0) return;
    const limb w = limb(a < 0 ? -a : a);
    if (a > 0) {
        const limb cy = core::addmul_1(row + o, z + s, size_t(m), w);
        if (cy && o + m < L + 1) core::add_1(row + o + m, size_t(L + 1 - o - m), cy);
    } else {
        const limb bw = core::submul_1(row + o, z + s, size_t(m), w);
        if (bw && o + m < L + 1) core::sub_1(row + o + m, size_t(L + 1 - o - m), bw);
    }
}
void negate(limb *row, int64_t n) noexcept {
    unsigned long long cy = 1;
    for (int64_t i = 0; i < n; ++i) row[i] = __builtin_addcll(~row[i], 0, cy, &cy);
}
// row /= d (d nonzero; truncated toward zero), the value nonnegative after it
void divide_signed(limb *row, int64_t n, int64_t d) noexcept {
    const bool neg = (row[n - 1] >> 63) != (d < 0);
    if (row[n - 1] >> 63) negate(row, n);
    (void)core::fp::xp::div1(row, row, n, limb(d < 0 ? -d : d));
    if (neg) negate(row, n);
    SBN4_INVARIANT(!(row[n - 1] >> 63), "exp basis: a log is positive");
}

// ---- the lattice levels (LLL, then Babai's data) ----
struct lattice {
    unsigned n;
    int64_t wl, L;
    const limb *logs;   // the rows
    const int64_t *om;
    int64_t *U;         // n x n
    limb *E;            // n x (wl + 2): sum_j U_kj log p_j's top wl fraction limbs, two's complement
    double *v, *bs;     // n x (n + 1)
    double *mu, *Bn;
    int64_t sigma;

    int64_t *u(unsigned k) const noexcept { return U + uint64_t(k) * n; }
    limb *e(unsigned k) const noexcept { return E + uint64_t(k) * (wl + 2); }
    double *vec(unsigned k) const noexcept { return v + uint64_t(k) * (n + 1); }
    double last(unsigned k) const noexcept {   // E_k 2^sigma
        const limb *a = e(k);
        const bool neg = a[wl + 1] >> 63;
        auto at = [&](int64_t j) { return neg ? ~a[j] : a[j]; };
        int64_t i = wl + 1;
        while (i > 0 && !at(i)) --i;
        double d = 0;
        for (int64_t j = i; j >= 0 && j >= i - 1; --j) d += std::ldexp(double(at(j)), int(64 * (j - wl) + sigma));
        return neg ? -d : d;
    }
    void refresh(unsigned k) noexcept {
        double *x = vec(k);
        for (unsigned j = 0; j < n; ++j) x[j] = double(om[j]) * double(u(k)[j]);
        x[n] = last(k);
    }
    double dot(const double *a, const double *b) const noexcept {
        double s = 0;
        for (unsigned j = 0; j <= n; ++j) s += a[j] * b[j];
        return s;
    }
    // b_k -= q b_l (exact coefficients and residual)
    void sub(unsigned k, unsigned l, int64_t q) noexcept {
        for (unsigned j = 0; j < n; ++j) u(k)[j] -= q * u(l)[j];
        if (q > 0) (void)core::submul_1(e(k), e(l), size_t(wl + 2), limb(q));
        else (void)core::addmul_1(e(k), e(l), size_t(wl + 2), limb(-q));
        refresh(k);
    }
    void swap_rows(unsigned a, unsigned b) noexcept {
        for (unsigned j = 0; j < n; ++j) std::swap(u(a)[j], u(b)[j]);
        for (int64_t j = 0; j < wl + 2; ++j) std::swap(e(a)[j], e(b)[j]);
        for (unsigned j = 0; j <= n; ++j) std::swap(vec(a)[j], vec(b)[j]);
    }
    double &M(unsigned i, unsigned j) const noexcept { return mu[uint64_t(i) * n + j]; }
    // Cohen's algorithm 2.6.3 (floating Gram-Schmidt, delta 0.99); false past the iteration cap or coefficients past
    // 2^40
    bool reduce() noexcept {
        if (n == 1) return true;
        unsigned k = 1, kmax = 0;
        Bn[0] = dot(vec(0), vec(0));
        const uint64_t cap = 4000ull * n * n;
        auto red = [&](unsigned a, unsigned l) {
            const double m = M(a, l);
            if (std::fabs(m) <= 0.5) return true;
            if (!(std::fabs(m) < 0x1p40)) return false;
            const int64_t q = int64_t(std::nearbyint(m));
            sub(a, l, q);
            M(a, l) -= double(q);
            for (unsigned i = 0; i < l; ++i) M(a, i) -= double(q) * M(l, i);
            return true;
        };
        for (uint64_t it = 0; k < n; ++it) {
            if (it > cap) return false;
            if (k > kmax) {
                kmax = k;
                for (unsigned j = 0; j < k; ++j) {
                    double s = dot(vec(k), vec(j));
                    for (unsigned i = 0; i < j; ++i) s -= M(j, i) * M(k, i) * Bn[i];
                    M(k, j) = s / Bn[j];
                }
                double b = dot(vec(k), vec(k));
                for (unsigned j = 0; j < k; ++j) b -= M(k, j) * M(k, j) * Bn[j];
                Bn[k] = b;
            }
            if (!red(k, k - 1)) return false;
            if (Bn[k] < (0.99 - M(k, k - 1) * M(k, k - 1)) * Bn[k - 1]) {
                swap_rows(k, k - 1);
                for (unsigned j = 0; j + 1 < k; ++j) std::swap(M(k, j), M(k - 1, j));
                const double m = M(k, k - 1), B = Bn[k] + m * m * Bn[k - 1];
                M(k, k - 1) = m * Bn[k - 1] / B;
                Bn[k] = Bn[k - 1] * Bn[k] / B;
                Bn[k - 1] = B;
                for (unsigned i = k + 1; i <= kmax; ++i) {
                    const double t = M(i, k);
                    M(i, k) = M(i, k - 1) - m * t;
                    M(i, k - 1) = t + M(k, k - 1) * M(i, k);
                }
                if (k > 1) --k;
            } else {
                for (unsigned l = k - 1; l-- > 0;)
                    if (!red(k, l)) return false;
                ++k;
            }
        }
        return true;
    }
    // the level's record: sigma, U (int32), Q = b*_i / |b*_i|^2, vl (fresh Gram-Schmidt); false if U leaves int32
    bool store(uint64_t *w) noexcept {
        for (uint64_t i = 0; i < uint64_t(n) * n; ++i)
            if (U[i] > INT32_MAX || U[i] < -INT32_MAX) return false;
        const uint64_t uw = (uint64_t(n) * n + 1) / 2;
        w[0] = uint64_t(sigma);
        int32_t *Uo = reinterpret_cast<int32_t *>(w + 1);
        std::memset(Uo, 0, uw * 8);
        for (uint64_t i = 0; i < uint64_t(n) * n; ++i) Uo[i] = int32_t(U[i]);
        double *Q = reinterpret_cast<double *>(w + 1 + uw), *vl = Q + uint64_t(n) * (n + 1);
        for (unsigned i = 0; i < n; ++i) {
            double *b = bs + uint64_t(i) * (n + 1);
            for (unsigned j = 0; j <= n; ++j) b[j] = vec(i)[j];
            for (unsigned l = 0; l < i; ++l) {
                const double *c = bs + uint64_t(l) * (n + 1);
                const double m = dot(vec(i), c) / dot(c, c);
                for (unsigned j = 0; j <= n; ++j) b[j] -= m * c[j];
            }
            const double bb = dot(b, b);
            for (unsigned j = 0; j <= n; ++j) Q[uint64_t(i) * (n + 1) + j] = b[j] / bb;
            vl[i] = vec(i)[n];
        }
        return true;
    }
};

}  // namespace

status exp_basis_query(unsigned n, int64_t k, const series_limits &lim, exp_basis_plan &p) noexcept {
    p = exp_basis_plan{};
    if (n < 1 || n > NMAX) return unsupported(n, NMAX);
    if (k < 1 || k > plan::fp_exp_kmax(false)) return unsupported(uint64_t(k), uint64_t(plan::fp_exp_kmax(false)));
    shape S;
    first_primes(n, S.p);
    for (unsigned j = 0; j < n; ++j) S.omega[j] = omega_of(j, S.p[j]);
    pairs P;
    if (!pairs_of(n, S.p, P)) return unsupported(n, NMAX);
    S.nb = std::min(n, TB);
    // (the inverse's work matrix on the machine stack here: 25 x 50 rationals, 40 KB)
    rat A[TB][2 * TB];
    inverse X;
    if (!inverse_of(P, S.nb, A, X) || !shape_of(n, k, P, X, S)) return unsupported(n, NMAX);
    p.n = n, p.k = k, p.L = S.L, p.leps = S.leps, p.wmax = S.wmax, p.levels = S.levels;
    p.threads = std::max(lim.threads, 1u);
    p.bytes = plan::fp_exp_basis_bytes(n, S.L, S.levels);
    // each pair's constant: the frame and the result's room at the largest
    uint64_t cf = 0;
    int64_t zroom = 0;
    series_limits sl = lim;
    sl.memory_bytes = 0;
    for (unsigned i = 0; i < n; ++i) {   // (one constant plan on the machine stack at a time)
        constant_plan cp;
        if (const status s = constant_query(pair_formula(P.u[i], P.v[i], P.kind[i]), S.leps, sl, series_switches{}, cp);
            !s.ok())
            return s;
        cf = std::max(cf, cp.frame_bytes);
        zroom = std::max(zroom, cp.limbs);
    }
    p.frame_bytes = own_bytes(own_of(n, S.nb, zroom, S.wl)) + cf;
    if (lim.memory_bytes && lim.memory_bytes < p.frame_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    return ok_status();
}

void exp_basis_build(const exp_basis_plan &p, const exec &e, void *out) noexcept {
    SBN4_REQUIRE(out && !(reinterpret_cast<uintptr_t>(out) & 63), "exp basis: a 64-byte aligned block");
    const unsigned n = p.n;
    shape S;
    first_primes(n, S.p);
    for (unsigned j = 0; j < n; ++j) S.omega[j] = omega_of(j, S.p[j]);
    pairs P;
    S.nb = std::min(n, TB);
    frame_scope scope(e.stack);
    // (the query's sizes: the same derivation; the constant plans are re-queried, pure and the same)
    int64_t zroom = 0;   // (the largest result room, as the query's)
    auto *cp = e.stack.take<constant_plan>(1);
    rat(*A)[2 * TB] = reinterpret_cast<rat(*)[2 * TB]>(e.stack.take<rat>(size_t(S.nb) * 2 * TB));
    auto *X = e.stack.take<inverse>(1);
    const bool ok = pairs_of(n, S.p, P) && inverse_of(P, S.nb, A, *X) && shape_of(n, p.k, P, *X, S);
    SBN4_INVARIANT(ok && S.L == p.L && S.levels == p.levels, "exp basis: the plan's shape");
    for (unsigned i = 0; i < n; ++i) {
        series_limits sl{0, p.threads};
        const status s = constant_query(pair_formula(P.u[i], P.v[i], P.kind[i]), S.leps, sl, series_switches{}, *cp);
        SBN4_INVARIANT(s.ok(), "exp basis: a pair's plan");
        zroom = std::max(zroom, cp->limbs);
    }
    limb *z = e.stack.take<limb>(size_t(zroom));
    int64_t *U = e.stack.take<int64_t>(size_t(n) * n);
    limb *E = e.stack.take<limb>(size_t(n) * size_t(S.wl + 2));
    double *v = e.stack.take<double>(size_t(n) * (n + 1) * 2);
    double *mu = e.stack.take<double>(size_t(n) * n);
    double *Bn = e.stack.take<double>(size_t(n));

    // the block: head, primes, omega, logs, levels
    std::memset(out, 0, sizeof(plan::fp_exp_basis_head));
    uint64_t *w = static_cast<uint64_t *>(out) + sizeof(plan::fp_exp_basis_head) / 8;
    for (unsigned j = 0; j < n; ++j) w[j] = S.p[j], w[n + j] = uint64_t(S.omega[j]);
    limb *logs = w + 2 * uint64_t(n);
    const int64_t L = S.L, rl = L + 1;
    std::memset(logs, 0, size_t(n) * size_t(rl) * 8);
    auto row = [&](unsigned j) { return logs + uint64_t(j) * uint64_t(rl); };
    auto pair_log = [&](unsigned i, fxr &r) {
        series_limits sl{0, p.threads};
        const status s = constant_query(pair_formula(P.u[i], P.v[i], P.kind[i]), S.leps, sl, series_switches{}, *cp);
        SBN4_INVARIANT(s.ok(), "exp basis: a pair's plan");
        r = constant_execute(*cp, e, z);
    };
    // the first nb: sum_i num_ji log(u_i / v_i), then / den_j
    for (unsigned i = 0; i < S.nb; ++i) {
        fxr r;
        pair_log(i, r);
        for (unsigned j = 0; j < S.nb; ++j)
            if (X->num[j][i]) add_scaled(row(j), L, z, r, X->num[j][i]);
    }
    for (unsigned j = 0; j < S.nb; ++j) divide_signed(row(j), rl, X->den[j]);
    // the others: (log(u_j / v_j) - sum_(l < j) e_jl log p_l) / e_jj
    for (unsigned j = S.nb; j < n; ++j) {
        fxr r;
        pair_log(j, r);
        add_scaled(row(j), L, z, r, 1);
        for (unsigned l = 0; l < j; ++l) {
            const int64_t a = P.e[j][l];
            if (!a) continue;
            if (a > 0) (void)core::submul_1(row(j), row(l), size_t(rl), limb(a));
            else (void)core::addmul_1(row(j), row(l), size_t(rl), limb(-a));
        }
        divide_signed(row(j), rl, P.e[j][j]);
    }

    // the levels
    uint64_t *lv = logs + uint64_t(n) * uint64_t(rl);
    const uint64_t lw = plan::fp_exp_basis_level_words(n);
    std::memset(lv, 0, size_t(S.levels) * lw * 8);
    lattice T{n, S.wl, L, logs, S.omega, U, E, v, v + uint64_t(n) * (n + 1), mu, Bn, 0};
    for (unsigned k = 0; k < n; ++k) {
        for (unsigned j = 0; j < n; ++j) T.u(k)[j] = k == j;
        std::memcpy(T.e(k), row(k) + (L - S.wl), size_t(S.wl + 1) * 8);   // top wl fraction limbs, the integer limb
        T.e(k)[S.wl + 1] = 0;
    }
    for (uint32_t i = 0; i < S.levels; ++i) {
        T.sigma = plan::fp_exp_basis_step * int64_t(i + 1);
        for (unsigned k = 0; k < n; ++k) T.refresh(k);
        if (!T.reduce() || !T.store(lv + uint64_t(i) * lw)) {
            lv[uint64_t(i) * lw] = 0;   // (sigma 0: the levels end here)
            break;
        }
    }

    plan::fp_exp_basis_head h{};
    h.magic = plan::fp_exp_basis_magic;
    h.version = plan::fp_exp_basis_version;
    h.n = n;
    h.k = p.k;
    h.L = L;
    h.levels = S.levels;
    h.wmax = S.wmax;
    h.bytes = p.bytes;
    std::memcpy(out, &h, sizeof h);
    h.check = plan::fp_exp_basis_hash(out, p.bytes);
    std::memcpy(out, &h, sizeof h);
}

}  // namespace sbn4::series
