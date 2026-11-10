// Probe (docs/design/special-gamma.md 4.1): exact Bernoulli numbers B_n = N_n / D_n for even n in [lo, hi] by the zeta
// series run backwards, one rank: |N_n| = 2 n! D_n zeta(n) / (2 pi)^n, zeta(n) = (1 - 2^-n)^-1 sum_{j odd} j^-n.
//   - the odd powers P_j = floor(2^F j^-n) (primes by exact powers, composites as fixed-point products), each step
//     n -> n - 2 multiplied by j^2 (its own limbs only), the error of each tracked (ulps, times j^2 per step);
//   - the prefactor A_n = 2 n! / (2 pi)^n as an L-limb mantissa, each step times (2 pi)^2 / (n (n - 1));
//   - N_n = round(A_n D_n zeta(n)); the distance of the computed value to the integer is the actual error (reported);
//   - a block restarts (new powers, new prefactor) where the tracked error or the tail no longer fits the guard bits.
// usage: bp lo hi [guard_bits]    prints time, blocks, the largest distance, an FNV hash of the numerators
#include "api/div.hpp"
#include "api/mul.hpp"
#include "core/div_short.hpp"
#include "core/word.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4;
using limb = uint64_t;
using vec = std::vector<limb>;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void trim(vec &a) { while (!a.empty() && !a.back()) a.pop_back(); }
static const exec *E;
static vec mulv(const vec &a, const vec &b) {
    if (a.empty() || b.empty()) return {};
    vec r(a.size() + b.size());
    if (!sbn4::mul(*E, r.data(), a.data(), a.size(), b.data(), b.size()).ok()) std::abort();
    trim(r);
    return r;
}
static vec powv(limb base, uint64_t n) {   // base^n exactly
    vec r{1}, b{base};
    while (n) {
        if (n & 1) r = mulv(r, b);
        n >>= 1;
        if (n) b = mulv(b, b);
    }
    return r;
}
static vec factorial(uint64_t lo, uint64_t hi) {   // prod (lo, hi]
    if (hi - lo <= 16) {
        vec r{1};
        for (uint64_t k = lo + 1; k <= hi; ++k) {
            limb c = core::mul_1(r.data(), r.data(), r.size(), k);
            if (c) r.push_back(c);
        }
        return r;
    }
    const uint64_t m = (lo + hi) / 2;
    return mulv(factorial(lo, m), factorial(m, hi));
}
static double log2v(const vec &a) {
    if (a.empty()) return -1e300;
    const size_t n = a.size();
    double v = double(a[n - 1]) + (n > 1 ? double(a[n - 2]) / 18446744073709551616.0 : 0);
    return std::log2(v) + 64.0 * double(n - 1);
}
struct mant {   // m 2^e, m of at most L limbs (truncated)
    vec m;
    int64_t e = 0;
};
static void cut(mant &x, size_t L) {
    trim(x.m);
    if (x.m.size() > L) {
        const size_t d = x.m.size() - L;
        x.m.erase(x.m.begin(), x.m.begin() + long(d));
        x.e += 64 * int64_t(d);
    }
}
static mant mulm(const mant &a, const mant &b, size_t L) {
    mant r{mulv(a.m, b.m), a.e + b.e};
    cut(r, L);
    return r;
}
static mant divm(const mant &a, const mant &b, size_t L) {   // a / b to about L limbs
    vec num(L + b.m.size() + 1, 0);
    for (size_t i = 0; i < a.m.size() && i < num.size(); ++i) num[num.size() - a.m.size() + i] = a.m[i];
    const int64_t sh = 64 * int64_t(num.size() - a.m.size());
    vec q(num.size() - b.m.size() + 1);
    if (!sbn4::div(*E, q.data(), num.data(), num.size(), b.m.data(), b.m.size()).ok()) std::abort();
    mant r{q, a.e - sh - b.e};
    cut(r, L);
    return r;
}
int main(int argc, char **argv) {
    const uint64_t lo = strtoull(argv[1], 0, 10) & ~1ull, hi = strtoull(argv[2], 0, 10) & ~1ull;
    const int64_t g = argc > 3 ? atoll(argv[3]) : 48;
    region reg;
    region_options o;
    o.bytes = uint64_t(8) << 30;
    if (!reg.create(o).ok()) return 5;
    E = &reg.exec();
    // primes to max(hi + 1, J)
    const uint64_t PM = hi + 2 > 100000 ? hi + 2 : 100000;
    std::vector<uint8_t> comp(PM + 1, 0);
    for (uint64_t i = 2; i * i <= PM; ++i)
        if (!comp[i])
            for (uint64_t k = i * i; k <= PM; k += i) comp[k] = 1;
    auto isprime = [&](uint64_t p) { return p >= 2 && !comp[p]; };
    auto spf = [&](uint64_t j) { for (uint64_t p = 3; p * p <= j; p += 2) if (j % p == 0) return p; return j; };
    // the bits of |N_n| (an upper bound): log2(2 n! D_n / (2 pi)^n) + 1
    auto log2D = [&](uint64_t n) {
        double s = 0;
        for (uint64_t d = 1; d * d <= n; ++d)
            if (n % d == 0) {
                if (isprime(d + 1)) s += std::log2(double(d + 1));
                if (d * d != n && isprime(n / d + 1)) s += std::log2(double(n / d + 1));
            }
        return s;
    };
    auto need = [&](uint64_t n) { return (std::lgamma(double(n) + 1) - double(n) * std::log(2 * M_PI)) / std::log(2.0) + 1 + log2D(n) + 2; };
    // pi at the largest precision
    const size_t Lmax = size_t((need(hi) + double(g) + 64) / 64) + 2;
    series::series_limits sl;
    series::constant_plan *cp = new series::constant_plan;
    if (!series::constant_query(series::constant_id::pi, -64 * int64_t(Lmax + 2), sl, series::series_switches{}, *cp).ok()) return 6;
    vec zp(size_t(cp->limbs) + 2);
    const fp::fxr rp = series::constant_execute(*cp, *E, zp.data());
    const int64_t pn = fp::len(rp.ns);
    mant twopi{vec(zp.begin(), zp.begin() + pn), 64 * (rp.e - pn) + 1};
    const double t0 = now();
    std::vector<vec> num(hi / 2 + 1);
    unsigned blocks = 0;
    double worst = 0;
    uint64_t steps_total = 0;
    uint64_t n = hi;
    while (n >= lo && n >= 2) {
        // block init at n: precision, J, powers, prefactor
        ++blocks;
        const double nb = need(n);
        size_t L = size_t((nb + double(g)) / 64) + 2;
        int64_t F = 64 * int64_t(L);
        unsigned since = 0;
        uint64_t J = 3;
        while (true) {   // tail: sum_{odd j > J} j^-n <= (J+2)^-n (1 + (J+2) / (2 (n-1))) below 2^-(nb + 4)
            const double lt = -double(n) * std::log2(double(J + 2)) + std::log2(1 + double(J + 2) / (2.0 * double(n - 1)));
            if (lt < -(nb + double(g))) break;
            J += 2;
        }
        std::vector<vec> P((J + 1) / 2);
        std::vector<double> err((J + 1) / 2, 0);   // log2 of ulps
        vec twoF(L + 1, 0);
        twoF[L] = 1;
        for (uint64_t j = 3; j <= J; j += 2) {
            const uint64_t p = spf(j);
            vec &Pj = P[j / 2];
            if (p == j) {
                vec pw = powv(j, n);
                if (pw.size() > twoF.size()) { Pj.clear(); err[j / 2] = 0; continue; }
                vec q(twoF.size() - pw.size() + 1);
                if (!sbn4::div(*E, q.data(), twoF.data(), twoF.size(), pw.data(), pw.size()).ok()) std::abort();
                trim(q);
                Pj = q;
                err[j / 2] = 0;
            } else {   // P_p P_m / 2^F
                vec pr = mulv(P[p / 2], P[(j / p) / 2]);
                if (pr.size() > L) Pj.assign(pr.begin() + long(L), pr.end()); else Pj.clear();
                trim(Pj);
                err[j / 2] = std::log2(std::exp2(err[p / 2]) + std::exp2(err[(j / p) / 2]) + 1);
            }
        }
        mant A{factorial(0, n), 0};
        cut(A, L);
        mant pw2{vec{1}, 0};
        {   // (2 pi)^n
            mant b = twopi;
            cut(b, L + 1);
            uint64_t k = n;
            while (k) {
                if (k & 1) pw2 = mulm(pw2, b, L + 1);
                k >>= 1;
                if (k) b = mulm(b, b, L + 1);
            }
        }
        A = divm(A, pw2, L);
        A.e += 1;
        mant T = mulm(twopi, twopi, L + 1);
        double aerr = 4 + 2 * std::log2(double(n));   // ulps (relative 2^-64(L-1))
        // steps
        while (n >= lo && n >= 2) {
            // S = 2^F + sum P_j
            vec S(L + 2, 0);
            S[L] = 1;
            double emax = -1e300;
            for (uint64_t j = 3; j <= J; j += 2) emax = std::max(emax, err[j / 2]);
            double serr = 0;   // ulps of 2^(emax) (the sum relative to the largest)
            for (uint64_t j = 3; j <= J; j += 2) {
                const vec &Pj = P[j / 2];
                if (!Pj.empty()) {
                    limb c = core::add_n(S.data(), S.data(), Pj.data(), Pj.size());
                    if (c) core::add_1(S.data() + Pj.size(), S.size() - Pj.size(), c);
                }
                serr += std::exp2(err[j / 2] - emax);
            }
            // (1 - 2^-n)^-1: S + S 2^-n + S 2^-2n ...
            {
                vec add = S;
                for (uint64_t k = n; k < uint64_t(F) + 64; k += n) {
                    vec sh(S.size(), 0);
                    const uint64_t q = k / 64, b = k % 64;
                    for (size_t i = 0; i + q < S.size(); ++i) {
                        const limb lo_ = S[i + q] >> b, hi_ = (b && i + q + 1 < S.size()) ? S[i + q + 1] << (64 - b) : 0;
                        sh[i] = lo_ | hi_;
                    }
                    core::add_n(add.data(), add.data(), sh.data(), add.size());
                    serr += std::exp2(-emax);
                }
                S = add;
            }
            trim(S);
            // tail check
            const double nbn = need(n);
            const double lt = -double(n) * std::log2(double(J + 2)) + std::log2(1 + double(J + 2) / (2.0 * double(n - 1)));
            // the total error relative to 2^-(nbn): serr ulps of 2^-F, aerr ulps of 2^-(64(L-1)), the tail
            const double rel = std::log2(serr + 4 * std::exp2(-emax)) + emax - double(F);
            const double rel_a = std::log2(aerr) - 64.0 * double(L - 1) + 1;
            const double budget = -(nbn + 2);
            if (blocks > 1 || true) {
                if (rel > budget || rel_a > budget || lt > budget) {
                    if (getenv("WHY")) std::fprintf(stderr, "restart n %llu: rel %.1f rel_a %.1f tail %.1f budget %.1f (F %lld L %zu J %llu)\n", (unsigned long long)n, rel, rel_a, lt, budget, (long long)F, L, (unsigned long long)J);
                    if (n == hi || steps_total == 0) { std::fprintf(stderr, "init fails at n %llu\n", (unsigned long long)n); return 7; }
                    break;   // restart a block at this n
                }
            }
            // D_n
            vec D{1};
            auto dmul = [&](uint64_t dd) {
                if (isprime(dd + 1)) { limb c = core::mul_1(D.data(), D.data(), D.size(), dd + 1); if (c) D.push_back(c); }
            };
            for (uint64_t d = 1; d * d <= n; ++d)
                if (n % d == 0) {
                    dmul(d);
                    if (d * d != n) dmul(n / d);
                }
            // X = A.m S D, value X 2^(A.e - F)
            vec X = mulv(mulv(A.m, S), D);
            const int64_t sh = F - A.e;
            // round(X / 2^sh), distance
            vec N;
            {
                const uint64_t q = uint64_t(sh) / 64, b = uint64_t(sh) % 64;
                const limb hb = b ? (X[q] >> (b - 1)) & 1 : (X[q - 1] >> 63) & 1;
                double frac = 0;
                {
                    // fraction = X mod 2^sh, as a double of its top bits
                    const int64_t top = sh - 1;
                    double f = 0, w = 0.5;
                    for (int64_t bit = top; bit >= 0 && bit > top - 60; --bit, w *= 0.5)
                        if ((X[size_t(bit) / 64] >> (bit % 64)) & 1) f += w;
                    frac = f;
                }
                const double dist = frac < 0.5 ? frac : 1 - frac;
                if (dist > worst) worst = dist;
                N.assign(X.begin() + long(q), X.end());
                if (b) {
                    for (size_t i = 0; i < N.size(); ++i) N[i] = (N[i] >> b) | (i + 1 < N.size() ? N[i + 1] << (64 - b) : 0);
                }
                if (hb) core::add_1(N.data(), N.size(), 1);
                trim(N);
            }
            num[n / 2] = N;
            ++steps_total;
            if (n == lo || n == 2) { n = 0; break; }
            // next n: P_j *= j^2, A *= (2 pi)^2 / (n (n - 1))
            for (uint64_t j = 3; j <= J; j += 2) {
                vec &Pj = P[j / 2];
                if (!Pj.empty()) {
                    limb c = core::mul_1(Pj.data(), Pj.data(), Pj.size(), j * j);
                    if (c) Pj.push_back(c);
                }
                err[j / 2] += 2 * std::log2(double(j));
            }
            A = mulm(A, T, L + 1);
            {
                const limb d = limb(n) * limb(n - 1);
                vec q(A.m.size() + 1);
                limb r = 0;
                core::div_short(q.data(), &r, A.m.data(), A.m.size(), 1, &d, 1);
                A.m = q;
                A.e -= 64;
                cut(A, L);
            }
            aerr += 3;
            n -= 2;
            if (++since >= 16) {   // fewer limbs: the grid follows what N_n needs
                since = 0;
                const size_t Ln = size_t((need(n) + double(g)) / 64) + 2;
                if (Ln < L) {
                    const size_t d = L - Ln;
                    for (uint64_t j = 3; j <= J; j += 2) {
                        vec &Pj = P[j / 2];
                        if (Pj.size() > d) Pj.erase(Pj.begin(), Pj.begin() + long(d)); else Pj.clear();
                        err[j / 2] = std::log2(std::exp2(err[j / 2] - 64.0 * double(d)) + 1);
                    }
                    while (J > 3 && P[J / 2].empty()) J -= 2;
                    L = Ln;
                    F = 64 * int64_t(L);
                    cut(A, L);
                    aerr = aerr * std::exp2(-64.0 * double(d)) + 1;
                    cut(T, L + 1);
                }
            }
        }
    }
    const double t1 = now();
    unsigned long long h = 1469598103934665603ull;
    for (uint64_t k = lo; k <= hi; k += 2)
        for (limb w : num[k / 2]) h = (h ^ w) * 1099511628211ull;
    std::printf("v4 B_%llu..B_%llu: %.4f s, %u blocks, %llu steps, worst distance %.3g, hash %016llx\n", (unsigned long long)lo,
                (unsigned long long)hi, t1 - t0, blocks, (unsigned long long)steps_total, worst, h);
    delete cp;
}
