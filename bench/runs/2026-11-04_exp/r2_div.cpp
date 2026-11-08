// scratch: div1 by one chain vs K interleaved chains (chunk remainders, combined by B^L mod d)
#include "core/fp/exp.cpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(8L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
namespace dw = core::divword;
static inline limb mulmod(limb x, limb y, limb dn, limb v) { const u128 p = u128(x) * y; limb r; (void)dw::div_2by1(r, limb(p >> 64), limb(p), dn, v); return r; }
template <int K>
limb divK(limb *r, const limb *a, int64_t n, limb d) noexcept {
    const int sh = __builtin_clzll(d);
    const limb dn = d << sh, v = dw::reciprocal_2by1(dn);
    const limb top = sh ? a[n - 1] >> (64 - sh) : 0;
    const int64_t L = n / K, Llast = n - (K - 1) * L;
    auto U = [&](int64_t i, limb below) { return sh ? (a[i] << sh) | (below >> (64 - sh)) : a[i]; };
    // phase 1: chunk remainders rho[k], k = 1 .. K-1 (from 0)
    limb rho[K] = {};
    {
        int64_t ex = Llast - L;   // the last chunk's extra top limbs first
        for (int64_t s = 0; s < ex; ++s) { const int64_t i = n - 1 - s; (void)dw::div_2by1(rho[K - 1], rho[K - 1], U(i, i ? a[i - 1] : 0), dn, v); }
        for (int64_t s = 0; s < L; ++s) {
            for (int k = 1; k < K; ++k) {
                const int64_t i = k * L + L - 1 - s;
                (void)dw::div_2by1(rho[k], rho[k], U(i, a[i - 1]), dn, v);
            }
        }
    }
    // phase 2: incoming remainders R[k]
    limb R[K];
    R[K - 1] = top;
    const limb b1 = [&] { limb x; (void)dw::div_2by1(x, 1, 0, dn, v); return x; }();   // B mod dn
    auto powmod = [&](int64_t e) { limb res = 1, b = b1; bool first = true; while (e) { if (e & 1) res = first ? b : mulmod(res, b, dn, v), first = false; e >>= 1; if (e) b = mulmod(b, b, dn, v); } return res; };
    const limb bL = powmod(L), bLast = powmod(Llast);
    for (int k = K - 1; k >= 1; --k) {
        const limb t = mulmod(R[k], k == K - 1 ? bLast : bL, dn, v);
        limb s = t + rho[k]; if (s < t || s >= dn) s -= dn;
        R[k - 1] = s;
    }
    // phase 3: K chains (boundary limbs saved: the chain below overwrites them first)
    limb saved[K];
    for (int k = 1; k < K; ++k) saved[k] = a[k * L - 1];
    {
        int64_t ex = Llast - L;
        limb rem = R[K - 1];
        for (int64_t s = 0; s < ex; ++s) { const int64_t i = n - 1 - s; r[i] = dw::div_2by1(rem, rem, U(i, a[i - 1]), dn, v); }
        R[K - 1] = rem;
        for (int64_t s = 0; s < L; ++s) {
            for (int k = 0; k < K; ++k) {
                const int64_t i = k * L + L - 1 - s;
                const limb below = s == L - 1 ? (k ? saved[k] : 0) : a[i - 1];
                r[i] = dw::div_2by1(R[k], R[k], U(i, below), dn, v);
            }
        }
    }
    return R[0] >> sh;
}
int main() {
    long bad = 0;
    for (int64_t n : {48, 49, 50, 51, 64, 100, 129, 300, 515}) for (int rep = 0; rep < 50; ++rep) {
        std::vector<limb> a(n), r1(n), r2(n), r3(n);
        for (auto &x : a) x = nx();
        limb d = nx() >> (nx() % 60); if (!d) d = 3;
        const limb q1 = div1(r1.data(), a.data(), n, d), q2 = divK<4>(r2.data(), a.data(), n, d);
        std::vector<limb> ip(a); const limb q3 = divK<8>(ip.data(), ip.data(), n, d);
        bad += q1 != q2 || r1 != r2 || q3 != q1 || ip != r1;
    }
    std::printf("bad %ld\n", bad);
    for (int64_t n : {32, 48, 64, 100, 150, 300, 515}) {
        std::vector<limb> a(n), r(n);
        for (auto &x : a) x = nx();
        const limb d = 0x1234567890abull;
        const double t1 = best([&] { asm volatile("" ::: "memory"); div1(r.data(), a.data(), n, d); });
        const double t4 = best([&] { asm volatile("" ::: "memory"); divK<4>(r.data(), a.data(), n, d); });
        const double t6 = best([&] { asm volatile("" ::: "memory"); divK<6>(r.data(), a.data(), n, d); });
        const double t8 = best([&] { asm volatile("" ::: "memory"); divK<8>(r.data(), a.data(), n, d); });
        std::printf("n %4ld: chain %6.0f ns (%.1f c/l)  K4 %6.0f (%.1f)  K6 %6.0f (%.1f)  K8 %6.0f (%.1f)\n", n, t1, t1 * 4.55 / n, t4, t4 * 4.55 / n, t6, t6 * 4.55 / n, t8, t8 * 4.55 / n);
    }
}
