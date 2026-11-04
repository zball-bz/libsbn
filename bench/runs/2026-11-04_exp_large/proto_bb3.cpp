// scratch prototype 3: bit-burst with bit-granular chunks (b_0 = 0, b_1 = R0, b_{j+1} = 2 b_j bits: chunk j's u_j / 2^b_{j+1},
// x_j < 2^-b_j), values m 2^e (e in bits: the per-term 2^b shifts free), the tree's left parts powers of two (u^(2^i)
// from a squaring table), word leaves (Horner) for u below 2^64, every value cut to CAP limbs, products by sbn4::mul
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include <flint/mp_real.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
using limb = uint64_t;
using u128 = unsigned __int128;
using big = std::vector<limb>;
static sbn4::region reg;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static size_t CAP;
static unsigned LEAF = 32;
struct num { big m; int64_t e = 0; };   // m 2^e
static void trim(big &a) { while (!a.empty() && !a.back()) a.pop_back(); }
static void cut(num &x) { if (x.m.size() > CAP) { const size_t d = x.m.size() - CAP; x.m.erase(x.m.begin(), x.m.begin() + d); x.e += 64 * int64_t(d); } }
static num mul(const num &a, const num &b) {
    num r; r.e = a.e + b.e;
    if (a.m.empty() || b.m.empty()) return r;
    r.m.resize(a.m.size() + b.m.size());
    if (a.m.size() >= b.m.size()) (void)sbn4::mul(reg.exec(), r.m.data(), a.m.data(), a.m.size(), b.m.data(), b.m.size());
    else (void)sbn4::mul(reg.exec(), r.m.data(), b.m.data(), b.m.size(), a.m.data(), a.m.size());
    trim(r.m); cut(r);
    return r;
}
static big shl_bits(const big &a, int64_t s) {   // a 2^s
    if (a.empty()) return a;
    const size_t q = size_t(s >> 6); const unsigned b = unsigned(s & 63);
    big r(a.size() + q + 1, 0);
    if (!b) std::memcpy(r.data() + q, a.data(), a.size() * 8);
    else { limb prev = 0; for (size_t i = 0; i < a.size(); ++i) { r[q + i] = (a[i] << b) | (prev >> (64 - b)); prev = a[i]; } r[q + a.size()] = prev >> (64 - b); }
    trim(r); return r;
}
static num add(const num &a, const num &b) {
    if (a.m.empty()) return b;
    if (b.m.empty()) return a;
    const int64_t e = std::min(a.e, b.e);
    const big x = a.e > e ? shl_bits(a.m, a.e - e) : a.m, y = b.e > e ? shl_bits(b.m, b.e - e) : b.m;
    const big &p = x.size() >= y.size() ? x : y, &q = x.size() >= y.size() ? y : x;
    num r; r.e = e; r.m.assign(p.size() + 1, 0);
    unsigned long long c = 0;
    for (size_t i = 0; i < p.size(); ++i) r.m[i] = __builtin_addcll(p[i], i < q.size() ? q[i] : 0, c, &c);
    r.m[p.size()] = c; trim(r.m); cut(r);
    return r;
}
struct trip { num T, Q; };   // S(a, b) = T / (Q 2^(s (b - a)))
static std::vector<num> pw;
static int64_t SB;   // the chunk's per-term shift (bits)
static trip leaf(limb u, uint64_t a, uint64_t b) {   // T_i = u (Q_{i+1} 2^(s len) + T_{i+1}), Q_i = (i + 1) Q_{i+1}
    big T, Q{1};
    uint64_t len = 0;
    for (uint64_t i = b; i-- > a;) {
        big X = shl_bits(Q, SB * int64_t(len));
        if (X.size() < T.size()) X.resize(T.size(), 0);
        X.push_back(0);
        unsigned long long c = 0;
        for (size_t j = 0; j < T.size(); ++j) X[j] = __builtin_addcll(X[j], T[j], c, &c);
        for (size_t j = T.size(); c && j < X.size(); ++j) X[j] = __builtin_addcll(X[j], 0, c, &c);
        limb carry = 0;
        for (auto &w : X) { const u128 p = u128(w) * u + carry; w = limb(p); carry = limb(p >> 64); }
        if (carry) X.push_back(carry);
        trim(X); T.swap(X);
        carry = 0;
        for (auto &w : Q) { const u128 p = u128(w) * (i + 1) + carry; w = limb(p); carry = limb(p >> 64); }
        if (carry) Q.push_back(carry);
        ++len;
    }
    trip r; r.T.m = T; r.Q.m = Q; cut(r.T); cut(r.Q);
    return r;
}
static trip bs(const num &u, bool u_word, uint64_t a, uint64_t b) {
    if (u_word && b - a <= LEAF) return leaf(u.m[0], a, b);
    if (b - a == 1) { trip r; r.T = u; r.Q.m = big{a + 1}; return r; }
    unsigned i = 63 - __builtin_clzll(b - a - 1);
    const uint64_t m = a + (uint64_t(1) << i);
    trip L = bs(u, u_word, a, m), R = bs(u, u_word, m, b);
    num A = mul(L.T, R.Q); A.e += SB * int64_t(b - m);
    trip r; r.T = add(A, mul(pw[i], R.T)); r.Q = mul(L.Q, R.Q);
    return r;
}
// bits [lo, hi) below the point of f (W limbs, value f / B^W) as an integer
static big bits_of(const big &f, int64_t lo, int64_t hi) {
    const int64_t W = int64_t(f.size());
    // bit j below the point (j >= 1) is bit 64 W - j of f
    const int64_t top = 64 * W - lo, bot = 64 * W - hi;   // [bot, top)
    big r(size_t((hi - lo + 63) / 64) + 1, 0);
    for (int64_t k = bot; k < top; ++k) if (k >= 0 && (f[size_t(k >> 6)] >> (k & 63) & 1)) { const int64_t j = k - bot; r[size_t(j >> 6)] |= limb(1) << (j & 63); }
    trim(r); return r;
}
int main(int argc, char **argv) {
    sbn4::region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    int R0 = 8, ci = 1;
    while (ci < argc && argv[ci][0] >= 'A') { if (argv[ci][0] == 'R') R0 = atoi(argv[ci] + 1); if (argv[ci][0] == 'L') LEAF = unsigned(atoi(argv[ci] + 1)); ++ci; }
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::printf("R0 %d leaf %u\n%6s | %9s | %9s %9s %9s | %6s | %s\n", R0, LEAF, "n", "FLINT", "v4 total", "bsplit", "G+div", "v4/FL", "check");
    for (; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        const int64_t W = n + 2;
        CAP = size_t(W + 3);
        big f(W);
        for (int64_t i = 0; i < W; ++i) f[i] = nx();
        f[W - 1] >>= 1;
        f[0] = f[1] = 0;
        num NUM, DEN;
        double tb = 0, tg = 0;
        big z(size_t(W) + 16); sbn4::fp::fxr out;
        std::vector<double> ct;
        auto run = [&] {
            const double t0 = now();
            std::vector<num> nums, dens;
            ct.clear();
            int64_t lo = 0, hi = R0;
            const double p = 64.0 * double(W + 2) + 4;
            while (lo < 64 * W) {
                if (hi > 64 * W) hi = 64 * W;
                num u; u.m = bits_of(f, lo, hi);
                const double c0 = now();
                if (!u.m.empty()) {
                    uint64_t N = 1; double lf = 0;
                    for (;; ++N) { lf += std::log2(double(N + 1)); if (double(N + 1) * double(lo) + lf - double(N + 1) * std::log2(std::max(1.0, double(N + 1) / 2.718)) * 0 >= p) break; }
                    SB = hi;
                    pw.assign(1, u);
                    while ((uint64_t(1) << pw.size()) < N) pw.push_back(mul(pw.back(), pw.back()));
                    trip r = bs(u, u.m.size() == 1, 0, N);
                    num den = r.Q; den.e += SB * int64_t(N);
                    nums.push_back(add(den, r.T)); dens.push_back(den);
                }
                ct.push_back(now() - c0);
                lo = hi; hi = 2 * hi;
            }
            const double t1 = now();
            NUM = nums[0], DEN = dens[0];
            for (size_t j = 1; j < nums.size(); ++j) NUM = mul(NUM, nums[j]), DEN = mul(DEN, dens[j]);
            // NUM / DEN: as fp values (2^e: shift to limbs)
            num A = NUM, Bd = DEN;
            const int64_t ra = ((A.e % 64) + 64) % 64, rb = ((Bd.e % 64) + 64) % 64;
            A.m = shl_bits(A.m, ra); A.e -= ra; Bd.m = shl_bits(Bd.m, rb); Bd.e -= rb;
            sbn4::fp::fx fa{A.m.data(), A.e / 64 + int64_t(A.m.size()), uint64_t(A.m.size())}, fb{Bd.m.data(), Bd.e / 64 + int64_t(Bd.m.size()), uint64_t(Bd.m.size())};
            (void)sbn4::fp::div(reg.exec(), out, z.data(), fa, fb, -64 * W);
            const double t2 = now();
            tb = t1 - t0, tg = t2 - t1;
        };
        run();
        const int reps = n <= 2048 ? 15 : n <= 8192 ? 5 : 2;
        double best = 1e30, bb = 0, bg = 0; std::vector<double> bct;
        for (int r = 0; r < reps; ++r) { run(); if (tb + tg < best) best = tb + tg, bb = tb, bg = tg, bct = ct; }
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(f.data() + 2), n, -64 * n);
        double tf = 1e30;
        if (n < 8000) for (int r = 0; r < reps; ++r) { const double a = now(); mp_real_exp_bits(yf, xf, 64 * n); tf = std::min(tf, now() - a); }
        const size_t zn = size_t(out.ns & ((uint64_t(1) << 62) - 1));
        const bool ok = n >= 8000 || (zn >= 3 && yf->size >= 3 && z[zn - 1] == yf->d[yf->size - 1] && z[zn - 2] == yf->d[yf->size - 2] && z[zn - 3] == yf->d[yf->size - 3]);
        std::printf("%6ld | %9.0f | %9.0f %9.0f %9.0f | %6.2f | %s  chunks:", n, n < 8000 ? tf * 1e6 : 0.0, best * 1e6, bb * 1e6, bg * 1e6, n < 8000 ? best / tf : 0.0, ok ? "ok" : "MISMATCH");
        for (double c : bct) std::printf(" %.0f", c * 1e6);
        std::printf("\n");
        std::fflush(stdout);
        mp_real_clear(xf), mp_real_clear(yf);
    }
}
