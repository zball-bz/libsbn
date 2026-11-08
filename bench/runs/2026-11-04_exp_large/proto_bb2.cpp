// scratch prototype 2: exp(f) by bit-burst with a tuned binary splitting: chunk series exp(u / B^s) - 1 = T / (Q B^(sN)),
// the tree's left parts powers of two (P = u^(2^i) from a squaring table), word leaves (Horner) where u is one limb,
// every value m B^e truncated to cap = W + 3 limbs (relative precision; all terms positive), products by sbn4::mul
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
struct num { big m; int64_t e = 0; };   // m B^e, m trimmed
static void trim(big &a) { while (!a.empty() && !a.back()) a.pop_back(); }
static void cut(num &x) { if (x.m.size() > CAP) { const size_t d = x.m.size() - CAP; x.m.erase(x.m.begin(), x.m.begin() + d); x.e += int64_t(d); } }
static num mul(const num &a, const num &b) {
    num r; r.e = a.e + b.e;
    if (a.m.empty() || b.m.empty()) return r;
    r.m.resize(a.m.size() + b.m.size());
    if (a.m.size() >= b.m.size()) (void)sbn4::mul(reg.exec(), r.m.data(), a.m.data(), a.m.size(), b.m.data(), b.m.size());
    else (void)sbn4::mul(reg.exec(), r.m.data(), b.m.data(), b.m.size(), a.m.data(), a.m.size());
    trim(r.m); cut(r);
    return r;
}
static num add(const num &a, const num &b) {   // a + b, aligned at the lower exponent (then cut)
    if (a.m.empty()) return b;
    if (b.m.empty()) return a;
    const int64_t e = std::min(a.e, b.e);
    const size_t n = std::max(a.m.size() + size_t(a.e - e), b.m.size() + size_t(b.e - e)) + 1;
    num r; r.e = e; r.m.assign(n, 0);
    auto acc = [&](const num &x) { unsigned long long c = 0; const size_t o = size_t(x.e - e);
        size_t i = 0; for (; i < x.m.size(); ++i) r.m[o + i] = __builtin_addcll(r.m[o + i], x.m[i], c, &c);
        for (; c && o + i < n; ++i) r.m[o + i] = __builtin_addcll(r.m[o + i], 0, c, &c); };
    acc(a); acc(b); trim(r.m); cut(r);
    return r;
}
struct trip { num T, Q; };   // S(a, b) = T / (Q B^(s (b - a)))
static std::vector<num> pw;  // u^(2^i)
static int64_t S_LIMBS;
static unsigned LEAF;
static long chunk_calls;
// Horner leaf (u one limb): T_i = u (Q_{i+1} B^(s len) + T_{i+1}), Q_i = (i + 1) Q_{i+1}
static trip leaf(limb u, uint64_t a, uint64_t b) {
    // exact: T and Q as integers (T with the B^(s len) inside: T / (Q B^(s len)))
    big T, Q{1};
    uint64_t len = 0;
    for (uint64_t i = b; i-- > a;) {
        // T = u (Q B^(s len) + T)
        big X(std::max(T.size(), Q.size() + size_t(S_LIMBS) * len) + 2, 0);
        for (size_t j = 0; j < Q.size(); ++j) X[size_t(S_LIMBS) * len + j] = Q[j];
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
    if (u_word && b - a <= LEAF) return leaf(u.m.empty() ? 0 : u.m[0], a, b);
    if (b - a == 1) { trip r; r.T = u; r.Q.m = big{a + 1}; return r; }
    unsigned i = 63 - __builtin_clzll(b - a - 1);   // left part 2^i < b - a
    const uint64_t m = a + (uint64_t(1) << i);
    trip L = bs(u, u_word, a, m), R = bs(u, u_word, m, b);
    // T = T_L Q_R B^(s (b - m)) + u^(m - a) T_R ; Q = Q_L Q_R
    num A = mul(L.T, R.Q); A.e += S_LIMBS * int64_t(b - m);
    trip r; r.T = add(A, mul(pw[i], R.T)); r.Q = mul(L.Q, R.Q);
    return r;
}
int main(int argc, char **argv) {
    sbn4::region_options o; o.bytes = uint64_t(1) << 34; if (!reg.create(o).ok()) return 1;
    LEAF = argc > 2 && argv[1][0] == 'L' ? unsigned(atoi(argv[1] + 1)) : 32;
    const int first = argc > 2 && argv[1][0] == 'L' ? 2 : 1;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::printf("leaf %u\n%6s | %9s | %9s %9s %9s | %6s | %s\n", LEAF, "n", "FLINT", "v4 total", "bsplit", "G+div", "v4/FL", "check");
    for (int ci = first; ci < argc; ++ci) {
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
        auto run = [&] {
            const double t0 = now();
            std::vector<num> nums, dens;
            int64_t D = 0, L = 1;
            while (D < W) {
                if (D + L > W) L = W - D;
                num u; u.m.assign(f.end() - D - L, f.end() - D); trim(u.m);
                if (!u.m.empty()) {
                    uint64_t N = 1; double lf = 0;
                    for (;; ++N) { lf += std::log2(double(N + 1)); if (double(N + 1) * 64.0 * double(D) + lf >= 64.0 * double(W + 2) + 4) break; }
                    S_LIMBS = D + L;
                    pw.assign(1, u);
                    while ((uint64_t(1) << pw.size()) < N) pw.push_back(mul(pw.back(), pw.back()));
                    const double c0 = now();
                    trip r = bs(u, u.m.size() == 1, 0, N);
                    if (getenv("CHUNKS") && ++chunk_calls % 16 == 1) std::printf("    chunk D %4ld L %4ld N %6lu: %8.1f us\n", long(D), long(L), (unsigned long)N, (now() - c0) * 1e6);
                    num den = r.Q; den.e += S_LIMBS * int64_t(N);
                    nums.push_back(add(den, r.T)); dens.push_back(den);
                }
                D += L; L = D;
            }
            const double t1 = now();
            NUM = nums[0], DEN = dens[0];
            for (size_t j = 1; j < nums.size(); ++j) NUM = mul(NUM, nums[j]), DEN = mul(DEN, dens[j]);
            sbn4::fp::fx A{NUM.m.data(), NUM.e + int64_t(NUM.m.size()), uint64_t(NUM.m.size())}, Bd{DEN.m.data(), DEN.e + int64_t(DEN.m.size()), uint64_t(DEN.m.size())};
            (void)sbn4::fp::div(reg.exec(), out, z.data(), A, Bd, -64 * W);
            const double t2 = now();
            tb = t1 - t0, tg = t2 - t1;
        };
        run();
        const int reps = n <= 2048 ? 15 : n <= 8192 ? 5 : 2;
        double best = 1e30, bb = 0, bg = 0;
        for (int r = 0; r < reps; ++r) { run(); if (tb + tg < best) best = tb + tg, bb = tb, bg = tg; }
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(f.data() + 2), n, -64 * n);
        double tf = 1e30;
        if (n < 8000) for (int r = 0; r < reps; ++r) { const double a = now(); mp_real_exp_bits(yf, xf, 64 * n); tf = std::min(tf, now() - a); }
        const size_t zn = size_t(out.ns & ((uint64_t(1) << 62) - 1));
        const bool ok = n >= 8000 || (zn >= 3 && yf->size >= 3 && z[zn - 1] == yf->d[yf->size - 1] && z[zn - 2] == yf->d[yf->size - 2] && z[zn - 3] == yf->d[yf->size - 3]);
        std::printf("%6ld | %9.0f | %9.0f %9.0f %9.0f | %6.2f | %s\n", n, n < 8000 ? tf * 1e6 : 0.0, best * 1e6, bb * 1e6, bg * 1e6, n < 8000 ? best / tf : 0.0, ok ? "ok" : "MISMATCH");
        std::fflush(stdout);
        mp_real_clear(xf), mp_real_clear(yf);
    }
}
