// scratch prototype 2: the multi-prime reduction + exp(t') by the rectangular-splitting series (exp, or the sinh sum
// and one square root), every product by the plan's routed high product (fp_mul_call / fp_sqr_call), any W <= 4100.
// Against FLINT; phases timed.
#include "core/fp/exp.cpp"
#include "plan/fp.hpp"
#include "api/mul.hpp"
#include "region/region.hpp"
#include <flint/mp_real.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
using big = std::vector<limb>;
static double TDIV; static long NDIV; static int JCH;
namespace pl = sbn4::plan;
static sbn4::region reg;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
namespace tb = sbn4::core::fp::gen;
constexpr int NP = tb::plog_count, PL = tb::plog_limbs;
static const limb *logp(int j) { return tb::plog[j]; }
static void dot(limb *acc, const limb *base, int64_t w, const int64_t *c) {   // acc = base - sum c_j log p_j (w frac + 2 int)
    for (int64_t i = 0; i < w; ++i) acc[i] = base[i];
    acc[w] = acc[w + 1] = 0;
    for (int j = 0; j < NP; ++j) {
        if (!c[j]) continue;
        const limb *L = logp(j) + (PL - w);
        const uint64_t a = uint64_t(c[j] < 0 ? -c[j] : c[j]);
        unsigned long long cy = 0; limb hi = 0;
        for (int64_t i = 0; i <= w; ++i) {
            const unsigned __int128 p = (unsigned __int128)L[i] * a + hi;
            hi = limb(p >> 64);
            acc[i] = c[j] > 0 ? __builtin_subcll(acc[i], limb(p), cy, &cy) : __builtin_addcll(acc[i], limb(p), cy, &cy);
        }
        acc[w + 1] = c[j] > 0 ? __builtin_subcll(acc[w + 1], hi, cy, &cy) : __builtin_addcll(acc[w + 1], hi, cy, &cy);
    }
}
static double to_double(const limb *acc, int64_t w) {
    const bool neg = acc[w + 1] >> 63;
    double d = 0;
    for (int64_t i = w + 1; i >= std::max<int64_t>(0, w - 3); --i) { limb v = acc[i]; if (neg) v = ~v; d += std::ldexp(double(v), int(64 * (i - w))); }
    return neg ? -d : d;
}
static big mulb(const big &a, const big &b) {
    big r(a.size() + b.size());
    if (a.size() >= b.size()) (void)sbn4::mul(reg.exec(), r.data(), a.data(), a.size(), b.data(), b.size());
    else (void)sbn4::mul(reg.exec(), r.data(), b.data(), b.size(), a.data(), a.size());
    while (!r.empty() && !r.back()) r.pop_back();
    return r;
}
static big powers(const int64_t *e) {
    int64_t mx = 0; for (int j = 1; j < NP; ++j) mx = std::max(mx, e[j]);
    big r{1};
    for (int b = 63 - __builtin_clzll(uint64_t(mx | 1)); b >= 0; --b) {
        r = mulb(r, r);
        limb m = 1; for (int j = 1; j < NP; ++j) if (e[j] >> b & 1) m *= tb::plog_primes[j];
        if (m > 1) { limb carry = 0; for (auto &w : r) { const unsigned __int128 p = (unsigned __int128)w * m + carry; w = limb(p); carry = limb(p >> 64); } if (carry) r.push_back(carry); }
    }
    return r;
}
// R (n limbs) ~ floor(a b / B^n), a and b n-limb fractions with za, zb zero top limbs (the routed high product, < 4 units)
static std::vector<limb> HZ;
static void hmul(limb *R, const limb *a, int64_t za, const limb *b, int64_t zb, int64_t n, bool square) {
    for (int64_t i = 0; i < n; ++i) R[i] = 0;
    int64_t na = n - za, nb = n - zb;
    while (na && !a[na - 1]) --na;
    while (nb && !b[nb - 1]) --nb;
    if (!na || !nb) return;
    const sbn4::fp::fx A{a, na - n, uint64_t(na)}, Bx{b, nb - n, uint64_t(nb)};
    const int64_t leps = -64 * n + 2;
    HZ.resize(size_t(sbn4::fp::mul_need(A, Bx, leps)) + 4);
    sbn4::fp::fxr r;
    if (square) (void)pl::fp_sqr_call(reg.exec(), r, HZ.data(), A, leps); else (void)pl::fp_mul_call(reg.exec(), r, HZ.data(), A, Bx, leps);
    const int64_t nr = sbn4::fp::len(r.ns), g = r.e - nr;   // grid g >= -n
    for (int64_t i = 0; i < nr; ++i) if (g + n + i >= 0 && g + n + i < n) R[g + n + i] = HZ[size_t(i)];
}
// the rectangular-splitting sum H = sum_j c_j v^j, c_j / c_{j+1} = mult(j), from c_0 = 1; v (W limbs) < 2^-Rv;
// y = H (W + 1 limbs)
template <class M>
static void series_p(const limb *v, int64_t W, int Rv, int N, int m, limb *y, M mult) {
    const int64_t S = W + 3;
    static std::vector<limb> ws; ws.assign(size_t(m + 4) * S + 16, 0);
    limb *P = ws.data(), *T = P + int64_t(m + 1) * S, *prod = T + S;
    std::memcpy(P + S, v, size_t(W) * 8);
    auto zl = [&](int i) { const int64_t z = (int64_t(i) * Rv) >> 6; return z < W - 1 ? z : W - 1; };
    for (int i = 2; i <= m; ++i) {
        const int a = i % 2 == 0 ? i / 2 : i - 1, b = i - a;
        hmul(P + i * S, P + a * S, zl(a), P + b * S, zl(b), W, a == b);
    }
    const int64_t zm = zl(m);
    const int nb = (N + 1 + m - 1) / m;
    int64_t lo_prev = W;
    limb d = 0;
    for (int b = nb - 1; b >= 0; --b) {
        const int64_t drop = (int64_t(b) * m * Rv) / 64, Wb = W - drop > 1 ? W - drop : 1, lo = W - Wb;
        for (int64_t i = lo; i < lo_prev; ++i) T[i] = 0;
        if (d) {
            const int64_t z = zm < Wb - 1 ? zm : Wb - 1, n1 = Wb - z;
            const limb *Pm = P + m * S + lo;
            const limb t0 = T[W], t1 = T[W + 1];
            // prod (n1 limbs) = T's top n1 limbs times Pm's low n1 limbs, high half
            hmul(prod + lo, Pm, 0, T + lo + z, 0, n1, false);
            std::memcpy(T + lo, prod + lo, size_t(n1) * 8);
            for (int64_t k = lo + n1; k < W + 2; ++k) T[k] = 0;
            unsigned __int128 acc = 0;
            if (t0) acc += core::addmul_1(T + lo, Pm, size_t(n1), t0);
            if (t1) { if (n1 > 1) acc += core::addmul_1(T + lo + 1, Pm, size_t(n1 - 1), t1); acc += (unsigned __int128)Pm[n1 - 1] * t1; }
            for (int64_t k = lo + n1; acc && k < W + 2; ++k) { const unsigned __int128 sm = (unsigned __int128)T[k] + limb(acc); T[k] = limb(sm); acc = (acc >> 64) + (sm >> 64); }
        }
        for (int i = m - 1; i >= 0; --i) {
            const int j = b * m + i;
            if (j > N) continue;
            if (!d) { for (int64_t l = lo; l < W + 2; ++l) T[l] = 0; if (i) std::memcpy(T + lo, P + i * S + lo, size_t(Wb) * 8); else T[W] = 1; d = 1; continue; }
            const limb mu = mult(j);
            if ((unsigned __int128)d * mu >> 64) { const double q0 = now(); div1(T + lo, T + lo, Wb + 2, d); d = 1; TDIV += now() - q0; ++NDIV; }
            d *= mu;
            int64_t at = W; unsigned __int128 acc = d;
            if (i) { const int64_t z = zl(i) < Wb - 1 ? zl(i) : Wb - 1; at = W - z; acc = core::addmul_1(T + lo, P + i * S + lo, size_t(Wb - z), d); }
            for (int64_t k = at; acc && k < W + 2; ++k) { const unsigned __int128 sm = (unsigned __int128)T[k] + limb(acc); T[k] = limb(sm); acc = (acc >> 64) + (sm >> 64); }
        }
        lo_prev = lo;
    }
    div1(T, T, W + 2, d);
    std::memcpy(y, T, size_t(W + 1) * 8);
}

// ---- the bit-burst kernel (bb2): exp(x) for x = sum of limb chunks, values m B^e cut to CAP limbs ----
static size_t CAP;
struct num { big m; int64_t e = 0; };
static void trimv(big &a) { while (!a.empty() && !a.back()) a.pop_back(); }
static void cutv(num &x) { if (x.m.size() > CAP) { const size_t d = x.m.size() - CAP; x.m.erase(x.m.begin(), x.m.begin() + d); x.e += int64_t(d); } }
static num nmul(const num &a, const num &b) {
    num r; r.e = a.e + b.e;
    if (a.m.empty() || b.m.empty()) return r;
    r.m = mulb(a.m, b.m); cutv(r); return r;
}
static num nadd(const num &a, const num &b) {
    if (a.m.empty()) return b; if (b.m.empty()) return a;
    const int64_t e = std::min(a.e, b.e);
    const size_t n = std::max(a.m.size() + size_t(a.e - e), b.m.size() + size_t(b.e - e)) + 1;
    num r; r.e = e; r.m.assign(n, 0);
    auto acc = [&](const num &x) { unsigned long long c = 0; const size_t o = size_t(x.e - e); size_t i = 0;
        for (; i < x.m.size(); ++i) r.m[o + i] = __builtin_addcll(r.m[o + i], x.m[i], c, &c);
        for (; c && o + i < n; ++i) r.m[o + i] = __builtin_addcll(r.m[o + i], 0, c, &c); };
    acc(a); acc(b); trimv(r.m); cutv(r); return r;
}
struct trip { num T, Q; };
static std::vector<num> pw;
static int64_t S_LIMBS;
static trip bsleaf(limb u, uint64_t a, uint64_t b) {
    big T, Q{1}; uint64_t len = 0;
    for (uint64_t i = b; i-- > a;) {
        big X(std::max(T.size(), Q.size() + size_t(S_LIMBS) * len) + 2, 0);
        for (size_t j = 0; j < Q.size(); ++j) X[size_t(S_LIMBS) * len + j] = Q[j];
        unsigned long long c = 0;
        for (size_t j = 0; j < T.size(); ++j) X[j] = __builtin_addcll(X[j], T[j], c, &c);
        for (size_t j = T.size(); c && j < X.size(); ++j) X[j] = __builtin_addcll(X[j], 0, c, &c);
        limb carry = 0; for (auto &w : X) { const unsigned __int128 p = (unsigned __int128)w * u + carry; w = limb(p); carry = limb(p >> 64); }
        if (carry) X.push_back(carry); trimv(X); T.swap(X);
        carry = 0; for (auto &w : Q) { const unsigned __int128 p = (unsigned __int128)w * (i + 1) + carry; w = limb(p); carry = limb(p >> 64); }
        if (carry) Q.push_back(carry); ++len;
    }
    trip r; r.T.m = T; r.Q.m = Q; cutv(r.T); cutv(r.Q); return r;
}
static trip bs(const num &u, bool u_word, uint64_t a, uint64_t b) {
    if (u_word && b - a <= 32) return bsleaf(u.m[0], a, b);
    if (b - a == 1) { trip r; r.T = u; r.Q.m = big{a + 1}; return r; }
    unsigned i = 63 - __builtin_clzll(b - a - 1);
    const uint64_t m = a + (uint64_t(1) << i);
    trip L = bs(u, u_word, a, m), R = bs(u, u_word, m, b);
    num A = nmul(L.T, R.Q); A.e += S_LIMBS * int64_t(b - m);
    trip r; r.T = nadd(A, nmul(pw[i], R.T)); r.Q = nmul(L.Q, R.Q);
    return r;
}
// exp(f) for f (W limbs, f < B^-D0) by chunks (D, L) = (D0, D0), (2 D0, 2 D0), ...: the numerators and denominators
static int64_t burst(const limb *f, int64_t W, int64_t D0, std::vector<num> &nums, std::vector<num> &dens, int J = 1000) {
    int64_t D = D0, L = std::max<int64_t>(D0, 1);
    for (int jc = 0; D < W && jc < J; ++jc) {
        if (D + L > W) L = W - D;
        num u; u.m.assign(f + (W - D - L), f + (W - D)); trimv(u.m);
        if (!u.m.empty()) {
            uint64_t N = 1; double lf = 0;
            for (;; ++N) { lf += std::log2(double(N + 1)); if (double(N + 1) * 64.0 * double(D) + lf >= 64.0 * double(W + 2) + 4) break; }
            S_LIMBS = D + L;
            pw.assign(1, u);
            while ((uint64_t(1) << pw.size()) < N) pw.push_back(nmul(pw.back(), pw.back()));
            trip r = bs(u, u.m.size() == 1, 0, N);
            num den = r.Q; den.e += S_LIMBS * int64_t(N);
            nums.push_back(nadd(den, r.T)); dens.push_back(den);
        }
        D += L; L = D;
    }
    return D;
}
int main(int argc, char **argv) {
    sbn4::region_options o; o.bytes = uint64_t(1) << 33; if (!reg.create(o).ok()) return 1;
    int method = 0, mcap = 32, ci = 1;   // 0 exp series, 1 sinh
    while (ci < argc && argv[ci][0] >= 'A') { if (argv[ci][0] == 's') method = 1; if (argv[ci][0] == 'b') method = 2; if (argv[ci][0] == 'J') { method = 3; JCH = atoi(argv[ci] + 1); } if (argv[ci][0] == 'm') mcap = atoi(argv[ci] + 1); ++ci; }
    uint64_t rng = 0x9e3779b97f4a7c15ull; auto nx = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::printf("method %s, m <= %d\n%6s | %8s | %8s = %7s %7s %8s %7s | %5s | r | %s\n", method == 3 ? "burst J + sinh" : method == 2 ? "burst" : method ? "sinh" : "exp", mcap, "n", "FLINT", "v4", "reduce", "powers", "series", "PQ", "v4/FL", "check");
    for (; ci < argc; ++ci) {
        const long n = atol(argv[ci]);
        const int64_t W = n + 2;
        big t(W);
        for (int64_t i = 0; i < W; ++i) t[i] = nx();
        t[W - 1] >>= 1; t[0] = t[1] = 0;
        big z; sbn4::fp::fxr out;
        double T[4]; int rr = 0; int64_t c0 = 0;
        auto run = [&] {
            const double t0 = now();
            int64_t c[NP] = {}; std::vector<limb> acc(W + 2);
            double dx; { dot(acc.data(), t.data() + (W - 6), 6, c); dx = to_double(acc.data(), 6); }
            const double maxw = 64.0 * double(W);
            int last_pos = -1;
            for (int i = 0; i < tb::exp_rel_count; ++i) {
                const double e = tb::exp_rel_eps[i], k = std::floor(dx / e + 0.5);
                if (k != 0) {
                    int64_t nc[NP]; double w = 0;
                    for (int j = 0; j < NP; ++j) { nc[j] = c[j] + int64_t(k) * tb::exp_rel[i][j]; if (j) w += double(nc[j] < 0 ? -nc[j] : nc[j]) * std::log2(double(tb::plog_primes[j])); }
                    if (w > maxw) break;
                    std::copy(nc, nc + NP, c); dx -= k * e;
                }
                if (e > 0) last_pos = i;
                if (i % 8 == 7) { dot(acc.data(), t.data() + (W - 6), 6, c); dx = to_double(acc.data(), 6); }
            }
            dot(acc.data(), t.data(), W, c);
            if (acc[W + 1] >> 63) { for (int j = 0; j < NP; ++j) c[j] -= tb::exp_rel[last_pos][j]; dot(acc.data(), t.data(), W, c); }
            c0 = c[0];
            const double t1 = now();
            int64_t ep[NP] = {}, eq[NP] = {};
            for (int j = 1; j < NP; ++j) (c[j] > 0 ? ep : eq)[j] = c[j] > 0 ? c[j] : -c[j];
            big Pb = powers(ep), Qb = powers(eq);
            const double t2 = now();
            int64_t lz = 0; { int64_t i = W - 1; while (i >= 0 && !acc[size_t(i)]) --i, lz += 64; if (i >= 0) lz += __builtin_clzll(acc[size_t(i)]); }
            int R = int(std::min<int64_t>(lz, 64 * (W - 1))); rr = R;
            static std::vector<limb> y; y.assign(W + 4, 0);
            std::vector<num> nums3, dens3; bool m3 = false;
            if (method == 3) {
                CAP = size_t(W + 3);
                const int64_t Dr = burst(acc.data(), W, R / 64, nums3, dens3, JCH);
                for (int64_t i = W - Dr; i < W; ++i) acc[size_t(i)] = 0;   // the remainder below B^-Dr
                int64_t lz2 = 0; { int64_t i = W - 1; while (i >= 0 && !acc[size_t(i)]) --i, lz2 += 64; if (i >= 0) lz2 += __builtin_clzll(acc[size_t(i)]); }
                R = int(std::min<int64_t>(lz2, 64 * (W - 1)));
                rr = R; m3 = true; method = 1;
            }
            if (method == 2) {
                CAP = size_t(W + 3);
                std::vector<num> nums, dens;
                burst(acc.data(), W, R / 64, nums, dens);
                num NUM{Pb, 0}, DEN{Qb, 0};
                for (size_t j = 0; j < nums.size(); ++j) NUM = nmul(NUM, nums[j]), DEN = nmul(DEN, dens[j]);
                const double t3b = now();
                sbn4::fp::fx A{NUM.m.data(), NUM.e + int64_t(NUM.m.size()), uint64_t(NUM.m.size())}, Bq{DEN.m.data(), DEN.e + int64_t(DEN.m.size()), uint64_t(DEN.m.size())};
                const int64_t le = 64 * (A.e - Bq.e + 1 - W);
                z.assign(size_t(sbn4::fp::div_need(A, Bq, le)) + 4, 0);
                (void)pl::fp_div_call(reg.exec(), out, z.data(), A, Bq, le);
                const double t4b = now();
                T[0] = t1 - t0, T[1] = t2 - t1, T[2] = t3b - t2, T[3] = t4b - t3b;
                return;
            }
            if (method == 0) {
                const int N = terms_c(int(W), std::max(R, 1));
                int m = 1; while ((m + 1) * (m + 1) * 3 <= 2 * N) ++m; m = std::max(4, std::min(m, mcap));
                series_p(acc.data(), W, R, N, m, y.data(), [](int j) { return limb(j + 1); });
            } else {
                // s = u^2 < 2^-2R; S = sum s^k / (2k+1)!, c_k / c_{k+1} = (2k+2)(2k+3); sinh = u S; exp = sinh + sqrt(1 + sinh^2)
                std::vector<limb> s(W + 4), sh(W + 4), q(W + 4);
                hmul(s.data(), acc.data(), 0, acc.data(), 0, W, true);
                int N = 1; { double lf = 0; for (;; ++N) { lf += std::log2(double(2 * N)) + std::log2(double(2 * N + 1)); if (double(N + 1) * 2.0 * R + lf >= 64.0 * double(W) + 3) break; } }
                int m = 1; while ((m + 1) * (m + 1) * 3 <= 2 * N) ++m; m = std::max(4, std::min(m, mcap));
                std::vector<limb> Sg(W + 4);
                series_p(s.data(), W, 2 * R, N, m, Sg.data(), [](int k) { return limb(2 * k + 2) * limb(2 * k + 3); });
                // sinh = u (S): S = 1 + f
                hmul(sh.data(), acc.data(), 0, Sg.data(), 0, W, false);
                { unsigned long long cy = 0; for (int64_t i = 0; i < W; ++i) sh[i] = __builtin_addcll(sh[i], acc[i], cy, &cy); }
                // 1 + sinh^2, sqrt at W limbs
                hmul(q.data(), sh.data(), 0, sh.data(), 0, W, true);
                q[W] = 1;
                const sbn4::fp::fx X{q.data(), 1, uint64_t(W + 1)};
                std::vector<limb> rt(W + 8); sbn4::fp::fxr rs;
                (void)pl::fp_sqrt_call(reg.exec(), rs, rt.data(), X, -64 * W + 2);
                // y = sqrt + sinh (sqrt in [1, 2): rt's grid -W)
                const int64_t nr = sbn4::fp::len(rs.ns), g = rs.e - nr;
                for (int64_t i = 0; i <= W; ++i) y[i] = 0;
                for (int64_t i = 0; i < nr; ++i) if (g + W + i >= 0 && g + W + i <= W) y[g + W + i] = rt[i];
                unsigned long long cy = 0; for (int64_t i = 0; i < W; ++i) y[i] = __builtin_addcll(y[i], sh[i], cy, &cy); y[W] += cy;
            }
            const double t3 = now();
            big Y(y.begin(), y.begin() + W + 1); while (!Y.empty() && !Y.back()) Y.pop_back();
            num NUM{Y, -W}, DEN{Qb, 0};
            NUM = nmul(NUM, num{Pb, 0});
            if (m3) { method = 3; for (size_t j = 0; j < nums3.size(); ++j) NUM = nmul(NUM, nums3[j]), DEN = nmul(DEN, dens3[j]); }
            big &YP = NUM.m;
            sbn4::fp::fx A{YP.data(), NUM.e + int64_t(YP.size()), uint64_t(YP.size())}, Bq{DEN.m.data(), DEN.e + int64_t(DEN.m.size()), uint64_t(DEN.m.size())};
            const int64_t le = 64 * (A.e - Bq.e + 1 - W);
            z.assign(size_t(sbn4::fp::div_need(A, Bq, le)) + 4, 0);
            (void)pl::fp_div_call(reg.exec(), out, z.data(), A, Bq, le);
            const double t4 = now();
            T[0] = t1 - t0, T[1] = t2 - t1, T[2] = t3 - t2, T[3] = t4 - t3;
        };
        run();
        const int reps = n <= 1024 ? 12 : 5;
        double best = 1e30, bT[4];
        double bdiv = 0; long bnd = 0;
        for (int r = 0; r < reps; ++r) { TDIV = 0; NDIV = 0; run(); const double s = T[0] + T[1] + T[2] + T[3]; if (s < best) { best = s; std::copy(T, T + 4, bT); bdiv = TDIV; bnd = NDIV; } }
        std::printf("    (div1: %ld calls, %.0f us)\n", bnd, bdiv * 1e6);
        mp_real_t xf, yf; mp_real_init(xf), mp_real_init(yf);
        _mp_real_set_mpn_2exp(xf, reinterpret_cast<const ulong *>(t.data() + 2), n, -64 * n);
        double tf = 1e30;
        for (int r = 0; r < reps; ++r) { const double a = now(); mp_real_exp_bits(yf, xf, 64 * n); tf = std::min(tf, now() - a); }
        const size_t zn = size_t(sbn4::fp::len(out.ns));
        auto top120 = [](const limb *d, size_t nn, int64_t ebits, int64_t &bexp) { const int lzc = __builtin_clzll(d[nn - 1]);
            const unsigned __int128 v = ((unsigned __int128)d[nn - 1] << 64 | d[nn - 2]) << lzc | (lzc ? (d[nn - 3] >> (64 - lzc)) : 0); bexp = ebits - lzc; return v >> 8; };
        int64_t e1, e2;
        const unsigned __int128 a1 = top120(z.data(), zn, 64 * out.e + c0, e1), a2 = top120(reinterpret_cast<const limb *>(yf->d), size_t(yf->size), 64 * yf->exp, e2);
        const bool okv = e1 == e2 && (a1 > a2 ? a1 - a2 : a2 - a1) <= 2;
        std::printf("%6ld | %8.0f | %8.0f = %7.1f %7.1f %8.1f %7.1f | %5.2f | %3d | %s\n", n, tf * 1e6, best * 1e6, bT[0] * 1e6, bT[1] * 1e6, bT[2] * 1e6, bT[3] * 1e6, best / tf, rr, okv ? "ok" : "MISMATCH");
        std::fflush(stdout);
        mp_real_clear(xf), mp_real_clear(yf);
    }
}
