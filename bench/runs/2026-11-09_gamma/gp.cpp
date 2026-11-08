// Probe (docs/design/special-gamma.md 4.3, step 2): Gamma(x) for x > 0 by Stirling at p bits relative, one rank.
//   z = x + r (r = max(0, ceil(beta p - x))); S(z) = (z - 1/2) log z - z + log sqrt(2 pi) + sum_{k=1}^{N-1} c_k z^(1-2k),
//   c_k = B_2k / (2k (2k-1)) from the exact Bernoulli table (special/bernoulli.hpp), Horner in w = 1/z^2, each step at
//   its own precision; rf(x, r) = x (x+1) ... (x+r-1) by rectangular splitting (blocks of m factors: the block's integer
//   polynomial in x against x^0 .. x^m); Gamma = exp(S) / rf. The parts timed; checked against MPFR's mpfr_gamma at p + 64;
//   arb_hypgeom_gamma and mpfr_gamma timed at p.
// usage: gp p xint [beta] [reps]   (x = xint + a random p-bit fraction, seed 1)
#include <gmp.h>
#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>
#include "api/fp.hpp"
#include "core/word.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include "special/bernoulli.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace sbn4;
using limb = uint64_t;
using fp::fx;
using fp::fxr;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const exec *E;
struct val {   // an owned fx
    std::vector<limb> d;
    int64_t e = 0;
    uint64_t ns = 0;
    fx f() const { return fx{d.data(), e, ns}; }
};
static val take(size_t n) { val v; v.d.assign(n + 8, 0); return v; }
static val vmul(const fx &a, const fx &b, int64_t l) { val v = take(size_t(fp::mul_need(a, b, l)) + 1); fxr r; if (!fp::mul(*E, r, v.d.data(), a, b, l).ok()) abort(); v.e = r.e, v.ns = r.ns; return v; }
static val vdiv(const fx &a, const fx &b, int64_t l) { val v = take(size_t(fp::div_need(a, b, l)) + 1); fxr r; if (!fp::div(*E, r, v.d.data(), a, b, l).ok()) abort(); v.e = r.e, v.ns = r.ns; return v; }
static val vadd(const fx &a, const fx &b, int64_t l, bool sub) { val v = take(size_t(fp::addsub_need(a, b, l)) + 1); const fxr r = sub ? core::fp::sub(v.d.data(), a, b, l) : core::fp::add(v.d.data(), a, b, l); v.e = r.e, v.ns = r.ns; return v; }
static val vlog(const fx &a, int64_t l) { val v = take(size_t(fp::log_need(a, l)) + 1); fxr r; if (!fp::log(*E, r, v.d.data(), a, l).ok()) abort(); v.e = r.e, v.ns = r.ns; return v; }
static val vexp(const fx &a, int64_t l) { val v = take(size_t(fp::exp_need(a, l)) + 1); fxr r; if (!fp::exp(*E, r, v.d.data(), a, l).ok()) abort(); v.e = r.e, v.ns = r.ns; return v; }
static val word(uint64_t w) { val v; v.d = {w}; v.e = 1; v.ns = w ? 1 : 0; return v; }
#include "api/mul.hpp"
#include "api/div.hpp"
using ivec = std::vector<limb>;
static void itrim(ivec &a) { while (!a.empty() && !a.back()) a.pop_back(); }
static ivec imul(const ivec &a, const ivec &b) {
    if (a.empty() || b.empty()) return {};
    ivec r(a.size() + b.size());
    if (a.size() >= b.size()) { if (!sbn4::mul(*E, r.data(), a.data(), a.size(), b.data(), b.size()).ok()) abort(); }
    else if (!sbn4::mul(*E, r.data(), b.data(), b.size(), a.data(), a.size()).ok()) abort();
    itrim(r);
    return r;
}
static ivec ifact(uint64_t lo, uint64_t hi) {   // prod (lo, hi]
    if (hi - lo <= 16) { ivec r{1}; for (uint64_t k = lo + 1; k <= hi; ++k) { limb c = core::mul_1(r.data(), r.data(), r.size(), k); if (c) r.push_back(c); } return r; }
    const uint64_t m = (lo + hi) / 2;
    return imul(ifact(lo, m), ifact(m, hi));
}
static ivec ipow(limb b, uint64_t n) { ivec r{1}, x{b}; while (n) { if (n & 1) r = imul(r, x); n >>= 1; if (n) x = imul(x, x); } return r; }
static val ival(const ivec &a) { val v; v.d = a; v.d.resize(a.size() + 8, 0); v.e = int64_t(a.size()); v.ns = a.size(); return v; }
static double ld(const fx &x) {   // log2 |x| (approx)
    const int64_t n = fp::len(x.ns);
    if (!n) return -1e300;
    return std::log2(double(x.d[n - 1])) + 64.0 * double(x.e - 1);
}
int main(int argc, char **argv) {
    const int64_t p = atoll(argv[1]);
    const uint64_t xint = strtoull(argv[2], 0, 10);
    const double beta = argc > 3 ? atof(argv[3]) : 0.2;
    const int reps = argc > 4 ? atoi(argv[4]) : 3;
    const bool hybrid = argc > 5 ? atoi(argv[5]) != 0 : true;
    region reg;
    region_options o;
    o.bytes = uint64_t(8) << 30;
    if (!reg.create(o).ok()) return 5;
    E = &reg.exec();
    // x = xint + fraction of p bits (ceil(p/64)+1 limbs)
    const size_t xl = size_t(p / 64) + 2;
    val X;
    X.d.assign(xl + 1, 0);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < xl; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; X.d[i] = s; }
    X.d[xl] = xint;
    X.e = 1, X.ns = xl + 1;
    if (!xint) { X.d.pop_back(); X.e = 0; X.ns = xl; }
    const double xd = double(xint) + 0.5;
    const int64_t g = 32;   // guard bits
    const int64_t pw = p + g + int64_t(std::log2(p + 2.0)) + 8;
    // the shift and N
    uint64_t r = 0;
    while (double(xint) + double(r) < beta * double(p)) ++r;
    const double zd = xd + double(r);
    // N: smallest N with |B_2N| / (2N (2N-1) z^(2N-1)) < 2^-pw; |B_2N| ~ 2 (2N)! / (2 pi)^2N
    uint64_t N = 1;
    for (;; ++N) {
        const double lb = std::log2(2.0) + (std::lgamma(2.0 * N + 1) - 2.0 * N * std::log(2 * M_PI)) / std::log(2.0);
        const double t = lb - std::log2(2.0 * N * (2.0 * N - 1)) - (2.0 * N - 1) * std::log2(zd);
        if (t < -double(pw) || N > 1000000) break;
    }
    double best[8] = {1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9};
    val result;
    // the context (once, as a caller would hold it): B_2 .. B_2N exactly, then c_k = B_2k / (2k (2k-1)) at their
    // precision for this p (term k's: 2^-pw z^(2k-1) absolute)
    const double lz0 = std::log2(zd);
    std::vector<val> C(N);
    double t_bern = 0, t_coef = 0;
    {
        const double c0 = now();
        special::bernoulli_limits bl;
        special::bernoulli_plan bp;
        // the hybrid (argv[5] = 1): exact B_2k for k < K0 (where the exact value is shorter than the precision term k
        // needs), the rest as floats: c_k = (-1)^(k+1) F_k zeta(2k), F_k = 2 (2k-2)! / (2 pi)^(2k), F down the chain
        // F_(k-1) = F_k (2 pi)^2 / ((2k-2)(2k-3)) at the largest precision of the float range, zeta(2k) - 1 = sum_j j^-2k
        // in fixed point 2^-G, each power entering exactly when it reaches the grid and multiplied by j^2 per step
        auto qbits = [&](uint64_t k) {   // c_k's relative bits: its term's size over 2^-pw
            const double lb = 1.0 + (std::lgamma(2.0 * k + 1) - 2.0 * k * std::log(2 * M_PI)) / std::log(2.0) - std::log2(2.0 * k * (2.0 * k - 1));
            return std::max(16.0, lb - (2.0 * k - 1) * lz0 + double(pw) + 8);
        };
        auto ebits = [&](uint64_t k) { return 1.0 + (std::lgamma(2.0 * k + 1) - 2.0 * k * std::log(2 * M_PI)) / std::log(2.0) + 8; };
        uint64_t K0 = N;
        if (hybrid) {
            K0 = 1;
            while (K0 < N && ebits(K0) < qbits(K0)) ++K0;
            if (K0 < 2) K0 = 2;
        }
        if (!special::bernoulli_query(2, 2 * (K0 - 1), bl, bp).ok()) abort();
        std::vector<uint64_t> bst(bp.table_bytes / 8 + 1), bfm(bp.frame_bytes / 8 + 64);
        special::bernoulli_table bt;
        frame bf(bfm.data(), bp.frame_bytes);
        if (!special::bernoulli_execute(bp, exec{bf}, bst.data(), bt).ok()) abort();
        const double c1 = now();
        if (K0 < N) {   // the float range k = N-1 .. K0
            const int64_t Q = int64_t(qbits(K0)) + 48 + (getenv("QX") ? atoll(getenv("QX")) : 0);
            auto lF = [&](uint64_t k) { return 1.0 + (std::lgamma(2.0 * k - 1) - 2.0 * k * std::log(2 * M_PI)) / std::log(2.0); };
            // 2 pi and (2 pi)^2 at Q + 64 bits
            series::series_limits sl;
            series::constant_plan *cp = new series::constant_plan;
            if (!series::constant_query(series::constant_id::pi, -Q - 128, sl, series::series_switches{}, *cp).ok()) abort();
            val PI = take(size_t(cp->limbs) + 2);
            { const fxr rp = series::constant_execute(*cp, *E, PI.d.data()); PI.e = rp.e, PI.ns = rp.ns; }
            delete cp;
            val two = word(2);
            val TP = vmul(PI.f(), two.f(), -Q - 120);
            val T2 = vmul(TP.f(), TP.f(), -Q - 112);
            // F_(N-1) = 2 (2N-4)! / (2 pi)^(2N-2)
            const uint64_t k1 = N - 1;
            val FA = ival(ifact(0, 2 * k1 - 2));
            FA = vmul(FA.f(), two.f(), int64_t(ld(FA.f())) - Q - 8);
            val PW = word(1);
            {   // (2 pi)^(2 k1) = (T2)^k1
                val b = T2;
                double lb = ld(T2.f());
                double lr = 0;
                for (uint64_t e = k1; e;) {
                    if (e & 1) { lr += lb; PW = vmul(PW.f(), b.f(), int64_t(lr) - Q - 16); }
                    e >>= 1;
                    if (e) { lb *= 2; b = vmul(b.f(), b.f(), int64_t(lb) - Q - 16); }
                }
            }
            val F = vdiv(FA.f(), PW.f(), int64_t(lF(k1)) - Q - 8);
            // zeta(2k) - 1 = sum_{j >= 2} j^-2k: each power a mantissa of fixed relative bits R_j (what it needs down to
            // K0: q(K0) - 2 K0 log2 j), entering where it first matters (2k log2 j <= q_k + 32), times j^2 per step
            struct pw_t { uint64_t j; ivec m; int64_t e; size_t Rl; };   // value m 2^e
            std::vector<pw_t> act;
            const double qK0 = qbits(K0);
            for (uint64_t k = k1; k >= K0; --k) {
                for (uint64_t jn = act.empty() ? 2 : act.back().j + 1;; ++jn) {
                    if (2.0 * double(k) * std::log2(double(jn)) > qbits(k) + 32) break;
                    const double Rb = std::max(64.0, qK0 - 2.0 * double(K0) * std::log2(double(jn)) + 64);
                    const size_t Rl = size_t(Rb / 64) + 1;
                    ivec pwr = ipow(jn, 2 * k);
                    ivec num(Rl + pwr.size() + 1, 0);
                    num.back() = 1;
                    ivec q(num.size() - pwr.size() + 1);
                    if (!sbn4::div(*E, q.data(), num.data(), num.size(), pwr.data(), pwr.size()).ok()) abort();
                    itrim(q);
                    act.push_back(pw_t{jn, q, -64 * int64_t(num.size() - 1), Rl});
                }
                const int64_t lq = int64_t(lF(k)) - int64_t(qbits(k)) - 4;
                val ck = F;
                if (!act.empty()) {
                    val Zt;
                    bool have = false;
                    for (auto &a : act) {
                        val pv; pv.d = a.m; pv.d.resize(a.m.size() + 8, 0);
                        pv.e = int64_t(a.m.size()) + a.e / 64; pv.ns = a.m.size();
                        if (!have) { Zt = pv; have = true; }
                        else Zt = vadd(Zt.f(), pv.f(), int64_t(-qbits(k)) - 16, false);
                    }
                    val FZ = vmul(F.f(), Zt.f(), lq - 2);
                    ck = vadd(F.f(), FZ.f(), lq - 1, false);
                }
                if (k % 2 == 0) ck.ns ^= fp::sign_bit;
                C[k] = ck;
                if (k == K0) break;
                // next k: P_j *= j^2; F *= (2 pi)^2 / ((2k-2)(2k-3))
                for (auto &a : act) {   // times j^2, back to Rl limbs
                    limb cc = core::mul_1(a.m.data(), a.m.data(), a.m.size(), a.j * a.j);
                    if (cc) a.m.push_back(cc);
                    if (a.m.size() > a.Rl) { const size_t d = a.m.size() - a.Rl; a.m.erase(a.m.begin(), a.m.begin() + long(d)); a.e += 64 * int64_t(d); }
                }
                val FT = vmul(F.f(), T2.f(), int64_t(lF(k) + ld(T2.f())) - Q - 8);
                val dv = word((2 * k - 2) * (2 * k - 3));
                F = vdiv(FT.f(), dv.f(), int64_t(lF(k - 1)) - Q - 8);
            }
        }
        if (getenv("CHK") && K0 < N) {   // the float c_k against the exact table's
            special::bernoulli_plan bp2;
            if (!special::bernoulli_query(2, 2 * N, bl, bp2).ok()) abort();
            std::vector<uint64_t> bst2(bp2.table_bytes / 8 + 1), bfm2(bp2.frame_bytes / 8 + 64);
            special::bernoulli_table bt2;
            frame bf2(bfm2.data(), bp2.frame_bytes);
            if (!special::bernoulli_execute(bp2, exec{bf2}, bst2.data(), bt2).ok()) abort();
            for (uint64_t k = K0; k < N; k += (N - K0) / 8 + 1) {
                const special::bernoulli_entry &en = bt2.entry[(2 * k - bt2.lo) / 2];
                fx num{bt2.limbs + en.num_off, int64_t(en.num_len), uint64_t(en.num_len)};
                if (k % 2 == 0) num.ns |= fp::sign_bit;
                std::vector<limb> dd(en.den_len + 2, 0);
                std::memcpy(dd.data(), bt2.limbs + en.num_off + en.num_len, en.den_len * 8);
                limb c = core::mul_1(dd.data(), dd.data(), en.den_len, limb(2 * k) * limb(2 * k - 1));
                size_t dn = en.den_len;
                if (c) dd[dn++] = c;
                fx den{dd.data(), int64_t(dn), uint64_t(dn)};
                val ex = vdiv(num, den, int64_t(ld(C[k].f())) - int64_t(qbits(k)) - 64);
                val df = vadd(ex.f(), C[k].f(), int64_t(ld(C[k].f())) - int64_t(qbits(k)) - 64, true);
                std::fprintf(stderr, "k %llu (K0 %llu): q %.0f, rel err 2^%.1f\n", (unsigned long long)k, (unsigned long long)K0, qbits(k), ld(df.f()) - ld(ex.f()));
            }
        }
        for (uint64_t k = 1; k < K0; ++k) {
            const int64_t lk = int64_t((2.0 * double(k) - 1) * lz0) - pw - 4;
            const special::bernoulli_entry &en = bt.entry[(2 * k - bt.lo) / 2];
            fx num{bt.limbs + en.num_off, int64_t(en.num_len), uint64_t(en.num_len)};
            if (k % 2 == 0) num.ns |= fp::sign_bit;
            std::vector<limb> dd(en.den_len + 2, 0);
            std::memcpy(dd.data(), bt.limbs + en.num_off + en.num_len, en.den_len * 8);
            limb c = core::mul_1(dd.data(), dd.data(), en.den_len, limb(2 * k) * limb(2 * k - 1));
            size_t dn = en.den_len;
            if (c) dd[dn++] = c;
            fx den{dd.data(), int64_t(dn), uint64_t(dn)};
            C[k] = vdiv(num, den, lk - 4);
        }
        t_bern = c1 - c0, t_coef = now() - c1;
    }
    for (int rep = 0; rep < reps; ++rep) {
        double t[8];
        t[0] = now();
        t[1] = now();
        // z, w = 1/z^2, at pw relative (z ~ 2^lz)
        val R = word(r);
        val Z = r ? vadd(X.f(), R.f(), -pw - 64, false) : X;
        const double lz = std::log2(zd);
        val Z2 = vmul(Z.f(), Z.f(), int64_t(2 * lz) - pw - 8);
        val one = word(1);
        val W = vdiv(one.f(), Z2.f(), int64_t(-2 * lz) - pw - 8);
        // (2) Horner: acc_N-1 = c_{N-1}; acc_k = c_k + w acc_{k+1}; the tail = acc_1 / z. acc_k's error target:
        // 2^-pw z^(2k-1) (it is multiplied by w^(k-1) / z)
        val acc;
        for (uint64_t k = N - 1; k >= 1; --k) {
            const int64_t lk = int64_t((2.0 * double(k) - 1) * lz) - pw - 4;
            if (k == N - 1) acc = C[k];
            else {
                val t1 = vmul(W.f(), acc.f(), lk - 2);
                acc = vadd(C[k].f(), t1.f(), lk - 1, false);
            }
            if (k == 1) break;
        }
        val tail = vdiv(acc.f(), Z.f(), -pw - 2);
        t[2] = now();
        // (3) (z - 1/2) log z - z + log sqrt(2 pi)
        val LZ = vlog(Z.f(), -pw - int64_t(std::log2(zd)) - 8);
        limb hw = limb(1) << 63;
        fx half{&hw, 0, 1};
        val Zh = vadd(Z.f(), half, -pw - 64, true);
        val T1 = vmul(Zh.f(), LZ.f(), -pw - 4);
        series::series_limits sl;
        series::constant_plan *cp = new series::constant_plan;
        if (!series::constant_query(series::constant_id::pi, -pw - 16, sl, series::series_switches{}, *cp).ok()) abort();
        val PI = take(size_t(cp->limbs) + 2);
        {
            const fxr rp = series::constant_execute(*cp, *E, PI.d.data());
            PI.e = rp.e, PI.ns = rp.ns;
        }
        delete cp;
        val two = word(2);
        val TP = vmul(PI.f(), two.f(), -pw - 16);
        val LTP = vlog(TP.f(), -pw - 8);
        val S = vadd(T1.f(), Z.f(), -pw - 4, true);
        // + log(2 pi) / 2
        val LH = vmul(LTP.f(), fx{&hw, 0, 1}, -pw - 8);
        S = vadd(S.f(), LH.f(), -pw - 4, false);
        S = vadd(S.f(), tail.f(), -pw - 3, false);
        t[3] = now();
        // (4) rf(x, r) by rectangular splitting, relative pw
        val RF = word(1);
        double lrf = 0;
        if (r) {
            uint64_t m = uint64_t(std::sqrt(double(r)));
            if (m > 48) m = 48;
            if (m < 1) m = 1;
            // powers x^0 .. x^m at relative pw (x ~ xd)
            std::vector<val> P(m + 1);
            P[0] = one;
            P[1] = X;
            const double lx = std::log2(xd);
            for (uint64_t k = 2; k <= m; ++k) P[k] = vmul(P[k - 1].f(), X.f(), int64_t(double(k) * lx) - pw - 16);
            for (uint64_t j0 = 0; j0 < r; j0 += m) {
                const uint64_t mm = std::min<uint64_t>(m, r - j0);
                // integer polynomial prod_{t < mm} (x + j0 + t): coefficients a[0 .. mm] (multi-limb, nonnegative)
                const size_t cl = size_t(double(mm) * std::log2(double(j0 + mm + 1)) / 64) + 2;
                std::vector<std::vector<limb>> a(mm + 1, std::vector<limb>(cl, 0));
                a[0][0] = 1;
                for (uint64_t tt = 0; tt < mm; ++tt) {   // a(x) *= (x + c)
                    const limb cc = j0 + tt;
                    for (uint64_t k = tt + 1; k >= 1; --k) {   // a_k = a_{k-1} + c a_k
                        std::vector<limb> tmp(cl, 0);
                        core::mul_1(tmp.data(), a[k].data(), cl, cc);
                        core::add_n(a[k].data(), tmp.data(), a[k - 1].data(), cl);
                    }
                    core::mul_1(a[0].data(), a[0].data(), cl, cc);
                }
                // block value: sum a_k x^k (positive terms), at relative pw: its size ~ (x + j0 + mm/2)^mm
                const double lb = double(mm) * std::log2(xd + double(j0) + double(mm) / 2 + 1);
                val sum = word(0);
                bool have = false;
                for (uint64_t k = 0; k <= mm; ++k) {
                    size_t n = cl;
                    while (n && !a[k][n - 1]) --n;
                    if (!n) continue;
                    fx ak{a[k].data(), int64_t(n), uint64_t(n)};
                    val term = vmul(ak, P[k].f(), int64_t(lb) - pw - 16);
                    if (!have) sum = term, have = true;
                    else sum = vadd(sum.f(), term.f(), int64_t(lb) - pw - 12, false);
                }
                lrf += lb;
                RF = vmul(RF.f(), sum.f(), int64_t(lrf) - pw - 8);
            }
        }
        t[4] = now();
        // (5) Gamma = exp(S) / rf
        const double lg = std::lgamma(xd) / std::log(2.0);
        val ES = vexp(S.f(), int64_t(lg + lrf) - pw - 4);
        result = r ? vdiv(ES.f(), RF.f(), int64_t(lg) - p - 8) : ES;
        t[5] = now();
        for (int i = 0; i < 5; ++i) best[i] = std::min(best[i], t[i + 1] - t[i]);
        best[5] = std::min(best[5], t[5] - t[0]);
    }
    // MPFR reference at p + 64, timings of MPFR and arb at p
    mpfr_t mx, my, mr;
    mpfr_inits2(mpfr_prec_t(64 * (xl + 1)), mx, (mpfr_ptr)0);
    mpfr_set_ui(mx, 0, MPFR_RNDN);
    for (size_t i = fp::len(X.ns); i-- > 0;) {
        mpfr_mul_2ui(mx, mx, 64, MPFR_RNDN);
        mpfr_add_ui(mx, mx, 0, MPFR_RNDN);
        mpz_t zz; mpz_init_set_ui(zz, X.d[i] >> 32); mpz_mul_2exp(zz, zz, 32); mpz_add_ui(zz, zz, X.d[i] & 0xffffffffu);
        mpfr_add_z(mx, mx, zz, MPFR_RNDN);
        mpz_clear(zz);
    }
    mpfr_mul_2si(mx, mx, 64 * (X.e - int64_t(fp::len(X.ns))), MPFR_RNDN);
    mpfr_inits2(mpfr_prec_t(p + 64), my, mr, (mpfr_ptr)0);
    mpfr_gamma(my, mx, MPFR_RNDN);
    // our result as mpfr
    mpfr_set_ui(mr, 0, MPFR_RNDN);
    {
        const int64_t n = fp::len(result.ns);
        mpfr_t tmp; mpfr_init2(tmp, mpfr_prec_t(64 * n + 64));
        mpfr_set_ui(tmp, 0, MPFR_RNDN);
        for (int64_t i = n; i-- > 0;) {
            mpfr_mul_2ui(tmp, tmp, 64, MPFR_RNDN);
            mpz_t zz; mpz_init_set_ui(zz, result.d[i] >> 32); mpz_mul_2exp(zz, zz, 32); mpz_add_ui(zz, zz, result.d[i] & 0xffffffffu);
            mpfr_add_z(tmp, tmp, zz, MPFR_RNDN);
            mpz_clear(zz);
        }
        mpfr_mul_2si(tmp, tmp, 64 * (result.e - n), MPFR_RNDN);
        mpfr_sub(mr, tmp, my, MPFR_RNDN);
        mpfr_div(mr, mr, my, MPFR_RNDN);
        mpfr_clear(tmp);
    }
    const double relerr = mpfr_zero_p(mr) ? -1e9 : double(mpfr_get_exp(mr));
    double tm = 1e9, ta = 1e9;
    {
        mpfr_t yy; mpfr_init2(yy, mpfr_prec_t(p));
        for (int rep = 0; rep < reps; ++rep) { const double t0 = now(); mpfr_gamma(yy, mx, MPFR_RNDN); tm = std::min(tm, now() - t0); }
        mpfr_clear(yy);
        arb_t ax, ay; arb_init(ax); arb_init(ay);
        arf_set_mpfr(arb_midref(ax), mx);
        for (int rep = 0; rep < reps; ++rep) { const double t0 = now(); arb_hypgeom_gamma(ay, ax, slong(p)); ta = std::min(ta, now() - t0); }
        arb_clear(ax); arb_clear(ay);
    }
    std::printf("p %lld x %llu+: context bern %.3f coef %.3f ms (hybrid %d) | ", (long long)p, (unsigned long long)xint, t_bern * 1e3, t_coef * 1e3, int(hybrid));
    std::printf("p %lld x %llu+: r %llu N %llu | call %.3f ms: - %.3f horner %.3f log %.3f rf %.3f exp %.3f | rel err 2^%.0f | mpfr %.3f ms arb %.3f ms\n",
                (long long)p, (unsigned long long)xint, (unsigned long long)r, (unsigned long long)N, best[5] * 1e3, best[0] * 1e3, best[1] * 1e3,
                best[2] * 1e3, best[3] * 1e3, best[4] * 1e3, relerr, tm * 1e3, ta * 1e3);
    mpfr_clears(mx, my, mr, (mpfr_ptr)0);
}
