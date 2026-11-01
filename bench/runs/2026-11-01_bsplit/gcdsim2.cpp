// P5 and P2 (docs/design/bsplit.md section 6): GCD factorization on the binary-splitting tree of four formulas, sizes
// only (log2 bits; no big-integer arithmetic), with real factor sets (sorted (prime, exponent) vectors), so the
// bookkeeping is timed too. Series S = sum_k a(k) prod_{j<=k} p(j)/q(j); leaf (U, D, T) = (p(k), q(k), a(k) p(k));
// merge U = U_L U_R, D = D_L D_R, T = T_L D_R + U_L T_R; removal of g = gcd(U_L, D_R) (odd part) by exact division of
// both (cost DC M(bits) each, plus the expansion of g, E M(g bits)); powers of two are binary exponents (free).
// Cost proxy of a product with an r-bit result: r log2 r (the units of P1, P6). Trees: exact (the whole tree) and
// hybrid (a node [a, b) whose sizes exceed prec(a) = (N - a) decay + 128 bits becomes a mantissa of prec(a) bits;
// nothing above it is removed).
// usage: gcdsim2 FORMULA N [DC E TH FREE ABOVE]   FORMULA: chud | zeta3 | log2 | catalan; DC (3.5), E (7), TH (0: every
// merge); FREE: removal is free in nodes of at most FREE terms (the factored-form bottom, integers formed from the
// remaining prime powers by word products; 0: none); ABOVE (1): larger nodes remove by division per TH, 0: not at all
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using u32 = uint32_t;
using u64 = uint64_t;
struct pe { u32 p, e; };
using fset = std::vector<pe>;
static std::vector<u32> spf;
static double LG(double x) { return x > 1 ? std::log2(x) : 0; }
static double cost(double r) { return r > 1 ? r * std::log2(r) : 0; }
struct lin { u64 a; int64_t b; u32 e; };   // (a k + b)^e
struct formula { std::vector<lin> p, q; std::vector<pe> cq; u32 twos_q = 0; double decay; int a_kind; u64 begin; };
static formula make(const std::string &f) {
    if (f == "chud") return {{{6, -5, 1}, {2, -1, 1}, {6, -1, 1}}, {{1, 0, 3}}, {{3, 2}, {5, 3}, {23, 3}, {29, 3}}, 15, 47.11, 1, 1};
    if (f == "zeta3") return {{{1, 0, 5}}, {{2, 1, 5}}, {}, 5, 10.0, 2, 1};
    if (f == "log2") return {{{2, -1, 1}}, {{2, 1, 1}}, {{3, 2}}, 0, 3.17, 0, 1};
    return {{{1, 0, 1}, {2, -1, 1}}, {{2, 1, 2}}, {}, 1, 2.0, 0, 1};   // catalan: k(2k-1) / 2(2k+1)^2
}
static double abits(const formula &F, u64 k) {
    if (F.a_kind == 1) return LG(13591409.0 + 545140134.0 * double(k));
    if (F.a_kind == 2) return LG(205.0 * k * k + 250.0 * k + 77);
    return 0;
}
// factor v (odd part into s, its 2-adic valuation returned)
static u32 factor(u64 v, u32 e, fset &s) {
    u32 t = 0;
    while (!(v & 1)) v >>= 1, ++t;
    while (v > 1) {
        const u32 p = spf[v];
        u32 c = 0;
        while (v % p == 0) v /= p, ++c;
        s.push_back({p, c * e});
    }
    return t * e;
}
static void normalize(fset &s) {
    std::sort(s.begin(), s.end(), [](pe x, pe y) { return x.p < y.p; });
    size_t j = 0;
    for (size_t i = 0; i < s.size(); ++i)
        if (j && s[j - 1].p == s[i].p) s[j - 1].e += s[i].e;
        else s[j++] = s[i];
    s.resize(j);
}
static double bits(const fset &s) { double b = 0; for (auto x : s) b += x.e * LG(x.p); return b; }
static void addto(fset &r, const fset &x, fset &tmp) {   // r *= x
    tmp.clear();
    size_t i = 0, j = 0;
    while (i < r.size() && j < x.size())
        if (r[i].p == x[j].p) tmp.push_back({r[i].p, r[i].e + x[j].e}), ++i, ++j;
        else if (r[i].p < x[j].p) tmp.push_back(r[i++]);
        else tmp.push_back(x[j++]);
    while (i < r.size()) tmp.push_back(r[i++]);
    while (j < x.size()) tmp.push_back(x[j++]);
    r.swap(tmp);
}
static double common_bits(const fset &a, const fset &b) {   // the common part's bits (read only)
    double g = 0;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size())
        if (a[i].p == b[j].p) g += std::min(a[i].e, b[j].e) * LG(a[i].p), ++i, ++j;
        else if (a[i].p < b[j].p) ++i;
        else ++j;
    return g;
}
static double take_common(fset &a, fset &b) {   // removes the common part from both; returns its bits
    double g = 0;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size())
        if (a[i].p == b[j].p) { const u32 c = std::min(a[i].e, b[j].e); a[i].e -= c, b[j].e -= c; g += c * LG(a[i].p); ++i, ++j; }
        else if (a[i].p < b[j].p) ++i;
        else ++j;
    auto clean = [](fset &s) { size_t k = 0; for (auto x : s) if (x.e) s[k++] = x; s.resize(k); };
    if (g > 0) clean(a), clean(b);
    return g;
}
struct node { fset U, D; double u, d, t; u32 u2, d2; bool exact; };
struct sim {
    const formula &F;
    u64 N;
    bool hybrid, remove;
    double DC, E, TH;
    u64 FREE = 0;
    bool ABOVE = true;
    double mul = 0, div = 0, gbits = 0, book_ns = 0;
    std::vector<double> lv_ops, lv_g;
    fset tmp;
    node leaf(u64 k) {
        node n{};
        n.exact = true;
        n.u2 = 0, n.d2 = F.twos_q;
        if (!remove) {   // sizes only: the odd parts' bits from the values
            double u = 0, d = 0;
            for (auto f : F.p) { const u64 v = u64(int64_t(f.a * k) + f.b); const u32 t = __builtin_ctzll(v); n.u2 += t * f.e; u += f.e * LG(double(v >> t)); }
            for (auto f : F.q) { const u64 v = u64(int64_t(f.a * k) + f.b); const u32 t = __builtin_ctzll(v); n.d2 += t * f.e; d += f.e * LG(double(v >> t)); }
            for (auto c : F.cq) d += c.e * LG(c.p);
            n.u = u, n.d = d, n.t = u + abits(F, k);
            return n;
        }
        for (auto f : F.p) n.u2 += factor(u64(int64_t(f.a * k) + f.b), f.e, n.U);
        for (auto f : F.q) n.d2 += factor(u64(int64_t(f.a * k) + f.b), f.e, n.D);
        for (auto c : F.cq) n.D.push_back(c);
        normalize(n.U), normalize(n.D);
        n.u = bits(n.U), n.d = bits(n.D);
        n.t = n.u + abits(F, k);
        return n;
    }
    node run(u64 a, u64 b, unsigned level) {
        if (b - a == 1) return leaf(a);
        const u64 m = (a + b) / 2;
        node L = run(a, m, level + 1), R = run(m, b, level + 1);
        node n{};
        n.exact = L.exact && R.exact;
        if (lv_ops.size() <= level) lv_ops.resize(level + 1), lv_g.resize(level + 1);
        // powers of two: free (binary exponents), cancel min(u2_L, d2_R)
        const u32 c2 = std::min(L.u2, R.d2);
        L.u2 -= c2, R.d2 -= c2;
        double ul = L.u, dr = R.d;
        if (n.exact && remove) {
            double g = common_bits(L.U, R.D);
            lv_ops[level] += ul + dr, lv_g[level] += 2 * g;
            const bool free_here = b - a <= FREE;
            if (g > 0 && (free_here || (ABOVE && 2 * g >= TH * (ul + dr)))) {
                g = take_common(L.U, R.D);
                if (!free_here) div += DC * (cost(ul) + cost(dr)) + E * cost(g);
                gbits += g;
                ul -= g, dr -= g;
            }
        }
        const double tl = L.t, ur = R.u, dl = L.d, tr = R.t;
        mul += cost(tl + dr) + cost(dl + dr) + cost(ul + tr) + cost(ul + ur);
        n.t = std::max(tl + dr, ul + tr) + 1, n.d = dl + dr, n.u = ul + ur;
        n.u2 = L.u2 + R.u2, n.d2 = L.d2 + R.d2;
        if (n.exact && remove) {
            n.U.swap(L.U), addto(n.U, R.U, tmp);
            n.D.swap(L.D), addto(n.D, R.D, tmp);
        }
        if (hybrid) {
            const double prec = double(N - a) * F.decay + 128;
            if (std::max({n.t, n.d, n.u}) > prec) {
                n.exact = false;
                fset().swap(n.U), fset().swap(n.D);
                n.t = std::min(n.t, prec), n.d = std::min(n.d, prec), n.u = std::min(n.u, prec);
            }
        }
        return n;
    }
};
int main(int argc, char **argv) {
    const std::string fname = argv[1];
    const u64 N = strtoull(argv[2], 0, 0);
    const double DC = argc > 3 ? atof(argv[3]) : 3.5, E = argc > 4 ? atof(argv[4]) : 7.0, TH = argc > 5 ? atof(argv[5]) : 0;
    const u64 FREE = argc > 6 ? strtoull(argv[6], 0, 0) : 0;
    const bool ABOVE = argc > 7 ? atoi(argv[7]) != 0 : true;
    const formula F = make(fname);
    u64 maxv = 0;
    for (auto f : F.p) maxv = std::max<u64>(maxv, f.a * N + std::max<int64_t>(f.b, 0));
    for (auto f : F.q) maxv = std::max<u64>(maxv, f.a * N + std::max<int64_t>(f.b, 0));
    spf.resize(maxv + 2);
    for (u64 i = 0; i < spf.size(); ++i) spf[i] = u32(i);
    for (u64 i = 2; i * i < spf.size(); ++i)
        if (spf[i] == i)
            for (u64 j = i * i; j < spf.size(); j += i)
                if (spf[j] == j) spf[j] = u32(i);
    for (int hybrid = 0; hybrid < 2; ++hybrid) {
        sim base{F, N, bool(hybrid), false, DC, E, TH};
        auto t0 = std::chrono::steady_clock::now();
        base.run(F.begin, F.begin + N, 0);
        const double wb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        sim s{F, N, bool(hybrid), true, DC, E, TH};
        s.FREE = FREE, s.ABOVE = ABOVE;
        t0 = std::chrono::steady_clock::now();
        s.run(F.begin, F.begin + N, 0);
        const double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("%-7s N %9llu %s DC %.1f E %.1f TH %.2f FREE %llu%s: products %.3f, + removal %.3f; bookkeeping %.0f ns/term (wall %.1f s)\n",
               fname.c_str(), (unsigned long long)N, hybrid ? "hybrid" : "exact ", DC, E, TH, (unsigned long long)FREE, ABOVE ? "" : " only", s.mul / base.mul,
               (s.mul + s.div) / base.mul, (ws - wb) * 1e9 / double(N), ws);
        if (!hybrid) {
            printf("  share removed per level (left num + right den):");
            for (size_t l = 0; l < s.lv_ops.size(); ++l) if (s.lv_ops[l] > 0) printf(" %zu:%.2f", l, s.lv_g[l] / s.lv_ops[l]);
            printf("\n");
        }
        fflush(stdout);
    }
}
