// scratch: v4 gcd / gcdext / jacobi at large sizes on frames of exactly the quote, against v3 (gcd, jacobi) and the
// identity a x + b y = g (gcdext); random pairs and pairs with a common factor of n/4 limbs.
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "sbn3/gcd.h"
#include "sbn3/jacobi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using limb = uint64_t;
static uint64_t seed = 0x7a1c3e55;
static limb rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static size_t norm(const std::vector<limb> &v, size_t n) { while (n && !v[n - 1]) --n; return n; }
static std::vector<uint8_t> big(512u << 20);
static void *aligned(size_t) { return (void *)((uintptr_t(big.data()) + 4095) & ~uintptr_t(4095)); }
// r = a b (v4 mul)
static std::vector<limb> mulv(const std::vector<limb> &a, size_t an, const std::vector<limb> &b, size_t bn) {
    std::vector<limb> r(an + bn + 1);
    std::vector<uint8_t> w(64u << 20);
    sbn4::frame f(w.data(), w.size());
    const sbn4::exec e{f};
    if (an && bn) (void)sbn4::mul(e, r.data(), a.data(), an, b.data(), bn);
    return r;
}
// signed add: (x, xs) += (y, ys), magnitudes
static void sadd(std::vector<limb> &x, bool &xs, const std::vector<limb> &y, bool ys) {
    size_t n = std::max(x.size(), y.size()) + 1;
    x.resize(n); std::vector<limb> yy(y); yy.resize(n);
    if (xs == ys) { unsigned __int128 c = 0; for (size_t i = 0; i < n; ++i) { c += (unsigned __int128)x[i] + yy[i]; x[i] = limb(c); c >>= 64; } return; }
    int cmp = 0; for (size_t i = n; i-- > 0;) if (x[i] != yy[i]) { cmp = x[i] > yy[i] ? 1 : -1; break; }
    const std::vector<limb> &p = cmp >= 0 ? x : yy, &q = cmp >= 0 ? yy : x;
    std::vector<limb> r(n); limb bw = 0;
    for (size_t i = 0; i < n; ++i) { unsigned __int128 d = (unsigned __int128)p[i] - q[i] - bw; r[i] = limb(d); bw = (d >> 64) ? 1 : 0; }
    xs = cmp >= 0 ? xs : ys; x = r;
}
int main(int argc, char **argv) {
    int bad = 0;
    for (int i = 1; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 0);
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<limb> a(n), b(n);
            if (!mode) {
                for (auto &x : a) x = rnd(); for (auto &x : b) x = rnd();
                a[n - 1] |= limb(1) << 63, b[n - 1] |= limb(1) << 63;
            } else {   // common factor g of n/4 limbs
                const size_t gn = n / 4, xn = n - gn;
                std::vector<limb> g(gn), x(xn), y(xn);
                for (auto &v : g) v = rnd(); for (auto &v : x) v = rnd(); for (auto &v : y) v = rnd();
                g[gn - 1] |= limb(1) << 63, x[xn - 1] |= limb(1) << 62, y[xn - 1] |= limb(1) << 62;
                g[0] |= 1, y[0] |= 1;
                auto A = mulv(g, gn, x, xn), B = mulv(g, gn, y, xn);
                std::copy(A.begin(), A.begin() + n, a.begin()); std::copy(B.begin(), B.begin() + n, b.begin());
            }
            const size_t an = norm(a, n), bn = norm(b, n);
            if (!mode) b[0] |= 1;   // odd for jacobi (mode 1: g and y odd)
            // gcd
            sbn4::plan::gcd_plan p{};
            if (!sbn4::plan::gcd_query(an, bn, {}, p).ok()) { printf("n %zu: gcd query failed\n", n); bad++; continue; }
            std::vector<limb> g4(std::min(an, bn) + 4), g3(std::min(an, bn) + 4);
            size_t gn4;
            { sbn4::frame f(aligned(p.frame_bytes), p.frame_bytes); const sbn4::exec e{f}; gn4 = sbn4::plan::gcd_execute(p, e, g4.data(), a.data(), b.data()); }
            const size_t q3 = sbn3_gcd_scratch_bytes(an, bn, 1);
            std::vector<uint8_t> w3(q3 + 4096);
            const size_t gn3 = sbn3_gcd(g3.data(), a.data(), an, b.data(), bn, w3.data(), q3, nullptr);
            const bool gok = gn4 == gn3 && !memcmp(g4.data(), g3.data(), gn4 * 8);
            // jacobi
            sbn4::plan::gcd_plan pj{};
            int j4 = 9;
            if (sbn4::plan::jacobi_query(an, bn, {}, pj).ok()) { sbn4::frame f(aligned(pj.frame_bytes), pj.frame_bytes); const sbn4::exec e{f}; j4 = sbn4::plan::jacobi_execute(pj, e, a.data(), b.data()); }
            const size_t qj = sbn3_jacobi_scratch_bytes(an, bn, 1);
            std::vector<uint8_t> wj(qj + 4096);
            const int j3 = sbn3_jacobi(a.data(), an, b.data(), bn, wj.data(), qj, nullptr);
            // gcdext: identity
            bool xok = true;
            if (n <= 300000) {
                sbn4::plan::gcd_plan px{};
                if (!sbn4::plan::gcdext_query(an, bn, 3, {}, px).ok()) xok = false;
                else {
                    std::vector<limb> G(std::min(an, bn) + 4), X(bn + 4), Y(an + 4);
                    sbn4::plan::signed_limbs xs{X.data(), 0, false}, ys{Y.data(), 0, false};
                    size_t Gn;
                    { sbn4::frame f(aligned(px.frame_bytes), px.frame_bytes); const sbn4::exec e{f}; Gn = sbn4::plan::gcdext_execute(px, e, G.data(), &xs, &ys, a.data(), b.data()); }
                    auto ax = mulv(a, an, X, xs.n), by = mulv(b, bn, Y, ys.n);
                    bool s1 = xs.negative, s2 = ys.negative;
                    sadd(ax, s1, by, s2);
                    const size_t sn = norm(ax, ax.size());
                    xok = Gn == gn3 && !memcmp(G.data(), g3.data(), Gn * 8) && sn == Gn && !memcmp(ax.data(), G.data(), Gn * 8) && (!sn || !s1);
                }
            }
            printf("n %8zu %s: gcd %s (gn %zu) jacobi %s (%d) gcdext %s\n", n, mode ? "common" : "random", gok ? "ok" : "MISMATCH", gn4,
                   j4 == j3 ? "ok" : "MISMATCH", j4, n <= 300000 ? (xok ? "ok" : "MISMATCH") : "-");
            bad += !gok + (j4 != j3) + !xok;
        }
    }
    printf("%s\n", bad ? "FAILURES" : "all ok");
    return bad != 0;
}
