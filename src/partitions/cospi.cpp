// SPDX-License-Identifier: LGPL-3.0-or-later
// cos(pi a / b) by Newton's method on U_{b-1} (partitions/cospi.hpp).
#include "partitions/cospi.hpp"
#include "api/fp.hpp"
#include "common/check.hpp"
#include "plan/mul.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::partitions {

namespace {

using fp::fx;
using fp::fxr;

constexpr bool zero(const fx &x) noexcept { return !fp::len(x.ns); }
void must(const status &s) noexcept { SBN4_REQUIRE(s.ok(), "cospi: an fp call within its frame"); }

// x truncated to grid >= floor((leps - 1) / 64): error < 2^(leps - 1)
fx cut(const fx &x, int64_t leps) noexcept {
    const int64_t n = fp::len(x.ns), keep = x.e - ((leps - 1) >> 6);
    if (keep >= n || n == 0) return x;
    if (keep < 1) return fx{x.d, 0, 0};
    return fx{x.d + (n - keep), x.e, (x.ns & fp::sign_bit) | uint64_t(keep)};
}

struct ops {
    const exec &e;
    fx mul(const fx &a, const fx &b, int64_t leps) const noexcept {
        if (zero(a) || zero(b)) return fx{a.d, 0, 0};
        fp::limb *z = e.stack.take<fp::limb>(size_t(fp::mul_need(a, b, leps)) + 1);
        fxr r;
        must(fp::mul(e, r, z, a, b, leps));
        return fx{z, r.e, r.ns};
    }
    fx sqr(const fx &a, int64_t leps) const noexcept {
        if (zero(a)) return a;
        fp::limb *z = e.stack.take<fp::limb>(size_t(fp::mul_need(a, a, leps)) + 1);
        fxr r;
        must(fp::sqr(e, r, z, a, leps));
        return fx{z, r.e, r.ns};
    }
    fx add(const fx &a, const fx &b, int64_t leps, bool sub) const noexcept {
        if (zero(b)) return a;
        if (zero(a)) return sub ? fx{b.d, b.e, b.ns ^ fp::sign_bit} : b;
        fp::limb *z = e.stack.take<fp::limb>(size_t(fp::addsub_need(a, b, leps)) + 1);
        const fxr r = sub ? core::fp::sub(z, a, b, leps) : core::fp::add(z, a, b, leps);
        return fx{z, r.e, r.ns};
    }
    fx div_word(const fx &a, uint64_t w, int64_t leps) const noexcept {
        if (zero(a)) return a;
        fp::limb *wd = e.stack.take<fp::limb>(1);
        *wd = w;
        const fx b{wd, 1, 1};
        fp::limb *z = e.stack.take<fp::limb>(size_t(fp::div_need(a, b, leps)) + 1);
        fxr r;
        must(fp::div(e, r, z, a, b, leps));
        return fx{z, r.e, r.ns};
    }
};

// copy x into z (room for its limbs)
fx store(fp::limb *z, const fx &x) noexcept {
    const int64_t n = fp::len(x.ns);
    if (n) std::memmove(z, x.d, size_t(n) * 8);
    return fx{z, n ? x.e : 0, x.ns};
}

}  // namespace

fxr cospi(const exec &e, fp::limb *z, const fx &pi, uint64_t a, uint64_t b, int64_t leps) noexcept {
    SBN4_REQUIRE(a > 0 && 2 * a < b && b < (uint64_t(1) << 40), "cospi: 0 < a / b < 1/2");
    frame &st = e.stack;
    frame_scope scope(st);
    const ops O{e};
    const int hb = 63 - __builtin_clzll(b);   // b's top bit
    const int64_t g = 4 * int64_t(hb + 1) + 12;   // the ladder's guard bits (proofs 5.3: its errors grow < 2^(3.4 hb))
    // Newton's constant 1 / (2 s^2), s = sin(pi a / b) >= sin(pi / b) (proofs 5.2): each step's input carries
    // h = ceil(log2(1 / s)) + 3 bits more than half its output's
    const double sl = std::sin(3.14159265358979323846 * double(a) / double(b)) * (1.0 - 0x1p-40);
    const int64_t h = int64_t(std::ceil(-std::log2(sl))) + 3;
    // the start: the fp cosine at 3 limbs, |x0 - c| < 2^-189 (theta within 2^-200)
    constexpr int64_t P0 = 180;
    fp::limb aw = a, bw = b;
    const fx af{&aw, 1, 1}, bf{&bw, 1, 1};
    const fx pt = cut(pi, -210);
    const fx t1 = O.mul(pt, af, -200 + 64);
    fp::limb *zth = st.take<fp::limb>(size_t(fp::div_need(t1, bf, -201)) + 1);
    fxr rth;
    must(fp::div(e, rth, zth, t1, bf, -201));
    const fx th{zth, rth.e, rth.ns};
    fp::limb *zc0 = st.take<fp::limb>(size_t(fp::cos_need(th, -190)) + 1);
    fxr rc0;
    must(fp::cos(e, rc0, zc0, th, -190));
    fx x{zc0, rc0.e, rc0.ns};
    if (-leps + 2 <= P0) {
        const fx out = store(z, cut(x, leps - 1));
        return fxr{out.e, out.ns};
    }
    // the precisions, finest first: P_0 = -leps + 2, P_{i+1} = ceil((P_i + 2 h) / 2) while above P0
    int64_t prec[64];
    int np = 0;
    for (int64_t P = -leps + 2; P > P0 && np < 64; P = (P + 2 * h + 1) / 2) prec[np++] = P;
    // x, T, U in two buffers each (a value at the finest working grid: at most L limbs)
    const size_t L = size_t((prec[0] + g) / 64 + 4);
    fp::limb *buf = st.take<fp::limb>(6 * L);
    fp::limb *X[2] = {buf, buf + L}, *TB[2] = {buf + 2 * L, buf + 3 * L}, *UB[2] = {buf + 4 * L, buf + 5 * L};
    x = store(X[0], x);
    int xi = 0;
    static const fp::limb one_w = 1;
    const fx one{&one_w, 1, 1};
    for (int i = np - 1; i >= 0; --i) {
        const int64_t P = prec[i], w = -P - g;
        const frame::mark m = st.save();
        const fx xc = cut(x, w);
        const fx s = O.add(one, O.sqr(xc, w), w, true);   // 1 - x^2 (in this step's temporaries)
        // the ladder over b's bits below the top: (T_n, U_{n-1}) from (T_1, U_0) = (x, 1)
        fx T = xc, U = one;
        int ti = 0;
        for (int bit = hb - 1; bit >= 0; --bit) {
            const frame::mark lm = st.save();
            const fx t2 = O.sqr(T, w - 1), tu = O.mul(T, U, w - 1);
            fx T2 = O.add(O.add(t2, t2, w, false), one, w, true);   // 2 T^2 - 1
            fx U2 = O.add(tu, tu, w, false);                           // 2 T U
            if ((b >> bit) & 1) {
                const fx xt = O.mul(xc, T2, w - 1), su = O.mul(s, U2, w - 1), xu = O.mul(xc, U2, w - 1);
                const fx T3 = O.add(xt, su, w, true);   // x T_n - (1 - x^2) U_{n-1}
                U2 = O.add(T2, xu, w, false);           // T_n + x U_{n-1}
                T2 = T3;
            }
            ti ^= 1;
            T = store(TB[ti], T2);
            U = store(UB[ti], U2);
            st.rewind(lm);
        }
        // x <- x - (-1)^a U (x^2 - 1) / b = x + (-1)^a U s / b
        const fx d = O.div_word(O.mul(U, s, w), b, w);
        const fx xn = O.add(xc, d, w, (a & 1) == 1);
        xi ^= 1;
        x = store(X[xi], xn);
        st.rewind(m);
    }
    const fx out = store(z, cut(x, leps - 1));
    return fxr{out.e, out.ns};
}

uint64_t cospi_frame_bytes(uint64_t b, int64_t leps, unsigned threads) noexcept {
    unsigned lb = 0;
    while ((uint64_t(1) << lb) < b) ++lb;
    const int64_t P = -leps + 2 + 4 * int64_t(lb + 1) + 12;
    const uint64_t L = uint64_t(P / 64 + 4);
    plan::mul_limits ml;
    ml.threads = threads;
    plan::mul_plan mp;
    uint64_t mf = 0;
    if (L > 8 && plan::mul_query(L, L, false, ml, mp).ok()) mf = mp.frame_bytes;
    // the steps' kept x (geometric: < 2 L), one step's temporaries (at most 12 values of L + 2 limbs per ladder
    // level would be reclaimed only at the step's end: lb levels), the products' frames
    return uint64_t(8) * (2 * L + 16 + (12 * lb + 16) * (L + 2)) + 2 * mf + 4096;
}

}  // namespace sbn4::partitions
