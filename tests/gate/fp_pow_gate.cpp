// SPDX-License-Identifier: LGPL-3.0-or-later
// fp pow x^y (plan/fpow.hpp, api/fp.hpp fp::pow; docs/proofs/fp-pow.md section 10): |z - x^y| < 2^leps decided on
// integers for y = p / 2^s (R = |x|^y: R^(2^s) = |x|^p): with d = 2^leps, Zl = |z| - d, Zh = |z| + d at a base 2^G,
// Zl^(2^s) < |x|^p < Zh^(2^s) (p < 0: Zl^(2^s) |x|^|p| < 1 < Zh^(2^s) |x|^|p|), every power bounded at P = 64 (k + 8) +
// 128 bits (each product floored for a lower bound, raised for an upper one), the exponents kept apart (any x.e within the
// format), and the sign (x < 0, odd integer y). Contract 04 "fp 误差": both routes (binary powering: integers below 2^16;
// exp(y log |x|): the rest); k on the 1/16-octave grid 1 .. 512, every input kind at every point (every y with every kind
// to 64, the y in turn above): x in [1/2, 1), above 1, below B^-2, near 1 with y large (x = 1 + t, y ~ 1 / t), x negative
// with integer y, a one-limb integer x, a large result, long x (2k + 3 limbs), long y (three limbs, x near 1); the format's
// exponent ends: results near B^(2^55) and B^(-2^55) (x = 2 and x.e near +-2^54), past them size_limit 510 (z and out
// untouched) or zero below; the plans' 505, 1100, 4200 limbs at their exact quote, x < 0 among them, with an exp basis at
// 4200 (the overload); the domain (x < 0, y not an integer), beyond the format (size_limit), below it (zero); pow_top at
// most two limbs above the result's top (|w| below 2^46). `extended` (config/extended.json): the 1/16-octave grid from 513,
// every y with every kind to 1024, then the y in turn to the cap (argument 2, default 32768).
#include "api/fp.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/exp_ref.hpp"
#include "gen/entries.hpp"
#include "series/exp_basis.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace expref;
namespace pl = sbn4::plan;
gate::rng R(0x90ff1c2d);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
uint64_t cases = 0, cases_power = 0;
using i128 = __int128;

big at_bits(const fx &v, int64_t F) {   // |v| 2^F (F >= v's fraction bits)
    const int64_t n = sbn4::fp::len(v.ns);
    if (!n) return {};
    big X(v.d, v.d + n);
    const int64_t sh = 64 * (v.e - n) + F;
    big r = sh >= 0 ? shl(X, sh) : shr(X, -sh);
    trim(r);
    return r;
}
struct fl {   // m 2^e
    big m;
    i128 e;
};
fl norm(big m, i128 e, int64_t P, bool up) {
    trim(m);
    const int64_t b = bitlen(m);
    if (b > P) {
        const int64_t s = b - P;
        big q = shr(m, s);
        if (up && cmpb(shl(q, s), m) != 0) q = addb(q, big{1});
        m = q, e += s;
    }
    return fl{m, e};
}
fl mulf(const fl &a, const fl &b, int64_t P, bool up) { return norm(mulb(a.m, b.m), a.e + b.e, P, up); }
// (a 2^ea)^n bounded at P bits (a, n >= 1); n given as limbs (low first)
fl powf(const fl &a, const std::vector<limb> &n, int64_t P, bool up) {
    fl r{big{1}, 0}, b = norm(a.m, a.e, P, up);
    int64_t top = int64_t(n.size()) * 64 - 1;
    while (top >= 0 && !(n[size_t(top / 64)] >> (top % 64) & 1)) --top;
    for (int64_t i = top; i >= 0; --i) {
        r = mulf(r, r, P, up);
        if (n[size_t(i / 64)] >> (i % 64) & 1) r = mulf(r, b, P, up);
    }
    return r;
}
int cmpf(const fl &a, const fl &b) {   // a 2^ea vs b 2^eb
    if (a.m.empty() || b.m.empty()) return a.m.empty() ? (b.m.empty() ? 0 : -1) : 1;
    const i128 ta = bitlen(a.m) + a.e, tb = bitlen(b.m) + b.e;
    if (ta != tb) return ta < tb ? -1 : 1;
    const i128 m = std::min(a.e, b.e);
    return cmpb(shl(a.m, int64_t(a.e - m)), shl(b.m, int64_t(b.e - m)));
}

// y = (-1)^neg p 2^-s, p a natural (limbs) and s < 64
struct yv {
    std::vector<limb> p;   // |p| low first
    int s;
    bool neg;
    std::vector<limb> d;   // y's fx limbs
    int64_t e;
    uint64_t ns;
    fx v() const { return fx{d.data(), e, ns}; }   // (made on use: a copy's limbs move)
};
yv make_y(std::vector<limb> p, int s, bool neg) {
    yv y{p, s, neg, {}, 0, 0};
    // y = p 2^-s: the limbs of p 2^(64 - s) (s > 0) at e = len + (s > 0 ? 0 : 0) - ...
    std::vector<limb> d;
    if (!s) d = p;
    else {
        d.assign(p.size() + 1, 0);
        for (size_t i = 0; i < p.size(); ++i) {
            d[i] |= p[i] << (64 - s);
            d[i + 1] |= p[i] >> s;
        }
    }
    const int64_t frac = s ? 1 : 0;   // (limbs below the units)
    while (d.size() > 1 && !d.back()) d.pop_back();
    int64_t lo = 0;
    while (lo + 1 < int64_t(d.size()) && !d[size_t(lo)]) ++lo;   // (zero low limbs dropped)
    y.d.assign(d.begin() + lo, d.end());
    const int64_t n = int64_t(y.d.size()), e = int64_t(d.size()) - frac;
    y.e = e, y.ns = uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0);
    return y;
}

// |z - x^y| < 2^leps and the sign
bool within(const fx &x, const yv &y, const limb *zd, const fxr &r, int64_t leps, int64_t k) {
    const fx z{zd, r.e, r.ns};
    const bool sx = x.ns & sbn4::fp::sign_bit;
    const bool odd = y.s == 0 && !y.p.empty() && (y.p[0] & 1);
    if (sbn4::fp::len(z.ns) && bool(z.ns & sbn4::fp::sign_bit) != (sx && odd)) return false;
    // at the base 2^G, G = min(z's lowest bit, leps): |z| = Z 2^G, 2^leps = D 2^G (no shift by z's magnitude)
    const int64_t P = 64 * (k + 8) + 128, nz = sbn4::fp::len(z.ns);
    const int64_t G = nz ? std::min<int64_t>(64 * (z.e - nz), leps) : leps;
    const big Z = nz ? at_bits(z, -G) : big{}, D = pow2(leps - G);
    const fl Zh{addb(Z, D), i128(G)};
    const bool low_trivial = cmpb(Z, D) <= 0;
    const fl Zl{low_trivial ? big{} : subb(Z, D), i128(G)};
    big Xm(x.d, x.d + sbn4::fp::len(x.ns));
    trim(Xm);
    const fl X{Xm, i128(64) * (x.e - int64_t(sbn4::fp::len(x.ns)))};   // (x's exponent kept apart: any x.e)
    std::vector<limb> q(1, limb(1) << y.s);   // 2^s
    if (!y.neg) {   // Zl^q < X^p < Zh^q
        if (!low_trivial && cmpf(powf(Zl, q, P, true), powf(X, y.p, P, false)) >= 0) return false;
        return cmpf(powf(X, y.p, P, true), powf(Zh, q, P, false)) < 0;
    }
    const fl one{big{1}, 0};   // Zl^q X^|p| < 1 < Zh^q X^|p|
    if (!low_trivial && cmpf(mulf(powf(Zl, q, P, true), powf(X, y.p, P, true), P, true), one) >= 0) return false;
    return cmpf(one, mulf(powf(Zh, q, P, false), powf(X, y.p, P, false), P, false)) < 0;
}

struct operand {
    big d;
    fx v;
};
operand make(size_t nl, int64_t e, limb top, bool neg) {
    operand o;
    o.d.resize(nl);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : (R() | 1);
    o.v = {o.d.data(), e, uint64_t(nl) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}

void one_case(const fx &x, const yv &y, int64_t k, const char *what, const pl::fp_exp_basis *b = nullptr) {
    const int64_t top = sbn4::fp::pow_top(x, y.v());
    CHECK_MSG(top < sbn4::fp::pow_over, "pow %s: beyond the format (a case built wrong)", what);
    if (top >= sbn4::fp::pow_over) return;
    const int64_t leps = std::max<int64_t>(64 * (top - k) + 2 + int64_t(R.below(64)), -sbn4::fp::max_leps);
    const int64_t kk = sbn4::fp::pow_need(x, y.v(), leps);
    if (std::getenv("POW_TRACE"))
        std::printf("  pow %s k %lld x.e %lld len %lld y.e %lld len %lld leps %lld\n", what, (long long)kk, (long long)x.e,
                    (long long)sbn4::fp::len(x.ns), (long long)y.v().e, (long long)sbn4::fp::len(y.ns), (long long)leps),
            std::fflush(stdout);
    std::vector<limb> z(size_t(std::max<int64_t>(kk, 1)) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{};
    const sbn4::status st = gate::watched([&] { return b ? sbn4::fp::pow(reg.exec(), r, z.data(), x, y.v(), leps, *b)
                                                         : sbn4::fp::pow(reg.exec(), r, z.data(), x, y.v(), leps); }, "fp::pow");
    CHECK_MSG(st.ok(), "pow %s: k %lld failed (%d)", what, (long long)k, int(st.c));
    CHECK(sbn4::fp::len(r.ns) <= kk);
    // (pow_top's bounds are within a relative 2^-40 of w: one or two limbs while |w| < 2^46 bits, more beyond)
    if (kk >= 3 && sbn4::fp::len(r.ns) && top < (int64_t(1) << 40) && top > -(int64_t(1) << 40))
        CHECK_MSG(r.e >= top - 2, "pow %s: pow_top %lld more than two limbs above %lld", what, (long long)top, (long long)r.e);
    for (size_t i = size_t(kk); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(within(x, y, z.data(), r, leps, kk), "pow %s: k %lld (need %lld), y = %s%llu.. / 2^%d beyond 2^leps", what,
              (long long)k, (long long)kk, y.neg ? "-" : "", (unsigned long long)y.p[0], y.s);
    if (pl::fp_pow_route_of(y.v()) == pl::fp_pow_route::power) ++cases_power;
    ++cases;
}
void plan_case(const fx &x, const yv &y, int64_t k, const char *what, const pl::fp_exp_basis *b = nullptr) {
    const int64_t top = sbn4::fp::pow_top(x, y.v()), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::pow_need(x, y.v(), leps);
    const auto &tu = pl::default_tuning();
    pl::fp_pow_plan p;
    CHECK(pl::fp_pow_query(kk, y.v(), {0, 1}, p, tu, b).ok() && p.frame_bytes <= guard_room);
    std::vector<limb> z1(size_t(kk) + 8), z2(size_t(kk) + 8);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = pl::fp_pow_execute(p, sbn4::exec{fr, {}}, z2.data(), x, y.v(), tu, b);
    CHECK(fr.used() == 0);
    fxr r1{};
    CHECK(b ? sbn4::fp::pow(reg.exec(), r1, z1.data(), x, y.v(), leps, *b).ok() : sbn4::fp::pow(reg.exec(), r1, z1.data(), x, y.v(), leps).ok());
    CHECK_MSG(r1.e == r2.e && r1.ns == r2.ns && std::memcmp(z1.data(), z2.data(), size_t(sbn4::fp::len(r1.ns)) * 8) == 0,
              "pow %s: k %lld: the plan's bits differ from the call's", what, (long long)k);
    pl::fp_pow_plan q;
    const sbn4::status s = pl::fp_pow_query(kk, y.v(), {p.frame_bytes - 1, 1}, q, tu, b);
    CHECK_MSG(s.c == sbn4::code::insufficient && s.needed == p.frame_bytes, "pow %s: one byte below the quote", what);
    CHECK_MSG(within(x, y, z2.data(), r2, leps, kk), "pow %s plan: k %lld beyond 2^leps", what, (long long)k);
    ++cases;
}

// y: small integers (powering), integers past 2^16 (exp / log), halves and other dyadic rationals, negatives
std::vector<yv> some_y() {
    return {make_y({2}, 0, false), make_y({3}, 0, false), make_y({7}, 0, true), make_y({1}, 0, false), make_y({1}, 0, true),
            make_y({1 + R.below(60000)}, 0, R.below(2)), make_y({(uint64_t(1) << 16) + 3}, 0, false),
            make_y({1}, 1, false), make_y({3}, 2, R.below(2)), make_y({1 + R.below(1000)}, int(1 + R.below(6)), R.below(2))};
}
// every kind with y; all: every y (else the given one)
void kinds_at(int64_t k, const yv &y) {
    const size_t ul = size_t(k) + 1;
    if (!(k > 27 && y.p[0] > 60000 && y.s == 0)) {   // (the bounded powers' cost)
        operand a = make(ul, 0, R() | limb(1) << 63, false);   // [1/2, 1)
        one_case(a.v, y, k, "[1/2, 1)");
        operand bb = make(ul + 1, 1, 1 + R.below(1000), false);   // above 1
        one_case(bb.v, y, k, "above 1");
        operand c = make(ul, -2, 0, false);   // below B^-2
        if (y.p[0] <= 64 || y.s) one_case(c.v, y, k, "below B^-2");
        if (y.s == 0) {
            operand dneg = make(ul + 1, 1, 1 + R.below(30), true);   // x < 0, integer y
            one_case(dneg.v, y, k, "x < 0");
        }
        operand lg = make(2 * size_t(k) + 3, int64_t(R.below(2)), R.below(2) ? 1 : R() | limb(1) << 63, false);   // long x
        if (y.p[0] <= 64 || y.s) one_case(lg.v, y, k, "long x");
    }
    if (!(y.p[0] > 60000 && k > 13)) {   // x a one-limb integer (3 .. 1000, and 2^j)
        limb xi = R.below(2) ? 3 + R.below(998) : limb(1) << R.below(64);
        if (xi == 1) xi = 2;
        one_case(fx{&xi, 1, 1}, y, k, "one-limb integer");
    }
}
// the kinds that pick their own y: a large result, near 1 with a large y, long y
void own_y_kinds(int64_t k) {
    const size_t ul = size_t(k) + 1;
    if (k <= 27) {   // a large result: x in [2, 1000], y = q 2^(20 .. 40) (|x|^y about 2^(2^41) at most)
        operand b = make(ul + 1, 1, 2 + R.below(998), false);
        one_case(b.v, make_y({(1 + R.below(15)) << (20 + R.below(21))}, 0, R.below(2)), k, "large result");
    }
    for (int lng = 0; lng < 2; ++lng) {   // near 1 with a large y: x = 1 + t, t ~ 2^-(64 j + c), y = 2^(64 j + c - 3) q; long y: j 2
        const int64_t j = lng ? 2 : int64_t(R.below(3)), c = int64_t(R.below(60));
        big xd(size_t(k) + size_t(j) + 3, 0);
        for (size_t i = 0; i < size_t(k) + 1; ++i) xd[i] = R();
        xd[size_t(k) + 1] = limb(1) << (63 - c / 2);   // (t's top bit)
        xd.back() = 1;
        const fx x{xd.data(), 1, uint64_t(xd.size())};
        std::vector<limb> p(size_t(j) + 2, 0);
        const int64_t bit = 64 * j + c / 2 + 1;   // (t about 2^-(64 j + 1 + c / 2): y t about q in [1, 15])
        p[size_t(bit / 64)] = limb(1 + R.below(15)) << (bit % 64 > 59 ? 59 : bit % 64);
        if (lng)   // long y: every limb of p filled below its top, and a fraction (s 1 .. 63)
            for (size_t i = 0; i + 1 < p.size(); ++i) p[i] = R();
        if (lng && !p.back()) p.back() = 1;
        one_case(x, make_y(p, lng ? int(1 + R.below(63)) : 0, R.below(2)), k, lng ? "long y" : "near 1, y large");
    }
}

// the format's exponent ends: results near B^(2^55) and B^(-2^55), and past them
uint64_t ends_cases = 0;
void beyond(const fx &x, const yv &y, const char *what) {   // size_limit 510, z and out untouched
    limb zz[4] = {9, 9, 9, 9};
    fxr r{7, 7};
    const sbn4::status st = sbn4::fp::pow(reg.exec(), r, zz, x, y.v(), -64);
    CHECK_MSG(st.c == sbn4::code::unsupported && st.about == sbn4::subject::size_limit && st.value == sbn4::spec::limit_fp_pow_format.id &&
                  r.e == 7 && zz[0] == 9,
              "pow %s: code %d about %d value %u", what, int(st.c), int(st.about), st.value);
    ++ends_cases;
}
void below(const fx &x, const yv &y, const char *what) {   // |x|^y at or below B^(-2^55): within 2^leps at leps -2^61 (zero, or
                                                            // a limb at e -2^55: B^(-2^55 - 1) is still the format's)
    limb zz[4] = {9, 9, 9, 9};
    fxr r{7, 7};
    const int64_t leps = -sbn4::fp::max_leps;
    const sbn4::status st = sbn4::fp::pow(reg.exec(), r, zz, x, y.v(), leps);
    CHECK_MSG(st.ok() && (sbn4::fp::len(r.ns) == 0 || r.e >= -sbn4::fp::max_exponent) && within(x, y, zz, r, leps, 1),
              "pow %s: not within 2^leps or the format (code %d, e %lld, n %lld, top %lld)",
              what, int(st.c), (long long)r.e, (long long)sbn4::fp::len(r.ns), (long long)sbn4::fp::pow_top(x, y.v()));
    ++ends_cases;
}
// by pow_top (an upper bound, within a relative 2^-40 of w: refusals within about 2^15 limbs of B^(2^55) are its bound's):
// computed within 2^leps, beyond the format (510), or below it (zero)
void edge_case(const fx &x, const yv &y, int64_t k, const char *what) {
    const int64_t top = sbn4::fp::pow_top(x, y.v());
    if (top >= sbn4::fp::pow_over) beyond(x, y, what);
    else if (top <= -(int64_t(1) << 60)) below(x, y, what);
    else {
        one_case(x, y, k, what);
        ++ends_cases;
    }
}
void ends() {
    static const limb two = 2;
    const fx x2{&two, 1, 1};
    const int64_t B55 = int64_t(1) << 55;
    unsigned computed_near_top = 0;
    for (int64_t k : {1, 3, 8, 20}) {
        // 2^(+-64 (2^55 - j)): B^(2^55 - j) and its inverse (j 2^17: inside pow_top's margin, computed)
        for (int64_t j : {int64_t(2), int64_t(10), int64_t(1000), int64_t(1) << 17, int64_t(1) << 20})
            for (bool ng : {false, true}) {
                const yv y = make_y({uint64_t(64) * uint64_t(B55 - j)}, 0, ng);
                if (!ng && j >= (int64_t(1) << 17)) {
                    CHECK_MSG(sbn4::fp::pow_top(x2, y.v()) < sbn4::fp::pow_over, "2^(64 (2^55 - %lld)) refused", (long long)j);
                    ++computed_near_top;
                }
                edge_case(x2, y, k, "2^y near the format's ends");
            }
        for (int64_t e : {int64_t(1) << 54, -(int64_t(1) << 54)})
            for (size_t nl : {size_t(1), size_t(k) + 1}) {
                operand o = make(nl, e, 0, false);
                for (const yv &y : {make_y({1}, 1, false), make_y({2}, 0, false), make_y({1}, 0, true), make_y({3}, 1, R.below(2)),
                                    make_y({3}, 0, false)})
                    edge_case(o.v, y, k, "x.e near +-2^54");
                operand on = make(nl, e, 0, true);   // x < 0, odd and even integer y
                for (const yv &y : {make_y({1}, 0, true), make_y({2}, 0, false), make_y({3}, 0, false)}) edge_case(on.v, y, k, "x < 0, x.e near +-2^54");
            }
    }
    CHECK(computed_near_top >= 8);
    beyond(x2, make_y({uint64_t(64) * uint64_t(B55) + 64}, 0, false), "2^(64 (2^55 + 1))");
    below(x2, make_y({uint64_t(64) * uint64_t(B55) + 64}, 0, true), "2^(-64 (2^55 + 1))");
}

// with an exp basis (the overload) at 4200: its log and exp take it (above 4101 limbs)
void with_basis() {
    const int64_t k = 4200;
    for (const yv &y : {make_y({3}, 1, false), make_y({uint64_t(1) << 20}, 0, true), make_y({5}, 3, true)}) {
        sbn4::series::exp_basis_plan bp;
        CHECK(sbn4::series::exp_basis_query(7, pl::fp_pow_basis_k(k + 1, std::max<int64_t>(y.v().e, 0)), {0, 1}, bp).ok());
        std::unique_ptr<limb, decltype(&std::free)> blk(static_cast<limb *>(std::aligned_alloc(64, (bp.bytes + 63) & ~uint64_t(63))),
                                                        &std::free);
        sbn4::series::exp_basis_build(bp, reg.exec(), blk.get());
        pl::fp_exp_basis b;
        CHECK(pl::fp_exp_basis_open(blk.get(), bp.bytes, b).ok());
        operand a = make(size_t(k) + 2, 0, R() | limb(1) << 63, false);
        plan_case(a.v, y, k, "with a basis", &b);
        one_case(a.v, y, k, "with a basis (call)", &b);
    }
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const int64_t cap = argc > 2 ? std::atoll(argv[2]) : 32768;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 33;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    const bool progress = std::getenv("POW_PROGRESS");
    std::vector<int64_t> grid;   // the 1/16-octave grid: every k to 16, then round(16 2^(i / 16))
    for (int64_t k = 1; k <= 16; ++k) grid.push_back(k);
    for (int i = 1; i <= 16 * 12; ++i) {
        const int64_t k = int64_t(std::lround(16 * std::exp2(i / 16.0)));
        if (k > grid.back()) grid.push_back(k);
    }
    unsigned turn = 0;
    if (extended) {   // from 513: every y with every kind to 1024, then one y a point (in turn) to the cap; the own-y kinds
        for (int64_t k : grid) {
            if (k <= 512 || k > cap) continue;
            const std::vector<yv> ys = some_y();
            if (k <= 1024)
                for (const yv &y : ys) kinds_at(k, y);
            else
                kinds_at(k, ys[turn++ % ys.size()]);
            own_y_kinds(k);
            if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
        }
        std::printf("fp_pow_gate (extended): the 1/16-octave grid 513 .. %lld, %llu cases (%llu by powering), %.2f s\n", (long long)cap,
                    (unsigned long long)cases, (unsigned long long)cases_power, gate::seconds() - t0);
        return gate::finish("fp_pow_gate");
    }
    // every y with every kind to 64 (sanitizers and checked builds 16, TSan 8; to 16 four times, twice, once), one y a point
    // (in turn) to 512 (TSan 256: its reference arithmetic)
    const int64_t all = gate::tsan ? 8 : slow ? 16 : 64, top = gate::tsan ? 256 : 512;
    for (int64_t k : grid) {
        if (k > top) break;
        const std::vector<yv> ys = some_y();
        if (k <= all) {
            for (int rep = 0; rep < (k <= 16 ? (gate::tsan ? 1 : slow ? 2 : 4) : 1); ++rep)
                for (const yv &y : some_y()) kinds_at(k, y);
        } else {
            kinds_at(k, ys[turn++ % ys.size()]);
        }
        own_y_kinds(k);
        if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
    }
    ends();
    if (progress) std::printf("  ends at %.2f s\n", gate::seconds() - t0);
    for (int64_t k : {505, 1100, 4200}) {
        if (slow && k > 1100) continue;
        const std::vector<yv> ys = {make_y({3}, 0, false), make_y({1 + R.below(60000)}, 0, true), make_y({3}, 1, false),
                                    make_y({5}, 3, true), make_y({uint64_t(1) << 20}, 0, false), make_y({7}, 0, true)};
        for (const yv &y : ys) {
            if (k > 1100 && y.p[0] > 1000) continue;
            operand a = make(size_t(k) + 2, 0, R() | limb(1) << 63, false);
            plan_case(a.v, y, k, "[1/2, 1)");
            if (y.s == 0) {   // x < 0 at the planned sizes
                operand n = make(size_t(k) + 2, 1, 1 + R.below(30), true);
                plan_case(n.v, y, k, "x < 0");
            }
        }
    }
    if (!slow) with_basis();
    if (progress) std::printf("  plans and basis at %.2f s\n", gate::seconds() - t0);
    // the domain, beyond and below the format
    {
        limb two = 2, half_d = limb(1) << 63, buf[8];
        fxr r{7, 7};
        const fx m2{&two, 1, 1 | sbn4::fp::sign_bit}, p2{&two, 1, 1}, half{&half_d, 0, 1};
        const yv yh = make_y({1}, 1, false), ybig = make_y({uint64_t(1) << 62}, 0, false), yhuge = make_y({0, 0, 1}, 0, false);
        CHECK(sbn4::fp::pow(reg.exec(), r, buf, m2, yh.v(), -64).about == sbn4::subject::domain && r.e == 7);
        CHECK(sbn4::fp::pow(reg.exec(), r, buf, p2, ybig.v(), -64).about == sbn4::subject::size_limit && r.e == 7);
        CHECK(sbn4::fp::pow(reg.exec(), r, buf, half, yhuge.v(), -64).ok() && sbn4::fp::len(r.ns) == 0);
    }
    std::printf("fp_pow_gate: %llu cases (%llu by powering, %llu at the exponent ends), %.2f s\n", (unsigned long long)cases,
                (unsigned long long)cases_power, (unsigned long long)ends_cases, gate::seconds() - t0);
    return gate::finish("fp_pow_gate");
}
