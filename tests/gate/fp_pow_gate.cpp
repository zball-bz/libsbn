// SPDX-License-Identifier: LGPL-3.0-or-later
// fp pow x^y (plan/fpow.hpp, api/fp.hpp fp::pow; docs/proofs/fp-pow.md section 10): |z - x^y| < 2^leps decided on
// integers for y = p / 2^s (R = |x|^y: R^(2^s) = |x|^p): with d = 2^leps, Zl = |z| - d, Zh = |z| + d at F bits,
// Zl^(2^s) < |x|^p < Zh^(2^s) (p < 0: Zl^(2^s) |x|^|p| < 1 < Zh^(2^s) |x|^|p|), every power bounded at P = 64 (k + 8) +
// 128 bits (each product floored for a lower bound, raised for an upper one), and the sign (x < 0, odd integer y).
// Both routes (binary powering: integers below 2^16; exp(y log |x|): the rest), k 1 .. 64 and the plans' 505, 1100,
// 4200 limbs at their exact quote; x in [1/2, 1), above 1, below B^-2, near 1 with y large (x = 1 + t, y ~ 1 / t), x
// negative with integer y; the domain (x < 0, y not an integer), beyond the format (size_limit), below it (zero);
// pow_top at most two limbs above the result's top.
#include "api/fp.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/exp_ref.hpp"
#include <algorithm>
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
int64_t frac_bits(const fx &v) {
    const int64_t n = sbn4::fp::len(v.ns);
    return n ? std::max<int64_t>(0, 64 * (n - v.e)) : 0;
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
    const fl X{at_bits(x, frac_bits(x)), -i128(frac_bits(x))};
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

void one_case(const fx &x, const yv &y, int64_t k, const char *what) {
    const int64_t top = sbn4::fp::pow_top(x, y.v());
    CHECK(top < sbn4::fp::pow_over);
    const int64_t leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::pow_need(x, y.v(), leps);
    std::vector<limb> z(size_t(std::max<int64_t>(kk, 1)) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{};
    const sbn4::status st = gate::watched([&] { return sbn4::fp::pow(reg.exec(), r, z.data(), x, y.v(), leps); }, "fp::pow");
    CHECK_MSG(st.ok(), "pow %s: k %lld failed (%d)", what, (long long)k, int(st.c));
    CHECK(sbn4::fp::len(r.ns) <= kk);
    if (kk >= 3 && sbn4::fp::len(r.ns)) CHECK_MSG(r.e >= top - 2, "pow %s: pow_top %lld more than two limbs above %lld", what,
                                                  (long long)top, (long long)r.e);
    for (size_t i = size_t(kk); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(within(x, y, z.data(), r, leps, kk), "pow %s: k %lld (need %lld), y = %s%llu.. / 2^%d beyond 2^leps", what,
              (long long)k, (long long)kk, y.neg ? "-" : "", (unsigned long long)y.p[0], y.s);
    if (pl::fp_pow_route_of(y.v()) == pl::fp_pow_route::power) ++cases_power;
    ++cases;
}
void plan_case(const fx &x, const yv &y, int64_t k, const char *what) {
    const int64_t top = sbn4::fp::pow_top(x, y.v()), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::pow_need(x, y.v(), leps);
    pl::fp_pow_plan p;
    CHECK(pl::fp_pow_query(kk, y.v(), {0, 1}, p).ok() && p.frame_bytes <= guard_room);
    std::vector<limb> z1(size_t(kk) + 8), z2(size_t(kk) + 8);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = pl::fp_pow_execute(p, sbn4::exec{fr, {}}, z2.data(), x, y.v());
    CHECK(fr.used() == 0);
    fxr r1{};
    CHECK(sbn4::fp::pow(reg.exec(), r1, z1.data(), x, y.v(), leps).ok());
    CHECK_MSG(r1.e == r2.e && r1.ns == r2.ns && std::memcmp(z1.data(), z2.data(), size_t(sbn4::fp::len(r1.ns)) * 8) == 0,
              "pow %s: k %lld: the plan's bits differ from the call's", what, (long long)k);
    pl::fp_pow_plan q;
    const sbn4::status s = pl::fp_pow_query(kk, y.v(), {p.frame_bytes - 1, 1}, q);
    CHECK_MSG(s.c == sbn4::code::insufficient && s.needed == p.frame_bytes, "pow %s: one byte below the quote", what);
    CHECK_MSG(within(x, y, z2.data(), r2, leps, kk), "pow %s plan: k %lld beyond 2^leps", what, (long long)k);
    ++cases;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 32;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    for (int64_t k : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 19, 23, 27, 32, 38, 45, 54, 64}) {
        if (slow && k > 19) continue;
        for (int rep = 0; rep < (slow ? 1 : 4); ++rep) {
            const size_t ul = size_t(k) + 1;
            // y: small integers (powering), integers past 2^16 (exp / log), halves and other dyadic rationals, negatives
            const std::vector<yv> ys = {
                make_y({2}, 0, false), make_y({3}, 0, false), make_y({7}, 0, true), make_y({1}, 0, false), make_y({1}, 0, true),
                make_y({1 + R.below(60000)}, 0, R.below(2)), make_y({(uint64_t(1) << 16) + 3}, 0, false),
                make_y({1}, 1, false), make_y({3}, 2, R.below(2)), make_y({1 + R.below(1000)}, int(1 + R.below(6)), R.below(2))};
            for (const yv &y : ys) {
                if (k > 27 && y.p[0] > 60000 && y.s == 0) continue;   // (the bounded powers' cost)
                operand a = make(ul, 0, R() | limb(1) << 63, false);   // [1/2, 1)
                one_case(a.v, y, k, "[1/2, 1)");
                operand b = make(ul + 1, 1, 1 + R.below(1000), false);   // above 1
                one_case(b.v, y, k, "above 1");
                operand c = make(ul, -2, 0, false);   // below B^-2
                if (y.p[0] <= 64 || y.s) one_case(c.v, y, k, "below B^-2");
                if (y.s == 0) {
                    operand dneg = make(ul + 1, 1, 1 + R.below(30), true);   // x < 0, integer y
                    one_case(dneg.v, y, k, "x < 0");
                }
            }
            // x a one-limb integer (3 .. 1000, and 2^j): every y
            for (const yv &y : ys) {
                if (y.p[0] > 60000 && k > 13) continue;
                limb xi = R.below(2) ? 3 + R.below(998) : limb(1) << R.below(64);
                if (xi == 1) xi = 2;
                one_case(fx{&xi, 1, 1}, y, k, "one-limb integer");
            }
            // a large result: x in [2, 1000], y = q 2^(20 .. 40) (|x|^y about 2^(2^41) at most)
            if (k <= 27) {
                operand b = make(ul + 1, 1, 2 + R.below(998), false);
                one_case(b.v, make_y({(1 + R.below(15)) << (20 + R.below(21))}, 0, R.below(2)), k, "large result");
            }
            // near 1 with a large y: x = 1 + t, t ~ 2^-(64 j + c), y = 2^(64 j + c - 3) q
            {
                const int64_t j = int64_t(R.below(3)), c = int64_t(R.below(60));
                big xd(size_t(k) + size_t(j) + 3, 0);
                for (size_t i = 0; i < size_t(k) + 1; ++i) xd[i] = R();
                xd[size_t(k) + 1] = limb(1) << (63 - c / 2);   // (t's top bit)
                xd.back() = 1;
                const fx x{xd.data(), 1, uint64_t(xd.size())};
                std::vector<limb> p(size_t(j) + 2, 0);
                const int64_t bit = 64 * j + c / 2 + 1;   // (t about 2^-(64 j + 1 + c / 2): y t about q in [1, 15])
                p[size_t(bit / 64)] = limb(1 + R.below(15)) << (bit % 64 > 59 ? 59 : bit % 64);
                one_case(x, make_y(p, 0, R.below(2)), k, "near 1, y large");
            }
        }
    }
    for (int64_t k : {505, 1100, 4200}) {
        if (slow && k > 1100) continue;
        const std::vector<yv> ys = {make_y({3}, 0, false), make_y({1 + R.below(60000)}, 0, true), make_y({3}, 1, false),
                                    make_y({5}, 3, true), make_y({uint64_t(1) << 20}, 0, false)};
        for (const yv &y : ys) {
            if (k > 1100 && y.p[0] > 1000) continue;
            operand a = make(size_t(k) + 2, 0, R() | limb(1) << 63, false);
            plan_case(a.v, y, k, "[1/2, 1)");
        }
    }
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
    std::printf("fp_pow_gate: %llu cases (%llu by powering), %.2f s\n", (unsigned long long)cases,
                (unsigned long long)cases_power, gate::seconds() - t0);
    return gate::finish("fp_pow_gate");
}
