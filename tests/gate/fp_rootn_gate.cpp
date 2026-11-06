// SPDX-License-Identifier: LGPL-3.0-or-later
// fp root x^(1/n) (plan/fpow.hpp, api/fp.hpp fp::root; docs/proofs/fp-pow.md section 6): |z - x^(1/n)| < 2^leps decided
// on integers, with the sign (odd n: x's; z = 0 allowed): at F fraction bits (z, 2^leps and x^(1/n)'s scale exact),
// Zl = z - 2^leps, Zh = z + 2^leps; small n: Zl^n < |x| 2^(n F) < Zh^n exactly (Zl <= 0 holds the lower side); large n
// (above 64): the same by powering at P bits with every product floored (a lower bound of Zh^n) or raised (an upper bound
// of Zl^n), P = 64 (k + 8) + log2 n bits. Every n route (1 the cut, 2 sqrt, 3 cbrt, the exp / log one) at k 1 .. 64 on
// the 1/16-octave grid's points, at the plans' sizes 505, 1100, 4200 (sqrt, cbrt, exp / log), x in [1/2, 1), above 1,
// below B^-3, near powers B^(n j), near 1 (both sides), n up to 2^63; the plan at its exact quote (a frame ending at a
// PROT_NONE page; one byte below: insufficient), the input unchanged, the domain (even n of x < 0, n = 0).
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
gate::rng R(0x700721a5);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
uint64_t cases = 0, cases_large_n = 0;

// v exactly at F fraction bits (F >= v's own fraction bits): |v| 2^F
big at_bits(const fx &v, int64_t F) {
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
big powb(const big &a, uint64_t n) {
    big r{1}, b = a;
    for (; n; n >>= 1) {
        if (n & 1) r = mulb(r, b);
        if (n > 1) b = mulb(b, b);
    }
    return r;
}
// (a 2^-F)^n bounded at P bits: (M, E) with M 2^E <= (resp. >=) the power, M below 2^P (up: every product raised)
using i128 = __int128;
struct fl {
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
fl powbound(const big &a, uint64_t n, int64_t P, bool up) {   // a^n
    fl r{big{1}, 0}, b = norm(a, 0, P, up);
    for (; n; n >>= 1) {
        if (n & 1) r = norm(mulb(r.m, b.m), r.e + b.e, P, up);
        if (n > 1) b = norm(mulb(b.m, b.m), 2 * b.e, P, up);
    }
    return r;
}
// a 2^ea against b 2^eb (a, b >= 0; equal tops: the exponents within the operands' sizes)
int cmp_scaled(const big &a, i128 ea, const big &b, i128 eb) {
    if (a.empty() || b.empty()) return a.empty() ? (b.empty() ? 0 : -1) : 1;
    const i128 ta = bitlen(a) + ea, tb = bitlen(b) + eb;
    if (ta != tb) return ta < tb ? -1 : 1;
    const i128 m = std::min(ea, eb);
    return cmpb(shl(a, int64_t(ea - m)), shl(b, int64_t(eb - m)));
}

// |z - x^(1/n)| < 2^leps for z (r) against x, n; the sign
bool within(const fx &x, uint64_t n, const limb *zd, const fxr &r, int64_t leps, int64_t k) {
    const fx z{zd, r.e, r.ns};
    if (sbn4::fp::len(z.ns) && bool(z.ns & sbn4::fp::sign_bit) != bool(x.ns & sbn4::fp::sign_bit)) return false;
    const int64_t Fz = std::max<int64_t>({frac_bits(z), -leps, 0});
    const int64_t F = n <= 64 ? std::max<int64_t>(Fz, (frac_bits(x) + int64_t(n) - 1) / int64_t(n)) : Fz;
    const big Z = at_bits(z, F), D = pow2(leps + F);
    const big Zh = addb(Z, D);
    const bool low_trivial = cmpb(Z, D) <= 0;   // (z - 2^leps <= 0)
    const big Zl = low_trivial ? big{} : subb(Z, D);
    if (n <= 64) {
        const big X = at_bits(x, int64_t(n) * F);   // |x| 2^(n F)
        if (!low_trivial && cmpb(powb(Zl, n), X) >= 0) return false;
        return cmpb(X, powb(Zh, n)) < 0;
    }
    ++cases_large_n;
    const int64_t P = 64 * (k + 8) + 64, fx_ = frac_bits(x);
    const big X = at_bits(x, fx_);   // |x| = X 2^-fx_
    const i128 nF = i128(n) * F;     // (Z 2^-F)^n = Z^n 2^-nF
    if (!low_trivial) {
        const fl u = powbound(Zl, n, P, true);   // >= Zl^n
        if (cmp_scaled(u.m, u.e - nF, X, -fx_) >= 0) return false;
    }
    const fl l = powbound(Zh, n, P, false);   // <= Zh^n
    return cmp_scaled(X, -fx_, l.m, l.e - nF) < 0;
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
// 1 + t (sub 0) or 1 - t (sub 1), t below B^-d, on d + 3 fraction limbs
operand near_one(int64_t d, bool sub) {
    operand o;
    const int64_t nl = d + 4;
    o.d.assign(size_t(nl), 0);
    for (int64_t i = 0; i < 3; ++i) o.d[size_t(i)] = R();
    if (!sub) {
        o.d[size_t(nl - 1)] = 1;
        o.v = {o.d.data(), 1, uint64_t(nl)};
    } else {   // 1 - t: the complement below the units, all ones above t's limbs
        for (int64_t i = 0; i < nl - 1; ++i) o.d[size_t(i)] = ~o.d[size_t(i)];
        o.d.pop_back();
        while (!o.d.empty() && !o.d.back()) o.d.pop_back();
        o.v = {o.d.data(), 0, uint64_t(o.d.size())};
    }
    return o;
}

void one_case(const fx &x, uint64_t n, int64_t k, const char *what) {
    const int64_t top = sbn4::fp::root_top(x, n), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::root_need(x, n, leps);
    std::vector<limb> z(size_t(std::max<int64_t>(kk, 1)) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{};
    CHECK_MSG(gate::watched([&] { return sbn4::fp::root(reg.exec(), r, z.data(), x, n, leps); }, "fp::root").ok(),
              "root %s: n %llu k %lld failed", what,
              (unsigned long long)n, (long long)k);
    CHECK(sbn4::fp::len(r.ns) <= kk);
    for (size_t i = size_t(kk); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(within(x, n, z.data(), r, leps, kk), "root %s: n %llu k %lld (need %lld) beyond 2^leps", what,
              (unsigned long long)n, (long long)k, (long long)kk);
    ++cases;
}

// the plan at its exact quote (a frame ending at a PROT_NONE page), the same bits as the one call; one byte below
void plan_case(const fx &x, uint64_t n, int64_t k, const char *what) {
    const int64_t top = sbn4::fp::root_top(x, n), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::root_need(x, n, leps);
    pl::fp_root_plan p;
    CHECK(pl::fp_root_query(kk, n, {0, 1}, p).ok() && p.frame_bytes <= guard_room);
    std::vector<limb> z1(size_t(kk) + 8), z2(size_t(kk) + 8);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = pl::fp_root_execute(p, sbn4::exec{fr, {}}, z2.data(), x);
    CHECK(fr.used() == 0);
    fxr r1{};
    CHECK(sbn4::fp::root(reg.exec(), r1, z1.data(), x, n, leps).ok());
    CHECK_MSG(r1.e == r2.e && r1.ns == r2.ns && std::memcmp(z1.data(), z2.data(), size_t(sbn4::fp::len(r1.ns)) * 8) == 0,
              "root %s: n %llu k %lld: the plan's bits differ from the call's", what, (unsigned long long)n, (long long)k);
    if (p.frame_bytes) {
        pl::fp_root_plan q;
        const sbn4::status s = pl::fp_root_query(kk, n, {p.frame_bytes - 1, 1}, q);
        CHECK_MSG(s.c == sbn4::code::insufficient && s.needed == p.frame_bytes, "root %s: one byte below the quote", what);
    }
    CHECK_MSG(within(x, n, z2.data(), r2, leps, kk), "root %s plan: n %llu k %lld beyond 2^leps", what, (unsigned long long)n,
              (long long)k);
    ++cases;
}

// both routes forced where Newton takes (k, n) (plan::fp_root_query_route), each within 2^leps; Newton's plan at its exact
// quote (its own buffers only: no frame for the pieces)
void route_case(const fx &x, uint64_t n, int64_t k, const char *what) {
    const int64_t top = sbn4::fp::root_top(x, n), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::root_need(x, n, leps);
    if (kk < 1 || n < 4 || n > pl::fp_root_newton_nmax) return;
    for (pl::fp_root_route rt : {pl::fp_root_route::newton, pl::fp_root_route::exp_log}) {
        pl::fp_root_plan p;
        CHECK(pl::fp_root_query_route(kk, n, rt, {0, 1}, p).ok() && p.frame_bytes <= guard_room);
        std::vector<limb> z(size_t(kk) + 8, 0xa5a5a5a5a5a5a5a5ull);
        sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
        const fxr r = pl::fp_root_execute(p, sbn4::exec{fr, {}}, z.data(), x);
        CHECK(fr.used() == 0);
        for (size_t i = size_t(kk); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
        CHECK_MSG(within(x, n, z.data(), r, leps, kk), "root %s, route %d: n %llu k %lld beyond 2^leps", what, int(rt),
                  (unsigned long long)n, (long long)kk);
        ++cases;
    }
    pl::fp_root_plan q;   // (a route that cannot take: unsupported)
    CHECK(!pl::fp_root_query_route(kk, n, pl::fp_root_route::sqrt, {0, 1}, q).ok());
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
    const uint64_t ns[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 31, 32, 33, 64, 65, 100, 1000, 65537, uint64_t(1) << 40,
                           (uint64_t(1) << 63) + 5};
    for (int64_t k : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 19, 23, 27, 32, 38, 45, 54, 64})
        for (int rep = 0; rep < (slow ? 1 : 3); ++rep) {
        if (slow && k > 27) continue;
        for (uint64_t n : ns) {
            if (n > 64 && k > 19) continue;   // (the bounded powers' cost)
            const size_t ul = size_t(k) + 1;
            const bool odd = n & 1;
            operand a = make(ul, 0, R() | limb(1) << 63, odd && R.below(2));   // [1/2, 1)
            one_case(a.v, n, k, "[1/2, 1)");
            operand b = make(ul + 1, 1 + int64_t(R.below(3)), 1 + R.below(1000), odd && R.below(2));   // above 1
            one_case(b.v, n, k, "above 1");
            operand c = make(ul, -3 - int64_t(R.below(5)), 0, false);   // below B^-3
            one_case(c.v, n, k, "below B^-3");
            if (n <= 64) {   // near B^(n j): x = B^(n j) (1 - B^-(k + 2)) and just above
                big w(size_t(k) + 3, ~limb(0));
                const fx near_pow{w.data(), int64_t(n) * int64_t(R.below(2)), uint64_t(w.size())};
                one_case(near_pow, n, k, "near B^(n j) below");
            }
            operand d = near_one(int64_t(R.below(4)), false);
            one_case(d.v, n, k, "near 1 above");
            operand f = near_one(int64_t(R.below(4)), true);
            one_case(f.v, n, k, "near 1 below");
            route_case(a.v, n, k, "[1/2, 1)");
            route_case(b.v, n, k, "above 1");
            route_case(c.v, n, k, "below B^-3");
            route_case(d.v, n, k, "near 1 above");
            route_case(f.v, n, k, "near 1 below");
        }
        }
    // Newton's sizes past the small grid: k to the inline limit and past it (fitted operands at quoted shapes), n to its limit
    for (int64_t k : {96, 150, 180, 181, 300})
        for (uint64_t n : {uint64_t(4), uint64_t(7), uint64_t(100), uint64_t(65536)}) {
            if (slow && k > 96) continue;
            if (k > 180 && n > 100) continue;   // (above the inline range: fitted shapes, the quote)
            operand a = make(size_t(k) + 1, 0, R() | limb(1) << 63, false);
            route_case(a.v, n, k, "[1/2, 1) large k");
            operand b = make(size_t(k) + 2, 1 + int64_t(R.below(3)), 1 + R.below(1000), (n & 1) && R.below(2));
            route_case(b.v, n, k, "above 1 large k");
        }
    for (int64_t k : {505, 1100, 4200}) {
        if (slow && k > 1100) continue;
        for (uint64_t n : {uint64_t(2), uint64_t(3), uint64_t(4), uint64_t(5), uint64_t(7), uint64_t(17), uint64_t(64)}) {
            if (k > 1100 && n > 5) continue;
            operand a = make(size_t(k) + 2, 0, R() | limb(1) << 63, false);
            plan_case(a.v, n, k, "[1/2, 1)");
            operand b = make(size_t(k) + 3, 2, 1 + R.below(1 << 20), (n & 1) && R.below(2));
            plan_case(b.v, n, k, "above B");
        }
    }
    // the domain: even n of x < 0, n = 0 (inputs are nonzero: format.hpp)
    {
        limb one = 1, zz[4];
        fxr r{7, 7};
        const fx m1{&one, 1, 1 | sbn4::fp::sign_bit}, p1{&one, 1, 1};
        CHECK(sbn4::fp::root(reg.exec(), r, zz, m1, 2, -64).about == sbn4::subject::domain && r.e == 7);
        CHECK(sbn4::fp::root(reg.exec(), r, zz, p1, 0, -64).about == sbn4::subject::domain && r.e == 7);
        CHECK(sbn4::fp::root(reg.exec(), r, zz, m1, 3, -64).ok() && (r.ns & sbn4::fp::sign_bit) && within(m1, 3, zz, r, -64, 3));
    }
    std::printf("fp_rootn_gate: %llu cases (%llu by bounded powers), %.2f s\n", (unsigned long long)cases,
                (unsigned long long)cases_large_n, gate::seconds() - t0);
    return gate::finish("fp_rootn_gate");
}
