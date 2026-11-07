// SPDX-License-Identifier: LGPL-3.0-or-later
// fp root x^(1/n) (plan/fpow.hpp, api/fp.hpp fp::root; docs/proofs/fp-pow.md section 6): |z - x^(1/n)| < 2^leps decided
// on integers, with the sign (odd n: x's; z = 0 allowed): at F fraction bits (z, 2^leps and x^(1/n)'s scale exact),
// Zl = z - 2^leps, Zh = z + 2^leps; small n: Zl^n < |x| 2^(n F) < Zh^n exactly (Zl <= 0 holds the lower side), x and z
// first brought to small exponents exactly (x B^(-n q), z B^-q: any x.e within the format); large n (above 64): the same by
// powering at P bits with every product floored (a lower bound of Zh^n) or raised (an upper bound of Zl^n), P = 64 (k + 8)
// + log2 n bits, x's exponent kept apart. Contract 04 "fp 误差": k on the 1/16-octave grid 1 .. 512, every input kind at
// every point (x in [1/2, 1), above 1, below B^-3, near powers B^(n j), near 1 (both sides), one limb, long (2k + 3 limbs)),
// every route's n (1 the cut, 2 sqrt, 3 cbrt, 4 .. 2^16 Newton or exp / log, both forced, past 2^16 exp / log by bounded
// powers) at every point to 64 and in turn above it; the format's exponent ends (x.e near +-2^54 and -(2^55 - 64), every
// residue mod n); the plans' sizes 505, 1100, 4200 at their exact quote (a frame ending at a PROT_NONE page; one byte
// below: insufficient), with an exp basis at 4200 (the overload); the input unchanged; the domain (even n of x < 0, n =
// 0). `extended` (config/extended.json): the 1/16-octave grid from 513, every n with every kind to 2048, then each kind
// once a point (the routes in turn) to the cap (argument 2, default 65536).
#include "api/fp.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/exp_ref.hpp"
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
    if (n <= 64) {   // x's grid gx = n q + rem (0 <= rem < n): x B^(-n q) and z B^-q, the bound 2^(leps - 64 q): exactly the same
        const int64_t gx = x.e - int64_t(sbn4::fp::len(x.ns)), ni = int64_t(n);
        const int64_t q = gx >= 0 ? gx / ni : -((-gx + ni - 1) / ni);
        if (q) return within(fx{x.d, x.e - ni * q, x.ns}, n, zd, fxr{r.e - q, r.ns}, leps - 64 * q, k);
    }
    const fx z{zd, r.e, r.ns};
    if (sbn4::fp::len(z.ns) && bool(z.ns & sbn4::fp::sign_bit) != bool(x.ns & sbn4::fp::sign_bit)) return false;
    if (n <= 64) {
        const int64_t Fz = std::max<int64_t>({frac_bits(z), -leps, 0});
        const int64_t F = std::max<int64_t>(Fz, (frac_bits(x) + int64_t(n) - 1) / int64_t(n));
        const big Z = at_bits(z, F), D = pow2(leps + F);
        const big Zh = addb(Z, D);
        const bool low_trivial = cmpb(Z, D) <= 0;   // (z - 2^leps <= 0)
        const big Zl = low_trivial ? big{} : subb(Z, D);
        const big X = at_bits(x, int64_t(n) * F);   // |x| 2^(n F)
        if (!low_trivial && cmpb(powb(Zl, n), X) >= 0) return false;
        return cmpb(X, powb(Zh, n)) < 0;
    }
    // at the base 2^G, G = min(z's grid, leps): |z| = Z 2^G, 2^leps = D 2^G (no shift by z's magnitude), (Z 2^G)^n = Z^n 2^(n G)
    ++cases_large_n;
    const int64_t nz = sbn4::fp::len(z.ns), G = nz ? std::min<int64_t>(64 * (z.e - nz), leps) : leps;
    const big Z = nz ? at_bits(z, -G) : big{}, D = pow2(leps - G);
    const big Zh = addb(Z, D);
    const bool low_trivial = cmpb(Z, D) <= 0;
    const big Zl = low_trivial ? big{} : subb(Z, D);
    const int64_t P = 64 * (k + 8) + 64, fx_ = -64 * (x.e - int64_t(sbn4::fp::len(x.ns)));
    big X(x.d, x.d + sbn4::fp::len(x.ns));   // |x| = X 2^-fx_ (fx_ of either sign: x's exponent kept apart)
    trim(X);
    const i128 nG = i128(n) * G;
    if (!low_trivial) {
        const fl u = powbound(Zl, n, P, true);   // >= Zl^n
        if (cmp_scaled(u.m, u.e + nG, X, -fx_) >= 0) return false;
    }
    const fl l = powbound(Zh, n, P, false);   // <= Zh^n
    return cmp_scaled(X, -fx_, l.m, l.e + nG) < 0;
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

void one_case(const fx &x, uint64_t n, int64_t k, const char *what, const pl::fp_exp_basis *b = nullptr) {
    const int64_t top = sbn4::fp::root_top(x, n), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::root_need(x, n, leps);
    if (std::getenv("ROOT_TRACE"))
        std::printf("  root %s n %llu k %lld x.e %lld len %lld leps %lld\n", what, (unsigned long long)n, (long long)kk, (long long)x.e,
                    (long long)sbn4::fp::len(x.ns), (long long)leps), std::fflush(stdout);
    std::vector<limb> z(size_t(std::max<int64_t>(kk, 1)) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{};
    CHECK_MSG(gate::watched([&] { return b ? sbn4::fp::root(reg.exec(), r, z.data(), x, n, leps, *b)
                                           : sbn4::fp::root(reg.exec(), r, z.data(), x, n, leps); }, "fp::root").ok(),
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
void plan_case(const fx &x, uint64_t n, int64_t k, const char *what, const pl::fp_exp_basis *b = nullptr,
               pl::fp_root_route route = pl::fp_root_route::copy) {   // (copy: the default route)
    const int64_t top = sbn4::fp::root_top(x, n), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    const int64_t kk = sbn4::fp::root_need(x, n, leps);
    const auto &tu = pl::default_tuning();
    pl::fp_root_plan p;
    CHECK((route == pl::fp_root_route::copy ? pl::fp_root_query(kk, n, {0, 1}, p, tu, b)
                                            : pl::fp_root_query_route(kk, n, route, {0, 1}, p, tu, b)).ok() &&
          p.frame_bytes <= guard_room);
    std::vector<limb> z1(size_t(kk) + 8), z2(size_t(kk) + 8);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = pl::fp_root_execute(p, sbn4::exec{fr, {}}, z2.data(), x, tu, b);
    CHECK(fr.used() == 0);
    if (route != pl::fp_root_route::copy) {   // (a forced route: its own value, not the call's)
        CHECK_MSG(within(x, n, z2.data(), r2, leps, kk), "root %s, route %d: n %llu k %lld beyond 2^leps", what, int(route),
                  (unsigned long long)n, (long long)k);
        ++cases;
        return;
    }
    fxr r1{};
    CHECK(b ? sbn4::fp::root(reg.exec(), r1, z1.data(), x, n, leps, *b).ok() : sbn4::fp::root(reg.exec(), r1, z1.data(), x, n, leps).ok());
    CHECK_MSG(r1.e == r2.e && r1.ns == r2.ns && std::memcmp(z1.data(), z2.data(), size_t(sbn4::fp::len(r1.ns)) * 8) == 0,
              "root %s: n %llu k %lld: the plan's bits differ from the call's", what, (unsigned long long)n, (long long)k);
    if (p.frame_bytes) {
        pl::fp_root_plan q;
        const sbn4::status s = pl::fp_root_query(kk, n, {p.frame_bytes - 1, 1}, q, tu, b);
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

struct kind_case {
    const char *what;
    operand (*make)(int64_t k, uint64_t n);
};
operand k_half(int64_t k, uint64_t n) { return make(size_t(k) + 1, 0, R() | limb(1) << 63, (n & 1) && R.below(2)); }
operand k_above(int64_t k, uint64_t n) { return make(size_t(k) + 2, 1 + int64_t(R.below(3)), 1 + R.below(1000), (n & 1) && R.below(2)); }
operand k_below(int64_t k, uint64_t) { return make(size_t(k) + 1, -3 - int64_t(R.below(5)), 0, false); }
operand k_pow(int64_t k, uint64_t n) {   // B^(n j) (1 - B^-(k + 2)): k + 3 all-ones limbs
    operand o;
    o.d.assign(size_t(k) + 3, ~limb(0));
    o.v = {o.d.data(), n <= 64 ? int64_t(n) * int64_t(R.below(2)) : 0, uint64_t(o.d.size())};
    return o;
}
operand k_one_above(int64_t, uint64_t) { return near_one(int64_t(R.below(4)), false); }
operand k_one_below(int64_t, uint64_t) { return near_one(int64_t(R.below(4)), true); }
operand k_short(int64_t, uint64_t n) {   // one limb, at -2 .. 3
    return make(1, int64_t(R.below(6)) - 2, R() | 1, (n & 1) && R.below(2));
}
operand k_long(int64_t k, uint64_t n) { return make(2 * size_t(k) + 3, int64_t(R.below(4)) - 1, 0, (n & 1) && R.below(2)); }
const kind_case kinds[] = {{"[1/2, 1)", k_half},          {"above 1", k_above},   {"below B^-3", k_below},
                           {"near B^(n j) below", k_pow}, {"near 1 above", k_one_above}, {"near 1 below", k_one_below},
                           {"one limb", k_short},          {"long", k_long}};
const uint64_t ns_all[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 31, 32, 33, 64, 65, 100, 1000, 65537, uint64_t(1) << 40,
                           (uint64_t(1) << 63) + 5};
// one n of each route: the cut, sqrt, cbrt, Newton or exp / log (4 .. 2^16), exp / log past 2^16
const std::vector<std::vector<uint64_t>> routes = {
    {1}, {2}, {3}, {4, 5, 6, 7, 8, 9, 10, 16, 17, 31, 32, 33, 64}, {65, 100, 1000, 65536}, {65537, uint64_t(1) << 40, (uint64_t(1) << 63) + 5}};

// every kind with every n of `ns`, and both forced routes of the [1/2, 1) and above-1 kinds
void point_all(int64_t k, const std::vector<uint64_t> &ns) {
    for (uint64_t n : ns)
        for (const kind_case &c : kinds) {
            operand o = c.make(k, n);
            one_case(o.v, n, k, c.what);
            if (c.make == k_half || c.make == k_above || c.make == k_one_below) route_case(o.v, n, k, c.what);
        }
}
// every kind once, the routes in turn; one forced pair (Newton's n)
unsigned turn = 0;
void point_turn(int64_t k) {
    for (const kind_case &c : kinds) {
        const auto &rt = routes[turn++ % routes.size()];
        const uint64_t n = rt[size_t(R.below(rt.size()))];
        operand o = c.make(k, n);
        one_case(o.v, n, k, c.what);
    }
    const uint64_t n = routes[3][size_t(R.below(routes[3].size()))];
    operand o = kinds[turn % 3].make(k, n);
    route_case(o.v, n, k, "forced routes");
}

// the format's exponent ends: x.e near +-2^54 and -(2^55 - 64) at every residue mod n (the root's exponent and its limbs)
void ends() {
    for (int64_t k : {1, 3, 8, 20})
        for (uint64_t n : {uint64_t(2), uint64_t(3), uint64_t(5), uint64_t(7), uint64_t(64), uint64_t(65537), uint64_t(1) << 40,
                           (uint64_t(1) << 63) + 5})
            for (int64_t base : {int64_t(1) << 54, -(int64_t(1) << 54), -((int64_t(1) << 55) - 64)})
                for (uint64_t res = 0; res < std::min<uint64_t>(n, 8); ++res)
                    for (size_t nl : {size_t(1), size_t(k) + 1}) {
                        operand o = make(nl, base + int64_t(res), 0, (n & 1) && R.below(2));
                        one_case(o.v, n, k, "exponent end");
                    }
}

// with an exp basis (the overload): at 4200 its log and exp take it (above 4101), the forced exp / log route and the default
void with_basis() {
    const int64_t k = 4200;
    sbn4::series::exp_basis_plan bp;
    CHECK(sbn4::series::exp_basis_query(7, pl::fp_root_basis_k(k + 1), {0, 1}, bp).ok());
    std::unique_ptr<limb, decltype(&std::free)> blk(static_cast<limb *>(std::aligned_alloc(64, (bp.bytes + 63) & ~uint64_t(63))),
                                                    &std::free);
    sbn4::series::exp_basis_build(bp, reg.exec(), blk.get());
    pl::fp_exp_basis b;
    CHECK(pl::fp_exp_basis_open(blk.get(), bp.bytes, b).ok());
    for (uint64_t n : {uint64_t(4), uint64_t(5), uint64_t(65537)}) {
        operand a = make(size_t(k) + 2, 0, R() | limb(1) << 63, (n & 1) && R.below(2));
        plan_case(a.v, n, k, "with a basis", &b);
        plan_case(a.v, n, k, "with a basis", &b, pl::fp_root_route::exp_log);
        one_case(a.v, n, k, "with a basis (call)", &b);
    }
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const int64_t cap = argc > 2 ? std::atoll(argv[2]) : 65536;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 33;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    const bool progress = std::getenv("ROOT_PROGRESS");
    std::vector<int64_t> grid;   // the 1/16-octave grid: every k to 16, then round(16 2^(i / 16))
    for (int64_t k = 1; k <= 16; ++k) grid.push_back(k);
    for (int i = 1; i <= 16 * 12; ++i) {
        const int64_t k = int64_t(std::lround(16 * std::exp2(i / 16.0)));
        if (k > grid.back()) grid.push_back(k);
    }
    if (extended) {   // from 513: every n with every kind to 2048, then every kind once a point (the routes in turn) to the cap
        const std::vector<uint64_t> every(std::begin(ns_all), std::end(ns_all));
        for (int64_t k : grid) {
            if (k <= 512 || k > cap) continue;
            if (k <= 2048) point_all(k, every);
            else point_turn(k);
            if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
        }
        std::printf("fp_rootn_gate (extended): the 1/16-octave grid 513 .. %lld, %llu cases (%llu by bounded powers), %.2f s\n",
                    (long long)cap, (unsigned long long)cases, (unsigned long long)cases_large_n, gate::seconds() - t0);
        return gate::finish("fp_rootn_gate");
    }
    // every n of every route with every kind to 16 (twice) and 64 (sanitizers and checked builds: 16); every kind at every
    // point, the routes in turn, to 512
    const int64_t all = slow ? 16 : 64, top = 512;
    const std::vector<uint64_t> every(std::begin(ns_all), std::end(ns_all));
    for (int64_t k : grid) {
        if (k > top) break;
        if (k <= all) {
            for (int rep = 0; rep < (k <= 16 && !slow ? 2 : 1); ++rep) point_all(k, every);
        } else {
            point_turn(k);
        }
        if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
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
    ends();
    if (progress) std::printf("  ends at %.2f s\n", gate::seconds() - t0);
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
    if (!slow) with_basis();
    if (progress) std::printf("  plans and basis at %.2f s\n", gate::seconds() - t0);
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
