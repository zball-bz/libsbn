// SPDX-License-Identifier: LGPL-3.0-or-later
// fp asin, acos, atan2 above the S tier (plan/ftrig.hpp, docs/proofs/fp-trig.md 21, 22): planned at the exact quote
// (a frame ending at a PROT_NONE page, one byte below insufficient, no write past z), |z - f| < 2^leps decided by
// tests/support/trig_checks.hpp (long x near 1: its inverse check at x's own precision), k 505, 777, 1100:
//   - asin, acos: [1/2, 1), below 2^-32, below B^-1 and B^-2 (asin's relative grid), asin's tiny path at and past the
//     threshold, x = 1 - delta with delta below B^-1, B^-k/3, B^-k and B^-(2k + 2) (x's limbs past 2 Wd + 4: the
//     truncated window; c below a unit), |x| = 1, both signs;
//   - atan2: (y, x) in every quadrant with |y| above and below |x|, x = 0, y = 0 with x < 0, small angles on the relative
//     grid at depth 1 and k / 8 at both edges of the depth (B^-d, B^-(d + 1)), depth k / 4 .. k / 4 + 3, 7k / 24 and k
//     around and past the tiny path's bound (a weaker bound there would leave the plan's working limbs), |x| << |y| (near pi / 2; the angle below a unit
//     at depth 2k), x < 0 with a small angle (near pi), operands of different lengths;
//   - with a trig basis (13 primes, k 1100): each function in the basis's range;
//   - the one-call API (half the quote: insufficient, z untouched); at 2100 and 4096 limbs sin(asin x) = x,
//     cos(acos x) = x and atan2(y, x) = atan(y / x) (x > 0); the query (the S kernel to 504).
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/trig_basis.hpp"
#include "support/gate.hpp"
#include "support/trig_checks.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace trigref;
using trigchk::fn;
using trigchk::at_bits;
using trigchk::below_pow2;
namespace pl = sbn4::plan;
namespace se = sbn4::series;
gate::rng R(0x1a5c2b7);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
uint64_t cases[3], basis_cases = 0;
const char *nm(fn f) { return f == trigchk::ASIN ? "asin" : f == trigchk::ACOS ? "acos" : "atan2"; }
int ix(fn f) { return f == trigchk::ASIN ? 0 : f == trigchk::ACOS ? 1 : 2; }

int64_t top_of(fn f, const fx &x, const fx &y) {
    return f == trigchk::ASIN ? sbn4::fp::asin_top(x) : f == trigchk::ACOS ? sbn4::fp::acos_top(x) : sbn4::fp::atan2_top(y, x);
}
pl::fp_trig_fn fn_of(fn f) {
    return f == trigchk::ASIN ? pl::fp_trig_fn::asin : f == trigchk::ACOS ? pl::fp_trig_fn::acos : pl::fp_trig_fn::atan2;
}
// asin, acos of a long x (more fraction limbs than value_ok's reference precision): the inverse check at x's own bits
bool long_ok(fn f, const fx &x, const fx &zf, int64_t leps) {
    const int64_t Fp = 64 * (int64_t(sbn4::fp::len(x.ns)) - x.e) + 80;
    const sv Xv = at_bits(x, Fp);
    const big one2 = pow2(2 * Fp), x2 = mulb(Xv.m, Xv.m);
    const big cm = cmpb(one2, x2) > 0 ? isqrt(subb(one2, x2)) : big{};
    return f == trigchk::ASIN ? trigchk::inverse_ok(Xv, sv{cm, false}, 2, zf, leps)
                              : trigchk::inverse_ok(sv{cm, false}, Xv, 2, zf, leps);
}
// the plan at need k with or without a basis: its exact quote, executed there; one byte below insufficient
void planned(fn f, const fx &x, const fx &y, int64_t leps, const pl::fp_trig_basis *b, const char *what, bool lng = false) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x, y) - L2;
    if (k <= sbn4::core::fp::trig_max_limbs) return;
    const auto &tu = pl::default_tuning();
    pl::fp_trig_plan p;
    allocation_watch_start();
    const sbn4::status s = pl::fp_trig_query(k, fn_of(f), {0, 1}, p, tu, b);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok() && !p.s_kernel && p.frame_bytes <= guard_room, "%s %s: query code %d", nm(f), what, int(s.c));
    if (!s.ok()) return;
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    const big kx(x.d, x.d + sbn4::fp::len(x.ns)), ky(y.d, y.d + sbn4::fp::len(y.ns));
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = f == trigchk::ATAN2 ? pl::fp_atan2_execute(p, sbn4::exec{fr}, z.data(), y, x, tu, b)
                                      : pl::fp_trig_execute(p, sbn4::exec{fr}, z.data(), x, tu, b);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(kx.begin(), kx.end(), x.d) && std::equal(ky.begin(), ky.end(), y.d));
    const int64_t nz = sbn4::fp::len(r.ns);
    CHECK_MSG(nz <= k && (nz == 0 ? r.e == 0 && r.ns == 0 : z[size_t(nz - 1)] != 0 && r.e - nz == L2),
              "%s %s: not normalized on grid L2", nm(f), what);
    ++cases[ix(f)];
    if (b) ++basis_cases;
    const fx zf{z.data(), r.e, r.ns};
    const bool ok = lng ? long_ok(f, x, zf, leps) : trigchk::value_ok(f, x, y, zf, leps);
    CHECK_MSG(ok, "%s %s: |error| >= 2^%lld (k %lld, x.e %lld, n %lld, y.e %lld%s)", nm(f), what, (long long)leps, (long long)k,
              (long long)x.e, (long long)sbn4::fp::len(x.ns), (long long)y.e, b ? ", basis" : "");
    pl::fp_trig_plan q;
    const sbn4::status s3 = pl::fp_trig_query(k, fn_of(f), {p.frame_bytes - 1, 1}, q, tu, b);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s %s: one byte below the quote", nm(f), what);
}

struct operand {
    big d;
    fx v;
};
operand make(size_t n, int64_t e, limb top, bool neg) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}
// 1 - delta, delta in [B^-(d + 1), B^-d) on n = d + 4 fraction limbs
operand near_one(int64_t d, bool neg) {
    const int64_t n = d + 4;
    big D(size_t(n - d), 0);
    for (auto &w : D) w = R();
    D.back() = R() | 1;
    big X = subb(shl(big{1}, 64 * n), D);
    operand o;
    o.d = X;
    while (!o.d.empty() && !o.d.back()) o.d.pop_back();
    o.v = {o.d.data(), int64_t(o.d.size()) - n, uint64_t(o.d.size()) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}
int64_t leps_for(fn f, const fx &x, const fx &y, int64_t k) { return 64 * (top_of(f, x, y) - k) + 2 + int64_t(R.below(64)); }

void asin_acos(int64_t k, bool wide, const pl::fp_trig_basis *b) {
    const size_t uk = size_t(k);
    static const limb one_l = 1;
    for (fn f : {trigchk::ASIN, trigchk::ACOS}) {
        const bool ng = R.below(2);
        operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
        planned(f, a.v, a.v, leps_for(f, a.v, a.v, k), b, "[1/2, 1)");
        operand a2 = make(uk + 1, 0, R() | limb(1) << 63, !ng);
        planned(f, a2.v, a2.v, leps_for(f, a2.v, a2.v, k), b, "[1/2, 1) (the other sign)");
        if (!wide) continue;
        operand s = make(uk + 1, 0, R() >> (33 + R.below(30)), ng);
        planned(f, s.v, s.v, leps_for(f, s.v, s.v, k), b, "below 2^-32");
        operand m = make(uk + 1, -1 - int64_t(R.below(2)), R(), !ng);
        planned(f, m.v, m.v, leps_for(f, m.v, m.v, k), b, "below B^-1");
        if (f == trigchk::ASIN) {
            operand t1 = make(uk + 1, -int64_t(uk) / 4 - 2, R(), ng);
            planned(f, t1.v, t1.v, leps_for(f, t1.v, t1.v, k), b, "tiny at the threshold");
            operand t2 = make(2, -int64_t(uk) / 2 - 2, R(), !ng);
            planned(f, t2.v, t2.v, leps_for(f, t2.v, t2.v, k), b, "tiny");
        }
        for (int64_t d : {int64_t(1), k / 3, k, 2 * k + 2}) {   // 1 - delta (d >= k: past the window, c below a unit)
            operand o = near_one(d, (d & 1) != 0);
            planned(f, o.v, o.v, leps_for(f, o.v, o.v, k), b, d >= k ? "1 - delta (long x)" : "1 - delta", d >= k);
        }
        const fx u{&one_l, 1, 1 | (ng ? sbn4::fp::sign_bit : 0)};
        planned(f, u, u, leps_for(f, u, u, k), b, "+-1");
    }
}
void atan2_cases(int64_t k, bool wide, const pl::fp_trig_basis *b) {
    const size_t uk = size_t(k);
    const fn f = trigchk::ATAN2;
    for (int q = 0; q < 8; ++q) {   // every quadrant, |y| above and below |x|
        operand y = make(uk + 1, 0, R() | limb(1) << 63, q & 1), x = make(uk + 2, 0, R() | limb(1) << 63, (q >> 1) & 1);
        if (q & 4) y.d.back() >>= 1 + R.below(8);   // |y| < |x| (about)
        else x.d.back() >>= 1 + R.below(8);
        planned(f, x.v, y.v, leps_for(f, x.v, y.v, k), b, "quadrants");
        if (!wide && q >= 3) break;
    }
    if (!wide) return;
    const fx zero{nullptr, 0, 0};
    operand y = make(uk, 0, R(), R.below(2));
    planned(f, zero, y.v, leps_for(f, zero, y.v, k), b, "x = 0");
    operand xn = make(uk, 1, 1 + R.below(9), true);
    planned(f, xn.v, zero, leps_for(f, xn.v, zero, k), b, "y = 0, x < 0");
    for (int64_t d : {int64_t(1), k / 8}) {   // small angles, x > 0 (the relative grid): at the depth's edges (B^-d, 2 B^-d)
        operand ys = make(uk + 1, -d, ~limb(0), R.below(2)), xs = make(uk / 2 + 1, 0, limb(1) << 63, false);
        planned(f, xs.v, ys.v, leps_for(f, xs.v, ys.v, k), b, "small angle above B^-d");
        operand y2 = make(uk + 1, -d, 1, R.below(2)), x2 = make(uk / 2 + 1, 0, ~limb(0), false);
        planned(f, x2.v, y2.v, leps_for(f, x2.v, y2.v, k), b, "small angle near B^-(d + 1)");
    }
    for (int64_t d : {k / 4, k / 4 + 1, k / 4 + 2, k / 4 + 3, 7 * k / 24, k}) {   // around the tiny path's bound (5 z >= -64 L2 + 8)
        operand ys = make(uk + 1, -d, R(), R.below(2)), xs = make(uk / 2 + 1, 0, R() | limb(1) << 63, false);
        planned(f, xs.v, ys.v, leps_for(f, xs.v, ys.v, k), b, "small or tiny angle");
    }
    for (int64_t d : {int64_t(2), k, 2 * k}) {   // |x| << |y|: near pi / 2 (below a unit at 2k)
        operand ys = make(uk + 1, 0, R() | limb(1) << 63, R.below(2)), xs = make(uk + 1, -d, R(), R.below(2));
        planned(f, xs.v, ys.v, leps_for(f, xs.v, ys.v, k), b, "|x| << |y|");
    }
    operand yt = make(3, -int64_t(uk) / 3, R(), false), xt = make(2 * uk, 1, 1 + R.below(5), true);   // near pi; lengths 3, 2k
    planned(f, xt.v, yt.v, leps_for(f, xt.v, yt.v, k), b, "near pi");
}

// sin(asin x) - x, cos(acos x) - x within 2^(leps + 2) (sin', cos' <= 1, each within 2^leps); atan2(y, x) - atan(y / x)
// within 2^(leps + 2) for x > 0 (the quotient within 2^leps: atan' <= 1)
void identities(int64_t k) {
    operand a = make(size_t(k) + 1, 0, R() | limb(1) << 63, false);
    const int64_t leps = -64 * k + 2, F = 64 * k;
    std::vector<limb> s(size_t(k) + 8), t(size_t(k) + 8), q(size_t(k) + 8), u(size_t(k) + 8);
    fxr rs{}, rt{}, rq{}, ru{};
    CHECK(sbn4::fp::asin(reg.exec(), rs, s.data(), a.v, leps).ok());
    CHECK(sbn4::fp::sin(reg.exec(), rt, t.data(), fx{s.data(), rs.e, rs.ns}, leps).ok());
    CHECK_MSG(below_pow2(ssub(at_bits(fx{t.data(), rt.e, rt.ns}, F), at_bits(a.v, F)).m, F + leps + 2), "sin(asin x) at k %lld",
              (long long)k);
    CHECK(sbn4::fp::acos(reg.exec(), rs, s.data(), a.v, leps).ok());
    CHECK(sbn4::fp::cos(reg.exec(), rt, t.data(), fx{s.data(), rs.e, rs.ns}, leps).ok());
    CHECK_MSG(below_pow2(ssub(at_bits(fx{t.data(), rt.e, rt.ns}, F), at_bits(a.v, F)).m, F + leps + 2), "cos(acos x) at k %lld",
              (long long)k);
    operand y = make(size_t(k) + 1, 0, R() | limb(1) << 63, true), x = make(size_t(k) + 2, 0, R() | limb(1) << 63, false);
    CHECK(sbn4::fp::atan2(reg.exec(), ru, u.data(), y.v, x.v, leps).ok());
    CHECK(sbn4::fp::div(reg.exec(), rq, q.data(), y.v, x.v, leps).ok());
    CHECK(sbn4::fp::atan(reg.exec(), rt, t.data(), fx{q.data(), rq.e, rq.ns}, leps).ok());
    CHECK_MSG(below_pow2(ssub(at_bits(fx{u.data(), ru.e, ru.ns}, F), at_bits(fx{t.data(), rt.e, rt.ns}, F)).m, F + leps + 2),
              "atan2(y, x) - atan(y / x) at k %lld", (long long)k);
    cases[0] += 1, cases[1] += 1, cases[2] += 1;
}

// the one-call API: nothing allocated; half the quote insufficient, z untouched
void fresh(fn f, const fx &x, const fx &y, int64_t leps, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x, y) - L2;
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 4);
    fxr r{};
    allocation_watch_start();
    const sbn4::status s = f == trigchk::ASIN ? sbn4::fp::asin(reg.exec(), r, z.data(), x, leps)
                         : f == trigchk::ACOS ? sbn4::fp::acos(reg.exec(), r, z.data(), x, leps)
                                              : sbn4::fp::atan2(reg.exec(), r, z.data(), y, x, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok() && trigchk::value_ok(f, x, y, fx{z.data(), r.e, r.ns}, leps), "%s %s (fresh)", nm(f), what);
    ++cases[ix(f)];
    pl::fp_trig_plan p;
    if (!pl::fp_trig_query(k, fn_of(f), {0, 1}, p).ok() || !p.frame_bytes) return;
    const uint64_t room = p.frame_bytes / 2;
    std::vector<limb> z2(z.size(), 0x77);
    fxr r2{1234, 5678};
    sbn4::frame fr(guard + guard_room - room, room);
    const sbn4::status s2 = f == trigchk::ATAN2 ? pl::fp_atan2_fresh(sbn4::exec{fr}, r2, z2.data(), y, x, leps)
                                                : pl::fp_trig_fresh(sbn4::exec{fr}, r2, z2.data(), x, leps, fn_of(f));
    CHECK_MSG(s2.c == sbn4::code::insufficient && s2.needed > room && s2.needed <= p.frame_bytes && fr.used() == 0,
              "%s %s at half the quote: code %d", nm(f), what, int(s2.c));
    CHECK(r2.e == 1234 && r2.ns == 5678 && std::all_of(z2.begin(), z2.end(), [](limb v) { return v == 0x77; }));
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
    const bool progress = std::getenv("TRIG_PROGRESS");
    for (int64_t k : {505, 777, 1100}) {
        if (slow && k > 505) continue;   // (ASan, TSan, checked: 505 and the basis at 777)
        asin_acos(k, k != 1100, nullptr);
        atan2_cases(k, k != 1100, nullptr);
        if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
    }
    {   // with a basis of 13 primes at 1100
        se::trig_basis_plan bp;
        CHECK(se::trig_basis_query(13, 1100, {0, 1}, bp).ok());
        std::unique_ptr<limb, decltype(&std::free)> blk(static_cast<limb *>(std::aligned_alloc(64, (bp.bytes + 63) & ~uint64_t(63))),
                                                        &std::free);
        se::trig_basis_build(bp, reg.exec(), blk.get());
        pl::fp_trig_basis b;
        CHECK(pl::fp_trig_basis_open(blk.get(), bp.bytes, b).ok());
        for (int64_t k : {777, 1100}) {
            if (slow && k > 777) continue;
            asin_acos(k, false, &b);
            atan2_cases(k, false, &b);
        }
        if (progress) std::printf("  basis at %.2f s\n", gate::seconds() - t0);
    }
    {
        operand a = make(778, 0, R() | limb(1) << 63, true), y = make(700, 0, R(), false);
        fresh(trigchk::ASIN, a.v, a.v, leps_for(trigchk::ASIN, a.v, a.v, 777), "fresh");
        fresh(trigchk::ACOS, a.v, a.v, leps_for(trigchk::ACOS, a.v, a.v, 777), "fresh");
        fresh(trigchk::ATAN2, a.v, y.v, leps_for(trigchk::ATAN2, a.v, y.v, 777), "fresh");
    }
    if (!slow) {
        for (int64_t k : {2100, 4096}) identities(k);
        if (progress) std::printf("  identities at %.2f s\n", gate::seconds() - t0);
    }
    for (auto f : {pl::fp_trig_fn::asin, pl::fp_trig_fn::acos, pl::fp_trig_fn::atan2})   // the S kernel to 504, the plan above
        for (int64_t k : {int64_t(504), int64_t(505)}) {
            pl::fp_trig_plan p{};
            CHECK(pl::fp_trig_query(k, f, {0, 1}, p).ok() && p.k == k &&
                  bool(p.s_kernel) == (k <= 504 && (f == pl::fp_trig_fn::acos || sbn4::core::fp::trig_s_every(k))));
        }
    std::printf("fp_trig_inverse_gate: asin %llu, acos %llu, atan2 %llu cases (%llu with a basis), %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)cases[1], (unsigned long long)cases[2],
                (unsigned long long)basis_cases, gate::seconds() - t0);
    return gate::finish("fp_trig_inverse_gate");
}
