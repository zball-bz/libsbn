// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sinh, cosh, tanh, asinh, acosh, atanh (plan/fhyp.hpp, api/fp.hpp; docs/proofs/fp-hyp.md): |z - f(x)| < 2^leps decided
// by tests/support/hyp_checks.hpp on the gate's own exp reference; z normalized on grid L2 within its need, no write past
// it, the input unchanged, the same bits twice; nothing allocated. k 1, 3, 8, 30, 100, 300 (the pieces' S kernels and
// routes) and 600, 1100 (their plans):
//   - sinh, cosh, tanh: [1/2, 1), below B^-1, below 2^-40, [1, 40), both signs; large |x| where e^-|x| leaves the grid
//     (sinh's exp / 2, cosh without 1 / Y, tanh's 1 - B^L2) and just short of it;
//   - asinh: [1/2, 1), small, [1, 40), B^3 .. B^5; acosh: 1 + t with t below B^-1 .. B^-k, [2, 1000), B^3, x = 1 (zero),
//     long x; atanh: [1/2, 1), small, 1 - delta with delta below B^-1 .. B^-2k (the all-ones limbs), both signs;
//   - the domains (acosh x < 1, atanh |x| >= 1): subject::domain, z and out untouched;
//   - the plan at 600 and 1100: the exact quote (a frame ending at a PROT_NONE page; one byte below insufficient);
//   - with an exp basis (7 primes, k 4200, built for fp_hyp_basis_k(4200)): the results within 2 2^leps of the ones without.
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include "support/gate.hpp"
#include "support/hyp_checks.hpp"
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
using namespace hypchk;
namespace pl = sbn4::plan;
gate::rng R(0x4b7e19c3);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
uint64_t cases[6];
const char *names[] = {"sinh", "cosh", "tanh", "asinh", "acosh", "atanh"};

int64_t top_of(fn f, const fx &x) {
    switch (f) {
    case SINH: return sbn4::fp::sinh_top(x);
    case COSH: return sbn4::fp::cosh_top(x);
    case TANH: return sbn4::fp::tanh_top(x);
    case ASINH: return sbn4::fp::asinh_top(x);
    case ACOSH: return sbn4::fp::acosh_top(x);
    default: return sbn4::fp::atanh_top(x);
    }
}
sbn4::status call(fn f, fxr &r, limb *z, const fx &x, int64_t leps, const pl::fp_exp_basis *b = nullptr) {
    const auto e = reg.exec();
    if (b) switch (f) {
        case SINH: return sbn4::fp::sinh(e, r, z, x, leps, *b);
        case COSH: return sbn4::fp::cosh(e, r, z, x, leps, *b);
        case TANH: return sbn4::fp::tanh(e, r, z, x, leps, *b);
        case ASINH: return sbn4::fp::asinh(e, r, z, x, leps, *b);
        case ACOSH: return sbn4::fp::acosh(e, r, z, x, leps, *b);
        default: return sbn4::fp::atanh(e, r, z, x, leps, *b);
        }
    switch (f) {
    case SINH: return sbn4::fp::sinh(e, r, z, x, leps);
    case COSH: return sbn4::fp::cosh(e, r, z, x, leps);
    case TANH: return sbn4::fp::tanh(e, r, z, x, leps);
    case ASINH: return sbn4::fp::asinh(e, r, z, x, leps);
    case ACOSH: return sbn4::fp::acosh(e, r, z, x, leps);
    default: return sbn4::fp::atanh(e, r, z, x, leps);
    }
}

// the one call: ok, nothing allocated, normalized within the need, no write past it, deterministic, within 2^leps
void one(fn f, const fx &x, int64_t leps, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2;
    if (k > 4000) return;
    if (std::getenv("HYP_TRACE")) std::printf("  %.3f %s %s k %lld x.e %lld leps %lld\n", gate::seconds(), names[f], what, (long long)k,
                                             (long long)x.e, (long long)leps), std::fflush(stdout);
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 8, 0xa5a5a5a5a5a5a5a5ull), z2(z.size());
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    fxr r{7, 7}, r2{7, 7};
    allocation_watch_start();
    const sbn4::status st = call(f, r, z.data(), x, leps), st2 = call(f, r2, z2.data(), x, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(st.ok() && st2.ok(), "%s %s: status %d (k %lld)", names[f], what, int(st.c), (long long)k);
    if (!st.ok()) return;
    ++cases[f];
    const int64_t nz = sbn4::fp::len(r.ns);
    for (size_t i = size_t(std::max<int64_t>(k, 0)); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK_MSG(nz <= std::max<int64_t>(k, 0) && (nz == 0 ? r.e == 0 && r.ns == 0 : z[size_t(nz - 1)] != 0 && r.e - nz == L2),
              "%s %s: not normalized on grid L2 (k %lld, n %lld, e %lld)", names[f], what, (long long)k, (long long)nz,
              (long long)r.e);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z.data(), z2.data(), size_t(nz) * 8) == 0, "%s %s: not deterministic",
              names[f], what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(value_ok(f, x, fx{z.data(), r.e, r.ns}, leps), "%s %s: |error| >= 2^%lld (k %lld, x.e %lld, n %lld, neg %d)",
              names[f], what, (long long)leps, (long long)k, (long long)x.e, (long long)sbn4::fp::len(x.ns),
              int(bool(x.ns & sbn4::fp::sign_bit)));
}
// the plan at its exact quote (a frame ending at the guard page); one byte below insufficient
void planned(fn f, const fx &x, int64_t leps, const char *what) {
    const int64_t L2 = (leps - 2) >> 6, k = top_of(f, x) - L2;
    if (k <= 0) return;
    const auto fnp = pl::fp_hyp_fn(int(f));
    pl::fp_hyp_plan p;
    allocation_watch_start();
    const sbn4::status s = pl::fp_hyp_query(k, fnp, {0, 1}, p);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok() && p.frame_bytes <= guard_room, "%s %s: query code %d", names[f], what, int(s.c));
    if (!s.ok()) return;
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = pl::fp_hyp_execute(p, sbn4::exec{fr}, z.data(), x);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    ++cases[f];
    CHECK_MSG(value_ok(f, x, fx{z.data(), r.e, r.ns}, leps), "%s %s (planned): |error| >= 2^%lld (k %lld)", names[f], what,
              (long long)leps, (long long)k);
    pl::fp_hyp_plan q;
    const sbn4::status s3 = pl::fp_hyp_query(k, fnp, {p.frame_bytes - 1, 1}, q);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s %s: one byte below the quote", names[f], what);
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
// 1 + t (sub 0) or 1 - t (sub 1), t in [B^-(d + 1), B^-d) on n = d + 3 fraction limbs
operand near_one(int64_t d, bool sub) {
    const int64_t n = d + 3;
    big T(size_t(n - d), 0);
    for (auto &w : T) w = R();
    T.back() = R() | 1;
    big X = sub ? subb(shl(big{1}, 64 * n), T) : addb(shl(big{1}, 64 * n), T);
    operand o;
    o.d = X;
    while (!o.d.empty() && !o.d.back()) o.d.pop_back();
    o.v = {o.d.data(), int64_t(o.d.size()) - n, uint64_t(o.d.size())};
    return o;
}
int64_t leps_for(fn f, const fx &x, int64_t k) { return 64 * (top_of(f, x) - k) + 2 + int64_t(R.below(64)); }

void cases_k(int64_t k, bool wide) {
    const size_t uk = size_t(k);
    for (fn f : {SINH, COSH, TANH, ASINH, ATANH}) {
        const bool ng = R.below(2);
        operand a = make(uk + 1, 0, R() | limb(1) << 63, ng);
        one(f, a.v, leps_for(f, a.v, k), "[1/2, 1)");
        if (!wide) continue;
        operand m = make(uk + 1, -1 - int64_t(R.below(2)), R(), !ng);
        one(f, m.v, leps_for(f, m.v, k), "below B^-1");
        operand s = make(uk + 1, 0, R() >> (40 + R.below(20)), ng);
        one(f, s.v, leps_for(f, s.v, k), "below 2^-40");
        if (f != ATANH) {
            operand b = make(uk + 2, 1, 1 + R.below(40), !ng);
            one(f, b.v, leps_for(f, b.v, k), "[1, 40)");
        }
    }
    {   // acosh: 1 + t, [2, 1000)
        operand b = make(uk + 2, 1, 2 + R.below(998), false);
        one(ACOSH, b.v, leps_for(ACOSH, b.v, k), "[2, 1000)");
        if (wide) {
            for (int64_t d : {int64_t(0), int64_t(1), k / 2 + 1, k}) {
                operand o = near_one(d, false);
                one(ACOSH, o.v, leps_for(ACOSH, o.v, k), "1 + t");
            }
            operand h = make(uk / 2 + 1, 3, R(), false);
            one(ACOSH, h.v, leps_for(ACOSH, h.v, k), "B^3");
            operand l = make(3 * uk + 4, 1, 1, false);   // (long: 1 + t with 3k limbs of t)
            one(ACOSH, l.v, leps_for(ACOSH, l.v, k), "long 1 + t");
            static const limb one_l = 1;
            const fx u{&one_l, 1, 1};
            one(ACOSH, u, 64 * (1 - k) + 2, "1");   // (acosh_top(1) is -2^60: the grid of k limbs from the units)
        }
    }
    if (wide) {
        for (int64_t d : {int64_t(0), int64_t(1), k / 2 + 1, k, 2 * k}) {   // atanh near 1 (j all-ones limbs)
            operand o = near_one(d, true);
            if (R.below(2)) o.v.ns |= sbn4::fp::sign_bit;
            one(ATANH, o.v, leps_for(ATANH, o.v, k), "1 - delta");
        }
        for (int64_t e : {int64_t(3), int64_t(5)}) {
            operand h = make(uk / 2 + 1, e, R(), R.below(2));
            one(ASINH, h.v, leps_for(ASINH, h.v, k), "B^3 .. B^5");
        }
        // large |x|: e^-|x| below the grid L2 - 3 from s ~ 32 ln 2 (k + 3) (sinh's L2 ~ s / (64 ln 2) - k), and short of it
        for (int c : {-2, 3}) {
            const limb sx = limb(22.1807 * double(k + 3 + c));
            for (fn f : {SINH, COSH, TANH}) {
                operand b = make(uk + 2, 1, sx, R.below(2));
                one(f, b.v, leps_for(f, b.v, k), c > 0 ? "e^-x below the grid" : "e^-x near the grid");
            }
        }
    }
}

void domains() {
    static const limb half_l = limb(1) << 63, one_l = 1, three = 3;
    const fx h{&half_l, 0, 1}, u{&one_l, 1, 1}, um{&one_l, 1, 1 | sbn4::fp::sign_bit}, t{&three, 1, 1};
    limb z[4] = {9, 9, 9, 9};
    fxr r{7, 7};
    CHECK(sbn4::fp::acosh(reg.exec(), r, z, h, -64).about == sbn4::subject::domain && r.e == 7 && z[0] == 9);
    CHECK(sbn4::fp::acosh(reg.exec(), r, z, um, -64).about == sbn4::subject::domain && r.e == 7);
    CHECK(sbn4::fp::atanh(reg.exec(), r, z, u, -64).about == sbn4::subject::domain && r.e == 7);
    CHECK(sbn4::fp::atanh(reg.exec(), r, z, t, -64).about == sbn4::subject::domain && r.e == 7);
}

// with an exp basis of exactly plan::fp_hyp_basis_k(k) limbs (fhyp.cpp basis_serves: it serves every exp / log piece): the same
// function within 2 2^leps of the call without (both within 2^leps)
void with_basis() {
    sbn4::series::exp_basis_plan bp;
    const int64_t KB = pl::fp_hyp_basis_k(4200);
    CHECK(sbn4::series::exp_basis_query(7, KB, {0, 1}, bp).ok());
    std::unique_ptr<limb, decltype(&std::free)> blk(static_cast<limb *>(std::aligned_alloc(64, (bp.bytes + 63) & ~uint64_t(63))),
                                                    &std::free);
    sbn4::series::exp_basis_build(bp, reg.exec(), blk.get());
    pl::fp_exp_basis b;
    CHECK(pl::fp_exp_basis_open(blk.get(), bp.bytes, b).ok());
    const int64_t k = 4200;
    for (fn f : {SINH, COSH, TANH, ASINH, ACOSH, ATANH}) {
        operand a = f == ACOSH ? make(size_t(k) + 2, 1, 1 + R.below(30), false) : make(size_t(k) + 1, 0, R() | limb(1) << 63, R.below(2));
        const int64_t leps = 64 * (top_of(f, a.v) - k) + 2;
        std::vector<limb> z1(size_t(k) + 8), z2(size_t(k) + 8);
        fxr r1{}, r2{};
        CHECK(call(f, r1, z1.data(), a.v, leps).ok() && call(f, r2, z2.data(), a.v, leps, &b).ok());
        const sv A = at_bits(fx{z1.data(), r1.e, r1.ns}, 64 * k), Bv = at_bits(fx{z2.data(), r2.e, r2.ns}, 64 * k);
        const sv D = sadd(A, sneg(Bv));
        CHECK_MSG(below(D.m, leps + 64 * k + 1), "%s with an exp basis: the two calls differ by 2^%lld", names[f],
                  (long long)(bitlen(D.m) - 64 * k));
        ++cases[f];
    }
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
    const bool progress = std::getenv("HYP_PROGRESS");
    for (int64_t k : {1, 3, 8, 30, 100, 300, 600, 1100}) {
        if (slow && k > 300) continue;
        cases_k(k, k <= 100 || k == 600);
        if (progress) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
    }
    for (int64_t k : {600, 1100}) {
        if (slow && k > 600) continue;
        for (fn f : {SINH, COSH, TANH, ASINH, ACOSH, ATANH}) {
            operand a = f == ACOSH ? make(size_t(k) + 2, 1, 1 + R.below(30), false) : make(size_t(k) + 1, 0, R() | limb(1) << 63, R.below(2));
            planned(f, a.v, leps_for(f, a.v, k), "planned");
        }
    }
    domains();
    if (!slow) with_basis();
    if (progress) std::printf("  basis at %.2f s\n", gate::seconds() - t0);
    std::printf("fp_hyp_gate: sinh %llu, cosh %llu, tanh %llu, asinh %llu, acosh %llu, atanh %llu cases, %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)cases[1], (unsigned long long)cases[2],
                (unsigned long long)cases[3], (unsigned long long)cases[4], (unsigned long long)cases[5], gate::seconds() - t0);
    return gate::finish("fp_hyp_gate");
}
