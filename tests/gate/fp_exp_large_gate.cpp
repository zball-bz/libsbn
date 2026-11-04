// SPDX-License-Identifier: LGPL-3.0-or-later
// fp exp / expm1 above the S tier (plan/fexp.hpp, api/fp.hpp; docs/proofs/fp-exp.md sections 10-15): against the reference of
// tests/support/exp_ref.hpp (its halvings h = bx + sqrt(need bits): about sqrt(need) terms), |z - f(x)| < 2^leps
// decided on integers with the reference's error counted; z normalized on grid L2, at most need limbs, expm1's sign
// that of x. k across the S kernel's end (512) to the multi-prime method's (4101; expm1 to 3074; one more unsupported): x in [1/2, 1) of both
// signs, short x to 40, x to 2^10 (exp's result exponent far from 0), near multiples of log 2, long x (3 k
// limbs); expm1's tiny path (|x| < 2^-z, 4 z >= -64 L2 + 8) and the moderately small x above it (exp's limbs up to
// 4 k / 3). Each plan executed in a frame of exactly its quote ending at a PROT_NONE page; a limit of the quote gives the
// same plan, one byte below insufficient needing exactly the quote; the square root and division at the plan's shape
// where the run's own shape needs more than the quote's room (expm1 on x in [1, 2) at the first k found); the one-call
// API: nothing allocated, a frame of half the quote insufficient with z untouched.
#include "api/fp.hpp"
#include "plan/fexp.hpp"
#include "plan/slot.hpp"
#include "region/region.hpp"
#include "support/exp_ref.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using namespace expref;
gate::rng R(0x510e527f);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 30;
uint64_t cases[2];
double worst[2];

// |z - f(x)| < 2^leps (f = exp or expm1), z normalized on L2 within need limbs
void check(bool m1, const limb *z, const fxr &r, const fx &x, int64_t leps, const char *what) {
    const int64_t need = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps), L2 = (leps - 2) >> 6;
    const int64_t nz = sbn4::fp::len(r.ns);
    ++cases[m1];
    CHECK_MSG(nz >= 0 && nz <= need, "%s %s: n %lld need %lld", m1 ? "expm1" : "exp", what, (long long)nz, (long long)need);
    if (nz < 0 || nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2 && (m1 || !(r.ns & sbn4::fp::sign_bit)),
              "%s %s: not normalized on grid L2", m1 ? "expm1" : "exp", what);
    if (m1 && nz) CHECK(bool(r.ns & sbn4::fp::sign_bit) == bool(x.ns & sbn4::fp::sign_bit));
    const int64_t nb = -leps + 24;
    const refv ref = ref_exp(x, nb, std::max<int64_t>(10, int64_t(std::sqrt(double(nb)))));
    big E = ref.E;
    bool vneg = false;
    if (m1) {
        const big one = pow2(ref.F);
        if (cmpb(E, one) >= 0) E = subb(E, one);
        else E = subb(one, E), vneg = true;
    }
    big Z(z, z + nz);
    trim(Z);
    Z = shl(Z, 64 * L2 + ref.F);
    const bool zneg = r.ns & sbn4::fp::sign_bit;
    big diff;
    if (Z.empty() || E.empty() || zneg == vneg) diff = cmpb(Z, E) >= 0 ? subb(Z, E) : subb(E, Z);
    else diff = addb(Z, E);
    const big bound = pow2(leps + ref.F);
    CHECK_MSG(cmpb(addb(diff, ref.err), bound) < 0, "%s %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, neg %d)",
              m1 ? "expm1" : "exp", what, (long long)leps, (long long)need, (long long)sbn4::fp::len(x.ns),
              (long long)x.e, int(bool(x.ns & sbn4::fp::sign_bit)));
    if (!diff.empty()) worst[m1] = std::max(worst[m1], std::exp2(double(bitlen(diff) - bitlen(bound))));
}

// x's leps for need k (exp's top or expm1's, the grid's offset random in a limb)
int64_t leps_of(bool m1, const fx &x, int64_t k) {
    return 64 * ((m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x)) - k) + 2 + int64_t(R.below(64));
}

// The plan at need k: its exact quote, executed there; the same plan at that limit; one byte below insufficient
void planned(bool m1, const fx &x, int64_t leps, const char *what) {
    const int64_t k = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps);
    if (k <= sbn4::core::fp::exp_max_limbs) return;
    sbn4::plan::fp_exp_plan p;
    const sbn4::status s = sbn4::plan::fp_exp_query(k, m1, {0, 1}, p);
    if (!s.ok()) {
        CHECK_MSG(s.c == sbn4::code::unsupported, "%s %s: query code %d", m1 ? "expm1" : "exp", what, int(s.c));
        return;
    }
    CHECK(p.frame_bytes <= guard_room);
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = sbn4::plan::fp_exp_execute(p, sbn4::exec{f}, z.data(), x);
    CHECK(f.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    check(m1, z.data(), r, x, leps, what);
    sbn4::plan::fp_exp_plan q;
    CHECK(sbn4::plan::fp_exp_query(k, m1, {p.frame_bytes, 1}, q).ok() && q.frame_bytes == p.frame_bytes);
    const sbn4::status s3 = sbn4::plan::fp_exp_query(k, m1, {p.frame_bytes - 1, 1}, q);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s: one byte below the quote: code %d",
              what, int(s3.c));
}

// The one-call API: ok in a region's exec, nothing allocated; half the quote: insufficient, z untouched
void fresh(bool m1, const fx &x, int64_t leps, const char *what) {
    const int64_t k = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps);
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 4);
    fxr r{};
    allocation_watch_start();
    const sbn4::status s = m1 ? sbn4::fp::expm1(reg.exec(), r, z.data(), x, leps) : sbn4::fp::exp(reg.exec(), r, z.data(), x, leps);
    CHECK(allocation_watch_stop() == 0);
    CHECK(s.ok());
    if (s.ok()) check(m1, z.data(), r, x, leps, what);
    sbn4::plan::fp_exp_plan p;
    if (k <= sbn4::core::fp::exp_max_limbs || !sbn4::plan::fp_exp_query(k, m1, {0, 1}, p).ok() || !p.frame_bytes) return;
    const uint64_t room = p.frame_bytes / 2;
    std::vector<limb> z2(z.size(), 0x77);
    fxr r2{1234, 5678};
    sbn4::frame f(guard + guard_room - room, room);
    const sbn4::status s2 = sbn4::plan::fp_exp_fresh(sbn4::exec{f}, r2, z2.data(), x, leps, m1);
    CHECK_MSG(s2.c == sbn4::code::insufficient && s2.needed > room && s2.needed <= p.frame_bytes && f.used() == 0,
              "%s at half the quote: code %d needed %llu (quote %llu)", what, int(s2.c), (unsigned long long)s2.needed,
              (unsigned long long)p.frame_bytes);
    CHECK(r2.e == 1234 && r2.ns == 5678 && std::all_of(z2.begin(), z2.end(), [](limb v) { return v == 0x77; }));
}

struct operand {
    big d;
    fx v;
};
operand make(size_t n, int64_t e, limb top, bool negative) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (negative ? sbn4::fp::sign_bit : 0)};
    return o;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 33;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan;
    for (int64_t k : {513, 514, 520, 600, 768, 1021, 1536, 2049, 3074, 4096}) {
        if (slow && k > 1536) continue;
        const unsigned reps = k <= 1024 ? (slow ? 2 : 4) : k <= 2100 ? 2 : 1;
        for (int m1 = 0; m1 < 2; ++m1) {
            if (m1 && k > 3074) continue;
            for (unsigned i = 0; i < reps; ++i) {
                const size_t uk = size_t(k);
                // [1/2, 1), both signs
                operand a = make(uk, 0, R() | limb(1) << 63, i & 1);
                planned(m1, a.v, leps_of(m1, a.v, k), "[1/2, 1)");
                // short x, e 1: 1 .. 40; long x (3 k limbs) in [0, 1)
                operand b = make(1 + R.below(2), 1, 1 + R.below(40), !(i & 1));
                planned(m1, b.v, leps_of(m1, b.v, k), "short");
                operand c = make(3 * uk, 0, R() >> R.below(64), i & 1);
                planned(m1, c.v, leps_of(m1, c.v, k), "long");
                // to 2^10: exp's exponent far from 0 (the reference's F grows with exp(x)'s bits)
                operand d = make(uk / 2 + 1, 1, 1 + R.below(uint64_t(1) << 10), i & 1);
                planned(m1, d.v, leps_of(m1, d.v, k), "range");
                if (!m1) {   // near q log 2: x = q floor(log 2 B^2) B^-2 + delta
                    const limb q = 1 + R.below(60 * 64);
                    const unsigned __int128 lo = (unsigned __int128)0xc9e3b39803f2f6afull * q,
                                            hi = (unsigned __int128)0xb17217f7d1cf79abull * q + (lo >> 64);
                    big nd = {limb(lo) + (i & 1), limb(hi), limb(hi >> 64)};
                    trim(nd);
                    const fx x{nd.data(), int64_t(nd.size()) - 2, uint64_t(nd.size()) | ((i & 1) ? sbn4::fp::sign_bit : 0)};
                    planned(false, x, leps_of(false, x, k), "near q log 2");
                } else {   // tiny (the tiny path) and moderately small (exp's limbs above k)
                    operand t = make(uk / 3 + 2, -int64_t(uk) / 3 - 2, R(), i & 1);
                    planned(true, t.v, leps_of(true, t.v, k), "tiny");
                    operand u = make(uk / 2, -int64_t(uk) / 6 - 1, R(), !(i & 1));
                    planned(true, u.v, leps_of(true, u.v, k), "small");
                }
            }
        }
    }
    // The fp routes' run at the plan's shape (plan/fexp.cpp, docs/proofs/fp-exp.md 15): expm1's plan at k quotes exp at
    // 4 k / 3 + 3 limbs (the gate's copy of geo_of: Wd = that + 2, cap = Wd + 3; the routes' room in a frame of the quote
    // = the most of the quoted shapes' and the slot's needs), its run at W = k + 1 + j for 0 < x < 2^63 B^-j (not tiny):
    // the square root at W + 2 limbs, the quotient at W + 3 over cap (x < 0 as well). Where that shape needs more than the room (the
    // needs are not monotone: k 745, W 923 first), the route runs at the plan's shape.
    {
        bool found = false;
        const sbn4::plan::mul_rule rule{&sbn4::plan::default_tuning(), 1, false};
        for (int64_t k = 513; k <= 3073 && !found; ++k) {
            const int64_t kp = 4 * k / 3 + 3, Wp = kp + 2, cap = Wp + 3;
            uint64_t room = sbn4::plan::slot_bytes(sbn4::plan::slot_of(size_t(cap), size_t(cap), rule));
            sbn4::plan::fp_plan a{}, d{};
            for (int64_t kk : {Wp, Wp + 1}) {
                CHECK(sbn4::plan::fp_sqrt_query(kk, kk, {0, 1}, a).ok() && sbn4::plan::fp_div_query(kk + 1, cap, {0, 1}, d).ok());
                room = std::max({room, a.frame_bytes, d.frame_bytes});
            }
            for (int64_t W = k + 1; W <= kp + 1 && !found; ++W) {
                CHECK(sbn4::plan::fp_sqrt_query(W + 2, W + 2, {0, 1}, a).ok() &&
                      sbn4::plan::fp_div_query(W + 3, cap, {0, 1}, d).ok());
                if (a.frame_bytes <= room && d.frame_bytes <= room) continue;
                found = true;
                std::printf("fp_exp_large_gate: expm1 k %lld at W %lld: its %s needs %llu B, the routes' room %llu B: at the plan's "
                            "shape\n", (long long)k, (long long)W, d.frame_bytes > room ? "division" : "square root",
                            (unsigned long long)std::max(a.frame_bytes, d.frame_bytes), (unsigned long long)room);
                for (int i = 0; i < (slow ? 1 : 2); ++i) {
                    operand o = make(size_t(k), -(W - k - 1), R() >> 1 | 1, i & 1);   // (x < 0: W = k + 1 + j too)
                    const int64_t leps = leps_of(true, o.v, k);
                    CHECK(!sbn4::fp::expm1_tiny(o.v, leps) && sbn4::fp::expm1_need(o.v, leps) == k);
                    planned(true, o.v, leps, "the plan's shape");
                }
            }
        }
        CHECK(found);
    }
    {
        for (int64_t k : {513, 1021, 3074}) {
            if (slow && k > 1536) continue;
            for (int m1 = 0; m1 < 2; ++m1) {
                operand a = make(size_t(k), 0, R() | limb(1) << 63, false);
                fresh(m1, a.v, leps_of(m1, a.v, k), "fresh");
            }
        }
    }
    for (int m1 = 0; m1 < 2; ++m1) {   // the methods' end: one limb more unsupported (subject::size_limit, limit = the end)
        const int64_t km = sbn4::plan::fp_exp_kmax(m1);
        CHECK(km == (m1 ? 3074 : 4101));
        sbn4::plan::fp_exp_plan p;
        CHECK(sbn4::plan::fp_exp_query(km, m1, {0, 1}, p).ok());
        const sbn4::status s = sbn4::plan::fp_exp_query(km + 1, m1, {0, 1}, p);
        CHECK(s.c == sbn4::code::unsupported && s.about == sbn4::subject::size_limit && s.limit == uint64_t(km));
    }
    std::printf("fp_exp_large_gate: exp %llu cases (worst |error| / 2^leps %.3f), expm1 %llu (worst %.3f), %.2f s\n",
                (unsigned long long)cases[0], worst[0], (unsigned long long)cases[1], worst[1], gate::seconds() - t0);
    return gate::finish("fp_exp_large_gate");
}
