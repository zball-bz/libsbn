// SPDX-License-Identifier: LGPL-3.0-or-later
// The planned exp's checks for the gates (tests/gate/fp_exp_large_gate.cpp, fp_exp_huge_gate.cpp): the result against
// exp_ref.hpp's reference (|z - f(x)| + the reference's error < 2^leps on integers, z normalized on L2 within need
// limbs, expm1's sign), each plan in a frame of exactly its quote ending at a PROT_NONE page (the same plan at that
// limit, one byte below insufficient needing exactly the quote), the one-call API (nothing allocated; half the quote
// insufficient, z untouched). setup() makes the region and the guarded frame.
#pragma once
#include "api/fp.hpp"
#include "plan/fexp.hpp"
#include "region/region.hpp"
#include "support/exp_ref.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace expchk {


using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using namespace expref;
inline gate::rng R(0x510e527f);
inline sbn4::region reg;
inline uint8_t *guard = nullptr;
inline constexpr size_t guard_room = size_t(1) << 30;
inline uint64_t cases[2];
inline double worst[2];

// |z - f(x)| < 2^leps (f = exp or expm1), z normalized on L2 within need limbs
inline void check(bool m1, const limb *z, const fxr &r, const fx &x, int64_t leps, const char *what) {
    const int64_t need = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps), L2 = (leps - 2) >> 6;
    const int64_t nz = sbn4::fp::len(r.ns);
    ++cases[m1];
    CHECK_MSG(nz >= 0 && nz <= need, "%s %s: n %lld need %lld", m1 ? "expm1" : "exp", what, (long long)nz, (long long)need);
    if (nz < 0 || nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2 && (m1 || !(r.ns & sbn4::fp::sign_bit)),
              "%s %s: not normalized on grid L2", m1 ? "expm1" : "exp", what);
    if (m1 && nz) CHECK(bool(r.ns & sbn4::fp::sign_bit) == bool(x.ns & sbn4::fp::sign_bit));
    // the reference (exp_ref.hpp exp_terms: ref_exp; x = q log 2 + t past 2^14; 1 + x within x^2 for tiny x)
    std::vector<dyadic> terms, errs;
    exp_terms(m1, x, leps, terms, errs);
    double ratio = 0;
    CHECK_MSG(sum_within(z, nz, r.ns & sbn4::fp::sign_bit, 64 * L2, terms, errs, leps, &ratio),
              "%s %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, neg %d)", m1 ? "expm1" : "exp", what, (long long)leps,
              (long long)need, (long long)sbn4::fp::len(x.ns), (long long)x.e, int(bool(x.ns & sbn4::fp::sign_bit)));
    worst[m1] = std::max(worst[m1], ratio);
}

// x's leps for need k (exp's top or expm1's, the grid's offset random in a limb)
inline int64_t leps_of(bool m1, const fx &x, int64_t k) {
    return 64 * ((m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x)) - k) + 2 + int64_t(R.below(64));
}

// The plan at need k: its exact quote, executed there; the same plan at that limit; one byte below insufficient (with a
// basis: the plan's and the run's). Every k whose plan is not the S kernel for every argument: above exp_max_limbs, and
// expm1's above core::fp::expm1_s_every (384 .. 512: the planned path quoted, the S kernel where the argument's test holds)
inline void planned(bool m1, const fx &x, int64_t leps, const char *what, const sbn4::plan::fp_exp_basis *b = nullptr) {
    const int64_t k = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps);
    if (m1 ? sbn4::core::fp::expm1_s_every(k) : k <= sbn4::core::fp::exp_max_limbs) return;
    sbn4::plan::fp_exp_plan p;
    const auto &tu = sbn4::plan::default_tuning();
    const sbn4::status s = sbn4::plan::fp_exp_query(k, m1, {0, 1}, p, tu, b);
    if (!s.ok()) {
        CHECK_MSG(s.c == sbn4::code::unsupported, "%s %s: query code %d", m1 ? "expm1" : "exp", what, int(s.c));
        return;
    }
    CHECK(p.frame_bytes <= guard_room);
    std::vector<limb> z(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    sbn4::frame f(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r = sbn4::plan::fp_exp_execute(p, sbn4::exec{f}, z.data(), x, tu, b);
    CHECK(f.used() == 0);
    for (size_t i = size_t(k); i < z.size(); ++i) CHECK(z[i] == 0xa5a5a5a5a5a5a5a5ull);
    check(m1, z.data(), r, x, leps, what);
    sbn4::plan::fp_exp_plan q;
    CHECK(sbn4::plan::fp_exp_query(k, m1, {p.frame_bytes, 1}, q, tu, b).ok() && q.frame_bytes == p.frame_bytes);
    // one byte below the quote: the ladder's next step (a burst plan: lean, a smaller quote; it runs in exactly its
    // quote and gives the same value) or insufficient with the last step's quote
    sbn4::status s3 = sbn4::plan::fp_exp_query(k, m1, {p.frame_bytes - 1, 1}, q, tu, b);
    if (s3.ok()) {
        CHECK_MSG(sbn4::plan::fp_exp_method(q.method) == sbn4::plan::fp_exp_method::lean && q.frame_bytes < p.frame_bytes,
                  "%s: one byte below the quote: not the lean step", what);
        CHECK(q.frame_bytes <= guard_room);
        static unsigned lean_runs = 0;   // (the lean run itself on the first few: the gate's time)
        if (lean_runs++ >= 6) {
            const uint64_t lean = q.frame_bytes;
            s3 = sbn4::plan::fp_exp_query(k, m1, {lean - 1, 1}, q, tu, b);
            CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == lean, "%s: one byte below the lean quote: code %d",
                      what, int(s3.c));
            return;
        }
        std::vector<limb> z2(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
        sbn4::frame f2(guard + guard_room - q.frame_bytes, q.frame_bytes);
        const fxr r2 = sbn4::plan::fp_exp_execute(q, sbn4::exec{f2}, z2.data(), x, tu, b);
        CHECK(f2.used() == 0);
        for (size_t i = size_t(k); i < z2.size(); ++i) CHECK(z2[i] == 0xa5a5a5a5a5a5a5a5ull);
        check(m1, z2.data(), r2, x, leps, what);
        const uint64_t lean = q.frame_bytes;
        s3 = sbn4::plan::fp_exp_query(k, m1, {lean - 1, 1}, q, tu, b);
        CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == lean, "%s: one byte below the lean quote: code %d", what,
                  int(s3.c));
        return;
    }
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s: one byte below the quote: code %d",
              what, int(s3.c));
}

// The one-call API: ok in a region's exec, nothing allocated; half the quote: insufficient, z untouched (an argument
// outside the S kernel's tier: the call plans)
inline void fresh(bool m1, const fx &x, int64_t leps, const char *what, const sbn4::plan::fp_exp_basis *b = nullptr) {
    const int64_t k = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps);
    std::vector<limb> z(size_t(std::max<int64_t>(k, 1)) + 4);
    fxr r{};
    allocation_watch_start();
    const sbn4::status s = b ? (m1 ? sbn4::fp::expm1(reg.exec(), r, z.data(), x, leps, *b)
                                   : sbn4::fp::exp(reg.exec(), r, z.data(), x, leps, *b))
                             : (m1 ? sbn4::fp::expm1(reg.exec(), r, z.data(), x, leps)
                                   : sbn4::fp::exp(reg.exec(), r, z.data(), x, leps));
    CHECK(allocation_watch_stop() == 0);
    CHECK(s.ok());
    if (s.ok()) check(m1, z.data(), r, x, leps, what);
    sbn4::plan::fp_exp_plan p;
    const auto &tu = sbn4::plan::default_tuning();
    const bool s_tier = m1 ? sbn4::core::fp::expm1_s_tier(x, leps) : k <= sbn4::core::fp::exp_max_limbs;
    if (s_tier || !sbn4::plan::fp_exp_query(k, m1, {0, 1}, p, tu, b).ok() || !p.frame_bytes) return;
    const uint64_t room = p.frame_bytes / 2;
    std::vector<limb> z2(z.size(), 0x77);
    fxr r2{1234, 5678};
    sbn4::frame f(guard + guard_room - room, room);
    const sbn4::status s2 = sbn4::plan::fp_exp_fresh(sbn4::exec{f}, r2, z2.data(), x, leps, m1, tu, b);
    CHECK_MSG(s2.c == sbn4::code::insufficient && s2.needed > room && s2.needed <= p.frame_bytes && f.used() == 0,
              "%s at half the quote: code %d needed %llu (quote %llu)", what, int(s2.c), (unsigned long long)s2.needed,
              (unsigned long long)p.frame_bytes);
    CHECK(r2.e == 1234 && r2.ns == 5678 && std::all_of(z2.begin(), z2.end(), [](limb v) { return v == 0x77; }));
    // the quote of a short frame runs it (contract 02, 2026-11-06: the products' needs were left out): from half the
    // quote and from none, a frame of exactly the needed bytes
    for (const uint64_t short_room : {room, uint64_t(0)}) {
        sbn4::frame f0(guard + guard_room - short_room, short_room);
        const sbn4::status s0 = sbn4::plan::fp_exp_fresh(sbn4::exec{f0}, r2, z2.data(), x, leps, m1, tu, b);
        CHECK(s0.c == sbn4::code::insufficient && s0.needed <= guard_room);
        if (s0.c != sbn4::code::insufficient || s0.needed > guard_room) continue;
        sbn4::frame f1(guard + guard_room - s0.needed, s0.needed);
        const sbn4::status s1 = sbn4::plan::fp_exp_fresh(sbn4::exec{f1}, r2, z2.data(), x, leps, m1, tu, b);
        CHECK_MSG(s1.ok(), "%s at the quote %llu of %llu bytes: code %d needed %llu", what,
                  (unsigned long long)s0.needed, (unsigned long long)short_room, int(s1.c), (unsigned long long)s1.needed);
        if (s1.ok() && !(r2.e == r.e && r2.ns == r.ns && std::equal(z.begin(), z.begin() + int64_t(sbn4::fp::len(r.ns)), z2.begin())))
            check(m1, z2.data(), r2, x, leps, what);
    }
}

// The quote of a short room plans (contract 02; 2026-11-06: the parts' quotes were left out of it, a frame of the
// quote failed again with the same quote): query(k, room, frame_bytes) at a room of one byte quotes q, at q it plans
// within q. Every k from lo to dense, then k += k / 64 to hi (queries are pure: microseconds each).
template <class Q> inline void short_quotes(const char *what, int64_t lo, int64_t dense, int64_t hi, Q &&query) {
    for (int64_t k = lo; k <= hi; k += k < dense ? 1 : k / 64) {
        uint64_t fb = 0;
        const sbn4::status s0 = query(k, uint64_t(1), fb);
        CHECK_MSG(s0.c == sbn4::code::insufficient && s0.needed > 1, "%s k %lld at one byte: code %d needed %llu", what,
                  (long long)k, int(s0.c), (unsigned long long)s0.needed);
        if (s0.c != sbn4::code::insufficient) continue;
        const sbn4::status s1 = query(k, s0.needed, fb);
        CHECK_MSG(s1.ok() && fb <= s0.needed, "%s k %lld at its short quote %llu: code %d needed %llu, plan %llu", what,
                  (long long)k, (unsigned long long)s0.needed, int(s1.c), (unsigned long long)s1.needed,
                  (unsigned long long)fb);
    }
}

struct operand {
    big d;
    fx v;
};
inline operand make(size_t n, int64_t e, limb top, bool negative) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (negative ? sbn4::fp::sign_bit : 0)};
    return o;
}

inline void setup() {
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 34;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
}

}  // namespace expchk
