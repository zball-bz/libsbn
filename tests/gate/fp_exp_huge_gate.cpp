// SPDX-License-Identifier: LGPL-3.0-or-later
// fp exp / expm1 above the prime logs (the burst method, plan/fexp.cpp; docs/proofs/fp-exp.md sections 18-20): against
// the reference of tests/support/exp_ref.hpp with the checks of tests/support/exp_checks.hpp (exact quotes at
// PROT_NONE frames, the one-call API). exp at k 4102 .. 8192 (16384: x in [1/2, 1) only): x in [1/2, 1) of both signs (n = 0), integer parts
// 1 .. 3 and 4 .. 40 (to 15 folded into the top chunk, above e by one division and its powers) of both signs, exact integers (f = 0), f just
// below 1, f with zero top limbs (the chunks from a depth), x to 2^10, long x (3 k limbs); expm1 at 3075 .. 6144: x in
// [1/2, 1) and x >= 1 (exp within the prime logs on the grid: dioph), small x with exp's limbs above them (burst), tiny
// x. The method's boundaries (dioph to 4101, burst above) and its end (2^22; expm1 3145726): the query there, one more
// unsupported.
#include "support/exp_checks.hpp"
#include <algorithm>
#include <cstdlib>

using namespace expchk;
using sbn4::core::limb;

namespace {
// x = m + f: m the integer limb, f's limbs f[0 .. nf) (top last)
operand with_fraction(const big &f, limb m, bool negative) {
    operand o;
    o.d = f;
    o.d.push_back(m);
    o.v = {o.d.data(), 1, uint64_t(o.d.size()) | (negative ? sbn4::fp::sign_bit : 0)};
    return o;
}
uint8_t method_of(bool m1, int64_t k) {
    sbn4::plan::fp_exp_plan p;
    CHECK(sbn4::plan::fp_exp_query(k, m1, {0, 1}, p).ok());
    return p.method;
}
}  // namespace

int main() {
    const double t0 = gate::seconds();
    setup();
    const bool slow = gate::asan || gate::tsan;
    const uint8_t burst = uint8_t(sbn4::plan::fp_exp_method::burst), dioph = uint8_t(sbn4::plan::fp_exp_method::dioph);
    for (int64_t k : {4102, 4500, 6144, 8192, 16384}) {
        if (slow && k > 4102) continue;
        CHECK(method_of(false, k) == burst);
        if (getenv("EXP_PROGRESS")) std::printf("  exp k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
        const size_t uk = size_t(k);
        const unsigned reps = k == 4102 && !slow ? 2 : 1;
        for (unsigned i = 0; i < reps; ++i) {
            const bool sg = i & 1;
            operand a = make(uk, 0, R() | limb(1) << 63, sg);   // [1/2, 1): n = 0
            planned(false, a.v, leps_of(false, a.v, k), "[1/2, 1)");
            if (k > 8192) continue;   // (16384: the reference's 1024 squarings of 2^20 bits, 0.35 s a case)
            operand b = make(uk + 1, 1, 1 + R.below(3), !sg);   // n 1 .. 3: folded into the top chunk
            planned(false, b.v, leps_of(false, b.v, k), "n <= 3");
            operand c = make(uk + 1, 1, 4 + R.below(37), sg);   // n 4 .. 40: folded to 15, above e^n
            planned(false, c.v, leps_of(false, c.v, k), "n 4 .. 40");
            {
                operand d = make(1, 1, 1 + R.below(20), !sg);   // an integer: f = 0
                planned(false, d.v, leps_of(false, d.v, k), "integer");
                operand e = with_fraction(big(uk, ~limb(0)), 2, sg);   // f just below 1
                planned(false, e.v, leps_of(false, e.v, k), "f near 1");
                big ft(uk);
                for (auto &w : ft) w = R();
                ft[uk - 1] = ft[uk - 2] = ft[uk - 3] = 0;   // f below B^-3: the chunks from depth 3
                operand f = with_fraction(ft, 3, !sg);
                planned(false, f.v, leps_of(false, f.v, k), "f < B^-3");
                operand g = make(uk / 2 + 1, 1, 1 + R.below(uint64_t(1) << 10), sg);   // to 2^10
                planned(false, g.v, leps_of(false, g.v, k), "range");
                operand h = make(3 * uk, 0, R() >> R.below(64), !sg);   // long x
                planned(false, h.v, leps_of(false, h.v, k), "long");
            }
        }
    }
    for (int64_t k : {3075, 3500, 4102, 6144}) {
        if (slow && k > 4102) continue;
        CHECK(method_of(true, k) == burst);
        if (getenv("EXP_PROGRESS")) std::printf("  expm1 k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
        const size_t uk = size_t(k);
        for (int i = 0; i < 2; ++i) {
            const bool sg = i & 1;
            operand a = make(uk, 0, R() | limb(1) << 63, sg);   // [1/2, 1): exp's limbs k + 1 (dioph to 4101)
            planned(true, a.v, leps_of(true, a.v, k), "[1/2, 1)");
            operand b = make(2, 1, 1 + R.below(30), sg);   // x >= 1 (x < 0: |expm1| < 1)
            planned(true, b.v, leps_of(true, b.v, k), "x >= 1");
            // small x with exp's limbs above the prime logs: k + 1 + j > 4101, not tiny (j < k / 3 - 1; none at 3075)
            const int64_t jlo = std::max<int64_t>(4101 - k, 0) + 1, jhi = k / 3 - 2;
            if (jlo < jhi) {
                operand c = make(uk / 2, -(jlo + int64_t(R.below(uint64_t(jhi - jlo)))), R() >> 1 | 1, sg);
                const int64_t lc = leps_of(true, c.v, k);
                CHECK(!sbn4::fp::expm1_tiny(c.v, lc) && sbn4::fp::exp_top(c.v) - (sbn4::fp::expm1_top(c.v) - k) > 4101);
                planned(true, c.v, lc, "small");
            }
            operand t = make(uk / 3 + 2, -int64_t(uk) / 3 - 2, R(), !sg);   // tiny
            planned(true, t.v, leps_of(true, t.v, k), "tiny");
        }
    }
    for (int64_t k : {4102, 8192}) {
        if (slow && k > 4102) continue;
        for (int m1 = 0; m1 < 2; ++m1) {
            operand a = make(size_t(k), 0, R() | limb(1) << 63, false);
            fresh(m1, a.v, leps_of(m1, a.v, k), "fresh");
        }
    }
    // the boundaries and the end
    CHECK(method_of(false, 4101) == dioph && method_of(false, 4102) == burst);
    CHECK(method_of(true, 3074) == dioph && method_of(true, 3075) == burst);
    for (int m1 = 0; m1 < 2; ++m1) {
        const int64_t km = sbn4::plan::fp_exp_kmax(m1);
        CHECK(km == (m1 ? 3145726 : int64_t(1) << 30));
        sbn4::plan::fp_exp_plan p;
        allocation_watch_start();
        CHECK(sbn4::plan::fp_exp_query(km, m1, {0, 1}, p).ok() && p.frame_bytes > 0);
        const sbn4::status s = sbn4::plan::fp_exp_query(km + 1, m1, {0, 1}, p);
        CHECK(allocation_watch_stop() == 0);
        CHECK(s.c == sbn4::code::unsupported && s.about == sbn4::subject::size_limit && s.limit == uint64_t(km));
    }
    std::printf("fp_exp_huge_gate: exp %llu cases (worst |error| / 2^leps %.3f), expm1 %llu (worst %.3f), %.2f s\n",
                (unsigned long long)cases[0], worst[0], (unsigned long long)cases[1], worst[1], gate::seconds() - t0);
    return gate::finish("fp_exp_huge_gate");
}
