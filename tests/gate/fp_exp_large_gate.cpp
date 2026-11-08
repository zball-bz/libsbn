// SPDX-License-Identifier: LGPL-3.0-or-later
// fp exp / expm1 above the S tier to the prime logs' end (plan/fexp.hpp, api/fp.hpp; docs/proofs/fp-exp.md sections 10-17;
// the checks in tests/support/exp_checks.hpp): against the reference of
// tests/support/exp_ref.hpp (its halvings h = bx + sqrt(need bits): about sqrt(need) terms), |z - f(x)| < 2^leps
// decided on integers with the reference's error counted; z normalized on grid L2, at most need limbs, expm1's sign
// that of x. k across the S kernel's end (512) to the multi-prime method's (4101; expm1 to 3074; one more: the burst method, fp_exp_huge_gate): x in [1/2, 1) of both
// signs, short x to 40, x to 2^10 (exp's result exponent far from 0), near multiples of log 2, long x (3 k
// limbs); expm1's tiny path (|x| < 2^-z, 4 z >= -64 L2 + 8) and the moderately small x above it (exp's limbs up to
// 4 k / 3). Each plan executed in a frame of exactly its quote ending at a PROT_NONE page; a limit of the quote gives the
// same plan, one byte below insufficient needing exactly the quote; the square root and division at the plan's shape
// where the run's own shape needs more than the quote's room (expm1 on x in [1, 2) at the first k found); the one-call
// API: nothing allocated, a frame of half the quote insufficient with z untouched, a frame of a short frame's quote (half,
// none) runs it; the quote of a short room (one byte) plans within it for every k to 4600 and a sample to the end.
#include "gen/entries.hpp"
#include "plan/slot.hpp"
#include "support/exp_checks.hpp"
#include <cstring>

using namespace expchk;
using sbn4::core::limb;

namespace {

uint64_t by_class[8], skipped;
// leps for need k on f's top (exp's top for x.e >= 2, x < 0, is -2^60: its result zero at any leps, a grid near 0
// then); false where it leaves the format's |leps| <= 2^61
bool leps_for(bool m1, const fx &x, int64_t k, int64_t &leps) {
    const int64_t et = m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x);
    leps = 64 * ((et < -(int64_t(1) << 59) ? 0 : et) - k) + 2 + int64_t(R.below(64));
    return leps >= -(int64_t(1) << 61) && leps <= (int64_t(1) << 61);
}
size_t length(int64_t k) {   // 1, 2, k / 2, k, 2 k + 1, 3 k limbs
    const size_t uk = size_t(k), lens[] = {1, 2, uk / 2 + 1, uk, 2 * uk + 1, 3 * uk};
    return lens[R.below(6)];
}
// One case of class c at need k (planned): 0 [1/2, 1), 1 short (1 .. 40), 2 long (3 k limbs), 3 to 2^10, 4 exp: near q
// log 2, expm1: tiny, 5 exp: integer part 4 .. 40 with a fraction, expm1: small (exp's limbs above k), 6 huge: |x| 2^14 ..
// 2^60 (the result's exponent to +-2^54 limbs, leps to +-2^61), 7 exp: tiny x to x.e = -2^54, expm1: x.e >= 2, x < 0
// (-1) or tiny x to -2^54
void case_at(bool m1, int64_t k, unsigned c, bool sg) {
    const size_t uk = size_t(k);
    operand o;
    const char *what = "";
    switch (c) {
    case 0: o = make(uk, 0, R() | limb(1) << 63, sg), what = "[1/2, 1)"; break;
    case 1: o = make(1 + R.below(2), 1, 1 + R.below(40), !sg), what = "short"; break;
    case 2: o = make(3 * uk, 0, R() >> R.below(64), sg), what = "long"; break;
    case 3: o = make(uk / 2 + 1, 1, 1 + R.below(uint64_t(1) << 10), sg), what = "range"; break;
    case 4:
        if (!m1) {   // x = q floor(log 2 B^2) B^-2 + delta
            const limb q = 1 + R.below(60 * 64);
            const unsigned __int128 lo = (unsigned __int128)0xc9e3b39803f2f6afull * q,
                                    hi = (unsigned __int128)0xb17217f7d1cf79abull * q + (lo >> 64);
            o.d = {limb(lo) + (sg ? 1 : 0), limb(hi), limb(hi >> 64)};
            trim(o.d);
            o.v = {o.d.data(), int64_t(o.d.size()) - 2, uint64_t(o.d.size()) | (sg ? sbn4::fp::sign_bit : 0)};
            what = "near q log 2";
        } else {
            o = make(uk / 3 + 2, -int64_t(uk) / 3 - 2, R(), sg), what = "tiny";
        }
        break;
    case 5:
        if (!m1) o = make(uk + 1, 1, 4 + R.below(37), sg), what = "n 4 .. 40";
        else o = make(uk / 2, -int64_t(uk) / 6 - 1, R(), !sg), what = "small";
        break;
    case 6: o = make(length(k), 1, (limb(1) << (14 + R.below(46))) | (R() >> 20), sg), what = "huge"; break;
    default:
        if (m1 && sg) o = make(length(k), 2 + int64_t(R.below(uint64_t(1) << R.below(50))), R(), true), what = "beyond";
        else o = make(length(k), -int64_t(60 + R.below(uint64_t(1) << R.below(54))), R(), R.below(2)), what = "tiny, huge exponent";
        break;
    }
    int64_t leps;
    if (!leps_for(m1, o.v, k, leps)) return void(++skipped);
    const int64_t need = m1 ? sbn4::fp::expm1_need(o.v, leps) : sbn4::fp::exp_need(o.v, leps);
    CHECK_MSG(need > sbn4::core::fp::exp_max_limbs, "%s %s at k %lld: need %lld (not planned)", m1 ? "expm1" : "exp", what,
              (long long)k, (long long)need);
    planned(m1, o.v, leps, what);
    ++by_class[c];
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    setup();
    const bool slow = gate::asan || gate::tsan;
    if (argc > 1 && !std::strcmp(argv[1], "extended")) {
        // the 1/16-octave grid from 513 to 2^14, every class every second point (four a function a point, rotated)
        unsigned ki = 0;
        for (int i = 145; i <= 224; ++i, ++ki) {
            const int64_t k = int64_t(std::exp2(double(i) / 16.0) + 0.5);
            if (getenv("EXP_PROGRESS")) std::printf("  k %lld at %.2f s\n", (long long)k, gate::seconds() - t0);
            for (int m1 = 0; m1 < 2; ++m1)
                for (unsigned j = 0; j < 4; ++j) case_at(m1, k, (4 * ki + j + 3 * unsigned(m1)) % 8, (ki + j) & 1);
        }
        std::printf("fp_exp_large_gate extended: exp %llu cases (worst |error| / 2^leps %.3f), expm1 %llu (worst %.3f); by class "
                    "%llu %llu %llu %llu %llu %llu %llu %llu; %llu past the format's leps; %.2f s\n", (unsigned long long)cases[0],
                    worst[0], (unsigned long long)cases[1], worst[1], (unsigned long long)by_class[0],
                    (unsigned long long)by_class[1], (unsigned long long)by_class[2], (unsigned long long)by_class[3],
                    (unsigned long long)by_class[4], (unsigned long long)by_class[5], (unsigned long long)by_class[6],
                    (unsigned long long)by_class[7], (unsigned long long)skipped, gate::seconds() - t0);
        for (uint64_t c : by_class) CHECK(c > 0);
        return gate::finish("fp_exp_large_extended");
    }
    // the boundary classes at the plan's first k (huge |x| both signs, x.e >= 2 with x < 0, tiny to x.e = -2^54)
    for (int m1 = 0; m1 < 2; ++m1)
        for (unsigned j = 0; j < 4; ++j)
            if (!gate::tsan || j % 2 == m1) case_at(m1, 513, j < 2 ? 6 : 7, j & 1);   // (TSan: half, both classes)
    if (getenv("EXP_PROGRESS")) std::printf("  after boundary: %.2f s\n", gate::seconds() - t0);
    // e^x past the format or past 2^22 limbs at this leps: unsupported with the limit's id, z and out untouched
    for (int m1 = 0; m1 < 2; ++m1)
        for (int64_t e : {int64_t(2), int64_t(1) << 40, int64_t(1)}) {
            operand o = make(3, e, e == 1 ? limb(1) << 62 : R(), false);
            std::vector<limb> z(16, 0x77);
            fxr r{7, 7};
            const sbn4::status s = m1 ? sbn4::fp::expm1(reg.exec(), r, z.data(), o.v, -64) : sbn4::fp::exp(reg.exec(), r, z.data(), o.v, -64);
            CHECK_MSG(s.c == sbn4::code::unsupported && s.about == sbn4::subject::size_limit &&
                          s.value == (m1 ? sbn4::spec::limit_fp_expm1_limbs.id : sbn4::spec::limit_fp_exp_limbs.id) &&
                          r.e == 7 && r.ns == 7 && std::all_of(z.begin(), z.end(), [](limb v) { return v == 0x77; }),
                      "%s of x.e %lld: code %d value %u", m1 ? "expm1" : "exp", (long long)e, int(s.c), unsigned(s.value));
        }
    if (getenv("EXP_PROGRESS")) std::printf("  after unsupported: %.2f s\n", gate::seconds() - t0);
    for (int64_t k : {513, 514, 520, 600, 768, 1021, 1536, 2049, 3074, 4096}) {
        if (slow && k > 1536) continue;
        if (gate::tsan && k != 513 && k != 600) continue;   // (TSan: about 2.4 times ASan's time)
        const unsigned reps = gate::tsan ? 1 : k <= 1024 ? (slow ? 2 : 4) : k <= 2100 ? 2 : 1;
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
                    // one limb, a small top limb: x^2's top limb zero (x^3 from all of x^2, 2026-11-05)
                    operand t1 = make(1, -int64_t(uk) / 3 - 3, 1 + R.below(uint64_t(1) << 20), !(i & 1));
                    planned(true, t1.v, leps_of(true, t1.v, k), "tiny, one short limb");
                    operand u = make(uk / 2, -int64_t(uk) / 6 - 1, R(), !(i & 1));
                    planned(true, u.v, leps_of(true, u.v, k), "small");
                }
            }
        }
    }
    if (getenv("EXP_PROGRESS")) std::printf("  after grid: %.2f s\n", gate::seconds() - t0);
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
    if (getenv("EXP_PROGRESS")) std::printf("  after plan shape: %.2f s\n", gate::seconds() - t0);
    {
        for (int64_t k : {513, 1021, 3074}) {
            if (slow && k > 1536) continue;
            for (int m1 = 0; m1 < 2; ++m1) {
                operand a = make(size_t(k), 0, R() | limb(1) << 63, false);
                fresh(m1, a.v, leps_of(m1, a.v, k), "fresh");
            }
        }
    }
    if (getenv("EXP_PROGRESS")) std::printf("  after fresh: %.2f s\n", gate::seconds() - t0);
    {
        const double tq = gate::seconds();
        for (int m1 = 0; m1 < 2; ++m1)
            short_quotes(m1 ? "expm1" : "exp", 513, gate::tsan ? 2400 : 4600, sbn4::plan::fp_exp_kmax(m1),   // (TSan: dense to 2400)
                         [&](int64_t k, uint64_t room, uint64_t &fb) {
                             sbn4::plan::fp_exp_plan p;
                             const sbn4::status st = sbn4::plan::fp_exp_query(k, m1, {room, 1}, p);
                             fb = p.frame_bytes;
                             return st;
                         });
        std::printf("fp_exp_large_gate: short-room quotes %.2f s\n", gate::seconds() - tq);
    }
    for (int m1 = 0; m1 < 2; ++m1) {   // the multi-prime method's end: dioph to 4101 (expm1 3074), burst above
        const int64_t km = m1 ? 3074 : sbn4::plan::fp_exp_dioph_max();
        CHECK(km == (m1 ? 3074 : 4101));
        sbn4::plan::fp_exp_plan p;
        CHECK(sbn4::plan::fp_exp_query(km, m1, {0, 1}, p).ok() && p.method == uint8_t(sbn4::plan::fp_exp_method::dioph));
        CHECK(sbn4::plan::fp_exp_query(km + 1, m1, {0, 1}, p).ok() && p.method == uint8_t(sbn4::plan::fp_exp_method::burst));
    }
    std::printf("fp_exp_large_gate: exp %llu cases (worst |error| / 2^leps %.3f), expm1 %llu (worst %.3f), %.2f s\n",
                (unsigned long long)cases[0], worst[0], (unsigned long long)cases[1], worst[1], gate::seconds() - t0);
    return gate::finish("fp_exp_large_gate");
}
