// SPDX-License-Identifier: LGPL-3.0-or-later
// Folding (plan/fold.hpp): P = a*b rebuilt from P mod (2^(64c) - 1) or P mod (2^(64c) + 1) and the
// low k = an + bn - c limbs, against the schoolbook oracle: random, all-ones and sparse operands,
// k from 1 to a quarter of c and beyond, in place and not, both representatives of zero for the
// cyclic residue; P built directly at the residue edges (below the quotient, the largest, 2^(64c)
// for the negacyclic one); and mullo against the oracle's low
// half for every k to 300 and some larger, unbalanced and short operands; mul_folded on every
// 9th shape of the fold table and the largest, at its range ends, the ring and past it, split
// evenly, with the longer operand past the ring, and squares.
#include "core/pq16/pq16.hpp"
#include "gen/znver5/pq16_fold.hpp"
#include "plan/fold.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
gate::rng R(0xf01d0001);
sbn4::region reg;

void fill(std::vector<limb> &v, unsigned pattern) {
    for (auto &x : v) x = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R.below(16) ? 0 : R());
    if (!v.empty() && !v.back()) v.back() = 1;
}

// P mod (2^(64c) - 1) as c limbs (zero as all ones when ones is set and P is a multiple).
std::vector<limb> mod_bnm1(const std::vector<limb> &p, size_t c, bool ones) {
    std::vector<limb> r(p.begin(), p.begin() + c);
    limb carry = 0;
    for (size_t at = c; at < p.size(); at += c) {   // add every c-limb chunk above, end-around
        const size_t n = std::min(c, p.size() - at);
        carry += sbn4::core::add_n(r.data(), r.data(), p.data() + at, n);
        carry = sbn4::core::add_1(r.data() + n, c - n, carry);
    }
    while (carry) carry = sbn4::core::add_1(r.data(), c, carry);
    const bool all = std::all_of(r.begin(), r.end(), [](limb x) { return x == ~limb(0); });
    const bool zero = std::all_of(r.begin(), r.end(), [](limb x) { return x == 0; });
    if (all && !ones) std::fill(r.begin(), r.end(), 0);
    if (zero && ones) std::fill(r.begin(), r.end(), ~limb(0));
    return r;
}

// P mod (2^(64c) + 1) as c limbs and a top bit (p has at most 2c limbs here).
std::vector<limb> mod_bnp1(const std::vector<limb> &p, size_t c, limb &top) {
    std::vector<limb> lo(p.begin(), p.begin() + c), hi(c, 0);
    std::copy(p.begin() + c, p.end(), hi.begin());
    std::vector<limb> r(c);
    const limb b = sbn4::core::sub_n(r.data(), lo.data(), hi.data(), c);
    top = 0;
    if (b) {   // lo < hi: add 2^(64c) + 1
        const limb cy = sbn4::core::add_1(r.data(), c, 1);
        top = cy;   // r wrapped to 0: the residue is 2^(64c)
    }
    return r;
}

void one(size_t an, size_t bn, size_t c, unsigned pattern, bool negacyclic, bool in_place, bool ones) {
    std::vector<limb> a(an), b(bn), p(an + bn);
    fill(a, pattern);
    fill(b, pattern + 1);
    if (pattern == 7) std::fill(a.begin(), a.end(), ~limb(0));   // a = 2^(64an) - 1
    oracle::mul(p.data(), a.data(), an, b.data(), bn);
    const size_t k = an + bn - c;
    std::vector<limb> lo(k), out(an + bn, 0x5a5a);
    gate::watched([&] { sbn4::plan::mullo(reg.exec(), lo.data(), a.data(), an, b.data(), bn, k); }, "plan::mullo");
    CHECK_MSG(!std::memcmp(lo.data(), p.data(), k * 8), "mullo %zu x %zu low %zu", an, bn, k);
    if (negacyclic) {
        limb top = 0;
        std::vector<limb> rr = mod_bnp1(p, c, top);
        if (in_place) {
            std::copy(rr.begin(), rr.end(), out.begin());
            sbn4::plan::fold_bnp1(out.data(), out.data(), top, c, lo.data(), k);
        } else sbn4::plan::fold_bnp1(out.data(), rr.data(), top, c, lo.data(), k);
    } else {
        std::vector<limb> rr = mod_bnm1(p, c, ones);
        if (in_place) {   // odd patterns: lo already in the high limbs (mul_folded's layout)
            std::copy(rr.begin(), rr.end(), out.begin());
            if (pattern & 1) std::copy(lo.begin(), lo.end(), out.begin() + c);
            sbn4::plan::fold_bnm1(out.data(), out.data(), c, pattern & 1 ? out.data() + c : lo.data(), k);
        } else sbn4::plan::fold_bnm1(out.data(), rr.data(), c, lo.data(), k);
    }
    CHECK_MSG(out == p, "%s %zu x %zu ring %zu (k %zu) pattern %u%s", negacyclic ? "bnp1" : "bnm1", an, bn, c, k, pattern,
              in_place ? " in place" : "");
}

// P built directly as R0 + Q (2^(64c) -+ 1), Q < 2^(64k): the residue R0 chosen at the edges a
// product rarely reaches (zero, one, just below Q so the low part wraps, the largest, 2^(64c) for
// bnp1), Q zero, one, random or all ones.
void direct(size_t c, size_t k, unsigned rcase, unsigned qcase, bool negacyclic) {
    std::vector<limb> q(k), r0(c, 0), p(c + k, 0);
    for (auto &x : q) x = qcase == 0 ? 0 : qcase == 1 ? 0 : qcase == 2 ? R() : ~limb(0);
    if (qcase == 1) q[0] = 1;
    limb top = 0;
    switch (rcase) {
    case 0: break;   // zero
    case 1: r0[0] = 1; break;
    case 2: if (qcase >= 2) { std::copy(q.begin(), q.end(), r0.begin()); sbn4::core::sub_1(r0.data(), c, 1); } break;   // R0 = Q - 1 < Q
    case 3: for (auto &x : r0) x = ~limb(0); if (!negacyclic) r0[0] -= 1; break;   // 2^(64c) - 2 or - 1
    case 4: if (negacyclic) top = 1; break;   // 2^(64c)
    default: for (auto &x : r0) x = R();
    }
    std::copy(r0.begin(), r0.end(), p.begin());
    std::copy(q.begin(), q.end(), p.begin() + c);
    if (negacyclic) {
        if (sbn4::core::add_1(p.data() + c, k, top)) return;
        if (sbn4::core::add_1(p.data() + k, c, sbn4::core::add_n(p.data(), p.data(), q.data(), k))) return;   // P too long
    } else {
        sbn4::core::sub_1(p.data() + k, c, sbn4::core::sub_n(p.data(), p.data(), q.data(), k));
    }
    std::vector<limb> lo(p.begin(), p.begin() + k), out(c + k, 0x5a5a);
    for (int zero_as_ones = 0; zero_as_ones < (rcase == 0 && !negacyclic ? 2 : 1); ++zero_as_ones) {
        std::vector<limb> rr(r0);
        if (zero_as_ones) std::fill(rr.begin(), rr.end(), ~limb(0));
        if (negacyclic) sbn4::plan::fold_bnp1(out.data(), rr.data(), top, c, lo.data(), k);
        else if (qcase & 1) {   // in place with lo in the high limbs
            std::copy(rr.begin(), rr.end(), out.begin());
            std::copy(lo.begin(), lo.end(), out.begin() + c);
            sbn4::plan::fold_bnm1(out.data(), out.data(), c, out.data() + c, k);
        } else sbn4::plan::fold_bnm1(out.data(), rr.data(), c, lo.data(), k);
        CHECK_MSG(out == p, "%s direct ring %zu k %zu residue case %u quotient case %u%s", negacyclic ? "bnp1" : "bnm1", c, k,
                  rcase, qcase, zero_as_ones ? " (zero as all ones)" : "");
    }
}

uint64_t prime_state = 9;

void folded(sbn4::core::pq16_shape s, size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn), r(an + bn + 1);
    fill(a, pattern);
    if (!square) fill(b, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    r[an + bn] = 0x1234;
    const size_t used = reg.stack().used();
    sbn4::plan::mul_folded(reg.exec(), r.data(), a.data(), an, bp, bn, s, {&sbn4::plan::default_tuning(), 1, false});
    CHECK(reg.stack().used() == used);
    bool ok;
    if (an * bn <= 400 * 400) {
        std::vector<limb> ref(an + bn);
        oracle::mul(ref.data(), a.data(), an, bp, bn);
        ok = !std::memcmp(ref.data(), r.data(), (an + bn) * 8);
    } else ok = oracle::product_matches(a.data(), an, bp, bn, r.data(), an + bn, 2, prime_state);
    CHECK_MSG(ok && r[an + bn] == 0x1234, "mul_folded %s-%u%c-M%u-%u %zu x %zu%s", s.recipe == sbn4::core::pq16::Recipe::PfaPQ ? "pfa" : "ct",
              s.bits, s.balanced ? 'b' : 'u', s.radix, s.nfull, an, bn, square ? " (square)" : "");
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    CHECK(reg.create(o).ok());
    for (size_t c : {2, 3, 8, 37, 128, 1000, 4096}) {
        for (size_t k : {size_t(1), size_t(2), c / 8 + 1, c / 4 + 1, c / 2})
            for (unsigned pattern = 0; pattern < 8; ++pattern) {
                if (k >= c || k < 1) continue;
                const size_t t = c + k;
                const size_t an = pattern & 1 ? t - t / 2 : t - std::min(t - 1, k + 1), bn = t - an;
                if (!bn || std::max(an, bn) <= k) continue;   // the contract: k below the longer operand
                for (int neg = 0; neg < 2; ++neg) one(an, bn, c, pattern, neg, pattern & 2, pattern & 4);
            }
    }
    // A multiple of 2^(64c) - 1: P = (2^(64c) - 1) b, residue zero in both representations.
    for (size_t c : {5, 64})
        for (bool ones : {false, true}) one(c, 3, c + 2, 7, false, false, ones), one(c, 3, c + 2, 7, false, true, ones);
    for (size_t c : {2, 9, 300})
        for (size_t k : {size_t(1), c / 2, c - 1})
            for (unsigned rc = 0; rc < 6; ++rc)
                for (unsigned qc = 0; qc < 4; ++qc)
                    for (int neg = 0; neg < 2; ++neg) direct(c, k, rc, qc, neg);
    // mullo against the oracle: every k to 300 and a sparser grid to 4096 by the default table,
    // products and squares; every method forced at the top (Mulders at several beta, its cross
    // terms by the default table) at the edges of its recursion; unbalanced and short operands.
    auto low_check = [&](size_t k, bool square, const sbn4::plan::mullo_entry *e) {
        std::vector<limb> a(k), b(k), p(2 * k), lo(k + 1);
        fill(a, unsigned(k));
        fill(b, unsigned(k) + 1);
        const limb *bp = square ? a.data() : b.data();
        oracle::mul(p.data(), a.data(), k, bp, k);
        lo[k] = 0x4444;
        const size_t used = reg.stack().used();
        if (e) sbn4::plan::mullo_by(reg.exec(), lo.data(), a.data(), bp, k, *e, sbn4::plan::default_tuning());
        else sbn4::plan::mullo(reg.exec(), lo.data(), a.data(), k, bp, k, k);
        CHECK(reg.stack().used() == used);
        CHECK_MSG(!std::memcmp(lo.data(), p.data(), k * 8) && lo[k] == 0x4444, "mullo %zu%s method %d beta %d", k,
                  square ? " square" : "", e ? int(e->method) : -1, e ? int(e->beta) : -1);
    };
    for (size_t k = 1; k <= 300; ++k) low_check(k, false, nullptr), low_check(k, true, nullptr);
    for (size_t k = 301; k <= 4096; k += 1 + k / 5) low_check(k, false, nullptr), low_check(k, true, nullptr);
    using sbn4::plan::mullo_method;
    const sbn4::plan::mullo_entry forced[] = {{uint8_t(mullo_method::full), 0, {0, 0}},   {uint8_t(mullo_method::u52), 0, {0, 0}},
                                              {uint8_t(mullo_method::mulders), 50, {0, 0}}, {uint8_t(mullo_method::mulders), 60, {0, 0}},
                                              {uint8_t(mullo_method::mulders), 75, {0, 0}}, {uint8_t(mullo_method::mulders), 90, {0, 0}},
                                              {uint8_t(mullo_method::mulders), 95, {0, 0}}};
    for (const auto &e : forced)
        for (size_t k : {1, 2, 3, 7, 8, 9, 20, 31, 64, 100, 257, 600, 1500, 2048}) low_check(k, false, &e), low_check(k, true, &e);
    for (size_t k : {1000, 3000, 9000}) {
        std::vector<limb> a(k + 5), b(k / 3), p(k + 5 + k / 3), lo(k);
        fill(a, unsigned(k));
        fill(b, unsigned(k) + 2);
        oracle::mul(p.data(), a.data(), a.size(), b.data(), b.size());
        sbn4::plan::mullo(reg.exec(), lo.data(), a.data(), a.size(), b.data(), b.size(), k);
        CHECK_MSG(!std::memcmp(lo.data(), p.data(), k * 8), "mullo unbalanced %zu", k);
    }
    for (unsigned i = 0; i < sbn4::gen::pq16_fold_count; ++i) {
        if (i % 9 && i + 1 != sbn4::gen::pq16_fold_count) continue;
        const auto &w = sbn4::gen::pq16_fold_worst[i];
        const sbn4::core::pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        const size_t c = w.ring;
        for (size_t t : {size_t(w.lo), c - 1, c, c + 1, c + (w.hi > c ? (w.hi - c) / 2 : 0), size_t(w.hi)}) {
            if (t < w.lo || t > w.hi) continue;
            folded(s, t - t / 2, t / 2, false, unsigned(t));
            if (t > c + 5) folded(s, t - 5, 5, false, unsigned(t) + 1);
            if (t > c + 1) folded(s, c + 1, t - c - 1, false, unsigned(t) + 2);
            if (t % 2 == 0) folded(s, t / 2, t / 2, true, unsigned(t) + 3);
        }
    }
    std::printf("fold_gate: %.2f s\n", gate::seconds() - t0);
    return gate::finish("fold_gate");
}
