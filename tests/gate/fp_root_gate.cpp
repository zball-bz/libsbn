// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sqrt / rsqrt (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_sqrt / fp_rsqrt, docs/proofs/fp-sqrt.md,
// fp-rsqrt.md): against exact values from the reference integer kernels, |z - sqrt(x)| < 2^leps decided exactly by
// (z + 2^leps)^2 > x and (z - 2^leps <= 0 or (z - 2^leps)^2 < x), |z - 1 / sqrt(x)| < 2^leps by (z + 2^leps)^2 x > 1 and
// (z - 2^leps <= 0 or (z - 2^leps)^2 x < 1); z normalized within need, no write past need (a guard page) or below z
// (canaries), input unchanged, the same bits twice, no allocation, the stack within the entry's declared bound. Every k
// to 64, the 1/16-octave grid to 512 and the routes' edges (rsqrt k 6 / 7 / 10 / 11 / 90 / 91; sqrt k 2 / 3 / 54 / 55 / 62
// / 63 / 512), every schedule (n, u) of rsqrt's IFMA side and every k of sqrt; at small k every leading-zero count
// of x's top limb and both exponent parities (the routes branch on s = lzcnt / 2 + 32 [e odd]); powers of two, near
// powers, all ones, carry runs, near squares (sqrt), short and long operands; a climb toward the worst error; checked
// builds stop k > 512 and x < 0 (contract 03).
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "support/fp_exact.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using namespace fpx;
gate::rng R(0x2b7e1516);

limb top_with(unsigned bits) { return (limb(1) << (bits - 1)) | (bits > 1 ? R() >> (65 - bits) : 0); }

// n digits under the given top limb: 0 random, 1 all ones, 2 zeros, 3 zeros but the lowest, 4 all ones (the top's low
// bits too: just below a power), 5 runs of zeros, all ones and random limbs.
vec digits(size_t n, limb top, unsigned pattern) {
    vec d(n);
    size_t run = 0;
    unsigned kind = 0;
    for (size_t i = 0; i + 1 < n; ++i) {
        switch (pattern % 6) {
        case 0: d[i] = R(); break;
        case 1: case 4: d[i] = ~limb(0); break;
        case 5:
            if (run == 0) run = 1 + R.below(8), kind = unsigned(R.below(3));
            --run;
            d[i] = kind == 0 ? 0 : kind == 1 ? ~limb(0) : R();
            break;
        default: d[i] = 0; break;
        }
    }
    if (pattern % 6 == 3 && n > 1) d[0] = 1;
    d[n - 1] = top;
    return d;
}

constexpr size_t out_cap = 2 * 4096;
gate::guarded<limb> out1(out_cap), out2(out_cap);
constexpr limb canary = 0x5ca1ab1e0ddba11ull;
limb *place(gate::guarded<limb> &g, int64_t need) {
    limb *z = g.data() + out_cap - size_t(need);
    for (int i = 1; i <= 4; ++i) z[-i] = canary;
    return z;
}
bool below_intact(const limb *z) { return z[-1] == canary && z[-2] == canary && z[-3] == canary && z[-4] == canary; }

// |x| / |y| as a double (y nonzero), from their top two limbs.
double ratio(const exact &x, const exact &y) {
    if (x.m.empty()) return 0.0;
    auto top = [](const exact &v, int64_t &e) {
        const size_t n = v.m.size();
        e = 64 * (v.g + int64_t(n) - 2);
        return double(v.m[n - 1]) * 0x1p64 + (n > 1 ? double(v.m[n - 2]) : 0.0);
    };
    int64_t ex, ey;
    const double mx = top(x, ex), my = top(y, ey);
    return __builtin_ldexp(mx / my, int(std::max<int64_t>(std::min<int64_t>(ex - ey, 4000), -4000)));
}

uint64_t cases[2], zero_results[2];
struct worst {
    double r = 0;
    int64_t k = 0;
    unsigned c = 0;
} worst_of[2][4];
double last_ratio;
const char *name[2] = {"rsqrt", "sqrt"};
const char *band_name[2][4] = {{"k <= 6", "k 7..10", "k 11..90", "k 91..512"}, {"k <= 2", "k 3..54", "k 55..62", "k 63..512"}};
unsigned band(bool sq, int64_t k) {
    return sq ? (k <= 2 ? 0 : k <= 54 ? 1 : k <= 62 ? 2 : 3) : (k <= 6 ? 0 : k <= 10 ? 1 : k <= 90 ? 2 : 3);
}
int64_t need_of(bool sq, const fx &x, int64_t leps) { return sq ? sbn4::fp::sqrt_need(x, leps) : sbn4::fp::rsqrt_need(x, leps); }
fxr call(bool sq, limb *z, const fx &x, int64_t leps) { return sq ? sbn4::core::fp::sqrt(z, x, leps) : sbn4::core::fp::rsqrt(z, x, leps); }
int64_t e_top(bool sq, int64_t e) { return sq ? (e + 1) >> 1 : (2 - e) >> 1; }

// One call checked exactly; last_ratio = |error| / 2^leps approximately (sqrt: |z^2 - x| / (2 z); rsqrt: |z^2 x - 1| z / 2,
// both with z for the root), for the report and the climb.
void one(bool sq, const fx &x, int64_t leps, const char *what) {
    const int64_t need = need_of(sq, x, leps);
    limb *z = place(out1, need), *z2 = place(out2, need);
    const vec keep(x.d, x.d + sbn4::fp::len(x.ns));
    const fxr r = call(sq, z, x, leps), r2 = call(sq, z2, x, leps);
    const int64_t n = sbn4::fp::len(r.ns);
    ++cases[sq];
    CHECK_MSG(n >= 0 && n <= need && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", name[sq], what,
              (long long)n, (long long)need);
    if (n < 0 || n > need) return;
    CHECK_MSG(n == 0 ? r.e == 0 && r.ns == 0 : z[size_t(n - 1)] != 0 && !(r.ns & sbn4::fp::sign_bit), "%s %s: not normalized",
              name[sq], what);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(n) * 8) == 0, "%s %s: not deterministic", name[sq], what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    const exact xx = of(x), zz = of(z, r), eps = pow2(leps), one1 = pow2(0);
    const exact hi = sum(zz, eps, false), lo = sum(zz, eps, true);
    bool above, below;
    if (sq) {
        above = cmp_abs(prod(hi, hi), xx) > 0;                                       // (z + eps)^2 > x
        below = lo.m.empty() || lo.neg || cmp_abs(prod(lo, lo), xx) < 0;
    } else {
        above = cmp_abs(prod(prod(hi, hi), xx), one1) > 0;                          // (z + eps)^2 x > 1
        below = lo.m.empty() || lo.neg || cmp_abs(prod(prod(lo, lo), xx), one1) < 0;
    }
    const unsigned c = unsigned(__builtin_clzll(x.d[sbn4::fp::len(x.ns) - 1]));
    CHECK_MSG(above && below, "%s %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, lzcnt %u)", name[sq], what, (long long)leps,
              (long long)need, (long long)sbn4::fp::len(x.ns), (long long)x.e, c);
    zero_results[sq] += n == 0;
    if (n == 0) return;
    if (sq) last_ratio = ratio(sum(prod(zz, zz), xx, true), prod(zz, pow2(leps + 1)));
    else last_ratio = ratio(prod(sum(prod(prod(zz, zz), xx), one1, true), zz), pow2(leps + 1));
    worst &w = worst_of[sq][band(sq, need)];
    if (last_ratio > w.r) w = {last_ratio, need, c};
}

int64_t leps_for(bool sq, int64_t e, int64_t k) {
    const int64_t rs[] = {0, 63, int64_t(R.below(64))};
    return 64 * (e_top(sq, e) - k) + 2 + rs[R.below(3)];
}

// At k: lengths around k, the top limb's leading-zero counts, both exponent parities, six digit patterns. many: every
// (length, count, pattern) cell; otherwise a sample sized to keep the exact checks within the gate's budget.
void root_case(bool sq, int64_t k, size_t n, unsigned c, unsigned p, int64_t e) {
    const unsigned bits = 64 - c;
    const limb top = p == 4 ? ~limb(0) >> c : p == 2 || p == 3 ? limb(1) << (bits - 1) : top_with(bits);
    const vec d = digits(n, top, p);
    const fx x{d.data(), e, uint64_t(n)};
    one(sq, x, leps_for(sq, e, k), "shape");
}
void root_k(bool sq, int64_t k, bool many) {
    const size_t uk = size_t(k);
    const size_t lens[] = {1, 2, uk, uk + 1, uk + 2, 2 * uk + 3, 1 + R.below(2 * uk + 2)};
    if (many) {
        for (size_t n : lens)
            for (unsigned c = 0; c < 64; ++c)
                for (unsigned p = 0; p < 6; p += 2) {
                    const int64_t e = int64_t(R.below(40)) - 20;
                    root_case(sq, k, n, c, p, e);
                    root_case(sq, k, n, c, p, e + 1);
                }
        return;
    }
    const unsigned count = k <= 64 ? 160 : k <= 256 ? 24 : 10;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned c = i < 8 ? (i < 4 ? i : 59 + i) : unsigned(R.below(64));
        root_case(sq, k, lens[R.below(7)], c, unsigned(R.below(6)), int64_t(R.below(40)) - 20);
    }
}

// The edges at k: x a power of two (every exponent parity, the extreme leading-zero counts), just above one, or all ones
// below one, short.
void edges_k(bool sq, int64_t k) {
    for (unsigned p : {2u, 3u, 4u})
        for (unsigned c : {0u, 1u, 62u, 63u})
            for (int64_t e : {4, 5}) root_case(sq, k, size_t(k) + 1, c, p, e);
}

// sqrt of x = s^2 + delta (delta -1, 0, 1 at x's lowest limb), the grid that of s: the exact root on a grid point or just
// next to it (the digit estimates' corrections).
void sqrt_near(int64_t k, unsigned reps) {
    for (unsigned rep = 0; rep < reps; ++rep) {
        const vec ds = digits(size_t(k), top_with(unsigned(1 + R.below(64))), unsigned(R.below(6)));
        vec dx(2 * size_t(k));
        oracle::mul(dx.data(), ds.data(), ds.size(), ds.data(), ds.size());
        if (rep % 3 == 1) {
            for (limb &v : dx)
                if (++v != 0) break;
        } else if (rep % 3 == 2) {
            for (limb &v : dx)
                if (v-- != 0) break;
        }
        while (!dx.empty() && dx.back() == 0) dx.pop_back();
        if (dx.empty()) continue;
        const int64_t gs = int64_t(R.below(20)) - 10, e = 2 * gs + int64_t(dx.size());   // x's grid 2 gs: s on grid gs
        if (e_top(true, e) - gs > sbn4::core::fp::root_max_limbs) continue;
        one(true, fx{dx.data(), e, uint64_t(dx.size())}, 64 * gs + 2 + int64_t(R.below(64)), "near square");
    }
}

// rsqrt at every IFMA schedule (n, u): T = 64 k - 64 + s, n = floor((T + 52) / 52), sh = 52 n - T, u = [sh >= 4]
// (rsqrt_ifma.S's .Lrc_words): the chain of levels, and so every level shape, table row and Karatsuba entry the engine
// takes, is a function of (n, u). s = c / 2 + 32 [e odd] with c = lzcnt(x's top limb) & ~1.
void rsqrt_every_nu() {
    for (int64_t n = 13; n <= 631; ++n)
        for (int u = 0; u < 2; ++u) {
            const int64_t T = u ? 52 * n - 4 - int64_t(R.below(49)) : 52 * n - 1 - int64_t(R.below(3));
            const int64_t k = T / 64 + 1, sv = T % 64;
            if (k < 11 || k > sbn4::core::fp::root_max_limbs) continue;
            const int64_t e = 2 * (int64_t(R.below(20)) - 10) + (sv >= 32);
            const unsigned c = unsigned(2 * (sv % 32) + R.below(2));
            root_case(false, k, size_t(k) + 1 + R.below(3), c, unsigned(R.below(6)), e);
        }
}

// Climb: bit flips in the limbs the kernel reads that do not lower |error| / 2^leps.
void climb(bool sq, int64_t k, unsigned c, int64_t e, unsigned evals) {
    const size_t n = size_t(k) * (sq ? 2 : 1) + 3;
    vec d = digits(n, top_with(64 - c), 0);
    const int64_t leps = 64 * (e_top(sq, e) - k) + 2;
    double best = -1;
    for (unsigned it = 0; it < evals; ++it) {
        vec t = d;
        for (unsigned f = 1 + unsigned(R.below(3)); f-- > 0;) t[R.below(n)] ^= limb(1) << R.below(64);
        limb &top = t.back();
        if (top == 0 || unsigned(__builtin_clzll(top)) != c) top = (top & (~limb(0) >> (c + 1))) | (limb(1) << (63 - c));
        one(sq, fx{t.data(), e, uint64_t(n)}, leps, "climb");
        if (last_ratio >= best) best = last_ratio, d = t;
    }
}

void stack_and_allocation() {
    // random digits, then all ones (the schoolbook root's cold fix-up and the engines' rarer paths)
    for (int ones = 0; ones < 2; ++ones) {
    vec d = ones ? digits(1100, ~limb(0), 1) : digits(1100, top_with(61), 0);
    for (int sq = 0; sq < 2; ++sq)
        for (int64_t k : {int64_t(1), int64_t(2), int64_t(3), int64_t(6), int64_t(7), int64_t(10), int64_t(11), int64_t(54),
                          int64_t(55), int64_t(62), int64_t(63), int64_t(90), int64_t(91), int64_t(230), int64_t(231), int64_t(464),
                          int64_t(465), int64_t(512)}) {
            const fx x{d.data(), 5, uint64_t(k) * (sq ? 2 : 1) + 5};
            const int64_t leps = 64 * (e_top(sq, 5) - k) + 2;
            limb *z = out1.data();
            allocation_watch_start();
            call(sq, z, x, leps);
            CHECK(allocation_watch_stop() == 0);
            if (gate::asan || gate::tsan) continue;   // stack peaks: not meaningful under either sanitizer
            const size_t bound = sq ? sbn4::spec::fp_sqrt.stack_const + sbn4::core::fp::sqrt_stack_bytes(k)
                                    : sbn4::spec::fp_rsqrt.stack_const + sbn4::core::fp::rsqrt_stack_bytes(k);
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t p = gate::on_guarded_stack(bound, [&] { call(sq, z, x, leps); });
            CHECK_MSG(p - base <= bound, "%s k %lld: stack %zu > %zu", name[sq], (long long)k, p - base, bound);
            if (ones && (k == 10 || k == 54 || k == 62 || k == 90 || k == 230 || k == 512))
                std::printf("fp_root_gate: k %lld stack %s %zu B (bound %zu)\n", (long long)k, name[sq], p - base, bound);
        }
    }
    vec d = digits(1100, top_with(61), 0);
#if SBN4_CHECKED
    const fx x{d.data(), 0, 600}, neg{d.data(), 0, 600 | sbn4::fp::sign_bit};
    CHECK(gate::dies([&] { sbn4::core::fp::rsqrt(out1.data(), x, 64 * (1 - 513) + 2); }));   // k > 512 (contract 03)
    CHECK(gate::dies([&] { sbn4::core::fp::sqrt(out1.data(), x, 64 * (0 - 513) + 2); }));
    CHECK(gate::dies([&] { sbn4::core::fp::rsqrt(out1.data(), neg, 64 * (1 - 20) + 2); }));  // x < 0
    CHECK(gate::dies([&] { sbn4::core::fp::sqrt(out1.data(), neg, 64 * (0 - 20) + 2); }));
#endif
}

}  // namespace

#ifdef FP_ROOT_FORCED
// tests/gate/fp_sqrt_forced_gate.cpp: this file with sqrt_km.cpp linked as built with KM_FORCE (s0 raised by 3 units, inside
// its bound's slack, so r < 0 is common) and KM_COUNT (its path counters), and sqrt_block.cpp as built with QV_FORCE (the
// low-bias decrement below a fraction of 1/4: q one low in about a quarter of the steps, inside the estimate lemma) and
// QV_COUNT, ahead of the archive's copies: the Karp-Markstein root's rare paths (r < 0, the clamps), which natural inputs
// reach seldom or never (s0 = x y lands at or below sqrt x), and the block root's extra digit at every L (k 63..512).
extern "C" long sbn4_fp_sqrt_km_cnt[10], sbn4_fp_sqrt_qv_cnt[8];
int main() {
    const double t0 = gate::seconds();
    for (int64_t k = 55; k <= sbn4::core::fp::root_max_limbs; ++k) {
        root_case(true, k, 2 * size_t(k) + 1 + R.below(4), unsigned(R.below(64)), unsigned(R.below(6)), int64_t(R.below(40)) - 20);
        root_case(true, k, size_t(k) + R.below(4), unsigned(R.below(64)), unsigned(R.below(6)), int64_t(R.below(40)) - 20);
        if (k % 8 == 0 || (k >= 55 && k <= 63)) edges_k(true, k);
    }
    for (int64_t k : {55, 58, 62, 63, 231, 300, 463, 512}) sqrt_near(k, 6);
    const long *c = sbn4_fp_sqrt_km_cnt, *q = sbn4_fp_sqrt_qv_cnt;
    std::printf("fp_sqrt_forced_gate: Karp-Markstein paths: short x %ld, q short %ld, r < 0 %ld, r = 0 %ld, s0 >= 1 %ld, over %ld, "
                "under %ld, top zero %ld\n", c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]);
    std::printf("fp_sqrt_forced_gate: block root paths: calls %ld, low decrements %ld, extra digit: rebuilt %ld, last 2-block %ld, "
                "last 1-block %ld; D top >= 2 %ld, D top 0 %ld\n", q[0], q[1], q[2], q[3], q[4], q[5], q[6]);
    CHECK_MSG(c[3] > 0, "the forced build never took r < 0");
    CHECK_MSG(q[2] > 0 && q[3] + q[4] > 0, "the forced build never took the block root's extra digit");
    std::printf("fp_sqrt_forced_gate: sqrt %llu cases, %.2f s\n", (unsigned long long)cases[1], gate::seconds() - t0);
    return gate::finish("fp_sqrt_forced_gate");
}
#else
// Contract 04 "边界指数": x at the format's exponent ends and next to them (fpx::edge_exponents, |e| to 2^55, both
// parities: e_top = ceil(e / 2) for sqrt, floor((2 - e) / 2) for rsqrt), at k = 1, 7, 64, 300, 512 with short, equal and
// long x, the extreme leading-zero counts and a power of two, against the exact value (every leps here within 2^61).
uint64_t edge_cases = 0;
void exponent_edges() {
    unsigned shape = 0;
    for (int sq = 0; sq < 2; ++sq)
        for (int64_t k : {int64_t(1), int64_t(7), int64_t(64), int64_t(300), int64_t(512)}) {
            const size_t lens[] = {1, size_t(k), 2 * size_t(k) + 3};
            for (int64_t e : edge_exponents) {
                const unsigned cs[] = {0u, 63u, unsigned(R.below(64))};
                root_case(sq, k, lens[shape % 3], cs[shape % 3], (shape / 3) % 6, e);
                ++shape, ++edge_cases;
            }
        }
}
int main() {
    const double t0 = gate::seconds();
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 64; ++k) ks.push_back(k);
    for (int i = 97; i <= 144; ++i) {   // 1/16 octave from 64 to 512
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        if (k > ks.back()) ks.push_back(k);
    }
    for (int64_t k : {90, 91, 230, 231, 255, 256, 257, 462, 463, 464, 465, 511}) ks.push_back(k);
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    const bool slow = gate::asan || gate::tsan;
    for (int sq = 0; sq < 2; ++sq)
        for (int64_t k : ks) {
            if (slow && k > 24 && k % 3) continue;
            root_k(sq, k, k <= 16 && !slow);
            edges_k(sq, k);
            if (sq) sqrt_near(k, k <= 64 && !slow ? 24 : 3);
        }
    // every schedule of rsqrt's IFMA side; every k of sqrt (its routes and the block root's geometry are per k; its
    // Karp-Markstein rsqrt at h limbs is one of rsqrt's schedules)
    const double t1 = gate::seconds();
    if (!slow) {
        rsqrt_every_nu();
        for (int64_t k = 1; k <= sbn4::core::fp::root_max_limbs; ++k)
            root_case(true, k, 2 * size_t(k) + 1 + R.below(4), unsigned(R.below(64)), unsigned(R.below(6)), int64_t(R.below(40)) - 20);
    }
    const double t2 = gate::seconds();
    if (!slow) {
        for (int sq = 0; sq < 2; ++sq)
            for (int64_t k : sq ? std::vector<int64_t>{1, 2, 3, 4, 8, 16, 54, 55, 62, 63, 100, 230, 231, 464, 512}
                                : std::vector<int64_t>{1, 2, 3, 5, 6, 7, 10, 11, 16, 40, 90, 91, 300, 512})
                for (unsigned c : {0u, 1u, 2u, 3u, 60u, 61u, 62u, 63u})
                    for (int64_t e : {4, 5})
                        if (k <= 64 || c == 0 || c == 63) climb(sq, k, c, e, k <= 16 ? 200 : 16);
    }
    const double t3 = gate::seconds();
    {   // k <= 0: zero; the largest k
        const vec d = digits(3, top_with(40), 0);
        const fx x{d.data(), 2, 3};
        for (int sq = 0; sq < 2; ++sq) {
            one(sq, x, 64 * 8, "k <= 0");
            one(sq, x, 64 * (e_top(sq, 2) - 512) + 2, "k = 512");
        }
    }
    stack_and_allocation();
    const double t4 = gate::seconds();
    exponent_edges();
    std::printf("fp_root_gate: exponent edges (|e| to 2^55, both parities): %llu cases, %.2f s\n", (unsigned long long)edge_cases,
                gate::seconds() - t4);
    for (int sq = 0; sq < 2; ++sq)
        for (unsigned i = 0; i < 4; ++i)
            std::printf("fp_root_gate: %s %s worst |error| / 2^leps %.4f (k %lld lzcnt %u)\n", name[sq], band_name[sq][i],
                        worst_of[sq][i].r, (long long)worst_of[sq][i].k, worst_of[sq][i].c);
    std::printf("fp_root_gate: rsqrt %llu cases (%llu zero), sqrt %llu cases (%llu zero), %.2f s (grid %.2f, schedules / every k "
                "%.2f, climb %.2f)\n", (unsigned long long)cases[0], (unsigned long long)zero_results[0], (unsigned long long)cases[1],
                (unsigned long long)zero_results[1], gate::seconds() - t0, t1 - t0, t2 - t1, t3 - t2);
    return gate::finish("fp_root_gate");
}
#endif
