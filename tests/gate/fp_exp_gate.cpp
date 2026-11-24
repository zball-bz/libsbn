// SPDX-License-Identifier: LGPL-3.0-or-later
// fp exp / expm1 (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_exp / fp_expm1, docs/proofs/fp-exp.md):
// against a reference of the gate's own, |z - f(x)| < 2^leps decided on integers with the reference's error counted;
// z normalized within its need on grid L2 (the top limb nonzero, at most need limbs; expm1's sign that of x), no write
// past need (a guard page) or below z (canaries), input unchanged, the same bits twice, no allocation, the stack within
// the entry's declared bound. The reference (no tables, no log 2): y = x / 2^h with |y| < 2^-10, exp(y) by its Taylor
// series in fixed point at F fraction bits (every term floored: within 2N + 4 units), then h squarings E <- floor(E^2 /
// 2^F); the bound 2^h (2N + 8) 2^-F relative plus the floors' 2^(h+1) 2^-F / exp(-|x|) (F covers exp's range), its
// products by the reference kernels (tests/support/oracle) to 250000 limb^2, sbn4::mul above (its own gate).
// Every k to 24, the 1/16-octave grid to 512 (the fixed kernels to 11 fraction limbs, the table levels to 24, the
// bitwise reduction above, the chain of shift-adds below 39 limbs and the product form above); x of every magnitude
// from 2^-4000 to the range's end, both signs, short and long; x near multiples of log 2 (the quotient's corrections);
// x = sums of two or three table entries (and one below): the windowed reduction's undecided steps, decided exactly;
// exact zeros of exp - 1's 1 (tiny x), expm1's tiny path (|x| < 2^-z, 4 z >= -64 L2 + 8) and the exp path; checked
// builds stop k > 512.
#include "api/mul.hpp"
#include "core/fp/exp_parts.hpp"
#include "core/fp/gen/elem_tables.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/exp_ref.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {   // src/core/fp/x86_64/shift_add.s (exp's shifted additions)
uint64_t sbn4_fp_addlsh_n(uint64_t *rp, const uint64_t *up, const uint64_t *vp, long n, unsigned cnt) noexcept;
uint64_t sbn4_fp_addrsh_n(uint64_t *rp, const uint64_t *up, long n, unsigned cnt) noexcept;
}

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using big = std::vector<limb>;
using namespace expref;
gate::rng R(0x6a09e667);
sbn4::region reg;


constexpr size_t out_cap = 2 * 4096;
gate::guarded<limb> out1(out_cap), out2(out_cap);
constexpr limb canary = 0x5ca1ab1e0ddba11ull;
limb *place(gate::guarded<limb> &g, int64_t need) {
    limb *z = g.data() + out_cap - size_t(need);
    for (int i = 1; i <= 4; ++i) z[-i] = canary;
    return z;
}
bool below_intact(const limb *z) { return z[-1] == canary && z[-2] == canary && z[-3] == canary && z[-4] == canary; }

uint64_t cases[2], zero_results[2], tiny_cases, skipped;
double worst[2];
// the inputs checked by magnitude: tiny (x.e < -60), small (x.e <= 0), moderate (x.e = 1, below 2^14), huge (2^14 ..
// 2^60), beyond (x.e >= 2)
uint64_t by_class[5];
unsigned class_of(const fx &x) {
    if (x.e < -60) return 0;
    if (x.e <= 0) return 1;
    if (x.e >= 2) return 4;
    return x.d[sbn4::fp::len(x.ns) - 1] < (limb(1) << 14) ? 2 : 3;
}

// One call checked: |z - f(x)| < 2^leps with f(x) = (E -+ err) 2^-F (expm1: E - 2^F)
void one(bool m1, const fx &x, int64_t leps, const char *what) {
    const int64_t need = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps);
    const int64_t L2 = (leps - 2) >> 6;
    limb *z = place(out1, need > 0 ? need : 1), *z2 = place(out2, need > 0 ? need : 1);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    const fxr r = m1 ? sbn4::core::fp::expm1(z, x, leps) : sbn4::core::fp::exp(z, x, leps);
    const fxr r2 = m1 ? sbn4::core::fp::expm1(z2, x, leps) : sbn4::core::fp::exp(z2, x, leps);
    const int64_t nz = sbn4::fp::len(r.ns);
    ++cases[m1];
    tiny_cases += m1 && sbn4::fp::expm1_tiny(x, leps);
    CHECK_MSG(nz >= 0 && nz <= (need > 0 ? need : 0) && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld",
              m1 ? "expm1" : "exp", what, (long long)nz, (long long)need);
    if (nz < 0 || nz > need) return;
    CHECK_MSG(nz == 0 ? r.e == 0 && r.ns == 0 : z[nz - 1] != 0 && r.e - nz == L2 && (m1 || !(r.ns & sbn4::fp::sign_bit)),
              "%s %s: not normalized on grid L2 (n %lld, e %lld, L2 %lld)", m1 ? "expm1" : "exp", what, (long long)nz,
              (long long)r.e, (long long)L2);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(nz) * 8) == 0, "%s %s: not deterministic",
              m1 ? "expm1" : "exp", what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    zero_results[m1] += nz == 0;
    // the reference (exp_ref.hpp exp_terms: ref_exp; x = q log 2 + t past 2^14; 1 + x within x^2 for tiny x)
    std::vector<dyadic> terms, errs;
    exp_terms(m1, x, leps, terms, errs);
    double ratio = 0;
    const bool ok = sum_within(z, nz, r.ns & sbn4::fp::sign_bit, 64 * L2, terms, errs, leps, &ratio);
    CHECK_MSG(ok, "%s %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, neg %d)", m1 ? "expm1" : "exp", what, (long long)leps,
              (long long)need, (long long)sbn4::fp::len(x.ns), (long long)x.e, int(bool(x.ns & sbn4::fp::sign_bit)));
    worst[m1] = std::max(worst[m1], ratio);
    ++by_class[class_of(x)];
}

big digits(size_t n, unsigned pattern) {
    big d(n);
    for (size_t i = 0; i < n; ++i) d[i] = pattern % 4 == 1 ? ~limb(0) : pattern % 4 == 2 ? 0 : R();
    if (pattern % 4 == 3 && n > 1) d[0] = 1;
    return d;
}

// x at k result limbs: magnitude class c (0 tiny: x.e to -2^54, 1 below one, 2 a few, 3 up to the range for k, 4 huge:
// |x| 2^14 .. 2^60 (the result's exponent to +-2^54 limbs, leps to +-2^61), 5 beyond: x.e >= 2, x < 0 (exp 0, expm1
// -1)), sign, length
void case_k(bool m1, int64_t k, unsigned c, bool neg, size_t n, unsigned pattern) {
    big d = digits(n, pattern);
    int64_t e;
    limb top;
    switch (c) {
    case 0:
        e = R.below(3) ? -int64_t(R.below(60)) : -int64_t(R.below(uint64_t(1) << (6 + R.below(49))));
        top = R() >> R.below(64);
        break;
    case 1: e = 0; top = R() | (R.below(2) ? limb(1) << 63 : 0); break;
    case 2: e = 1; top = 1 + R.below(40); break;
    case 3: e = 1; top = 1 + R.below(uint64_t(44 * std::min<int64_t>(k, 64))); break;
    case 4: e = 1; top = (limb(1) << (14 + R.below(46))) | (R() >> 20); break;
    default: e = 2 + int64_t(R.below(uint64_t(1) << R.below(50))); top = R(); neg = true; break;
    }
    if (!top) top = 1;
    d[n - 1] = top;
    const fx x{d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    const int64_t et = m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x);
    // (exp's top for x.e >= 2, x < 0: -2^60, its result zero at any leps: a grid near 0 then)
    const int64_t leps = 64 * ((et < -(int64_t(1) << 59) ? 0 : et) - k) + 2 + int64_t(R.below(64));
    if (leps < -(int64_t(1) << 61) || leps > (int64_t(1) << 61)) return void(++skipped);   // (the format's |leps| <= 2^61)
    const bool s_ok = sbn4::fp::exp_need(x, leps) <= sbn4::core::fp::exp_max_limbs ||
                      (m1 && sbn4::fp::expm1_tiny(x, leps) && sbn4::fp::expm1_need(x, leps) <= sbn4::core::fp::exp_max_limbs);
    if (!s_ok) return void(++skipped);
    one(m1, x, leps, "shape");
}

// x = q log 2 (floor / ceil of it at x's grid, +- a unit): the quotient's corrections and the table's boundaries
void near_log2(bool m1, int64_t k) {
    static const limb ln2_top[2] = {0xc9e3b39803f2f6afull, 0xb17217f7d1cf79abull};   // log 2 B^2 (floor)
    for (int rep = 0; rep < 4; ++rep) {
        const limb q = 1 + R.below(uint64_t(60 * std::min<int64_t>(k, 64)));
        // x = q floor(log 2 B^2) B^-2 + delta: limbs (lo, mid, hi)
        unsigned __int128 lo = (unsigned __int128)ln2_top[0] * q, hi = (unsigned __int128)ln2_top[1] * q + (lo >> 64);
        big d = {limb(lo), limb(hi), limb(hi >> 64)};
        if (rep & 1) d[0] += 1;
        if (rep & 2) d[0] -= 2;
        trim(d);
        if (d.empty()) continue;
        const fx x{d.data(), int64_t(d.size()) - 2, uint64_t(d.size()) | ((rep & 1) ? sbn4::fp::sign_bit : 0)};
        const int64_t et = m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x);
        const int64_t leps = 64 * (et - k) + 2 + int64_t(R.below(64));
        if (sbn4::fp::exp_need(x, leps) > sbn4::core::fp::exp_max_limbs) continue;
        one(m1, x, leps, "near q log 2");
    }
}

// x = L_a + L_b (+ L_c) on the kernel's own grid (the top W of exp_run's WF fraction limbs: t = x's top W limbs), and
// one unit of B^-W below it, the limbs under W random: the greedy takes a, then meets u = L_b or L_b - 1 (in the pending
// rows' slack: reduce_window decides those steps exactly; a wrong decision leaves u off by a whole L_b)
void table_sums(bool m1, int64_t k) {
    namespace tab = sbn4::core::fp::gen;
    for (int rep = 0; rep < 4; ++rep) {
        const int a = 2 + int(R.below(30)), b = a + 1 + int(R.below(uint64_t(tab::log1p2_count - a - 1)));
        const int c = b < tab::log1p2_count ? b + 1 + int(R.below(uint64_t(tab::log1p2_count - b))) : 0;
        const limb top0 = tab::log1p2[a - 1][tab::log1p2_limbs - 1];   // x's grid from its top limb
        const fx X0{&top0, 0, 1};
        const int64_t et = m1 ? sbn4::fp::expm1_top(X0) : sbn4::fp::exp_top(X0);
        const int64_t leps = 64 * (et - k) + 2 + int64_t(R.below(64)), L2 = (leps - 2) >> 6;
        const int64_t need = m1 ? sbn4::fp::expm1_need(X0, leps) : sbn4::fp::exp_need(X0, leps);
        if (need < 1 || need > sbn4::core::fp::exp_max_limbs) continue;
        const int64_t WF = need + 2, W = (-64 * L2 + 12 + 63) / 64;   // (q = 0: s = -64 L2)
        if (W < 1 || W > WF) continue;
        big S(size_t(W), 0);
        for (int i : {a, b, (rep & 2) ? c : 0}) {
            if (!i) continue;
            const limb *L = tab::log1p2[i - 1] + (tab::log1p2_limbs - W);
            S = addb(S, big(L, L + W));
            S.resize(size_t(W));   // (the sum < log 2 < 1)
        }
        if (rep & 1) S = subb(S, big{1}), S.resize(size_t(W));
        big x(static_cast<size_t>(WF));
        for (int64_t i = 0; i < WF - W; ++i) x[size_t(i)] = R();
        std::copy(S.begin(), S.end(), x.begin() + (WF - W));
        if (!x.back()) continue;
        const fx X{x.data(), 0, uint64_t(WF)};
        if ((m1 ? sbn4::fp::expm1_need(X, leps) : sbn4::fp::exp_need(X, leps)) != need) continue;
        one(m1, X, leps, "table sums");
    }
}

// The shifted-addition kernels against plain loops: every count 1..63, lengths 1..19 (the four-limb blocks and the
// rest), all-ones operands (the carries), addlsh in place (rp = up), addrsh in place at offsets 0..3 (the chain's use)
void shift_kernels() {
    using u128 = unsigned __int128;
    for (long n = 1; n <= 19; ++n)
        for (unsigned c = 1; c < 64; ++c)
            for (int rep = 0; rep < 3; ++rep) {
                big up(static_cast<size_t>(n)), vp(up), r(up), ref(up);
                for (long i = 0; i < n; ++i) up[size_t(i)] = rep == 2 ? ~limb(0) : R(), vp[size_t(i)] = rep >= 1 ? ~limb(0) : R();
                limb cy = 0, prev = 0;
                for (long i = 0; i < n; ++i) {
                    const u128 sm = u128(up[size_t(i)]) + ((vp[size_t(i)] << c) | (prev >> (64 - c))) + cy;
                    ref[size_t(i)] = limb(sm), cy = limb(sm >> 64), prev = vp[size_t(i)];
                }
                const limb top = (prev >> (64 - c)) + cy;
                CHECK(sbn4_fp_addlsh_n(r.data(), up.data(), vp.data(), n, c) == top && r == ref);
                big ip = up;
                CHECK(sbn4_fp_addlsh_n(ip.data(), ip.data(), vp.data(), n, c) == top && ip == ref);
                for (long q = 0; q < 4 && q < n; ++q) {
                    big y(static_cast<size_t>(n));
                    for (auto &w : y) w = rep == 1 ? ~limb(0) : R();
                    big yr = y;
                    const big src(y.begin() + q, y.end());
                    const long m = n - q;
                    limb c2 = 0;
                    for (long i = 0; i < m; ++i) {
                        const limb w = (src[size_t(i)] >> c) | (i + 1 < m ? src[size_t(i) + 1] << (64 - c) : 0);
                        const u128 sm = u128(yr[size_t(i)]) + w + c2;
                        yr[size_t(i)] = limb(sm), c2 = limb(sm >> 64);
                    }
                    CHECK(sbn4_fp_addrsh_n(y.data(), y.data() + q, m, c) == c2 && y == yr);
                }
            }
}

void stack_and_allocation() {
    big d = digits(600, 0);
    for (int m1 = 0; m1 < 2; ++m1)
        for (int64_t k : {int64_t(1), int64_t(3), int64_t(12), int64_t(13), int64_t(24), int64_t(25), int64_t(71),
                          int64_t(72), int64_t(73), int64_t(256), int64_t(511)}) {
            d[size_t(k) + 1] = 5;
            const fx x{d.data(), 1, uint64_t(k) + 2};
            const int64_t leps = 64 * (sbn4::fp::exp_top(x) - k) + 2;
            limb *z = out1.data();
            allocation_watch_start();
            if (m1) sbn4::core::fp::expm1(z, x, leps);
            else sbn4::core::fp::exp(z, x, leps);
            CHECK(allocation_watch_stop() == 0);
            if (gate::asan || gate::tsan) continue;
            const size_t bound = (m1 ? sbn4::spec::fp_expm1.stack_const : sbn4::spec::fp_exp.stack_const) +
                                 sbn4::core::fp::exp_stack_bytes(k);
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t p = gate::on_guarded_stack(bound, [&] {
                if (m1) sbn4::core::fp::expm1(z, x, leps);
                else sbn4::core::fp::exp(z, x, leps);
            });
            CHECK_MSG(p - base <= bound, "%s k %lld: stack %zu > %zu", m1 ? "expm1" : "exp", (long long)k, p - base, bound);
            if (!m1 && (k == 12 || k == 72 || k == 511))
                std::printf("fp_exp_gate: k %lld stack %zu B (bound %zu)\n", (long long)k, p - base, bound);
        }
#if SBN4_CHECKED
    const fx x{d.data(), 1, 600};
    CHECK(gate::dies([&] { sbn4::core::fp::exp(out1.data(), x, 64 * (1 - 600) + 2); }));   // k > 512 (contract 03)
#endif
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    const bool slow = gate::asan || gate::tsan;
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 24; ++k) ks.push_back(k);
    for (int i = 74; i <= 144; ++i) {   // 1/16 octave from 24 to 512
        const int64_t k = int64_t(std::exp2(double(i) / 16.0) + 0.5);
        if (k > ks.back()) ks.push_back(k);
    }
    for (int64_t k : {71, 72, 73, 511}) ks.push_back(k);
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    double band[2][4] = {};
    for (int m1 = 0; m1 < 2; ++m1)
        for (const int64_t &k : ks) {
            if (slow && k > 24 && k % 4) continue;
            const double tk0 = gate::seconds();
            // every class at every k to 200; above, three a point, rotated (two neighbouring points: all six)
            const unsigned reps = k <= 12 ? 160 : k <= 72 ? 24 : k <= 200 ? 6 : 3;
            const unsigned ki = unsigned(&k - ks.data());
            for (unsigned i = 0; i < reps; ++i) {
                const size_t lens[] = {1, 2, size_t(k), size_t(k) + 2, 1 + R.below(size_t(k) + 3), 2 * size_t(k) + 1, 3 * size_t(k)};
                case_k(m1, k, (i + 3 * ki) % 6, i % 3 == 1, lens[R.below(7)], unsigned(R.below(4)));
            }
            if (k <= 72 || k == 511) near_log2(m1, k);
            if ((k >= 10 && k <= 72) || k == 96 || k == 128 || k == 192 || k == 256 || k == 384 || k == 511)
                table_sums(m1, k);
            band[m1][k <= 12 ? 0 : k <= 72 ? 1 : k <= 200 ? 2 : 3] += gate::seconds() - tk0;
        }
    if (std::getenv("EXPGATE_TIMES"))
        for (int m1 = 0; m1 < 2; ++m1)
            std::printf("%s: <=12 %.2f, 13..72 %.2f, 73..200 %.2f, 201..511 %.2f s\n", m1 ? "expm1" : "exp", band[m1][0],
                        band[m1][1], band[m1][2], band[m1][3]);
    shift_kernels();
    {   // Direct unit gate for xp::div1 (1-chain n < 48 and 5-way parallel mod_1s_2p + Hensel n >= 48)
        const uint64_t divs[] = {1, 2, 3, 6, 7, 16, 48, (uint64_t(1) << 31), (uint64_t(3) << 32), (uint64_t(1) << 63),
                                 (uint64_t(3) << 62), ~uint64_t(0), ~uint64_t(0) - 1, 0x9e3779b97f4a7c15ull,
                                 0x9e3779b97f4a7c14ull};
        const int64_t ns[] = {1, 2, 7, 47, 48, 49, 50, 52, 53, 54, 64, 96, 128};
        for (int64_t n : ns) {
            const size_t un = size_t(n);
            big a(un), ref(un), out(un), inp(un);
            for (uint64_t d : divs) {
                for (int pat = 0; pat < 4; ++pat) {
                    for (int64_t i = 0; i < n; ++i)
                        a[size_t(i)] = pat == 0 ? ~limb(0) : pat == 1 ? 0 : pat == 2 ? (i == n - 1 ? d - 1 : ~limb(0)) : R();
                    unsigned __int128 rem = 0;
                    for (int64_t i = n - 1; i >= 0; --i) {
                        rem = (rem << 64) | a[size_t(i)];
                        ref[size_t(i)] = uint64_t(rem / d);
                        rem %= d;
                    }
                    const limb r1 = sbn4::core::fp::xp::div1(out.data(), a.data(), n, d);
                    CHECK(r1 == uint64_t(rem) && out == ref);
                    inp = a;
                    const limb r2 = sbn4::core::fp::xp::div1(inp.data(), inp.data(), n, d);
                    CHECK(r2 == uint64_t(rem) && inp == ref);
                }
            }
        }
    }
    stack_and_allocation();
    std::printf("fp_exp_gate: exp %llu cases (%llu zero, worst |error| / 2^leps %.3f), expm1 %llu (%llu zero, %llu tiny, "
                "worst %.3f); by |x|: tiny %llu, below one %llu, moderate %llu, huge %llu, beyond %llu; %llu shapes past the S "
                "tier; %.2f s\n", (unsigned long long)cases[0], (unsigned long long)zero_results[0], worst[0],
                (unsigned long long)cases[1], (unsigned long long)zero_results[1], (unsigned long long)tiny_cases, worst[1],
                (unsigned long long)by_class[0], (unsigned long long)by_class[1], (unsigned long long)by_class[2],
                (unsigned long long)by_class[3], (unsigned long long)by_class[4], (unsigned long long)skipped, gate::seconds() - t0);
    // every magnitude class reached (no silent skips: the shapes past the S tier are counted above)
    for (uint64_t c : by_class) CHECK(c > 0);
    return gate::finish("fp_exp_gate");
}
