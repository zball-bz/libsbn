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
#include "core/fp/gen/elem_tables.hpp"
#include "core/fp/kernel.hpp"
#include "gen/entries.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cmath>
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
gate::rng R(0x6a09e667);
sbn4::region reg;

// ---- naturals (low limb first, trimmed) ----
void trim(big &a) {
    while (!a.empty() && !a.back()) a.pop_back();
}
big mulb(const big &a, const big &b) {
    if (a.empty() || b.empty()) return {};
    big r(a.size() + b.size());
    if (a.size() * b.size() <= 250000) oracle::mul(r.data(), a.data(), a.size(), b.data(), b.size());
    else CHECK(sbn4::mul(reg.exec(), r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    trim(r);
    return r;
}
big shr(const big &a, int64_t s) {   // floor(a / 2^s), s >= 0
    const int64_t q = s >> 6, n = int64_t(a.size()) - q;
    const unsigned b = unsigned(s & 63);
    if (n <= 0) return {};
    big r(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const limb lo = a[size_t(i + q)], hi = i + q + 1 < int64_t(a.size()) ? a[size_t(i + q + 1)] : 0;
        r[size_t(i)] = b ? (lo >> b) | (hi << (64 - b)) : lo;
    }
    trim(r);
    return r;
}
big shl(const big &a, int64_t s) {   // a 2^s, s >= 0
    if (a.empty()) return {};
    const int64_t q = s >> 6;
    const unsigned b = unsigned(s & 63);
    big r(a.size() + size_t(q) + 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        r[i + size_t(q)] |= b ? a[i] << b : a[i];
        if (b) r[i + size_t(q) + 1] |= a[i] >> (64 - b);
    }
    trim(r);
    return r;
}
big pow2(int64_t s) {
    big r(size_t(s / 64) + 1, 0);
    r[size_t(s / 64)] = limb(1) << (s % 64);
    return r;
}
int cmpb(const big &a, const big &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
big addb(const big &a, const big &b) {
    big r(std::max(a.size(), b.size()) + 1, 0);
    limb c = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const unsigned __int128 s = (unsigned __int128)(i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0) + c;
        r[i] = limb(s);
        c = limb(s >> 64);
    }
    trim(r);
    return r;
}
big subb(const big &a, const big &b) {   // a >= b
    big r(a.size());
    limb c = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned __int128 s = (unsigned __int128)a[i] - (i < b.size() ? b[i] : 0) - c;
        r[i] = limb(s);
        c = limb(s >> 64) & 1;
    }
    trim(r);
    return r;
}
big divsmall(const big &a, limb d) {
    big r(a.size());
    unsigned __int128 rem = 0;
    for (size_t i = a.size(); i-- > 0;) {
        const unsigned __int128 cur = (rem << 64) | a[i];
        r[i] = limb(cur / d);
        rem = cur % d;
    }
    trim(r);
    return r;
}
int64_t bitlen(const big &a) { return a.empty() ? 0 : 64 * int64_t(a.size() - 1) + 64 - __builtin_clzll(a.back()); }

// exp(x) 2^F within err (both integers) at F fraction bits, F >= need_bits (the absolute precision asked: 2^-need_bits)
struct refv {
    big E, err;
    int64_t F;
};
refv ref_exp(const fx &x, int64_t need_bits) {
    const int64_t n = sbn4::fp::len(x.ns);
    const bool neg = x.ns & sbn4::fp::sign_bit;
    const int64_t bx = 64 * x.e - __builtin_clzll(x.d[n - 1]);   // |x| < 2^bx
    const int64_t h = bx + 10 > 0 ? bx + 10 : 0;
    const double xu = std::ldexp(double(x.d[n - 1]) + 2.0, int(64 * (x.e - 1)));   // > |x|
    const int64_t range = neg ? int64_t(xu * 1.4426950408889634) + 2 : 0;           // exp(x) >= 2^-range
    const int64_t mag = neg ? 0 : int64_t(xu * 1.4426950408889634) + 2;             // exp(x) < 2^mag
    const int64_t F = need_bits + mag + range + h + 96;
    // Y = floor(|x| 2^(F - h))
    big X(x.d, x.d + n);
    const int64_t sh = 64 * (x.e - n) + F - h;
    big Y = sh >= 0 ? shl(X, sh) : shr(X, -sh);
    big S = pow2(F), T = pow2(F), neg_sum;
    int64_t N = 0;
    for (int64_t j = 1;; ++j) {
        T = divsmall(shr(mulb(T, Y), F), limb(j));
        if (T.empty()) break;
        N = j;
        if (neg && (j & 1)) neg_sum = addb(neg_sum, T);
        else S = addb(S, T);
    }
    if (!neg_sum.empty()) S = subb(S, neg_sum);
    big E = S;
    for (int64_t i = 0; i < h; ++i) E = shr(mulb(E, E), F);
    // relative error <= 2^h (2N + 8) 2^-F + 2^(h+1) 2^(range - F): err = E 2^-(F - h - lg(2N + 8) - range - 2) + 2
    const int64_t lg = 64 - __builtin_clzll(uint64_t(2 * N + 8));
    big err = addb(shr(E, F - h - lg - range - 2), big{2});
    return {E, err, F};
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

uint64_t cases[2], zero_results[2], tiny_cases;
double worst[2];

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
    // the reference at 2^-(need_bits): need_bits = -leps + 24
    const refv ref = ref_exp(x, -leps + 24);
    // value V = E (exp) or E - 2^F (expm1), signed; z 2^F = Z 2^(64 L2 + F)
    big E = ref.E;
    bool vneg = false;
    if (m1) {
        const big one = pow2(ref.F);
        if (cmpb(E, one) >= 0) E = subb(E, one);
        else E = subb(one, E), vneg = true;
    }
    big Z(z, z + nz);
    trim(Z);
    const int64_t zs = 64 * L2 + ref.F;   // >= 0: F >= -leps + 24 > -64 L2
    Z = shl(Z, zs);
    const bool zneg = r.ns & sbn4::fp::sign_bit;
    // |z - v|: same signs subtract, else add
    big diff;
    if (Z.empty() || E.empty() || zneg == vneg) diff = cmpb(Z, E) >= 0 ? subb(Z, E) : subb(E, Z);
    else diff = addb(Z, E);
    const big bound = pow2(leps + ref.F);   // 2^leps in units of 2^-F (leps + F > 0)
    const big total = addb(diff, ref.err);
    const bool ok = cmpb(total, bound) < 0;
    CHECK_MSG(ok, "%s %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, neg %d)", m1 ? "expm1" : "exp", what, (long long)leps,
              (long long)need, (long long)sbn4::fp::len(x.ns), (long long)x.e, int(bool(x.ns & sbn4::fp::sign_bit)));
    if (!diff.empty()) {
        const double ratio = std::exp2(double(bitlen(diff) - bitlen(bound)));
        worst[m1] = std::max(worst[m1], ratio);
    }
}

big digits(size_t n, unsigned pattern) {
    big d(n);
    for (size_t i = 0; i < n; ++i) d[i] = pattern % 4 == 1 ? ~limb(0) : pattern % 4 == 2 ? 0 : R();
    if (pattern % 4 == 3 && n > 1) d[0] = 1;
    return d;
}

// x at k result limbs: magnitude class c (0 tiny, 1 below one, 2 a few, 3 up to the range for k), sign, length
void case_k(bool m1, int64_t k, unsigned c, bool neg, size_t n, unsigned pattern) {
    big d = digits(n, pattern);
    int64_t e;
    limb top;
    switch (c) {
    case 0: e = -int64_t(R.below(60)); top = R() >> R.below(64); break;
    case 1: e = 0; top = R() | (R.below(2) ? limb(1) << 63 : 0); break;
    case 2: e = 1; top = 1 + R.below(40); break;
    default: e = 1; top = 1 + R.below(uint64_t(44 * std::min<int64_t>(k, 64))); break;
    }
    if (!top) top = 1;
    d[n - 1] = top;
    const fx x{d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    const int64_t et = m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x);
    const int64_t leps = 64 * (et - k) + 2 + int64_t(R.below(64));
    const bool s_ok = sbn4::fp::exp_need(x, leps) <= sbn4::core::fp::exp_max_limbs ||
                      (m1 && sbn4::fp::expm1_tiny(x, leps) && sbn4::fp::expm1_need(x, leps) <= sbn4::core::fp::exp_max_limbs);
    if (!s_ok) return;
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
    for (int m1 = 0; m1 < 2; ++m1)
        for (int64_t k : ks) {
            if (slow && k > 24 && k % 4) continue;
            const unsigned reps = k <= 12 ? 160 : k <= 72 ? 20 : k <= 128 ? 3 : 1;
            for (unsigned i = 0; i < reps; ++i) {
                const size_t lens[] = {1, 2, size_t(k), size_t(k) + 2, 1 + R.below(size_t(k) + 3)};
                case_k(m1, k, i % 4, i % 3 == 1, lens[R.below(5)], unsigned(R.below(4)));
            }
            if (k <= 72 || k == 511) near_log2(m1, k);
            if ((k >= 10 && k <= 72) || k == 96 || k == 128 || k == 192 || k == 256 || k == 384 || k == 511)
                table_sums(m1, k);
        }
    shift_kernels();
    stack_and_allocation();
    std::printf("fp_exp_gate: exp %llu cases (%llu zero, worst |error| / 2^leps %.3f), expm1 %llu (%llu zero, %llu tiny, "
                "worst %.3f), %.2f s\n", (unsigned long long)cases[0], (unsigned long long)zero_results[0], worst[0],
                (unsigned long long)cases[1], (unsigned long long)zero_results[1], (unsigned long long)tiny_cases, worst[1],
                gate::seconds() - t0);
    return gate::finish("fp_exp_gate");
}
