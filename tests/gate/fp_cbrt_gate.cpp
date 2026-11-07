// SPDX-License-Identifier: LGPL-3.0-or-later
// fp cbrt (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_cbrt, docs/proofs/fp-cbrt.md): against exact
// values from the reference integer kernels, |z - cbrt(x)| < 2^leps decided exactly by (|z| + 2^leps)^3 > |x| and
// (|z| - 2^leps <= 0 or (|z| - 2^leps)^3 < |x|), z of x's sign; z normalized at k = cbrt_need limbs on grid L2 (the top
// limb nonzero), no write past need (a guard page) or below z (canaries), input unchanged, the same bits twice, no
// allocation, the stack within the entry's declared bound. Every k to 64, the 1/16-octave grid to 512; at small k every
// leading-zero count of x's top limb and every exponent residue mod 3 (the paths are chosen by P = 64 k - 64 + u, u =
// ceil(bt / 3): the fixed sizes for P <= 386, the middle-product residual from H = 12); powers of two (exact cubes of
// grid points among them), near powers, all ones, carry runs, near cubes, short and long operands, both signs; a climb
// toward the worst error; checked builds stop k > 512 (contract 03). FP_CBRT_FORCED (fp_cbrt_forced_gate.cpp): the
// seed skewed, the rare paths counted.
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
gate::rng R(0x7e151628);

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

int64_t e_top(int64_t e) { return e + 2 >= 0 ? (e + 2) / 3 : -((-(e + 2) + 2) / 3); }   // ceil(e / 3)

uint64_t cases, zero_results;
struct worst {
    double r = 0;
    int64_t k = 0;
    unsigned c = 0;
} worst_of[3];
double last_ratio;
const char *band_name[3] = {"k <= 6", "k 7..23", "k 24..512"};
unsigned band(int64_t k) { return k <= 6 ? 0 : k <= 23 ? 1 : 2; }

// One call checked exactly; last_ratio = |error| / 2^leps approximately (|z^3 - x| / (3 z^2)), for the report and the climb.
void one(const fx &x, int64_t leps, const char *what) {
    const int64_t need = sbn4::fp::cbrt_need(x, leps);
    limb *z = place(out1, need), *z2 = place(out2, need);
    const vec keep(x.d, x.d + sbn4::fp::len(x.ns));
    const fxr r = sbn4::core::fp::cbrt(z, x, leps), r2 = sbn4::core::fp::cbrt(z2, x, leps);
    const int64_t n = sbn4::fp::len(r.ns);
    const bool neg = x.ns & sbn4::fp::sign_bit;
    ++cases;
    CHECK_MSG(n >= 0 && n <= need && below_intact(z) && below_intact(z2), "cbrt %s: n %lld need %lld", what, (long long)n,
              (long long)need);
    if (n < 0 || n > need) return;
    CHECK_MSG(n == 0 ? r.e == 0 && r.ns == 0
                     : n == need && z[size_t(n - 1)] != 0 && bool(r.ns & sbn4::fp::sign_bit) == neg &&
                           r.e - n == ((leps - 2) >> 6),
              "cbrt %s: not normalized at k limbs on grid L2 with x's sign (n %lld need %lld)", what, (long long)n,
              (long long)need);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(n) * 8) == 0, "cbrt %s: not deterministic", what);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    const exact xx = of(fx{x.d, x.e, uint64_t(sbn4::fp::len(x.ns))}), zz = of(fx{z, r.e, uint64_t(n)}), eps = pow2(leps);
    const exact hi = sum(zz, eps, false), lo = sum(zz, eps, true);
    const bool above = cmp_abs(prod(prod(hi, hi), hi), xx) > 0;                                  // (|z| + eps)^3 > |x|
    const bool below = lo.m.empty() || lo.neg || cmp_abs(prod(prod(lo, lo), lo), xx) < 0;
    const unsigned c = unsigned(__builtin_clzll(x.d[sbn4::fp::len(x.ns) - 1]));
    CHECK_MSG(above && below, "cbrt %s: |error| >= 2^%lld (k %lld, n %lld, e %lld, lzcnt %u)", what, (long long)leps,
              (long long)need, (long long)sbn4::fp::len(x.ns), (long long)x.e, c);
    zero_results += n == 0;
    if (n == 0) return;
    static const limb three = 3;
    last_ratio = ratio(sum(prod(prod(zz, zz), zz), xx, true), prod(prod(zz, zz), prod(pow2(leps), of(fx{&three, 1, 1}))));
    worst &w = worst_of[band(need)];
    if (last_ratio > w.r) w = {last_ratio, need, c};
}

int64_t leps_for(int64_t e, int64_t k) {
    const int64_t rs[] = {0, 63, int64_t(R.below(64))};
    return 64 * (e_top(e) - k) + 2 + rs[R.below(3)];
}

void cbrt_case(int64_t k, size_t n, unsigned c, unsigned p, int64_t e, bool neg) {
    const unsigned bits = 64 - c;
    const limb top = p == 4 ? ~limb(0) >> c : p == 2 || p == 3 ? limb(1) << (bits - 1) : top_with(bits);
    const vec d = digits(n, top, p);
    const fx x{d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    one(x, leps_for(e, k), "shape");
}
// At k: lengths around 3k (a' has up to 3 k + 2 limbs that matter), the top limb's leading-zero counts, every exponent
// residue mod 3, the digit patterns, both signs. many: every (length, count, residue, pattern) cell; otherwise a sample.
void cbrt_k(int64_t k, bool many) {
    const size_t uk = size_t(k);
    const size_t lens[] = {1, 2, uk, uk + 1, 3 * uk - 1, 3 * uk + 2, 1 + R.below(3 * uk + 4)};
    if (many) {
        for (size_t n : lens)
            for (unsigned c = 0; c < 64; ++c)
                for (unsigned p = 0; p < 6; p += 2) {
                    const int64_t e = int64_t(R.below(40)) - 20;
                    for (int64_t de = 0; de < 3; ++de) cbrt_case(k, n, c, p, e + de, (c + de) % 2);
                }
        return;
    }
    const unsigned count = k <= 64 ? 120 : k <= 256 ? 18 : 8;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned c = i < 8 ? (i < 4 ? i : 59 + i) : unsigned(R.below(64));
        cbrt_case(k, lens[R.below(7)], c, unsigned(R.below(6)), int64_t(R.below(40)) - 20, i % 2);
    }
}

// The edges at k: x a power of two (every exponent residue, the extreme leading-zero counts: a = 1/8 exactly, the root
// on a power of two), just above one, or all ones below a power, short.
void edges_k(int64_t k) {
    for (unsigned p : {2u, 3u, 4u})
        for (unsigned c : {0u, 1u, 2u, 61u, 62u, 63u})
            for (int64_t e : {4, 5, 6}) cbrt_case(k, size_t(k) + 1, c, p, e, c % 2);
}

// x = s^3 + delta (delta -1, 0, 1 at x's lowest limb), the grid that of s: the exact root on a grid point or next to it.
void near_cube(int64_t k, unsigned reps) {
    for (unsigned rep = 0; rep < reps; ++rep) {
        const vec ds = digits(size_t(k), top_with(unsigned(1 + R.below(64))), unsigned(R.below(6)));
        vec d2(2 * size_t(k)), dx(3 * size_t(k));
        oracle::mul(d2.data(), ds.data(), ds.size(), ds.data(), ds.size());
        oracle::mul(dx.data(), d2.data(), d2.size(), ds.data(), ds.size());
        if (rep % 3 == 1) {
            for (limb &v : dx)
                if (++v != 0) break;
        } else if (rep % 3 == 2) {
            for (limb &v : dx)
                if (v-- != 0) break;
        }
        while (!dx.empty() && dx.back() == 0) dx.pop_back();
        if (dx.empty()) continue;
        const int64_t gs = int64_t(R.below(20)) - 10, e = 3 * gs + int64_t(dx.size());   // x's grid 3 gs: s on grid gs
        if (e_top(e) - gs > sbn4::core::fp::cbrt_max_limbs) continue;
        one(fx{dx.data(), e, uint64_t(dx.size()) | (rep % 2 ? sbn4::fp::sign_bit : 0)}, 64 * gs + 2 + int64_t(R.below(64)),
            "near cube");
    }
}

// Climb: bit flips in the limbs the kernel reads that do not lower |error| / 2^leps.
void climb(int64_t k, unsigned c, int64_t e, unsigned evals) {
    const size_t n = 3 * size_t(k) + 3;
    vec d = digits(n, top_with(64 - c), 0);
    const int64_t leps = 64 * (e_top(e) - k) + 2;
    double best = -1;
    for (unsigned it = 0; it < evals; ++it) {
        vec t = d;
        for (unsigned f = 1 + unsigned(R.below(3)); f-- > 0;) t[R.below(n)] ^= limb(1) << R.below(64);
        limb &top = t.back();
        if (top == 0 || unsigned(__builtin_clzll(top)) != c) top = (top & (~limb(0) >> (c + 1))) | (limb(1) << (63 - c));
        one(fx{t.data(), e, uint64_t(n)}, leps, "climb");
        if (last_ratio >= best) best = last_ratio, d = t;
    }
}

void stack_and_allocation() {
    for (int ones = 0; ones < 2; ++ones) {
        vec d = ones ? digits(1700, ~limb(0), 1) : digits(1700, top_with(61), 0);
        for (int64_t k : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(6), int64_t(7), int64_t(11), int64_t(12),
                          int64_t(23), int64_t(24), int64_t(64), int64_t(128), int64_t(182), int64_t(192), int64_t(256),
                          int64_t(400), int64_t(511), int64_t(512)}) {
            for (int64_t e : {5, 6, 7}) {
                const fx x{d.data(), e, uint64_t(3 * k + 5)};
                const int64_t leps = 64 * (e_top(e) - k) + 2;
                limb *z = out1.data();
                allocation_watch_start();
                sbn4::core::fp::cbrt(z, x, leps);
                CHECK(allocation_watch_stop() == 0);
                if (gate::asan || gate::tsan) continue;   // stack peaks: not meaningful under either sanitizer
                const size_t bound = sbn4::spec::fp_cbrt.stack_const + sbn4::core::fp::cbrt_stack_bytes(k);
                const size_t base = gate::on_guarded_stack(1 << 20, [] {});
                const size_t p = gate::on_guarded_stack(bound, [&] { sbn4::core::fp::cbrt(z, x, leps); });
                CHECK_MSG(p - base <= bound, "cbrt k %lld: stack %zu > %zu", (long long)k, p - base, bound);
                if (ones && e == 7 && (k == 6 || k == 7 || k == 64 || k == 256 || k == 512))
                    std::printf("fp_cbrt_gate: k %lld stack %zu B (bound %zu)\n", (long long)k, p - base, bound);
            }
        }
    }
#if SBN4_CHECKED
    vec d = digits(1700, top_with(61), 0);
    const fx x{d.data(), 3, 1600};
    CHECK(gate::dies([&] { sbn4::core::fp::cbrt(out1.data(), x, 64 * (1 - 513) + 2); }));   // k > 512 (contract 03)
#endif
}

std::vector<int64_t> grid() {
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 64; ++k) ks.push_back(k);
    for (int i = 97; i <= 144; ++i) {   // 1/16 octave from 64 to 512
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        if (k > ks.back()) ks.push_back(k);
    }
    for (int64_t k : {127, 128, 129, 255, 256, 257, 383, 384, 511}) ks.push_back(k);
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    return ks;
}

}  // namespace

#ifdef FP_CBRT_FORCED
// tests/gate/fp_cbrt_forced_gate.cpp: this file with cbrt.cpp linked as built with CBRT_FORCE (the seed skewed by
// sbn4_fp_cbrt_skew, the paths counted) ahead of the archive's copy: the seed's refusals, the general path's uncertified
// step and per-octave seed, a short certificate, and every fixed size, which natural inputs reach seldom or never.
extern "C" double sbn4_fp_cbrt_skew;
extern "C" long sbn4_fp_cbrt_cnt[24];
int main() {
    const double t0 = gate::seconds();
    // skews: none, 2^-44 (a short certificate), 2^-26 (an uncertified step), 1/5 and 2 (the octave seed), -1/2
    for (double skew : {0.0, 0x1p-44, 0x1p-26, 0.2, 2.0, -0.5}) {
        sbn4_fp_cbrt_skew = skew;
        for (int64_t k = 1; k <= 24; ++k)
            for (unsigned i = 0; i < 24; ++i)
                cbrt_case(k, 1 + R.below(3 * size_t(k) + 4), unsigned(R.below(64)), unsigned(R.below(6)),
                          int64_t(R.below(40)) - 20, i % 2);
        for (int64_t k : {40, 100, 257, 512}) cbrt_case(k, 3 * size_t(k) + 2, unsigned(R.below(64)), 0, 4, false);
    }
    // the general path at k <= 6 (the fixed paths refused): its stack within the bound too
    sbn4_fp_cbrt_skew = 0x1p-26;
    if (!gate::asan && !gate::tsan) {
        const vec d = digits(40, ~limb(0), 1);
        for (int64_t k = 1; k <= 7; ++k)
            for (int64_t e : {5, 6, 7}) {
                const fx x{d.data(), e, uint64_t(3 * k + 5)};
                const int64_t leps = 64 * (e_top(e) - k) + 2;
                const size_t bound = sbn4::spec::fp_cbrt.stack_const + sbn4::core::fp::cbrt_stack_bytes(k);
                const size_t base = gate::on_guarded_stack(1 << 20, [] {});
                const size_t p = gate::on_guarded_stack(bound, [&] { sbn4::core::fp::cbrt(out1.data(), x, leps); });
                CHECK_MSG(p - base <= bound, "cbrt k %lld (general): stack %zu > %zu", (long long)k, p - base, bound);
            }
    }
    sbn4_fp_cbrt_skew = 0;
    for (int64_t k = 1; k <= 12; ++k) edges_k(k);
    const long *c = sbn4_fp_cbrt_cnt;
    std::printf("fp_cbrt_forced_gate: fixed refused %ld, uncertified steps %ld, octave seeds %ld, short certificates %ld, "
                "c0 clamps %ld, over %ld, under %ld, middle residuals %ld\n", c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    std::printf("fp_cbrt_forced_gate: fixed paths (L2, NA) (0,2) %ld (0,3) %ld (0,4) %ld (2,4) %ld (3,4) %ld (3,5) %ld "
                "(3,6) %ld (4,6) %ld (4,7) %ld\n", c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15], c[16]);
    CHECK_MSG(c[0] > 0 && c[1] > 0 && c[2] > 0 && c[3] > 0 && c[6] > 0 && c[7] > 0, "a forced path was never taken");
    for (int i = 8; i <= 16; ++i) CHECK_MSG(c[i] > 0, "fixed path %d never taken", i - 8);
    std::printf("fp_cbrt_forced_gate: %llu cases, %.2f s\n", (unsigned long long)cases, gate::seconds() - t0);
    return gate::finish("fp_cbrt_forced_gate");
}
#else
// Contract 04 "边界指数": x at the format's exponent ends and next to them (fpx::edge_exponents, |e| to 2^55, every
// residue mod 3; e_top = ceil(e / 3), its floor at negative e), and at e = -1 .. -6, at k = 1, 7, 64, 300, 512 with short,
// equal and long x, both signs, against the exact value (every leps here within 2^61).
uint64_t edge_cases = 0;
void exponent_edges() {
    unsigned shape = 0;
    std::vector<int64_t> es(std::begin(edge_exponents), std::end(edge_exponents));
    for (int64_t e : {int64_t(-4), int64_t(-5), int64_t(-6), edge_max - 3, -edge_max + 3}) es.push_back(e);
    for (int64_t k : {int64_t(1), int64_t(7), int64_t(64), int64_t(300), int64_t(512)}) {
        const size_t lens[] = {1, size_t(k), 3 * size_t(k) + 2};
        for (int64_t e : es) {
            const unsigned cs[] = {0u, 63u, unsigned(R.below(64))};
            cbrt_case(k, lens[shape % 3], cs[shape % 3], (shape / 3) % 6, e, shape % 2);
            ++shape, ++edge_cases;
        }
    }
}
int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    for (int64_t k : grid()) {
        if (slow && k > 24 && k % 3) continue;
        cbrt_k(k, k <= 7 && !slow);
        edges_k(k);
        near_cube(k, k <= 64 && !slow ? 18 : 3);
    }
    const double t1 = gate::seconds();
    if (!slow)
        for (int64_t k : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 40, 100, 300, 512})
            for (unsigned c : {0u, 1u, 2u, 61u, 62u, 63u})
                for (int64_t e : {4, 5, 6})
                    if (k <= 64 || c == 0 || c == 63) climb(k, c, e, k <= 16 ? 60 : 6);
    const double t2 = gate::seconds();
    {   // k <= 0: zero; the largest k
        const vec d = digits(3, top_with(40), 0);
        const fx x{d.data(), 2, 3};
        one(x, 64 * 8, "k <= 0");
        one(x, 64 * (e_top(2) - 512) + 2, "k = 512");
    }
    stack_and_allocation();
    const double t3 = gate::seconds();
    exponent_edges();
    std::printf("fp_cbrt_gate: exponent edges (|e| to 2^55, every residue mod 3): %llu cases, %.2f s\n",
                (unsigned long long)edge_cases, gate::seconds() - t3);
    for (unsigned i = 0; i < 3; ++i)
        std::printf("fp_cbrt_gate: %s worst |error| / 2^leps %.4f (k %lld lzcnt %u)\n", band_name[i], worst_of[i].r,
                    (long long)worst_of[i].k, worst_of[i].c);
    std::printf("fp_cbrt_gate: %llu cases (%llu zero), %.2f s (grid %.2f, climb %.2f)\n", (unsigned long long)cases,
                (unsigned long long)zero_results, gate::seconds() - t0, t1 - t0, t2 - t1);
    return gate::finish("fp_cbrt_gate");
}
#endif
