// SPDX-License-Identifier: LGPL-3.0-or-later
// fp div / inv (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_div / fp_inv, docs/proofs/fp-div.md, fp-inv.md):
// against exact values from the reference integer kernels, |z b - a| < 2^leps |b| (a = 1 for inv), z normalized on the
// limb grid within need, no write past need (a guard page) or below z (canaries), inputs unchanged, the same bits twice,
// no allocation, the stack within the entry's declared bound. Every k to 64, the 1/16-octave grid to 512 and the routes'
// edges (inv: k 3 / 4 / 17 / 18 / 256 / 257; div: k 21 / 22), every schedule (n, u) of the IFMA side for inv and every n
// for div; every bit length of the divisor's top limb at small k (the routes branch on it), the near powers B^j (1 + t) on
// both sides, all-ones, short and long operands, a = b q +- 1, a climb; checked builds stop a call with k > 512 (contract 03).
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
gate::rng R(0x6d1f02c3);

// A top limb with bit length ld (1..64).
limb top_with(unsigned ld) { return (limb(1) << (ld - 1)) | (ld > 1 ? R() >> (65 - ld) : 0); }

// n digits: the top limb given, the rest by pattern (0 random, 1 all ones, 2 zeros: a power of two times the top,
// 3 zeros but the lowest limb (just above), 4 all ones below a power of two's top (just below the next power), 5 runs of
// zeros, all-ones and random limbs (carry and borrow chains of every length)).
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

uint64_t cases[2], zero_results[2], special_results;

// |x| / |y| as a double (both nonzero), from their top two limbs.
double ratio(const exact &x, const exact &y) {
    auto top = [](const exact &v, int64_t &e) {
        const size_t n = v.m.size();
        e = 64 * (v.g + int64_t(n) - 2);
        return double(v.m[n - 1]) * 0x1p64 + (n > 1 ? double(v.m[n - 2]) : 0.0);
    };
    int64_t ex, ey;
    const double mx = top(x, ex), my = top(y, ey);
    if (x.m.empty()) return 0.0;
    return __builtin_ldexp(mx / my, int(std::max<int64_t>(std::min<int64_t>(ex - ey, 4000), -4000)));
}
// The worst |error| / 2^leps per route band (inv: k <= 3 / 4..16 / 17..256 / 257..512; div: k <= 21 / 22..512).
struct worst {
    double r = 0;
    int64_t k = 0;
    unsigned ld = 0;
} worst_inv[4], worst_div[2];
double last_ratio;

// One call (a == nullptr: inv of b) checked against the exact quotient.
void one(const fx *a, const fx &b, int64_t leps, const char *what) {
    const bool inv = a == nullptr;
    const int64_t need = inv ? sbn4::fp::inv_need(b, leps) : sbn4::fp::div_need(*a, b, leps);
    limb *z = place(out1, need), *z2 = place(out2, need);
    const vec keep_a = inv ? vec() : vec(a->d, a->d + sbn4::fp::len(a->ns)), keep_b(b.d, b.d + sbn4::fp::len(b.ns));
    const fxr r = inv ? sbn4::core::fp::inv(z, b, leps) : sbn4::core::fp::div(z, *a, b, leps);
    const fxr r2 = inv ? sbn4::core::fp::inv(z2, b, leps) : sbn4::core::fp::div(z2, *a, b, leps);
    const int64_t n = sbn4::fp::len(r.ns);
    const char *op = inv ? "inv" : "div";
    ++cases[!inv];
    CHECK_MSG(n >= 0 && n <= need && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", op, what, (long long)n,
              (long long)need);
    if (n < 0 || n > need) return;
    CHECK_MSG(n == 0 ? r.e == 0 && r.ns == 0 : z[size_t(n - 1)] != 0, "%s %s: not normalized", op, what);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(n) * 8) == 0, "%s %s: not deterministic", op, what);
    CHECK(std::equal(keep_b.begin(), keep_b.end(), b.d) && (inv || std::equal(keep_a.begin(), keep_a.end(), a->d)));
    exact num = inv ? pow2(0) : of(*a);
    const exact bb = of(b), err = sum(prod(of(z, r), bb), num, true);
    exact bound = prod(pow2(leps), bb);
    CHECK_MSG(cmp_abs(err, bound) < 0, "%s %s: |error| >= 2^%lld (k %lld, nb %lld, top %016llx)", op, what, (long long)leps,
              (long long)need, (long long)sbn4::fp::len(b.ns), (unsigned long long)b.d[sbn4::fp::len(b.ns) - 1]);
    zero_results[!inv] += n == 0;
    last_ratio = err.m.empty() ? 0.0 : ratio(err, bound);
    const unsigned ld = unsigned(__builtin_clzll(b.d[sbn4::fp::len(b.ns) - 1]));
    worst &w = inv ? worst_inv[need <= 3 ? 0 : need <= 16 ? 1 : need <= 256 ? 2 : 3] : worst_div[need <= 21 ? 0 : 1];
    if (last_ratio > w.r) w = {last_ratio, need, ld};
    special_results += inv && n == 1 && r.e == 1 - b.e + 1;
}

// leps for k quotient limbs below e_top: 64 (e_top - k) + 2 + rr, rr in [0, 63].
int64_t leps_for(int64_t e_top, int64_t k) {
    const int64_t rs[] = {0, 63, int64_t(R.below(64))};
    return 64 * (e_top - k) + 2 + rs[R.below(3)];
}

// inv at k: divisor lengths around k, the top limb's bit lengths (all 64 where many = true), five digit patterns.
void inv_k(int64_t k, bool many) {
    const size_t uk = size_t(k);
    const size_t lens[] = {1, 2, uk > 1 ? uk - 1 : 1, uk, uk + 1, uk + 2, 2 * uk + 1, 1 + R.below(2 * uk)};
    for (size_t nb : lens) {
        const unsigned lds[] = {1, 2, 33, 58, 59, 60, 61, 62, 63, 64, unsigned(1 + R.below(64))};
        for (unsigned ld = 1; ld <= 64; ++ld) {
            if (!many && std::find(std::begin(lds), std::end(lds), ld) == std::end(lds)) continue;
            for (unsigned p = 0; p < 6; p += many ? 2 : 1) {
                const limb top = p == 4 ? ~limb(0) >> (64 - ld) : p == 2 || p == 3 ? limb(1) << (ld - 1) : top_with(ld);
                const vec d = digits(nb, top, p);
                const int64_t eb = int64_t(R.below(40)) - 20;
                const fx b{d.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
                one(nullptr, b, leps_for(1 - eb, k), "shape");
            }
        }
    }
}

// div at k: dividend and divisor lengths around k, top limbs above, equal to and below the divisor's.
void div_k(int64_t k, bool many) {
    const size_t uk = size_t(k);
    const size_t lens[][2] = {{1, 1}, {uk, uk}, {uk + 1, uk + 1}, {2 * uk + 1, uk}, {1, uk + 2}, {uk + 3, 1},
                              {1 + R.below(2 * uk), 1 + R.below(2 * uk)}, {uk > 1 ? uk - 1 : 1, 2 * uk + 1}};
    for (auto [na, nb] : lens) {
        for (unsigned rep = 0; rep < (many ? 64u : 6u); ++rep) {   // many: every bit length of b's top limb
            const unsigned lda = unsigned(1 + R.below(64)), ldb = many ? 64 - rep : rep < 4 ? 64 - rep : unsigned(1 + R.below(64));
            const unsigned pa = unsigned(R.below(6)), pb = unsigned(R.below(6));
            vec da = digits(na, top_with(lda), pa);
            const vec db = digits(nb, pb == 2 || pb == 3 ? limb(1) << (ldb - 1) : top_with(ldb), pb);
            if (rep == 5) std::copy(db.begin(), db.begin() + std::min(na, nb), da.begin() + (na - std::min(na, nb)));
            if (rep == 6) da.back() = db.back();
            if (da.back() == 0) da.back() = 1;
            const int64_t ea = int64_t(R.below(40)) - 20, eb = int64_t(R.below(40)) - 20;
            const fx a{da.data(), ea, uint64_t(na) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            const fx b{db.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            one(&a, b, leps_for(ea - eb + 1, k), "shape");
        }
    }
}

// a = b q + delta (delta -1, 0, 1 at a's lowest limb), the grid that of q: the exact quotient on a grid point or just
// next to it (the estimates' corrections).
void div_near(int64_t k, unsigned reps) {
    for (unsigned rep = 0; rep < reps; ++rep) {
        const size_t nb = 1 + R.below(size_t(k) + 2), nq = size_t(k);
        const vec db = digits(nb, top_with(unsigned(1 + R.below(64))), unsigned(R.below(6)));
        const vec dq = digits(nq, top_with(unsigned(1 + R.below(64))), unsigned(R.below(6)));
        vec da(nb + nq);
        oracle::mul(da.data(), db.data(), nb, dq.data(), nq);
        if (rep % 3 == 1) {
            for (limb &x : da)
                if (++x != 0) break;
        } else if (rep % 3 == 2) {
            for (limb &x : da)
                if (x-- != 0) break;
        }
        while (!da.empty() && da.back() == 0) da.pop_back();
        if (da.empty()) continue;
        const int64_t ea = int64_t(R.below(40)) - 20, eb = int64_t(R.below(40)) - 20;
        const int64_t L2 = (ea - int64_t(da.size())) - (eb - int64_t(nb));
        if (ea - eb + 1 - L2 > sbn4::core::fp::div_max_limbs) continue;
        const fx a{da.data(), ea, uint64_t(da.size()) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
        const fx b{db.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
        one(&a, b, 64 * L2 + 2 + int64_t(R.below(64)), "near exact");
    }
}

// Climb: from a random operand at (k, ld), bit flips in the limbs the kernel reads that do not lower |error| / 2^leps
// (the research gates' climb), toward the bound the derivation allows.
void climb(bool inv, int64_t k, unsigned ld, unsigned evals) {
    const size_t nb = size_t(k) + 3, na = size_t(k) + 2;
    vec db = digits(nb, top_with(64 - ld), 0), da = digits(na, top_with(unsigned(1 + R.below(64))), 0);
    const int64_t eb = 3, ea = 5, leps = inv ? 64 * (1 - eb - k) + 2 : 64 * (ea - eb + 1 - k) + 2;
    double best = -1;
    for (unsigned it = 0; it < evals; ++it) {
        vec tb = db, ta = da;
        for (unsigned f = 1 + unsigned(R.below(3)); f-- > 0;) {
            const bool on_a = !inv && R.below(2);
            vec &v = on_a ? ta : tb;
            limb &x = v[R.below(v.size())];
            x ^= limb(1) << R.below(64);
        }
        limb &t = tb.back();
        if (unsigned(__builtin_clzll(t | 1)) != ld || t == 0) t = (t & (~limb(0) >> (ld + 1))) | (limb(1) << (63 - ld));
        if (ta.back() == 0) ta.back() = 1;
        const fx b{tb.data(), eb, nb}, a{ta.data(), ea, na};
        one(inv ? nullptr : &a, b, leps, "climb");
        if (last_ratio >= best) best = last_ratio, db = tb, da = ta;
    }
}

// Every schedule of the IFMA side: T = 64 k - 64 + ld, n = ceil((T + 1) / 52), sh = 52 n - T, u = [sh >= 4] (inv_ifma.cpp,
// inv_sched.hpp: the chain of levels, and with it every level shape and Karatsuba entry the engine takes, is a function of
// (n, u)); div's Karp-Markstein runs the reciprocal's chain at h = floor(n / 2) + 1 and one quotient level of its own: every
// n once more for div.
void every_nu() {
    for (int64_t n = 20; n <= 631; ++n)
        for (int u = 0; u < 3; ++u) {
            const int64_t T = u == 1 ? 52 * n - 4 - int64_t(R.below(49)) : 52 * n - 1 - int64_t(R.below(u == 0 ? 3 : 52));
            const int64_t k = T / 64 + 1;
            const unsigned ld = unsigned(T % 64);
            if (k < 17 || k > sbn4::core::fp::div_max_limbs || (u == 2 && k < 22)) continue;
            const size_t nb = size_t(k) + 1 + R.below(3);
            const vec db = digits(nb, (limb(1) << (63 - ld)) | (R() >> (ld + 1)), unsigned(R.below(6)));
            const int64_t eb = int64_t(R.below(40)) - 20;
            const fx b{db.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            if (u < 2) {
                one(nullptr, b, leps_for(1 - eb, k), "schedule");
                continue;
            }
            const size_t na = size_t(k) + 1 + R.below(3);
            const vec da = digits(na, top_with(unsigned(1 + R.below(64))), unsigned(R.below(6)));
            const int64_t ea = int64_t(R.below(40)) - 20;
            const fx a{da.data(), ea, uint64_t(na)};
            one(&a, b, leps_for(ea - eb + 1, k), "schedule");
        }
}

// The machine stack at every route's ends against the entry's declared bound; no allocation.
void stack_and_allocation() {
    vec da = digits(1100, top_with(64), 0), db = digits(1100, top_with(61), 0);
    for (int64_t k : {int64_t(1), int64_t(3), int64_t(4), int64_t(17), int64_t(18), int64_t(21), int64_t(22), int64_t(100),
                      int64_t(256), int64_t(257), int64_t(512)}) {
        const fx a{da.data(), 9, uint64_t(k) + 5}, b{db.data(), 4, uint64_t(k) + 7};
        const int64_t li = 64 * (1 - 4 - k) + 2, ld = 64 * (9 - 4 + 1 - k) + 2;
        limb *z = out1.data();
        allocation_watch_start();
        sbn4::core::fp::inv(z, b, li);
        sbn4::core::fp::div(z, a, b, ld);
        CHECK(allocation_watch_stop() == 0);
        if (gate::asan || gate::tsan) continue;   // stack peaks: not meaningful under either sanitizer
        const size_t bi = sbn4::spec::fp_inv.stack_const + sbn4::core::fp::inv_stack_bytes(k);
        const size_t bd = sbn4::spec::fp_div.stack_const + sbn4::core::fp::div_stack_bytes(k);
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        const size_t pi = gate::on_guarded_stack(bi, [&] { sbn4::core::fp::inv(z, b, li); });
        const size_t pd = gate::on_guarded_stack(bd, [&] { sbn4::core::fp::div(z, a, b, ld); });
        CHECK_MSG(pi - base <= bi && pd - base <= bd, "k %lld: stack inv %zu > %zu or div %zu > %zu", (long long)k, pi - base,
                  bi, pd - base, bd);
        if (k == 17 || k == 21 || k == 512)
            std::printf("fp_div_gate: k %lld stack inv %zu B (bound %zu), div %zu B (bound %zu)\n", (long long)k, pi - base, bi,
                        pd - base, bd);
    }
#if SBN4_CHECKED
    // contract 03: a call beyond the S tier (k > 512) is stopped by the precondition
    const fx b{db.data(), 0, 600}, a{da.data(), 0, 600};
    CHECK(gate::dies([&] { sbn4::core::fp::inv(out1.data(), b, 64 * (1 - 513) + 2); }));
    CHECK(gate::dies([&] { sbn4::core::fp::div(out1.data(), a, b, 64 * (1 - 513) + 2); }));
#endif
}

}  // namespace

// Contract 04 "边界指数": the divisor (and dividend) at the format's exponent ends and next to them (fpx::edge_exponents,
// |e| to 2^55; inv's e_top = 1 - eb, div's ea - eb + 1), at k = 1, 7, 64, 300, 512 with short, equal and long operands,
// against the exact value; leps on the result's scale where contract 04 admits it (|leps| <= 2^61; the rest counted).
uint64_t edge_cases = 0, edge_outside = 0, edge_beyond = 0;
void exponent_edges(bool slow) {
    unsigned shape = 0;
    for (int64_t k : {int64_t(1), int64_t(7), int64_t(64), int64_t(300), int64_t(512)}) {
        const size_t uk = size_t(k);
        for (int64_t eb : edge_exponents) {
            const size_t lens[] = {1, uk, 2 * uk + 1, uk + 2};
            const size_t nb = lens[shape % 4];
            const vec d = digits(nb, top_with(unsigned(1 + R.below(64))), shape++ % 6);
            const __int128 L = __int128(64) * (1 - eb - k) + 2 + int64_t(R.below(64));
            if (!leps_admitted(L)) {
                ++edge_outside;
                continue;
            }
            const fx b{d.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            one(nullptr, b, int64_t(L), "exponent edge");
            ++edge_cases;
            edge_beyond += 1 - eb > edge_max;
        }
        const size_t lens[][2] = {{uk, uk}, {1, uk + 2}, {2 * uk + 1, uk}, {uk + 3, 1}, {1, 1}};
        for (int64_t ea : edge_exponents)
            for (int64_t eb : edge_exponents) {
                if (slow && shape % 3) {
                    ++shape;
                    continue;
                }
                const size_t na = lens[shape % 5][0], nb = lens[shape % 5][1];
                const vec da = digits(na, top_with(unsigned(1 + R.below(64))), shape % 6);
                const vec db = digits(nb, top_with(unsigned(1 + R.below(64))), (shape + 1) % 6);
                ++shape;
                const __int128 L = __int128(64) * (ea - eb + 1 - k) + 2 + int64_t(R.below(64));
                if (!leps_admitted(L)) {
                    ++edge_outside;
                    continue;
                }
                const fx a{da.data(), ea, uint64_t(na) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
                const fx b{db.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
                one(&a, b, int64_t(L), "exponent edge");
                ++edge_cases;
                edge_beyond += ea - eb > edge_max || ea - eb < -edge_max;
            }
    }
    (void)slow;
}

int main() {
    const double t0 = gate::seconds();
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 64; ++k) ks.push_back(k);
    for (int i = 97; i <= 144; ++i) {   // 1/16 octave from 64 to 512
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        if (k > ks.back()) ks.push_back(k);
    }
    for (int64_t k : {255, 256, 257, 511}) ks.push_back(k);
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    const bool slow = gate::asan || gate::tsan;
    for (int64_t k : ks) {
        if (slow && k > 24 && k % 3) continue;
        inv_k(k, k <= 24 && !slow);
        div_k(k, k <= 24 && !slow);
        div_near(k, k <= 24 && !slow ? 96 : 12);
    }
    // k <= 0: zero results; leps far below: the largest k
    {
        const vec d = digits(3, top_with(40), 0);
        const fx b{d.data(), 2, 3};
        one(nullptr, b, 64 * 8, "k <= 0");
        one(&b, b, 64 * 8, "k <= 0");
        one(nullptr, b, 64 * (1 - 2 - 512) + 2, "k = 512");
        one(&b, b, 64 * (1 - 512) + 2, "k = 512");
    }
    if (!slow) every_nu();
    if (!slow) {
        for (int64_t k : {4, 5, 6, 8, 12, 16, 17, 24, 64, 200, 300, 512})
            for (unsigned ld : {0u, 1u, 2u, 3u, 58u, 60u, 61u, 62u, 63u}) climb(true, k, ld, k <= 24 ? 400 : 24);
        for (int64_t k : {2, 3, 6, 12, 21, 22, 40, 300, 512})
            for (unsigned ld : {0u, 1u, 62u, 63u}) climb(false, k, ld, k <= 24 ? 400 : 24);
    }
    stack_and_allocation();
    const double t1 = gate::seconds();
    exponent_edges(slow);
    CHECK(edge_cases > 300 && edge_beyond > 0);
    std::printf("fp_div_gate: exponent edges (|e| to 2^55): %llu cases (%llu results beyond B^(+-2^55)), %llu outside |leps| "
                "<= 2^61 not made, %.2f s\n", (unsigned long long)edge_cases, (unsigned long long)edge_beyond,
                (unsigned long long)edge_outside, gate::seconds() - t1);
    for (unsigned i = 0; i < 4; ++i)
        std::printf("fp_div_gate: inv %s worst |error| / 2^leps %.4f (k %lld ld %u)\n", (const char *[]){"k <= 3", "k 4..16", "k 17..256", "k 257..512"}[i],
                    worst_inv[i].r, (long long)worst_inv[i].k, worst_inv[i].ld);
    for (unsigned i = 0; i < 2; ++i)
        std::printf("fp_div_gate: div %s worst |error| / 2^leps %.4f (k %lld ld %u)\n", i ? "k 22..512" : "k <= 21", worst_div[i].r,
                    (long long)worst_div[i].k, worst_div[i].ld);
    std::printf("fp_div_gate: inv %llu cases (%llu zero, %llu one limb above e_top), div %llu cases (%llu zero), %.2f s\n",
                (unsigned long long)cases[0], (unsigned long long)zero_results[0], (unsigned long long)special_results,
                (unsigned long long)cases[1], (unsigned long long)zero_results[1], gate::seconds() - t0);
    return gate::finish("fp_div_gate");
}
