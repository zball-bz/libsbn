// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp kernels (src/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_*): against exact values from the reference
// integer kernels (tests/support/oracle), |result - exact| < 2^leps, the result normalized on the limb grid, bit-exact
// where the entry's exactness test holds, no write past need (a guard page), inputs unchanged, the same bits twice, no
// allocation, the stack within the entry's declared bound. add / sub: lengths on the 1/16-octave grid to 2048 limbs,
// both signs, overlapping, nested, adjacent and disjoint windows, carries through all-ones limbs, cancellation to zero
// and to a few low limbs, leps from below both grids to above both tops. mul / sqr: every k to 64, the 1/16-octave grid
// to 512 and 234 / 235 (v3-u52's table end), the high-product and full shapes, four digit patterns; checked builds stop
// a call with k > 512 (contract 03).
#include "fp/kernel.hpp"
#include "gen/entries.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using vec = std::vector<limb>;
gate::rng R(0xf9a4dd01);

// A signed exact value: (-1)^neg * sum m[i] 2^(64 (g + i)), m without leading zero limbs (empty: zero).
struct exact {
    vec m;
    int64_t g = 0;
    bool neg = false;
};
exact of(const fx &x) {
    exact v;
    v.m.assign(x.d, x.d + sbn4::fp::len(x.ns));
    v.g = x.e - int64_t(v.m.size());
    v.neg = (x.ns >> 63) != 0;
    return v;
}
exact of(const limb *z, const fxr &r) { return of(fx{z, r.e, r.ns}); }
void strip(exact &v) {
    while (!v.m.empty() && v.m.back() == 0) v.m.pop_back();
    if (v.m.empty()) v.neg = false;
}
// The magnitude on [g, g + n) limbs.
vec on(const exact &v, int64_t g, size_t n) {
    vec out(n, 0);
    for (size_t i = 0; i < v.m.size(); ++i) {
        const int64_t at = v.g + int64_t(i) - g;
        if (at >= 0 && size_t(at) < n) out[size_t(at)] = v.m[i];
    }
    return out;
}
// x + (negate_y ? -y : y), exact.
exact sum(const exact &x, const exact &y, bool negate_y) {
    const bool yneg = y.neg != negate_y;
    if (x.m.empty()) {
        exact r = y;
        r.neg = yneg;
        strip(r);
        return r;
    }
    if (y.m.empty()) return x;
    const int64_t g = std::min(x.g, y.g), top = std::max(x.g + int64_t(x.m.size()), y.g + int64_t(y.m.size()));
    const size_t n = size_t(top - g) + 1;
    vec a = on(x, g, n), b = on(y, g, n);
    exact r;
    r.g = g;
    r.m.assign(n, 0);
    if (x.neg == yneg) {
        oracle::add_n(r.m.data(), a.data(), b.data(), n, 0);
        r.neg = x.neg;
    } else {
        size_t k = n;
        while (k > 0 && a[k - 1] == b[k - 1]) --k;
        const bool abig = k > 0 && a[k - 1] > b[k - 1];
        if (abig) oracle::sub_n(r.m.data(), a.data(), b.data(), n, 0);
        else oracle::sub_n(r.m.data(), b.data(), a.data(), n, 0);
        r.neg = abig ? x.neg : yneg;
    }
    strip(r);
    return r;
}
// |v| < 2^leps.
bool below(const exact &v, int64_t leps) {
    if (v.m.empty()) return true;
    const int64_t bits = 64 * int64_t(v.m.size()) - __builtin_clzll(v.m.back());
    return bits + 64 * v.g <= leps;
}

// Operand digits: random, all ones (carry chains), sparse, or random with a fixed top limb.
void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 4) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = (i % 5 == 0) ? R() : 0; break;
        default: p[i] = R() >> R.below(64); break;
        }
    }
    if (p[n - 1] == 0) p[n - 1] = 1;
}

uint64_t cases = 0, exact_cases = 0, zero_cases = 0;

// The outputs: z[0 .. need) at the end of a buffer that abuts a guard page (a write past need faults), four canary
// limbs below z checked after every call.
constexpr size_t out_cap = 3 * 4096 + 64;
gate::guarded<limb> out1(out_cap), out2(out_cap);
constexpr limb canary = 0x5ca1ab1e0ddba11ull;
limb *place(gate::guarded<limb> &g, int64_t need) {
    limb *z = g.data() + out_cap - size_t(need);
    for (int i = 1; i <= 4; ++i) z[-i] = canary;
    return z;
}
bool below_intact(const limb *z) { return z[-1] == canary && z[-2] == canary && z[-3] == canary && z[-4] == canary; }

// One call of op (0 add, 1 sub) checked against the exact value.
void one(int op, const fx &a, const fx &b, int64_t leps, const char *what) {
    const int64_t need = std::max<int64_t>(sbn4::fp::addsub_need(a, b, leps), 0);
    limb *z = place(out1, need), *z2 = place(out2, need);
    const vec keep_a(a.d, a.d + sbn4::fp::len(a.ns)), keep_b(b.d, b.d + sbn4::fp::len(b.ns));
    const fxr r = op ? sbn4::fp::sub(z, a, b, leps) : sbn4::fp::add(z, a, b, leps);
    const fxr r2 = op ? sbn4::fp::sub(z2, a, b, leps) : sbn4::fp::add(z2, a, b, leps);
    const int64_t n = sbn4::fp::len(r.ns);
    ++cases;
    CHECK_MSG(n >= 0 && n <= need && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", op ? "sub" : "add",
              what, (long long)n, (long long)need);
    if (n < 0 || n > need) return;
    CHECK_MSG(n == 0 ? r.e == 0 && r.ns == 0 : z[size_t(n - 1)] != 0, "%s %s: not normalized", op ? "sub" : "add", what);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(n) * 8) == 0, "%s %s: not deterministic",
              op ? "sub" : "add", what);
    CHECK(std::equal(keep_a.begin(), keep_a.end(), a.d) && std::equal(keep_b.begin(), keep_b.end(), b.d));
    const exact want = sum(of(a), of(b), op != 0);
    const exact got = of(z, r), err = sum(got, want, true);
    CHECK_MSG(below(err, leps), "%s %s: |error| >= 2^%lld", op ? "sub" : "add", what, (long long)leps);
    if (want.m.empty()) ++zero_cases;
    if (sbn4::fp::addsub_exact(a, b, leps)) {
        ++exact_cases;
        CHECK_MSG(err.m.empty(), "%s %s: exact test holds but the result differs", op ? "sub" : "add", what);
    }
}

// a, b with na, nb limbs, b's top offset by shift limbs from a's, the signs, leps at a few positions from below both
// grids to above both tops.
void shapes(size_t na, size_t nb, int64_t shift, unsigned pattern) {
    vec da(na), db(nb);
    fill(da.data(), na, pattern);
    fill(db.data(), nb, pattern + 1);
    const int64_t ea = int64_t(R.below(64)) - 32, eb = ea + shift;
    for (unsigned s = 0; s < 4; ++s) {
        const fx a{da.data(), ea, uint64_t(na) | (s & 1 ? sbn4::fp::sign_bit : 0)};
        const fx b{db.data(), eb, uint64_t(nb) | (s & 2 ? sbn4::fp::sign_bit : 0)};
        const int64_t g = std::min(ea - int64_t(na), eb - int64_t(nb)), top = std::max(ea, eb);
        const int64_t qs[] = {g - 2, g, g + 1, g + int64_t(R.below(uint64_t(top - g + 1))), top, top + 2};
        const int64_t rs[] = {0, 1, 63, int64_t(R.below(64))};
        for (int64_t q : qs) {
            const int64_t leps = 64 * q + rs[R.below(4)];
            one(0, a, b, leps, "shape");
            one(1, a, b, leps, "shape");
        }
    }
}

uint64_t mul_cases = 0, mul_exact_cases = 0, mul_zero_results = 0;

// One mul (sq: sqr of a) checked against the exact product.
void one_mul(bool sq, const fx &a, const fx &b, int64_t leps, const char *what) {
    const int64_t need = std::max<int64_t>(sbn4::fp::mul_need(a, sq ? a : b, leps), 0);
    limb *z = place(out1, need), *z2 = place(out2, need);
    const vec keep_a(a.d, a.d + sbn4::fp::len(a.ns)), keep_b(b.d, b.d + sbn4::fp::len(b.ns));
    const fxr r = sq ? sbn4::fp::sqr(z, a, leps) : sbn4::fp::mul(z, a, b, leps);
    const fxr r2 = sq ? sbn4::fp::sqr(z2, a, leps) : sbn4::fp::mul(z2, a, b, leps);
    const int64_t n = sbn4::fp::len(r.ns);
    ++mul_cases;
    const char *op = sq ? "sqr" : "mul";
    CHECK_MSG(n >= 0 && n <= need && below_intact(z) && below_intact(z2), "%s %s: n %lld need %lld", op, what, (long long)n,
              (long long)need);
    if (n < 0 || n > need) return;
    CHECK_MSG(n == 0 ? r.e == 0 && r.ns == 0 : z[size_t(n - 1)] != 0, "%s %s: not normalized", op, what);
    CHECK_MSG(r.e == r2.e && r.ns == r2.ns && std::memcmp(z, z2, size_t(n) * 8) == 0, "%s %s: not deterministic", op, what);
    CHECK(std::equal(keep_a.begin(), keep_a.end(), a.d) && std::equal(keep_b.begin(), keep_b.end(), b.d));
    const fx &y = sq ? a : b;
    const size_t na = size_t(sbn4::fp::len(a.ns)), ny = size_t(sbn4::fp::len(y.ns));
    exact want;
    want.m.assign(na + ny, 0);
    oracle::mul(want.m.data(), a.d, na, y.d, ny);
    want.g = (a.e - int64_t(na)) + (y.e - int64_t(ny));
    want.neg = ((a.ns ^ y.ns) >> 63) != 0;
    strip(want);
    const exact got = of(z, r), err = sum(got, want, true);
    CHECK_MSG(below(err, leps), "%s %s: |error| >= 2^%lld (k %lld)", op, what, (long long)leps,
              (long long)sbn4::fp::mul_shape(a, y, leps).k);
    mul_zero_results += n == 0;
    if (sbn4::fp::mul_exact(a, y, leps)) {
        ++mul_exact_cases;
        CHECK_MSG(err.m.empty(), "%s %s: exact test holds but the result differs", op, what);
    }
}

// k result limbs: a, b of na, nb limbs, leps = 64 L2 + 2 + rr with L2 = ea + eb - k.
void mul_shapes(int64_t k, unsigned pattern, unsigned shapes) {
    const size_t uk = size_t(k);
    const size_t lens[][2] = {{uk, uk}, {uk + 1, uk + R.below(uk + 1)}, {uk + R.below(2 * uk + 1), uk},   // high product
                              {uk - 1 > 0 ? uk - 1 : 1, uk + 3}, {1 + R.below(uk), 1 + R.below(uk)},           // full
                              {1, uk + R.below(4)}, {uk + R.below(2), 1}};
    for (unsigned s = 0; s < shapes && s < 7; ++s) {
        const size_t na = std::max<size_t>(lens[s][0], 1), nb = std::max<size_t>(lens[s][1], 1);
        vec da(na), db(nb);
        fill(da.data(), na, pattern);
        fill(db.data(), nb, pattern + 1);
        const int64_t ea = int64_t(R.below(40)) - 20, eb = int64_t(R.below(40)) - 20, L2 = ea + eb - k;
        const int64_t leps = 64 * L2 + 2 + int64_t(R.below(64));
        const uint64_t sa = R.below(2) ? sbn4::fp::sign_bit : 0, sb = R.below(2) ? sbn4::fp::sign_bit : 0;
        const fx a{da.data(), ea, uint64_t(na) | sa}, b{db.data(), eb, uint64_t(nb) | sb};
        one_mul(false, a, b, leps, "shape");
        const fx b2{db.data(), eb, uint64_t(nb) | sb};
        one_mul(true, b2, b2, 64 * (2 * eb - k) + 2 + int64_t(R.below(64)), "shape");
        (void)b2;
    }
}

// Cancellation: b = a with its low limbs changed (or equal), opposite effective signs.
void cancel(size_t n, unsigned pattern) {
    vec da(n), db(n);
    fill(da.data(), n, pattern);
    db = da;
    const size_t low = R.below(n + 1);
    for (size_t i = 0; i < low; ++i) db[i] = R();
    if (db[n - 1] == 0) db[n - 1] = 1;
    const int64_t e = int64_t(R.below(16));
    const fx a{da.data(), e, uint64_t(n)}, b{db.data(), e, uint64_t(n)};
    for (int64_t q : {e - int64_t(n) - 1, e - int64_t(n), e - int64_t(n) + int64_t(low), e})
        for (int64_t rr : {int64_t(0), int64_t(63)}) one(1, a, b, 64 * q + rr, "cancel");
}

void mul_stack() {
    vec da(1100), db(1100);
    fill(da.data(), da.size(), 1);
    fill(db.data(), db.size(), 0);
    vec z(2200);
    for (int64_t k : {int64_t(1), int64_t(4), int64_t(14), int64_t(15), int64_t(20), int64_t(21), int64_t(234), int64_t(235), int64_t(512)}) {
        for (int full = 0; full < 2; ++full) {
            const size_t na = full ? size_t(k > 1 ? k - 1 : 1) : size_t(k) + 7, nb = size_t(k) + 9;
            const fx a{da.data(), 5, uint64_t(na)}, b{db.data(), 7, uint64_t(nb)};
            const int64_t leps = 64 * (12 - k) + 2;
            allocation_watch_start();
            sbn4::fp::mul(z.data(), a, b, leps);
            sbn4::fp::sqr(z.data(), b, 64 * (14 - k) + 2);
            CHECK(allocation_watch_stop() == 0);
            if (gate::asan) continue;
            const size_t bound = sbn4::spec::fp_mul.stack_const + sbn4::fp::mul_stack_bytes(k);
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t pm = gate::on_guarded_stack(bound, [&] { sbn4::fp::mul(z.data(), a, b, leps); });
            const size_t ps = gate::on_guarded_stack(bound, [&] { sbn4::fp::sqr(z.data(), b, 64 * (14 - k) + 2); });
            CHECK_MSG(pm - base <= bound && ps - base <= bound, "mul / sqr k %lld %s: stack %zu / %zu > %zu", (long long)k,
                      full ? "full" : "high", pm - base, ps - base, bound);
            if (k == 512) std::printf("fp_gate: mul k 512 %s stack %zu B, sqr %zu B, bound %zu B\n", full ? "full" : "high",
                                      pm - base, ps - base, bound);
        }
    }
#if SBN4_CHECKED
    // contract 03: a call beyond the S tier (k > 512) is stopped by the precondition, not sent into the table
    const fx a{da.data(), 300, 600}, b{db.data(), 300, 600};
    CHECK(gate::dies([&] { sbn4::fp::mul(z.data(), a, b, 64 * (600 - 513) + 2); }));
    CHECK(gate::dies([&] { sbn4::fp::sqr(z.data(), a, 64 * (600 - 513) + 2); }));
#endif
}

void stack_and_allocation() {
    vec da(2048), db(2048);
    fill(da.data(), 2048, 0);
    fill(db.data(), 2048, 1);
    const fx a{da.data(), 3000, 2048}, b{db.data(), 2500, 2048 | sbn4::fp::sign_bit};
    vec z(8192);
    allocation_watch_start();
    for (int64_t leps : {int64_t(64 * 900), int64_t(64 * 2000), int64_t(64 * 2900 + 7)}) {
        sbn4::fp::add(z.data(), a, b, leps);
        sbn4::fp::sub(z.data(), a, b, leps);
    }
    CHECK(allocation_watch_stop() == 0);
    if (gate::asan) return;
    const size_t base = gate::on_guarded_stack(1 << 20, [] {});
    for (int64_t leps : {int64_t(64 * 900), int64_t(64 * 2900 + 7)}) {
        const size_t add = gate::on_guarded_stack(sbn4::spec::fp_add.stack_const, [&] { sbn4::fp::add(z.data(), a, b, leps); });
        const size_t sub = gate::on_guarded_stack(sbn4::spec::fp_sub.stack_const, [&] { sbn4::fp::sub(z.data(), a, b, leps); });
        CHECK_MSG(add - base <= sbn4::spec::fp_add.stack_const && sub - base <= sbn4::spec::fp_sub.stack_const,
                  "add / sub stack %zu / %zu > %llu", add - base, sub - base, (unsigned long long)sbn4::spec::fp_add.stack_const);
    }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    // The entries name their exactness tests (bounds as data): the tests this gate checks against.
    CHECK(std::strcmp(sbn4::spec::fp_add.fp_exact, "sbn4::fp::addsub_exact") == 0 &&
          std::strcmp(sbn4::spec::fp_sub.fp_exact, "sbn4::fp::addsub_exact") == 0);
    std::vector<size_t> lengths;
    for (size_t n = 1; n <= 16; ++n) lengths.push_back(n);
    for (int i = 65; i <= 176; ++i) {   // 1/16 octave from 17 to 2048
        const size_t n = size_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        if (n > 16 && n <= 2048 && n != lengths.back()) lengths.push_back(n);
    }
    const unsigned stride = gate::asan || gate::tsan ? 5 : 1;
    unsigned pattern = 0;
    for (size_t i = 0; i < lengths.size(); i += 2 * stride)
        for (size_t j = 0; j < lengths.size(); j += 4 * stride) {
            const size_t na = lengths[i], nb = lengths[j];
            // overlapping and nested (shift within the longer one), adjacent, disjoint, far apart
            const int64_t span = int64_t(na + nb);
            for (int64_t shift : {int64_t(0), int64_t(R.below(uint64_t(span))) - int64_t(na), -int64_t(na), int64_t(nb),
                                  -span - 3, span + 3})
                shapes(na, nb, shift, pattern++);
        }
    for (size_t n : lengths)
        for (unsigned p = 0; p < 4; ++p) cancel(n, p);
    stack_and_allocation();
    const double t1 = gate::seconds();
    CHECK(std::strcmp(sbn4::spec::fp_mul.fp_exact, "sbn4::fp::mul_exact") == 0 &&
          std::strcmp(sbn4::spec::fp_sqr.fp_exact, "sbn4::fp::mul_exact") == 0);
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 64; ++k) ks.push_back(k);
    for (int i = 97; i <= 144; ++i) {   // 1/16 octave from 64 to 512
        const int64_t k = int64_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        if (k > ks.back()) ks.push_back(k);
    }
    ks.push_back(234);
    ks.push_back(235);
    std::sort(ks.begin(), ks.end());
    for (int64_t k : ks) {
        const bool slow = gate::asan || gate::tsan;
        for (unsigned rep = 0; rep < (slow ? 1u : 3u); ++rep)
            for (unsigned p = 0; p < 4; p += slow ? 3 : 1) mul_shapes(k, p + 4 * rep, slow ? 3 : 7);
    }
    mul_stack();
    std::printf("fp_gate: add / sub %llu cases (%llu where the exactness test holds, %llu exact zeros), %.2f s\n",
                (unsigned long long)cases, (unsigned long long)exact_cases, (unsigned long long)zero_cases, t1 - t0);
    std::printf("fp_gate: mul / sqr %llu cases (%llu where the exactness test holds, %llu zero results), %.2f s\n",
                (unsigned long long)mul_cases, (unsigned long long)mul_exact_cases, (unsigned long long)mul_zero_results,
                gate::seconds() - t1);
    return gate::finish("fp_gate");
}
