// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp kernels (src/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_*): against exact values from the reference
// integer kernels (tests/support/oracle), |result - exact| < 2^leps, the result normalized on the limb grid, bit-exact
// where the entry's exactness test holds, no write past need (a guard page), inputs unchanged, the same bits twice, no
// allocation, the stack within the entry's declared bound. add / sub: lengths on the 1/16-octave grid to 2048 limbs,
// both signs, overlapping, nested, adjacent and disjoint windows, carries through all-ones limbs, cancellation to zero
// and to a few low limbs, leps from below both grids to above both tops.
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
    std::printf("fp_gate: add / sub %llu cases (%llu where the exactness test holds, %llu exact zeros), %.2f s\n",
                (unsigned long long)cases, (unsigned long long)exact_cases, (unsigned long long)zero_cases,
                gate::seconds() - t0);
    return gate::finish("fp_gate");
}
