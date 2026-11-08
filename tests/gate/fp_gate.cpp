// SPDX-License-Identifier: LGPL-3.0-or-later
// The fp kernels (src/core/fp/kernel.hpp, contract 04 "fp", spec/entries.json fp_*): against exact values from the reference
// integer kernels (tests/support/oracle), |result - exact| < 2^leps, the result normalized on the limb grid, bit-exact
// where the entry's exactness test holds, no write past need (a guard page), inputs unchanged, the same bits twice, no
// allocation, the stack within the entry's declared bound. add / sub: lengths on the 1/16-octave grid to 2048 limbs,
// both signs, overlapping, nested, adjacent and disjoint windows, carries through all-ones limbs, cancellation to zero
// and to a few low limbs, leps from below both grids to above both tops. mul / sqr: every k to 64, the 1/16-octave grid
// to 512 and 234 / 235 (v3-u52's table end), the high-product and full shapes, four digit patterns; checked builds stop
// a call with k > 512 (contract 03).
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
gate::rng R(0xf9a4dd01);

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
    const fxr r = op ? sbn4::core::fp::sub(z, a, b, leps) : sbn4::core::fp::add(z, a, b, leps);
    const fxr r2 = op ? sbn4::core::fp::sub(z2, a, b, leps) : sbn4::core::fp::add(z2, a, b, leps);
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
    const fxr r = sq ? sbn4::core::fp::sqr(z, a, leps) : sbn4::core::fp::mul(z, a, b, leps);
    const fxr r2 = sq ? sbn4::core::fp::sqr(z2, a, leps) : sbn4::core::fp::mul(z2, a, b, leps);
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
            sbn4::core::fp::mul(z.data(), a, b, leps);
            sbn4::core::fp::sqr(z.data(), b, 64 * (14 - k) + 2);
            CHECK(allocation_watch_stop() == 0);
            if (gate::asan || gate::tsan) continue;   // stack peaks: not meaningful under either sanitizer
            const size_t bound = sbn4::spec::fp_mul.stack_const + sbn4::core::fp::mul_stack_bytes(k);
            const size_t base = gate::on_guarded_stack(1 << 20, [] {});
            const size_t pm = gate::on_guarded_stack(bound, [&] { sbn4::core::fp::mul(z.data(), a, b, leps); });
            const size_t ps = gate::on_guarded_stack(bound, [&] { sbn4::core::fp::sqr(z.data(), b, 64 * (14 - k) + 2); });
            CHECK_MSG(pm - base <= bound && ps - base <= bound, "mul / sqr k %lld %s: stack %zu / %zu > %zu", (long long)k,
                      full ? "full" : "high", pm - base, ps - base, bound);
            if (k == 512) std::printf("fp_gate: mul k 512 %s stack %zu B, sqr %zu B, bound %zu B\n", full ? "full" : "high",
                                      pm - base, ps - base, bound);
        }
    }
#if SBN4_CHECKED
    // contract 03: a call beyond the S tier (k > 512) is stopped by the precondition, not sent into the table
    const fx a{da.data(), 300, 600}, b{db.data(), 300, 600};
    CHECK(gate::dies([&] { sbn4::core::fp::mul(z.data(), a, b, 64 * (600 - 513) + 2); }));
    CHECK(gate::dies([&] { sbn4::core::fp::sqr(z.data(), a, 64 * (600 - 513) + 2); }));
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
        sbn4::core::fp::add(z.data(), a, b, leps);
        sbn4::core::fp::sub(z.data(), a, b, leps);
    }
    CHECK(allocation_watch_stop() == 0);
    if (gate::asan || gate::tsan) return;   // stack peaks: not meaningful under either sanitizer
    const size_t base = gate::on_guarded_stack(1 << 20, [] {});
    for (int64_t leps : {int64_t(64 * 900), int64_t(64 * 2900 + 7)}) {
        const size_t add = gate::on_guarded_stack(sbn4::spec::fp_add.stack_const, [&] { sbn4::core::fp::add(z.data(), a, b, leps); });
        const size_t sub = gate::on_guarded_stack(sbn4::spec::fp_sub.stack_const, [&] { sbn4::core::fp::sub(z.data(), a, b, leps); });
        CHECK_MSG(add - base <= sbn4::spec::fp_add.stack_const && sub - base <= sbn4::spec::fp_sub.stack_const,
                  "add / sub stack %zu / %zu > %llu", add - base, sub - base, (unsigned long long)sbn4::spec::fp_add.stack_const);
    }
}

}  // namespace

// Contract 04 "边界指数": operands at the format's exponent ends and next to them (fpx::edge_exponents, |e| to 2^55), at
// k = 1, 7, 64, 300, 512 with short, equal and long operands, each against the exact value; leps on the result's scale
// where contract 04 admits it (|leps| <= 2^61; the pairs outside are counted). Products above B^(2^55) (two large
// exponents) are computed like any other: contract 04 bounds the inputs and leps; the ball layer keeps results in the
// format (ball/ball.hpp refuses before calling). add / sub: b's top 0 .. 3 limbs from a's at each end, leps at the grids
// and above the tops.
uint64_t edge_cases = 0, edge_outside = 0, edge_beyond = 0;
void exponent_edges(bool slow) {
    unsigned shape = 0;
    for (int64_t k : {int64_t(1), int64_t(7), int64_t(64), int64_t(300), int64_t(512)}) {
        const size_t uk = size_t(k);
        const size_t lens[][2] = {{uk, uk}, {1, uk + 3}, {2 * uk + 5, uk}, {uk + 1, 1}, {uk + 2, uk + 1}};
        for (int64_t ea : edge_exponents)
            for (int64_t eb : edge_exponents) {
                if (slow && shape % 3) {
                    ++shape;
                    continue;
                }
                const size_t na = lens[shape % 5][0], nb = lens[shape % 5][1];
                vec da(na), db(nb);
                fill(da.data(), na, shape);
                fill(db.data(), nb, shape + 1);
                ++shape;
                const __int128 L = __int128(64) * (ea + eb - k) + 2 + int64_t(R.below(64));
                if (!leps_admitted(L)) {
                    ++edge_outside;
                    continue;
                }
                const fx a{da.data(), ea, uint64_t(na) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
                const fx b{db.data(), eb, uint64_t(nb) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
                one_mul(false, a, b, int64_t(L), "exponent edge");
                ++edge_cases;
                edge_beyond += ea + eb - 1 > edge_max;
            }
        for (int64_t e : edge_exponents) {
            const size_t n = lens[shape++ % 5][0];
            vec d(n);
            fill(d.data(), n, shape);
            const __int128 L = __int128(64) * (2 * e - k) + 2 + int64_t(R.below(64));
            if (!leps_admitted(L)) {
                ++edge_outside;
                continue;
            }
            const fx a{d.data(), e, uint64_t(n) | (R.below(2) ? sbn4::fp::sign_bit : 0)};
            one_mul(true, a, a, int64_t(L), "exponent edge");
            ++edge_cases;
        }
        for (int64_t ea : edge_exponents) {
            const int64_t shift = int64_t(R.below(4)), eb = ea > 0 ? ea - shift : ea + shift;
            const size_t na = 1 + R.below(uk + 2), nb = 1 + R.below(uk + 2);
            vec da(na), db(nb);
            fill(da.data(), na, shape);
            fill(db.data(), nb, shape + 1);
            ++shape;
            const int64_t g = std::min(ea - int64_t(na), eb - int64_t(nb)), top = std::max(ea, eb);
            for (int64_t q : {g, g + 1, top - 1, top + 1}) {
                const __int128 L = __int128(64) * q + int64_t(R.below(64));
                if (!leps_admitted(L)) {
                    ++edge_outside;
                    continue;
                }
                for (unsigned sg = 0; sg < 4; ++sg) {
                    const fx a{da.data(), ea, uint64_t(na) | (sg & 1 ? sbn4::fp::sign_bit : 0)};
                    const fx b{db.data(), eb, uint64_t(nb) | (sg & 2 ? sbn4::fp::sign_bit : 0)};
                    one(0, a, b, int64_t(L), "exponent edge");
                    one(1, a, b, int64_t(L), "exponent edge");
                    edge_cases += 2;
                }
            }
        }
    }
}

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
    const double t2 = gate::seconds();
    exponent_edges(gate::asan || gate::tsan);
    CHECK(edge_cases > 300 && edge_beyond > 0);
    std::printf("fp_gate: exponent edges (|e| to 2^55): %llu cases (%llu products above B^(2^55)), %llu outside |leps| <= 2^61 "
                "not made, %.2f s\n", (unsigned long long)edge_cases, (unsigned long long)edge_beyond,
                (unsigned long long)edge_outside, gate::seconds() - t2);
    std::printf("fp_gate: add / sub %llu cases (%llu where the exactness test holds, %llu exact zeros), %.2f s\n",
                (unsigned long long)cases, (unsigned long long)exact_cases, (unsigned long long)zero_cases, t1 - t0);
    std::printf("fp_gate: mul / sqr %llu cases (%llu where the exactness test holds, %llu zero results), %.2f s\n",
                (unsigned long long)mul_cases, (unsigned long long)mul_exact_cases, (unsigned long long)mul_zero_results,
                gate::seconds() - t1);
    return gate::finish("fp_gate");
}
