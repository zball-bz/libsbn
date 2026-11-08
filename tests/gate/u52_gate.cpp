// SPDX-License-Identifier: LGPL-3.0-or-later
// S-tier u52 products (contract 03): exact against the independent reference over the
// whole declared range (every shape up to 120 limbs, squares to 300, random shapes and
// the algorithm boundaries to 2048), guarded outputs, unchanged inputs, no allocation,
// and the measured stack peak within u52_scratch_bytes + the declared constant.
#include "core/u52/u52.hpp"
#include "gen/entries.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
gate::rng R(0x5eed0052);
uint64_t prime_state = 52;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 5) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = (i % 7 == 0) ? R() : 0; break;
        case 3: p[i] = R() >> R.below(64); break;
        default: p[i] = ~limb(0) - (R() & 0xff); break;
        }
    }
    if (n && pattern % 5 != 2) p[n - 1] |= limb(1) << 63;   // normalized, like the bench inputs
}

void product(size_t an, size_t bn, unsigned pattern, bool square) {
    vec a(an), b(square ? 0 : bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    if (square) bn = an;
    const vec keep_a = a, keep_b = b;
    gate::guarded<limb> r(an + bn);
    sbn4::core::mul_u52(r.data(), a.data(), an, bp, bn);
    bool ok;
    if (an * bn <= 300 * 300) {
        vec ref(an + bn);
        oracle::mul(ref.data(), a.data(), an, bp, bn);
        ok = std::memcmp(r.data(), ref.data(), (an + bn) * 8) == 0;
    } else {
        ok = oracle::product_matches(a.data(), an, bp, bn, r.data(), an + bn, 2, prime_state);
    }
    CHECK_MSG(ok, "%s %zu x %zu pattern %u", square ? "sqr" : "mul", an, bn, pattern);
    CHECK(a == keep_a && b == keep_b && r.intact());
}

size_t stack_bound(size_t an, size_t bn) {
    return sbn4::spec::mul_u52.stack_const + sbn4::core::u52_scratch_bytes(an, bn);
}

void stack_and_allocation() {
    const size_t shapes[][2] = {{1, 1}, {16, 16}, {91, 91}, {92, 92}, {300, 300}, {572, 572}, {573, 573},
                                {2048, 2048}, {2048, 600}, {2048, 1}, {1000, 333}, {1500, 1499}};
    vec a(2048), b(2048), r(4096);
    fill(a.data(), 2048, 0);
    fill(b.data(), 2048, 0);
    for (const auto &s : shapes) {
        allocation_watch_start();
        sbn4::core::mul_u52(r.data(), a.data(), s[0], b.data(), s[1]);
        sbn4::core::mul_u52(r.data(), a.data(), s[0], a.data(), s[0]);
        CHECK(allocation_watch_stop() == 0);
        if (gate::asan) continue;
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        const size_t peak = gate::on_guarded_stack(stack_bound(s[0], s[1]),
                                                  [&] { sbn4::core::mul_u52(r.data(), a.data(), s[0], b.data(), s[1]); });
        const size_t speak = gate::on_guarded_stack(stack_bound(s[0], s[0]),
                                                   [&] { sbn4::core::mul_u52(r.data(), a.data(), s[0], a.data(), s[0]); });
        CHECK_MSG(peak - base <= stack_bound(s[0], s[1]), "mul %zu x %zu stack %zu > %zu", s[0], s[1], peak - base,
                  stack_bound(s[0], s[1]));
        CHECK_MSG(speak - base <= stack_bound(s[0], s[0]), "sqr %zu stack %zu > %zu", s[0], speak - base,
                  stack_bound(s[0], s[0]));
        if (s[0] == 2048 && s[1] == 2048)
            std::printf("u52_gate: stack 2048x2048 measured %zu B, bound %zu B (scratch %zu)\n", peak - base,
                        stack_bound(s[0], s[1]), sbn4::core::u52_scratch_bytes(s[0], s[1]));
    }
    // The S-tier range fits the 512 KiB call-chain budget (contract 01).
    CHECK(stack_bound(sbn4::core::u52_max_limbs, sbn4::core::u52_max_limbs) <= 384 * 1024);
}

// mullo_u52: the low n limbs against the reference, operands with n limbs (and leading zero
// limbs, which shorten the digit counts), squares, guarded output.
void low(size_t n, unsigned pattern, bool square, size_t zeros) {
    vec a(n), b(n), full(2 * n), r(n + 2);
    fill(a.data(), n, pattern);
    fill(b.data(), n, pattern + 1);
    for (size_t i = 0; i < zeros && i < n; ++i) a[n - 1 - i] = 0;
    const limb *bp = square ? a.data() : b.data();
    oracle::mul(full.data(), a.data(), n, bp, n);
    r[n] = r[n + 1] = 0x7777;
    sbn4::core::mullo_u52(r.data() + 0, a.data(), bp, n);
    CHECK_MSG(!std::memcmp(r.data(), full.data(), n * 8) && r[n] == 0x7777, "mullo_u52 n %zu pattern %u%s zeros %zu", n,
              pattern, square ? " square" : "", zeros);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    for (size_t an = 1; an <= 120; ++an)
        for (size_t bn = 1; bn <= an; ++bn) product(an, bn, unsigned(an * 131 + bn), false);
    for (size_t n = 1; n <= 300; ++n) product(n, n, unsigned(n), true);
    const double t1 = gate::seconds();
    // Boundaries: the Karatsuba threshold (112 digits ~ 91 limbs), Toom33 (896 digits = 728
    // limbs; 704 ~ 572 before 2026-10-19), the strip ratio A >= 3B and >= 2.5B, and the range end.
    for (size_t n : {91, 92, 93, 571, 572, 573, 574, 727, 728, 729, 730, 1024, 2047, 2048}) {
        product(n, n, unsigned(n), false);
        product(n, n, unsigned(n) + 1, true);
        product(n, n / 3, unsigned(n) + 2, false);
        product(n, (2 * n) / 5 + 1, unsigned(n) + 3, false);
    }
    for (unsigned i = 0; i < 400; ++i) {
        const size_t an = 1 + R.below(2048), bn = 1 + R.below(an);
        product(an, bn, i, false);
        if (i % 4 == 0) product(an, an, i, true);
    }
    const double t2 = gate::seconds();
    stack_and_allocation();
    std::printf("u52_gate: exhaustive %.2f s, random %.2f s, stack %.2f s\n", t1 - t0, t2 - t1, gate::seconds() - t2);
    for (size_t n = 1; n <= 160; ++n) {
        low(n, unsigned(n), false, 0);
        low(n, unsigned(n) + 1, true, 0);
        low(n, unsigned(n) + 2, false, n / 3);
    }
    for (size_t n : {200, 255, 256, 300, 512, 727, 1000, 2048}) low(n, unsigned(n), false, 0), low(n, unsigned(n), true, 0);
#if SBN4_CHECKED
    {   // contract 03 (range): a call past the kernels' ranges is stopped by the precondition, not run (u52_max_limbs
        // 2048, the middle product's domain: short side 4 limbs at least, long side 8192 at most; mulhigh_max 1024)
        // (the ranges as the entries declare them, spec/entries.json: contract 03 "界")
        const size_t U = sbn4::spec::mul_u52.sizes[0].max, H = sbn4::spec::mulhigh.sizes[0].max,
                     L = sbn4::spec::mulmid_u52.sizes[0].max, S = sbn4::spec::mulmid_u52.sizes[1].min;
        CHECK(U == sbn4::core::u52_max_limbs && H == sbn4::core::mulhigh_max && L == sbn4::core::mulmid_u52_long_max && S == 4);
        vec a(L + 8), b(L + 8), r(2 * L + 16);
        fill(a.data(), a.size(), 0), fill(b.data(), b.size(), 0);
        namespace co = sbn4::core;
        CHECK(gate::dies([&] { co::mul_u52(r.data(), a.data(), U + 1, b.data(), 1); }));
        CHECK(gate::dies([&] { co::mul_u52(r.data(), a.data(), 1, b.data(), U + 1); }));
        CHECK(gate::dies([&] { co::sqr_u52(r.data(), a.data(), U + 1); }));
        CHECK(gate::dies([&] { co::mullo_u52(r.data(), a.data(), b.data(), U + 1); }));
        CHECK(gate::dies([&] { co::mulmid_u52(r.data(), a.data(), 100, b.data(), S - 1); }));
        CHECK(gate::dies([&] { co::mulmid_u52(r.data(), a.data(), L + 1, b.data(), 8); }));
        CHECK(gate::dies([&] { co::mulhigh(r.data(), a.data(), b.data(), H + 1); }));
        // and at the ranges' ends they run
        CHECK(!gate::dies([&] { co::mul_u52(r.data(), a.data(), U, b.data(), U); }));
        CHECK(!gate::dies([&] { co::mullo_u52(r.data(), a.data(), b.data(), U); }));
        CHECK(!gate::dies([&] { co::mulmid_u52(r.data(), a.data(), L, b.data(), S); }));
        CHECK(!gate::dies([&] { co::mulhigh(r.data(), a.data(), b.data(), H); }));
    }
#endif
    return gate::finish("u52_gate");
}
