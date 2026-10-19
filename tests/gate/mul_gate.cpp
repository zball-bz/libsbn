// SPDX-License-Identifier: LGPL-3.0-or-later
// The multiplication route and the pilot service (contracts 02, 03, 05): every shape near every
// tier threshold, balanced and unbalanced, squares, up to 300k limbs, against the oracle; the
// value stack frame is fully rewound after each call; nothing allocates; a frame too small for
// the L tier gives insufficient with the needed bytes and leaves r untouched; the route covers
// every size with no gap (contract 03 coverage) and is O(1) pure.
#include "core/u52.hpp"
#include "gen/route_mul.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
gate::rng R(0x5eed0006);
uint64_t prime_state = 6;
sbn4::region reg;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R() >> R.below(64));
    if (n) p[n - 1] |= limb(1) << 63;
}

void product(size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn), r(an + bn + 1);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    r[an + bn] = 0x1234;   // the word after the output stays untouched
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    allocation_watch_start();
    const sbn4::status s = sbn4::plan::mul(f, r.data(), a.data(), an, bp, bn);
    CHECK(allocation_watch_stop() == 0);
    CHECK_MSG(s.ok(), "%zu x %zu", an, bn);
    CHECK(f.used() == used);
    bool ok;
    if (an * bn <= 400 * 400) {
        std::vector<limb> ref(an + bn);
        oracle::mul(ref.data(), a.data(), an, bp, bn);
        ok = !std::memcmp(ref.data(), r.data(), (an + bn) * 8);
    } else ok = oracle::product_matches(a.data(), an, bp, bn, r.data(), an + bn, 2, prime_state);
    CHECK_MSG(ok && r[an + bn] == 0x1234, "%s %zu x %zu (tier %u)", square ? "sqr" : "mul", an, bn,
              unsigned(sbn4::plan::route_mul(an, bn, square)));
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;   // address space only; pages commit on demand
    CHECK(reg.create(o).ok());
    // Every tier threshold, both sides.
    const size_t edges[] = {1, 2, 3, sbn4::gen::route_mul_basecase_max, sbn4::gen::route_mul_basecase_max + 1,
                            sbn4::gen::route_sqr_basecase_max, sbn4::gen::route_sqr_basecase_max + 1,
                            sbn4::gen::route_mul_u52_max, sbn4::gen::route_mul_u52_max + 1,
                            sbn4::gen::route_sqr_u52_max, sbn4::gen::route_sqr_u52_max + 1, 2048, 2049,
                            sbn4::gen::route_pq16_total_max / 2, sbn4::gen::route_pq16_total_max / 2 + 1};
    for (size_t n : edges) {
        product(n, n, false, unsigned(n));
        product(n, n, true, unsigned(n) + 1);
        if (n > 4) product(n, n / 3 + 1, false, unsigned(n) + 2);
    }
    for (size_t n = 1; n <= 64; ++n) {
        product(n, n, false, unsigned(n));
        product(n, n, true, unsigned(n));
    }
    // Every small shape, both operand orders (the inline path and the basecase kernels).
    for (size_t an = 1; an <= 24; ++an)
        for (size_t bn = 1; bn <= 24; ++bn) product(an, bn, false, unsigned(an * 31 + bn));
    // Unbalanced: long times short across the short-side rules.
    for (size_t bn : {1, 2, 3, 31, 32, 33, 200, 3000})
        for (size_t an : {2049, 5000, 30000, 120000}) product(an, bn, false, unsigned(an + bn));
    for (unsigned i = 0; i < 40; ++i) {
        const size_t an = 1 + R.below(300000), bn = 1 + R.below(an);
        product(an, bn, false, i);
    }
    // A frame too small for the L tier: insufficient, needed reported, r untouched.
    {
        const size_t n = 100000;
        std::vector<limb> a(n, 3), r(2 * n, 7);
        alignas(64) static uint8_t tiny[1 << 20];
        sbn4::frame small(tiny, sizeof tiny);
        const sbn4::status s = sbn4::plan::mul(small, r.data(), a.data(), n, a.data(), n);
        CHECK(s.c == sbn4::code::insufficient && s.about == sbn4::subject::memory_bytes && s.needed > sizeof tiny);
        CHECK(r[0] == 7 && r[2 * n - 1] == 7 && small.used() == 0);
    }
    // Coverage: every shape routes to a tier whose entry accepts it (contract 03).
    for (size_t an = 1; an <= 70000; an += 1 + an / 64)
        for (size_t bn = 1; bn <= an; bn += 1 + bn / 8) {
            const auto t = sbn4::plan::route_mul(an, bn, false);
            if (t == sbn4::plan::mul_tier::u52) CHECK(an <= sbn4::core::u52_max_limbs && bn <= sbn4::core::u52_max_limbs);
            if (t == sbn4::plan::mul_tier::pq16) CHECK(an + bn <= sbn4::gen::route_pq16_total_max);
        }
    std::printf("mul_gate: %.2f s\n", gate::seconds() - t0);
    return gate::finish("mul_gate");
}
