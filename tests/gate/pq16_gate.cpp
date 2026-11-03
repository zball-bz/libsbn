// SPDX-License-Identifier: LGPL-3.0-or-later
// M-tier PQ16 products (contract 03): for sizes across the band, the shape the offline
// search picks, tables prepared into a tables frame, caller scratch of exactly
// pq16_scratch_bytes (guarded), results checked against the independent oracle, inputs
// unchanged, no allocation during the product, and the stack peak within the bound.
#include "core/pq16/pq16.hpp"
#include "gen/entries.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
gate::rng R(0x5eed0016);
uint64_t prime_state = 16;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 4) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;                          // every digit at its maximum
        case 2: p[i] = (i & 1) ? ~limb(0) : 0x8000800080008000ull; break;
        default: p[i] = R() | 0x8000800080008000ull; break;
        }
    }
    if (n) p[n - 1] |= limb(1) << 63;
}

struct tables_segment {
    void *base;
    sbn4::frame f;
    explicit tables_segment(size_t bytes)
        : base(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096)), f(base, bytes) {}
    ~tables_segment() { std::free(base); }
};

bool product(size_t an, size_t bn, unsigned pattern, bool square, size_t *stack_peak = nullptr) {
    const sbn4::core::pq16_shape s = sbn4::core::pq16_search(an, square ? an : bn, square);
    if (!s.nfull || !sbn4::core::pq16_supported(s, an, square ? an : bn)) return false;
    if (square) bn = an;
    tables_segment t(sbn4::core::pq16_table_bytes(s) + (1 << 16));
    const auto *tables = sbn4::core::pq16_prepare(t.f, s);
    CHECK(t.f.used() <= sbn4::core::pq16_table_bytes(s));
    vec a(an), b(square ? 0 : bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    const vec keep_a = a, keep_b = b;
    const size_t bytes = sbn4::core::pq16_scratch_bytes(s, an, bn);
    gate::guarded<uint8_t> scratch(bytes);
    gate::guarded<limb> r(an + bn);
    if (stack_peak) {   // the stack harness itself maps memory and starts a thread: no watch here
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        *stack_peak = gate::on_guarded_stack(1 << 20, [&] {
            sbn4::core::mul_pq16(r.data(), a.data(), an, bp, bn, *tables, scratch.data(), bytes);
        }) - base;
    } else {
        allocation_watch_start();
        sbn4::core::mul_pq16(r.data(), a.data(), an, bp, bn, *tables, scratch.data(), bytes);
        CHECK(allocation_watch_stop() == 0);
    }
    const bool ok = oracle::product_matches(a.data(), an, bp, bn, r.data(), an + bn, 2, prime_state);
    CHECK_MSG(ok, "%s %zu x %zu pattern %u: shape N=%u branch=%u radix=%u bits=%u recipe=%u balanced=%d centered=%d",
              square ? "sqr" : "mul", an, bn, pattern, s.nfull, s.branch, s.radix, s.bits, unsigned(s.recipe),
              int(s.balanced), int(s.centered));
    CHECK(a == keep_a && b == keep_b && r.intact() && scratch.intact());
    return true;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    size_t ran = 0;
    // The 1/16-octave grid from 128 to 32768 limbs, balanced and 2:1, plus squares.
    for (unsigned j = 7 * 16; j <= 15 * 16; ++j) {
        const size_t n = size_t(__builtin_exp2(j / 16.0) + 0.5);
        ran += product(n, n, j, false);
        ran += product(n, n / 2 + 1, j + 1, false);
        if (j % 2 == 0) ran += product(n, n, j + 2, true);
    }
    for (unsigned i = 0; i < 60; ++i) {
        const size_t an = 128 + R.below(32768 - 128), bn = 64 + R.below(an - 63);
        ran += product(an, bn, i, false);
    }
    size_t peak = 0;
    ran += product(4096, 4096, 1, false, gate::asan ? nullptr : &peak);
    if (!gate::asan) {
        CHECK_MSG(peak <= sbn4::spec::mul_pq16.stack_const, "stack %zu > %llu", peak,
                  (unsigned long long)sbn4::spec::mul_pq16.stack_const);
        std::printf("pq16_gate: stack 4096x4096 %zu B (declared %llu)\n", peak,
                    (unsigned long long)sbn4::spec::mul_pq16.stack_const);
    }
    std::printf("pq16_gate: %zu products in %.2f s\n", ran, gate::seconds() - t0);
    CHECK(ran > 200);
    return gate::finish("pq16_gate");
}
