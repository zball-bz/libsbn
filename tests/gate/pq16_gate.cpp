// SPDX-License-Identifier: LGPL-3.0-or-later
// M-tier PQ16 products (contract 03): for sizes across the band, the shape the offline
// search picks, tables prepared into a tables frame, caller scratch of exactly
// pq16_scratch_bytes (guarded), results checked against the independent oracle, inputs
// unchanged, no allocation during the product, and the stack peak within the bound.
#include "core/pq16/pq16.hpp"
#include "gen/entries.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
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

// The smallest admitted shape (gen/pq16_envelope.hpp, sorted by N) that runs an x bn ({}: none).
sbn4::core::pq16_shape admitted_for(size_t an, size_t bn) {
    for (const auto &w : sbn4::gen::pq16_envelope_worst) {
        const sbn4::core::pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        if (sbn4::core::pq16_supported(s, an, bn)) return s;
    }
    return {};
}

// forced: the shape (else v3's search, pq16_search, or where its pick is not admitted the smallest admitted shape; false
// where none runs an x bn)
bool product(size_t an, size_t bn, unsigned pattern, bool square, size_t *stack_peak = nullptr,
             const sbn4::core::pq16_shape *forced = nullptr) {
    sbn4::core::pq16_shape s = forced ? *forced : sbn4::core::pq16_search(an, square ? an : bn, square);
    if (!forced && (!s.nfull || !sbn4::core::pq16_supported(s, an, square ? an : bn)))
        s = admitted_for(an, square ? an : bn);   // (where the classic search's pick is not admitted)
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

#if SBN4_CHECKED
// Contract 03 (range): a product past its shape's linear capacity, with less than its scratch, or a ring product past
// the ring is stopped by the precondition, not run; at the capacity it runs.
void range_deaths() {
    namespace co = sbn4::core;
    const size_t bn = 4096;
    const co::pq16_shape s = co::pq16_search(bn, bn, false);
    CHECK(s.nfull && co::pq16_supported(s, bn, bn));
    const size_t cap = co::pq16_linear_capacity(s, bn);
    CHECK(cap >= bn && co::pq16_supported(s, cap, bn) && !co::pq16_supported(s, cap + 1, bn));
    tables_segment t(co::pq16_table_bytes(s) + (1 << 16));
    const auto *tables = co::pq16_prepare(t.f, s);
    vec a(cap + 1), b(bn), r(cap + 1 + bn);
    fill(a.data(), a.size(), 0), fill(b.data(), bn, 1);
    const size_t big = std::max(co::pq16_scratch_bytes(s, cap + 1, bn), co::pq16_cyclic_scratch_bytes(s)), fit = co::pq16_scratch_bytes(s, bn, bn);
    gate::guarded<uint8_t> scratch(big);
    CHECK(gate::dies([&] { co::mul_pq16(r.data(), a.data(), cap + 1, b.data(), bn, *tables, scratch.data(), big); }));
    CHECK(gate::dies([&] { co::mul_pq16(r.data(), a.data(), bn, b.data(), bn, *tables, scratch.data(), fit - 1); }));
    CHECK(!gate::dies([&] { co::mul_pq16(r.data(), a.data(), bn, b.data(), bn, *tables, scratch.data(), fit); }));
    CHECK(!gate::dies([&] { co::mul_pq16(r.data(), a.data(), cap, b.data(), bn, *tables, scratch.data(), big); }));
    // a ring past its length: the first searched shape with a minus ring (right-angle shapes have none)
    for (size_t n : {1000, 2000, 3000, 5000, 6000, 12000, 20000}) {
        const co::pq16_shape c = co::pq16_search(n, n, false);
        const size_t ring = c.nfull ? co::pq16_ring_limbs(c) : 0;
        if (!ring || !co::pq16_cyclic_code_supported(c, ring, ring) || co::pq16_cyclic_code_supported(c, ring + 1, ring)) continue;
        tables_segment tc(co::pq16_table_bytes(c) + (1 << 16));
        const auto *ct = co::pq16_prepare(tc.f, c);
        vec x(ring + 1), y(ring), z(ring);
        fill(x.data(), ring + 1, 2), fill(y.data(), ring, 3);
        const size_t cb = co::pq16_cyclic_scratch_bytes(c);
        gate::guarded<uint8_t> cs(cb);
        CHECK(gate::dies([&] { co::mul_pq16_cyclic(z.data(), x.data(), ring + 1, y.data(), ring, *ct, cs.data(), cb); }));
        CHECK(!gate::dies([&] { co::mul_pq16_cyclic(z.data(), x.data(), ring, y.data(), ring, *ct, cs.data(), cb); }));
        return;
    }
    CHECK_MSG(false, "pq16_gate: no searched shape with a minus ring");
}
#endif

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    // extended (config/extended.json): the grid on to the tier's end (spec mul_pq16.total_max) and the stack there
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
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
#if SBN4_CHECKED
    range_deaths();
#endif
    if (extended) {   // past 32768 limbs: every grid point whose total the tier takes, balanced, 2:1 and squares
        const size_t top = sbn4::spec::mul_pq16.total_max;
        size_t largest = 0, more = 0;
        // (past 32768 the classic search admits nothing: each point on the smallest admitted shape that runs it)
        unsigned missing = 0;
        for (unsigned j = 15 * 16 + 1;; ++j) {
            const size_t n = size_t(__builtin_exp2(j / 16.0) + 0.5);
            if (n + n / 2 + 1 > top) break;
            const auto h = admitted_for(n, n / 2 + 1), b = admitted_for(n, n);
            if (h.nfull) more += product(n, n / 2 + 1, j + 1, false, nullptr, &h);
            else ++missing;
            if (2 * n <= top) {
                if (b.nfull && product(n, n, j, false, nullptr, &b)) largest = n;
                else ++missing;
                if (b.nfull && j % 2 == 0) more += product(n, n, j + 2, true, nullptr, &b);
            }
        }
        CHECK_MSG(!missing, "%u grid points within the tier's total %zu without an admitted shape", missing, top);
        size_t peak = 0;
        if (!gate::asan && largest) {
            const auto b = admitted_for(largest, largest);
            more += product(largest, largest, 3, false, &peak, &b);
            CHECK_MSG(peak <= sbn4::spec::mul_pq16.stack_const, "stack %zu x %zu: %zu > %llu", largest, largest, peak,
                      (unsigned long long)sbn4::spec::mul_pq16.stack_const);
        }
        std::printf("pq16_gate extended: %zu products past 32768 limbs, the largest balanced %zu (stack %zu B)\n", more,
                    largest, peak);
        ran += more;
    }
    std::printf("pq16_gate: %zu products in %.2f s\n", ran, gate::seconds() - t0);
    CHECK(ran > 200);
    return gate::finish("pq16_gate");
}
