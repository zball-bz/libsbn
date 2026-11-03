// SPDX-License-Identifier: LGPL-3.0-or-later
// The high half of an n x n product (sbn4::core::mulhigh, docs/proofs/mulhigh.md, spec/entries.json mulhigh): against
// the reference integer product, r = floor(a b / 2^(64 n)) + c with c in the entry's window error [-1, 0]; every n to 300,
// then the 1/16-octave grid to mulhigh_max; random, all-ones (the largest omission) and sparse digits; products and
// squares (b == a); the output guarded, the inputs unchanged, the same words twice and, within one kernel family, for
// products of equal values; no allocation, the stack within the declared bound.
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
gate::rng R(0x41b6c2d9);
uint64_t runs = 0, low_by_one = 0;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 4) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        case 2: p[i] = (i % 7 == 0) ? R() : 0; break;
        default: p[i] = ~limb(0) - (R() & 0xffff); break;
        }
    }
}

// c = r - floor(a b / 2^(64 n)) from the reference product's top n limbs, or 2 when further off.
int error(const limb *r, const vec &full, size_t n) {
    const limb *top = full.data() + n;
    if (std::memcmp(r, top, n * 8) == 0) return 0;
    vec plus(n);   // r + 1
    limb c = 1;
    for (size_t i = 0; i < n; ++i) plus[i] = r[i] + c, c = plus[i] < c;
    return !c && std::memcmp(plus.data(), top, n * 8) == 0 ? -1 : 2;
}

void one(size_t n, unsigned pattern, bool square) {
    vec a(n), b(n), full(2 * n);
    fill(a.data(), n, pattern);
    fill(b.data(), n, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    const vec keep_a = a, keep_b = b;
    oracle::mul(full.data(), a.data(), n, bp, n);
    gate::guarded<limb> r(n), r2(n);
    sbn4::core::mulhigh(r.data(), a.data(), bp, n);
    sbn4::core::mulhigh(r2.data(), a.data(), bp, n);
    const int c = error(r.data(), full, n);
    ++runs;
    low_by_one += c == -1;
    CHECK_MSG(c >= sbn4::spec::mulhigh.c_min && c <= sbn4::spec::mulhigh.c_max, "%s %zu pattern %u: c %d",
              square ? "sqr" : "mul", n, pattern, c);
    CHECK(std::memcmp(r.data(), r2.data(), n * 8) == 0 && r.intact() && r2.intact());
    CHECK(a == keep_a && b == keep_b);
    // A square and a product of two equal values give the same words within one kernel family (the scalar kernels keep
    // the same limb columns, the u52 ones the same digit columns); n 15 .. 20 squares take the scalar family, the
    // products the u52 one (both within the bound).
    if (square && (n <= sbn4::core::mulhigh_rows_max || n > sbn4::core::sqrhigh_rows_max)) {
        const vec copy = a;
        gate::guarded<limb> r3(n);
        sbn4::core::mulhigh(r3.data(), a.data(), copy.data(), n);
        CHECK_MSG(std::memcmp(r.data(), r3.data(), n * 8) == 0, "sqr %zu: words differ from the product's", n);
    }
}

size_t stack_bound(size_t n, bool square) {
    return sbn4::spec::mulhigh.stack_const + sbn4::core::mulhigh_u52_scratch_bytes(n, square);
}

void stack_and_allocation() {
    const size_t sizes[] = {1, 4, 5, 14, 15, 20, 21, 24, 100, 234, 512, 1000, sbn4::core::mulhigh_max};
    vec a(sbn4::core::mulhigh_max), b(sbn4::core::mulhigh_max), r(sbn4::core::mulhigh_max);
    fill(a.data(), a.size(), 0);
    fill(b.data(), b.size(), 0);
    for (size_t n : sizes) {
        allocation_watch_start();
        sbn4::core::mulhigh(r.data(), a.data(), b.data(), n);
        sbn4::core::mulhigh(r.data(), a.data(), a.data(), n);
        CHECK(allocation_watch_stop() == 0);
        if (gate::asan || gate::tsan) continue;   // stack peaks: not meaningful under either sanitizer
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        const size_t pm = gate::on_guarded_stack(stack_bound(n, false), [&] { sbn4::core::mulhigh(r.data(), a.data(), b.data(), n); });
        const size_t ps = gate::on_guarded_stack(stack_bound(n, true), [&] { sbn4::core::mulhigh(r.data(), a.data(), a.data(), n); });
        CHECK_MSG(pm - base <= stack_bound(n, false) && ps - base <= stack_bound(n, true), "%zu: stack %zu / %zu > %zu / %zu", n,
                  pm - base, ps - base, stack_bound(n, false), stack_bound(n, true));
        if (n == sbn4::core::mulhigh_max)
            std::printf("mulhigh_gate: stack at %zu limbs %zu B, bound %zu B\n", n, pm - base, stack_bound(n, false));
    }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    CHECK(sbn4::spec::mulhigh.c_min == -1 && sbn4::spec::mulhigh.c_max == 0 &&
          sbn4::spec::mulhigh.sizes[0].max == sbn4::core::mulhigh_max);
    const unsigned stride = gate::asan || gate::tsan ? 7 : 1;
    for (size_t n = 1; n <= 300; n += stride)
        for (unsigned p = 0; p < 4; ++p) {
            one(n, p, false);
            one(n, p, true);
        }
    for (int i = 132; i <= 160; ++i) {   // 1/16 octave from 300 to 1024
        const size_t n = size_t(__builtin_exp2(double(i) / 16.0) + 0.5);
        if (n > 300 && n <= sbn4::core::mulhigh_max)
            for (unsigned p = 0; p < 4; p += (gate::asan || gate::tsan) ? 3 : 1) {
                one(n, p, false);
                one(n, p, true);
            }
    }
    one(sbn4::core::mulhigh_max, 1, false);
    one(sbn4::core::mulhigh_max, 1, true);
    stack_and_allocation();
    std::printf("mulhigh_gate: %llu runs (%llu one below the high half), %.2f s\n", (unsigned long long)runs,
                (unsigned long long)low_by_one, gate::seconds() - t0);
    return gate::finish("mulhigh_gate");
}
