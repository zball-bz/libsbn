// SPDX-License-Identifier: LGPL-3.0-or-later
// The dot of two products on stored spectra (plan/spectrum.hpp spectrum_dot, core::pq16_dot; 2026-10-31): every PQ16
// shape the dot admits, at the longest balanced operands it admits for the sum (all-ones operands: every coefficient at
// its largest; and random), and 2:1 operands on every other shape: r = a0 b0 + a1 b1 limb by limb against two library
// products and an addition; the scratch in a frame of exactly spectrum_dot_bytes ending at a PROT_NONE page; the
// stored spectra unchanged; again consuming a0's and a1's storages (b0's, b1's unchanged); spectrum_query_dot over a
// size sweep returns admitted shapes whose ring holds the sum.
#include "api/mul.hpp"
#include "core/pq16.hpp"
#include "gen/pq16_envelope.hpp"
#include "plan/spectrum.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;
using limb = uint64_t;
using vec = std::vector<limb>;

static gate::rng R(0xd07d07ull);
static uint8_t *guard = nullptr;
static constexpr size_t guard_room = size_t(1) << 28;
static std::vector<uint8_t> scratch(size_t(1) << 30);

static vec product(const vec &a, const vec &b) {
    vec r(a.size() + b.size());
    frame f(scratch.data(), scratch.size());
    CHECK(sbn4::mul(exec{f}, r.data(), a.data(), a.size(), b.data(), b.size()).ok());
    return r;
}

static unsigned shapes = 0, sums = 0;

// The dot on the plan p (its shape) of operands an, bn: all ones or random.
static void run(const spectrum_plan &p, size_t an, size_t bn, bool ones) {
    vec a0(an), a1(an), b0(bn), b1(bn);
    for (vec *v : {&a0, &a1, &b0, &b1})
        for (auto &x : *v) x = ones ? ~limb(0) : R();
    frame f(scratch.data(), scratch.size());
    const void *tables = spectrum_tables(p, f);
    std::vector<uint8_t> st(4 * (p.spectrum_bytes + 64));
    void *s[4];
    for (unsigned k = 0; k < 4; ++k) s[k] = st.data() + k * (p.spectrum_bytes + 64);
    const vec *ops[4] = {&a0, &b0, &a1, &b1};
    for (unsigned k = 0; k < 4; ++k) spectrum_forward(p, tables, exec{f}, s[k], ops[k]->data(), ops[k]->size());
    const std::vector<uint8_t> before = st;
    const size_t rn = an + bn + 1;
    vec r(rn + 2, 0x5a5a5a5a5a5a5a5aull);
    const uint64_t bytes = spectrum_dot_bytes(p);
    CHECK(bytes <= guard_room);
    frame g(guard + guard_room - bytes, bytes);
    spectrum_dot(p, tables, exec{g}, r.data(), rn, s[0], s[1], s[2], s[3], std::min(an, bn));
    CHECK(g.used() == 0 && g.peak() <= bytes && st == before);
    // Consuming a0's and a1's storages: the same sum in a frame of exactly spectrum_dot_bytes(p, true), b0's and b1's
    // storages unchanged.
    const uint64_t cbytes = spectrum_dot_bytes(p, true);
    frame g2(guard + guard_room - cbytes, cbytes);
    vec r2(rn + 2, 0x5a5a5a5a5a5a5a5aull);
    spectrum_dot(p, tables, exec{g2}, r2.data(), rn, s[0], s[1], s[2], s[3], std::min(an, bn), true);
    const size_t sb = p.spectrum_bytes + 64;
    CHECK_MSG(g2.used() == 0 && g2.peak() <= cbytes && r2 == r &&
                  std::equal(st.begin() + sb, st.begin() + 2 * sb, before.begin() + sb) &&
                  std::equal(st.begin() + 3 * sb, st.end(), before.begin() + 3 * sb),
              "consuming dot on N %u radix %u recipe %u bits %u%s: %zu x %zu", p.nfull, p.radix, p.recipe, p.bits,
              p.balanced ? " balanced" : "", an, bn);
    vec ref = product(a0, b0), t = product(a1, b1);
    ref.push_back(0);
    t.push_back(0);
    limb c = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const limb x = ref[i] + c;
        c = x < c;
        ref[i] = x + t[i];
        c += ref[i] < x;
    }
    CHECK_MSG(std::equal(ref.begin(), ref.end(), r.begin()) && r[rn] == 0x5a5a5a5a5a5a5a5aull,
              "dot on N %u radix %u recipe %u bits %u%s: %zu x %zu %s", p.nfull, p.radix, p.recipe, p.bits,
              p.balanced ? " balanced" : "", an, bn, ones ? "ones" : "random");
    ++sums;
}

// The longest n <= cap the shape runs as a dot of n x m (m = n or n / 2).
static size_t longest(core::pq16_shape s, size_t ring, bool half) {
    size_t n = half ? (2 * (ring - 1)) / 3 : (ring - 1) / 2;
    for (; n > 8; n -= std::max<size_t>(1, n / 128)) {
        const size_t m = half ? n / 2 : n;
        if (n + m + 1 <= ring && core::pq16_code_supported(s, n, m) && core::pq16_dot_admits(s, m)) return n;
    }
    return 0;
}

int main() {
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {
        const auto &w = gen::pq16_envelope_worst[i];
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        if (w.max_error > 0.125) continue;
        if (slow && w.nfull > 8192) continue;
        const size_t ring = core::pq16_ring_limbs(s);
        for (bool half : {false, true}) {
            if (half && (i & 1)) continue;
            const size_t n = longest(s, ring, half);
            if (!n) continue;
            const size_t m = half ? n / 2 : n;
            const spectrum_use use{n, m, spectrum_mode::linear};
            spectrum_plan p{};
            if (!spectrum_query_on(s, &use, 1, p).ok()) continue;
            run(p, n, m, !half);
            if (!half && w.nfull <= 16384) run(p, n, m, false);
            ++shapes;
        }
    }
    CHECK(shapes >= 120);
    // spectrum_query_dot: an admitted shape whose ring holds the sum, across sizes.
    unsigned found = 0;
    for (size_t an = 16; an <= 120000; an += an / 3 + 1)
        for (size_t bn : {an, an / 2 + 1}) {
            spectrum_plan p{};
            if (!spectrum_query_dot(an, bn, p).ok()) continue;
            ++found;
            const core::pq16_shape s = spectrum_shape(p);
            CHECK(p.ring >= an + bn + 1 && core::pq16_dot_admits(s, std::min(an, bn)) && core::pq16_code_supported(s, an, bn));
            if (an <= 3000 && (found & 3) == 0) run(p, an, bn, false);
        }
    CHECK(found >= 20);
    std::printf("dot_gate: %u shapes, %u dots, %u queried sizes; %.2f s\n", shapes, sums, found, gate::seconds() - t0);
    return gate::finish("dot_gate");
}
