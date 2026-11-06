// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 products on a team (core/pq16/mt.hpp, bench/runs/2026-10-22_mt/PLAN.md P1-0 / P1a / P2). For every admitted
// wide-codec CT shape with radix 1 (16-bit balanced, 17..19 unsigned and balanced, 20 balanced) from N 1024 to 131072,
// and radix 3, 5, 7 with branches of 16384 and 32768 (radix 3 also 65536; 16-bit balanced, the only codec admitted
// there):
// the width 2, 4 and 8 splits executed serially, in every mode that applies, agree with the serial path's spectra
// after the forward transforms, the pointwise product and the inverse, and in the product (pq16_mt_check); on a real
// team of the gate's CPUs the product (the default mode) is byte-identical to mul_pq16; a shape or width without a
// split returns false and writes nothing. The minus ring (mul_pq16_cyclic) of the same shapes the same way, where the
// code runs it (pq16_cyclic_code_supported), against mul_pq16_cyclic.
#include "core/pq16/pq16.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::core::pq16_shape;
using vec = std::vector<limb>;
gate::rng R(0x7ea316);

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 2 ? ~limb(0) : R();
    if (n) p[n - 1] |= limb(1) << 63;
}

struct tables_segment {
    void *base;
    sbn4::frame f;
    explicit tables_segment(size_t bytes)
        : base(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096)), f(base, bytes) {}
    ~tables_segment() { std::free(base); }
};

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &s)) out.push_back(c);
    return out;
}

sbn4::team *teams[9];  // by width (2, 4 when the gate has the CPUs)

// The largest equal operands the shape admits.
size_t largest(pq16_shape s) {
    size_t lo = 0, hi = s.nfull;
    while (lo < hi) {
        const size_t mid = (lo + hi + 1) / 2;
        if (sbn4::core::pq16_supported(s, mid, mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

unsigned checked_products = 0, team_products = 0, no_split = 0, modes[4] = {}, odd_shapes = 0, rings = 0,
         team_rings = 0;

// The minus ring of the shape on the team (an, bn within a ring).
void ring(pq16_shape s, const sbn4::core::pq16::Tables *t, size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    if (!sbn4::core::pq16_cyclic_code_supported(s, an, bn)) return;
    vec a(an), b(square ? 0 : bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    const size_t limbs = sbn4::core::pq16_ring_limbs(s);
    vec ref(limbs), got(limbs);
    std::vector<uint8_t> scratch(sbn4::core::pq16_cyclic_team_scratch_bytes(s, 8));
    sbn4::core::mul_pq16_cyclic(ref.data(), a.data(), an, bp, bn, *t, scratch.data(),
                                sbn4::core::pq16_cyclic_scratch_bytes(s, square));
    std::vector<uint8_t> big(sbn4::core::pq16_mt_check_bytes(s, an, bn));
    for (unsigned w : {2u, 4u, 8u}) {
        got.assign(limbs, 0);
        const unsigned bad =
            sbn4::core::pq16_mt_check(got.data(), a.data(), an, bp, bn, *t, big.data(), big.size(), w, 0, true);
        if (bad == 16) continue;
        ++rings;
        bool ones = true;
        for (limb x : got) ones = ones && x == ~limb(0);
        if (ones) got.assign(limbs, 0);
        CHECK_MSG(bad == 0 && got == ref, "ring check w%u N=%u M=%u bits=%u bal=%d %zu x %zu%s: mismatch mask %u\n", w,
                  s.nfull, s.radix, s.bits, int(s.balanced), an, bn, square ? " sqr" : "", bad);
        if (!teams[w]) continue;
        vec r(limbs, 0x5a5a5a5a5a5a5a5aull);
        const size_t quote = sbn4::core::pq16_cyclic_team_scratch_bytes(s, w, square);   // a square's: one spectrum
        const unsigned mode = sbn4::core::pq16_team_mode(*t, an, bn, scratch.data(), quote, w, true, square);
        CHECK(sbn4::core::pq16_team_splits(s, w) == (mode != 0));
        CHECK(mode == sbn4::core::pq16_team_mode(*t, an, bn, scratch.data(), scratch.size(), w, true));   // as with two
        const bool ran = gate::watched([&] { return sbn4::core::mul_pq16_cyclic_team(r.data(), a.data(), an, bp, bn, *t, scratch.data(), quote,
                                                                                    sbn4::team_view{teams[w], 0, w}); },
                                       "mul_pq16_cyclic_team");
        CHECK_MSG(ran == (mode != 0), "ring w%u N=%u M=%u bits=%u: mode %u, team ring %d\n", w, s.nfull, s.radix, s.bits,
                  mode, int(ran));
        if (ran) {
            ++team_rings;
            CHECK_MSG(r == ref, "ring team w%u N=%u M=%u bits=%u %zu x %zu differs from mul_pq16_cyclic\n", w, s.nfull,
                      s.radix, s.bits, an, bn);
        } else {
            CHECK(r == vec(limbs, 0x5a5a5a5a5a5a5a5aull));
        }
    }
}
void rings_of(pq16_shape s, const sbn4::core::pq16::Tables *t) {
    const size_t limbs = sbn4::core::pq16_ring_limbs(s);
    ring(s, t, limbs, limbs, false, 0);
    ring(s, t, limbs, limbs, true, 1);
    ring(s, t, limbs / 2 + 3, limbs - 5, false, 0);
}

void product(pq16_shape s, const sbn4::core::pq16::Tables *t, size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    if (!sbn4::core::pq16_supported(s, an, bn)) return;
    vec a(an), b(square ? 0 : bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    vec ref(an + bn), got(an + bn);
    std::vector<uint8_t> scratch(sbn4::core::pq16_team_scratch_bytes(s, an, bn, 8));
    sbn4::core::mul_pq16(ref.data(), a.data(), an, bp, bn, *t, scratch.data(),
                         sbn4::core::pq16_scratch_bytes(s, an, bn, square));
    std::vector<uint8_t> big(sbn4::core::pq16_mt_check_bytes(s, an, bn));
    for (unsigned w : {2u, 4u, 8u}) {
        // a square's quote (one spectrum) and mode
        const size_t quote = sbn4::core::pq16_team_scratch_bytes(s, an, bn, w, square);
        const unsigned dflt = sbn4::core::pq16_team_mode(*t, an, bn, scratch.data(), quote, w, false, square);
        CHECK_MSG(sbn4::core::pq16_team_splits(s, w) == (dflt != 0), "pq16_team_splits w%u N=%u M=%u bits=%u bal=%d: mode %u\n",
                  w, s.nfull, s.radix, s.bits, int(s.balanced), dflt);
        if (!dflt) {
            CHECK(sbn4::core::pq16_mt_check(got.data(), a.data(), an, bp, bn, *t, big.data(), big.size(), w) == 16);
            ++no_split;
            continue;
        }
        for (unsigned want = s.radix == 1 ? 1 : 3; want <= 3; ++want) {  // radix 3, 5, 7: rows only
            got.assign(an + bn, 0);
            const unsigned bad =
                sbn4::core::pq16_mt_check(got.data(), a.data(), an, bp, bn, *t, big.data(), big.size(), w, want);
            CHECK(bad != 16);
            ++checked_products;
            CHECK_MSG(bad == 0 && got == ref, "check w%u mode %u N=%u bits=%u bal=%d %zu x %zu%s: mismatch mask %u\n",
                      w, want, s.nfull, s.bits, int(s.balanced), an, bn, square ? " sqr" : "", bad);
        }
        {   // with the team quote, rows wherever its geometry allows it (n % 1024 w == 0) from n 32768 (width 2) or
            // 8192 (4, 8); radix 3, 5, 7 always (the branches here are >= 16384)
            ++modes[dflt & 3];
            const bool rows = s.branch % (1024 * w) == 0 && (s.radix > 1 || s.nfull >= (w == 2 ? 32768u : 8192u));
            CHECK_MSG(rows == (dflt == 3), "w%u N=%u bits=%u: split mode %u\n", w, s.nfull, s.bits, dflt);
        }
        if (w <= 8 && teams[w]) {
            vec r(an + bn, 0x5a5a5a5a5a5a5a5aull);
            if (gate::watched([&] { return sbn4::core::mul_pq16_team(r.data(), a.data(), an, bp, bn, *t, scratch.data(), quote,
                                                                    sbn4::team_view{teams[w], 0, w}); },
                              "mul_pq16_team")) {
                ++team_products;
                CHECK_MSG(r == ref, "team w%u N=%u bits=%u bal=%d %zu x %zu%s differs from mul_pq16\n", w, s.nfull,
                          s.bits, int(s.balanced), an, bn, square ? " sqr" : "");
            } else {
                CHECK_MSG(false, "team w%u N=%u bits=%u: mode %u but no team product\n", w, s.nfull, s.bits, dflt);
                CHECK(r == vec(an + bn, 0x5a5a5a5a5a5a5a5aull));  // nothing written
            }
        }
    }
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    std::vector<int> cpus = allowed_cpus();
    if (cpus.size() > 4) cpus.resize(4);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    std::vector<std::vector<uint8_t>> store;
    for (unsigned w = 2; w <= cpus.size(); w *= 2) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = w;
        store.emplace_back(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&teams[w], o, store.back().data(), store.back().size()).ok());
    }
    unsigned shapes = 0;
    const struct {
        unsigned bits;
        bool bal;
    } codecs[] = {{16, true}, {17, false}, {17, true}, {18, false}, {18, true}, {19, false}, {19, true}, {20, true}};
    for (unsigned N = 1024; N <= 131072; N *= 2)
        for (auto c : codecs) {
            const pq16_shape s{N, N, 1, false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, c.bits, c.bal};
            const size_t m = largest(s);
            if (!m) continue;
            ++shapes;
            tables_segment ts(sbn4::core::pq16_table_bytes(s) + (1 << 16));
            const auto *t = sbn4::core::pq16_prepare(ts.f, s);
            product(s, t, m, m, false, 0);
            product(s, t, m, m, true, 1);
            product(s, t, m, m / 3 + 1, false, 1);
            product(s, t, m / 2 + 7, m / 2 - 5, false, 0);
            rings_of(s, t);
        }
    for (unsigned M : {3u, 5u, 7u})
        for (unsigned n : {16384u, 32768u, 65536u}) {
            if (n == 65536 && M != 3) continue;
            const pq16_shape s{M * n, n, M, false, sbn4::core::pq16::Recipe::CooleyTukeyPQ, 16, true};
            const size_t m = largest(s);
            if (!m) continue;
            ++shapes, ++odd_shapes;
            tables_segment ts(sbn4::core::pq16_table_bytes(s) + (1 << 16));
            const auto *t = sbn4::core::pq16_prepare(ts.f, s);
            product(s, t, m, m, false, 0);
            product(s, t, m, m, true, 1);
            product(s, t, m / 2 + 7, m / 2 - 5, false, 0);
            rings_of(s, t);
        }
    // Shapes without a split (PFA, narrow 16-bit CT, radix 3-7 off the classic plan): pq16_team_splits agrees with
    // pq16_team_mode there too, and every one of the 13 team shapes above is pq16_team_shape's pick for some size.
    using R = sbn4::core::pq16::Recipe;
    for (const pq16_shape s : {pq16_shape{8192, 8192, 1, false, R::PfaPQ, 16, false},
                               pq16_shape{16384, 16384, 1, false, R::CooleyTukeyPQ, 16, false},
                               pq16_shape{24576, 8192, 3, false, R::CooleyTukeyPQ, 16, true},
                               pq16_shape{20480, 4096, 5, false, R::CooleyTukeyPQ, 16, true}}) {
        if (!largest(s)) continue;
        tables_segment ts(sbn4::core::pq16_table_bytes(s) + (1 << 16));
        const auto *t = sbn4::core::pq16_prepare(ts.f, s);
        std::vector<uint8_t> scratch(sbn4::core::pq16_team_scratch_bytes(s, 1000, 1000, 8));
        for (unsigned w : {2u, 4u, 8u})
            CHECK(!sbn4::core::pq16_team_splits(s, w) &&
                  !sbn4::core::pq16_team_mode(*t, 1000, 1000, scratch.data(), scratch.size(), w));
    }
    unsigned picks = 0;
    for (size_t n = 1024, last = 0; n <= 57343; n += n / 64) {
        const pq16_shape u = sbn4::core::pq16_team_shape(n, n, 8);
        CHECK(u.nfull && sbn4::core::pq16_supported(u, n, n) && sbn4::core::pq16_team_splits(u, 8));
        if (u.nfull != last) ++picks, last = u.nfull;
    }
    CHECK(picks >= 10);
    for (auto *t : teams) sbn4::team_destroy(t);
    CHECK(shapes >= 20 && odd_shapes == 7 && rings >= 100 && team_rings >= 50);
    std::printf("pq16_team_gate: %u shapes (%u of radix 3, 5, 7), %u split products checked phase by phase (every "
                "mode), %u team products, %u without a split; team modes: quarters %u, shared %u, rows %u; rings: %u "
                "checked, %u on a team; %.2f s\n",
                shapes, odd_shapes, checked_products, team_products, no_split, modes[1], modes[2], modes[3], rings,
                team_rings, gate::seconds() - t0);
    CHECK(modes[3] > 0);
    return gate::finish("pq16_team_gate");
}
