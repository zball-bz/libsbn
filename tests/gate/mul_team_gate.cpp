// SPDX-License-Identifier: LGPL-3.0-or-later
// The routed product on a team (plan::mul_team, prototype branch mt-plan): for sizes across the PQ16 linear and fold
// routes (folds with the longest low parts, whose mullo runs PQ16 products itself), balanced, unbalanced and squares,
// on teams of 2 and 4 of the gate's CPUs (and none), the product is byte-identical to plan::mul's, the word after it
// untouched and the value stack rewound; then the same with the workers parked between calls. The fold's assembly on
// a team (plan::fold_bnm1_team) gives fold_bnm1's limbs: random parts, differences zero across segment boundaries
// (borrows passing whole segments), an all-ones residue, and a borrow that wraps past the ring.
#include "core/pq16.hpp"
#include "plan/fold.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <sched.h>
#include <unistd.h>
#include <vector>

namespace {

using sbn4::core::limb;
gate::rng R(0x7ea3a11);
sbn4::region reg;
sbn4::team *teams[5];  // by width (2, 4 when the gate has the CPUs)
unsigned routes[5], checked, on_team[5];

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &s)) out.push_back(c);
    return out;
}

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R() >> R.below(64));
    if (n) p[n - 1] |= limb(1) << 63;
}

void product(size_t an, size_t bn, bool square, unsigned pattern) {
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn), want(an + bn), got(an + bn + 1);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const limb *bp = square ? a.data() : b.data();
    const unsigned route = unsigned(sbn4::plan::route_mul(an, bn, square));
    ++routes[route];
    sbn4::frame &f = reg.stack();
    const size_t used = f.used();
    CHECK(sbn4::plan::mul(f, want.data(), a.data(), an, bp, bn).ok());
    for (unsigned w = 2; w <= 4; w *= 2) {
        if (!teams[w]) continue;
        got[an + bn] = 0x1234;
        const uint64_t regions = sbn4::team_regions(teams[w]);
        CHECK(sbn4::plan::mul_team(f, got.data(), a.data(), an, bp, bn, teams[w], w).ok());
        if (sbn4::team_regions(teams[w]) != regions) ++on_team[route];
        CHECK(!std::memcmp(got.data(), want.data(), (an + bn) * sizeof(limb)));
        CHECK(got[an + bn] == 0x1234);
        CHECK(f.used() == used);
        ++checked;
    }
}

}  // namespace

unsigned folds_checked;
// R (c limbs) and lo (k limbs) laid out as mul_folded leaves them: lo at r + c. kind 0 random; 1 lo equal to R's low
// part except one limb (long zero runs, a borrow passing segments); 2 R all ones; 3 R's high part zero with R low < lo
// (the borrow wraps past the ring).
void fold_case(size_t c, size_t k, unsigned kind) {
    std::vector<limb> res(c), lo(k);
    for (auto &x : res) x = R();
    for (auto &x : lo) x = R();
    if (kind == 1) {
        for (size_t i = 0; i < k; ++i) lo[i] = res[i];
        lo[k / 5] = res[k / 5] + 1;   // res - lo: zeros, then one limb that borrows through every zero limb above it
    }
    if (kind == 2) std::fill(res.begin(), res.end(), ~limb(0));
    if (kind == 3) {
        std::fill(res.begin() + k, res.end(), 0);
        res[0] = 0, lo[0] = 1;
    }
    std::vector<limb> want(c + k);
    std::copy(res.begin(), res.end(), want.begin());
    std::copy(lo.begin(), lo.end(), want.begin() + c);
    const std::vector<limb> in = want;
    sbn4::plan::fold_bnm1(want.data(), want.data(), c, want.data() + c, k);
    for (unsigned w = 2; w <= 4; w *= 2) {
        if (!teams[w]) continue;
        std::vector<limb> got = in;
        sbn4::plan::fold_bnm1_team(got.data(), c, k, sbn4::plan::team_use{teams[w], w});
        CHECK(got == want);
        ++folds_checked;
    }
}

int main() {
    const double t0 = gate::seconds();
    std::vector<int> cpus = allowed_cpus();
    if (cpus.size() > 4) cpus.resize(4);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    sbn4::region_options ro;
    CHECK(reg.create(ro).ok());
    std::vector<std::vector<uint8_t>> store;
    for (unsigned w = 2; w <= cpus.size() && w <= 4; w *= 2) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = w;
        o.park_us = 200;   // parks between the calls of the last pass
        store.emplace_back(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&teams[w], o, store.back().data(), store.back().size()).ok());
    }
    // Totals across the PQ16 linear and fold ranges of the default table, from where PQ16 starts to the FFT top.
    const size_t sizes[] = {1100, 2139, 2332, 2774, 3597, 4467, 4871, 5547, 7194, 8555, 9329, 12634, 14387,
                            17109, 19484, 21247, 27554, 32768, 37316, 44376, 52773, 60097, 71468};
    unsigned pattern = 0;
    for (size_t n : sizes) {
        product(n, n, false, pattern++);
        product(n, n, true, pattern++);
        product(n, n / 3 + 17, false, pattern++);
        product(n + n / 5, n - n / 5, false, pattern++);
    }
    for (size_t n : {4871ul, 19484ul, 71468ul}) {   // the workers parked before each call
        usleep(2000);
        product(n, n, false, pattern++);
        usleep(2000);
        product(n, n, true, pattern++);
    }
    for (unsigned kind = 0; kind < 4; ++kind)
        for (size_t k : {7ul, 4096ul, 28248ul}) fold_case(114688, k, kind);
    for (auto *t : teams)
        if (t) sbn4::team_destroy(t);
    // Every fold here and most linear shapes have a split (wide-codec CT); PFA and narrow codecs run serially.
    CHECK(on_team[2] + on_team[4] > checked / 2);
    CHECK(folds_checked >= 12);   // 4 kinds x 3 lengths, on a team of 2 at least
    std::printf("mul_team_gate: %u cpus, %u team products byte-identical (routes: pq16 %u, fold %u, others %u; ran regions: "
                "pq16 %u, fold %u), %.2f s\n",
                unsigned(cpus.size()), checked, routes[2], routes[4], routes[0] + routes[1] + routes[3], on_team[2],
                on_team[4], gate::seconds() - t0);
    return gate::finish("mul_team_gate");
}
