// SPDX-License-Identifier: LGPL-3.0-or-later
// The plan layer's stored spectra (plan/spectrum.hpp, docs/design/spectrum.md): around the ring of every second admitted
// PQ16 shape (rings to 70000 limbs), uses just inside the ring and just past it (folds of 1 limb to the deficit bound),
// each planned by the query (direct) and on that shape (spectrum_query_on: direct or folded):
// linear products exact against the reference product, ring products exact against it mod B^L - 1 (canonical), middle
// products' windows within c in [-1, 1] of the exact window; the plans of two uses (inv's level: the middle product and
// the linear correction; Karp-Markstein's two linear products). Each application in a frame of exactly the plan's
// apply_bytes ending at a PROT_NONE page, the frame rewound, nothing allocated, the stored spectrum unchanged. On the
// shapes a team of 4 (or 2) splits, the plans on the team's width too (its forward, applications and folds there).
#include "api/mul.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "plan/spectrum.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::plan::spectrum_mode;
using sbn4::plan::spectrum_use;
using vec = std::vector<limb>;
gate::rng R(0x5bec7a17);
sbn4::region reg;
uint8_t *guard = nullptr;   // a frame of exactly the quote ends at guard + guard_room, a PROT_NONE page
constexpr size_t guard_room = size_t(1) << 26;
unsigned runs[3][2];        // per mode: direct, folded
unsigned plans = 0, two_use = 0, team_plans = 0;
sbn4::team *team_t = nullptr;
unsigned team_w = 0;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 3) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
        default: p[i] = R() | 0x8000800080008000ull; break;
        }
    }
}

vec product(const limb *a, size_t an, const limb *b, size_t bn) {
    vec p(an + bn);
    if (an * bn <= 4000000) oracle::mul(p.data(), a, an, b, bn);
    else CHECK(sbn4::mul(reg.exec(), p.data(), a, an, b, bn).ok());
    return p;
}

// P mod (B^c - 1), canonical.
vec ring_of(const vec &P, size_t c) {
    vec r(c, 0);
    for (size_t i = 0; i < P.size(); i += c) {
        limb carry = 0;
        for (size_t j = 0; j < c; ++j) {
            const limb v = i + j < P.size() ? P[i + j] : 0;
            const limb s = r[j] + v, c1 = s < v, s2 = s + carry, c2 = s2 < s;
            r[j] = s2;
            carry = c1 + c2;
        }
        while (carry) {   // end-around
            for (size_t j = 0; j < c && carry; ++j) carry = ++r[j] == 0;
        }
    }
    bool ones = true;
    for (size_t j = 0; j < c && ones; ++j) ones = r[j] == ~limb(0);
    if (ones) std::fill(r.begin(), r.end(), 0);
    return r;
}

struct tables_segment {
    void *base;
    sbn4::frame f;
    explicit tables_segment(size_t bytes) : base(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096 + 4096)), f(base, bytes) {}
    ~tables_segment() { std::free(base); }
};

// One plan over the uses (by the query, or on the shape `on`), each applied in its exact frame and checked.
void plan_one(const spectrum_use *uses, unsigned nuses, unsigned pattern, const sbn4::core::pq16_shape *on,
              unsigned width = 1) {
    using namespace sbn4::plan;
    spectrum_plan p{};
    if (!(on ? spectrum_query_on(*on, uses, nuses, p, sbn4::default_tuning(), width) : spectrum_query(0, uses, nuses, p)).ok())
        return;
    CHECK(on || !p.folds);
    CHECK(p.width == width);
    const sbn4::team_view tv = width > 1 ? sbn4::team_view{team_t, 0, width} : sbn4::team_view{};
    team_plans += width > 1;
    ++plans;
    two_use += nuses > 1;
    CHECK(p.apply_bytes <= guard_room);
    tables_segment t(size_t(p.table_bytes));
    const auto *tab = spectrum_tables(p, t.f);
    size_t bn = 0;
    for (unsigned j = 0; j < nuses; ++j) bn = std::max<size_t>(bn, size_t(uses[j].bn));
    vec b(bn);
    fill(b.data(), bn, pattern);
    gate::guarded<uint8_t> spec(size_t(p.spectrum_bytes));
    {
        sbn4::frame ff(guard + guard_room - p.forward_bytes, size_t(p.forward_bytes));
        spectrum_forward(p, tab, sbn4::exec{ff, tv}, spec.data(), b.data(), bn);
        CHECK(ff.used() == 0);
    }
    const std::vector<uint8_t> keep(spec.data(), spec.data() + p.spectrum_bytes);
    for (unsigned j = 0; j < nuses; ++j) {
        const spectrum_use &u = uses[j];
        const size_t an = size_t(u.an), ubn = size_t(u.bn), c = size_t(p.ring);
        const limb *ub = b.data() + (bn - ubn);   // the stored operand's top ubn limbs: their own spectrum when ubn == bn
        if (ubn != bn) continue;                   // (every use of these plans stores the same b)
        vec a(an);
        fill(a.data(), an, pattern + 1 + j);
        uint64_t deficit = 0;
        CHECK(spectrum_admits(spectrum_shape(p), u, deficit));
        const size_t rn = u.mode == spectrum_mode::linear ? an + ubn : u.mode == spectrum_mode::ring ? c : an - ubn + 1;
        gate::guarded<limb> r(rn);
        sbn4::frame f(guard + guard_room - p.apply_bytes, size_t(p.apply_bytes));
        allocation_watch_start();
        spectrum_apply(p, tab, sbn4::exec{f, tv}, r.data(), a.data(), an, spec.data(), ub, ubn, u.mode);
        CHECK_MSG(allocation_watch_stop() == 0 && r.intact() && f.used() == 0, "mode %d %zu x %zu", int(u.mode), an, ubn);
        const vec P = product(a.data(), an, ub, ubn);
        bool ok = true;
        if (u.mode == spectrum_mode::linear) {
            ok = !std::memcmp(r.data(), P.data(), rn * 8);
        } else if (u.mode == spectrum_mode::ring) {
            const vec Q = ring_of(P, c);
            ok = !std::memcmp(r.data(), Q.data(), c * 8);
        } else {   // (r - P[bn - 1 .. an)) mod B^len in {-1, 0, 1}
            vec D(rn);
            limb borrow = 0;
            for (size_t i = 0; i < rn; ++i) {
                const limb x = r.data()[i], y = P[ubn - 1 + i], d1 = x - y, b1 = x < y, d2 = d1 - borrow, b2 = d1 < borrow;
                D[i] = d2;
                borrow = b1 | b2;
            }
            bool zero_above = true, ones_above = true;
            for (size_t i = 1; i < rn; ++i) zero_above &= D[i] == 0, ones_above &= D[i] == ~limb(0);
            ok = (zero_above && D[0] <= 1) || (ones_above && D[0] == ~limb(0));
        }
        CHECK_MSG(ok, "mode %d %zu x %zu on N %u bits %u (ring %zu, deficit %llu)", int(u.mode), an, ubn, p.nfull,
                  unsigned(p.bits), c, (unsigned long long)deficit);
        ++runs[unsigned(u.mode)][deficit ? 1 : 0];
    }
    CHECK_MSG(!std::memcmp(spec.data(), keep.data(), size_t(p.spectrum_bytes)), "the stored spectrum changed (N %u)", p.nfull);
}
sbn4::core::pq16_shape cur{};
void plan_case(const spectrum_use *uses, unsigned nuses, unsigned pattern) {
    plan_one(uses, nuses, pattern, nullptr);
    plan_one(uses, nuses, pattern + 3, &cur);
    if (team_t && sbn4::core::pq16_team_splits(cur, team_w)) plan_one(uses, nuses, pattern + 5, &cur, team_w);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;   // address space only; pages commit on demand
    CHECK(reg.create(o).ok());
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan;
    {   // the team (its first CPU the caller's, as pq16_team_gate)
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        team_w = cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
        if (team_w) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            sbn4::team_options o;
            o.cpus = cpus.data();
            o.width = team_w;
            static std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
            CHECK(sbn4::team_prepare(&team_t, o, store.data(), store.size()).ok());
        }
    }
    uint64_t last_ring = 0;
    unsigned shapes = 0;
    for (unsigned i = 0; i < sbn4::gen::pq16_envelope_count; ++i) {
        const auto &w = sbn4::gen::pq16_envelope_worst[i];
        const sbn4::core::pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        const uint64_t c = sbn4::core::pq16_ring_limbs(s);
        if (c == last_ring || c < 160 || c > (slow ? 12000u : 70000u)) continue;
        last_ring = c;
        if (++shapes % (slow ? 4 : 2)) continue;
        const unsigned pat = shapes / 2;
        cur = s;
        const uint64_t dmax = c / sbn4::plan::fold_deficit_div;
        for (uint64_t d : {uint64_t(0), uint64_t(1), uint64_t(2), dmax / 2, dmax}) {
            // linear: a total of c - 2 (d = 0) or c + d, split evenly and as inv's correction (a third)
            const uint64_t t = d ? c + d : c - 2;
            const spectrum_use lin[2] = {{t - t / 2, t / 2, spectrum_mode::linear}, {t / 3, t - t / 3, spectrum_mode::linear}};
            plan_case(&lin[0], 1, pat);
            plan_case(&lin[1], 1, pat + 1);
            // middle: an + 1 = c - 1 (d = 0) or c + d, bn about an / 2 (inv's residual) and a short one
            const uint64_t an = d ? c + d - 1 : c - 2;
            const spectrum_use mid[2] = {{an, an / 2 + 1, spectrum_mode::middle}, {an, d + 2 + R.below(8), spectrum_mode::middle}};
            plan_case(&mid[0], 1, pat + 2);
            plan_case(&mid[1], 1, pat);
            // inv's level: K + 1 = an, n = an / 2, the correction kt = K - n
            const uint64_t K = an - 1, n = an / 2, kt = K - n;
            const spectrum_use inv[2] = {{K + 1, n, spectrum_mode::middle}, {kt, n, spectrum_mode::linear}};
            plan_case(inv, 2, pat + 1);
            // Karp-Markstein: (h, h) and (kt, h), 2h = t
            const uint64_t h = t / 2;
            const spectrum_use km[2] = {{h, h, spectrum_mode::linear}, {h - 1, h, spectrum_mode::linear}};
            plan_case(km, 2, pat + 2);
        }
        // ring: a wrapping pair and a pair within the ring
        const spectrum_use ring[2] = {{c - 1, c / 2, spectrum_mode::ring}, {c / 2, c / 3, spectrum_mode::ring}};
        plan_case(&ring[0], 1, pat);
        plan_case(&ring[1], 1, pat + 1);
    }
    CHECK(plans >= (slow ? 40u : 100u) && two_use >= (slow ? 10u : 40u) && runs[0][0] && runs[0][1] && runs[1][0] &&
          runs[2][0] && runs[2][1] && (!team_t || team_plans >= (slow ? 10u : 40u)));
    std::printf("spectrum_gate: %u plans (%u of two uses, %u on a team of %u); linear %u direct, %u folded; ring %u; middle "
                "%u direct, %u folded; %.2f s\n", plans, two_use, team_plans, team_w, runs[0][0], runs[0][1], runs[1][0],
                runs[2][0], runs[2][1], gate::seconds() - t0);
    if (team_t) sbn4::team_destroy(team_t);
    return gate::finish("spectrum_gate");
}
