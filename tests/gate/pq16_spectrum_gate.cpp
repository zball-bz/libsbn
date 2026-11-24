// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 stored spectra (core/pq16.hpp pq16_forward / pq16_apply; docs/design/spectrum.md): for every third admitted shape
// (the sweep's list, rings to 70000 limbs, plus the largest of each recipe and codec), b's spectrum once, then three
// partners a: linear products (at the shape's worst admitted lengths, a short partner, and a random one within
// pq16_supported) bit for bit against mul_pq16 of the same shape, and ring products (where the ring admits the pair) bit
// for bit against mul_pq16_cyclic; the stored spectrum unchanged by every application, scratch of exactly
// pq16_apply_scratch_bytes (guarded), nothing allocated. On the shapes a team of 2 or 4 splits: the team's forward bit
// for bit the serial one (scratch of pq16_forward_team_scratch_bytes), its applications (linear and ring) bit for bit
// the serial ones, each on the split the two-spectrum quote takes.
#include "core/pq16/pq16.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::core::pq16_shape;
using vec = std::vector<limb>;
gate::rng R(0x5bec7a16);
unsigned linear_runs = 0, ring_runs = 0, ring_wraps = 0, shapes_run = 0, team_forwards = 0, team_applies = 0;
sbn4::team *teams[5];   // by width (2, 4 when the gate has the CPUs)

std::vector<int> allowed_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> v;
    if (sched_getaffinity(0, sizeof set, &set) != 0) return v;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) v.push_back(c);
    return v;
}

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) {
        switch (pattern % 4) {
        case 0: p[i] = R(); break;
        case 1: p[i] = ~limb(0); break;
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

bool ring_admits(pq16_shape s, size_t an, size_t bn) {
    const uint64_t c = sbn4::core::pq16_ring_limbs(s), t = uint64_t(an) + bn;
    if (an > c || bn > c || !sbn4::core::pq16_cyclic_code_supported(s, an, bn)) return false;
    if (t <= c) return sbn4::core::pq16_supported(s, an, bn);   // no wrap: the linear admission
    uint64_t lo = 0, hi = 0;
    return sbn4::core::pq16_fold_range(s, lo, hi) && t >= lo && t <= hi;
}

void one_shape(const sbn4::gen::pq16_admitted &w, unsigned seed) {
    const pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
    const size_t c = sbn4::core::pq16_ring_limbs(s);
    tables_segment t(sbn4::core::pq16_table_bytes(s) + (1 << 16));
    const auto *tables = sbn4::core::pq16_prepare(t.f, s);
    // b at the worst run's length (the shorter side there), a's: the worst run's other side, a short one, a random one
    const size_t bn = std::min<size_t>(w.bn, c - 1);
    vec b(bn);
    fill(b.data(), bn, seed);
    const size_t sb = sbn4::core::pq16_spectrum_bytes(s);
    gate::guarded<uint8_t> spec(sb);
    allocation_watch_start();
    sbn4::core::pq16_forward(spec.data(), b.data(), bn, *tables);
    CHECK(allocation_watch_stop() == 0 && spec.intact());
    const std::vector<uint8_t> keep(spec.data(), spec.data() + sb);
    const size_t ans[3] = {std::min<size_t>(w.an, c - bn), std::min<size_t>(1 + R.below(8), c - bn),
                           1 + R.below(unsigned(std::max<size_t>(c - bn, 1)))};
    for (unsigned j = 0; j < 3; ++j) {
        const size_t an = ans[j];
        if (!an) continue;
        vec a(an);
        fill(a.data(), an, seed + 1 + j);
        if (sbn4::core::pq16_supported(s, an, bn)) {   // linear
            const size_t bytes = sbn4::core::pq16_apply_scratch_bytes(s, an, bn, false);
            gate::guarded<uint8_t> scratch(bytes);
            gate::guarded<limb> r(an + bn);
            allocation_watch_start();
            sbn4::core::pq16_apply(r.data(), a.data(), an, spec.data(), bn, false, *tables, scratch.data(), bytes);
            CHECK(allocation_watch_stop() == 0 && r.intact() && scratch.intact());
            const size_t fb = sbn4::core::pq16_scratch_bytes(s, an, bn);
            gate::guarded<uint8_t> fs(fb);
            vec ref(an + bn);
            sbn4::core::mul_pq16(ref.data(), a.data(), an, b.data(), bn, *tables, fs.data(), fb);
            CHECK_MSG(!std::memcmp(r.data(), ref.data(), (an + bn) * 8), "linear: shape N %u M %u recipe %u bits %u%s, %zu x %zu",
                      s.nfull, s.radix, unsigned(s.recipe), s.bits, s.balanced ? " balanced" : "", an, bn);
            ++linear_runs;
        }
        // the ring: a padded to wrap where the ring admits it (a of up to c limbs)
        const size_t ar = std::min<size_t>(c, an + c / 2);
        vec a2(ar);
        fill(a2.data(), ar, seed + 7 + j);
        if (ring_admits(s, ar, bn)) {
            const size_t bytes = sbn4::core::pq16_apply_scratch_bytes(s, ar, bn, true);
            gate::guarded<uint8_t> scratch(bytes);
            gate::guarded<limb> r(c);
            sbn4::core::pq16_apply(r.data(), a2.data(), ar, spec.data(), bn, true, *tables, scratch.data(), bytes);
            CHECK(r.intact() && scratch.intact());
            const size_t fb = sbn4::core::pq16_cyclic_scratch_bytes(s);
            gate::guarded<uint8_t> fs(fb);
            vec ref(c);
            sbn4::core::mul_pq16_cyclic(ref.data(), a2.data(), ar, b.data(), bn, *tables, fs.data(), fb);
            CHECK_MSG(!std::memcmp(r.data(), ref.data(), c * 8), "ring: shape N %u M %u recipe %u bits %u%s, %zu x %zu",
                      s.nfull, s.radix, unsigned(s.recipe), s.bits, s.balanced ? " balanced" : "", ar, bn);
            ++ring_runs;
            ring_wraps += ar + bn > c;
        }
    }
    // the team's forward and applications
    for (unsigned w = 2; w <= 4; w *= 2) {
        if (!teams[w] || !sbn4::core::pq16_team_splits(s, w)) continue;
        const size_t fb = sbn4::core::pq16_forward_team_scratch_bytes(s, w);
        gate::guarded<uint8_t> fs(fb), spec2(sb);
        const sbn4::team_view tv{teams[w], 0, w};
        CHECK(sbn4::core::pq16_forward_team(spec2.data(), b.data(), bn, *tables, fs.data(), fb, tv) && fs.intact() &&
              spec2.intact());
        CHECK_MSG(!std::memcmp(sbn4::core::pq16_spectrum_at(spec2.data()), sbn4::core::pq16_spectrum_at(spec.data()),
                               16 * size_t(s.nfull)),
                  "team w%u forward: shape N %u M %u bits %u%s", w, s.nfull, s.radix, s.bits, s.balanced ? " balanced" : "");
        ++team_forwards;
        for (unsigned j = 0; j < 3; ++j) {
            const size_t an = ans[j];
            if (!an) continue;
            vec a(an);
            fill(a.data(), an, seed + 11 + j);
            for (bool ring : {false, true}) {
                const size_t ar = ring ? std::min<size_t>(c, an + c / 2) : an;
                if (ring ? !ring_admits(s, ar, bn) : !sbn4::core::pq16_supported(s, ar, bn)) continue;
                if (ring) a.resize(ar), fill(a.data(), ar, seed + 13 + j);
                const size_t rn = ring ? c : ar + bn;
                const size_t sbytes = sbn4::core::pq16_apply_scratch_bytes(s, ar, bn, ring);
                const size_t tbytes = sbn4::core::pq16_apply_team_scratch_bytes(s, ar, bn, ring, w);
                gate::guarded<uint8_t> ss(sbytes), ts(tbytes);
                gate::guarded<limb> r1(rn), r2(rn);
                sbn4::core::pq16_apply(r1.data(), a.data(), ar, spec.data(), bn, ring, *tables, ss.data(), sbytes);
                const bool ran = sbn4::core::pq16_apply_team(r2.data(), a.data(), ar, spec2.data(), bn, ring, *tables,
                                                             ts.data(), tbytes, tv);
                CHECK(ran && r2.intact() && ts.intact());
                // the one-spectrum quote takes the split the two-spectrum one did (the mode reads no scratch)
                std::vector<uint8_t> two(ring ? sbn4::core::pq16_cyclic_team_scratch_bytes(s, w)
                                              : sbn4::core::pq16_team_scratch_bytes(s, ar, bn, w));
                CHECK(sbn4::core::pq16_team_mode(*tables, ar, bn, ts.data(), tbytes, w, ring, true) ==
                      sbn4::core::pq16_team_mode(*tables, ar, bn, two.data(), two.size(), w, ring));
                CHECK_MSG(!ran || !std::memcmp(r1.data(), r2.data(), rn * 8), "team w%u %s: shape N %u M %u bits %u, %zu x %zu",
                          w, ring ? "ring" : "linear", s.nfull, s.radix, s.bits, ar, bn);
                team_applies += ran;
            }
        }
        CHECK_MSG(!std::memcmp(sbn4::core::pq16_spectrum_at(spec2.data()), sbn4::core::pq16_spectrum_at(spec.data()),
                               16 * size_t(s.nfull)),
                  "team w%u: the stored spectrum changed", w);
    }
    CHECK_MSG(!std::memcmp(spec.data(), keep.data(), sb), "the stored spectrum changed (shape N %u)", s.nfull);
    ++shapes_run;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    std::vector<int> cpus = allowed_cpus();
    if (cpus.size() > 4) cpus.resize(4);
    std::vector<std::vector<uint8_t>> store;
    for (unsigned w = 2; w <= cpus.size(); w *= 2) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = w;
        store.emplace_back(sbn4::team_storage_bytes(o));
        CHECK(sbn4::team_prepare(&teams[w], o, store.back().data(), store.back().size()).ok());
    }
    for (unsigned i = 0; i < sbn4::gen::pq16_envelope_count; ++i) {
        const auto &w = sbn4::gen::pq16_envelope_worst[i];
        const pq16_shape s{w.nfull, w.branch, w.radix, false, sbn4::core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        const size_t c = sbn4::core::pq16_ring_limbs(s);
        const bool last_of_kind = i + 1 == sbn4::gen::pq16_envelope_count ||
                                  sbn4::gen::pq16_envelope_worst[i + 1].recipe != w.recipe ||
                                  sbn4::gen::pq16_envelope_worst[i + 1].bits != w.bits;
        if (i % 3 && !last_of_kind) continue;
        if (c > (slow ? 20000u : 70000u)) continue;
        one_shape(w, i);
    }
    CHECK(shapes_run >= 30 && linear_runs >= 60 && ring_runs >= 20 && ring_wraps >= 20 && (!teams[2] || team_applies >= 40));
    std::printf("pq16_spectrum_gate: %u shapes, %u linear and %u ring products (%u wrapping) against the fresh ones; on "
                "teams %u forwards, %u applications against the serial ones; %.2f s\n", shapes_run, linear_runs, ring_runs,
                ring_wraps, team_forwards, team_applies, gate::seconds() - t0);
    for (auto *t : teams)
        if (t) sbn4::team_destroy(t);
    return gate::finish("pq16_spectrum_gate");
}
