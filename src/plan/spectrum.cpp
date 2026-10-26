// SPDX-License-Identifier: LGPL-3.0-or-later
// Products with one operand stored as its spectrum (plan/spectrum.hpp, docs/design/spectrum.md).
#include "plan/spectrum.hpp"
#include "gen/pq16_envelope.hpp"

namespace sbn4::plan {

bool spectrum_admits(core::pq16_shape s, const spectrum_use &u) noexcept {
    const uint64_t c = core::pq16_ring_limbs(s), t = u.an + u.bn;
    if (!u.an || !u.bn) return false;
    if (!u.ring || t <= c) return t <= c && core::pq16_supported(s, size_t(u.an), size_t(u.bn));   // no wrap: linear
    if (u.an > c || u.bn > c || !core::pq16_cyclic_code_supported(s, size_t(u.an), size_t(u.bn))) return false;
    uint64_t lo = 0, hi = 0;
    return core::pq16_fold_range(s, lo, hi) && t >= lo && t <= hi;
}

status spectrum_query(uint64_t ring, const spectrum_use *uses, unsigned nuses, spectrum_plan &p) noexcept {
    status u;
    u.c = code::unsupported;
    int pick = -1;
    double best = 0;
    for (unsigned i = 0; i < gen::pq16_envelope_count; ++i) {   // sorted by N: the first N that admits ends the search
        const auto &w = gen::pq16_envelope_worst[i];
        if (pick >= 0 && w.nfull != gen::pq16_envelope_worst[pick].nfull) break;
        const core::pq16_shape s{w.nfull, w.branch, w.radix, false, core::pq16::Recipe(w.recipe), w.bits, w.balanced};
        if (core::pq16_ring_limbs(s) < ring) continue;
        bool ok = true;
        double cost = 0;
        for (unsigned j = 0; j < nuses && ok; ++j) {
            ok = spectrum_admits(s, uses[j]);
            if (ok) cost += core::pq16::native_cost_of(s, size_t(uses[j].an), size_t(uses[j].bn));
        }
        if (ok && (pick < 0 || cost < best)) pick = int(i), best = cost;
    }
    if (pick < 0) return u;
    const auto &w = gen::pq16_envelope_worst[pick];
    spectrum_plan q{};
    q.nfull = w.nfull, q.branch = w.branch, q.radix = uint8_t(w.radix), q.recipe = w.recipe, q.bits = w.bits;
    q.balanced = w.balanced;
    q.kind = uint8_t(spectrum_kind::pq16);
    const core::pq16_shape s = spectrum_shape(q);
    q.ring = core::pq16_ring_limbs(s);
    q.spectrum_bytes = core::pq16_spectrum_bytes(s);
    q.table_bytes = take_bytes(core::pq16_table_bytes(s), 128);
    for (unsigned j = 0; j < nuses; ++j)
        q.apply_bytes = std::max<uint64_t>(q.apply_bytes, take_bytes(core::pq16_apply_scratch_bytes(
                                                               s, size_t(uses[j].an), size_t(uses[j].bn), uses[j].ring)));
    p = q;
    return ok_status();
}

mul_info spectrum_describe(const spectrum_plan &p) noexcept {
    mul_info d{};
    d.algorithm = mul_algorithm::pq16_fold;
    d.width = 1;
    d.radix = p.radix;
    d.codec = uint8_t(p.recipe + (p.balanced ? 8 : 0));
    d.bits = p.bits;
    d.transform = p.nfull;
    d.ring = p.ring;
    return d;
}

const core::pq16::Tables *spectrum_tables(const spectrum_plan &p, frame &f) noexcept {
    return core::pq16_prepare(f, spectrum_shape(p));
}

void spectrum_forward(const spectrum_plan &, const core::pq16::Tables *t, void *spec, const core::limb *b,
                      size_t bn) noexcept {
    core::pq16_forward(spec, b, bn, *t);
}

void spectrum_apply(const spectrum_plan &p, const core::pq16::Tables *t, const exec &e, core::limb *r, const core::limb *a,
                    size_t an, const void *spec, size_t bn, bool ring) noexcept {
    frame_scope scope(e.stack);
    const size_t bytes = core::pq16_apply_scratch_bytes(spectrum_shape(p), an, bn, ring);
    void *scratch = e.stack.take(bytes, 64);
    core::pq16_apply(r, a, an, spec, bn, ring, *t, scratch, bytes);
}

}  // namespace sbn4::plan
