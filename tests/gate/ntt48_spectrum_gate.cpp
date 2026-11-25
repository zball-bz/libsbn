// SPDX-License-Identifier: LGPL-3.0-or-later
// NTT48 stored spectra (plan/ntt48.hpp ntt48_forward / ntt48_apply; docs/design/spectrum.md): for Flat and Bailey middle
// plans of every prime count at a few shapes (the inv level's (K + 1, n) and Karp-Markstein's (2h + 1, h)), the short side
// transformed once, then two middle products with different long sides, each bit for bit the plain ntt48_execute of the
// same plan; serially and on a team of 4 (or 2); the stored spectrum unchanged; tables, storage and work guarded;
// nothing allocated.
#include "plan/ntt48.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "team/team.hpp"
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

namespace {

using sbn4::core::limb;
using vec = std::vector<limb>;
gate::rng R(0x5bec7a48);
unsigned plans = 0, applies = 0, team_applies = 0, bailey_plans = 0, bailey_mid_rows_plans = 0;
sbn4::team *team_t = nullptr;
unsigned team_w = 0;

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 1 ? ~limb(0) : pattern % 3 == 2 ? (R() | 0x8000800080008000ull) : R();
}

struct aligned_span {
    void *data;
    explicit aligned_span(size_t bytes, size_t align) : data(std::aligned_alloc(align, (bytes + align - 1) / align * align)) {}
    ~aligned_span() { std::free(data); }
};

void one(size_t an, size_t bn, unsigned np, unsigned width, bool bailey = false, bool rows = false) {
    using namespace sbn4::plan;
    ntt48_plan p;
    if (!ntt48_query_middle(an, bn, np, p, width, bailey).ok()) return;
    if (rows) {
        CHECK(bailey);
        p.rows_stored = 1;
        ++bailey_mid_rows_plans;
    }
    const uint64_t sb = ntt48_spectrum_bytes(p);
    CHECK(p.middle && p.flat == !bailey && sb > 0);
    if (!sb) return;
    plans += width == 1;
    bailey_plans += bailey;
    const sbn4::team_view tv = width > 1 ? sbn4::team_view{team_t, 0, width} : sbn4::team_view{};
    const size_t page = gate::page_bytes(), align = p.work_alignment > page ? p.work_alignment : page;
    gate::guarded<uint8_t> tables(p.table_bytes), storage(sb);
    aligned_span work(p.work_bytes, align);
    sbn4::frame tf(tables.data(), p.table_bytes);
    const void *h = ntt48_prepare(p, tf, tv);
    vec b(bn);
    fill(b.data(), bn, np);
    allocation_watch_start();
    ntt48_forward(p, h, storage.data(), b.data(), work.data, tv);
    CHECK(allocation_watch_stop() == 0 && storage.intact());
    const std::vector<uint8_t> keep(storage.data(), storage.data() + sb);
    const size_t len = an - bn + 1;
    for (unsigned j = 0; j < 2; ++j) {
        vec a(an), ref(len + 8);
        fill(a.data(), an, np + 1 + j);
        const size_t act = j ? (np % 2 ? an - 1 : an / 2) : an;
        if (j) std::memset(a.data() + act, 0, (an - act) * 8);   // the correction's shape: zeros above
        ntt48_execute(p, h, ref.data(), a.data(), b.data(), work.data, tv);
        if (j) std::memset(a.data() + act, 0xa5, (an - act) * 8);   // virtual zeros: high limbs ignored
        gate::guarded<limb> r(len);
        allocation_watch_start();
        ntt48_apply(p, h, r.data(), a.data(), storage.data(), work.data, tv, j ? act : 0);
        CHECK(allocation_watch_stop() == 0 && r.intact());
        CHECK_MSG(!std::memcmp(r.data(), ref.data(), len * 8), "np %u width %u rows %d: %zu x %zu (apply %u, act %zu)", np, width,
                  int(rows), an, bn, j, act);
        ++(width > 1 ? team_applies : applies);
    }
    CHECK_MSG(!std::memcmp(storage.data(), keep.data(), sb) && tables.intact(), "np %u: the stored spectrum changed", np);
}

// A linear/ring Flat product (docs/design/unbalanced.md): b stored once, two products with different a, each bit for bit
// ntt48_execute's, the stored spectrum unchanged. When ring is true, queries an np-prime ring of c >= max(an, bn).
unsigned linear_plans = 0, ring_plans = 0;
void linear(size_t an, size_t bn, unsigned np, bool ring = false, unsigned width = 1) {
    using namespace sbn4::plan;
    ntt48_plan p;
    if (ring ? !ntt48_query_ring(an, bn, an > bn ? an : bn, np, p, width).ok()
             : !ntt48_query_candidate(an, bn, false, np, true, p, width).ok())
        return;
    const uint64_t sb = ntt48_spectrum_bytes(p);
    CHECK(p.flat && !p.middle && p.ring == ring && sb > 0);
    if (!sb) return;
    ++(ring ? ring_plans : linear_plans);
    const sbn4::team_view tv = width > 1 ? sbn4::team_view{team_t, 0, width} : sbn4::team_view{};
    const size_t page = gate::page_bytes(), align = p.work_alignment > page ? p.work_alignment : page;
    gate::guarded<uint8_t> tables(p.table_bytes), storage(sb);
    aligned_span work(p.work_bytes, align);
    const size_t out_limbs = ring ? ntt48_ring_limbs(p) : an + bn;
    aligned_span out0(out_limbs * 8, 64), out1(out_limbs * 8, 64);
    sbn4::frame tf(tables.data(), p.table_bytes);
    const void *h = ntt48_prepare(p, tf, tv);
    vec b(bn);
    fill(b.data(), bn, np);
    allocation_watch_start();
    ntt48_forward(p, h, storage.data(), b.data(), work.data, tv);
    CHECK(allocation_watch_stop() == 0 && storage.intact());
    const std::vector<uint8_t> keep(storage.data(), storage.data() + sb);
    for (unsigned j = 0; j < 2; ++j) {
        vec a(an);
        fill(a.data(), an, np + 1 + j);
        const size_t act = j ? (an > bn ? an - 1 : an / 2) : an;
        if (j) std::memset(a.data() + act, 0, (an - act) * 8);
        auto *r0 = static_cast<limb *>(out0.data), *r1 = static_cast<limb *>(out1.data);
        ntt48_execute(p, h, r0, a.data(), b.data(), work.data, tv);
        if (j) std::memset(a.data() + act, 0x5a, (an - act) * 8);
        allocation_watch_start();
        ntt48_apply(p, h, r1, a.data(), storage.data(), work.data, tv, j ? act : 0);
        CHECK(allocation_watch_stop() == 0);
        CHECK_MSG(!std::memcmp(r0, r1, out_limbs * 8), "%s np %u width %u: %zu x %zu (apply %u, act %zu)",
                  ring ? "ring" : "linear", np, width, an, bn, j, act);
    }
    CHECK_MSG(!std::memcmp(storage.data(), keep.data(), sb) && tables.intact(), "%s np %u: the stored spectrum changed",
              ring ? "ring" : "linear", np);
}

// A linear Bailey product (2026-11-03, the series merges' shared operands): b's rows and columns stored once (rows: its
// rows alone, ntt48_plan::rows_stored, the tile transforming their columns at each application), two products with
// different a (one into r one limb past a 64-byte boundary), each bit for bit ntt48_execute's, alone and on the team,
// the stored spectrum unchanged.
unsigned bailey_linear_plans = 0, bailey_linear_team = 0, bailey_rows_plans = 0;
void linear_bailey(size_t an, size_t bn, unsigned np, unsigned width, bool rows = false) {
    using namespace sbn4::plan;
    ntt48_plan p;
    if (!ntt48_query_candidate(an, bn, false, np, false, p, width).ok() || p.flat) return;
    p.rows_stored = rows;
    bailey_rows_plans += rows;
    const uint64_t sb = ntt48_spectrum_bytes(p);
    if (!sb) return;   // a plan that borrows its output for the transpose
    ++(width > 1 ? bailey_linear_team : bailey_linear_plans);
    const sbn4::team_view tv = width > 1 ? sbn4::team_view{team_t, 0, width} : sbn4::team_view{};
    const size_t page = gate::page_bytes(), align = p.work_alignment > page ? p.work_alignment : page;
    gate::guarded<uint8_t> tables(p.table_bytes), storage(sb);
    aligned_span work(p.work_bytes, align);
    sbn4::frame tf(tables.data(), p.table_bytes);
    const void *h = ntt48_prepare(p, tf, tv);
    vec b(bn);
    fill(b.data(), bn, np);
    allocation_watch_start();
    ntt48_forward(p, h, storage.data(), b.data(), work.data, tv);
    CHECK(allocation_watch_stop() == 0 && storage.intact());
    const std::vector<uint8_t> keep(storage.data(), storage.data() + sb);
    for (unsigned j = 0; j < 2; ++j) {
        vec a(an), ref(an + bn), out(an + bn + 9);
        fill(a.data(), an, np + 1 + j);
        const size_t act = j ? (np % 2 ? an - 1 : an / 2) : an;
        if (j) std::memset(a.data() + act, 0, (an - act) * 8);
        ntt48_execute(p, h, ref.data(), a.data(), b.data(), work.data, tv);
        if (j) std::memset(a.data() + act, 0x3c, (an - act) * 8);
        limb *r = reinterpret_cast<limb *>((reinterpret_cast<uintptr_t>(out.data()) + 63) & ~uintptr_t(63)) + j;
        allocation_watch_start();
        ntt48_apply(p, h, r, a.data(), storage.data(), work.data, tv, j ? act : 0);
        CHECK(allocation_watch_stop() == 0);
        CHECK_MSG(!std::memcmp(r, ref.data(), (an + bn) * 8), "linear Bailey np %u width %u: %zu x %zu (apply %u, act %zu)", np,
                  width, an, bn, j, act);
    }
    CHECK_MSG(!std::memcmp(storage.data(), keep.data(), sb) && tables.intact(),
              "linear Bailey np %u: the stored spectrum changed", np);
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    {   // the team (its first CPU the caller's)
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        team_w = cpus.size() >= 8 ? 8 : cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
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
    const unsigned small_w = team_w >= 4 ? 4 : team_w;
    const size_t ns[] = {1500, 10001, 40000, 131073};
    for (size_t n : ns) {
        if (slow && n > 10001) continue;
        for (unsigned np = 4; np <= 10; ++np) {
            one(2 * n + 3, n, np, 1);          // inv's level: K + 1 = n' + 3, n' = 2n - 2 + ...
            one(2 * n + 1, n, np, 1);          // Karp-Markstein: 2h + 1 over h
            if (small_w && np % 3 == 0) one(2 * n + 3, n, np, small_w);
            if (np % 2 == 0) {   // Bailey's layout, on the caller and on a team (including rows_stored)
                one(2 * n + 3, n, np, 1, true);
                if (np == 8) one(2 * n + 3, n, np, 1, true, true);
                if (small_w && np % 4 == 0) {
                    one(2 * n + 1, n, np, small_w, true);
                    one(2 * n + 3, n, np, small_w, true, true);
                }
            }
        }
    }
    if (team_w >= 8) {   // DualFlatTeamRun with cached A (np = 4 -> fw = 8 >= 2 * PN): full & truncated Flat middle (M2 >= 32768) and linear/ring (M2 >= 16384)
        for (const auto [an, bn] : {std::pair<size_t, size_t>{65539, 32768}, {220003, 110000}, {262147, 131072}})
            one(an, bn, 4, team_w);
        for (const auto [an, bn] : {std::pair<size_t, size_t>{20000, 20000}, {42000, 22000}, {131072, 131072}}) {
            linear(an, bn, 4, false, team_w);
            linear(an, bn, 4, true, team_w);
        }
    }
    for (size_t bn : {3000u, 20000u, 70001u})   // linear & ring Flat: the blocked tier's chunks (c, bn)
        for (unsigned np = 4; np <= 10; np += 2) {
            if (slow && bn > 20000) continue;
            linear(bn, bn, np);
            linear(2 * bn + 1, bn, np);
            linear(4 * bn - 3, bn, np);
            if (np == 4 || np == 8) {
                linear(bn, bn, np, true);
                if (small_w) linear(bn, bn, np, true, small_w);
            }
        }
    for (const auto [an, bn] : {std::pair<size_t, size_t>{20000, 20000}, {70001, 50000}, {150000, 230001}, {262144, 262144}})
        for (unsigned np : {6u, 7u, 8u, 9u}) {
            if (slow && an > 70001) continue;
            linear_bailey(an, bn, np, 1);
            if (small_w && np % 2 == 0) linear_bailey(an, bn, np, small_w);
            if (np == 7 || np == 8) linear_bailey(an, bn, np, 1, true);
            if (small_w && np == 8) linear_bailey(an, bn, np, small_w, true);
        }
    CHECK(plans >= (slow ? 10u : 40u) && applies >= 2 * plans && (!small_w || team_applies >= 8) && bailey_plans >= 4 &&
          bailey_mid_rows_plans >= (slow ? 2u : 4u) && linear_plans >= (slow ? 12u : 24u) && ring_plans >= 4u);
    CHECK(bailey_linear_plans >= (slow ? 4u : 12u) && (!small_w || bailey_linear_team >= (slow ? 2u : 6u)) &&
          bailey_rows_plans >= (slow ? 4u : 8u));
    std::printf("ntt48_spectrum_gate: %u middle plans (%u Bailey), %u applications against ntt48_execute, %u on a team "
                "of %u; %u linear Flat plans, %u ring Flat plans; linear Bailey %u alone, %u on the team (%u of rows alone); %.2f s\n", plans,
                bailey_plans, applies, team_applies, team_w, linear_plans, ring_plans, bailey_linear_plans, bailey_linear_team,
                bailey_rows_plans, gate::seconds() - t0);
    if (team_t) sbn4::team_destroy(team_t);
    return gate::finish("ntt48_spectrum_gate");
}
