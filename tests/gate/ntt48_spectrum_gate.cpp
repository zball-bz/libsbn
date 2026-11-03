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
unsigned plans = 0, applies = 0, team_applies = 0, bailey_plans = 0;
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

void one(size_t an, size_t bn, unsigned np, unsigned width, bool bailey = false) {
    using namespace sbn4::plan;
    ntt48_plan p;
    if (!ntt48_query_middle(an, bn, np, p, width, bailey).ok()) return;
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
        if (j) std::memset(a.data() + an / 2, 0, (an - an / 2) * 8);   // the correction's shape: zeros above
        ntt48_execute(p, h, ref.data(), a.data(), b.data(), work.data, tv);
        gate::guarded<limb> r(len);
        allocation_watch_start();
        ntt48_apply(p, h, r.data(), a.data(), storage.data(), work.data, tv);
        CHECK(allocation_watch_stop() == 0 && r.intact());
        CHECK_MSG(!std::memcmp(r.data(), ref.data(), len * 8), "np %u width %u: %zu x %zu (apply %u)", np, width, an, bn, j);
        ++(width > 1 ? team_applies : applies);
    }
    CHECK_MSG(!std::memcmp(storage.data(), keep.data(), sb) && tables.intact(), "np %u: the stored spectrum changed", np);
}

// A linear Flat product (docs/design/unbalanced.md): b stored once, two products with different a, each bit for bit
// ntt48_execute's, the stored spectrum unchanged.
unsigned linear_plans = 0;
void linear(size_t an, size_t bn, unsigned np) {
    using namespace sbn4::plan;
    ntt48_plan p;
    if (!ntt48_query_candidate(an, bn, false, np, true, p).ok()) return;
    const uint64_t sb = ntt48_spectrum_bytes(p);
    CHECK(p.flat && !p.middle && sb > 0);
    if (!sb) return;
    ++linear_plans;
    const size_t page = gate::page_bytes(), align = p.work_alignment > page ? p.work_alignment : page;
    gate::guarded<uint8_t> tables(p.table_bytes), storage(sb);
    aligned_span work(p.work_bytes, align), out0((an + bn) * 8, 64), out1((an + bn) * 8, 64);
    sbn4::frame tf(tables.data(), p.table_bytes);
    const void *h = ntt48_prepare(p, tf);
    vec b(bn);
    fill(b.data(), bn, np);
    allocation_watch_start();
    ntt48_forward(p, h, storage.data(), b.data(), work.data);
    CHECK(allocation_watch_stop() == 0 && storage.intact());
    const std::vector<uint8_t> keep(storage.data(), storage.data() + sb);
    for (unsigned j = 0; j < 2; ++j) {
        vec a(an);
        fill(a.data(), an, np + 1 + j);
        auto *r0 = static_cast<limb *>(out0.data), *r1 = static_cast<limb *>(out1.data);
        ntt48_execute(p, h, r0, a.data(), b.data(), work.data);
        allocation_watch_start();
        ntt48_apply(p, h, r1, a.data(), storage.data(), work.data);
        CHECK(allocation_watch_stop() == 0);
        CHECK_MSG(!std::memcmp(r0, r1, (an + bn) * 8), "linear np %u: %zu x %zu (apply %u)", np, an, bn, j);
    }
    CHECK_MSG(!std::memcmp(storage.data(), keep.data(), sb) && tables.intact(), "linear np %u: the stored spectrum changed", np);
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
        ntt48_execute(p, h, ref.data(), a.data(), b.data(), work.data, tv);
        limb *r = reinterpret_cast<limb *>((reinterpret_cast<uintptr_t>(out.data()) + 63) & ~uintptr_t(63)) + j;
        allocation_watch_start();
        ntt48_apply(p, h, r, a.data(), storage.data(), work.data, tv);
        CHECK(allocation_watch_stop() == 0);
        CHECK_MSG(!std::memcmp(r, ref.data(), (an + bn) * 8), "linear Bailey np %u width %u: %zu x %zu (apply %u)", np,
                  width, an, bn, j);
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
    const size_t ns[] = {1500, 10001, 40000, 131073};
    for (size_t n : ns) {
        if (slow && n > 10001) continue;
        for (unsigned np = 4; np <= 10; ++np) {
            one(2 * n + 3, n, np, 1);          // inv's level: K + 1 = n' + 3, n' = 2n - 2 + ...
            one(2 * n + 1, n, np, 1);          // Karp-Markstein: 2h + 1 over h
            if (team_t && np % 3 == 0) one(2 * n + 3, n, np, team_w);
            if (np % 2 == 0) {   // Bailey's layout, on the caller and on a team
                one(2 * n + 3, n, np, 1, true);
                if (team_t && np % 4 == 0) one(2 * n + 1, n, np, team_w, true);
            }
        }
    }
    for (size_t bn : {3000u, 20000u, 70001u})   // linear Flat: the blocked tier's chunks (c, bn), c from bn to 4 bn
        for (unsigned np = 4; np <= 10; np += 2) {
            if (slow && bn > 20000) continue;
            linear(bn, bn, np);
            linear(2 * bn + 1, bn, np);
            linear(4 * bn - 3, bn, np);
        }
    for (const auto [an, bn] : {std::pair<size_t, size_t>{20000, 20000}, {70001, 50000}, {150000, 230001}, {262144, 262144}})
        for (unsigned np : {6u, 7u, 8u, 9u}) {
            if (slow && an > 70001) continue;
            linear_bailey(an, bn, np, 1);
            if (team_t && np % 2 == 0) linear_bailey(an, bn, np, team_w);
            if (np == 7 || np == 8) linear_bailey(an, bn, np, 1, true);
            if (team_t && np == 8) linear_bailey(an, bn, np, team_w, true);
        }
    CHECK(plans >= (slow ? 10u : 40u) && applies >= 2 * plans && (!team_t || team_applies >= 8) && bailey_plans >= 4 &&
          linear_plans >= (slow ? 12u : 24u));
    CHECK(bailey_linear_plans >= (slow ? 4u : 12u) && (!team_t || bailey_linear_team >= (slow ? 2u : 6u)) &&
          bailey_rows_plans >= (slow ? 4u : 8u));
    std::printf("ntt48_spectrum_gate: %u middle plans (%u Bailey), %u applications against ntt48_execute, %u on a team "
                "of %u; %u linear Flat plans; linear Bailey %u alone, %u on the team (%u of rows alone); %.2f s\n", plans,
                bailey_plans, applies, team_applies, team_w, linear_plans, bailey_linear_plans, bailey_linear_team,
                bailey_rows_plans, gate::seconds() - t0);
    if (team_t) sbn4::team_destroy(team_t);
    return gate::finish("ntt48_spectrum_gate");
}
