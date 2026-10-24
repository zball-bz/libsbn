// SPDX-License-Identifier: LGPL-3.0-or-later
// The memory region (allocation-needs §8, contract 02): explicit creation, a tables
// segment, a LIFO value stack with subframes, hard requests that fail with
// insufficient instead of degrading, and a default that only reserves address space. A region with a team
// (team-api.md §4): the team's storage and stacks after the tables, its exec holding every rank, a region on
// them, and creation failing as team_prepare does (an unsupported width, a CPU that cannot be used, too little room)
// with nothing left behind.
#include "region/region.hpp"
#include "support/gate.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <sched.h>
#include <vector>

namespace {

uint64_t resident_kib() {
    FILE *f = std::fopen("/proc/self/statm", "r");
    unsigned long size = 0, resident = 0;
    if (f) {
        if (std::fscanf(f, "%lu %lu", &size, &resident) != 2) resident = 0;
        std::fclose(f);
    }
    return uint64_t(resident) * 4;
}

void basic() {
    using namespace sbn4;
    region r;
    region_options o;
    o.bytes = 64 << 20;
    o.table_bytes = 3 << 20;
    CHECK(r.create(o).ok());
    CHECK(r.table_bytes() == (4 << 20));                    // rounded to 2 MiB
    CHECK(uintptr_t(r.tables()) % (2 << 20) == 0);
    frame &f = r.stack();
    CHECK(f.bytes() == (60u << 20));
    CHECK(f.base() == r.tables() + r.table_bytes());
    const frame::mark m0 = f.save();
    auto *a = f.take<uint64_t>(1000);
    CHECK(uintptr_t(a) % 64 == 0);
    auto *b = static_cast<uint8_t *>(f.take(10, 1));
    CHECK(b == reinterpret_cast<uint8_t *>(a + 1000));
    {
        frame_scope s(f);
        frame child = f.sub(1 << 20);
        CHECK(child.bytes() == (1u << 20) && child.used() == 0);
        auto *c = child.take<uint64_t>(10);
        CHECK(uintptr_t(c) >= uintptr_t(b + 10));
        std::memset(c, 1, 80);
    }
    CHECK(f.used() == 8010);
    f.rewind(m0);
    CHECK(f.used() == 0 && f.peak() >= (1u << 20));
    CHECK(f.room(64) == f.bytes());
}

void hard_requests() {
    using namespace sbn4;
    // hugetlb is a hard request: either granted, or insufficient with the bytes asked for.
    region h;
    region_options o;
    o.bytes = 8 << 20;
    o.hugetlb = true;
    const status s = h.create(o);
    CHECK(s.ok() || (s.c == code::insufficient && s.about == subject::hugetlb_bytes && s.needed == (8u << 20)));
    if (!s.ok()) std::printf("hugetlb not available here: insufficient (expected without reserved huge pages)\n");
    // Locking a small stack works within this host's MEMLOCK; the pages are then resident.
    region l;
    region_options ol;
    ol.bytes = 6 << 20;
    ol.table_bytes = 0;
    ol.lock_stack = true;
    const status sl = l.create(ol);
    CHECK(sl.ok() || (sl.c == code::insufficient && sl.about == subject::locked_bytes));
    // A region too small for its tables is refused.
    region t;
    region_options ot;
    ot.bytes = 2 << 20;
    ot.table_bytes = 2 << 20;
    CHECK(t.create(ot).c == code::insufficient);
}

void default_reserve() {
    using namespace sbn4;
    // Without an explicit size the region reserves address space only.
    const uint64_t before = resident_kib();
    region r;
    CHECK(r.create(region_options{}).ok());
    CHECK(r.bytes() >= (uint64_t(1) << 30));
    CHECK(resident_kib() < before + 4096);
    auto *p = static_cast<uint8_t *>(r.stack().take(16 << 20));
    std::memset(p, 0, 16 << 20);                            // commit on demand
    CHECK(resident_kib() >= before + 15 * 1024);
}

void with_team() {
    using namespace sbn4;
    std::vector<int> cpus;
    cpu_set_t s;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
            if (CPU_ISSET(c, &s)) cpus.push_back(c);
    if (cpus.size() < 2) return;
    region r;
    region_options o;
    o.bytes = 64 << 20;
    o.table_bytes = 2 << 20;
    o.team.cpus = cpus.data();
    o.team.width = unsigned(cpus.size());
    CHECK(r.create(o).ok() && r.team() && team_width(r.team()) == o.team.width);
    const uint64_t team_bytes = (team_storage_bytes(o.team) + (2u << 20) - 1) / (2u << 20) * (2u << 20);
    CHECK(r.stack().base() == r.tables() + r.table_bytes() + team_bytes);
    const exec e = r.exec();
    CHECK(&e.stack == &r.stack() && e.team.t == r.team() && e.team.base == 0 && e.team.width == o.team.width);
    std::atomic<unsigned> ranks{0};
    team_run(e.team, [](void *p, unsigned rank, unsigned) { static_cast<std::atomic<unsigned> *>(p)->fetch_or(1u << rank); }, &ranks);
    CHECK(ranks.load() == (1u << o.team.width) - 1);
    r.destroy();
    CHECK(!r.team());
    // Creation fails as team_prepare does, the region not created.
    o.team.width = team_max_width + 1;
    CHECK(r.create(o).c == code::unsupported && !r.team() && !r.bytes());
    std::vector<int> bad = cpus;
    bad.push_back(1023);
    o.team.cpus = bad.data();
    o.team.width = unsigned(bad.size());
    const status st = r.create(o);
    CHECK(st.c == code::insufficient && st.about == subject::threads && !r.team() && !r.bytes());
    o.team.cpus = cpus.data();
    o.team.width = unsigned(cpus.size());
    o.bytes = 4 << 20;   // the tables and the team leave no stack
    CHECK(r.create(o).c == code::insufficient && !r.bytes());
}

}  // namespace

int main() {
    basic();
    hard_requests();
    default_reserve();
    with_team();
    return gate::finish("region_gate");
}
