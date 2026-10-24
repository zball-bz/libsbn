// SPDX-License-Identifier: LGPL-3.0-or-later
#include "region/region.hpp"
#include <sys/mman.h>
#include <unistd.h>

namespace sbn4 {

namespace {

constexpr uint64_t huge_page = uint64_t(2) << 20;

uint64_t round_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

status refused(subject about, uint64_t needed) {
    status s;
    s.c = code::insufficient;
    s.about = about;
    s.needed = needed;
    return s;
}

}  // namespace

status region::create(const region_options &o) noexcept {
    destroy();
    uint64_t total = o.bytes;
    if (!total) total = uint64_t(sysconf(_SC_PHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
    const uint64_t tables = round_up(o.table_bytes, huge_page);
    total = round_up(total, huge_page);
    if (total <= tables) return refused(subject::memory_bytes, tables + huge_page);

    void *p = MAP_FAILED;
    if (o.hugetlb) {
        // No MAP_NORESERVE: the kernel reserves the huge pages now, or refuses.
        p = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT), -1, 0);
        if (p == MAP_FAILED) return refused(subject::hugetlb_bytes, total);
    } else {
        // Over-reserve by one huge page so the base can be 2 MiB aligned for THP.
        void *raw = mmap(nullptr, total + huge_page, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) return refused(subject::address_space, total);
        const uintptr_t r = uintptr_t(raw), a = (r + huge_page - 1) & ~uintptr_t(huge_page - 1);
        if (a > r) munmap(raw, a - r);
        if (a + total < r + total + huge_page) munmap(reinterpret_cast<void *>(a + total), r + huge_page - a);
        p = reinterpret_cast<void *>(a);
        // Transparent huge pages are a default, not a request: no failure is reported.
        (void)madvise(p, total, MADV_HUGEPAGE);
    }
    uint8_t *base = static_cast<uint8_t *>(p);
    const uint64_t team_bytes = o.team.width > 1 ? round_up(team_storage_bytes(o.team), huge_page) : 0;
    if (o.team.width > 1 && (!team_bytes || total <= tables + team_bytes)) {
        munmap(p, total);
        if (!team_bytes) return team_prepare(&team_, o.team, nullptr, 0);   // its own status (unsupported width)
        return refused(subject::memory_bytes, tables + team_bytes + huge_page);
    }
    if (o.lock_stack && mlock(base + tables, total - tables) != 0) {
        munmap(p, total);
        return refused(subject::locked_bytes, total - tables);
    }
    if (team_bytes) {
        const status s = team_prepare(&team_, o.team, base + tables, team_bytes);
        if (!s.ok()) {
            munmap(p, total);
            return s;
        }
    }
    base_ = base;
    bytes_ = total;
    table_bytes_ = tables;
    hugetlb_ = o.hugetlb;
    stack_ = frame(base + tables + team_bytes, total - tables - team_bytes);
    exec_.team = team_all(team_);
    return ok_status();
}

void region::destroy() noexcept {
    if (!base_) return;
    team_destroy(team_);
    team_ = nullptr;
    exec_.team = {};
    // Rewinds poison what they release; clear that before the pages go back.
    SBN4_UNPOISON(stack_.base(), stack_.peak());
    munmap(base_, bytes_);
    base_ = nullptr;
    bytes_ = table_bytes_ = 0;
    hugetlb_ = false;
    stack_ = frame();
}

}  // namespace sbn4
