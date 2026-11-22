// SPDX-License-Identifier: LGPL-3.0-or-later
// Release backstops (refactor R2, bench/runs/2026-11-11_backstops; hardened 2026-11-22): frame::take enforces bounds
// and typed-count overflow via SBN4_INVARIANT in every build (S-tier local stack scratch uses frame::take_unchecked),
// backed by guard pages against out-of-bounds writes past a taken slice. Each backstop here must stop violations in
// every build, a forked child each (non-dumpable, gate::dies):
// - A, the region: no access for 64 MiB after its value stack (/proc/self/maps shows it). A child that maps a page
//   right after the stack where it can (it cannot while the guard is there) and then writes 4 KiB past what it took
//   dies; so do a take past the end (checked builds stop at take's precondition) and a take that starts past it.
// - B, the team: 256 KiB of no access below every worker stack, in a region's team and in caller storage
//   (team::guarded, the maps); a worker that recurses past its stack dies, and so does one whose single 160 KiB frame
//   starts inside its stack and ends below it (a one-page guard would be jumped); team_destroy gives the guards back
//   their access (the storage is written whole afterwards).
// - F, frame::take bounds check in every build: an exec_fork part that takes past its bytes into its sibling's (with
//   and without a team), and the C++ layer's heap scratch frame (cxx::run) taken past its bytes, stop at frame::take.
// - D, under ASan only: the C++ layer's heap scratch is tracked (mimalloc's ASan tracking in the asan variant, and a
//   poisoned 64-byte redzone after a scratch frame's bytes): a write one byte past a frame and a write to freed
//   scratch are reported.
// Mutations (README of the run): with A's mprotect, B's protect_guards, F's two checks or D's tracking removed, the
// matching cases here fail.
#include "cxx/scope.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "team/exec.hpp"
#include <cstdio>
#include <cstring>
#include <sched.h>
#include <string>
#include <vector>

namespace {

using namespace sbn4;

// The mapping of /proc/self/maps that holds address a: its permissions ("" if none) and range.
struct mapping {
    std::string perms;
    uintptr_t lo = 0, hi = 0;
};
mapping mapping_at(const void *a) {
    mapping m;
    FILE *f = std::fopen("/proc/self/maps", "r");
    if (!f) return m;
    char line[512];
    const uintptr_t x = uintptr_t(a);
    while (std::fgets(line, sizeof line, f)) {
        unsigned long lo = 0, hi = 0;
        char perms[8] = {};
        if (std::sscanf(line, "%lx-%lx %7s", &lo, &hi, perms) == 3 && x >= lo && x < hi) {
            m.perms = perms, m.lo = lo, m.hi = hi;
            break;
        }
    }
    std::fclose(f);
    return m;
}
// No access from a for at least n bytes (one or more adjacent ---p mappings).
bool no_access(const uint8_t *a, size_t n) {
    const uint8_t *p = a, *end = a + n;
    while (p < end) {
        const mapping m = mapping_at(p);
        if (m.perms.empty() || m.perms.compare(0, 3, "---")) return false;
        p = reinterpret_cast<const uint8_t *>(m.hi);
    }
    return true;
}

std::vector<int> cpus_for(unsigned width) {
    std::vector<int> all, c;
    cpu_set_t s;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &s)) all.push_back(i);
    if (all.empty()) all.push_back(0);
    for (unsigned r = 0; r < width; ++r) c.push_back(all[r % all.size()]);   // (more ranks than CPUs: shared)
    return c;
}

constexpr size_t region_guard = size_t(64) << 20;   // region.cpp stack_guard
constexpr size_t team_guard = size_t(256) << 10;    // team.cpp guard_bytes

// ---- A: the region's value stack ----
void region_guard_cases() {
    region r;
    region_options o;
    o.bytes = 64 << 20;
    CHECK(r.create(o).ok());
    frame &f = r.stack();
    uint8_t *end = f.base() + f.bytes();
    CHECK(end == r.tables() + r.bytes());
    CHECK_MSG(no_access(end, region_guard), "region: no guard after the value stack (%s at its end)",
              mapping_at(end).perms.c_str());
    // A neighbour mapped right after the stack, where the system lets it, then 4 KiB written past the take.
    CHECK_MSG(gate::dies([&] {
                  void *n = mmap(end, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
                  (void)n;   // (MAP_FAILED with EEXIST while the guard holds the address)
                  auto *p = static_cast<uint8_t *>(f.take(f.room(64), 64));
                  std::memset(p, 1, size_t(end - p) + 4096);
              }),
              "region: a write past the value stack's end did not fault");
    // A take past the end (release: unchecked), written at its last byte.
    CHECK_MSG(gate::dies([&] {
                  const size_t n = f.room(64) + (1 << 20);
                  auto *p = static_cast<volatile uint8_t *>(f.take(n, 64));
                  p[n - 1] = 1;
              }),
              "region: a take past the end did not stop");
    // A take that starts past the end (the cursor already beyond it): inside the 64 MiB guard.
    CHECK_MSG(gate::dies([&] {
                  (void)f.take(f.room(64), 64);
                  auto *p = static_cast<volatile uint8_t *>(f.take(16 << 20, 64));
                  p[0] = 1;
              }),
              "region: a take starting past the end did not stop");
    // The stack itself is untouched by all that (the children's writes stay theirs): a take to the end works.
    auto *p = static_cast<uint8_t *>(f.take(f.room(64), 64));
    std::memset(p, 2, size_t(end - p));
    f.rewind({0});
    r.destroy();
    // A hugetlb region (a hard request: granted, or insufficient where no huge pages are reserved): the same guard.
    region h;
    region_options oh;
    oh.bytes = 8 << 20;
    oh.hugetlb = true;
    if (h.create(oh).ok()) {
        uint8_t *he = h.stack().base() + h.stack().bytes();
        CHECK_MSG(no_access(he, region_guard), "hugetlb region: no guard after the value stack");
        CHECK(gate::dies([&] { static_cast<volatile uint8_t *>(he)[0] = 1; }));
    } else {
        std::printf("backstop_gate: hugetlb not available here (no reserved huge pages): its region guard not run\n");
    }
}

// ---- B: the workers' stacks ----
// One rank's stack: the worker's own frames, then recursion in 1 KiB frames, or one 160 KiB frame, at the bottom. (Each
// array's address goes to an empty asm: without it the compiler keeps only the two bytes written.)
#define KEEP(a) __asm__ volatile("" : : "r"(a) : "memory")
[[gnu::noinline]] unsigned burn(unsigned depth) {
    volatile uint8_t pad[1024];
    KEEP(pad);
    pad[0] = uint8_t(depth);
    pad[sizeof pad - 1] = 1;
    if (!depth) return pad[0];
    return burn(depth - 1) + pad[sizeof pad - 1];
}
[[gnu::noinline]] unsigned big_frame() {
    volatile uint8_t b[160 << 10];
    KEEP(b);
    b[0] = 1;
    b[sizeof b - 1] = 2;
    return b[0] + b[sizeof b - 1];
}
[[gnu::noinline]] unsigned burn_then_big(unsigned depth) {
    volatile uint8_t pad[1024];
    KEEP(pad);
    pad[0] = 1;
    if (!depth) return big_frame() + pad[0];
    return burn_then_big(depth - 1) + pad[0];
}
struct overflow_job {
    unsigned kind;    // 0: nothing, 1: recursion past the stack, 2: a 160 KiB frame across its low end
    unsigned depth;   // 1 KiB frames
    std::atomic<unsigned> sum{0};
};
void overflow_rank(void *p, unsigned rank, unsigned) {
    auto &j = *static_cast<overflow_job *>(p);
    if (rank != 1) return;
    j.sum += j.kind == 1 ? burn(j.depth) : j.kind == 2 ? burn_then_big(j.depth) : 0;
}

// A team of width 2 on storage s (64 KiB stacks), rank 1 running the job.
bool overflow_on(uint8_t *s, size_t bytes, unsigned kind, unsigned depth) {
    const std::vector<int> cpus = cpus_for(2);
    team_options o;
    o.cpus = cpus.data();
    o.width = 2;
    o.stack_bytes = 64 << 10;
    team *t = nullptr;
    if (!team_prepare(&t, o, s, bytes).ok()) return false;
    overflow_job j{kind, depth};
    team_run(team_all(t), overflow_rank, &j);
    team_destroy(t);
    return true;
}

void team_guard_cases() {
    // In caller storage (heap memory written whole first: committed, read-write).
    const std::vector<int> cpus = cpus_for(4);
    team_options o;
    o.cpus = cpus.data();
    o.width = 4;
    o.stack_bytes = 64 << 10;
    const size_t bytes = team_storage_bytes(o);
    CHECK(bytes >= 3 * (team_guard + (64u << 10)));
    std::vector<uint8_t> store(bytes, 0x5a);
    team *t = nullptr;
    CHECK(team_prepare(&t, o, store.data(), bytes).ok());
    if (t) {
        CHECK(t->guarded);
        for (unsigned r = 1; r < o.width; ++r) {
            const uint8_t *stack = static_cast<const uint8_t *>(t->stacks) + size_t(r - 1) * (team_guard + t->stack_bytes) + team_guard;
            CHECK_MSG(no_access(stack - team_guard, team_guard), "team: rank %u's guard has access", r);
            CHECK_MSG(mapping_at(stack).perms.compare(0, 2, "rw") == 0, "team: rank %u's stack not read-write", r);
        }
        overflow_job j{0, 0};
        team_run(team_all(t), overflow_rank, &j);   // (workers run normally above their guards)
        team_destroy(t);
        std::memset(store.data(), 0x33, store.size());   // every guard read-write again (a fault here otherwise)
        CHECK(mapping_at(store.data() + bytes / 2).perms.compare(0, 2, "rw") == 0);
    }
    // A region's team: guarded the same way.
    region r;
    region_options ro;
    ro.bytes = 64 << 20;
    ro.team = o;
    CHECK(r.create(ro).ok() && r.team() && r.team()->guarded);
    if (r.team())
        for (unsigned q = 1; q < o.width; ++q)
            CHECK(no_access(static_cast<const uint8_t *>(r.team()->stacks) + size_t(q - 1) * (team_guard + r.team()->stack_bytes),
                            team_guard));
    r.destroy();
    // A worker running past its stack dies, in caller storage and in a region (each child makes its own team). Not
    // under ASan: its frames are instrumented and the arrays may live on its fake stack (stack_gate skips the same).
    if (gate::asan) return;
    team_options o2;
    o2.width = 2;
    o2.stack_bytes = 64 << 10;
    const size_t b2 = team_storage_bytes(o2);
    std::vector<uint8_t> s2(b2, 0);
    CHECK_MSG(gate::dies([&] { (void)overflow_on(s2.data(), b2, 1, 2 * 64); }), "team: a worker recursing past its stack did not fault");
    CHECK_MSG(gate::dies([&] { (void)overflow_on(s2.data(), b2, 2, 16); }),
              "team: a worker's 160 KiB frame across its stack's low end did not fault");
    CHECK_MSG(gate::dies([&] {
                  region rr;
                  region_options q;
                  q.bytes = 32 << 20;
                  const std::vector<int> c = cpus_for(2);
                  q.team.cpus = c.data(), q.team.width = 2, q.team.stack_bytes = 64 << 10;
                  if (!rr.create(q).ok()) return;
                  overflow_job j{1, 2 * 64};
                  team_run(rr.exec().team, overflow_rank, &j);
              }),
              "team: a region's worker recursing past its stack did not fault");
    // (and the same team without an overflow returns: the cases above die of the overflow, not of the setup)
    CHECK(!gate::dies([&] {
        if (!overflow_on(s2.data(), b2, 1, 16)) _exit(3);
    }));
    CHECK(!gate::dies([&] {
        if (!overflow_on(s2.data(), b2, 0, 0)) _exit(3);
    }));
}

// ---- F: frame::take bounds check in every build ----
struct fork_ctx {
    size_t take0;
};
void fork_part(void *p, unsigned part, const exec &e) {
    const auto &c = *static_cast<const fork_ctx *>(p);
    if (part == 0) (void)e.stack.take(c.take0, 64);   // (checked in every build: stops before touching part 1's frame)
}
void retire_cases() {
    region r;
    region_options o;
    o.bytes = 32 << 20;
    CHECK(r.create(o).ok());
    // within its bytes: returns
    CHECK(!gate::dies([&] {
        fork_ctx c{4096};
        exec_fork(r.exec(), 1, 4096, 4096, fork_part, &c);
    }));
    CHECK_MSG(gate::dies([&] {
                  fork_ctx c{8192};
                  exec_fork(r.exec(), 1, 4096, 4096, fork_part, &c);
              }),
              "exec_fork: a part past its frame was not stopped");
    // on a team of two: part 1 on the worker
    CHECK_MSG(gate::dies([&] {
                  region rt;
                  region_options q = o;
                  const std::vector<int> c2 = cpus_for(2);
                  q.team.cpus = c2.data(), q.team.width = 2;
                  if (!rt.create(q).ok()) return;
                  fork_ctx c{8192};
                  exec_fork(rt.exec(), 1, 4096, 4096, fork_part, &c);
              }),
              "exec_fork on a team: a part past its frame was not stopped");
    // the C++ layer's heap scratch: insufficient on the empty frame (needed 4096), then 8192 taken on the heap frame
    const auto run_with = [](size_t take) {
        cxx::run([take](const exec &e) -> status {
            if (e.stack.bytes() < 4096) return status{code::insufficient, subject::memory_bytes, 0, 4096, 0};
            (void)e.stack.take(take, 64);
            return ok_status();
        });
    };
    CHECK(!gate::dies([&] { run_with(4096); }));
    CHECK_MSG(gate::dies([&] { run_with(8192); }), "cxx::run: a heap scratch frame past its bytes was not stopped");
    // typed frame::take<uint64_t> multiplication overflow must abort in every build
    CHECK_MSG(gate::dies([&] {
                  alignas(64) uint8_t buf[128];
                  frame f(buf, sizeof buf);
                  const volatile size_t n = (SIZE_MAX / sizeof(uint64_t)) + 1;
                  (void)f.take<uint64_t>(n);
              }),
              "frame::take<T>: count * sizeof(T) overflow was not stopped");
}

// ---- D: heap scratch under ASan ----
void heap_tracking_cases() {
    if (!gate::asan) return;
    CHECK_MSG(gate::dies([] {
                  cxx::run([](const exec &e) -> status {
                      if (e.stack.bytes() < 4096) return status{code::insufficient, subject::memory_bytes, 0, 4096, 0};
                      auto *p = static_cast<volatile uint8_t *>(e.stack.take(4096, 64));
                      p[4096] = 1;   // one byte past the frame (and past the take)
                      return ok_status();
                  });
              }),
              "asan: a write past a heap scratch frame was not reported");
    CHECK_MSG(gate::dies([] {
                  auto *p = static_cast<volatile uint8_t *>(cxx::scratch_new(4096));
                  cxx::scratch_free(const_cast<uint8_t *>(p));
                  p[64] = 1;   // freed scratch
              }),
              "asan: a write to freed heap scratch was not reported");
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    if (gate::tsan) {   // (forked children of a threaded process under TSan: not run)
        std::printf("backstop_gate: skipped under TSan\n");
        return gate::finish("backstop_gate");
    }
    region_guard_cases();
    team_guard_cases();
    retire_cases();
    heap_tracking_cases();
    std::printf("backstop_gate: %.2f s\n", gate::seconds() - t0);
    return gate::finish("backstop_gate");
}
