// SPDX-License-Identifier: LGPL-3.0-or-later
// L-tier NTT48 (contracts 02, 03, 05): products correct against the independent oracle across
// Flat and Bailey shapes and squares; the quote is complete (tables and workspace exactly as
// quoted, each ending at a guard page); prepare and execute allocate nothing; the query is pure
// (byte-identical plans, also from another thread); the budget ladder returns the first
// candidate that fits, or insufficient with the smallest need; impossible sizes return
// unsupported instead of aborting; execute's stack stays within the declared bound. Bailey on a team
// (2026-10-24): products of forced Bailey and Flat (whole primes per rank) candidates on teams of 2, 3, 4 and 12
// ranks, correct and allocation-free; with a thread limit the team rule's plans take at most that many ranks.
#include "plan/ntt48.hpp"
#include "gen/entries.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include "support/oracle.hpp"
#include <algorithm>
#include <cstring>
#include <sched.h>
#include <thread>
#include <vector>

namespace {

using sbn4::core::limb;
gate::rng R(0x5eed0048);
uint64_t prime_state = 48;
unsigned bailey_np = 0;             // a forced Bailey candidate (squares go through the square tile's leaf)
unsigned flat_np = 0;               // a forced Flat candidate
unsigned lean_group = 0;            // with bailey_np: the lean step's candidate in prime groups of this many
sbn4::team *team_now = nullptr;     // the team products run on (width_now ranks), or none
unsigned width_now = 1;

sbn4::status query(size_t an, size_t bn, bool square, sbn4::plan::ntt48_plan &p) {
    if (bailey_np && lean_group) return sbn4::plan::ntt48_query_lean(an, bn, bailey_np, lean_group, p, width_now);
    if (bailey_np) return sbn4::plan::ntt48_query_candidate(an, bn, square, bailey_np, false, p, width_now);
    if (flat_np) return sbn4::plan::ntt48_query_candidate(an, bn, square, flat_np, true, p, width_now);
    sbn4::plan::ntt48_limits l;
    l.threads = width_now;
    return sbn4::plan::ntt48_query(an, bn, square, l, p);
}

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof s, &s) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &s)) out.push_back(c);
    return out;
}

void fill(limb *p, size_t n, unsigned pattern) {
    for (size_t i = 0; i < n; ++i) p[i] = pattern % 3 == 0 ? R() : pattern % 3 == 1 ? ~limb(0) : (R() | (limb(1) << 63));
    if (n) p[n - 1] |= limb(1) << 63;
}

// A span of `bytes` (a multiple of the page size and of `align`) starting at an `align`
// boundary and ending at a PROT_NONE page; the bytes before it in its first page are unused.
struct aligned_span {
    uint8_t *map = nullptr, *data = nullptr;
    size_t map_bytes = 0, bytes = 0;
    aligned_span(size_t n, size_t align) : bytes(n) {
        const size_t page = gate::page_bytes();
        map_bytes = n + align + page;
        map = static_cast<uint8_t *>(mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map == MAP_FAILED) abort();
        data = reinterpret_cast<uint8_t *>((uintptr_t(map) + align - 1) & ~uintptr_t(align - 1));
        mprotect(data + n, page, PROT_NONE);
    }
    ~aligned_span() { munmap(map, map_bytes); }
};

bool product(size_t an, size_t bn, bool square, unsigned pattern, size_t *stack = nullptr) {
    sbn4::plan::ntt48_plan p;
    const sbn4::status s = query(an, bn, square, p);
    CHECK_MSG(s.ok(), "query %zu x %zu", an, bn);
    if (!s.ok()) return false;
    // Purity: the same query again, and from another thread, gives the same bytes.
    sbn4::plan::ntt48_plan again, other;
    query(an, bn, square, again);
    std::thread t([&] { query(an, bn, square, other); });
    t.join();
    CHECK(!std::memcmp(&p, &again, sizeof p) && !std::memcmp(&p, &other, sizeof p));
    if (square) bn = an;
    std::vector<limb> a(an), b(square ? 0 : bn);
    fill(a.data(), an, pattern);
    if (!square) fill(b.data(), bn, pattern + 1);
    const std::vector<limb> keep_a = a, keep_b = b;
    // Tables exactly as quoted and the workspace rounded to its alignment, each ending at a
    // guard page: a write past the quote faults.
    const size_t page = gate::page_bytes();
    const size_t align = p.work_alignment > page ? p.work_alignment : page;
    const size_t work = (p.work_bytes + align - 1) / align * align;
    gate::guarded<uint8_t> tables(p.table_bytes);
    aligned_span workspace(work, align);
    CHECK((uintptr_t(tables.data()) & 63) == 0);
    void *wbase = workspace.data;
    sbn4::frame tf(tables.data(), p.table_bytes);
    allocation_watch_start();
    const void *handle = sbn4::plan::ntt48_prepare(p, tf, sbn4::team_view{stack ? nullptr : team_now, 0, width_now});
    CHECK(allocation_watch_stop() == 0);
    CHECK(tf.used() <= p.table_bytes);
    // Outputs at a line and 16, 40, 8 bytes past it in turn (malloc's large blocks: 16 bytes past a page), the words
    // around them untouched: the L tier writes any r (2026-10-31; before, mul.cpp copied unaligned outputs).
    static constexpr unsigned shifts[] = {0, 2, 5, 1};
    static unsigned turn = 0;
    std::vector<limb> r_store(an + bn + 16, 0x5a5a5a5a5a5a5a5aull);
    limb *r = r_store.data();
    while (uintptr_t(r) & 63) ++r;
    r += shifts[turn++ % 4];
    if (stack) {
        const size_t base = gate::on_guarded_stack(1 << 20, [] {});
        *stack = gate::on_guarded_stack(1 << 20, [&] { sbn4::plan::ntt48_execute(p, handle, r, a.data(), b.data(), wbase); }) - base;
    } else {
        allocation_watch_start();
        sbn4::plan::ntt48_execute(p, handle, r, a.data(), square ? nullptr : b.data(), wbase,
                                  sbn4::team_view{team_now, 0, width_now});
        CHECK(allocation_watch_stop() == 0);
    }
    const limb *bp = square ? a.data() : b.data();
    const bool ok = oracle::product_matches(a.data(), an, bp, bn, r, an + bn, 2, prime_state);
    CHECK_MSG(ok, "%s %zu x %zu pattern %u: np %u T %u flat %u fused %u C 2^%u M2 2^%u streamed %u borrow %u width %u lean %u",
              square ? "sqr" : "mul", an, bn, pattern, p.np, p.trunk_bits, p.flat, p.fused, p.column_log, p.row_log,
              p.streamed, p.borrow_output, p.width, p.lean);
    CHECK(bailey_np || flat_np ? p.width == width_now : p.width >= 1 && p.width <= width_now);
    CHECK(a == keep_a && b == keep_b && tables.intact());
    for (const limb *w = r_store.data(); w < r_store.data() + r_store.size(); ++w)
        if (w < r || w >= r + an + bn) CHECK_MSG(*w == 0x5a5a5a5a5a5a5a5aull, "a word around the output %zu x %zu", an, bn);
    return ok;
}

// The middle recipe's execute stack on a guarded stack (its windows: mulmid_gate), in tables and work of exactly its
// quote.
size_t middle_stack(size_t n, unsigned np, bool bailey = false) {
    sbn4::plan::ntt48_plan p;
    CHECK(sbn4::plan::ntt48_query_middle(2 * n - 1, n, np, p, 1, bailey).ok() && p.middle && p.flat == !bailey);
    std::vector<limb> a(2 * n - 1), b(n), r(n + 8);
    fill(a.data(), a.size(), 0);
    fill(b.data(), n, 1);
    const size_t page = gate::page_bytes(), align = p.work_alignment > page ? p.work_alignment : page;
    gate::guarded<uint8_t> tables(p.table_bytes);
    aligned_span workspace((p.work_bytes + align - 1) / align * align, align);
    sbn4::frame tf(tables.data(), p.table_bytes);
    const void *handle = sbn4::plan::ntt48_prepare(p, tf);
    const size_t base = gate::on_guarded_stack(1 << 20, [] {});
    const size_t used = gate::on_guarded_stack(1 << 20, [&] {
        sbn4::plan::ntt48_execute(p, handle, r.data(), a.data(), b.data(), workspace.data);
    }) - base;
    CHECK_MSG(used <= p.stack_bytes && tables.intact(), "middle stack %zu > declared %llu at %zu limbs", used,
              (unsigned long long)p.stack_bytes, n);
    return used;
}

void ladder() {
    const size_t n = 100000;
    sbn4::plan::ntt48_plan best, p;
    CHECK(sbn4::plan::ntt48_query(n, n, false, {}, best).ok() && best.ladder_step == 0);
    const uint64_t need = best.work_bytes + best.table_bytes;
    sbn4::plan::ntt48_limits l;
    l.memory_bytes = need;
    CHECK(sbn4::plan::ntt48_query(n, n, false, l, p).ok() && !std::memcmp(&p, &best, sizeof p));
    // Too little for every candidate: insufficient, reporting the smallest need of the ladder.
    l.memory_bytes = 4096;
    const sbn4::status s = sbn4::plan::ntt48_query(n, n, false, l, p);
    CHECK(s.c == sbn4::code::insufficient && s.about == sbn4::subject::memory_bytes && s.limit == 4096);
    CHECK(s.needed > 4096 && s.needed <= need);
    l.memory_bytes = s.needed;
    CHECK(sbn4::plan::ntt48_query(n, n, false, l, p).ok() && p.work_bytes + p.table_bytes <= s.needed);
    l.memory_bytes = s.needed - 1;
    CHECK(sbn4::plan::ntt48_query(n, n, false, l, p).c == sbn4::code::insufficient);
    // The lean steps (2026-11-07), queries at a size past Flat's length and the rule's table (2^24 limbs each: the
    // ladder ranks Bailey plans alone): below every plan of all primes at once, a lean plan in prime groups; at the
    // smallest need one of groups of 1; squares have none
    const size_t nb = size_t(1) << 24;
    uint64_t all_once = UINT64_MAX;
    for (unsigned np = 4; np <= 10; ++np) {
        CHECK(!sbn4::plan::ntt48_query_candidate(nb, nb, false, np, true, p).ok());
        if (sbn4::plan::ntt48_query_candidate(nb, nb, false, np, false, p).ok())
            all_once = std::min<uint64_t>(all_once, p.work_bytes + p.table_bytes);
    }
    l.memory_bytes = all_once - 1;
    CHECK(sbn4::plan::ntt48_query(nb, nb, false, l, p).ok() && p.lean >= 1 && !p.flat && !p.fused &&
          p.work_bytes + p.table_bytes <= l.memory_bytes);
    l.memory_bytes = 4096;
    const sbn4::status sl = sbn4::plan::ntt48_query(nb, nb, false, l, p);
    CHECK(sl.c == sbn4::code::insufficient && sl.needed < all_once);
    l.memory_bytes = sl.needed;
    CHECK(sbn4::plan::ntt48_query(nb, nb, false, l, p).ok() && p.lean == 1);
    sbn4::plan::ntt48_plan sq;
    CHECK(sbn4::plan::ntt48_query(nb, nb, true, {}, sq).ok());
    l.memory_bytes = sq.work_bytes + sq.table_bytes - 1;
    CHECK(sbn4::plan::ntt48_query(nb, nb, true, l, p).c == sbn4::code::insufficient || !p.lean);
    // A size no prime count can transform: unsupported with a limit id, no abort.
    const sbn4::status u = sbn4::plan::ntt48_query(size_t(1) << 45, size_t(1) << 45, false, {}, p);
    CHECK(u.c == sbn4::code::unsupported && u.about == sbn4::subject::size_limit);
    std::printf("ntt48_gate: ladder at %zu limbs: first quote %.1f MiB, smallest %.1f MiB; 2^45 limbs: unsupported (limit %u)\n", n,
                double(need) / 1048576, double(s.needed) / 1048576, u.value);
}

}  // namespace

// Contract 03 "CRT 最大项数" (ntt48_crt_gate: this source with the argument crt, its own 5 s): for each prime count
// (Flat forced), the largest balanced size before the planner's trunk width steps down (86080 limbs at 4 primes ..
// 180171 at 10, 2026-11-07): there m (2^T - 1)^2 is closest below the primes' product; all-ones operands (every trunk
// 2^T - 1: the middle coefficients at the bound's most) multiplied and squared against the reference.
void crt_capacity() {
    unsigned cases = 0;
    const unsigned np_top = gate::asan || gate::tsan ? 5 : 10;
    for (unsigned np = 4; np <= np_top; ++np) {
        flat_np = np;
        auto T_at = [&](size_t n) {
            sbn4::plan::ntt48_plan p;
            return query(n, n, false, p).ok() ? int(p.trunk_bits) : -1;
        };
        size_t lo = 4096, hi = 1 << 19;   // T_at(lo) the widest, T_at(hi) narrower
        const int top = T_at(lo);
        CHECK(top > 0 && T_at(hi) < top);
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            (T_at(mid) == top ? lo : hi) = mid;
        }
        CHECK(product(lo, lo, false, 1) && product(lo, lo, true, 1));
        cases += 2;
    }
    flat_np = 0;
    std::printf("ntt48_crt_gate: CRT capacity, %u all-ones products at the last size of the widest trunk (np 4..%u)\n",
                cases, np_top);
}

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    if (argc > 1 && !std::strcmp(argv[1], "crt")) {
        crt_capacity();
        std::printf("ntt48_crt_gate: %.2f s\n", gate::seconds() - t0);
        return gate::finish("ntt48_crt_gate");
    }
    size_t ran = 0;
    // Balanced, 2:1, unbalanced, squares (the rule names Flat at all of them).
    for (size_t n : {16384, 24577, 40000, 65536, 100003, 262144, 524288, 524289, 700001})
        for (unsigned shape = 0; shape < 3; ++shape) {
            const size_t an = n, bn = shape == 0 ? n : shape == 1 ? n / 2 + 1 : 2000;
            ran += product(an, bn, false, unsigned(n + shape));
            if (shape == 0) ran += product(an, an, true, unsigned(n));
        }
    // Rule points of Flat with 6, 7, 9 and 10 primes (decoded once from 2.8M total limbs) and Bailey with 8 and 9
    // primes (balanced). (Serial products: not under the sanitizers, which see them at the smaller sizes.)
    if (!gate::asan && !gate::tsan)
        for (size_t n : {1095000, 1143480, 1763488, 4016479, 5680159, 6194258}) {
            ran += product(n, n, false, unsigned(n));
            if (n == 1763488 || n == 4016479) ran += product(n, n, true, unsigned(n));
        }
    // Forced Bailey products and squares (the square tile's symmetric leaf).
    for (unsigned np : {6u, 8u, 10u}) {
        bailey_np = np;
        ran += product(300000, 300000, false, 7 + np);
        ran += product(300000, 300000, true, 9 + np);
    }
    // The lean step's products (2026-11-07): prime groups of 1, 2, 3 and 4, balanced and unbalanced, against the
    // reference as every other plan
    static constexpr unsigned lean_cases[][2] = {{5, 2}, {8, 1}, {8, 3}, {10, 1}};   // primes, group
    for (const auto &c : lean_cases) {
        if (gate::tsan) break;   // (serial: the teams' lean products below)
        bailey_np = c[0], lean_group = c[1];
        ran += product(300000, lean_group == 1 ? 120001 : 300000, false, 51 + c[0] + c[1]);
    }
    lean_group = 0;
    bailey_np = 0;
    // Forced Flat decoded once for all primes with A's spectrum packed (from 2.8M total limbs).
    if (!gate::asan && !gate::tsan)
        for (unsigned np : {8u, 10u}) {
            flat_np = np;
            ran += product(1500000, 1500000, false, 11 + np);
            ran += product(1500000, 1500000, true, 13 + np);
            ran += product(1500000, 1300001, false, 15 + np);
        }
    if (!gate::asan && !gate::tsan)
        for (unsigned np : {6u, 7u, 9u}) {   // packed A with decode once from 2.8M (6, 7, 9 primes)
            flat_np = np;
            ran += product(1500000, 1400000, false, 17 + np);
        }
    flat_np = 0;
    // Bailey on teams of 2, 3 and 4 ranks (the CPUs this gate may use): row strips, tile chunks, fused row ranges.
    {
        const std::vector<int> cpus = allowed_cpus();
        cpu_set_t self;
        CPU_ZERO(&self);
        CPU_SET(cpus[0], &self);
        sched_setaffinity(0, sizeof self, &self);
        unsigned on_team = 0;
        for (unsigned w = 2; w <= 4 && w <= cpus.size(); ++w) {
            sbn4::team_options o;
            o.cpus = cpus.data();
            o.width = w;
            std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
            sbn4::team *t = nullptr;
            CHECK(sbn4::team_prepare(&t, o, store.data(), store.size()).ok());
            team_now = t;
            width_now = w;
            const uint64_t before = sbn4::team_regions(t);
            for (unsigned np : {6u, 8u, 10u}) {
                bailey_np = np;
                ran += product(300000, 300000, false, 21 + np + w);
                ran += product(300000, 300000, true, 23 + np + w);
                ran += product(300000, 120001, false, 25 + np + w);
                ran += product(40000, 40000, false, 27 + np + w);   // C / 16 row strips fewer than ranks
            }
            for (unsigned np : {6u, 10u}) {   // the lean step's products: one region per prime group
                if (np == 10 && w != 3) continue;
                bailey_np = np;
                lean_group = np == 6 ? 1 : 3;
                ran += product(gate::tsan ? 160000 : 300000, 120001, false, 61 + np + w);
                if (w == 4) ran += product(40000, 40000, false, 63 + np + w);
                lean_group = 0;
            }
            bailey_np = 0;
            for (unsigned np : {5u, 8u}) {   // Flat by whole primes, then the emit chunks
                flat_np = np;
                ran += product(100000, 100000, false, 41 + np + w);
                ran += product(100000, 100000, true, 43 + np + w);
                ran += product(100000, 30001, false, 45 + np + w);
            }
            flat_np = 0;
            {   // the team rule: a team plan on at most the thread limit (measured: a team beats the serial tier from 2^16
                // total limbs at every width); beyond its table the one-thread rule's Bailey takes the limit
                sbn4::plan::ntt48_plan p;
                sbn4::plan::ntt48_limits l;
                l.threads = w;
                for (size_t n : {size_t(40000), size_t(1500000), size_t(1) << 22}) {
                    CHECK(sbn4::plan::ntt48_query(n, n, false, l, p).ok() && p.width >= 2 && p.width <= w);
                    CHECK(sbn4::plan::ntt48_query(n, n, true, l, p).ok() && p.width >= 2 && p.width <= w);
                }
                CHECK(sbn4::plan::ntt48_query(size_t(1) << 24, size_t(1) << 24, false, l, p).ok() && !p.flat &&
                      p.width >= 2 && p.width <= w);
                l.threads = 1;
                CHECK(sbn4::plan::ntt48_query(1500000, 1500000, false, l, p).ok() && p.flat && p.width == 1);
            }
            on_team += unsigned(sbn4::team_regions(t) - before);
            sbn4::team_destroy(t);
            team_now = nullptr;
            width_now = 1;
        }
        {   // more ranks than the fused pass has row grains (C = 64: 8 grains of 8 rows, 4 of 16) and than strips:
            // a team of 12 on these CPUs (each several times; the waits yield)
            std::vector<int> twelve;
            for (unsigned r = 0; r < 12; ++r) twelve.push_back(cpus[r % cpus.size()]);
            sbn4::team_options o;
            o.cpus = twelve.data();
            o.width = 12;
            o.spin_ns = 2000;
            std::vector<uint8_t> store(sbn4::team_storage_bytes(o));
            sbn4::team *t = nullptr;
            CHECK(sbn4::team_prepare(&t, o, store.data(), store.size()).ok());
            team_now = t;
            width_now = 12;
            const uint64_t before = sbn4::team_regions(t);
            for (unsigned np : {4u, 8u}) {
                bailey_np = np;
                ran += product(32768, 32768, false, 33 + np);
                ran += product(32768, 30001, false, 35 + np);
            }
            bailey_np = 0;
            flat_np = 6;   // Dual-Flat (fw >= 2 * np) on 12 ranks: mul (all variants), sqr/ring/cached (!tsan)
            const size_t dn = gate::tsan ? 4096 : 16384;   // M2 >= 512 > CR_BLK_MIN = 64 in both cases
            ran += product(dn, dn, false, 47);
            if (!gate::tsan) ran += product(dn, dn, true, 48);
            flat_np = 0;
            if (!gate::tsan) {   // Dual-Flat full ring (g.full == true) and cached linear ntt48_apply on 12 ranks (np = 6)
                sbn4::plan::ntt48_plan pr, pr_ser, pc, pc_ser;
                CHECK(sbn4::plan::ntt48_query_ring(16384, 16384, 16384, 6, pr, 12).ok() && pr.ring && pr.width == 12);
                CHECK(sbn4::plan::ntt48_query_ring(16384, 16384, 16384, 6, pr_ser, 1).ok() && pr_ser.ring);
                const size_t rc = sbn4::plan::ntt48_ring_limbs(pr);
                CHECK(rc == sbn4::plan::ntt48_ring_limbs(pr_ser));
                std::vector<limb> a(16384), b(16384), r_par(rc), r_ser(rc);
                fill(a.data(), a.size(), 51);
                fill(b.data(), b.size(), 52);
                const size_t page = gate::page_bytes();
                const size_t align = pr.work_alignment > page ? pr.work_alignment : page;
                gate::guarded<uint8_t> tab(pr.table_bytes), stab(pr_ser.table_bytes);
                aligned_span work((pr.work_bytes + align - 1) / align * align, align);
                aligned_span swork((pr_ser.work_bytes + align - 1) / align * align, align);
                sbn4::frame tf(tab.data(), pr.table_bytes), stf(stab.data(), pr_ser.table_bytes);
                const void *h = sbn4::plan::ntt48_prepare(pr, tf, sbn4::team_view{t, 0, 12});
                const void *hs = sbn4::plan::ntt48_prepare(pr_ser, stf);
                sbn4::plan::ntt48_execute(pr, h, r_par.data(), a.data(), b.data(), work.data, sbn4::team_view{t, 0, 12});
                sbn4::plan::ntt48_execute(pr_ser, hs, r_ser.data(), a.data(), b.data(), swork.data);
                CHECK_MSG(r_par == r_ser, "Dual-Flat ring np 6 w 12 differs from serial");
                // Cached linear ntt48_apply on Dual-Flat (np = 6, w = 12)
                CHECK(sbn4::plan::ntt48_query_candidate(16384, 16384, false, 6, true, pc, 12).ok() && pc.width == 12);
                CHECK(sbn4::plan::ntt48_query_candidate(16384, 16384, false, 6, true, pc_ser, 1).ok());
                const size_t calign = pc.work_alignment > page ? pc.work_alignment : page;
                gate::guarded<uint8_t> ctab(pc.table_bytes), cstab(pc_ser.table_bytes);
                aligned_span cwork((pc.work_bytes + calign - 1) / calign * calign, calign);
                aligned_span cswork((pc_ser.work_bytes + calign - 1) / calign * calign, calign);
                aligned_span spec((sbn4::plan::ntt48_spectrum_bytes(pc) + page - 1) / page * page, page);
                sbn4::frame ctf(ctab.data(), pc.table_bytes), cstf(cstab.data(), pc_ser.table_bytes);
                const void *ch = sbn4::plan::ntt48_prepare(pc, ctf, sbn4::team_view{t, 0, 12});
                const void *chs = sbn4::plan::ntt48_prepare(pc_ser, cstf);
                sbn4::plan::ntt48_forward(pc, ch, spec.data, b.data(), cwork.data, sbn4::team_view{t, 0, 12});
                std::vector<limb> ap_raw(32768 + 16), as_raw(32768 + 16);
                limb *ap = ap_raw.data(), *as = as_raw.data();
                while (uintptr_t(ap) & 63) ++ap;
                while (uintptr_t(as) & 63) ++as;
                sbn4::plan::ntt48_apply(pc, ch, ap, a.data(), spec.data, cwork.data, sbn4::team_view{t, 0, 12});
                sbn4::plan::ntt48_apply(pc_ser, chs, as, a.data(), spec.data, cswork.data);
                CHECK_MSG(!std::memcmp(ap, as, 32768 * sizeof(limb)), "Dual-Flat cached apply np 6 w 12 differs from serial");
            }
            {   // Non-power-of-two ntt48_query widths (3, 5, 6, 7, 9, 10, 12, 14, 17, 20, 24, 32): <= 16 scales, >= 16 caps at 16
                sbn4::plan::ntt48_plan p;
                for (unsigned tw : {3u, 5u, 6u, 7u, 9u, 10u, 12u, 14u, 17u, 20u, 24u, 32u}) {
                    const unsigned cap = tw >= 16 ? 16u : tw;
                    sbn4::plan::ntt48_limits l{0, tw, false};
                    CHECK(sbn4::plan::ntt48_query(65536, 65536, false, l, p).ok() && p.width >= 2 && p.width <= cap);
                    CHECK(sbn4::plan::ntt48_query(1500000, 1500000, false, l, p).ok() && !p.flat && p.width == cap);
                    CHECK(sbn4::plan::ntt48_query(size_t(1) << 24, size_t(1) << 24, false, l, p).ok() && !p.flat &&
                          p.width == cap);
                }
                // Fill-first guard: W9..15 stay on W8 below 1M total and widen from 1M total
                CHECK(sbn4::plan::ntt48_query(350000, 350000, false, {0, 10, false}, p).ok() && !p.flat && p.width == 8);
                CHECK(sbn4::plan::ntt48_query(350000, 350000, false, {0, 12, false}, p).ok() && !p.flat && p.width == 8);
                CHECK(sbn4::plan::ntt48_query(524288, 524288, false, {0, 10, false}, p).ok() && !p.flat && p.width == 10);
                CHECK(sbn4::plan::ntt48_query(524288, 524288, false, {0, 12, false}, p).ok() && !p.flat && p.width == 12);
            }
            on_team += unsigned(sbn4::team_regions(t) - before);
            sbn4::team_destroy(t);
            team_now = nullptr;
            width_now = 1;
        }
        CPU_ZERO(&self);
        for (int c : cpus) CPU_SET(c, &self);
        sched_setaffinity(0, sizeof self, &self);
        std::printf("ntt48_gate: %u team regions (widths 2..%zu, 12)\n", on_team, cpus.size() < 4 ? cpus.size() : size_t(4));
    }
    {   // unaligned r on a non-streamed borrow_output Bailey plan (xpose_fn must not emit aligned NT stores into r)
        sbn4::plan::ntt48_plan p;
        CHECK(sbn4::plan::ntt48_query_candidate(800, 800, false, 5, false, p, 4).ok());
        CHECK(!p.flat && !p.streamed && p.borrow_output);
        std::vector<limb> a(800), b(800), r0(1600), raw(1616);
        fill(a.data(), 800, 11);
        fill(b.data(), 800, 12);
        gate::guarded<uint8_t> tables(p.table_bytes);
        std::vector<uint8_t> work(p.work_bytes + p.work_alignment);
        auto *wp = reinterpret_cast<uint8_t *>((uintptr_t(work.data()) + p.work_alignment - 1) & ~(p.work_alignment - 1));
        sbn4::frame tf(tables.data(), p.table_bytes);
        const void *h = sbn4::plan::ntt48_prepare(p, tf);
        sbn4::plan::ntt48_execute(p, h, r0.data(), a.data(), b.data(), wp);
        auto *r_mis = reinterpret_cast<limb *>(((uintptr_t(raw.data()) + 63) & ~uintptr_t(63)) + 32);
        sbn4::plan::ntt48_execute(p, h, r_mis, a.data(), b.data(), wp);
        CHECK(!std::memcmp(r0.data(), r_mis, 1600 * 8));
    }
    ladder();
    if (!gate::asan)
        for (size_t n : {16384, 65536, 300000, 700001}) {
            size_t stack = 0;
            product(n, n, false, 0, &stack);
            sbn4::plan::ntt48_plan p;
            sbn4::plan::ntt48_query(n, n, false, {}, p);
            CHECK_MSG(stack <= p.stack_bytes, "execute stack %zu > declared %llu at %zu limbs", stack,
                      (unsigned long long)p.stack_bytes, n);
            std::printf("ntt48_gate: execute stack at %zu limbs %zu B (declared %llu; flat %u fused %u)\n", n, stack,
                        (unsigned long long)p.stack_bytes, p.flat, p.fused);
        }
    if (!gate::asan) {   // every prime count, Flat and Bailey (the stack grows with np: Flat np 9, 10 about 144 KB, np <= 8
                         // about 110 KB): within the plan's own quote and the entry's declared bound (contract 01)
        size_t worst = 0;
        for (unsigned np = 4; np <= 10; ++np)
            for (int flat = 0; flat < 2; ++flat) {
                (flat ? flat_np : bailey_np) = np;
                sbn4::plan::ntt48_plan p;
                if (query(8192, 8192, false, p).ok()) {
                    size_t stack = 0;
                    product(8192, 8192, false, np, &stack);
                    CHECK_MSG(stack <= p.stack_bytes && stack <= sbn4::spec::mul_ntt48.stack_const,
                              "%s np %u: execute stack %zu > the plan's %llu or the entry's %llu", flat ? "Flat" : "Bailey", np,
                              stack, (unsigned long long)p.stack_bytes, (unsigned long long)sbn4::spec::mul_ntt48.stack_const);
                    worst = std::max(worst, stack);
                }
                bailey_np = flat_np = 0;
            }
        std::printf("ntt48_gate: execute stack over np 4..10, Flat and Bailey: %zu B at most (declared %llu)\n", worst,
                    (unsigned long long)sbn4::spec::mul_ntt48.stack_const);
        for (size_t n : {16384, 65536, 300000})
            std::printf("ntt48_gate: middle execute stack at %zu limbs %zu B (np 6), Bailey %zu B\n", n, middle_stack(n, 6),
                        middle_stack(n, 6, true));
    }
    std::printf("ntt48_gate: %zu products in %.2f s\n", ran, gate::seconds() - t0);
    return gate::finish("ntt48_gate");
}
