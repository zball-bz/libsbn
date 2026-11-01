/* hgcd.c, hgcd_appr.c, hgcd_reduce.c, hgcd_matrix.c, hgcd_step.c, gcd_subdiv_step.c, gcd.c

   THE FUNCTIONS IN THESE FILES ARE INTERNAL WITH MUTABLE INTERFACES.  IT IS
   ONLY SAFE TO REACH THEM THROUGH DOCUMENTED INTERFACES.  IN FACT, IT IS
   ALMOST GUARANTEED THAT THEY'LL CHANGE OR DISAPPEAR IN A FUTURE GNU MP
   RELEASE.

Copyright 1991, 1993-1998, 2000-2005, 2008, 2010-2012, 2019 Free Software
Foundation, Inc.

This file is part of the GNU MP Library.

The GNU MP Library is free software; you can redistribute it and/or modify
it under the terms of either:

  * the GNU Lesser General Public License as published by the Free
    Software Foundation; either version 3 of the License, or (at your
    option) any later version.

or

  * the GNU General Public License as published by the Free Software
    Foundation; either version 2 of the License, or (at your option) any
    later version.

or both in parallel, as here.

The GNU MP Library is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received copies of the GNU General Public License and the
GNU Lesser General Public License along with the GNU MP Library.  If not,
see https://www.gnu.org/licenses/.  */

// The GCD on the products (plan/gcd.hpp, docs/design/gcd.md section 4): the control structure of GNU MP's mpn_hgcd,
// mpn_hgcd_appr, mpn_hgcd_reduce, hgcd_matrix_apply, mpn_hgcd_step, mpn_gcd_subdiv_step,
// mpn_hgcd_matrix_{adjust,update_q,mul,mul_1} and mpn_gcd (through libsbn v3, src/gcd/hgcd.cpp, leaf.cpp), on
// libsbn's kernels (core/gcd), products (mul_by_rule, dots on stored spectra) and division (plan/div.hpp), with
// libsbn's storage quotes (each depth's size bound, product slots).
#include "plan/gcd.hpp"
#include "core/div_school.hpp"
#include "core/div_short.hpp"
#include "core/gcd/rows.hpp"
#include "core/word.hpp"
#include "plan/div.hpp"
#include "plan/spectrum.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
using core::gcd::word_matrix;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}
status unsupported() noexcept {
    status u;
    u.c = code::unsupported;
    return u;
}

size_t norm(const limb *a, size_t n) noexcept {
    while (n && !a[n - 1]) --n;
    return n;
}

int compare(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    return 0;
}

// r = a + b (an >= bn; r may be a or b); the carry.
limb add(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    limb c = bn ? core::add_n(r, a, b, bn) : 0;
    if (an > bn) {
        if (r != a) std::memcpy(r + bn, a + bn, (an - bn) * sizeof(limb));
        c = c ? core::add_1(r + bn, an - bn, c) : 0;
    }
    return c;
}

// r = a - b (an >= bn; r may be a); the borrow.
limb sub(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    limb c = bn ? core::sub_n(r, a, b, bn) : 0;
    if (an > bn) {
        if (r != a) std::memcpy(r + bn, a + bn, (an - bn) * sizeof(limb));
        c = c ? core::sub_1(r + bn, an - bn, c) : 0;
    }
    return c;
}

// ---- product slots ----

// A product site: its shape bound (an x bn, either order) and the need of that shape's route; where its products may
// run as dots (engine::dot_room: a composition's or an adjustment's), their room, else 0.
struct slot {
    size_t an = 0, bn = 0;
    mul_need need{};
    uint64_t dot = 0;
};

// From slot_envelope_min limbs (an + bn) a slot's need is the most of its bound's and of the shapes down to a quarter
// of it on either side, by eighths: mul_need_of is not monotone there (131072 x 65539 takes NTT48's 4.3 MB, 98305 x
// 49151 PQ16's 7.4 MB), and a product of a larger need ran at the bound on padded copies, 1.8-10x its area (11 % of
// the GCD at 262144-524288 limbs, 2026-10-31). Below, the GCDs to 65536 limbs padded none.
constexpr size_t slot_envelope_min = 32768;

slot slot_of(size_t an, size_t bn, const mul_rule &rule) noexcept {
    slot s;
    s.an = an, s.bn = bn;
    if (!an || !bn) return s;
    s.need = mul_need_of(an, bn, false, rule);
    if (an + bn >= slot_envelope_min)
        for (size_t i = 2; i <= 8; ++i)
            for (size_t j = 2; j <= 8; ++j)
                if (i < 8 || j < 8)
                    s.need = max_need(s.need, mul_need_of(std::max<size_t>(an * i / 8, 1), std::max<size_t>(bn * j / 8, 1),
                                                          false, rule));
    return s;
}

// What a slot takes: the bound's need and the zero-padded copies of its operands.
uint64_t slot_bytes(const slot &s) noexcept { return s.need.frame + limbs_bytes(s.an) + limbs_bytes(s.bn); }

// r[0 .. an + bn) = a b, an <= s.an, bn <= s.bn; r has room for s.an + s.bn limbs (the padded shape's product). A
// shape whose need is above the slot's (between the envelope's samples) runs as it is where the frame has its room
// (the speed alone depends on it), else at the bound on padded copies.
void product(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const slot &s,
             const mul_rule &rule) noexcept {
    SBN4_INVARIANT(an <= s.an && bn <= s.bn, "gcd: a product within its slot's shape");
    if (!an || !bn) {
        std::memset(r, 0, (an + bn) * sizeof(limb));
        return;
    }
    const mul_need need = mul_need_of(an, bn, false, rule);
    if (need.stack <= s.need.stack && (need.frame <= s.need.frame || need.frame <= e.stack.room(1)))
        return mul_by_rule(e, r, a, an, b, bn, false, rule);
    frame_scope scope(e.stack);
    limb *A = e.stack.take<limb>(s.an), *B = e.stack.take<limb>(s.bn);
    std::memcpy(A, a, an * sizeof(limb));
    std::memset(A + an, 0, (s.an - an) * sizeof(limb));
    std::memcpy(B, b, bn * sizeof(limb));
    std::memset(B + bn, 0, (s.bn - bn) * sizeof(limb));
    mul_by_rule(e, r, A, s.an, B, s.bn, false, rule);
}

// r[0 .. an + bn) = a b by blocks of the longer operand as long as the shorter (each block's shape within s), for a
// long quotient times a cofactor whose lengths add up to the pair's: r has room for an + bn + 1 limbs.
void product_blocks(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const slot &s,
                    const mul_rule &rule) noexcept {
    if (an < bn) std::swap(a, b), std::swap(an, bn);
    if (!bn) {   // a cofactor still 0 times an outer division step's long matrix (blocks of 0 limbs would never end)
        std::memset(r, 0, an * sizeof(limb));
        return;
    }
    if (an <= s.an && bn <= s.bn) return product(e, r, a, an, b, bn, s, rule);
    SBN4_INVARIANT(bn <= s.an && bn <= s.bn, "gcd: a block product's shorter side within its slot");
    frame_scope scope(e.stack);
    limb *t = e.stack.take<limb>(s.an + s.bn + 1);
    std::memset(r, 0, (an + bn) * sizeof(limb));
    for (size_t j = 0; j < an; j += bn) {
        const size_t l = std::min(bn, an - j);
        product(e, t, a + j, l, b, bn, s, rule);
        const limb c = core::add_n(r + j, r + j, t, l + bn);
        SBN4_INVARIANT(!c || j + l + bn < an + bn, "gcd: a block product's carry within the result");
        if (c) core::add_1(r + j + l + bn, an + bn - j - l - bn, c);
    }
}

// ---- reduction matrices ----

// Entry limbs of an n-limb HGCD's matrix: at most ceil(n / 2) - 1 (GMP's hgcd_matrix_init), two more for the growth of
// a Lehmer head and a product's carry, one for the leaf's composition guard.
constexpr size_t matrix_limbs(size_t n) noexcept { return (n + 1) / 2 + 3; }

// Four entries of a common length n (each zero above n, up to cap): original = M reduced.
struct matrix {
    limb *u[2][2];
    size_t n, cap;
};

matrix new_matrix(frame &f, size_t cap) noexcept {
    matrix M;
    limb *p = f.take<limb>(4 * cap);
    std::memset(p, 0, 4 * cap * sizeof(limb));
    M.u[0][0] = p, M.u[0][1] = p + cap, M.u[1][0] = p + 2 * cap, M.u[1][1] = p + 3 * cap;
    M.u[0][0][0] = M.u[1][1][0] = 1;
    M.n = 1, M.cap = cap;
    return M;
}
uint64_t matrix_bytes(size_t cap) noexcept { return limbs_bytes(4 * cap); }

// ---- the recursion's depths ----

constexpr unsigned max_depth = 40;

// Depth k: nominal size n (a node there has at most n limbs), its slots (the composition's dots' room for both
// entries at the child's bound + 1/16: a composition is about that, 2026-10-31 profile; a larger one takes the
// products).
struct level {
    size_t n;
    slot adj1, adj2, upd, mul;
    uint64_t apply;        // the first half by the approximate HGCD: the matrix's application's room (0: the HGCD)
    bool apply48;          // that application by NTT48 ring dots (no PQ16 ring holds it)
    uint64_t node, appr;   // what a node takes above its pair: the HGCD's, the approximate HGCD's
    uint64_t first;        // what its first half (reduce) takes above the pair and the matrix
};

// The HGCD's matrix products by dots (one rank; both sides from gcd_dot_min limbs): the dot's ring at most gcd_dot_ring
// limbs, about where the admitted PQ16 dot shapes end (32768 instead: gcd 524288 1.09 of v3, not 1.04; the quote
// 67 B/limb, not 77; 2026-10-31). Not the outer loops' adjustment: its dots gain under 1 % for half again the quote.
constexpr uint64_t gcd_dot_ring = 98304;
// Beyond it the dots are NTT48's two-term dots (ntt48_mac, libsbn v3's MAC2 on the Flat recipe; on a team its ranks): a
// composition's four as M1's four stored spectra and M's entries forwarded in each dot, an adjustment's two as the
// low parts' two stored spectra, an application's two on the Flat ring (ntt48_query_mac_ring) where no PQ16 ring holds
// the level: the approximate HGCD there too, one application per node as libsbn v3's cyclic application and middle
// windows (2026-10-31: the levels from 131072 limbs ran the HGCD with two adjustments per node; tried before the second
// half absorbed the first's shortfall, about 1 %; after it, gcd 1048576 0.861 -> 0.827 of v3, 524288 0.846 -> 0.825).
static_assert(sizeof(gcd_plan) == 48);

// Bit helpers of the approximate HGCD's leaf.
bool zero(const limb *a, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i)
        if (a[i]) return false;
    return true;
}
// a[0 .. n) >>= sh (0 < sh < 64) in place; the bits shifted out, at the top of the result (GMP mpn_rshift).
limb shift_down(limb *a, size_t n, unsigned sh) noexcept {
    const limb out = a[0] << (64 - sh);
    for (size_t i = 0; i + 1 < n; ++i) a[i] = (a[i] >> sh) | (a[i + 1] << (64 - sh));
    a[n - 1] >>= sh;
    return out;
}
// ---- the linear passes around the large dots, on the team (owner 2026-11-01) ----
// The copies, complements and sums of the NTT48 dots and of the applications: from exec_copy_min limbs on the first
// exec_copy_width ranks of e's team (exec_copy's rule: they are memory-bound), each rank a contiguous part of whole
// cache lines; a sum's carries between the parts then on the caller, each stopping at its part's first limb that does
// not overflow. On the caller alone they took 104 of the NTT48 dots' 718 ms in a 4M-limb GCD on 8 ranks, as on one.
struct lin_job {
    limb *r;
    const limb *b;
    size_t n, part;
    unsigned op;   // 0: r += b, 1: r -= b, 2: r = ~b
    limb out[exec_copy_width];
};
void lin_part(void *p, unsigned rank, unsigned) {
    auto &j = *static_cast<lin_job *>(p);
    const size_t lo = std::min(j.n, rank * j.part), hi = std::min(j.n, lo + j.part);
    limb c = 0;
    if (j.op == 0) c = core::add_n(j.r + lo, j.r + lo, j.b + lo, hi - lo);
    else if (j.op == 1) c = core::sub_n(j.r + lo, j.r + lo, j.b + lo, hi - lo);
    else for (size_t i = lo; i < hi; ++i) j.r[i] = ~j.b[i];
    j.out[rank] = c;
}
// The parts on the team; false (nothing done) below its length or without one.
bool lin_run(const exec &e, lin_job &j) noexcept {
    const unsigned w = e.team.t ? std::min(e.team.width, exec_copy_width) : 1u;
    if (j.n < exec_copy_min || w < 2) return false;
    j.part = ((j.n + w - 1) / w + 7) & ~size_t(7);
    team_run(team_part(e.team, 0, w), lin_part, &j);
    return true;
}
// r[0 .. rn) += b[0 .. bn) (bn <= rn, apart): the carry out. A part's sum plus a carry in stays below 2 B^len: one
// carry out of each part at most.
limb add_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept {
    lin_job j{r, b, bn, 0, 0, {}};
    if (!lin_run(e, j)) return add(r, r, rn, b, bn);
    limb cy = 0;
    for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
        cy = j.out[k] + (cy ? core::add_1(r + lo, std::min(j.part, bn - lo), cy) : 0);
    return cy && rn > bn ? core::add_1(r + bn, rn - bn, cy) : cy;
}
// r[0 .. rn) -= b[0 .. bn) (bn <= rn, apart): the borrow out (one from each part at most, as the carries).
limb sub_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept {
    lin_job j{r, b, bn, 0, 1, {}};
    if (!lin_run(e, j)) return sub(r, r, rn, b, bn);
    limb bw = 0;
    for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
        bw = j.out[k] + (bw ? core::sub_1(r + lo, std::min(j.part, bn - lo), bw) : 0);
    return bw && rn > bn ? core::sub_1(r + bn, rn - bn, bw) : bw;
}
// d[0 .. n) = ~s[0 .. n) (apart).
void complement_on(const exec &e, limb *d, const limb *s, size_t n) noexcept {
    lin_job j{d, s, n, 0, 2, {}};
    if (!lin_run(e, j))
        for (size_t i = 0; i < n; ++i) d[i] = ~s[i];
}
// The stored spectra of a dot's two sides (a into sa, b into sb), then the first dot on them, r = x0 a + x1 b (on a
// team in one region: the dot's products as their sides are stored).
void forward_mac2(const ntt48_plan &q, const void *tables, void *sa, const limb *a, void *sb, const limb *b, limb *r,
                  const limb *x0, const limb *x1, void *work, team_view tv) noexcept {
    void *const s[2] = {sa, sb};
    const limb *const in[2] = {a, b};
    ntt48_forward_mac(q, tables, s, in, 2, r, x0, 0, x1, 1, work, tv);
}
// x = x + y (yn <= c limbs) mod B^c - 1, the carry around.
void ring_add(const exec &e, limb *x, const limb *y, size_t yn, size_t c) noexcept {
    limb cy = add_on(e, x, c, y, yn);
    while (cy) cy = core::add_1(x, c, cy);
}
// x = x - y B^off mod B^c - 1 (y of yn limbs, off + yn <= c), the borrow around.
void ring_sub_at(const exec &e, limb *x, size_t c, size_t off, const limb *y, size_t yn) noexcept {
    if (!yn) return;
    limb bw = sub_on(e, x + off, c - off, y, yn);
    while (bw) bw = core::sub_1(x, c, bw);
}
// a (n limbs, in place) mod B^c - 1: its length then, at most c.
size_t ring_fold(const exec &e, limb *a, size_t n, size_t c) noexcept {
    for (size_t off = c; off < n; off += c) ring_add(e, a, a + off, std::min(c, n - off), c);
    return std::min(n, c);
}

// The no-op observer (the GCD and the extended GCD) and the Jacobi state's.
using core::gcd::jacobi_observer;
using core::gcd::no_observer;

// ---- the dots on a team (owner 2026-10-31, the GCD on threads, step 2) ----
// A dot's independent parts as tasks on the team's first gcd_team_ranks ranks (one CCD: a dot has at most eight
// forwards), each rank running one-rank kernels: the forwards, then the rows' pointwise (spectrum_dot_rows_pointwise:
// libsbn v3's FFT matrix episode, the inputs read once), each rank a share of the frequencies (by rows the two of a
// matrix had only two ranks for about a third of the work, 2026-11-01), then each result's tail (spectrum_dot_tail) on
// the rank's own scratch, a barrier between. From gcd_team_dot_nfull points of the dot's shape; smaller ones on the
// caller alone.
constexpr unsigned gcd_team_ranks = 8;
constexpr uint32_t gcd_team_dot_nfull = 512;

struct dot_tasks {
    const spectrum_plan *p = nullptr;
    const void *tables = nullptr;
    team_view v{};
    unsigned nf = 0, nr = 0, cols = 1, nt = 0;
    void *spec[8]{};
    const limb *src[8]{};
    size_t srcn[8]{};
    limb *comp[8]{};      // the source's complement written here first (nullptr: the source itself)
    void *a[2][2]{};      // the rows' spectra, each result written over a[i][j]
    const void *b[2][2]{};
    limb *r[4]{};
    void *ta[4]{};
    size_t rn = 0, terms = 0;
    bool ring = false;
    uint8_t *scratch = nullptr;   // scratch_bytes per rank
    size_t scratch_bytes = 0;
};

void dot_tasks_run(void *ctx, unsigned rank, unsigned width) {
    auto &j = *static_cast<dot_tasks *>(ctx);
    frame none;
    const exec alone{none};   // a one-rank PQ16 forward takes no frame
    for (unsigned i = rank; i < j.nf; i += width) {
        const limb *x = j.src[i];
        if (j.comp[i]) {
            for (size_t k = 0; k < j.srcn[i]; ++k) j.comp[i][k] = ~x[k];
            x = j.comp[i];
        }
        spectrum_forward(*j.p, j.tables, alone, j.spec[i], x, j.srcn[i]);
    }
    team_barrier(j.v, rank);
    spectrum_dot_rows_pointwise(*j.p, j.tables, j.a, j.b, j.nr, j.cols, rank, width);   // every rank its frequencies
    team_barrier(j.v, rank);
    frame f(j.scratch + size_t(rank) * j.scratch_bytes, j.scratch_bytes);
    const exec own{f};
    for (unsigned i = rank; i < j.nt; i += width) spectrum_dot_tail(*j.p, j.tables, own, j.r[i], j.rn, j.ta[i], j.terms, j.ring);
}

// ---- the leaves' matrix on a second rank (owner 2026-11-01, the GCD on threads: the serial leaves) ----
// A leaf (an HGCD node of at most gcd_leaf limbs, its Lehmer steps) on a team: the caller computes each step's head and
// reduces the pair, the team's second rank composes the leaf's matrix with the heads (mul_1, a third of a step) in order
// from a queue of their word matrices. Every other update of that matrix (a division step's quotient) first waits for
// the queue to empty. The leaf's products and divisions are of at most gcd_leaf limbs: on the caller alone.
struct matrix;
struct leaf_ring {
    static constexpr unsigned cap = 64;
    alignas(64) std::atomic<uint64_t> head{0};   // pushed (the caller)
    alignas(64) std::atomic<uint64_t> tail{0};   // composed (the second rank)
    alignas(64) std::atomic<uint32_t> stop{0};
    alignas(64) word_matrix rec[cap];
    matrix *M = nullptr;
    void push(const word_matrix &H) noexcept {
        const uint64_t h = head.load(std::memory_order_relaxed);
        while (h - tail.load(std::memory_order_acquire) >= cap) __builtin_ia32_pause();
        rec[h % cap] = H;
        head.store(h + 1, std::memory_order_release);
    }
    void drain() const noexcept {
        const uint64_t h = head.load(std::memory_order_relaxed);
        while (tail.load(std::memory_order_acquire) != h) __builtin_ia32_pause();
    }
};

struct engine {
    const exec &e;
    mul_rule rule;
    size_t leaf;
    size_t dot_min, reduce_min;
    unsigned depths = 0;
    level lv[max_depth];

    // A child level's room above half its parent's size: a second half absorbs its first half's shortfall, about a
    // limb per approximate level below (hgcd: 2 n - 2 s - 1 limbs where the shortfall leaves n above 3n / 4).
    static size_t slack(size_t c) noexcept {
        size_t levels = 0;
        while (c > (gcd_leaf << levels)) ++levels;
        return levels ? 2 * (levels + 2) : 0;
    }

    // levels false: no HGCD (the small methods' division steps and products alone). reduce_min 0: never.
    engine(const exec &ex, const mul_rule &r, size_t leaf_, size_t top, bool levels = true,
           size_t dot_min_ = gcd_dot_min, size_t reduce_min_ = gcd_reduce_min) noexcept
        : e(ex), rule(r), leaf(leaf_), dot_min(dot_min_), reduce_min(reduce_min_ ? reduce_min_ : SIZE_MAX) {
        if (!levels) return;
        size_t n = top;
        for (;;) {
            SBN4_INVARIANT(depths < max_depth, "gcd: the recursion's depth");
            level &L = lv[depths++];
            const size_t s = n / 2 + 1, c = n - n / 2 + slack(n - n / 2);
            const bool pair = depths == 1;   // level 0: the outer loop's first step alone
            L.n = n;
            // The pair's adjustment by products and its first half by the HGCD: its dots and the ring on the whole pair
            // would set the quote (16384-65536 limbs: 141-155 B/limb against 183-258) for 2-2.5 % (2026-10-31).
            L.adj1 = pair ? slot_of(n / 2, matrix_limbs(c), rule) : adjust_slot(n / 2, matrix_limbs(c));
            L.adj2 = adjust_slot(s > 2 ? s - 2 : 1, matrix_limbs(c));
            L.upd = slot_of(n > s ? n - s : 1, matrix_limbs(n), rule);
            L.mul = slot_of(matrix_limbs(n), matrix_limbs(c), rule);
            L.mul.dot = dot_room(std::min(matrix_limbs(n), matrix_limbs(c) + matrix_limbs(c) / 16), matrix_limbs(c), true);
            L.apply = 0;
            L.apply48 = false;
            // Level 0 too where no PQ16 ring holds the pair (its outer steps were the HGCD's exact chains with the
            // adjustment by products; NTT48's ring there 0.95 of their time from 262144 limbs, the quote about 1.7x;
            // 2026-10-31); a PQ16 ring there stays out (2-2.5 % for 1.7x the quote at 16384-65536 limbs).
            if (n > leaf && n >= reduce_min) {
                spectrum_plan q{};
                const bool pq16 = apply_plan(n + 1, n, matrix_limbs(c), q);
                if (pq16 && !pair) L.apply = apply_bytes(q, matrix_limbs(c));
                else if (!pq16 && apply_mac_room(n, matrix_limbs(c), L.apply)) L.apply48 = true;
            }
            if (n <= leaf) break;
            n = c;
        }
        for (unsigned k = depths; k-- > 0;) {
            level &L = lv[k];
            if (L.n <= leaf || k + 1 >= depths) {
                L.node = L.appr = L.first = step_bytes(k);
                continue;
            }
            const level &C = lv[k + 1];
            const uint64_t child = matrix_bytes(matrix_limbs(C.n));
            uint64_t first = std::max(C.node, adjust_bytes(L.adj1));
            if (L.apply) first = std::max({first, 2 * limbs_bytes(C.n + 1) + C.appr, L.apply});
            L.first = first;
            L.node = std::max({first, step_bytes(k), child + std::max({C.node, adjust_bytes(L.adj2), compose_bytes(L)})});
            L.appr = std::max({first, step_bytes(k), child + std::max(C.appr, compose_bytes(L))});
        }
    }

    // ---- quotes, mirroring the execution below ----

    static uint64_t result_bytes(const slot &s) noexcept { return limbs_bytes(s.an + s.bn + 1); }
    // A division of at most n limbs by at least... (the schoolbook's; plan::fdiv_residue only within the room).
    static uint64_t divide_bytes(size_t n) noexcept {
        return limbs_bytes(n + 2) + limbs_bytes(n) + limbs_bytes(core::div_school_work(n));
    }
    uint64_t step_bytes(unsigned k) const noexcept {
        const size_t n = lv[k].n;
        const uint64_t update = result_bytes(lv[k].upd) + slot_bytes(lv[k].upd);
        return std::max(divide_bytes(n), limbs_bytes(n + 2) + update);
    }
    static uint64_t adjust_bytes(const slot &s) noexcept { return std::max(2 * result_bytes(s) + slot_bytes(s), s.dot); }
    static uint64_t mul_bytes(const slot &s) noexcept { return std::max(3 * result_bytes(s) + slot_bytes(s), s.dot); }
    // The ranks a dot's tasks take (1: the caller alone), whether a dot of p runs as tasks, their scratch.
    unsigned dot_ranks() const noexcept { return rule.threads > 1 ? std::min(rule.threads, gcd_team_ranks) : 1u; }
    bool team_dot(const spectrum_plan &p) const noexcept { return dot_ranks() > 1 && p.nfull >= gcd_team_dot_nfull; }
    uint64_t tails_bytes(const spectrum_plan &p) const noexcept { return limbs_bytes(1) + dot_ranks() * spectrum_dot_tail_bytes(p); }
    void run_tasks(dot_tasks &j) const noexcept {
        j.v = team_part(e.team, 0, std::min(dot_ranks(), e.team.t ? e.team.width : 1u));
        team_run(j.v, dot_tasks_run, &j);
    }
    // The composition by dots: the tables, M1's four spectra and a row's two, then a dot's scratch (the first copies);
    // as tasks: M's and M1's four spectra each, the tails' scratch.
    uint64_t compose_dot_bytes(const spectrum_plan &p) const noexcept {
        if (team_dot(p)) return take_bytes(p.table_bytes, 128) + 8 * take_bytes(p.spectrum_bytes) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) +
               std::max(spectrum_dot_bytes(p), take_bytes(p.forward_bytes));
    }
    // The adjustment of an x bn by dots: the tables, four spectra, the two sums, a complement, a copy of a's low part,
    // then a forward's or a consuming dot's scratch; as tasks: six spectra, the sums, two complements, the copy, the
    // tails' scratch.
    uint64_t adjust_dot_bytes(const spectrum_plan &p, size_t an, size_t bn) const noexcept {
        if (team_dot(p))
            return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(an + bn + 1) +
                   2 * limbs_bytes(bn) + limbs_bytes(an) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 4 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(an + bn + 1) +
               limbs_bytes(bn) + limbs_bytes(an) + std::max(spectrum_dot_bytes(p, true), take_bytes(p.forward_bytes));
    }
    // The dots' plan for an x bn: one rank, both sides from dot_min, the ring at most gcd_dot_ring.
    bool dot_plan(size_t an, size_t bn, spectrum_plan &p) const noexcept {
        return std::min(an, bn) >= dot_min && an + bn < gcd_dot_ring &&
               spectrum_query_dot(an, bn, p, *rule.tu).ok() && p.ring <= gcd_dot_ring;
    }
    // The NTT48 dots' plan for an (each dot's operands) x bn (the stored side) beyond the PQ16 dots' ring: of every
    // prime count's plan on the dots' ranks the least ntt48_flat_cost there, the fewer primes on a tie. (The product's
    // one-rank primes, else one more, took 5 primes on 2^14 slots where 6 held 2^13, twice the work. Where 9-10 primes
    // hold the fewest slots, 5-6 on twice as many cost 0.88 by the model on 8 ranks (one round, not two) and take 1.3x
    // the bytes: against the plans within 1/16 of the fewest bytes 0.995-0.996 on one rank and on 8 at 512K-1M limbs,
    // 0.998 on 8 at 2M-4M, the quote the same at 256K-10M limbs on 1, 4 and 8 ranks: these rooms never set it.
    // 2026-11-01.)
    bool mac_plan(size_t an, size_t bn, ntt48_plan &p) const noexcept {
        if (an + bn < gcd_dot_ring || std::min(an, bn) < dot_min) return false;
        const unsigned w = mac_width();
        uint64_t best = UINT64_MAX;
        for (unsigned np = 4; np <= 10; ++np) {
            ntt48_plan q{};
            if (!ntt48_query_mac(an, bn, np, q, w).ok()) continue;
            const uint64_t cost = ntt48_flat_cost(q, w);
            if (cost < best) best = cost, p = q;
        }
        return best != UINT64_MAX;
    }
    // The NTT48 dots' plans on a team: up to gcd_team_ranks (one CCD) of its ranks, each dot's primes' products and
    // its emit's chunks claimed by them (ntt48_query_mac with a width). 12 ranks across both CCDs ran 1 % slower than
    // 8: the products are claimed per prime (4-10 of them), 2026-11-01.
    unsigned mac_width() const noexcept { return rule.threads > 1 ? std::min(rule.threads, gcd_team_ranks) : 1u; }
    team_view mac_team(const ntt48_plan &p) const noexcept {
        return team_part(e.team, 0, std::min<unsigned>(p.width > 1 ? p.width : 1, e.team.t ? e.team.width : 1));
    }
    static uint64_t mac_common_bytes(const ntt48_plan &q, unsigned spectra) noexcept {
        return take_bytes(q.table_bytes) + spectra * take_bytes(ntt48_spectrum_bytes(q)) +
               take_bytes(q.work_bytes, std::max<uint64_t>(q.work_alignment, 64));
    }
    // The composition by NTT48 dots of M (m limbs) by M1 (stored with a zero limb above, q limbs): the tables, M1's
    // four spectra, the work (a team plan's: a span per rank), a row's two results.
    static uint64_t compose_mac_bytes(const ntt48_plan &p) noexcept {
        return mac_common_bytes(p, 4) + 2 * limbs_bytes(p.an + p.bn);
    }
    // The adjustment of p x M (m limbs, each dot's operand with a zero limb above) by NTT48 dots: the tables, the low
    // parts' two spectra, the work, the two sums, two complements, a copy of a's low part.
    static uint64_t adjust_mac_bytes(const ntt48_plan &q) noexcept {
        return mac_common_bytes(q, 2) + 2 * limbs_bytes(q.an + q.bn) + 2 * limbs_bytes(q.an) + limbs_bytes(q.bn);
    }
    // A site's dots' room for products of at most an x bn (0: none): above the PQ16 dots' ring NTT48's, and PQ16's at
    // the shape scaled down to that ring. The execution runs the dots of its actual shape only when their bytes fit it.
    uint64_t dot_room(size_t an, size_t bn, bool compose) const noexcept {
        uint64_t room = 0;
        if (an + bn + 1 > gcd_dot_ring) {
            ntt48_plan q{};
            if (compose ? mac_plan(an, bn + 1, q) : mac_plan(bn + 1, an, q))
                room = compose ? compose_mac_bytes(q) : adjust_mac_bytes(q);
            const size_t b2 = size_t((gcd_dot_ring - 1) * uint64_t(bn) / (an + bn));
            an = size_t(gcd_dot_ring - 1) - b2, bn = b2;
        }
        spectrum_plan p{};
        if (dot_plan(an, bn, p)) room = std::max(room, compose ? compose_dot_bytes(p) : adjust_dot_bytes(p, an, bn));
        return room;
    }
    slot adjust_slot(size_t an, size_t bn) const noexcept {
        slot s = slot_of(an, bn, rule);
        s.dot = dot_room(an, bn, false);
        return s;
    }
    uint64_t compose_bytes(const level &L) const noexcept { return mul_bytes(L.mul); }
    // The application of a matrix of m limbs on the minus ring of p: the tables, four spectra, the two sums, a
    // complement, then a forward's or a consuming dot's scratch; as tasks: six spectra, the sums, two complements, the
    // tails' scratch.
    uint64_t apply_bytes(const spectrum_plan &p, size_t m) const noexcept {
        if (team_dot(p))
            return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(p.ring) +
                   2 * limbs_bytes(m) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 4 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(p.ring) +
               limbs_bytes(m) + std::max(spectrum_dot_bytes(p, true), take_bytes(p.forward_bytes));
    }
    // The application's ring dot: a ring of at least min_ring limbs for the pair of n limbs (folded) by m.
    bool apply_plan(size_t min_ring, size_t n, size_t m, spectrum_plan &p) const noexcept {
        return spectrum_query_dot_ring(min_ring, n, m, p, *rule.tu).ok();
    }
    // The same by NTT48 ring dots (one rank): the pair folded to L = min(n, c) limbs as the stored side (the plan's bn,
    // so the query repeats until the ring's c gives the L it was asked for), the entries (m limbs) as each dot's
    // operands; the primes of the product's plan at that shape, else one more.
    bool apply_mac_plan(size_t min_ring, size_t n, size_t m, ntt48_plan &p) const noexcept {
        size_t L = std::min(n, min_ring);
        const unsigned w = mac_width();
        for (unsigned i = 0; i < 4; ++i) {
            // The ring's slots are a power of two, its limbs 2^l T / 8: of all prime counts the least primes x slots
            // (about the same per limb for every count, so the ring nearest above min_ring); on a team of w ranks
            // (each taking whole primes, a work span of a prime's plane each) the least ceil(primes / w) x slots, the
            // fewer bytes on a tie (W8: 4 primes on 2^16 slots took 1.7x the work of 8 on 2^15, half the ranks idle).
            bool ok = false;
            uint64_t best = UINT64_MAX, best_bytes = UINT64_MAX;
            for (unsigned np = 4; np <= 10; ++np) {
                ntt48_plan q{};
                if (!ntt48_query_mac_ring(m, L, std::max({min_ring, m, L}), np, q, w).ok()) continue;
                const uint64_t cost = uint64_t(w > 1 ? (np + w - 1) / w : np) << q.row_log, bytes = apply_mac_bytes(q);
                if (cost < best || (cost == best && bytes < best_bytes)) best = cost, best_bytes = bytes, p = q, ok = true;
            }
            if (!ok) return false;
            const size_t c = ntt48_ring_limbs(p);
            if (std::min(n, c) == L) return true;
            L = std::min(n, c);
        }
        return false;
    }
    // The application by NTT48 ring dots on a plan for the pair's own length (its stored side the folded pair): the
    // tables, the pair's two spectra, the work, the two sums, two complements.
    static uint64_t apply_mac_bytes(const ntt48_plan &q) noexcept {
        return mac_common_bytes(q, 2) + 2 * limbs_bytes(ntt48_ring_limbs(q)) + 2 * limbs_bytes(q.an);
    }
    // The same by pieces of the pair (q: a piece's plan, its stored side the piece): a piece's dots as above with one
    // ring sum at a time, and the whole pair's two sums (n + m + 2 limbs each).
    static uint64_t apply_pieces_bytes(const ntt48_plan &q, size_t n, size_t m) noexcept {
        return mac_common_bytes(q, 2) + limbs_bytes(ntt48_ring_limbs(q)) + 2 * limbs_bytes(q.an) +
               2 * limbs_bytes(n + m + 2);
    }
    // The pieces of a pair of n limbs: P of h limbs, the last r (0 < r <= h).
    static void pieces_of(size_t n, size_t P, size_t &h, size_t &r) noexcept {
        h = (n + P - 1) / P;
        r = n - (P - 1) * h;
    }
    // The reduced pair the room of a level's NTT48 applications is for (n limbs, entries of at most m): the approximate
    // HGCD of the top half gives entries of about n / 4 limbs (0.75 n + 15 at 1048576, 2026-11-01). The room: that
    // pair's ring, and pieces of a quarter for the longest entries; an application whose ring would not fit (a matrix
    // of little reduction) runs by pieces (the room of every nn <= n: 1.6-1.7x the quote at 262144-1048576 limbs).
    static size_t apply_usual(size_t n) noexcept { return n - n / 4 + n / 64; }
    bool apply_mac_room(size_t n, size_t m, uint64_t &room) const noexcept {
        ntt48_plan q{}, ph{}, pr{};
        size_t h, r;
        pieces_of(n, 4, h, r);
        if (!apply_mac_plan(apply_usual(n) + 1, n, m, q) || !apply_mac_plan(h + m + 2, h, m, ph) ||
            !apply_mac_plan(r + m + 2, r, m, pr))
            return false;
        room = std::max({apply_mac_bytes(q), apply_pieces_bytes(ph, n, m), apply_pieces_bytes(pr, n, m)});
        return true;
    }
    // What a node at depth k takes above its pair (the HGCD's, the approximate HGCD's; from the leaves up).
    uint64_t node_bytes(unsigned k) const noexcept { return lv[k].node; }

    // The outer loops' steps (GMP mpn_gcd's mpn_hgcd_reduce): level 0 is the pair's, and a step on n limbs whose top
    // n - p reduce runs as reduce at the deepest level whose nodes hold n limbs and children n - p, so its products
    // take slots of about its own shape and its first half the approximate HGCD where that level has the ring. (Each
    // step at the first's depth took the first step's slots: later steps' products padded to the first's shape, and no
    // approximate HGCD at the top; 2026-10-31.)
    unsigned outer_depth(size_t n, size_t p) const noexcept {
        SBN4_INVARIANT(depths >= 2 && n <= lv[0].n && n - p <= lv[1].n, "gcd: an outer step within the pair's level");
        unsigned k = 0;
        while (k + 2 < depths && lv[k + 1].n >= n && lv[k + 2].n >= n - p) ++k;
        return k;
    }
    // An outer step at level k: its matrix and its reduce; the most of every level's.
    uint64_t outer_bytes(unsigned k) const noexcept { return matrix_bytes(matrix_limbs(lv[k + 1].n)) + lv[k].first; }
    uint64_t outer_max() const noexcept {
        uint64_t b = 0;
        for (unsigned k = 0; k + 1 < depths; ++k) b = std::max(b, outer_bytes(k));
        return b;
    }
    uint64_t stack_need() const noexcept {
        uint64_t s = 0;
        for (unsigned k = 0; k < depths; ++k)
            s = std::max({s, lv[k].adj1.need.stack, lv[k].adj2.need.stack, lv[k].upd.need.stack, lv[k].mul.need.stack});
        return s;
    }

    // ---- the matrices ----

    // The leaf's queue while a leaf runs on two ranks (with_leaf_rank), else null.
    mutable leaf_ring *ring = nullptr;

    // M = M H (a Lehmer head from the right): each row (x, y) <- (x h00 + y h10, x h01 + y h11); a leaf's matrix on a
    // team through its queue.
    void mul_1(matrix &M, const word_matrix &H) const noexcept {
        if (ring && ring->M == &M) return ring->push(H);
        mul_1_now(M, H);
    }
    static void mul_1_now(matrix &M, const word_matrix &H) noexcept {
        SBN4_INVARIANT(M.n + 1 <= M.cap, "gcd: a head's composition within the matrix");
        const size_t n = M.n + 1;
        for (unsigned i = 0; i < 2; ++i)
            core::gcd::rows_compose(M.u[i][0], M.u[i][1], n, H, core::gcd::leaf_split(n));
        if (M.u[0][0][M.n] | M.u[0][1][M.n] | M.u[1][0][M.n] | M.u[1][1][M.n]) ++M.n;
    }

    // Column col += q column (1 - col) (GMP hgcd_matrix_update_q).
    void update_q(matrix &M, const limb *q, size_t qn, unsigned col, const slot &s) const noexcept {
        if (ring && ring->M == &M) ring->drain();
        if (qn == 1) {
            const limb c0 = core::addmul_1(M.u[0][col], M.u[0][1 - col], M.n, q[0]);
            const limb c1 = core::addmul_1(M.u[1][col], M.u[1][1 - col], M.n, q[0]);
            M.u[0][col][M.n] = c0;
            M.u[1][col][M.n] = c1;
            M.n += (c0 | c1) != 0;
            SBN4_INVARIANT(M.n < M.cap, "gcd: a quotient's update within the matrix");
            return;
        }
        size_t n = M.n;
        for (; n + qn > M.n; --n)
            if (M.u[0][1 - col][n - 1] | M.u[1][1 - col][n - 1]) break;
        SBN4_INVARIANT(n + qn + 1 <= M.cap, "gcd: a long quotient's update within the matrix");
        frame_scope scope(e.stack);
        limb *t = e.stack.take<limb>(s.an + s.bn + 1);
        limb c[2];
        for (unsigned row = 0; row < 2; ++row) {
            product(e, t, q, qn, M.u[row][1 - col], n, s, rule);
            c[row] = add(M.u[row][col], t, n + qn, M.u[row][col], M.n);
        }
        n += qn;
        if (c[0] | c[1]) {
            M.u[0][col][n] = c[0];
            M.u[1][col][n] = c[1];
            ++n;
        } else {
            n -= (M.u[0][col][n - 1] | M.u[1][col][n - 1]) == 0;
        }
        M.n = n;
        SBN4_INVARIANT(M.n < M.cap, "gcd: a long quotient's update within the matrix");
    }

    // M = M M1 (GMP hgcd_matrix_mul, eight products).
    void mul(matrix &M, const matrix &M1, const slot &s) const noexcept {
        const size_t k = M.n + M1.n;
        SBN4_INVARIANT(k + 1 < M.cap, "gcd: a composed matrix within its room");
        frame_scope scope(e.stack);
        const size_t room = s.an + s.bn + 1;
        limb *t0 = e.stack.take<limb>(room), *t1 = e.stack.take<limb>(room), *t2 = e.stack.take<limb>(room);
        for (unsigned i = 0; i < 2; ++i) {
            product(e, t0, M.u[i][0], M.n, M1.u[0][0], M1.n, s, rule);
            product(e, t2, M.u[i][0], M.n, M1.u[0][1], M1.n, s, rule);
            product(e, t1, M.u[i][1], M.n, M1.u[1][0], M1.n, s, rule);
            M.u[i][0][k] = core::add_n(M.u[i][0], t0, t1, k);
            product(e, t1, M.u[i][1], M.n, M1.u[1][1], M1.n, s, rule);
            M.u[i][1][k] = core::add_n(M.u[i][1], t2, t1, k);
        }
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
    }

    // M = M M1 by dots (spectrum_dot) on the plan for the entries' lengths, when it fits the room (else false: the
    // products): M1's entries' spectra stored, each row's two forwarded, the row's two new entries the dots of that row
    // with M1's columns (written over the row: its spectra hold it). Each spectrum's last dot consumes it: the first
    // row's second dot its own, the second row's dots M1's.
    bool mul_dot(matrix &M, const matrix &M1, uint64_t room) const noexcept {
        spectrum_plan p{};
        if (!room || !dot_plan(M.n, M1.n, p) || compose_dot_bytes(p) > room) return false;
        const size_t k = M.n + M1.n;
        SBN4_INVARIANT(k + 1 < M.cap && k + 1 <= p.ring, "gcd: a composed matrix within its room and the dot's ring");
        frame_scope scope(e.stack);
        const void *tables = spectrum_tables(p, e.stack);
        if (team_dot(p)) {   // as tasks: eight forwards, the two rows' pointwise, four tails
            dot_tasks j;
            j.p = &p, j.tables = tables, j.nf = 8, j.nr = 2, j.cols = 2, j.nt = 4;
            for (unsigned t = 0; t < 8; ++t) {
                const matrix &X = t < 4 ? M1 : M;
                j.spec[t] = e.stack.take(p.spectrum_bytes, 64);
                j.src[t] = X.u[(t / 2) % 2][t % 2], j.srcn[t] = X.n;
            }
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned c = 0; c < 2; ++c) {
                    j.b[i][c] = j.spec[2 * i + c], j.a[i][c] = j.spec[4 + 2 * i + c];
                    j.r[2 * i + c] = M.u[i][c], j.ta[2 * i + c] = j.spec[4 + 2 * i + c];
                }
            j.rn = k + 1, j.terms = std::min(M.n, M1.n);
            j.scratch_bytes = spectrum_dot_tail_bytes(p);
            j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
            run_tasks(j);
            size_t n = k;
            for (unsigned t = 0; t < 3 && n; ++t)
                if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
            M.n = n + 1;
            return true;
        }
        void *s1[4], *sa[2];
        for (auto &x : s1) x = e.stack.take(p.spectrum_bytes, 64);
        for (auto &x : sa) x = e.stack.take(p.spectrum_bytes, 64);
        for (unsigned j = 0; j < 4; ++j) spectrum_forward(p, tables, e, s1[j], M1.u[j / 2][j % 2], M1.n);
        const size_t terms = std::min(M.n, M1.n);
        spectrum_forward(p, tables, e, sa[0], M.u[0][0], M.n);
        spectrum_forward(p, tables, e, sa[1], M.u[0][1], M.n);
        spectrum_dot(p, tables, e, M.u[0][0], k + 1, sa[0], s1[0], sa[1], s1[2], terms);
        spectrum_dot(p, tables, e, M.u[0][1], k + 1, sa[0], s1[1], sa[1], s1[3], terms, true);
        spectrum_forward(p, tables, e, sa[0], M.u[1][0], M.n);
        spectrum_forward(p, tables, e, sa[1], M.u[1][1], M.n);
        spectrum_dot(p, tables, e, M.u[1][0], k + 1, s1[0], sa[0], s1[2], sa[1], terms, true);
        spectrum_dot(p, tables, e, M.u[1][1], k + 1, s1[1], sa[0], s1[3], sa[1], terms, true);
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
        return true;
    }

    // M = M M1 by NTT48 dots (beyond the PQ16 dots' ring) when the plan fits the room (else false): M1's entries
    // stored (q = M1.n + 1 limbs, the top one zero: the sum's carry stays inside the dot's limbs), each new entry of a
    // row the dot of that row's entries with M1's column.
    bool mul_mac(matrix &M, const matrix &M1, uint64_t room) const noexcept {
        ntt48_plan p{};
        const size_t k = M.n + M1.n;
        if (!room || !mac_plan(M.n, M1.n + 1, p) || compose_mac_bytes(p) > room) return false;
        SBN4_INVARIANT(k + 1 < M.cap && M1.n + 1 < M1.cap, "gcd: a composed matrix within its room");
        frame_scope scope(e.stack);
        frame tf(e.stack.take(p.table_bytes), p.table_bytes);
        const team_view tv = mac_team(p);
        const void *tables = ntt48_prepare(p, tf, tv);
        void *s1[4];
        for (auto &x : s1) x = e.stack.take(ntt48_spectrum_bytes(p));
        void *work = e.stack.take(p.work_bytes, std::max<uint64_t>(p.work_alignment, 64));
        limb *r0 = e.stack.take<limb>(k + 1), *r1 = e.stack.take<limb>(k + 1);
        const limb *const in[4] = {M1.u[0][0], M1.u[0][1], M1.u[1][0], M1.u[1][1]};
        // the four stored with the first dot (on a team: its products as their sides are stored)
        ntt48_forward_mac(p, tables, s1, in, 4, r0, M.u[0][0], 0, M.u[0][1], 2, work, tv);
        for (unsigned i = 0; i < 2; ++i) {
            if (i) ntt48_mac(p, tables, r0, M.u[i][0], s1[0], M.u[i][1], s1[2], work, tv);
            ntt48_mac(p, tables, r1, M.u[i][0], s1[1], M.u[i][1], s1[3], work, tv);
            exec_copy(e, M.u[i][0], r0, k + 1);
            exec_copy(e, M.u[i][1], r1, k + 1);
        }
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
        return true;
    }

    // The adjustment below by dots, when the plan of p x M.n fits the room (else false): with m = M.n and the
    // complements u01' = B^m - 1 - u01, u10' (m limbs), the unsigned dots X = u11 a_lo + u01' b_lo (= u11 a_lo -
    // u01 b_lo + b_lo (B^m - 1)) and Y = u00 b_lo + u10' a_lo; a becomes its top B^p + X + b_lo - b_lo B^m, b its top
    // B^p + Y + a_lo - a_lo B^m. a_lo's and b_lo's spectra stored, each entry's consumed by its dot. ah, bh: the
    // carries above n limbs.
    bool adjust_dot(const matrix &M, size_t n, limb *a, limb *b, size_t p, uint64_t room, limb &ah,
                    limb &bh) const noexcept {
        const size_t m = M.n;
        spectrum_plan q{};
        if (!room || !dot_plan(p, m, q) || adjust_dot_bytes(q, p, m) > room) return false;
        frame_scope scope(e.stack);
        const void *tables = spectrum_tables(q, e.stack);
        void *sa = e.stack.take(q.spectrum_bytes, 64), *sb = e.stack.take(q.spectrum_bytes, 64);
        void *s0 = e.stack.take(q.spectrum_bytes, 64), *s1 = e.stack.take(q.spectrum_bytes, 64);
        limb *X = e.stack.take<limb>(p + m + 1), *Y = e.stack.take<limb>(p + m + 1);
        limb *c = e.stack.take<limb>(m), *alo = e.stack.take<limb>(p);
        const size_t terms = std::min(p, m);
        if (team_dot(q)) {   // as tasks: six forwards, the rows of X, Y, two tails
            void *s2 = e.stack.take(q.spectrum_bytes, 64), *s3 = e.stack.take(q.spectrum_bytes, 64);
            limb *c2 = e.stack.take<limb>(m);
            dot_tasks j;
            j.p = &q, j.tables = tables, j.nf = 6, j.nr = 2, j.cols = 1, j.nt = 2;
            void *const sp[6] = {sa, sb, s0, s1, s2, s3};
            const limb *const src[6] = {a, b, M.u[1][1], M.u[0][1], M.u[1][0], M.u[0][0]};
            for (unsigned t = 0; t < 6; ++t) j.spec[t] = sp[t], j.src[t] = src[t], j.srcn[t] = t < 2 ? p : m;
            j.comp[3] = c, j.comp[4] = c2;
            j.a[0][0] = s0, j.a[0][1] = s1, j.a[1][0] = s2, j.a[1][1] = s3, j.b[0][0] = sa, j.b[1][0] = sb;
            j.r[0] = X, j.r[1] = Y, j.ta[0] = s0, j.ta[1] = s2, j.rn = p + m + 1, j.terms = terms;
            j.scratch_bytes = spectrum_dot_tail_bytes(q);
            j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
            run_tasks(j);
        } else {
            spectrum_forward(q, tables, e, sa, a, p);
            spectrum_forward(q, tables, e, sb, b, p);
            spectrum_forward(q, tables, e, s0, M.u[1][1], m);
            for (size_t i = 0; i < m; ++i) c[i] = ~M.u[0][1][i];
            spectrum_forward(q, tables, e, s1, c, m);
            spectrum_dot(q, tables, e, X, p + m + 1, s0, sa, s1, sb, terms, true);
            spectrum_forward(q, tables, e, s0, M.u[0][0], m);
            for (size_t i = 0; i < m; ++i) c[i] = ~M.u[1][0][i];
            spectrum_forward(q, tables, e, s1, c, m);
            spectrum_dot(q, tables, e, Y, p + m + 1, s0, sb, s1, sa, terms, true);
        }
        adjust_finish(X, Y, alo, n, a, b, p, m, ah, bh);
        return true;
    }

    // The adjustments' end: a <- a_top B^p + X + b_lo - b_lo B^m, b <- b_top B^p + Y + a_lo - a_lo B^m (X, Y of p + m + 1
    // limbs; alo: room for a_lo), the carries above n limbs in ah, bh; on the team as the dots.
    void adjust_finish(const limb *X, const limb *Y, limb *alo, size_t n, limb *a, limb *b, size_t p, size_t m, limb &ah,
                       limb &bh) const noexcept {
        exec_copy(e, alo, a, p);
        exec_copy(e, a, X, p);
        ah = add_on(e, a + p, n - p, X + p, m + 1);
        ah += add_on(e, a, n, b, p);
        limb cy = sub_on(e, a + m, n - m, b, p);
        SBN4_INVARIANT(cy <= ah, "gcd: an adjusted a stays nonnegative");
        ah -= cy;
        exec_copy(e, b, Y, p);
        bh = add_on(e, b + p, n - p, Y + p, m + 1);
        bh += add_on(e, b, n, alo, p);
        cy = sub_on(e, b + m, n - m, alo, p);
        SBN4_INVARIANT(cy <= bh, "gcd: an adjusted b stays nonnegative");
        bh -= cy;
    }

    // The same by NTT48 dots (beyond the PQ16 dots' ring): a_lo's and b_lo's spectra stored, each dot's operands the
    // entry and the complement with a zero limb above (m + 1 limbs: the sum's carry stays inside the dot's limbs).
    bool adjust_mac(const matrix &M, size_t n, limb *a, limb *b, size_t p, uint64_t room, limb &ah,
                    limb &bh) const noexcept {
        const size_t m = M.n;
        ntt48_plan q{};
        if (!room || !mac_plan(m + 1, p, q) || adjust_mac_bytes(q) > room) return false;
        SBN4_INVARIANT(m < M.cap, "gcd: an entry's zero limb above its length");
        frame_scope scope(e.stack);
        frame tf(e.stack.take(q.table_bytes), q.table_bytes);
        const team_view tv = mac_team(q);
        const void *tables = ntt48_prepare(q, tf, tv);
        void *sa = e.stack.take(ntt48_spectrum_bytes(q)), *sb = e.stack.take(ntt48_spectrum_bytes(q));
        void *work = e.stack.take(q.work_bytes, std::max<uint64_t>(q.work_alignment, 64));
        limb *X = e.stack.take<limb>(p + m + 1), *Y = e.stack.take<limb>(p + m + 1);
        limb *c01 = e.stack.take<limb>(m + 1), *c10 = e.stack.take<limb>(m + 1), *alo = e.stack.take<limb>(p);
        complement_on(e, c01, M.u[0][1], m);
        complement_on(e, c10, M.u[1][0], m);
        c01[m] = c10[m] = 0;
        forward_mac2(q, tables, sa, a, sb, b, X, M.u[1][1], c01, work, tv);
        ntt48_mac(q, tables, Y, M.u[0][0], sb, c10, sa, work, tv);
        adjust_finish(X, Y, alo, n, a, b, p, m, ah, bh);
        return true;
    }

    // (a; b) <- M^-1 (a; b) on n limbs whose top n - p are already reduced (GMP hgcd_matrix_adjust): the low p limbs
    // become u11 a - u01 b, u00 b - u10 a. The new length (a[n], b[n] written when it grows).
    size_t adjust(const matrix &M, size_t n, limb *a, limb *b, size_t p, const slot &s) const noexcept {
        SBN4_INVARIANT(p + M.n < n, "gcd: an adjustment's low part below the reduced top");
        limb ah, bh;
        if (!adjust_dot(M, n, a, b, p, s.dot, ah, bh) && !adjust_mac(M, n, a, b, p, s.dot, ah, bh)) {
            frame_scope scope(e.stack);
            const size_t room = s.an + s.bn + 1;
            limb *t0 = e.stack.take<limb>(room), *t1 = e.stack.take<limb>(room);
            product(e, t0, a, p, M.u[1][1], M.n, s, rule);
            product(e, t1, a, p, M.u[1][0], M.n, s, rule);
            std::memcpy(a, t0, p * sizeof(limb));
            ah = add(a + p, a + p, n - p, t0 + p, M.n);
            product(e, t0, b, p, M.u[0][1], M.n, s, rule);
            limb cy = sub(a, a, n, t0, p + M.n);
            SBN4_INVARIANT(cy <= ah, "gcd: an adjusted a stays nonnegative");
            ah -= cy;
            product(e, t0, b, p, M.u[0][0], M.n, s, rule);
            std::memcpy(b, t0, p * sizeof(limb));
            bh = add(b + p, b + p, n - p, t0 + p, M.n);
            cy = sub(b, b, n, t1, p + M.n);
            SBN4_INVARIANT(cy <= bh, "gcd: an adjusted b stays nonnegative");
            bh -= cy;
        }
        if (ah | bh) {
            a[n] = ah;
            b[n] = bh;
            ++n;
        } else if (!(a[n - 1] | b[n - 1])) {
            --n;
        }
        SBN4_INVARIANT(a[n - 1] | b[n - 1], "gcd: an adjustment loses at most one limb");
        return n;
    }

    // ---- division ----

    // q = floor(b / a) (room for bn - an + 2 limbs; with a of one or two limbs q takes bn limbs, the top ones zero),
    // r[0 .. an) = b mod a (a[an - 1] != 0, bn >= an): a short divisor by core::div_short; plan::fdiv_residue for a long
    // quotient where the frame's room holds its plan; else the schoolbook.
    void divide(limb *q, limb *r, const limb *b, size_t bn, const limb *a, size_t an) const noexcept {
        if (an <= 2) {
            std::memset(r, 0, an * sizeof(limb));
            core::div_short(q, r, b, bn, 0, a, an);
            return;
        }
        const size_t qn = bn - an + 1;
        if (qn > 32 && an > 32 && fdiv_residue(e, q, r, b, bn, a, an, residue_want::remainder, *rule.tu).ok()) return;
        frame_scope scope(e.stack);
        limb *work = e.stack.take<limb>(core::div_school_work(an));
        // R = b's top an - 1 limbs (below a), N = the rest.
        std::memcpy(r, b + qn, (an - 1) * sizeof(limb));
        r[an - 1] = 0;
        core::div_school(q, r, b, qn, a, an, work);
    }

    // One reduction of a, b (n limbs, the top limb of one nonzero), GMP gcd_subdiv_step: a subtraction, then a division
    // of the larger by the smaller, each quotient to the hook (hook.quotient(q, qn, d): b -= q a for d = 0, a -= q b for
    // d = 1; q may have top zeros, even be zero). s > 0: both stay above s limbs, 0 when no reduction is possible.
    // s = 0: 0 when the GCD is found (hook.found(g, gn, d, q, qn): d = -1 when a = b at the start; q the last
    // quotient or null).
    template <class Hook>
    size_t subdiv(limb *ap, limb *bp, size_t n, size_t s, Hook &hook) const noexcept {
        size_t an = norm(ap, n), bn = norm(bp, n);
        unsigned swapped = 0;
        if (an == bn) {
            const int c = compare(ap, bp, an);
            if (!c) {
                if (!s) hook.found(ap, an, -1, nullptr, 0);
                return 0;
            }
            if (c > 0) std::swap(ap, bp), swapped ^= 1;
        } else if (an > bn) {
            std::swap(ap, bp), std::swap(an, bn), swapped ^= 1;
        }
        if (an <= s) {
            if (!s) hook.found(bp, bn, int(swapped ^ 1), nullptr, 0);
            return 0;
        }
        SBN4_INVARIANT(!sub(bp, bp, bn, ap, an), "gcd: the larger minus the smaller");
        bn = norm(bp, bn);
        if (bn <= s) {   // undo
            const limb cy = add(bp, ap, an, bp, bn);
            if (cy) bp[an] = cy;
            return 0;
        }
        const limb one = 1;
        if (an == bn) {
            const int c = compare(ap, bp, an);
            if (!c) {
                if (s) hook.quotient(&one, 1, swapped);
                else hook.found(bp, bn, int(swapped), nullptr, 0);
                return 0;
            }
            hook.quotient(&one, 1, swapped);
            if (c > 0) std::swap(ap, bp), swapped ^= 1;
        } else {
            hook.quotient(&one, 1, swapped);
            if (an > bn) std::swap(ap, bp), std::swap(an, bn), swapped ^= 1;
        }
        frame_scope scope(e.stack);
        const size_t qn = bn - an + 1;
        limb *q = e.stack.take<limb>(qn + 2);
        {
            frame_scope work(e.stack);
            limb *r = e.stack.take<limb>(an);
            divide(q, r, bp, bn, ap, an);
            std::memcpy(bp, r, an * sizeof(limb));
        }
        bn = norm(bp, an);
        if (bn <= s) {
            if (!s) {
                hook.found(ap, an, int(swapped), q, qn);
                return 0;
            }
            // The quotient is one too large: add a back.
            if (bn) {
                const limb cy = add(bp, ap, an, bp, bn);
                if (cy) bp[an++] = cy;
            } else {
                std::memcpy(bp, ap, an * sizeof(limb));
            }
            SBN4_INVARIANT(!core::sub_1(q, qn, 1), "gcd: a decremented quotient");
        }
        hook.quotient(q, qn, swapped);
        return an;
    }

    // ---- the HGCD ----

    template <class Obs>
    struct hgcd_hook {
        const engine &E;
        matrix &M;
        unsigned k;
        Obs obs;
        void quotient(const limb *q, size_t qn, unsigned d) const noexcept {
            qn = norm(q, qn);
            if (!qn) return;
            obs(d, q[0]);
            E.update_q(M, q, qn, d, E.lv[k].upd);
        }
        void found(const limb *, size_t, int, const limb *, size_t) const noexcept {}
    };

    // body() (a leaf's steps on M) on the caller with M's compositions on the team's second rank, where there is one
    // (and no leaf is running yet); else body() alone.
    template <class F>
    void with_leaf_rank(matrix &M, F &&body) const noexcept {
        if (ring || rule.threads < 2 || !e.team.t || e.team.width < 2) return body();
        leaf_ring r;
        r.M = &M;
        struct ctx {
            leaf_ring *r;
            F *body;
        } c{&r, &body};
        ring = &r;
        team_fork(team_part(e.team, 0, 2), 1, [](void *p, unsigned part, team_view) {
            auto &x = *static_cast<ctx *>(p);
            if (part == 0) {
                (*x.body)();
                x.r->stop.store(1, std::memory_order_release);
                return;
            }
            uint64_t t = 0;
            for (;;) {
                const uint64_t h = x.r->head.load(std::memory_order_acquire);
                if (t == h) {
                    if (x.r->stop.load(std::memory_order_acquire) && t == x.r->head.load(std::memory_order_acquire)) break;
                    __builtin_ia32_pause();
                    continue;
                }
                for (; t < h; ++t) mul_1_now(*x.r->M, x.r->rec[t % leaf_ring::cap]);
                x.r->tail.store(t, std::memory_order_release);
            }
        }, &c);
        ring = nullptr;
    }

    // One step of the HGCD at depth k (GMP hgcd_step): a Lehmer head on the top two limbs, else subdiv.
    template <class Obs>
    size_t step(size_t n, limb *a, limb *b, size_t s, matrix &M, unsigned k, Obs obs) const noexcept {
        const limb mask = a[n - 1] | b[n - 1];
        SBN4_INVARIANT(mask, "gcd: a step's top limb");
        limb ah, al, bh, bl;
        if (n == s + 1) {
            if (mask < 4) goto subtract;
            ah = a[n - 1], al = a[n - 2], bh = b[n - 1], bl = b[n - 2];
        } else if (mask >> 63) {
            ah = a[n - 1], al = a[n - 2], bh = b[n - 1], bl = b[n - 2];
        } else {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (a[n - 1] << sh) | (a[n - 2] >> (64 - sh));
            al = (a[n - 2] << sh) | (a[n - 3] >> (64 - sh));
            bh = (b[n - 1] << sh) | (b[n - 2] >> (64 - sh));
            bl = (b[n - 2] << sh) | (b[n - 3] >> (64 - sh));
        }
        {
            word_matrix H;
            if (core::gcd::head_matrix<33>(ah, al, bh, bl, &H, obs)) {
                mul_1(M, H);
                return core::gcd::rows_reduce(a, b, n, H, core::gcd::leaf_split(n));
            }
        }
    subtract:
        hgcd_hook<Obs> hook{*this, M, k, obs};
        return subdiv(a, b, n, s, hook);
    }

    // Reduce a, b (n limbs at depth k, in place) while both keep more than s = n / 2 + 1 limbs (GMP hgcd: until their
    // difference fits s); M (the caller's, room for an n-limb HGCD) accumulates the reduction from the right, obs sees
    // every quotient in order. The new length, 0 when no reduction was possible.
    template <class Obs>
    size_t hgcd(limb *a, limb *b, size_t n, matrix &M, unsigned k, Obs obs) const noexcept {
        const size_t s = n / 2 + 1;
        if (n <= s) return 0;
        bool success = false;
        size_t nn;
        if (n > leaf && k + 1 < depths) {
            const size_t n2 = (3 * n) / 4 + 1, p = n / 2;
            nn = reduce(a, b, n, p, M, k, obs);
            if (nn) {
                n = nn;
                success = true;
            }
            // GMP steps down to n2 here; only as far as the second half's top part (2 n - 2 s - 1 limbs) needs to fit
            // the child level: the second half absorbs the rest (its formula holds for any n), where each step is a
            // pass over the whole node and an approximate first half falls short by about a limb per level below it
            // (libsbn v3 src/gcd/middle.cpp: compensate instead of propagating; 2026-10-31).
            while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {
                nn = step(n, a, b, s, M, k, obs);
                if (!nn) return success ? n : 0;
                n = nn;
                success = true;
            }
            if (n > s + 2) {
                const size_t p2 = 2 * s - n + 1;
                frame_scope scope(e.stack);
                matrix M1 = new_matrix(e.stack, matrix_limbs(lv[k + 1].n));
                nn = hgcd(a + p2, b + p2, n - p2, M1, k + 1, obs);
                if (nn) {
                    n = adjust(M1, p2 + nn, a, b, p2, lv[k].adj2);
                    if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                    success = true;
                }
            }
        }
        if (n <= leaf) {   // a leaf (its matrix on the team's second rank where there is one)
            with_leaf_rank(M, [&] {
                for (;;) {
                    nn = step(n, a, b, s, M, k, obs);
                    if (!nn) break;
                    n = nn;
                    success = true;
                }
            });
            return success ? n : 0;
        }
        for (;;) {
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success ? n : 0;
            n = nn;
            success = true;
        }
    }

    // ---- the approximate HGCD (GMP mpn_hgcd_reduce, mpn_hgcd_appr, hgcd_matrix_apply; 2026-10-31) ----

    // GMP mpn_hgcd_reduce at depth k: M (identity) from the top n - p limbs of a, b (n limbs), then (a; b) <- M^-1
    // (a; b); the new length, 0 when none. From reduce_min limbs where the level has the application's room: the
    // approximate HGCD of a copy of the top and the matrix applied to the whole pair; else the top's HGCD in place and
    // the adjustment.
    template <class Obs>
    size_t reduce(limb *a, limb *b, size_t n, size_t p, matrix &M, unsigned k, Obs obs) const noexcept {
        const level &L = lv[k];
        if (!L.apply || n < reduce_min) {
            const size_t nn = hgcd(a + p, b + p, n - p, M, k + 1, obs);
            return nn ? adjust(M, p + nn, a, b, p, L.adj1) : 0;
        }
        {
            frame_scope scope(e.stack);
            const size_t c = n - p;
            limb *A = e.stack.take<limb>(c + 1), *B = e.stack.take<limb>(c + 1);
            std::memcpy(A, a + p, c * sizeof(limb));
            std::memcpy(B, b + p, c * sizeof(limb));
            A[c] = B[c] = 0;
            if (!appr(A, B, c, M, k + 1, obs)) return 0;
        }
        return apply(M, a, b, n, k);
    }

    // GMP mpn_hgcd_appr at depth k: M (the caller's) accumulates a reduction of a, b (n limbs, destroyed) as the HGCD's
    // but the reduced pair is not computed: the first half by reduce, the second matrix-only, the leaf on truncated
    // operands (each dropped limb costs a bit of the target, so the matrix may reduce a little less). Every quotient
    // is one of the pair's (obs sees them). True when some reduction was found.
    template <class Obs>
    bool appr(limb *a, limb *b, size_t n, matrix &M, unsigned k, Obs obs) const noexcept {
        if (n <= 2) return false;
        size_t s = n / 2 + 1;
        bool success = false;
        if (n <= leaf || k + 1 >= depths) {
            if (n <= leaf && !ring && rule.threads >= 2 && e.team.t && e.team.width >= 2) {
                with_leaf_rank(M, [&] { success = appr(a, b, n, M, k, obs); });
                return success;
            }
            // Aim at 64 s - extra_bits bits; the low p limbs go when n <= 2 s - p (one bit for the truncation).
            unsigned extra_bits = 0;
            while (n > 2) {
                const size_t nn = step(n, a, b, s, M, k, obs);
                if (!nn) break;
                n = nn;
                success = true;
                if (64 * (n + 1) + 2 * extra_bits <= 128 * s) {
                    const size_t p = (64 * (2 * s - n) - 2 * extra_bits) / 64;
                    if (!extra_bits) {
                        // Crossing a limb boundary bumps s: not when min(a, b) would fall below 64 s bits.
                        if (s + 1 == n || zero(a + s + 1, n - s - 1) || zero(b + s + 1, n - s - 1)) continue;
                        extra_bits = 63;
                        ++s;
                    } else {
                        --extra_bits;
                    }
                    a += p, b += p, n -= p, s -= p;
                }
            }
            if (extra_bits) {
                // A limb was dropped: the one below takes the extra bits (a shifted left by them).
                --a, --b;
                a[0] = shift_down(a + 1, n, 64 - extra_bits);
                b[0] = shift_down(b + 1, n, 64 - extra_bits);
                n += (a[n] | b[n]) != 0;
                while (n > 2) {
                    const size_t nn = step(n, a, b, s, M, k, obs);
                    if (!nn) return true;
                    n = nn;
                }
            }
            if (n == 2) {
                word_matrix H;
                if (core::gcd::head_matrix<33>(a[1], a[0], b[1], b[0], &H, obs)) {
                    mul_1(M, H);
                    success = true;
                }
            }
            return success;
        }
        const size_t n2 = (3 * n) / 4 + 1;
        size_t nn = reduce(a, b, n, n / 2, M, k, obs);
        if (nn) n = nn, success = true;
        while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {   // as hgcd's: the second half absorbs the rest
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success;
            n = nn;
            success = true;
        }
        if (n > s + 2) {
            const size_t p = 2 * s - n + 1;
            frame_scope scope(e.stack);
            matrix M1 = new_matrix(e.stack, matrix_limbs(lv[k + 1].n));
            if (appr(a + p, b + p, n - p, M1, k + 1, obs)) {
                if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                return true;
            }
        }
        for (;;) {
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success;
            n = nn;
            success = true;
        }
    }

    // GMP hgcd_matrix_apply at depth k: (a; b) <- M^-1 (a; b) on all n limbs (M from the approximate HGCD of their top);
    // the new length. A = m00 alpha + m01 beta bounds alpha by A / m00 (and B / m10), so the reduced pair fits nn
    // limbs and its value mod B^c - 1 (c >= nn + 1) is the value: the pair folded to c limbs, then as adjust's dots on
    // the ring with the complements u01' = B^m - 1 - u01, u10' (m = M.n): alpha = u11 a + u01' b - b (B^m - 1),
    // beta = u00 b + u10' a - a (B^m - 1), the last terms a rotation by m and an addition. The ring of the actual nn
    // where its bytes fit the level's room, else the room's (the node's worst, nn <= n).
    size_t apply(const matrix &M, limb *a, limb *b, size_t n, unsigned k) const noexcept {
        const size_t m = M.n, an = norm(a, n), bn = norm(b, n);
        size_t un = SIZE_MAX, vn = SIZE_MAX;
        auto bound = [&](size_t &x, unsigned i, unsigned j) {
            const size_t l = norm(M.u[i][j], m), v = i ? bn : an;
            if (l) x = std::min(x, (v >= l ? v - l : 0) + 1);
        };
        bound(un, 0, 0), bound(un, 1, 0), bound(vn, 0, 1), bound(vn, 1, 1);
        size_t nn = std::min(std::max(un, vn), n);
        if (lv[k].apply48) return apply_mac(M, a, b, n, k, nn);
        spectrum_plan q{};
        if (!apply_plan(nn + 1, n, m, q) || apply_bytes(q, m) > lv[k].apply) {
            const bool ok = apply_plan(lv[k].n + 1, lv[k].n, matrix_limbs(lv[k + 1].n), q);
            SBN4_INVARIANT(ok && apply_bytes(q, m) <= lv[k].apply, "gcd: an application within its level's room");
        }
        const size_t c = q.ring;
        frame_scope scope(e.stack);
        const void *tables = spectrum_tables(q, e.stack);
        void *sa = e.stack.take(q.spectrum_bytes, 64), *sb = e.stack.take(q.spectrum_bytes, 64);
        void *s0 = e.stack.take(q.spectrum_bytes, 64), *s1 = e.stack.take(q.spectrum_bytes, 64);
        limb *X = e.stack.take<limb>(c), *Y = e.stack.take<limb>(c);
        limb *t = e.stack.take<limb>(m);
        const size_t la = ring_fold(e, a, n, c), lb = ring_fold(e, b, n, c), terms = std::min(std::max(la, lb), m);
        if (team_dot(q)) {   // as tasks: six forwards, the rows of X, Y, two tails
            void *s2 = e.stack.take(q.spectrum_bytes, 64), *s3 = e.stack.take(q.spectrum_bytes, 64);
            limb *t2 = e.stack.take<limb>(m);
            dot_tasks j;
            j.p = &q, j.tables = tables, j.nf = 6, j.nr = 2, j.cols = 1, j.nt = 2;
            void *const sp[6] = {sa, sb, s0, s1, s2, s3};
            const limb *const src[6] = {a, b, M.u[1][1], M.u[0][1], M.u[1][0], M.u[0][0]};
            const size_t sn[6] = {la, lb, m, m, m, m};
            for (unsigned i = 0; i < 6; ++i) j.spec[i] = sp[i], j.src[i] = src[i], j.srcn[i] = sn[i];
            j.comp[3] = t, j.comp[4] = t2;
            j.a[0][0] = s0, j.a[0][1] = s1, j.a[1][0] = s2, j.a[1][1] = s3, j.b[0][0] = sa, j.b[1][0] = sb;
            j.r[0] = X, j.r[1] = Y, j.ta[0] = s0, j.ta[1] = s2, j.rn = c, j.terms = terms, j.ring = true;
            j.scratch_bytes = spectrum_dot_tail_bytes(q);
            j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
            run_tasks(j);
            return apply_finish(X, Y, a, b, la, lb, c, m, nn);
        }
        spectrum_forward(q, tables, e, sa, a, la);
        spectrum_forward(q, tables, e, sb, b, lb);
        spectrum_forward(q, tables, e, s0, M.u[1][1], m);
        for (size_t i = 0; i < m; ++i) t[i] = ~M.u[0][1][i];
        spectrum_forward(q, tables, e, s1, t, m);
        spectrum_dot(q, tables, e, X, c, s0, sa, s1, sb, terms, true, true);
        spectrum_forward(q, tables, e, s0, M.u[0][0], m);
        for (size_t i = 0; i < m; ++i) t[i] = ~M.u[1][0][i];
        spectrum_forward(q, tables, e, s1, t, m);
        spectrum_dot(q, tables, e, Y, c, s0, sb, s1, sa, terms, true, true);
        return apply_finish(X, Y, a, b, la, lb, c, m, nn);
    }

    // The application's end: X = u11 a + u01' b, Y = u00 b + u10' a mod B^c - 1 (a, b folded to la, lb limbs) become
    // alpha = X - b (B^m - 1), beta = Y - a (B^m - 1), canonical, written over a, b (nn limbs); the new length.
    size_t apply_finish(limb *X, limb *Y, limb *a, limb *b, size_t la, size_t lb, size_t c, size_t m,
                        size_t nn) const noexcept {
        // x <- x + v - v B^m (mod B^c - 1), v of l limbs: v B^m is v rotated by m, v[0 .. h) at r, the rest at 0.
        auto correct = [&](limb *x, const limb *v, size_t l) {
            ring_add(e, x, v, l, c);
            const size_t r = m % c, h = std::min(l, c - r);
            ring_sub_at(e, x, c, r, v, h);
            ring_sub_at(e, x, c, 0, v + h, l - h);
            if (std::all_of(x, x + c, [](limb w) { return w == ~limb(0); })) std::memset(x, 0, c * sizeof(limb));
        };
        correct(X, b, lb);
        correct(Y, a, la);
        SBN4_INVARIANT(nn < c && norm(X, c) <= nn && norm(Y, c) <= nn, "gcd: an applied pair within its bound");
        exec_copy(e, a, X, nn);
        exec_copy(e, b, Y, nn);
        while (nn && !(a[nn - 1] | b[nn - 1])) --nn;
        SBN4_INVARIANT(nn, "gcd: an applied pair nonzero");
        return nn;
    }

    // The application by NTT48 ring dots (a level without a PQ16 ring for it): a, b folded and stored, the entries and
    // complements as each dot's operands (zero above m); by pieces where the actual nn's ring does not fit the room.
    size_t apply_mac(const matrix &M, limb *a, limb *b, size_t n, unsigned k, size_t nn) const noexcept {
        const size_t m = M.n;
        ntt48_plan q{};
        if (!apply_mac_plan(nn + 1, n, m, q) || apply_mac_bytes(q) > lv[k].apply) return apply_mac_pieces(M, a, b, n, k, nn);
        SBN4_INVARIANT(m <= q.an && q.an <= M.cap, "gcd: an application's entries within its plan");
        const size_t c = ntt48_ring_limbs(q);
        frame_scope scope(e.stack);
        frame tf(e.stack.take(q.table_bytes), q.table_bytes);
        const team_view tv = mac_team(q);
        const void *tables = ntt48_prepare(q, tf, tv);
        void *sa = e.stack.take(ntt48_spectrum_bytes(q)), *sb = e.stack.take(ntt48_spectrum_bytes(q));
        void *work = e.stack.take(q.work_bytes, std::max<uint64_t>(q.work_alignment, 64));
        limb *X = e.stack.take<limb>(c), *Y = e.stack.take<limb>(c);
        limb *t0 = e.stack.take<limb>(q.an), *t1 = e.stack.take<limb>(q.an);
        const size_t la = ring_fold(e, a, n, c), lb = ring_fold(e, b, n, c);
        SBN4_INVARIANT(la == lb && la == q.bn, "gcd: a folded pair the dot's stored side");
        complement_on(e, t0, M.u[0][1], m);
        complement_on(e, t1, M.u[1][0], m);
        std::memset(t0 + m, 0, (q.an - m) * sizeof(limb));
        std::memset(t1 + m, 0, (q.an - m) * sizeof(limb));
        forward_mac2(q, tables, sa, a, sb, b, X, M.u[1][1], t0, work, tv);
        ntt48_mac(q, tables, Y, M.u[0][0], sb, t1, sa, work, tv);
        return apply_finish(X, Y, a, b, la, lb, c, m, nn);
    }

    // The application by pieces (a matrix of little reduction: the actual nn's ring beyond the room): the pair in P
    // pieces (h limbs, the last r), each piece's dots X_i = u11 a_i + u01' b_i, Y_i = u00 b_i + u10' a_i on a ring above
    // their sums (exact: below 2 B^(l + m)), added into the whole sums X, Y at the piece's offset; then alpha = X + b -
    // b B^m, beta = Y + a - a B^m exactly (nn limbs), written over a, b. The fewest pieces whose plans fit the room.
    size_t apply_mac_pieces(const matrix &M, limb *a, limb *b, size_t n, unsigned k, size_t nn) const noexcept {
        const size_t m = M.n, w = n + m + 2;
        ntt48_plan qh{}, qr{};
        size_t h = 0, r = 0;
        for (size_t P : {2, 3, 4, 6, 8, 12, 16}) {
            pieces_of(n, P, h, r);
            if (apply_mac_plan(h + m + 2, h, m, qh) && apply_pieces_bytes(qh, n, m) <= lv[k].apply &&
                apply_mac_plan(r + m + 2, r, m, qr) && apply_pieces_bytes(qr, n, m) <= lv[k].apply)
                break;
            h = 0;
        }
        SBN4_INVARIANT(h && m <= qh.an && m <= qr.an && qh.an <= M.cap && qr.an <= M.cap,
                       "gcd: an application by pieces within its level's room");
        frame_scope scope(e.stack);
        limb *X = e.stack.take<limb>(w), *Y = e.stack.take<limb>(w);
        exec_zero(e, X, w);
        exec_zero(e, Y, w);
        // The pieces of one plan (the full ones, then the last): its tables once.
        auto run = [&](const ntt48_plan &q, size_t o0, size_t o1) {
            const size_t c = ntt48_ring_limbs(q), l = q.bn;
            frame_scope piece(e.stack);
            frame tf(e.stack.take(q.table_bytes), q.table_bytes);
            const team_view tv = mac_team(q);
            const void *tables = ntt48_prepare(q, tf, tv);
            void *sa = e.stack.take(ntt48_spectrum_bytes(q)), *sb = e.stack.take(ntt48_spectrum_bytes(q));
            void *work = e.stack.take(q.work_bytes, std::max<uint64_t>(q.work_alignment, 64));
            limb *T = e.stack.take<limb>(c);
            limb *t0 = e.stack.take<limb>(q.an), *t1 = e.stack.take<limb>(q.an);
            complement_on(e, t0, M.u[0][1], m);
            complement_on(e, t1, M.u[1][0], m);
            std::memset(t0 + m, 0, (q.an - m) * sizeof(limb));
            std::memset(t1 + m, 0, (q.an - m) * sizeof(limb));
            SBN4_INVARIANT(l + m + 2 <= c, "gcd: a piece's sums within its ring");
            for (size_t o = o0; o < o1; o += l) {
                forward_mac2(q, tables, sa, a + o, sb, b + o, T, M.u[1][1], t0, work, tv);
                SBN4_INVARIANT(zero(T + l + m + 1, c - l - m - 1), "gcd: a piece's sum exact");
                limb cy = add_on(e, X + o, w - o, T, l + m + 1);
                ntt48_mac(q, tables, T, M.u[0][0], sb, t1, sa, work, tv);
                SBN4_INVARIANT(zero(T + l + m + 1, c - l - m - 1), "gcd: a piece's sum exact");
                cy |= add_on(e, Y + o, w - o, T, l + m + 1);
                SBN4_INVARIANT(!cy, "gcd: the pieces' sums within the pair's");
            }
        };
        run(qh, 0, n - r);
        run(qr, n - r, n);
        // X + b - b B^m and Y + a - a B^m: nonnegative, the reduced pair (a, b read last here).
        limb cy = add_on(e, X, w, b, n);
        cy |= sub_on(e, X + m, w - m, b, n);
        cy |= add_on(e, Y, w, a, n);
        cy |= sub_on(e, Y + m, w - m, a, n);
        SBN4_INVARIANT(!cy && norm(X, w) <= nn && norm(Y, w) <= nn, "gcd: an applied pair within its bound");
        exec_copy(e, a, X, nn);
        exec_copy(e, b, Y, nn);
        while (nn && !(a[nn - 1] | b[nn - 1])) --nn;
        SBN4_INVARIANT(nn, "gcd: an applied pair nonzero");
        return nn;
    }
};

// ---- shapes, quotes ----

mul_rule rule_of(const gcd_plan &p, const tuning &tu) noexcept { return mul_rule{&tu, p.threads, false}; }

// The longer operand's first remainder: the division's frame (0 when it takes the schoolbook) or the schoolbook's work,
// whichever is more, and the quotient.
uint64_t first_remainder_bytes(size_t na, size_t nb, unsigned threads, const tuning &tu) noexcept {
    if (na < nb) std::swap(na, nb);
    if (na == nb) return 0;
    uint64_t d = 0;
    if (nb > 2) {
        div_plan p;
        if (div_query(na, nb, residue_want::remainder, mul_limits{0, threads}, p, tu).ok()) d = p.frame_bytes;
    }
    return limbs_bytes(na - nb + 2) + std::max(d, limbs_bytes(core::div_school_work(nb)));
}

// The first remainder of the longer by the shorter into r (nb limbs): fdiv_residue within the room, else the
// schoolbook (a short divisor: div_short).
void first_remainder(const exec &e, limb *r, const limb *a, size_t na, const limb *b, size_t nb,
                     const tuning &tu) noexcept {
    frame_scope scope(e.stack);
    limb *q = e.stack.take<limb>(na - nb + 2);   // a short divisor's quotient takes na limbs: at most na - nb + 2
    if (nb <= 2) {
        std::memset(r, 0, nb * sizeof(limb));
        core::div_short(q, r, a, na, 0, b, nb);
        return;
    }
    if (fdiv_residue(e, q, r, a, na, b, nb, residue_want::remainder, tu).ok()) return;
    limb *work = e.stack.take<limb>(core::div_school_work(nb));
    std::memcpy(r, a + (na - nb + 1), (nb - 1) * sizeof(limb));
    r[nb - 1] = 0;
    core::div_school(q, r, a, na - nb + 1, b, nb, work);
}

size_t emit(limb *g, const limb *v, size_t n, size_t low) noexcept {
    if (!n) return 0;
    std::memset(g, 0, low * sizeof(limb));
    std::memmove(g + low, v, n * sizeof(limb));
    return low + n;
}

// ---- the GCD's loop ----

struct gcd_found {
    const limb *g = nullptr;
    size_t gn = 0;
    void quotient(const limb *, size_t, unsigned) noexcept {}
    void found(const limb *gp, size_t n, int, const limb *, size_t) noexcept { g = gp, gn = n; }
};

// The loop on the pair A, B (N limbs, the engine's level 0) to the finish: the reduction of the top half (prefix
// n - n / 2) at its level, an exact step where it fails; the takes above the pair.
uint64_t gcd_loop_bytes(const engine &g, size_t N, size_t finish) noexcept {
    const uint64_t terminal = limbs_bytes(core::gcd::small_work(std::min(N, finish), std::min(N, finish)));
    if (N <= finish) return terminal;
    return std::max({g.outer_max(), engine::divide_bytes(N), terminal});
}

}  // namespace

static status quote_gcd(size_t na, size_t nb, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                        gcd_plan &out, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (!na || !nb) return unsupported();
    gcd_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.leaf = uint16_t(leaf), p.finish = uint16_t(finish);
    p.method = uint8_t(m), p.kind = uint8_t(gcd_kind::gcd);
    p.dot_min = uint16_t(std::min<size_t>(dot_min, 0xffff)), p.reduce_min = uint16_t(std::min<size_t>(reduce_min, 0xffff));
    if (m == gcd_method::small) {
        if (std::max(na, nb) > gcd_small_max && std::min(na, nb) > 2) return unsupported();
        p.frame_bytes = limbs_bytes(core::gcd::small_work(na, nb));
    } else {
        const size_t N = std::min(na, nb);
        const mul_rule rule = rule_of(p, tu);
        frame none;
        const exec ex{none};   // a query's engine: its exec is never used
        const engine g(ex, rule, leaf, N, true, p.dot_min, p.reduce_min);
        p.frame_bytes = 2 * limbs_bytes(N + 2) +
                        std::max(first_remainder_bytes(na, nb, p.threads, tu), gcd_loop_bytes(g, N, finish));
        p.worker_stack_bytes = g.stack_need();
    }
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status gcd_query(size_t na, size_t nb, const mul_limits &lim, gcd_plan &p, const tuning &tu) noexcept {
    const bool small = std::max(na, nb) <= gcd_small_max || std::min(na, nb) <= 2;
    return quote_gcd(na, nb, small ? gcd_method::small : gcd_method::hgcd, gcd_leaf, gcd_finish, lim, p, tu,
                     gcd_dot_min, gcd_reduce_min);
}

status gcd_query_forced(size_t na, size_t nb, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                        gcd_plan &p, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote_gcd(na, nb, m, leaf, finish, lim, p, tu, dot_min, reduce_min);
}

size_t gcd_execute(const gcd_plan &p, const exec &e, limb *g, const limb *a, const limb *b,
                   const tuning &tu) noexcept {
    size_t na = p.na, nb = p.nb;
    SBN4_REQUIRE(a[na - 1] && b[nb - 1], "gcd_execute: the queried lengths' top limbs nonzero");
    frame_scope scope(e.stack);
    // Common low zero limbs: they come back in g.
    size_t low = 0;
    while (low < std::min(na, nb) && !(a[low] | b[low])) ++low;
    a += low, b += low, na -= low, nb -= low;
    if (gcd_method(p.method) == gcd_method::small || std::min(na, nb) <= 2) {
        limb *work = e.stack.take<limb>(core::gcd::small_work(na, nb));
        const size_t n = core::gcd::gcd_small(g + low, a, na, b, nb, work);
        std::memset(g, 0, low * sizeof(limb));
        return n ? low + n : 0;
    }
    if (na < nb) std::swap(a, b), std::swap(na, nb);
    // The recursion's sizes and slots from the queried shape (the quote's): a smaller actual shape stays within them.
    const size_t PN = std::min(p.na, p.nb);
    limb *A = e.stack.take<limb>(PN + 2), *B = e.stack.take<limb>(PN + 2);
    const mul_rule rule = rule_of(p, tu);
    const engine eng(e, rule, p.leaf, PN, true, p.dot_min, p.reduce_min);
    std::memcpy(B, b, nb * sizeof(limb));
    if (na > nb) {
        first_remainder(e, A, a, na, b, nb, tu);
        if (!norm(A, nb)) return emit(g, B, nb, low);
    } else {
        std::memcpy(A, a, na * sizeof(limb));
    }
    size_t n = nb;
    while (n > p.finish) {
        if (std::min(norm(A, n), norm(B, n)) <= 2) break;
        const size_t pl = n / 2;
        const unsigned k = eng.outer_depth(n, pl);
        size_t nn;
        {
            frame_scope body(e.stack);
            matrix M = new_matrix(e.stack, matrix_limbs(eng.lv[k + 1].n));
            nn = eng.reduce(A, B, n, pl, M, k, no_observer{});
            if (nn) n = nn;
        }
        if (!nn) {
            gcd_found f;
            const size_t m = eng.subdiv(A, B, n, 0, f);
            if (!m) return emit(g, f.g, f.gn, low);
            n = m;
        }
    }
    const size_t an = norm(A, n), bn = norm(B, n);
    limb *work = e.stack.take<limb>(core::gcd::small_work(an, bn));
    const size_t gn = core::gcd::gcd_small(g + low, A, an, B, bn, work);
    std::memset(g, 0, low * sizeof(limb));
    return gn ? low + gn : 0;
}

status gcd_one(const exec &e, limb *g, size_t &gn, const limb *a, size_t na, const limb *b, size_t nb,
               const tuning &tu) noexcept {
    na = norm(a, na), nb = norm(b, nb);
    if (!na || !nb) {
        const limb *v = na ? a : b;
        gn = na | nb;
        if (gn) std::memcpy(g, v, gn * sizeof(limb));
        return ok_status();
    }
    if (std::max(na, nb) <= gcd_small_max || std::min(na, nb) <= 2) {
        limb work[2 * ((((64 * (gcd_small_max + 1) + 51) / 52) + 7) & ~size_t(7))];
        gn = core::gcd::gcd_small(g, a, na, b, nb, work);
        return ok_status();
    }
    gcd_plan p;
    const uint64_t room = e.stack.room(1);
    const status st = gcd_query(na, nb, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    if (!st.ok()) return st;
    gn = gcd_execute(p, e, g, a, b, tu);
    return ok_status();
}

// ---- the extended GCD (GMP mpn_gcdext, gcdext_lehmer_n, gcdext_hook, compute_v, gcdext_1; mpz_gcdext) ----

namespace {

// One row of the accumulated reduction's cofactors (GMP's gcdext: the input pair A, B and the reduced pair a, b have
// a = u1 A (mod B), b = -u0 A (mod B)); room for the pair's limbs + 3, zero above un.
struct cofactors {
    limb *u0, *u1;
    size_t un;
};

// GMP gcdext_hook: the GCD found (its cofactor the smaller of +u1 and -u0 when a = b), or u0 += q u1 (d = 0; u1 += q
// u0 for d = 1). A long quotient's product by blocks (the quotient and the cofactor add up to the pair's limbs).
struct gcdext_hook {
    const engine &E;
    cofactors &c;
    const slot &blocks;
    limb *tp;              // room for the pair's limbs + 3
    limb *gp, *up;         // the results when found
    size_t gn = 0;
    ptrdiff_t usize = 0;

    void found(const limb *g, size_t n, int d, const limb *, size_t) noexcept {
        std::memcpy(gp, g, n * sizeof(limb));
        gn = n;
        size_t un = c.un;
        if (d < 0) d = compare(c.u0, c.u1, un) < 0;
        const limb *u = d ? c.u0 : c.u1;
        un = norm(u, un);
        std::memcpy(up, u, un * sizeof(limb));
        usize = d ? -ptrdiff_t(un) : ptrdiff_t(un);
    }
    void quotient(const limb *q, size_t qn, unsigned d) noexcept {
        limb *u0 = c.u0, *u1 = c.u1;
        if (d) std::swap(u0, u1);
        qn = norm(q, qn);
        if (!qn) return;
        size_t un = c.un;
        limb cy;
        if (qn == 1) {
            cy = q[0] == 1 ? core::add_n(u0, u0, u1, un) : core::addmul_1(u0, u1, un, q[0]);
        } else {
            size_t u1n = norm(u1, un);
            if (!u1n) return;
            product_blocks(E.e, tp, q, qn, u1, u1n, blocks, E.rule);
            u1n += qn;
            u1n -= tp[u1n - 1] == 0;
            if (u1n >= un) {
                cy = add(u0, tp, u1n, u0, un);
                un = u1n;
            } else {
                cy = add(u0, u0, un, tp, u1n);
            }
        }
        u0[un] = cy;
        c.un = un + (cy > 0);
    }
};


// GMP mpn_gcdext_1: g = gcd(a, b) = u a + v b (a, b > 0).
limb gcdext_1(int64_t &up, int64_t &vp, limb a, limb b) noexcept {
    int64_t u0 = 1, v0 = 0, u1 = 0, v1 = 1;
    if (a < b) goto divide_by_b;
    for (;;) {
        {
            const limb q = a / b;
            a -= q * b;
            if (!a) {
                up = u1, vp = v1;
                return b;
            }
            u0 -= int64_t(q) * u1;
            v0 -= int64_t(q) * v1;
        }
    divide_by_b : {
        const limb q = b / a;
        b -= q * a;
        if (!b) {
            up = u0, vp = v0;
            return a;
        }
        u1 -= int64_t(q) * u0;
        v1 -= int64_t(q) * v0;
    }
    }
}

// GMP gcdext_lehmer_n: g = gcd(a, b) (n limbs, one top limb nonzero; a, b overwritten) and the cofactor u of a (up with
// room n + 3, usize signed): g = u a + v b. The GCD's limbs returned.
size_t lehmer_room(size_t n, const slot &blocks) noexcept { return std::max(n + 3, blocks.an + blocks.bn + 1); }
uint64_t hook_bytes(size_t n, const slot &blocks) noexcept {
    return std::max(engine::divide_bytes(n), limbs_bytes(n + 2) + engine::result_bytes(blocks) + slot_bytes(blocks));
}
uint64_t lehmer_bytes(size_t n, const slot &blocks) noexcept {
    return 2 * limbs_bytes(n + 3) + limbs_bytes(lehmer_room(n, blocks)) + hook_bytes(n, blocks);
}
size_t gcdext_lehmer(const engine &E, limb *gp, limb *up, ptrdiff_t &usize, limb *ap, limb *bp, size_t n,
                     const slot &blocks) noexcept {
    frame_scope scope(E.e.stack);
    limb *u0 = E.e.stack.take<limb>(n + 3), *u1 = E.e.stack.take<limb>(n + 3);
    limb *tp = E.e.stack.take<limb>(lehmer_room(n, blocks));
    std::memset(u0, 0, (n + 3) * sizeof(limb));
    std::memset(u1, 0, (n + 3) * sizeof(limb));
    u1[0] = 1;
    cofactors c{u0, u1, 1};
    gcdext_hook hook{E, c, blocks, tp, gp, up};
    while (n >= 2) {
        const limb mask = ap[n - 1] | bp[n - 1];
        limb ah, al, bh, bl;
        if (mask >> 63) {
            ah = ap[n - 1], al = ap[n - 2], bh = bp[n - 1], bl = bp[n - 2];
        } else if (n == 2) {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (ap[1] << sh) | (ap[0] >> (64 - sh)), al = ap[0] << sh;
            bh = (bp[1] << sh) | (bp[0] >> (64 - sh)), bl = bp[0] << sh;
        } else {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (ap[n - 1] << sh) | (ap[n - 2] >> (64 - sh)), al = (ap[n - 2] << sh) | (ap[n - 3] >> (64 - sh));
            bh = (bp[n - 1] << sh) | (bp[n - 2] >> (64 - sh)), bl = (bp[n - 2] << sh) | (bp[n - 3] >> (64 - sh));
        }
        word_matrix H;
        if (core::gcd::head_matrix<33>(ah, al, bh, bl, &H)) {
            n = core::gcd::rows_reduce(ap, bp, n, H, core::gcd::small_split(n));
            const size_t m = c.un + 1;
            core::gcd::rows_compose(c.u0, c.u1, m, H, core::gcd::small_split(m));
            c.un += (c.u0[c.un] | c.u1[c.un]) != 0;
        } else {
            n = E.subdiv(ap, bp, n, 0, hook);
            if (!n) {
                usize = hook.usize;
                return hook.gn;
            }
        }
    }
    SBN4_INVARIANT(ap[0] && bp[0], "gcdext: the Lehmer steps end on two nonzero words");
    size_t un = c.un;
    if (ap[0] == bp[0]) {
        gp[0] = ap[0];
        if (compare(c.u0, c.u1, un) < 0) {
            un = norm(c.u0, un);
            std::memcpy(up, c.u0, un * sizeof(limb));
            usize = -ptrdiff_t(un);
        } else {
            un = norm(c.u1, un);
            std::memcpy(up, c.u1, un * sizeof(limb));
            usize = ptrdiff_t(un);
        }
        return 1;
    }
    int64_t u, v;
    gp[0] = gcdext_1(u, v, ap[0], bp[0]);
    if (u == 0) {   // v = 1
        un = norm(c.u0, un);
        std::memcpy(up, c.u0, un * sizeof(limb));
        usize = -ptrdiff_t(un);
        return 1;
    }
    if (v == 0) {   // u = 1
        un = norm(c.u1, un);
        std::memcpy(up, c.u1, un * sizeof(limb));
        usize = ptrdiff_t(un);
        return 1;
    }
    bool negate;
    if (u > 0) {
        negate = false;
        v = -v;
    } else {
        negate = true;
        u = -u;
    }
    limb uh = core::mul_1(up, c.u1, un, limb(u));
    const limb vh = core::addmul_1(up, c.u0, un, limb(v));
    if (uh | vh) {
        uh += vh;
        up[un++] = uh;
        if (uh < vh) up[un++] = 1;
    }
    un = norm(up, un);
    usize = negate ? -ptrdiff_t(un) : ptrdiff_t(un);
    return 1;
}

// r = a / b exactly (b's top limb nonzero, an >= bn; r has an - bn + 1 limbs): plan::fdiv_residue within the room, else
// the schoolbook.
uint64_t divexact_bytes(size_t an, size_t bn) noexcept {
    return limbs_bytes(bn) + limbs_bytes(core::div_school_work(bn)) + limbs_bytes(an - bn + 3);
}
void divexact(const engine &E, limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    if (bn > 2 && fdiv_residue(E.e, r, nullptr, a, an, b, bn, residue_want::exact, *E.rule.tu).ok()) return;
    frame_scope scope(E.e.stack);
    limb *rem = E.e.stack.take<limb>(bn), *q = E.e.stack.take<limb>(an - bn + 3);
    E.divide(q, rem, a, an, b, bn);
    std::memcpy(r, q, (an - bn + 1) * sizeof(limb));
}

// GMP compute_v: |v| = |g - u a| / b (u of signed size usize, v of the opposite sign; a, b of n limbs, b nonzero);
// vp has room for n + 2 limbs. v's limbs returned (0 for v = 0).
size_t compute_v_room(size_t n, const slot &s) noexcept { return std::max(2 * n + 2, s.an + s.bn + 1); }
uint64_t compute_v_bytes(size_t n, const slot &s) noexcept {
    return limbs_bytes(compute_v_room(n, s)) + std::max(slot_bytes(s), divexact_bytes(2 * n + 1, n));
}
size_t compute_v(const engine &E, limb *vp, const limb *ap, const limb *bp, size_t n, const limb *gp, size_t gn,
                 const limb *up, ptrdiff_t usize, const slot &s) noexcept {
    frame_scope scope(E.e.stack);
    size_t size = size_t(usize < 0 ? -usize : usize);
    const size_t an = norm(ap, n), bn = norm(bp, n);
    limb *tp = E.e.stack.take<limb>(compute_v_room(n, s));
    product(E.e, tp, ap, an, up, size, s, E.rule);
    size += an;
    if (usize > 0) {   // |v| = (u a - g) / b
        SBN4_INVARIANT(!sub(tp, tp, size, gp, gn), "gcdext: u a >= g");
        size = norm(tp, size);
        if (!size) return 0;
    } else {   // |v| = (g + |u| a) / b
        SBN4_INVARIANT(!add(tp, tp, size, gp, gn), "gcdext: g + |u| a fits");
        size -= tp[size - 1] == 0;
    }
    size_t vn = size + 1 - bn;
    divexact(E, vp, tp, size, bp, bn);
    vn -= vp[vn - 1] == 0;
    return vn;
}

// At most this many outer steps (each removes about a third of the pair: about 40 at 2^28 limbs).
constexpr unsigned history_max = 128;

// The extended GCD's shape: the longer operand's limbs L, the shorter's N (the pair), and the HGCD's top part.
struct ext_shape {
    size_t L, N, top;
};
ext_shape ext_of(size_t na, size_t nb) noexcept {
    const size_t L = std::max(na, nb), N = std::min(na, nb);
    return {L, N, std::max<size_t>(N - N / 3, 1)};   // the first step's top N - N / 2, then n - n / 3
}
// The engine's level 0 (engine::outer_depth): twice the steps' top bound, so level 1 is that bound.
size_t ext_levels(const ext_shape &o) noexcept { return 2 * o.top; }

// The slots of an extended GCD of shape o: a matrix on the cofactor vector, a long quotient's update of an outer
// step's matrix, the Lehmer finish's block products and compute_v, the first quotient times x.
struct ext_slots {
    slot vec, vblocks, outer_q, small_blocks, lehmer_mul, first;
};
ext_slots ext_slots_of(const ext_shape &o, size_t finish, const mul_rule &rule, bool small = false) noexcept {
    const size_t f = std::min(o.N, finish);
    ext_slots s;
    s.small_blocks = slot_of((f + 3) / 2, (f + 3) / 2, rule);
    s.lehmer_mul = slot_of(f + 3, f + 3, rule);
    s.first = slot_of(o.L - o.N + 1, o.N + 1, rule);
    if (small) return s;
    s.vec = slot_of(o.N + 2, matrix_limbs(o.top), rule);
    // An outer division step's matrix can be long; a matrix and the row then add up to at most N + 2 history_max + 2
    // limbs (history_bytes): by blocks of the shorter.
    const size_t half = (o.N + 2 * history_max + 4) / 2;
    s.vblocks = slot_of(half, half, rule);
    s.outer_q = slot_of(o.N + 1, 2, rule);
    return s;
}

// ---- the deferred column (libsbn v3, src/gcd/deferred.cpp; docs/design/gcd.md section 5) ----
// The outer steps' matrices stay in the frame, packed; the Lehmer finish gives the small pair's cofactor row (lu, lv)
// (GMP's choice), and that row goes back through the matrices from the last to the first: with (x, y) = sigma (X, -Y),
// X, Y >= 0, each M = (u00 u01; u10 u11) gives (X, Y) <- (X u11 + Y u10, X u01 + Y u00) (row times M^-1; the signs
// alternate, so the magnitudes add). Both cofactors exactly, no division; each step's products as long as the row.

struct history {
    struct entry {
        const limb *u[2][2];
        size_t n;
        frame::mark mark;
    };
    entry e[history_max];
    unsigned count = 0;
};

// The history's limbs: sum of the matrices' n + 1, four entries each; sum n <= N + 2 count (GMP hgcd_matrix_mul: a
// product's size is at least the sum of the factors' less two; the whole reduction's entries are at most N limbs).
uint64_t history_bytes(size_t N) noexcept { return limbs_bytes(4 * (N + 3 * size_t(history_max))) + 64 * history_max; }

// M (taken at mark, entries cap apart) packed to 4 (n + 1) limbs in place, kept.
void keep(frame &f, frame::mark mark, const matrix &M, history &h) noexcept {
    SBN4_INVARIANT(h.count < history_max, "gcdext: the outer steps' history");
    limb *base = M.u[0][0];
    const size_t w = M.n + 1;
    for (unsigned i = 0; i < 4; ++i) {
        limb *src = M.u[i / 2][i % 2], *dst = base + i * w;
        if (dst != src) std::memmove(dst, src, w * sizeof(limb));
    }
    f.rewind(mark);
    SBN4_INVARIANT(f.take<limb>(4 * w) == base, "gcdext: a packed matrix stays in place");
    history::entry &x = h.e[h.count++];
    for (unsigned i = 0; i < 4; ++i) x.u[i / 2][i % 2] = base + i * w;
    x.n = M.n, x.mark = mark;
}

// The cofactor row's magnitudes X, Y (room for the pair's limbs + 2) through one matrix.
struct row {
    limb *X, *Y;
    size_t xn, yn;
};
size_t column_room(const slot &s, const slot &b) noexcept { return std::max(s.an + s.bn, b.an + b.bn) + 1; }
uint64_t column_bytes(const slot &s, const slot &b) noexcept {
    return 3 * limbs_bytes(column_room(s, b)) + std::max(slot_bytes(s), engine::result_bytes(b) + slot_bytes(b));
}
void column_update(const engine &E, row &v, const history::entry &m, const slot &s, const slot &b) noexcept {
    frame_scope scope(E.e.stack);
    const size_t room = column_room(s, b);
    limb *t0 = E.e.stack.take<limb>(room), *t1 = E.e.stack.take<limb>(room), *t2 = E.e.stack.take<limb>(room);
    const size_t k = std::max(v.xn, v.yn) + m.n;
    SBN4_INVARIANT(k + 1 <= room, "gcdext: a row step within its room");
    auto term = [&](limb *t, const limb *z, size_t zn, const limb *u) {
        if (zn <= s.an && m.n <= s.bn) product(E.e, t, z, zn, u, m.n, s, E.rule);
        else product_blocks(E.e, t, z, zn, u, m.n, b, E.rule);
        std::memset(t + zn + m.n, 0, (k - zn - m.n + 1) * sizeof(limb));
    };
    term(t0, v.X, v.xn, m.u[1][1]);
    term(t1, v.Y, v.yn, m.u[1][0]);
    t0[k] += core::add_n(t0, t0, t1, k);
    term(t2, v.X, v.xn, m.u[0][1]);
    term(t1, v.Y, v.yn, m.u[0][0]);
    t2[k] += core::add_n(t2, t2, t1, k);
    v.xn = norm(t0, k + 1), v.yn = norm(t2, k + 1);
    std::memcpy(v.X, t0, v.xn * sizeof(limb));
    std::memcpy(v.Y, t2, v.yn * sizeof(limb));
}

// The outer step's hook when the HGCD makes no progress: the quotients into the step's matrix; the GCD found (d: 0 g
// is a's, 1 b's, -1 a = b at the start).
struct record_hook {
    const engine &E;
    matrix &M;
    const slot &s;
    const limb *g = nullptr;
    size_t gn = 0;
    int d = 0;
    void quotient(const limb *q, size_t qn, unsigned dd) noexcept {
        qn = norm(q, qn);
        if (qn) E.update_q(M, q, qn, dd, s);
    }
    void found(const limb *gp, size_t n, int dd, const limb *, size_t) noexcept { g = gp, gn = n, d = dd; }
};

// The row (X, Y, sigma) through the history from the top down, each matrix released after its use.
void row_back(const engine &E, history &h, row &v, const ext_slots &S) noexcept {
    while (h.count) {
        const history::entry &m = h.e[--h.count];
        column_update(E, v, m, S.vec, S.vblocks);
        E.e.stack.rewind(m.mark);
    }
}

// A row start: (1, 0) (g is a's), (0, 1) (g is b's) or the Lehmer finish's.
void row_unit(row &v, bool b_side, bool &negative) noexcept {
    v.X[0] = b_side ? 0 : 1, v.Y[0] = b_side ? 1 : 0;
    v.xn = b_side ? 0 : 1, v.yn = b_side ? 1 : 0;
    negative = b_side;   // x = sigma X, y = -sigma Y: (0, 1) is sigma = -1
}

// The extended GCD of the pair A, B (n limbs; A the reduced longer operand) into g and the cofactor row of the pair as
// it was given: x of A in (X, sigma), y of B in Y; A and B become X and Y (their room: the pair's limbs + 2). The GCD's
// limbs returned. The quotes: gcdext_pair_bytes.
size_t gcdext_pair(const engine &E, const ext_slots &S, size_t finish, limb *gp, limb *A, limb *B, size_t n, row &v,
                   bool &negative) noexcept {
    frame &f = E.e.stack;
    history h;
    const size_t N = n;
    size_t gn = 0;
    int unit = 2;   // 0, 1: the GCD found as a's or b's; -1: a = b (the smaller cofactor); 2: the Lehmer finish
    bool first = true;
    while (n > finish) {
        const size_t pl = first ? n / 2 : n / 3;
        first = false;
        const unsigned k = E.outer_depth(n, pl);
        const frame::mark mark = f.save();
        matrix M = new_matrix(f, matrix_limbs(E.lv[k + 1].n));
        size_t nn = E.reduce(A, B, n, pl, M, k, no_observer{});
        if (nn) {
            n = nn;
            keep(f, mark, M, h);
            continue;
        }
        f.rewind(mark);
        M = new_matrix(f, N + 4);
        record_hook hook{E, M, S.outer_q};
        nn = E.subdiv(A, B, n, 0, hook);
        if (!nn) {   // the GCD found: the step's quotients so far are in M
            std::memcpy(gp, hook.g, hook.gn * sizeof(limb));
            gn = hook.gn, unit = hook.d;
            keep(f, mark, M, h);
            break;
        }
        n = nn;
        keep(f, mark, M, h);
    }
    if (unit == 2 && compare(A, B, n) == 0) {
        std::memcpy(gp, A, n * sizeof(limb));
        gn = n, unit = -1;
    }
    if (unit == 2) {   // the Lehmer finish on copies: g = lu a + lv b (lv by compute_v)
        {
            frame_scope scope(f);
            limb *ca = f.take<limb>(n + 2), *cb = f.take<limb>(n + 2), *lu = f.take<limb>(n + 3);
            limb *lv = f.take<limb>(n + 2);
            std::memcpy(ca, A, n * sizeof(limb));
            std::memcpy(cb, B, n * sizeof(limb));
            ptrdiff_t lus;
            gn = gcdext_lehmer(E, gp, lu, lus, ca, cb, n, S.small_blocks);
            if (!lus) {   // lu = 0: g = b, v = 1
                row_unit(v, true, negative);
            } else {
                const size_t lvn = compute_v(E, lv, A, B, n, gp, gn, lu, lus, S.lehmer_mul);
                negative = lus < 0;
                v.xn = size_t(negative ? -lus : lus), v.yn = lvn;
                std::memcpy(v.X, lu, v.xn * sizeof(limb));
                std::memcpy(v.Y, lv, v.yn * sizeof(limb));
            }
        }
        row_back(E, h, v, S);
        return gn;
    }
    if (unit >= 0) {
        row_unit(v, unit == 1, negative);
        row_back(E, h, v, S);
        return gn;
    }
    // a = b: GMP's smaller cofactor of the two (x = u11 from a, -u10 from b): both rows through the history, the
    // smaller x kept. Rare (the reduced pair equal above the finish, or at an outer division step's start).
    {
        frame_scope scope(f);
        limb *X2 = f.take<limb>(N + 2), *Y2 = f.take<limb>(N + 2);
        row w{X2, Y2, 0, 0};
        bool neg2;
        row_unit(w, true, neg2);
        row_unit(v, false, negative);
        for (unsigned i = h.count; i-- > 0;) {
            column_update(E, w, h.e[i], S.vec, S.vblocks);
            column_update(E, v, h.e[i], S.vec, S.vblocks);
        }
        if (w.xn < v.xn || (w.xn == v.xn && compare(w.X, v.X, w.xn) < 0)) {
            std::memcpy(v.X, w.X, w.xn * sizeof(limb));
            std::memcpy(v.Y, w.Y, w.yn * sizeof(limb));
            v.xn = w.xn, v.yn = w.yn, negative = neg2;
        }
    }
    if (h.count) f.rewind(h.e[0].mark);
    return gn;
}

// The takes above the pair (its two buffers taken by the caller).
uint64_t gcdext_pair_bytes(const engine &E, const ext_slots &S, size_t N, size_t finish) noexcept {
    const size_t f = std::min(N, finish);
    const uint64_t lehmer = lehmer_bytes(f, S.small_blocks);
    const uint64_t tail = 3 * limbs_bytes(f + 2) + limbs_bytes(f + 3) +
                          std::max(lehmer, compute_v_bytes(f, S.lehmer_mul));
    if (N <= finish) return tail;
    const uint64_t hgcd_step = E.outer_max();
    const uint64_t subdiv_step = matrix_bytes(N + 4) +
                                 std::max(engine::divide_bytes(N),
                                          limbs_bytes(N + 2) + engine::result_bytes(S.outer_q) + slot_bytes(S.outer_q));
    const uint64_t back = column_bytes(S.vec, S.vblocks);
    const uint64_t equal = 2 * limbs_bytes(N + 2) + back;
    return history_bytes(N) + std::max({hgcd_step, subdiv_step, tail + back, equal});
}

void put(signed_limbs *out, const limb *v, size_t n, bool negative) noexcept {
    if (!out) return;
    std::memmove(out->p, v, n * sizeof(limb));
    out->n = n;
    out->negative = n && negative;
}

}  // namespace

static status quote_gcdext(size_t na, size_t nb, unsigned want, gcd_method m, size_t leaf, size_t finish,
                           const mul_limits &lim, gcd_plan &out, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (!na || !nb || want > 3) return unsupported();
    gcd_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.leaf = uint16_t(leaf), p.finish = uint16_t(m == gcd_method::small ? gcd_small_max : finish);
    p.method = uint8_t(m), p.kind = uint8_t(gcd_kind::gcdext), p.want = uint8_t(want);
    p.dot_min = uint16_t(std::min<size_t>(dot_min, 0xffff)), p.reduce_min = uint16_t(std::min<size_t>(reduce_min, 0xffff));
    const ext_shape o = ext_of(na, nb);
    if (m == gcd_method::small && o.N > gcd_small_max) return unsupported();
    const mul_rule rule = rule_of(p, tu);
    frame none;
    const exec ex{none};
    const bool small = m == gcd_method::small;
    const engine g(ex, rule, leaf, ext_levels(o), !small, p.dot_min, p.reduce_min);
    const ext_slots S = ext_slots_of(o, p.finish, rule, small);
    // The first quotient (kept for y when the operands differ in length), the pair, then the first remainder or the
    // pair's GCD, then y's product.
    const uint64_t q = o.L > o.N ? limbs_bytes(o.L - o.N + 2) : 0;
    const uint64_t first = o.L > o.N ? std::max(first_remainder_bytes(na, nb, p.threads, tu) - limbs_bytes(o.L - o.N + 2),
                                                uint64_t(0))
                                     : 0;
    const uint64_t y = o.L > o.N ? limbs_bytes(o.L + 3) + engine::result_bytes(S.first) + slot_bytes(S.first) : 0;
    p.frame_bytes = q + 2 * limbs_bytes(o.N + 2) + std::max({first, gcdext_pair_bytes(g, S, o.N, p.finish), y});
    uint64_t stack = small ? 0 : g.stack_need();
    for (const slot *s : {&S.vec, &S.vblocks, &S.outer_q, &S.small_blocks, &S.lehmer_mul, &S.first})
        stack = std::max(stack, s->need.stack);
    p.worker_stack_bytes = stack;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status gcdext_query(size_t na, size_t nb, unsigned want, const mul_limits &lim, gcd_plan &p,
                    const tuning &tu) noexcept {
    return quote_gcdext(na, nb, want, std::min(na, nb) <= gcdext_small_max ? gcd_method::small : gcd_method::hgcd,
                        gcd_leaf, gcdext_finish, lim, p, tu, gcd_dot_min, gcd_reduce_min);
}

status gcdext_query_forced(size_t na, size_t nb, unsigned want, gcd_method m, size_t leaf, size_t finish,
                           const mul_limits &lim, gcd_plan &p, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote_gcdext(na, nb, want, m, leaf, finish, lim, p, tu, dot_min, reduce_min);
}

size_t gcdext_execute(const gcd_plan &p, const exec &e, limb *g, signed_limbs *x, signed_limbs *y, const limb *a,
                      const limb *b, const tuning &tu) noexcept {
    size_t na = p.na, nb = p.nb;
    SBN4_REQUIRE(a[na - 1] && b[nb - 1], "gcdext_execute: the queried lengths' top limbs nonzero");
    if (!(p.want & gcdext_x)) x = nullptr;
    if (!(p.want & gcdext_y)) y = nullptr;
    // A the longer (mpz_gcdext's order): its cofactor into sx, the other's into ty.
    signed_limbs *sx = x, *ty = y;
    if (na < nb) std::swap(a, b), std::swap(na, nb), std::swap(sx, ty);
    frame &f = e.stack;
    frame_scope scope(f);
    const ext_shape o = ext_of(p.na, p.nb);
    const mul_rule rule = rule_of(p, tu);
    const bool small = gcd_method(p.method) == gcd_method::small;
    const engine E(e, rule, p.leaf, ext_levels(o), !small, p.dot_min, p.reduce_min);
    const ext_slots S = ext_slots_of(o, p.finish, rule, small);
    limb *q = na > nb ? f.take<limb>(o.L - o.N + 2) : nullptr;
    limb *A = f.take<limb>(o.N + 2), *B = f.take<limb>(o.N + 2);
    std::memcpy(B, b, nb * sizeof(limb));
    size_t qn = 0;
    row v{A, B, 0, 0};
    bool negative = false;
    size_t gn;
    if (na > nb) {   // A = a - q b: x is A's cofactor, y = y' - q x
        frame_scope first(f);
        if (nb <= 2) {
            std::memset(A, 0, nb * sizeof(limb));
            core::div_short(q, A, a, na, 0, b, nb);   // q of na limbs: within its na - nb + 2
        } else if (!fdiv_residue(e, q, A, a, na, b, nb, residue_want::remainder, tu).ok()) {
            limb *work = f.take<limb>(core::div_school_work(nb));
            std::memcpy(A, a + (na - nb + 1), (nb - 1) * sizeof(limb));
            A[nb - 1] = 0;
            core::div_school(q, A, a, na - nb + 1, b, nb, work);
        }
        qn = norm(q, na - nb + 1);
    } else {
        std::memcpy(A, a, na * sizeof(limb));
    }
    if (na > nb && !norm(A, nb)) {   // b | a: g = b, x = 0, y = 1 (the row (0, 1) before the first quotient)
        std::memcpy(g, B, nb * sizeof(limb));
        gn = nb;
        row_unit(v, true, negative);
        qn = 0;   // y = 1 - q 0
    } else {
        gn = gcdext_pair(E, S, p.finish, g, A, B, nb, v, negative);
    }
    // x = sigma X; y = -sigma (Y + q X).
    if (ty) {
        if (qn && v.xn) {
            frame_scope yscope(f);
            limb *t = f.take<limb>(S.first.an + S.first.bn + 1);   // at least the pair's limbs + 3 (y' fits N + 1)
            product(e, t, q, qn, v.X, v.xn, S.first, rule);
            size_t tn = qn + v.xn;
            const limb c = tn >= v.yn ? add(t, t, tn, v.Y, v.yn) : add(t, v.Y, v.yn, t, tn);
            tn = std::max(tn, v.yn);
            if (c) t[tn++] = c;
            tn = norm(t, tn);
            put(ty, t, tn, !negative);
        } else {
            put(ty, v.Y, v.yn, !negative);
        }
    }
    put(sx, v.X, v.xn, negative);
    return gn;
}

status gcdext_one(const exec &e, limb *g, size_t &gn, signed_limbs *x, signed_limbs *y, const limb *a, size_t na,
                  const limb *b, size_t nb, const tuning &tu) noexcept {
    na = norm(a, na), nb = norm(b, nb);
    if (!na || !nb) {   // mpz_gcdext: g = |the other|, its cofactor 1, the zero's 0
        const limb one = 1;
        gn = na | nb;
        if (gn) std::memcpy(g, na ? a : b, gn * sizeof(limb));
        put(x, &one, na ? 1 : 0, false);
        put(y, &one, na ? 0 : (nb ? 1 : 0), false);
        return ok_status();
    }
    const unsigned want = (x ? gcdext_x : 0) | (y ? gcdext_y : 0);
    if (na == 1 && nb == 1) {   // mpn_gcdext on one word: s = u of gcdext_1 (0 for a = b), t = (g - s a) / b
        int64_t u = 0, v = 1;
        g[0] = a[0] == b[0] ? a[0] : gcdext_1(u, v, a[0], b[0]);
        gn = 1;
        if (a[0] == b[0]) u = 0;
        const __int128 t = (__int128(g[0]) - __int128(u) * __int128(a[0])) / __int128(b[0]);
        const limb um = limb(u < 0 ? -u : u), tm = limb(t < 0 ? -t : t);
        put(x, &um, um ? 1 : 0, u < 0);
        put(y, &tm, tm ? 1 : 0, t < 0);
        return ok_status();
    }
    if (std::max(na, nb) <= gcdext_small_max) {   // the Lehmer method in a frame on the machine stack
        gcd_plan p{};
        p.na = na, p.nb = nb, p.threads = 1, p.leaf = uint16_t(gcd_leaf), p.finish = uint16_t(gcd_small_max);
        p.method = uint8_t(gcd_method::small), p.kind = uint8_t(gcd_kind::gcdext), p.want = uint8_t(want);
        p.dot_min = uint16_t(gcd_dot_min), p.reduce_min = uint16_t(gcd_reduce_min);
        alignas(64) unsigned char room[gcdext_small_frame];
        frame f(room, sizeof room);
        p.frame_bytes = sizeof room;
        gn = gcdext_execute(p, exec{f}, g, x, y, a, b, tu);
        return ok_status();
    }
    gcd_plan p;
    const uint64_t room = e.stack.room(1);
    const status st = gcdext_query(na, nb, want, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    if (!st.ok()) return st;
    gn = gcdext_execute(p, e, g, x, y, a, b, tu);
    return ok_status();
}

// ---- the Jacobi symbol (GMP mpn_jacobi_n's structure, Moller's state as v3) ----

namespace {

// GMP jacobi_hook on the outer loop: every quotient into the state; the GCD found: the symbol, 0 unless it is 1.
struct jacobi_hook {
    core::gcd::jacobi_state &s;
    int symbol = 0;
    void quotient(const limb *q, size_t qn, unsigned d) noexcept {
        if (norm(q, qn)) s(d, q[0]);
    }
    void found(const limb *g, size_t gn, int d, const limb *q, size_t qn) noexcept {
        if (q && d >= 0 && norm(q, qn)) s(unsigned(d), q[0]);
        symbol = gn == 1 && g[0] == 1 ? s.sign() : 0;
    }
};

// The pair from (a/n): the numerator's limbs and the odd denominator's; when the numerator is the shorter, its twos and
// reciprocity first, then n mod a'. The jacobi loop runs on N = the shorter's limbs.
uint64_t jacobi_extra_bytes(size_t na, size_t nn) noexcept { return na < nn ? limbs_bytes(na + 1) : 0; }

}  // namespace

static status quote_jacobi(size_t na, size_t nn, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                           gcd_plan &out, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    gcd_plan p;
    const status st = quote_gcd(na, nn, m, leaf, finish, mul_limits{0, lim.threads}, p, tu, dot_min, reduce_min);
    if (!st.ok()) return st;
    p.kind = uint8_t(gcd_kind::jacobi);
    p.frame_bytes += jacobi_extra_bytes(na, nn);
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status jacobi_query(size_t na, size_t nn, const mul_limits &lim, gcd_plan &p, const tuning &tu) noexcept {
    const bool small = std::max(na, nn) <= gcd_small_max || std::min(na, nn) <= 2;
    return quote_jacobi(na, nn, small ? gcd_method::small : gcd_method::hgcd, gcd_leaf, gcd_finish, lim, p, tu,
                        gcd_dot_min, gcd_reduce_min);
}

status jacobi_query_forced(size_t na, size_t nn, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                           gcd_plan &p, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote_jacobi(na, nn, m, leaf, finish, lim, p, tu, dot_min, reduce_min);
}

int jacobi_execute(const gcd_plan &p, const exec &e, const limb *a, const limb *n, const tuning &tu) noexcept {
    size_t na = p.na, nn = p.nb;
    SBN4_REQUIRE(a[na - 1] && n[nn - 1] && (n[0] & 1), "jacobi_execute: top limbs nonzero, n odd");
    frame_scope scope(e.stack);
    if (gcd_method(p.method) == gcd_method::small) {
        limb *work = e.stack.take<limb>(core::gcd::small_work(na, nn));
        return core::gcd::jacobi(a, na, n, nn, work);
    }
    // The pair (A over B): the numerator reduced mod n, or, for a shorter numerator, its odd part a' over... n mod a'.
    unsigned sign = 0;
    const limb *num = a, *den = n;
    size_t numn = na, denn = nn;
    if (na < nn) {
        size_t z = 0;
        while (!a[z]) ++z;
        const unsigned bits = unsigned(__builtin_ctzll(a[z]));
        limb *s = e.stack.take<limb>(na + 1);
        size_t sn = na - z;
        for (size_t j = 0; j < sn; ++j)
            s[j] = bits ? (a[z + j] >> bits) | (z + j + 1 < na ? a[z + j + 1] << (64 - bits) : 0) : a[z + j];
        sn = norm(s, sn);
        // (2/n)^(64 z + bits), then reciprocity (a'/n) = (n/a') unless both are 3 mod 4.
        if ((64 * z + bits) & 1) sign ^= unsigned(((n[0] & 7) == 3) || ((n[0] & 7) == 5));
        if (sn == 1 && s[0] == 1) return 1 - 2 * int(sign);
        sign ^= unsigned((s[0] & 3) == 3 && (n[0] & 3) == 3);
        num = n, numn = nn, den = s, denn = sn;
    }
    const size_t PN = std::min(p.na, p.nb);
    limb *A = e.stack.take<limb>(PN + 2), *B = e.stack.take<limb>(PN + 2);
    std::memcpy(B, den, denn * sizeof(limb));
    if (numn > denn) {
        first_remainder(e, A, num, numn, den, denn, tu);
    } else {
        std::memcpy(A, num, numn * sizeof(limb));
        std::memset(A + numn, 0, (denn - numn) * sizeof(limb));
    }
    const size_t N = denn;
    if (!norm(A, N)) return N == 1 && B[0] == 1 ? 1 - 2 * int(sign) : 0;
    core::gcd::jacobi_state state = core::gcd::jacobi_state::initial(A[0], B[0], sign);
    const mul_rule rule = rule_of(p, tu);
    const engine eng(e, rule, p.leaf, PN, true, p.dot_min, p.reduce_min);
    size_t m = N;
    while (m > p.finish) {
        if (std::min(norm(A, m), norm(B, m)) <= 2) break;
        const size_t pl = m / 2;
        const unsigned k = eng.outer_depth(m, pl);
        size_t nn2;
        {
            frame_scope body(e.stack);
            matrix M = new_matrix(e.stack, matrix_limbs(eng.lv[k + 1].n));
            nn2 = eng.reduce(A, B, m, pl, M, k, jacobi_observer{&state});
            if (nn2) m = nn2;
        }
        if (!nn2) {
            jacobi_hook hook{state};
            const size_t r = eng.subdiv(A, B, m, 0, hook);
            if (!r) return hook.symbol;
            m = r;
        }
    }
    const size_t an = norm(A, m), bn = norm(B, m);
    limb *work = e.stack.take<limb>(core::gcd::small_work(an, bn));
    return core::gcd::jacobi_small(A, an, B, bn, work, state);
}

status jacobi_one(const exec &e, int &symbol, const limb *a, size_t na, bool a_negative, const limb *n, size_t nn,
                  const tuning &tu) noexcept {
    na = norm(a, na), nn = norm(n, nn);
    SBN4_REQUIRE(nn && (n[0] & 1), "jacobi: n odd");
    int j;
    if (!na) {
        j = nn == 1 && n[0] == 1;
    } else if (std::max(na, nn) <= gcd_small_max || std::min(na, nn) <= 2) {
        limb work[2 * ((((64 * (gcd_small_max + 1) + 51) / 52) + 7) & ~size_t(7))];
        j = core::gcd::jacobi(a, na, n, nn, work);
    } else {
        gcd_plan p;
        const uint64_t room = e.stack.room(1);
        const status st = jacobi_query(na, nn, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
        if (!st.ok()) return st;
        j = jacobi_execute(p, e, a, n, tu);
    }
    symbol = a_negative && (n[0] & 2) ? -j : j;
    return ok_status();
}

}  // namespace sbn4::plan
