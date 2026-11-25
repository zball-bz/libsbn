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

// Part of plan/gcd.cpp's translation unit (the GCD on the products: GNU MP's mpn_hgcd family through libsbn v3;
// plan/gcd.hpp, docs/design/gcd.md section 4), included there at its place inside the file's anonymous namespace, after
// the small limb helpers. What the HGCD recursion is built on: the reduction matrices, the depths' levels, the linear
// passes around the large dots and the dots on a team, the leaves' matrix on a second rank, the dot plans' memo. After
// it: plan/gcd_engine.inc.

// ---- product slots: plan/slot.hpp ----

// ---- reduction matrices ----

// Entry limbs of an n-limb HGCD's matrix: at most ceil(n / 2) - 1 (GMP's hgcd_matrix_init), two more for the growth of
// a Lehmer head and a product's carry, one for the leaf's composition guard.
constexpr size_t matrix_limbs(size_t n) noexcept { return (n + 1) / 2 + 3; }

// Four entries of a common length n (each zero above n, up to cap): original = M reduced.
struct matrix {
    limb *u[2][2];
    size_t n, cap;
};

matrix new_matrix(const exec &e, size_t cap) noexcept {
    matrix M;
    limb *p = e.stack.take<limb>(4 * cap);
    exec_zero(e, p, 4 * cap);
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
// ---- the linear passes around the large dots, on the team (owner 2026-11-01; plan/linear.hpp since 2026-11-02) ----
// The copies, complements and sums of the NTT48 dots and of the applications: from exec_copy_min limbs on the first
// exec_copy_width ranks of e's team (exec_copy's rule: they are memory-bound), each rank a contiguous part of whole
// cache lines; a sum's carries between the parts then on the caller, each stopping at its part's first limb that does
// not overflow. On the caller alone they took 104 of the NTT48 dots' 718 ms in a 4M-limb GCD on 8 ranks, as on one.
limb add_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept { return exec_add_on(e, r, rn, b, bn); }
limb sub_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept { return exec_sub_on(e, r, rn, b, bn); }
void complement_on(const exec &e, limb *d, const limb *s, size_t n) noexcept { exec_complement_on(e, d, s, n); }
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
    for (size_t off = c; off < n; off += c) ring_add(e, a, a + off, sbn4::algo::min(c, n - off), c);
    return sbn4::algo::min(n, c);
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
constexpr unsigned gcd_ntt_ranks = 16;
// Cross-CCD crossover (Zen 5 16C dual-CCD): mac_mat scales across both CCDs from ~200K limbs; ring forward_mac2
// needs >= 900K limbs before 16-rank compute outweighs cross-CCD copy traffic (and avoids +32 MiB work at 1M).
constexpr size_t gcd_ntt_dual_ccd_mac = 200000;
constexpr size_t gcd_ntt_dual_ccd_ring = 900000;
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
    bool fused_tail = false;   // small cols==1 dots: skip second barrier & run fused spectrum_dot on ranks 0..nr-1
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
    if (j.fused_tail && j.cols == 1) {
        frame f(j.scratch + size_t(rank) * j.scratch_bytes, j.scratch_bytes);
        const exec own{f};
        for (unsigned i = rank; i < j.nr; i += width)
            spectrum_dot(*j.p, j.tables, own, j.r[i], j.rn, j.a[i][0], j.b[0][0], j.a[i][1], j.b[1][0], j.terms, true,
                         j.ring);
        return;
    }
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
    struct alignas(64) slot {
        word_matrix H;
        std::atomic<uint64_t> seq{0};
    };
    alignas(64) uint64_t produced{0};            // caller-owned cursor (no atomic RFO on push)
    alignas(64) std::atomic<uint64_t> tail{0};   // composed (the second rank)
    alignas(64) std::atomic<uint32_t> stop{0};
    slot slots[cap];
    matrix *M = nullptr;
    void push(const word_matrix &H) noexcept {
        const uint64_t h = produced;
        while (h - tail.load(std::memory_order_acquire) >= cap) machine::pause();
        slot &s = slots[h % cap];
        s.H = H;
        s.seq.store(h + 1, std::memory_order_release);
        produced = h + 1;
    }
    void drain() const noexcept {
        while (tail.load(std::memory_order_acquire) != produced) machine::pause();
    }
};

// The dots' plans by shape (contract 05 "一次规划": the recursion meets the same shapes at every visit of a level; each
// distinct plan is queried once a call): a small table, the oldest entry replaced past its size.
template <class P> struct plan_memo {
    static constexpr unsigned size = 64;
    struct entry {
        size_t a, b, c;
        uint8_t kind;
        bool ok;
        P p;
    };
    entry e[size];
    unsigned n = 0, next = 0;
    template <class Q> bool get(uint8_t kind, size_t a, size_t b, size_t c, P &out, Q &&query) noexcept {
        for (unsigned i = 0; i < n; ++i)
            if (e[i].kind == kind && e[i].a == a && e[i].b == b && e[i].c == c) {
                if (e[i].ok) out = e[i].p;
                return e[i].ok;
            }
        entry &x = e[n < size ? n++ : next++ % size];
        x.a = a, x.b = b, x.c = c, x.kind = kind;
        x.ok = query(x.p);
        if (x.ok) out = x.p;
        return x.ok;
    }
};

// ---- batched B=12, K=13 stripe-parallel leaf (owner 2026-11-25) ----
// When threads >= 4 and a leaf >= gcd_leaf_stripe_min limbs, rank 0 computes up to B = 12 Lehmer heads on the top
// >= 32 limbs, rank 1 composes M via leaf_ring, and ranks 2 .. 1 + P reduce disjoint cache-line-aligned low stripes
// independently using rows_reduce_stripe and a K = 13-limb signed two's-complement carry accumulator.
constexpr size_t gcd_leaf_stripe_min = 128;
constexpr unsigned gcd_leaf_stripe_stripes = 2;

inline void update_signed_carry(limb ea[13], limb eb[13], const word_matrix &H, int64_t ca, int64_t cb) noexcept {
    using I = __int128;
    const I s00 = I(H.u[0][0]), s01 = I(H.u[0][1]), s10 = I(H.u[1][0]), s11 = I(H.u[1][1]);
    I va = I(ca), vb = I(cb);
    for (unsigned j = 0; j < 13; ++j) {
        const I x = j < 12 ? I(ea[j]) : I(int64_t(ea[12]));
        const I y = j < 12 ? I(eb[j]) : I(int64_t(eb[12]));
        const I na = x * s11 - y * s01 + va;
        const I nb = y * s00 - x * s10 + vb;
        ea[j] = limb(na);
        eb[j] = limb(nb);
        va = na >> 64;
        vb = nb >> 64;
    }
}

inline int64_t stitch_signed_carry(limb *dst, size_t off, size_t n_cur, const limb e[13]) noexcept {
    if (off >= n_cur) return 0;
    if (int64_t(e[12]) >= 0) {
        unsigned el = 13;
        while (el && !e[el - 1]) --el;
        if (!el) return 0;
        const size_t cnt = sbn4::algo::min<size_t>(el, n_cur - off);
        limb cy = core::add_n(dst + off, dst + off, e, cnt);
        if (cy && off + cnt < n_cur) cy = core::add_1(dst + off + cnt, n_cur - off - cnt, cy);
        return int64_t(cy);
    }
    limb mag[13];
    limb c = 1;
    for (unsigned j = 0; j < 13; ++j) {
        const limb v = ~e[j] + c;
        c = v < c;
        mag[j] = v;
    }
    unsigned el = 13;
    while (el && !mag[el - 1]) --el;
    if (!el) return 0;
    const size_t cnt = sbn4::algo::min<size_t>(el, n_cur - off);
    limb bw = core::sub_n(dst + off, dst + off, mag, cnt);
    if (bw && off + cnt < n_cur) bw = core::sub_1(dst + off + cnt, n_cur - off - cnt, bw);
    return -int64_t(bw);
}

struct leaf_stripe_batch {
    static constexpr unsigned batch_cap = 12, max_stripes = 4;
    struct alignas(64) worker_slot {
        alignas(64) limb ea[13]{};
        limb eb[13]{};
        alignas(64) std::atomic<uint64_t> done_gen{0};
    };
    alignas(64) std::atomic<uint64_t> batch_gen{0};
    alignas(64) std::atomic<uint32_t> step_count{0};
    alignas(64) std::atomic<uint32_t> batch_done{0};
    alignas(64) std::atomic<uint32_t> stop{0};
    limb *batch_a = nullptr;
    limb *batch_b = nullptr;
    unsigned stripes = 0;
    size_t stripe_lo[max_stripes]{};
    size_t stripe_hi[max_stripes]{};
    word_matrix H[batch_cap]{};
    worker_slot worker[max_stripes];
};
