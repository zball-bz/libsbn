/* SPDX-License-Identifier: LGPL-3.0-or-later
 * One NTT48 prime-count instance (np4.cpp .. np10.cpp set CR_NP and SBN4_P48_NS). The v4 driver
 * over the v3 kernels: query (geometry, sizes), prepare (tables) and execute (one worker).
 * Its structure follows v3 src/backend/ntt_p48/instance.hpp (query_impl, initialize_workspace,
 * owned_table_bytes, worker_bytes) and product_recipes.hpp (product_action) and flat_execute.hpp,
 * restricted to linear MUL and SQR without cached spectra, rings or windows. */
#include "plan/ntt48.hpp"
#include "plan/ntt48/engine.hpp"
#include "plan/ntt48/flat.hpp"
#include <algorithm>
#include <cstring>
#include <new>
#include <numeric>

namespace sbn4::ntt48::SBN4_P48_NS {

using plan::ntt48_plan;
using plan::ntt48_limit_crt;
using plan::ntt48_limit_root_order;

namespace {

constexpr unsigned PN = NP;
constexpr size_t huge_alignment = size_t(2) << 20;
// Phase stamps of a team product for offline probes (a probe build defines SBN4_NTT48_TEAM_TRACE): per rank
// 0 start, 1 rows done, 2 rows barrier passed, 3 tile cycles outside the barriers, 4 tile done, 5 fused done;
// rank 63 the caller: 0 entry, 1 region start, 2 region end, 3 carries joined.
#ifdef SBN4_NTT48_TEAM_TRACE
}  // namespace
extern "C" uint64_t sbn4_ntt48_trace[64][8];
extern "C" int sbn4_ntt48_knob[16];   // probe overrides when nonzero: 0 tile grain, 1 fused items per rank, 2 start
                                     // skew us + 1, 3 the rows' log length of team plans, 4 T, 5 ranks
                                     // in the rows and tile phases, 6 rows' plane stores to a dummy, 7 the fused
                                     // output into a cache-resident window, 8 cached plane stores (rows,
                                     // tile), 9 cached output stores, 10 cached rows' stores, 11 NT rows'
                                     // stores, 13 the intra-prime Flat split's R
namespace {
#define NTT48_STAMP(w, k) (sbn4_ntt48_trace[w][k] = __rdtsc())
#define NTT48_STAMP_ADD(w, k, v) (sbn4_ntt48_trace[w][k] += (v))
#else
#define NTT48_STAMP(w, k) ((void)0)
#define NTT48_STAMP_ADD(w, k, v) ((void)0)
#endif

// A team plan's journal holds up to this many fused items per rank.
constexpr size_t fuse_items_per_rank_max = 4;
// Row strip for tiled transpose + forward rows: CR_STRIP_ROWS (16 = 2 UR) rows own whole UR groups and whole 64B plane
// lines.
constexpr unsigned stream_row_grain = CR_STRIP_ROWS;
static_assert(stream_row_grain % unsigned(UR) == 0 && (stream_row_grain * unsigned(TB) * unsigned(SLOT)) % 64 == 0);

size_t up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// Byte layout accumulator (v3 Sizer), with overflow detection.
struct sizer {
    size_t at = 0;
    bool ok = true;
    void take(size_t bytes, size_t alignment = 64) {
        if (!ok) return;
        const size_t pos = up(at, alignment);
        if (pos < at || pos + bytes < pos) { ok = false; return; }
        at = pos + bytes;
    }
    void words(size_t n, size_t width = 8) {
        if (n && width > SIZE_MAX / n) { ok = false; return; }
        take(n * width);
    }
    void line_assembler(size_t n) { take(64 * n + 64); words(n); take(n + 64); }
};

XposeCtx transpose_shape(const Plan &g, size_t limbs) {
    XposeCtx x{};
    x.an = limbs; x.T = size_t(g.T); x.C = g.C;
    x.natv = ((limbs * 64 + size_t(g.T) - 1) / size_t(g.T) + 7) / 8;
    x.xs = g.T > 88 ? size_t(g.T) : (size_t(g.T) + 15) & ~size_t(7);
    x.xtc = 32; x.tr = g.C < 64 ? g.C : 64;
    x.ncv = (x.natv + g.C - 1) / g.C;
    if (x.ncv > g.M2) x.ncv = g.M2;
    x.xrs = padded_row_stride(x.ncv * x.xs, 2);
    return x;
}

// v3 worker_bytes for LEAF 8 linear products (no MAC2).
size_t worker_bytes(const Plan &g, bool fused, const XposeCtx &x, unsigned codec_mode, bool streamed) {
    size_t largest = 0;
    auto finish = [&](const sizer &s) { SBN4_INVARIANT(s.ok, "ntt48 scratch sizer"); largest = std::max(largest, s.at); };
    {
        sizer s;
        if (streamed) s.take(stream_row_grain * x.xrs + 4096);
        const size_t run = up((streamed ? stream_row_grain : x.tr) * x.T + 16, 64), output = up(x.xtc * x.xs, 64);
        s.take(run * x.xtc);
        s.take(output + 64);
        finish(s);
    }
    {
        sizer s;
        if (streamed) s.take(stream_row_grain * x.xrs + 4096);
        const size_t gb = ((32 + 8 * size_t(g.T) + 63) >> 6) + 2 + (g.T > 192 ? 16 : 8);
        const size_t pcs = ((size_t(g.T) + 47) / 48) * 8;
        s.words(g.M2 * (codec_mode == 3 && pcs > gb ? pcs : gb) + 16);
        s.words(g.M2, 64);
        for (unsigned q = 0; q < PN; ++q) s.line_assembler(g.nblk);
        finish(s);
    }
    {
        sizer s;
        if (fused) s.line_assembler(g.nrows);
        s.words(2 * (g.C + 8), 64); s.words(2 * (g.C + 8), 64);
        s.take(g.nrows * TB * SLOT + 128);
        s.words(4 * g.C);
        finish(s);
    }
    {
        sizer s;
        s.words(2 * (g.C + 8), 64); s.words(4 * g.C); s.words(4 * g.C);
        finish(s);
    }
    if (fused) {
        sizer s;
        for (unsigned q = 0; q < PN; ++q) s.words(g.M2 + 16, 64);
        for (int k = 0; k < g.WD; ++k) s.words(g.lbv + 8);
        s.words(g.lbv + 8); s.words(g.lbv + 8); s.take(g.lbv + 64); s.line_assembler(g.lbv);
        finish(s);
    } else {
        sizer row;
        row.words(g.M2 * IROW_W, 64); row.line_assembler(g.nblk);
        finish(row);
        sizer emit;
        emit.words(PN * (OCH / 8 + 3), 64);
        finish(emit);
    }
    return up(largest, 64);
}

size_t flat_transform_bytes(const Plan &g, bool square) {
    const bool packa = flat_packa_active(g) && !square;
    const unsigned buffers = packa ? 1 : square ? 1 : 2;
    // Decoded once, A's packed spectrum waits in a worker span (the plane still holds b's residues).
    return buffers * (g.M2 + 16) * 64 + (packa && flat_decode_once(g) ? up(g.lbw * SLOT, 64) + 64 : 0);
}

// The tables of one plan: everything prepare builds, in one 64-byte aligned block.
struct Tables {
    Primes *primes;
    FlatConstants *flat;
    Garner garner;
    EmitTabs emit;
    uint64_t scale_a[PN];
    uint64_t k[2][PN], kr[2][PN];
    bool scaled;
};

size_t table_bytes(const Plan &g, bool flat) {
    sizer t;
    t.take(sizeof(Tables), 64);
    t.take(sizeof(Primes));
    const size_t entries = plan_tower_entries(g), levels = flat ? 0 : size_t(g.lgC) + 1;
    if (!published_tower(size_t(clog2(entries))))
        for (unsigned q = 0; q < PN; ++q) { t.take(tower_bytes(size_t(clog2(entries)))); t.take(tower_zero_slots * 8); }
    if (!flat && !published_factors(g.M2, levels - 1))
        for (unsigned q = 0; q < PN; ++q)
            for (int d = 0; d < 2; ++d) t.take(levels * g.M2 * 8 + 64);
    if (flat) t.take(sizeof(FlatConstants));
    return t.ok ? up(t.at, 64) : 0;
}

// The full geometry from the plan's pins (the same pure rules as the query).
bool geometry(const ntt48_plan &p, Plan &g) {
    const size_t bn = p.square ? p.an : p.bn;
    if (p.flat && p.ring) return plan_flat(g, ARM_CYC, p.an, bn, p.trunk_bits, 0, 0, (size_t(1) << p.row_log) * p.trunk_bits / 8);
    if (p.flat) return plan_flat(g, ARM_LIN, p.an, bn, p.trunk_bits);
    const int outer = p.column_log + p.row_log;
    if (!plan_make(g, ARM_LIN, p.an, bn, p.trunk_bits, 8, outer, p.row_log, 8, 0, 0, 0, 1, 0)) return false;
    return g.lgC == p.column_log && g.M2 == (size_t(1) << p.row_log);
}

struct layout {
    size_t plane_pitch, pool, transpose, tail, journal, spill, per_worker, prime_batch;
    size_t pool_at, transpose_at, tail_at, journal_at, spill_at, worker_at, total, alignment;
    size_t split = 0, split_at = 0;
};

layout work_layout(const ntt48_plan &p, const Plan &g) {
    layout l{};
    l.prime_batch = p.width > 1 ? 2 : 1;   // spare product planes: a team's tile runs two primes behind (team_rank)
    const XposeCtx xa = transpose_shape(g, g.an), xb = transpose_shape(g, g.yn);
    const XposeCtx &xl = xa.xrs >= xb.xrs ? xa : xb;
    l.transpose = (p.flat || p.borrow_output || p.streamed) ? 0 : g.C * std::max(xa.xrs, xb.xrs) + 4096;
    const size_t row_bytes = g.C * padded_row_stride(g.lbw * SLOT, 1) + 4096;
    size_t need = p.fused && row_bytes > g.plane_bytes ? row_bytes : g.plane_bytes;
    // Flat decoded once: each plane first holds both operands' residues, a's at slot 0, b's at slot bslot (4k).
    if (p.flat && flat_decode_once(g))
        need = std::max(need, (p.square ? g.natv_a : ((g.natv_a + 3) & ~size_t(3)) + g.natv_y) * 48 + 128);
    l.alignment = p.flat ? 64 : need >= huge_alignment ? huge_alignment : 4096;
    l.plane_pitch = up(need + 128, 64);
    if (!p.flat && !(l.plane_pitch & 64)) l.plane_pitch += 64;
    const size_t slots = p.flat ? PN : PN * (p.square ? 1 : 2) + (p.fused ? l.prime_batch : 0);
    l.pool = l.plane_pitch * slots;
    if (p.flat) l.per_worker = up(std::max(flat_transform_bytes(g, p.square), size_t(PN) * (OCH / 8 + 3) * 64), 64);
    else l.per_worker = worker_bytes(g, p.fused, xl, p.codec_mode, p.streamed);
    // A team plan: one span per rank (page-aligned, so no two ranks share a page) and one journal row per item.
    const size_t width = p.width > 1 ? p.width : 1;
    if (width > 1) l.per_worker = up(l.per_worker, 4096);
#ifdef SBN4_NTT48_TEAM_TRACE
    // Probe: the intra-prime Flat split's shared arrays (A and B, two prime parities).
    l.split = p.flat && width > 1 ? 4 * (g.M2 + 16) * 64 : 0;
#endif
    l.tail = ((g.nl - g.outcap) + 16) * 8;
    l.journal = p.fused ? width * (width > 1 ? fuse_items_per_rank_max : 1) * g.lbv + 64 : 0;
    l.spill = p.fused ? 0 : ((g.ntp + OCH - 1) / OCH) * 64;
    sizer w;
    w.take(l.pool, l.alignment); l.pool_at = w.at - l.pool;
    w.take(l.transpose); l.transpose_at = w.at - l.transpose;
    w.take(l.tail); l.tail_at = w.at - l.tail;
    w.take(l.journal); l.journal_at = w.at - l.journal;
    w.take(l.spill); l.spill_at = w.at - l.spill;
    w.take(l.per_worker * width, width > 1 ? 4096 : 64); l.worker_at = w.at - l.per_worker * width;
    if (l.split) { w.take(l.split, 4096); l.split_at = w.at - l.split; }
    l.total = w.ok ? up(w.at, 64) : 0;
    return l;
}

// One worker: STATIC runs the whole range once, DYNAMIC runs it chunk by chunk (as v3's team
// loop does at width one), each call inside a scope of the worker frame.
template <class F> void run(uint64_t lo, uint64_t hi, uint64_t grain, bool dynamic, F fn, void *ctx, frame &f) {
    if (lo >= hi) return;
    if (!dynamic) {
        frame_scope s(f);
        fn(ctx, lo, hi, 0, &f);
        return;
    }
    for (uint64_t a = lo; a < hi; a += grain) {
        frame_scope s(f);
        fn(ctx, a, std::min(hi, a + grain), 0, &f);
    }
}

struct StreamRows {
    Ctx context;
    XposeCtx shape;
};
void stream_rows(void *ptr, uint64_t lo, uint64_t hi, int w, frame *ws) {
    auto call = *static_cast<StreamRows *>(ptr);
    auto &c = call.context;
    auto &x = call.shape;
    x.tr = stream_row_grain;
    x.cached_store = true;
    x.xp = static_cast<uint8_t *>(ws->take(stream_row_grain * x.xrs + 4096));
    c.xp = x.xp; c.xrs = x.xrs; c.xs = x.xs; c.a = x.a; c.an = x.an; c.natv = x.natv;
    SBN4_INVARIANT(lo % stream_row_grain == 0 && hi % stream_row_grain == 0, "streamed E1 whole-line row unit");
#ifdef SBN4_NTT48_TEAM_TRACE
    // Probe knob 6: the rows' plane stores go to one cache-resident dummy (wrong products; the cost of the writes).
    Plan dummy_plan;
    if (sbn4_ntt48_knob[6]) {
        dummy_plan = *c.pl;
        dummy_plan.bstride = 0;
        c.pl = &dummy_plan;
        c.nts = 0;
        // one per rank, outside the span (quoted exactly) and outside TLS (the workers' static TLS is on their stacks)
        alignas(64) static uint8_t dummy_rows[64][(size_t(1) << 13) * TB * SLOT + 128];
        uint8_t *dummy = dummy_rows[w & 63];
        for (unsigned q = 0; q < PN; ++q) c.fp[q] = dummy;
    }
#endif
    for (size_t row = lo; row < hi; row += stream_row_grain) {
        frame_scope mark(*ws);
        x.row0 = row;
        c.xp_row0 = row;
        {
            frame_scope transpose(*ws);
            xpose_fn(&x, row / stream_row_grain, row / stream_row_grain + 1, w, ws);
        }
        rows_fn<8, 0>(&c, row, row + stream_row_grain, w, ws);
    }
}

// ---- a Bailey product on a team (p.width > 1) ---------------------------------------------
// One region, three phases split by work items, a barrier after each (2026-10-24; the decomposition of v3's Bailey MT
// and of y-cruncher's: an item holds all primes of a strip of rows or one prime's columns; no split by primes alone):
//  rows   the 16-row strips of a, then of b (stream_rows: transpose and forward rows of every prime), one at a time;
//  tile   the chunks of tile_grain blocks of every prime in order, claimed as they come: prime q's products go to
//         prime q-2's consumed y plane (two spare planes for primes 0 and 1), so a chunk of prime q waits only until
//         every chunk of prime q-2 is done (with one spare, a barrier per prime idled 10-25 % of the tile);
//  fused  one row range per rank (irowemit, v3's items); the caller joins the journaled carries after the region.
// Team plans are streamed and fused (every automatic Bailey geometry has C >= 256 and M2 <= 8192 up to 2^27 limbs).
struct alignas(64) TeamCounter { std::atomic<uint64_t> v{0}; };


struct TeamRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    StreamRows rows[2];
    unsigned operands;
    size_t strips;
    Ctx *c;
    void (*tile)(void *, uint64_t, uint64_t, int, scratch *);
    size_t nbi;
    uint64_t tile_grain;
    FuseCtx *f;
    unsigned core_ranks;      // the ranks that claim row strips and tile chunks (the fused pass takes every rank)
    TeamCounter next[3];      // claims: row strips, tile chunks, fused items
    TeamCounter done[PN];     // tile chunks finished, per prime
};

inline uint64_t claim(TeamCounter &n, uint64_t grain) { return n.v.fetch_add(grain, std::memory_order_relaxed); }

void team_rank(void *ptr, unsigned w, unsigned) {
    TeamRun &s = *static_cast<TeamRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    NTT48_STAMP(w, 0);
    const uint64_t strips = w < s.core_ranks ? s.strips * s.operands : 0;
    for (uint64_t i = strips ? claim(s.next[0], 1) : 0; i < strips; i = claim(s.next[0], 1)) {
        frame_scope m(f);
        const size_t row = (i % s.strips) * stream_row_grain;
        stream_rows(&s.rows[i / s.strips], row, row + stream_row_grain, int(w), &f);
    }
    NTT48_STAMP(w, 1);
    team_barrier(s.view, w);
    NTT48_STAMP(w, 2);
#ifdef SBN4_NTT48_TEAM_TRACE
    sbn4_ntt48_trace[w][3] = 0;
#endif
    const uint64_t chunks = (s.nbi + s.tile_grain - 1) / s.tile_grain, all = w < s.core_ranks ? PN * chunks : 0;
    for (uint64_t i = all ? claim(s.next[1], 1) : 0; i < all; i = claim(s.next[1], 1)) {
        const unsigned q = unsigned(i / chunks);
        if (q >= 2)   // the backoff of team::wait_at_least (a rank sharing its CPU still lets the others run)
            for (unsigned k = 0; s.done[q - 2].v.load(std::memory_order_acquire) < chunks; ++k) {
                if (k >= 4096) _mm_pause();
                if (k >= (1u << 20)) team::yield();
            }
#ifdef SBN4_NTT48_TEAM_TRACE
        const uint64_t t0 = __rdtsc();
#endif
        const uint64_t lo = q * s.nbi + (i % chunks) * s.tile_grain, hi = std::min<uint64_t>(lo + s.tile_grain, (q + 1) * s.nbi);
        {
            frame_scope m(f);
            s.tile(s.c, lo, hi, int(w), &f);   // ends with sfence: its stores are visible before the count
        }
        s.done[q].v.fetch_add(1, std::memory_order_release);
        NTT48_STAMP_ADD(w, 3, __rdtsc() - t0);
    }
    team_barrier(s.view, w);
    NTT48_STAMP(w, 4);
    const uint64_t items = uint64_t(s.f->W);
    for (uint64_t i = claim(s.next[2], 1); i < items; i = claim(s.next[2], 1)) {
        frame_scope m(f);
        irowemit_fn<8>(s.f, i, i + 1, int(w), &f);
    }
    NTT48_STAMP(w, 5);
}

// ---- a Flat product on a team (p.width > 1) ----------------------------------------------
// Whole primes per rank, claimed as they come (each rank's transform stays in its own L2: the split costs no exchange;
// measured 2026-10-24 against Bailey on as many ranks: 0.60-0.86 up to ~150K limbs on 8 ranks, ~300K on 4, ~700K on 2,
// where each rank's two buffers still fit its share of the L3), a barrier, then the emit chunks; the caller joins the
// spills. More ranks than primes idle in the first phase (the team rule picks the width).
struct FlatTeamRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    FlatCtx *c;
    void (*product)(void *, uint64_t, uint64_t, int, scratch *);
    EmitCtx *e;
    uint64_t tasks;
    TeamCounter next[2];
};
void flat_team_rank(void *ptr, unsigned w, unsigned) {
    FlatTeamRun &s = *static_cast<FlatTeamRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    NTT48_STAMP(w, 0);
    for (uint64_t q = claim(s.next[0], 1); q < PN; q = claim(s.next[0], 1)) {
        frame_scope m(f);
        s.product(s.c, q, q + 1, int(w), &f);
    }
    NTT48_STAMP(w, 1);
    team_barrier(s.view, w);
    NTT48_STAMP(w, 2);
    NTT48_STAMP(w, 4);
    for (uint64_t i = claim(s.next[1], 1); i < s.tasks; i = claim(s.next[1], 1)) {
        frame_scope m(f);
        emit_fn<8>(s.e, int(i), int(w), &f);
    }
    NTT48_STAMP(w, 5);
}

#ifdef SBN4_NTT48_TEAM_TRACE
// ---- probe (knob 13 = R): Flat split inside each prime across the team (owner 2026-10-24 "Both") ----------------
// Per prime the four-step of Flat's own transform: node (M2, 0) = R columns of the top log2 R levels (tft_r / itft_r
// on a gathered column of R vectors: node j's children 2j and 2j+1, twiddle e[j], so the column problem is the top of
// the global tree) and R sub-blocks, nodes (e, t), e = M2 / R. Truncation at whole sub-blocks: tneed = ceil(lbw / e)
// (the inverse's zero tail then holds column-wise). Per prime: column pass (A and B decoded per vector, barrier),
// sub-blocks claimed (forward A, B, leaf products, inverse), barrier, inverse column pass into the plane; arrays
// double-buffered by prime parity. Then the emit chunks.
struct FlatSplitRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    unsigned width;
    const Plan *g;
    const Primes *primes;
    const FlatConstants *fc;
    const uint64_t *k0, *kr0;
    bool scaled, square;
    const core::limb *a, *b;
    size_t an, bn, nva, nvb;
    V *X[2][2];
    uint8_t *plane[PN];
    size_t R, e, tneed;
    EmitCtx *em;
    uint64_t tasks;
    TeamCounter next[PN + 1];
};
inline V split_decode(const Dec &d, const uint64_t *src, size_t limbs, int T, size_t v, unsigned q) {
    const size_t reads = T > 192 ? 32 : T > 128 ? 24 : 16, offset = (v * size_t(T)) / 8;
    alignas(64) uint64_t padded[40];
    const uint64_t *in;
    if (offset + reads <= limbs) in = src + offset;
    else {
        memset(padded, 0, sizeof padded);
        if (offset < limbs) memcpy(padded, src + offset, (limbs - offset) * 8);
        in = padded;
    }
    return dec1q(d, in, int(q), int((v * size_t(T) % 8) / 4));
}
void flat_split_rank(void *ptr, unsigned w, unsigned W) {
    FlatSplitRun &s = *static_cast<FlatSplitRun *>(ptr);
    const Plan &g = *s.g;
    frame f(s.spans + size_t(w) * s.span, s.span);
    V *col = f.template take<V>(64);
    const size_t c0 = s.e * w / W, c1 = s.e * (w + 1) / W;
    const Pk52 pack = pk52_mk();
    const V zero = _mm512_setzero_si512();
    for (unsigned q = 0; q < PN; ++q) {
        const Prime &P = s.primes->P[q];
        const PrimeV &pv = s.primes->V[q];
        V *XA = s.X[q & 1][0], *XB = s.square ? XA : s.X[q & 1][1];
        // column pass: decode the column's R vectors, the top levels, the needed sub-blocks' entries out
        for (size_t i = c0; i < c1; ++i)
            for (unsigned op = 0; op < (s.square ? 1u : 2u); ++op) {
                const core::limb *src = op ? s.b : s.a;
                const size_t limbs = op ? s.bn : s.an, nv = op ? s.nvb : s.nva;
                const Dec &d = op ? s.fc->b : s.fc->a;
                for (size_t t = 0; t < s.R; ++t) {
                    const size_t v = i + t * s.e;
                    col[t] = v < nv ? split_decode(d, src, limbs, g.T, v, q) : zero;
                }
                tft<0, 1>(col, s.R, 0, s.tneed, P, pv);
                V *X = op ? XB : XA;
                for (size_t t = 0; t < s.tneed; ++t) X[t * s.e + i] = col[t];
            }
        team_barrier(s.view, w);
        // sub-blocks: forward, leaf products, inverse
        const V kc = s.scaled ? vset(s.k0[q]) : V{}, kr = s.scaled ? vset(s.kr0[q]) : V{};
        for (uint64_t t = claim(s.next[q], 1); t < s.tneed; t = claim(s.next[q], 1)) {
            V *xa = XA + t * s.e, *xb = XB + t * s.e;
            full<false, false, 1>((uint64_t *)xa, s.e, t, P, pv, nullptr);
            if (!s.square) full<false, false, 1>((uint64_t *)xb, s.e, t, P, pv, nullptr);
            for (size_t v = 0; v < s.e; v += 8) {
                const size_t gv = t * s.e + v;
                const V roots = tower8<false>(P, gv);
                if (s.square) { if (s.scaled) sq8x8<true>(xa + v, roots, pv, kc, kr); else sq8x8<false>(xa + v, roots, pv, kc, kr); }
                else if (s.scaled) conv8x8<true>(xb + v, xa + v, roots, pv, kc, kr);
                else conv8x8<false>(xb + v, xa + v, roots, pv, kc, kr);
            }
            if (g.full) full<true, true, 1>((uint64_t *)xb, s.e, t, P, pv, nullptr);
            else cfinv<0, 1, 1>(xb, s.e, t, P, pv.p, pv.p2, pv.pn);
        }
        team_barrier(s.view, w);
        // inverse column pass into the plane
        for (size_t i = c0; i < c1; ++i) {
            for (size_t t = 0; t < s.tneed; ++t) col[t] = XB[t * s.e + i];
            if (g.full) full<true, true, 1>((uint64_t *)col, s.R, 0, P, pv, nullptr);
            else itft<0, 1, 1, true>(col, s.R, 0, s.tneed, P, pv);
            for (size_t t = 0; t < s.tneed; ++t) {
                const size_t v = t * s.e + i;
                if (v < g.lbw) st52(s.plane[q] + v * SLOT, v < g.lbv ? col[t] : zero, pack, pv);
            }
        }
    }
    team_barrier(s.view, w);
    for (uint64_t i = claim(s.next[PN], 1); i < s.tasks; i = claim(s.next[PN], 1)) {
        frame_scope m(f);
        emit_fn<8>(s.em, int(i), int(w), &f);
    }
}
#endif

}  // namespace

// ---- query --------------------------------------------------------------------------------
// Fills the geometry pins and the quote of `p` for this prime count; false if the size is
// beyond a mathematical limit of this instance (*limit says which).
// forced: -1 the rule's default (Flat while each operand is at most 2^19 limbs), 0 Bailey,
// 1 Flat (offline candidate measurement, contract 05); 64 + l: the Flat ring of 2^l slots (fold-back,
// ntt48_query_fold): P mod (2^(64c) - 1), c = 2^l T / 8 limbs, an, bn <= c, full length.
bool query(size_t an, size_t bn, bool square, ntt48_plan &p, uint32_t *limit, int forced, unsigned width) {
    std::memset(&p, 0, sizeof p);
    if (square) bn = an;
    p.an = an; p.bn = bn; p.np = uint8_t(PN); p.square = square;
    p.flat = forced < 0 ? std::max(an, bn) <= (size_t(1) << 19) : forced == 1 || forced >= 64;
    int T = plan_T_auto(an, bn);
#ifdef SBN4_NTT48_TEAM_TRACE
    if (!p.flat && width > 1 && sbn4_ntt48_knob[4]) T = sbn4_ntt48_knob[4];
#endif
    if (!plan_T_ok(T, (an * 64 + size_t(T) - 1) / size_t(T), (bn * 64 + size_t(T) - 1) / size_t(T))) { *limit = ntt48_limit_crt; return false; }
    Plan g{};
    if (forced >= 64) {
        const size_t rn = (size_t(1) << (forced - 64)) * size_t(T) / 8;
        if (an > rn || bn > rn || !plan_flat(g, ARM_CYC, an, bn, T, 0, 0, rn)) { *limit = ntt48_limit_root_order; return false; }
        p.ring = 1;
    }
    if (p.flat && !p.ring) {
        if (!plan_flat(g, ARM_LIN, an, bn, T)) {
            if (forced == 1) { *limit = ntt48_limit_root_order; return false; }
            p.flat = 0;
        }
    }
    // Team plans: the balanced split of the smallest transform, log C = floor(log M / 2) (the W1 rule's rows of 2^9
    // slots, measured on one thread, put 8-12 % of the slots live at 131072 limbs; on a team the balanced shape was the
    // fastest forced geometry at every probed size, 65536 .. 8388608 limbs: W8 0.53-0.92, W16 0.95 of the W1 rule's).
    int row_log = 0;   // 0: the geometry rule's rows
    if (!p.flat && width > 1) {
        const size_t need = (an * 64 + size_t(T) - 1) / size_t(T) + (bn * 64 + size_t(T) - 1) / size_t(T) - 1;
        int log_m = 0;
        while ((size_t(8) << log_m) < need) ++log_m;
        row_log = log_m - log_m / 2;
    }
#ifdef SBN4_NTT48_TEAM_TRACE
    if (!p.flat && width > 1 && sbn4_ntt48_knob[3]) row_log = sbn4_ntt48_knob[3];
#endif
    if (!p.flat && !plan_make(g, ARM_LIN, an, bn, T, 8, 0, row_log, 8, 0, 0, 0, 0, 0)) { *limit = ntt48_limit_root_order; return false; }
    p.trunk_bits = uint16_t(g.T);
    p.column_log = uint8_t(g.lgC);
    p.row_log = uint8_t(clog2(g.M2));
    const unsigned root_order = unsigned(g.lgC) + unsigned(clog2(g.M2)) + 1;
    if (root_order > ROOT_LOG) { *limit = ntt48_limit_root_order; return false; }
    p.codec_mode = p.flat ? 1 : (g.T > 88 && g.M2 <= 2048 ? 3 : 1);
    p.crt_mode = PN == 4 ? 1 : 2;
    p.fused = !p.flat && g.M2 <= 8192 && g.C >= fuse_row_grain(g.T);
    if (!p.flat) {
        // Tile xpose_fn + rows_fn in L2-sized strips of stream_row_grain (16) rows whenever C is a multiple: the
        // transposed operand no longer makes a DRAM round trip (A/B 2026-10-23, bench/runs/2026-10-23_ntt48audit:
        // forced Bailey 3M-8.4M mul 0.960, sqr 0.969; strips of 8 and 32 rows the same). Patch by Antigravity.
        if (g.C % stream_row_grain == 0) p.streamed = 1;
        else {
            const XposeCtx xa = transpose_shape(g, g.an), xb = transpose_shape(g, g.yn);
            const size_t transpose = g.C * std::max(xa.xrs, xb.xrs) + 4096;
            if (transpose <= g.outcap * 8) p.borrow_output = 1;
        }
    }
    // A team runs streamed fused Bailey plans (row strips, fused row ranges) and linear Flat plans (whole primes per
    // rank, then the emit chunks: the small-size candidate, owner 2026-10-24 "Both"); rings run on the caller.
    p.width = width > 1 && (p.flat ? !p.ring : p.streamed && p.fused) ? uint8_t(std::min(width, plan::ntt48_max_width)) : 1;
    const layout l = work_layout(p, g);
    p.work_bytes = l.total;
    p.work_alignment = l.alignment;
    p.table_bytes = table_bytes(g, p.flat);
    // Measured by ntt48_gate on a guarded stack: Flat 105,632 B (fixed local buffers), 138,864 B with the
    // vdH truncated inverse (fill above 5/8, recursive); Bailey about 22 KB; declared with margin, inside the
    // 512 KiB chain budget.
    p.stack_bytes = p.flat ? 160 * 1024 : 64 * 1024;
    if (!p.work_bytes || !p.table_bytes) { *limit = ntt48_limit_root_order; return false; }
    return true;
}

// The analytic score of the rule (contract 05): transform volume, primes times live slots.
double volume(const ntt48_plan &p) {
    Plan g{};
    if (!geometry(p, g)) return 1e300;
    return double(PN) * 8.0 * double(g.C) * double(g.lbv);
}

// ---- prepare ------------------------------------------------------------------------------
const void *prepare(const ntt48_plan &p, frame &storage) {
    Plan g{};
    SBN4_INVARIANT(geometry(p, g), "ntt48 plan geometry replay");
    auto *t = ::new (storage.take(sizeof(Tables), 64)) Tables{};
    t->primes = ::new (storage.take(sizeof(Primes))) Primes{};
    t->primes->init(storage, size_t(clog2(plan_tower_entries(g))));
    if (!p.flat) t->primes->factors_for(storage, g.M2, size_t(g.lgC));
    for (unsigned k = 0; k < PN; ++k)
        t->scale_a[k] = fold_scale_on(g) ? mulm(plane_scale(g, PR[k]), p.crt_mode == 2 ? cofactor_inverse(int(k)) : 1, PR[k]) : 1;
    // Per-term tile scales (v3 query_impl): 1 for products; for squares the normalization.
    for (unsigned term = 0; term < 2; ++term)
        for (unsigned k = 0; k < PN; ++k) {
            const uint64_t alpha = t->scale_a[k];
            const uint64_t divisor = p.square ? mulm(alpha, alpha, PR[k]) : alpha;
            uint64_t v;
            if (divisor == t->scale_a[k]) v = 1;
            else if (p.square) {
                const auto &s = fixed_setup.prime[k];
                const uint64_t normalization = g.C * g.rowscale * (g.Lg > 1 ? 8 : 1);
                v = fold_scale_on(g) ? mulm(mulm(normalization, s.r52_inverse, PR[k]), p.crt_mode == 2 ? s.cofactor : 1, PR[k]) : 1;
            } else v = mulm(t->scale_a[k], invm(divisor, PR[k]), PR[k]);
            t->k[term][k] = v;
            t->kr[term][k] = uint64_t((u128(v) << 52) / PR[k]);
            t->scaled |= v != 1;
        }
    if (p.flat) {
        t->flat = ::new (storage.take(sizeof(FlatConstants))) FlatConstants{};
        dec_init(t->flat->a, nullptr, g, *t->primes, t->scale_a);
        dec_init(t->flat->b, nullptr, g, *t->primes);
    }
    t->garner.init(*t->primes, g, p.crt_mode);
    EmitCtx ec{};
    ec.G = &t->garner;
    emit_tabs_init(t->emit, ec, *t->primes, g);
    return t;
}

// ---- execute ------------------------------------------------------------------------------
void execute(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a, const core::limb *b, void *work,
             team_view team) {
    NTT48_STAMP(63, 0);
    Plan g{};
    SBN4_INVARIANT(geometry(p, g), "ntt48 plan geometry replay");
    const auto &t = *static_cast<const Tables *>(tables);
    const layout l = work_layout(p, g);
    auto *base = static_cast<uint8_t *>(work);
    uint8_t *pool = base + l.pool_at;
    auto *tail = reinterpret_cast<uint64_t *>(base + l.tail_at);
    uint8_t *journal = l.journal ? base + l.journal_at : nullptr;
    auto *spill = l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + l.spill_at) : nullptr;
    frame worker(base + l.worker_at, l.per_worker);
    std::memset(tail, 0, l.tail);
    if (journal) std::memset(journal, 0, l.journal);
    uint8_t *a_planes[PN], *b_planes[PN], *spares[PN]{};
    const size_t bn = p.square ? p.an : p.bn;
    const core::limb *y = p.square ? a : b;

    if (p.flat) {
        for (unsigned k = 0; k < PN; ++k) b_planes[k] = pool + k * l.plane_pitch;
        FlatCtx c{};
        c.pl = &g; c.primes = t.primes; c.constants = t.flat;
        c.a[0] = a; c.an[0] = p.an; c.b[0] = y; c.bn[0] = bn;
        for (unsigned term = 0; term < 2; ++term) { c.k[term] = t.k[term]; c.rec[term] = t.kr[term]; }
        for (unsigned k = 0; k < PN; ++k) c.output[k] = b_planes[k];
        if (flat_decode_once(g)) {
            c.decoded = true;
            c.bslot = (g.natv_a + 3) & ~size_t(3);
            const bool stream = size_t(PN) * (c.bslot + (p.square ? 0 : g.natv_y)) * 48 >= flat_stream_plane_bytes;
            flat_decode_all(b_planes, 0, a, p.an, t.flat->a, g, stream);
            if (!p.square) flat_decode_all(b_planes, c.bslot, y, bn, t.flat->b, g, stream);
        }
        auto fn = p.square ? (t.scaled ? flat_product_fn<1, true> : flat_product_fn<1, false>)
                           : (t.scaled ? flat_product_fn<0, true> : flat_product_fn<0, false>);
        if (const unsigned fw = std::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1); fw > 1) {
            EmitCtx e{};
            e.pl = &g; e.PS = t.primes; e.G = &t.garner; e.rp = r; e.tail = tail; e.spill = spill;
            e.nch = int((g.ntp + OCH - 1) / OCH); e.EK = &t.emit.EK; e.RG = &t.emit.RG; e.reversed = 0; e.vlim = g.Zw;
            for (unsigned k = 0; k < PN; ++k) e.plane[k] = b_planes[k];
            EmitMap map;
            e.map = &map;
#ifdef SBN4_NTT48_TEAM_TRACE
            if (const unsigned R = unsigned(sbn4_ntt48_knob[13]); R >= 2 && l.split && g.M2 >= 16 * size_t(R)) {
                FlatSplitRun z{};
                z.view = team_part(team, 0, fw);
                z.spans = base + l.worker_at;
                z.span = l.per_worker;
                z.width = fw;
                z.g = &g; z.primes = t.primes; z.fc = t.flat; z.k0 = t.k[0]; z.kr0 = t.kr[0]; z.scaled = t.scaled;
                z.square = p.square; z.a = a; z.b = y; z.an = p.an; z.bn = bn;
                z.nva = flat_input_vectors(p.an, g.T); z.nvb = flat_input_vectors(bn, g.T);
                auto *xs = reinterpret_cast<V *>(base + l.split_at);
                for (unsigned k = 0; k < 4; ++k) z.X[k >> 1][k & 1] = xs + k * (g.M2 + 16);
                for (unsigned k = 0; k < PN; ++k) z.plane[k] = b_planes[k];
                z.R = R; z.e = g.M2 / R; z.tneed = (g.lbw + z.e - 1) / z.e;
                z.em = &e;
                z.tasks = uint64_t(emit_tasks(map, g, e.nch, 0));
                NTT48_STAMP(63, 1);
                team_run(z.view, flat_split_rank, &z);
                NTT48_STAMP(63, 2);
                emit_join(e);
                return;
            }
#endif
            FlatTeamRun s{};
            s.view = team_part(team, 0, fw);
            s.spans = base + l.worker_at;
            s.span = l.per_worker;
            s.c = &c;
            s.product = fn;
            s.e = &e;
            s.tasks = uint64_t(emit_tasks(map, g, e.nch, 0));
            NTT48_STAMP(63, 1);
            team_run(s.view, flat_team_rank, &s);
            NTT48_STAMP(63, 2);
            emit_join(e);
            NTT48_STAMP(63, 3);
            return;
        }
        run(0, PN, 1, false, fn, &c, worker);
        EmitCtx e{};
        e.pl = &g; e.PS = t.primes; e.G = &t.garner; e.rp = r; e.tail = tail; e.spill = spill;
        e.nch = int((g.ntp + OCH - 1) / OCH); e.EK = &t.emit.EK; e.RG = &t.emit.RG; e.reversed = 0; e.vlim = g.Zw;
        for (unsigned k = 0; k < PN; ++k) e.plane[k] = b_planes[k];
        EmitMap map;
        e.map = &map;
        const int tasks = emit_tasks(map, g, e.nch, 0);
        auto emit = [](void *ctx, uint64_t lo, uint64_t hi, int w, frame *f) {
            for (uint64_t i = lo; i < hi; ++i) { frame_scope m(*f); emit_fn<8>(ctx, int(i), w, f); }
        };
        run(0, uint64_t(tasks), 1, false, emit, &e, worker);
        emit_join(e);
        if (g.ring_rn) fold_cyc(r, g.ring_rn, tail, g.nl - g.outcap);   // the ring's carry out of 2^(64c), wrapped
        return;
    }

    for (unsigned k = 0; k < PN; ++k) {
        a_planes[k] = pool + k * l.plane_pitch;
        b_planes[k] = p.square ? a_planes[k] : pool + (PN + k) * l.plane_pitch;
    }
    const unsigned slot0 = PN * (p.square ? 1 : 2);
    if (p.fused)
        for (unsigned k = 0; k < l.prime_batch; ++k) spares[k] = pool + (slot0 + k) * l.plane_pitch;
    CcxGate gates[4]{};
    Ctx c{};
    c.fused_start_skew_us = p.an <= (size_t(1) << 22) && bn <= (size_t(1) << 22) ? 0 : 40;
    c.codec_mode = p.codec_mode; c.pl = &g; c.PS = t.primes; c.gates = gates; c.smalltw = 1;
    c.hbs = g.bstride; c.obs = g.bstride_o; c.rpf = 4; c.ipf = 2; c.tpf = 2;
    c.nts = g.plane_bytes >= (size_t(1) << 20); c.prm = p.fused; c.rms = padded_row_stride(g.lbw * SLOT, 1);
    for (unsigned term = 0; term < 2; ++term) { c.leaf_k[term] = t.k[term]; c.leaf_rec[term] = t.kr[term]; }

    // On a team: the plan's width, or fewer ranks when the view is narrower (the layout serves any count up to it).
    const unsigned width = std::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    if (width > 1) {
        TeamRun s{};
        s.view = team_part(team, 0, width);
        s.spans = base + l.worker_at;
        s.span = l.per_worker;
        c.dsc = t.scale_a; c.reversed = 0; c.Zv = g.Zv;
        for (unsigned k = 0; k < PN; ++k) c.fp[k] = a_planes[k];
        s.rows[0] = StreamRows{c, transpose_shape(g, p.an)};
        s.rows[0].shape.a = a;
        s.operands = 1;
        if (!p.square) {
            c.dsc = nullptr;
            for (unsigned k = 0; k < PN; ++k) c.fp[k] = b_planes[k];
            s.rows[1] = StreamRows{c, transpose_shape(g, bn)};
            s.rows[1].shape.a = y;
            s.operands = 2;
        }
        // The rows' plane stores on a team (probe, bench/runs/2026-10-24_ntt48mt §6): across two CCDs (more than 8
        // ranks) always NT (cached lines in the writer's L3 cost the other CCD's tile: 1.1-1.3x; NT at 32768-131072
        // limbs 0.80-0.87); one full CCD (8 ranks) through the cache up to 2 MiB planes (the tile then reads them
        // from L3: 240387-440872 limbs 0.85-0.96, NT below 1 MiB 1.16-1.23x); 2 and 4 ranks as one thread (from
        // 1 MiB; cached above it 1.07-1.18x).
        {
            const size_t threshold = width > 8 ? 0 : width > 4 ? size_t(2) << 20 : size_t(1) << 20;
            s.rows[0].context.nts = s.rows[1].context.nts = g.plane_bytes >= threshold;
        }
        s.strips = g.C / stream_row_grain;
        for (unsigned k = 0; k < PN; ++k) { c.hp[k] = a_planes[k]; c.fp[k] = b_planes[k]; c.op[k] = nullptr; }
        // The fused pass's product planes: primes 0 and 1 into the spares, prime q into prime q-2's consumed y plane.
        for (unsigned k = 0; k < PN; ++k) c.op[k] = k >= 2 ? b_planes[k - 2] : spares[k];
        s.c = &c;
        s.tile = p.square ? (t.scaled ? block_fn4<8, 0, 0, 1, true> : block_fn4<8, 0, 0, 1, false>)
                          : (t.scaled ? block_fn4<8, 0, 0, 0, true> : block_fn4<8, 0, 0, 0, false>);
        s.nbi = (g.nblk + 7) & ~size_t(7);   // block_fn4's item space per prime with row-major product planes
        s.tile_grain = 8;
        s.core_ranks = width;
        unsigned per_rank = 1;
#ifdef SBN4_NTT48_TEAM_TRACE
        if (sbn4_ntt48_knob[0]) s.tile_grain = unsigned(sbn4_ntt48_knob[0]);
        if (sbn4_ntt48_knob[1]) per_rank = std::min<unsigned>(unsigned(sbn4_ntt48_knob[1]), fuse_items_per_rank_max);
        if (sbn4_ntt48_knob[2]) c.fused_start_skew_us = unsigned(sbn4_ntt48_knob[2] - 1);
        if (sbn4_ntt48_knob[5]) s.core_ranks = std::min<unsigned>(width, unsigned(sbn4_ntt48_knob[5]));
        if (sbn4_ntt48_knob[8]) c.nts = s.rows[0].context.nts = s.rows[1].context.nts = c.tile_nts = 0;   // cached plane stores
        if (sbn4_ntt48_knob[10]) s.rows[0].context.nts = s.rows[1].context.nts = 0;   // the rows' stores only
        if (sbn4_ntt48_knob[11]) s.rows[0].context.nts = s.rows[1].context.nts = 1;   // the rows' stores NT at any size
#endif
        FuseCtx f{};
        f.c = &c; f.EK = &t.emit.EK; f.rp = r; f.tail = tail; f.nts = g.outcap * 8 >= (size_t(1) << 20);
        // Items of whole row grains: at most C / grain of them (wider teams leave ranks idle in this pass).
        f.W = int(std::min<size_t>(width * per_rank, g.C / fuse_row_grain(g.T))); f.prefix = 0; f.jrn = journal;
#ifdef SBN4_NTT48_TEAM_TRACE
        if (sbn4_ntt48_knob[9]) f.nts = 0;   // cached output stores
#endif
        s.f = &f;
        NTT48_STAMP(63, 1);
        team_run(s.view, team_rank, &s);
        NTT48_STAMP(63, 2);
        fuse_join(f, g);
        NTT48_STAMP(63, 3);
        return;
    }

    // Forward rows of each operand (v3 product_rows / forward_rows at one worker).
    uint8_t *transpose = p.borrow_output ? reinterpret_cast<uint8_t *>(r) : base + l.transpose_at;
    auto rows = [&](const core::limb *src, size_t limbs, uint8_t *const *dest, const uint64_t *scale) {
        for (unsigned k = 0; k < PN; ++k) c.fp[k] = dest[k];
        c.dsc = scale; c.reversed = 0; c.Zv = g.Zv;
        XposeCtx x = transpose_shape(g, limbs);
        x.a = src;
        if (p.streamed) {
            StreamRows call{c, x};
            run(0, x.C, stream_row_grain, false, stream_rows, &call, worker);
        } else {
            x.xp = transpose;
            run(0, x.C / x.tr, 1, false, xpose_fn, &x, worker);
            c.a = src; c.an = x.an; c.natv = x.natv; c.xp = x.xp; c.xrs = x.xrs; c.xs = x.xs; c.xp_row0 = 0;
            run(0, x.C, UR, false, rows_fn<8, 0>, &c, worker);
        }
        c.xp = nullptr;
    };
    rows(a, p.an, a_planes, t.scale_a);
    if (!p.square) rows(y, bn, b_planes, nullptr);
    for (unsigned k = 0; k < PN; ++k) { c.hp[k] = a_planes[k]; c.fp[k] = b_planes[k]; c.op[k] = nullptr; }
    auto tile = p.square ? (t.scaled ? block_fn4<8, 0, 0, 1, true> : block_fn4<8, 0, 0, 1, false>)
                         : (t.scaled ? block_fn4<8, 0, 0, 0, true> : block_fn4<8, 0, 0, 0, false>);
    if (p.fused) {
        uint8_t *spare[PN]{};
        for (unsigned k = 0; k < l.prime_batch; ++k) spare[k] = spares[k];
        const size_t nbi = (g.nblk + 7) & ~size_t(7);
        for (unsigned first = 0; first < PN; first += unsigned(l.prime_batch)) {
            const unsigned count = first + l.prime_batch <= PN ? unsigned(l.prime_batch) : PN - first;
            for (unsigned k = 0; k < count; ++k) c.op[first + k] = spare[k];
            run(first * nbi, (first + count) * nbi, 8, true, tile, &c, worker);
            for (unsigned k = 0; k < count; ++k) spare[k] = b_planes[first + k];
        }
        FuseCtx f{};
        f.c = &c; f.EK = &t.emit.EK; f.rp = r; f.tail = tail; f.nts = g.outcap * 8 >= (size_t(1) << 20);
        f.W = 1; f.prefix = 0; f.jrn = journal;
        run(0, 1, 1, false, irowemit_fn<8>, &f, worker);
        fuse_join(f, g);
    } else {
        run(0, PN * g.nblk, 8, true, tile, &c, worker);
        run(0, PN * (g.nrows / IROW_G), 1, false, irow_fn<ARM_LIN>, &c, worker);
        EmitCtx ec{};
        ec.pl = &g; ec.PS = t.primes; ec.G = &t.garner; ec.rp = r; ec.tail = tail; ec.spill = spill;
        ec.nch = int((g.ntp + OCH - 1) / OCH); ec.EK = &t.emit.EK; ec.RG = &t.emit.RG; ec.reversed = 0; ec.vlim = g.Zw;
        for (unsigned k = 0; k < PN; ++k) ec.plane[k] = c.fp[k];
        EmitMap map;
        ec.map = &map;
        const int tasks = emit_tasks(map, g, ec.nch, 0);
        auto emit = [](void *ctx, uint64_t lo, uint64_t hi, int w, frame *f) {
            for (uint64_t i = lo; i < hi; ++i) { frame_scope m(*f); emit_fn<8>(ctx, int(i), w, f); }
        };
        run(0, uint64_t(tasks), 1, true, emit, &ec, worker);
        emit_join(ec);
    }
}

}  // namespace sbn4::ntt48::SBN4_P48_NS
