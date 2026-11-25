/* SPDX-License-Identifier: LGPL-3.0-or-later
 * One NTT48 prime-count instance (np4.cpp .. np10.cpp set CR_NP and SBN4_P48_NS). The v4 driver
 * over the v3 kernels: query (geometry, sizes), prepare (tables) and execute (one worker).
 * Its structure follows v3 src/backend/ntt_p48/instance.hpp (query_impl, initialize_workspace,
 * owned_table_bytes, worker_bytes) and product_recipes.hpp (product_action) and flat_execute.hpp,
 * restricted to linear MUL and SQR without cached spectra, rings or windows. */
#include "core/ntt48/plan.hpp"
#include "common/frame.hpp"
#include "core/word.hpp"
#include "team/team.hpp"
#include "core/ntt48/avx512/engine.hpp"
#include "core/ntt48/avx512/flat.hpp"
#include "common/algo.hpp"
#include <cstring>
#include <new>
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
extern "C" int sbn4_ntt48_knob[24];   // probe overrides when nonzero: 0 tile grain, 1 fused items per rank, 2 start
                                     // skew us + 1, 3 the rows' log length of team plans, 4 T, 5 ranks
                                     // in the rows and tile phases, 6 rows' plane stores to a dummy, 7 the fused
                                     // output into a cache-resident window, 8 cached plane stores (rows,
                                     // tile), 9 cached output stores, 10 cached rows' stores, 11 NT rows'
                                     // stores, 12 a Flat team's emit imbalance limit (percent), 13 its
                                     // smallest emit chunk (trunks), 14 a team plan's towers on the caller,
                                     // 15 phases skipped (Flat: the emit; Bailey 1: fused, 2: tile and fused),
                                     // 16 the emit's CRT compose skipped (emit.hpp; timing only)
namespace {
#define NTT48_STAMP(w, k) (sbn4_ntt48_trace[w][k] = __rdtsc())
#define NTT48_STAMP_ADD(w, k, v) (sbn4_ntt48_trace[w][k] += (v))
#else
#define NTT48_STAMP(w, k) ((void)0)
#define NTT48_STAMP_ADD(w, k, v) ((void)0)
#endif

// The emit chunk (trunks) of a plan: OCH, but a Flat plan on a team takes the largest of OCH, OCH / 2 .. 1024 whose
// chunks leave the busiest rank at most 10 % over the mean (else the most even one). A/B 2026-10-24
// (bench/runs/2026-10-24_w8band, 8 ranks): 18 chunks of 4096 at 101070 limbs left the last rank 37 % over the mean;
// halving everywhere cost 1-3 % where 4096 was already even (each chunk re-gathers 3 seed vectors per prime).
inline size_t emit_och(const Plan &g, const ntt48_plan &p) {
    if ((!p.flat && !p.middle) || p.width < 2) return OCH;
    size_t limit = 110, smallest = 1024;
#ifdef SBN4_NTT48_TEAM_TRACE
    if (sbn4_ntt48_knob[12]) limit = size_t(sbn4_ntt48_knob[12]);
    if (sbn4_ntt48_knob[13]) smallest = size_t(sbn4_ntt48_knob[13]);
#endif
    const size_t w = p.width;
    size_t best = OCH, best_load = ~size_t(0);
    for (size_t och = OCH; och >= smallest && och >= 8; och /= 2) {
        const size_t nch = (g.ntp + och - 1) / och, load = (nch + w - 1) / w * w * 1000 / nch;   // busiest / mean
        if (load * 100 <= limit * 1000) return och;
        if (load < best_load) { best = och; best_load = load; }
    }
    return best;
}

// A team plan's journal holds up to this many fused items per rank.
constexpr size_t fuse_items_per_rank_max = 4;
// Row strip for tiled transpose + forward rows: CR_STRIP_ROWS (16 = 2 UR) rows own whole UR groups and whole 64B plane
// lines. Inside each claimed strip, transpose+decode runs in stream_inner_rows (4) sub-strips so x.xp stays L2-resident
// (4x smaller per worker, shrinking both L2 spill and worker frame quotes).
constexpr unsigned stream_row_grain = CR_STRIP_ROWS;
constexpr unsigned stream_inner_rows = 4;
static_assert(stream_row_grain % unsigned(UR) == 0 && (stream_row_grain * unsigned(TB) * unsigned(SLOT)) % 64 == 0);
static_assert(stream_row_grain % stream_inner_rows == 0 && unsigned(UR) % stream_inner_rows == 0 &&
              (stream_inner_rows * unsigned(TB) * unsigned(SLOT)) % 64 == 0);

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
size_t worker_bytes(const Plan &g, bool fused, const XposeCtx &x, unsigned codec_mode, bool streamed, bool mac = false) {
    size_t largest = 0;
    auto finish = [&](const sizer &s) { SBN4_INVARIANT(s.ok, "ntt48 scratch sizer"); largest = sbn4::algo::max(largest, s.at); };
    {
        sizer s;
        if (streamed) s.take(stream_inner_rows * x.xrs + 4096);
        if (!streamed || (x.T & 7) != 0 || x.xs != x.T) {
            const size_t run = up((streamed ? stream_inner_rows : x.tr) * x.T + 16, 64);
            s.take(run * x.xtc);
            if (!streamed) s.take(up(x.xtc * x.xs, 64) + 64);
        }
        finish(s);
    }
    {
        sizer s;
        if (streamed) s.take(stream_inner_rows * x.xrs + 4096);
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
        if (mac) { s.words(2 * (g.C + 8), 64); s.words(2 * (g.C + 8), 64); }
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

// The middle product's Flat recipe on `width` ranks parks A's spectrum packed (one transform buffer per rank) where
// two buffers per rank come to 16 MB on 8 or more ranks, 32 MB on fewer (bh v4-1025i/j, bench/runs/2026-10-25_mulmid-y:
// packed on 8 ranks 0.78-0.94 from 16 MB, 1.03-1.05 at 0.5-4 MB; on 2 and 4 ranks 1.02-1.08 at 4-16 MB, two buffers
// 1.05-1.16 at 32 MB).
inline bool flat_middle_packed(const Plan &g, unsigned width) {
    return width >= 2 && 2 * size_t(width) * (g.M2 + 16) * 64 >= (size_t(width >= 8 ? 16 : 32) << 20);
}

// team: a Flat team plan, which always parks A's spectrum packed in its plane (one transform buffer per rank).
// middle: the middle product's recipe (flat_product_fn<2>): two buffers, one where flat_middle_packed on `width`.
size_t flat_transform_bytes(const Plan &g, bool square, bool team = false, bool middle = false, unsigned width = 1) {
    if (middle && !(team && flat_middle_packed(g, width))) return 2 * (g.M2 + 16) * 64;
    const bool packa = (team || flat_packa_active(g)) && !square;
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

// A two-term dot's CRT terms: twice the product's (each output coefficient a sum of both products' terms).
size_t mac_terms(size_t an, size_t bn, int T) {
    const size_t nat = (an * 64 + size_t(T) - 1) / size_t(T), nyt = (bn * 64 + size_t(T) - 1) / size_t(T);
    return 2 * sbn4::algo::min(nat, nyt);
}
// The widest trunk whose CRT range holds a two-term dot of an x bn; -1: none.
int mac_T(size_t an, size_t bn) {
    for (int T = plan_T_max(); T >= plan_T_min(); T -= plan_T_step())
        if (plan_T_ok(T, mac_terms(an, bn, T), mac_terms(an, bn, T))) return T;
    return -1;
}

// The full geometry from the plan's pins (the same pure rules as the query).
bool geometry(const ntt48_plan &p, Plan &g) {
    if (p.middle) {
        if (p.flat) return plan_flat(g, ARM_TMP, p.bn, p.lead + p.an + p.top, p.trunk_bits);
        if (!plan_make(g, ARM_TMP, p.bn, size_t(p.lead) + p.an + p.top, p.trunk_bits, 8, p.column_log + p.row_log, p.row_log, 8, 0, 0, 0, 1, 0))
            return false;
        return g.lgC == p.column_log && g.M2 == (size_t(1) << p.row_log);
    }
    const size_t bn = p.square ? p.an : p.bn;
    if (!p.flat && p.mac) {
        const size_t terms = mac_terms(p.an, bn, p.trunk_bits);
        if (p.ring) {
            if (!plan_make(g, ARM_CYC, p.an, bn, p.trunk_bits, 8, p.column_log + p.row_log, p.row_log, 8,
                           plan::ntt48_ring_limbs(p), 0, 0, 1, terms))
                return false;
        } else {
            if (!plan_make(g, ARM_LIN, p.an, bn, p.trunk_bits, 8, p.column_log + p.row_log, p.row_log, 8,
                           0, 0, 0, 1, terms))
                return false;
        }
        return g.lgC == p.column_log && g.M2 == (size_t(1) << p.row_log);
    }
    if (p.flat && p.ring)
        return plan_flat(g, ARM_CYC, p.an, bn, p.trunk_bits, p.mac ? mac_terms(p.an, bn, p.trunk_bits) : 0, 0,
                         (size_t(1) << p.row_log) * p.trunk_bits / 8);
    if (p.flat) return plan_flat(g, ARM_LIN, p.an, bn, p.trunk_bits, p.mac ? mac_terms(p.an, bn, p.trunk_bits) : 0);
    const int outer = p.column_log + p.row_log;
    if (!plan_make(g, ARM_LIN, p.an, bn, p.trunk_bits, 8, outer, p.row_log, 8, 0, 0, 0, 1, 0)) return false;
    return g.lgC == p.column_log && g.M2 == (size_t(1) << p.row_log);
}

struct layout {
    size_t plane_pitch, pool, transpose, tail, journal, spill, per_worker, prime_batch, window;
    size_t pool_at, transpose_at, tail_at, journal_at, spill_at, worker_at, window_at, total, alignment;
};

layout work_layout(const ntt48_plan &p, const Plan &g) {
    layout l{};
    l.prime_batch = p.width > 1 ? 2 : 1;   // spare product planes: a team's tile runs two primes behind (team_rank)
    const XposeCtx xa = transpose_shape(g, g.an), xb = transpose_shape(g, g.yn);
    const XposeCtx &xl = xa.xrs >= xb.xrs ? xa : xb;
    l.transpose = (p.flat || p.borrow_output || p.streamed) ? 0 : g.C * sbn4::algo::max(xa.xrs, xb.xrs) + 4096;
    const size_t row_bytes = g.C * padded_row_stride(g.lbw * SLOT, 1) + 4096;
    const bool row_major = p.fused;   // fused linear and middle passes read row-major product planes with rolling prefetch
    size_t need = row_major && row_bytes > g.plane_bytes ? row_bytes : g.plane_bytes;
    // Flat decoded once: each plane first holds both operands' residues, a's at slot 0, b's at slot bslot (4k).
    if (p.flat && flat_decode_once(g))
        need = sbn4::algo::max(need, (p.square ? g.natv_a : ((g.natv_a + 3) & ~size_t(3)) + g.natv_y) * 48 + 128);
    l.alignment = p.flat ? 64 : need >= huge_alignment ? huge_alignment : 4096;
    l.plane_pitch = up(need + 128, 64);
    if (!p.flat && !(l.plane_pitch & 64)) l.plane_pitch += 64;
    const size_t slots = p.flat ? PN
                       : p.mac ? 2 * PN + (row_major ? l.prime_batch : 0)
                       : p.lean ? PN + p.lean
                       : PN * (p.square ? 1 : 2) + (row_major ? l.prime_batch : 0);
    l.pool = l.plane_pitch * slots;
    // A two-term dot (flat_product_fn<3>): both b slots' transform buffers, the a slots stored.
    const size_t transform = p.mac ? 2 * (g.M2 + 16) * 64 : flat_transform_bytes(g, p.square, p.width > 1, p.middle, p.width);
    if (p.flat) l.per_worker = up(sbn4::algo::max(transform, size_t(PN) * (OCH / 8 + 3) * 64), 64);
    else l.per_worker = worker_bytes(g, p.fused, xl, p.codec_mode, p.streamed, p.mac);
    // A team plan: one span per rank (page-aligned, so no two ranks share a page) and one journal row per item.
    const size_t width = p.width > 1 ? p.width : 1;
    if (width > 1) l.per_worker = up(l.per_worker, 4096);
    l.tail = ((g.nl - g.outcap) + 16) * 8;
    l.journal = p.fused ? width * (width > 1 ? fuse_items_per_rank_max : 1) * g.lbv + 64 : 0;
    l.spill = p.fused ? 0 : ((g.ntp + emit_och(g, p) - 1) / emit_och(g, p)) * 64;
    // the middle product's emitted trunk window and its shifted copy, or the limbs below and above the window
    l.window = p.middle ? (g.nl + 24) * 8 : 0;
    sizer w;
    w.take(l.pool, l.alignment); l.pool_at = w.at - l.pool;
    w.take(l.transpose); l.transpose_at = w.at - l.transpose;
    w.take(l.tail); l.tail_at = w.at - l.tail;
    w.take(l.journal); l.journal_at = w.at - l.journal;
    w.take(l.spill); l.spill_at = w.at - l.spill;
    w.take(l.per_worker * width, width > 1 ? 4096 : 64); l.worker_at = w.at - l.per_worker * width;
    w.take(l.window); l.window_at = w.at - l.window;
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
        fn(ctx, a, sbn4::algo::min(hi, a + grain), 0, &f);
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
    x.tr = stream_inner_rows;
    x.cached_store = true;
    x.xp = static_cast<uint8_t *>(ws->take(stream_inner_rows * x.xrs + 4096));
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
    if ((x.T & 7) == 0 && x.xs == x.T) {
        c.xp_dst = x.xp;
        c.xp_tr = stream_inner_rows;
        c.xp_ncv = x.ncv;
        frame_scope mark(*ws);
        rows_fn<8, 0>(&c, lo, hi, w, ws);
        return;
    }
    for (size_t row = lo; row < hi; row += stream_inner_rows) {
        frame_scope mark(*ws);
        x.row0 = row;
        c.xp_row0 = row;
        {
            frame_scope transpose(*ws);
            xpose_fn(&x, row / stream_inner_rows, row / stream_inner_rows + 1, w, ws);
        }
        rows_fn<8, 0>(&c, row, row + stream_inner_rows, w, ws);
    }
}

// Streamed reversed transpose + inverse rows for the middle product's long side (only called when p.streamed, so
// worker_bytes covers stream_inner_rows * xrs + 4096).
void stream_rows_mid(void *ptr, uint64_t lo, uint64_t hi, int w, frame *ws) {
    Ctx c = *static_cast<Ctx *>(ptr);
    const Plan &g = *c.pl;
    if (c.codec_mode == 3 && g.T > 88 && (g.T & 7) == 0 && CR_ROWW == 1 &&
        lo % stream_inner_rows == 0 && hi % stream_inner_rows == 0) {
        const size_t xs = size_t(g.T);
        const size_t ncv = sbn4::algo::min((c.Zv + g.C - 1) / g.C, g.M2);
        const size_t xrs = padded_row_stride(ncv * xs, 2);
        uint8_t *xp = static_cast<uint8_t *>(ws->take(stream_inner_rows * xrs + 4096));
        c.xp = xp; c.xp_dst = xp; c.xrs = xrs; c.xs = xs; c.xp_tr = stream_inner_rows; c.xp_ncv = ncv;
        frame_scope mark(*ws);
        rows_fn<8, 1>(&c, lo, hi, w, ws);
        return;
    }
    rows_fn<8, 1>(&c, lo, hi, w, ws);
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
        const uint64_t lo = q * s.nbi + (i % chunks) * s.tile_grain, hi = sbn4::algo::min<uint64_t>(lo + s.tile_grain, (q + 1) * s.nbi);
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

// ---- the Bailey middle product on a team (p.width > 1) ------------------------------------
// Fused (default when M2 <= 8192): the short side's row strips and the long side's streamed reversed inverse rows, a
// barrier, the tile chunks writing row-major product planes with lag-2 spare recycling (as TeamRun), a barrier, then
// the fused transposed-forward + reversed-emit row ranges (irowemit_mid_fn); the caller joins the journaled carries.
// Unfused fallback: in-place tile chunks, barrier, irow_fn<ARM_TMP>, barrier, emit chunks; the caller joins the spills.
struct MiddleTeamRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    StreamRows rows;          // the short side's forward rows (strips of stream_row_grain rows)
    size_t strips;
    Ctx *c;                   // the long side's rows (c->reversed), then the tile and the transposed forward rows
    size_t mid_items;         // stream_rows_mid items of UR rows
    void (*tile)(void *, uint64_t, uint64_t, int, scratch *);
    size_t nbi;               // fused: padded block item space per prime for row-major product planes
    uint64_t tile_items;      // unfused: PN * nblk
    uint64_t irow_items;      // PN * nrows / IROW_G
    EmitCtx *e;
    uint64_t tasks;
    FuseCtx *f;               // fused: the transposed rows and the emit by row items (then no irow and emit phases)
    TeamCounter next[4];
    TeamCounter done[PN];     // fused: tile chunks finished, per prime (lag-2 spare plane recycling)
};
// Probe stamps (SBN4_NTT48_TEAM_TRACE): 0 start, 1 rows done, 2 rows barrier passed, 3 tile cycles, 4 tile barrier
// passed, 5 fused (or transposed rows) done, 6 their barrier passed, 7 emit done.
void middle_team_rank(void *ptr, unsigned w, unsigned) {
    MiddleTeamRun &s = *static_cast<MiddleTeamRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    NTT48_STAMP(w, 0);
    const uint64_t rows = s.strips + s.mid_items;
#ifdef SBN4_NTT48_TEAM_TRACE
    sbn4_ntt48_trace[w][6] = sbn4_ntt48_trace[w][7] = 0;   // fused plans: cycles of the short side's strips, the long side's rows
#endif
    for (uint64_t i = claim(s.next[0], 1); i < rows; i = claim(s.next[0], 1)) {
#ifdef SBN4_NTT48_TEAM_TRACE
        const uint64_t t0 = __rdtsc();
#endif
        frame_scope m(f);
        if (i < s.strips) stream_rows(&s.rows, i * stream_row_grain, (i + 1) * stream_row_grain, int(w), &f);
        else {
            const uint64_t k = (i - s.strips) * UR;
            stream_rows_mid(s.c, k, sbn4::algo::min<uint64_t>(k + UR, s.c->pl->C / CR_ROWW), int(w), &f);
        }
        NTT48_STAMP_ADD(w, i < s.strips ? 6 : 7, __rdtsc() - t0);
    }
    NTT48_STAMP(w, 1);
    team_barrier(s.view, w);
    NTT48_STAMP(w, 2);
#ifdef SBN4_NTT48_TEAM_TRACE
    sbn4_ntt48_trace[w][3] = 0;
#endif
    if (s.f) {
        const uint64_t chunks = (s.nbi + 7) / 8, all = PN * chunks;
        for (uint64_t i = claim(s.next[1], 1); i < all; i = claim(s.next[1], 1)) {
            const unsigned q = unsigned(i / chunks);
            if (q >= 2)
                for (unsigned k = 0; s.done[q - 2].v.load(std::memory_order_acquire) < chunks; ++k) {
                    if (k >= 4096) _mm_pause();
                    if (k >= (1u << 20)) team::yield();
                }
#ifdef SBN4_NTT48_TEAM_TRACE
            const uint64_t t0 = __rdtsc();
#endif
            const uint64_t lo = q * s.nbi + (i % chunks) * 8, hi = sbn4::algo::min<uint64_t>(lo + 8, (q + 1) * s.nbi);
            {
                frame_scope m(f);
                s.tile(s.c, lo, hi, int(w), &f);   // ends with sfence: its stores are visible before the count
            }
            s.done[q].v.fetch_add(1, std::memory_order_release);
            NTT48_STAMP_ADD(w, 3, __rdtsc() - t0);
        }
    } else {
        for (uint64_t i = claim(s.next[1], 8); i < s.tile_items; i = claim(s.next[1], 8)) {
#ifdef SBN4_NTT48_TEAM_TRACE
            const uint64_t t0 = __rdtsc();
#endif
            {
                frame_scope m(f);
                s.tile(s.c, i, sbn4::algo::min<uint64_t>(i + 8, s.tile_items), int(w), &f);
            }
            NTT48_STAMP_ADD(w, 3, __rdtsc() - t0);
        }
    }
    team_barrier(s.view, w);
    NTT48_STAMP(w, 4);
    if (s.f) {
        const uint64_t items = uint64_t(s.f->W);
        for (uint64_t i = claim(s.next[2], 1); i < items; i = claim(s.next[2], 1)) {
            frame_scope m(f);
            irowemit_mid_fn<8>(s.f, i, i + 1, int(w), &f);
        }
        NTT48_STAMP(w, 5);
        return;
    }
    for (uint64_t i = claim(s.next[2], 1); i < s.irow_items; i = claim(s.next[2], 1)) {
        frame_scope m(f);
        irow_fn<ARM_TMP>(s.c, i, i + 1, int(w), &f);
    }
    NTT48_STAMP(w, 5);
    team_barrier(s.view, w);
    NTT48_STAMP(w, 6);
    for (uint64_t i = claim(s.next[3], 1); i < s.tasks; i = claim(s.next[3], 1)) {
        frame_scope m(f);
        emit_fn<8>(s.e, int(i), int(w), &f);
    }
    NTT48_STAMP(w, 7);
}

// ---- a Flat product on a team (p.width > 1) ----------------------------------------------
// Whole primes per rank, claimed as they come (each rank's transform stays in its own L2: the split costs no exchange;
// measured 2026-10-24 against Bailey on as many ranks: 0.60-0.86 up to ~150K limbs on 8 ranks, ~300K on 4, ~700K on 2,
// where each rank's two buffers still fit its share of the L3), a barrier, then the emit chunks; the caller joins the
// spills. More ranks than primes idle in the first phase (the team rule picks the width).
// Dual-rank-per-prime Flat team execution: when fw >= 2 * PN, adjacent rank pair (2*q, 2*q+1) cooperates on
// prime q (each pair shares one CCD's L3 and uses its two existing per-worker spans A and Y with zero extra workspace),
// then all fw ranks claim emit chunks after the barrier.
struct DualFlatTeamRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    FlatCtx *c;
    void (*dual_fn)(FlatCtx &, unsigned, unsigned, V *, V *, FlatPairSync &, uint32_t &);
    EmitCtx *e;
    uint64_t tasks;
    TeamCounter next_emit;
    FlatPairSync sync[PN];
};
void dual_flat_team_rank(void *ptr, unsigned w, unsigned) {
    DualFlatTeamRun &s = *static_cast<DualFlatTeamRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    NTT48_STAMP(w, 0);
    const unsigned q = w / 2, side = w & 1;
    if (q < PN) {
        frame_scope m(f);
        V *mine = f.template take<V>(s.c->pl->M2 + 16);
        SBN4_CHECKED_INVARIANT(mine == reinterpret_cast<V *>(s.spans + size_t(w) * s.span), "dual flat span base");
        (void)mine;
        uint32_t step = 0;
        flat_pair_sync(s.sync[q], side, step);
        V *A = reinterpret_cast<V *>(s.spans + size_t(2 * q) * s.span);
        V *Y = reinterpret_cast<V *>(s.spans + size_t(2 * q + 1) * s.span);
        s.dual_fn(*s.c, q, side, A, Y, s.sync[q], step);
        flat_pair_sync(s.sync[q], side, step);
    }
    NTT48_STAMP(w, 1);
    team_barrier(s.view, w);
    NTT48_STAMP(w, 2);
    NTT48_STAMP(w, 4);
    for (uint64_t i = claim(s.next_emit, 1); i < s.tasks; i = claim(s.next_emit, 1)) {
        frame_scope m(f);
        emit_fn<8>(s.e, int(i), int(w), &f);
    }
    NTT48_STAMP(w, 5);
}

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


}  // namespace

// ---- query --------------------------------------------------------------------------------
// Fills the geometry pins and the quote of `p` for this prime count; false if the size is
// beyond a mathematical limit of this instance (*limit says which).
// forced: -1 the rule's default (Flat while each operand is at most 2^19 limbs), 0 Bailey,
// 1 Flat (offline candidate measurement, contract 05); 64 + l: the Flat ring of 2^l slots (fold-back,
// ntt48_query_fold): P mod (2^(64c) - 1), c = 2^l T / 8 limbs, an, bn <= c, full length. 34: the linear Flat plan of a
// two-term dot (ntt48_query_mac), the widest trunk whose CRT range holds twice the terms; 96 + l: the same on the Flat
// ring of 2^l slots (ntt48_query_mac_ring).
bool query_middle(size_t an, size_t bn, ntt48_plan &p, uint32_t *limit, unsigned width, bool bailey);

bool query(size_t an, size_t bn, bool square, ntt48_plan &p, uint32_t *limit, int forced, unsigned width) {
    if (forced == 32 || forced == 33) return query_middle(an, bn, p, limit, width, forced == 33);
    std::memset(&p, 0, sizeof p);
    if (square) bn = an;
    p.an = an; p.bn = bn; p.np = uint8_t(PN); p.square = square;
    // 128 + g: the lean step's linear Bailey product in prime groups of g (1 .. PN - 1; not a square)
    const unsigned lean = (forced >= 128 && forced < 160) ? unsigned(forced - 128) : 0;
    SBN4_INVARIANT(!lean || (!square && lean < PN), "ntt48 lean: a product's prime groups");
    if (lean) forced = 0;
    const bool bailey_mac = (forced == 35 || forced >= 160) && !square;
    const bool mac = (forced == 34 || forced == 35 || (forced >= 96 && forced < 128) || forced >= 160) && !square;
    const int ring_log = forced >= 160 ? forced - 160
                       : (forced >= 96 && forced < 128) ? forced - 96
                       : (forced >= 64 && forced < 96) ? forced - 64 : -1;
    p.flat = bailey_mac ? 0
           : (forced < 0 ? sbn4::algo::max(an, bn) <= (size_t(1) << 19) : forced == 1 || mac || forced >= 64);
    p.mac = mac;
    int T = mac ? mac_T(an, bn) : plan_T_auto(an, bn);
    if (T < 0) { *limit = ntt48_limit_crt; return false; }
#ifdef SBN4_NTT48_TEAM_TRACE
    if (!p.flat && width > 1 && sbn4_ntt48_knob[4]) T = sbn4_ntt48_knob[4];
#endif
    if (!plan_T_ok(T, (an * 64 + size_t(T) - 1) / size_t(T), (bn * 64 + size_t(T) - 1) / size_t(T))) { *limit = ntt48_limit_crt; return false; }
    Plan g{};
    if (ring_log >= 0) {
        const size_t rn = (size_t(1) << ring_log) * size_t(T) / 8;
        if (bailey_mac) {
            const int row_log = sbn4::algo::min(ring_log - ring_log / 2, 13);
            if (ring_log - row_log < 4 || an > rn || bn > rn ||
                !plan_make(g, ARM_CYC, an, bn, T, 8, ring_log, row_log, 8, rn, 0, 0, 1, mac_terms(an, bn, T))) {
                *limit = ntt48_limit_root_order;
                return false;
            }
        } else if (an > rn || bn > rn || !plan_flat(g, ARM_CYC, an, bn, T, mac ? mac_terms(an, bn, T) : 0, 0, rn)) {
            *limit = ntt48_limit_root_order;
            return false;
        }
        p.ring = 1;
    }
    if (p.flat && !p.ring) {
        if (!plan_flat(g, ARM_LIN, an, bn, T, mac ? mac_terms(an, bn, T) : 0)) {
            if (forced == 1 || mac) { *limit = ntt48_limit_root_order; return false; }
            p.flat = 0;
        }
    }
    // Team plans: the balanced split of the smallest transform, log C = floor(log M / 2) (the W1 rule's rows of 2^9
    // slots, measured on one thread, put 8-12 % of the slots live at 131072 limbs; on a team the balanced shape was the
    // fastest forced geometry at every probed size, 65536 .. 8388608 limbs: W8 0.53-0.92, W16 0.95 of the W1 rule's).
    int row_log = 0;   // 0: the geometry rule's rows
    if (!p.flat && (width > 1 || bailey_mac) && !p.ring) {
        const size_t need = (an * 64 + size_t(T) - 1) / size_t(T) + (bn * 64 + size_t(T) - 1) / size_t(T) - 1;
        int log_m = 0;
        while ((size_t(8) << log_m) < need) ++log_m;
        row_log = bailey_mac ? sbn4::algo::min(log_m - log_m / 2, 13) : (log_m - log_m / 2);
    }
#ifdef SBN4_NTT48_TEAM_TRACE
    if (!p.flat && width > 1 && sbn4_ntt48_knob[3]) row_log = sbn4_ntt48_knob[3];
#endif
    if (!p.flat && !p.ring) {
        const size_t cterms = bailey_mac ? mac_terms(an, bn, T) : 0;
        if (!plan_make(g, ARM_LIN, an, bn, T, 8, 0, row_log, 8, 0, 0, 0, bailey_mac ? 1 : 0, cterms)) {
            *limit = ntt48_limit_root_order;
            return false;
        }
    }
    p.trunk_bits = uint16_t(g.T);
    p.column_log = uint8_t(g.lgC);
    p.row_log = uint8_t(clog2(g.M2));
    const unsigned root_order = unsigned(g.lgC) + unsigned(clog2(g.M2)) + 1;
    if (root_order > ROOT_LOG) { *limit = ntt48_limit_root_order; return false; }
    p.codec_mode = p.flat ? 1 : (g.T > 88 && g.M2 <= 8192 ? 3 : 1);
    p.crt_mode = PN == 4 ? 1 : 2;
    p.lean = uint8_t(lean);
    p.fused = !p.flat && !lean && g.M2 <= 8192 && g.C >= fuse_row_grain(g.T);   // (lean: the tile in place, then irow)
    if (!p.flat) {
        // Tile xpose_fn + rows_fn in L2-sized strips of stream_row_grain (16) rows whenever C is a multiple: the
        // transposed operand no longer makes a DRAM round trip (A/B 2026-10-23, bench/runs/2026-10-23_ntt48audit:
        // forced Bailey 3M-8.4M mul 0.960, sqr 0.969; strips of 8 and 32 rows the same). Patch by Antigravity.
        if (g.C % stream_row_grain == 0) p.streamed = 1;
        else if (!p.ring) {
            const XposeCtx xa = transpose_shape(g, g.an), xb = transpose_shape(g, g.yn);
            const size_t transpose = g.C * sbn4::algo::max(xa.xrs, xb.xrs) + 4096;
            if (transpose <= g.outcap * 8) p.borrow_output = 1;
        }
    }
    if (bailey_mac && (!p.streamed || !p.fused)) { *limit = ntt48_limit_root_order; return false; }
    // A team runs streamed fused Bailey plans (row strips, fused row ranges) and Flat plans (whole primes per rank,
    // then the emit chunks: the small-size candidate, owner 2026-10-24 "Both"), rings too (the middle product's,
    // 2026-10-25: the ring's wrapped carry after the team's emit; the fold-back's team rings were measured without a
    // gain and its query asks for the caller alone).
    p.width = width > 1 && (p.flat || (p.streamed && (p.fused || lean))) ? uint8_t(sbn4::algo::min(width, plan::ntt48_max_width)) : 1;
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

// The middle product (forced 32; ntt48_query_middle), Flat: an the long side, bn the short. The trunk as v3's TMP took
// it (the product rule for the two operands); the transposed truncated transforms give the trunk window from t0 =
// 8 floor((nat - 1) / 8) up to 8 Zv - dlt (plan_window), exact but for the carry of the diagonals below it, less than
// 2^(T + 1 + log2 nat) (v3's certificate). lead zero limbs below the long side lift the window's bottom 64 (bn - 1)
// that far above T t0 (c = -1 or 0, docs/proofs/mulmid-error.md), top zero limbs above it let the certified window
// reach the window's top 64 (lead + an). bailey (forced 33): the same window on Bailey's layout (plan_make ARM_TMP;
// fused with row-major product planes when M2 <= 8192, else in-place tile + irow + emit; on a team middle_team_rank).
bool query_middle(size_t an, size_t bn, ntt48_plan &p, uint32_t *limit, unsigned width, bool bailey) {
    std::memset(&p, 0, sizeof p);
    p.an = an; p.bn = bn; p.np = uint8_t(PN); p.middle = 1; p.flat = !bailey;
    const int T = plan_T_auto(bn, an);
    const size_t t = size_t(T), nat = (bn * 64 + t - 1) / t;
    if (!plan_T_ok(T, nat, (an * 64 + t - 1) / t)) { *limit = ntt48_limit_crt; return false; }
    if (nat < 9) { *limit = ntt48_limit_root_order; return false; }
    const size_t t0 = 8 * ((nat - 1) / 8), dlt = nat - 1 - t0, err = t + 1 + size_t(clog2(nat));
    const size_t bottom = 64 * (bn - 1), need = t * t0 + err;
    const size_t lead = bottom >= need ? 0 : (need - bottom + 63) / 64;
    size_t top = 0;
    for (;; ++top) {
        const size_t nyt = ((lead + an + top) * 64 + t - 1) / t, zv = (nyt + 7) / 8;
        if (t * (8 * zv - dlt) >= 64 * (lead + an)) break;
    }
    if (lead > 255 || top > 255) { *limit = ntt48_limit_root_order; return false; }
    p.lead = uint8_t(lead); p.top = uint8_t(top);
    Plan g{};
    if (!bailey) {
        if (!plan_flat(g, ARM_TMP, bn, lead + an + top, T)) { *limit = ntt48_limit_root_order; return false; }
    } else {
        int row_log = 0;   // 0: the geometry rule's rows; a team: the balanced split, log C = floor(log M / 2)
        if (width > 1) {
            const size_t nyt = ((lead + an + top) * 64 + t - 1) / t, need_t = 8 * ((nyt + 7) / 8) + dlt;
            int log_m = 0;
            while ((size_t(8) << log_m) < need_t) ++log_m;
            row_log = log_m - log_m / 2;
        }
        if (!plan_make(g, ARM_TMP, bn, lead + an + top, T, 8, 0, row_log, 8, 0, 0, 0, 0, 0)) { *limit = ntt48_limit_root_order; return false; }
    }
    p.trunk_bits = uint16_t(g.T);
    p.column_log = uint8_t(g.lgC);
    p.row_log = uint8_t(clog2(g.M2));
    if (unsigned(g.lgC) + unsigned(clog2(g.M2)) + 1 > ROOT_LOG) { *limit = ntt48_limit_root_order; return false; }
    p.codec_mode = bailey && g.T > 88 && g.M2 <= 8192 ? 3 : 1;
    p.crt_mode = PN == 4 ? 1 : 2;
    if (bailey) p.streamed = g.C % stream_row_grain == 0;   // the short side's rows in strips (else a transpose region)
    // v4: the transposed rows and the emit in one pass (fuse.hpp irowemit_mid_w) where the product fuses them
    if (bailey) p.fused = g.M2 <= 8192 && g.C >= fuse_row_grain(g.T);
    p.width = width > 1 && (!bailey || p.streamed) ? uint8_t(sbn4::algo::min(width, plan::ntt48_max_width)) : 1;
    const layout l = work_layout(p, g);
    p.work_bytes = l.total;
    p.work_alignment = l.alignment;
    p.table_bytes = table_bytes(g, !bailey);
    p.stack_bytes = 160 * 1024;   // the Flat products' (query above; Bailey's emit too, its chunk's digit streams on the stack)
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
// The computed towers of a team plan, one prime per claim (2026-10-24, bench/runs/2026-10-24_w8band: on the caller
// they took 27 us at a Flat M2 of 2^14 and 48 us at 2^15, 7-10 % of an 8-rank call).
struct TowerRun {
    Primes *primes;
    TeamCounter next;
};
void tower_rank(void *ptr, unsigned, unsigned) {
    TowerRun &s = *static_cast<TowerRun *>(ptr);
    for (uint64_t q = s.next.v.fetch_add(1, std::memory_order_relaxed); q < PN; q = s.next.v.fetch_add(1, std::memory_order_relaxed))
        s.primes->fill_tower(int(q));
}

const void *prepare(const ntt48_plan &p, frame &storage, team_view team) {
    Plan g{};
    SBN4_INVARIANT(geometry(p, g), "ntt48 plan geometry replay");
    auto *t = ::new (storage.take(sizeof(Tables), 64)) Tables{};
    t->primes = ::new (storage.take(sizeof(Primes))) Primes{};
    const size_t lg = size_t(clog2(plan_tower_entries(g)));
    const unsigned width = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    bool on_team = width > 1 && !published_tower(lg);
#ifdef SBN4_NTT48_TEAM_TRACE
    if (sbn4_ntt48_knob[14]) on_team = false;
#endif
    t->primes->init(storage, lg, on_team);
    if (on_team) {
        TowerRun s{t->primes, {}};
        team_run(team_part(team, 0, sbn4::algo::min<unsigned>(width, PN)), tower_rank, &s);
    }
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
// A middle plan's stored short side (middle_forward's planes). Flat: packed slots, the 64-byte aligned start and the
// pitch of a prime's; Bailey: the A planes of the work's layout (rows and columns), at its alignment.
size_t middle_spectrum_plane(const Plan &g) { return up(g.lbw * 48, 64); }
const uint8_t *middle_planes(const void *storage) { return reinterpret_cast<const uint8_t *>(up(uintptr_t(storage), 64)); }
const uint8_t *bailey_planes(const void *storage, const layout &l) {
    return reinterpret_cast<const uint8_t *>(up(uintptr_t(storage), l.alignment));
}

// ---- the lean step (2026-11-07): a linear Bailey product prime group by prime group ----
// The products' planes are b's: np planes; a's rows for one group of `lean` primes share `lean` more. For each group:
// a's and b's rows of its primes (the rows pass decodes the group's primes alone, rows_fn's q_lo .. q_hi), the tile of
// its primes in place (b's plane holds the product's spectrum), the inverse rows of its primes in place; then the emit
// over every prime's plane, as the unfused product's. The same transforms, products and CRT as the plan of every prime
// at once: the same product (a product is exact). On a team: one region per group (row strips of both operands, a
// barrier, the tile's chunks, a barrier, the inverse rows), the emit's chunks in the last group's region.
struct LeanTeamRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    StreamRows rows[2];
    size_t strips;
    Ctx *c;
    void (*tile)(void *, uint64_t, uint64_t, int, scratch *);
    uint64_t tile_lo, tile_hi, irow_lo, irow_hi;
    EmitCtx *e;
    uint64_t tasks;           // the emit's tasks (0: none in this region)
    TeamCounter next[4];      // claims: row strips, tile chunks, inverse rows, emit tasks
};
constexpr uint64_t lean_tile_grain = 8;
void lean_team_rank(void *ptr, unsigned w, unsigned) {
    LeanTeamRun &s = *static_cast<LeanTeamRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    for (uint64_t i = claim(s.next[0], 1); i < 2 * s.strips; i = claim(s.next[0], 1)) {
        frame_scope m(f);
        const size_t row = (i % s.strips) * stream_row_grain;
        stream_rows(&s.rows[i / s.strips], row, row + stream_row_grain, int(w), &f);
    }
    team_barrier(s.view, w);
    for (uint64_t i = s.tile_lo + claim(s.next[1], lean_tile_grain); i < s.tile_hi;
         i = s.tile_lo + claim(s.next[1], lean_tile_grain)) {
        frame_scope m(f);
        s.tile(s.c, i, sbn4::algo::min<uint64_t>(i + lean_tile_grain, s.tile_hi), int(w), &f);
    }
    team_barrier(s.view, w);
    for (uint64_t i = s.irow_lo + claim(s.next[2], 1); i < s.irow_hi; i = s.irow_lo + claim(s.next[2], 1)) {
        frame_scope m(f);
        irow_fn<ARM_LIN>(s.c, i, i + 1, int(w), &f);
    }
    if (!s.tasks) return;
    team_barrier(s.view, w);
    for (uint64_t i = claim(s.next[3], 1); i < s.tasks; i = claim(s.next[3], 1)) {
        frame_scope m(f);
        emit_fn<8>(s.e, int(i), int(w), &f);
    }
}

void execute_lean(const ntt48_plan &p, const Plan &g, const Tables &t, const layout &l, uint8_t *base, core::limb *r,
                  const core::limb *a, size_t an, const core::limb *y, size_t bn, frame &worker, team_view team) {
    uint8_t *pool = base + l.pool_at;
    auto *tail = reinterpret_cast<uint64_t *>(base + l.tail_at);
    auto *spill = l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + l.spill_at) : nullptr;
    uint8_t *b_planes[PN], *group[PN]{};
    for (unsigned k = 0; k < PN; ++k) b_planes[k] = pool + k * l.plane_pitch;
    for (unsigned j = 0; j < p.lean; ++j) group[j] = pool + (PN + j) * l.plane_pitch;
    CcxGate gates[4]{};
    Ctx c{};
    c.codec_mode = p.codec_mode; c.pl = &g; c.PS = t.primes; c.gates = gates; c.smalltw = 1;
    c.hbs = g.bstride; c.obs = g.bstride_o; c.rpf = 4; c.ipf = 2; c.tpf = 2;
    c.nts = g.plane_bytes >= (size_t(1) << 20); c.prm = 0; c.rms = padded_row_stride(g.lbw * SLOT, 1);
    for (unsigned term = 0; term < 2; ++term) { c.leaf_k[term] = t.k[term]; c.leaf_rec[term] = t.kr[term]; }
    for (unsigned k = 0; k < PN; ++k) { c.fp[k] = b_planes[k]; c.op[k] = nullptr; }
    auto tile = t.scaled ? block_fn4<8, 0, 0, 0, true> : block_fn4<8, 0, 0, 0, false>;
    const size_t ng = g.nrows / IROW_G;
    EmitCtx ec{};
    ec.pl = &g; ec.PS = t.primes; ec.G = &t.garner; ec.rp = r; ec.tail = tail; ec.spill = spill;
    ec.nch = int((g.ntp + OCH - 1) / OCH); ec.EK = &t.emit.EK; ec.RG = &t.emit.RG; ec.reversed = 0; ec.vlim = g.Zw;
    for (unsigned k = 0; k < PN; ++k) ec.plane[k] = b_planes[k];
    EmitMap map;
    ec.map = &map;
    const int tasks = emit_tasks(map, g, ec.nch, 0);
    const unsigned width = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    // the rows' contexts of one group: a's into the group's planes (with a's plane scale), b's into its own planes
    auto rows_ctx = [&](unsigned q0, unsigned q1, bool side_a) {
        Ctx x = c;
        x.q_lo = int(q0); x.q_hi = int(q1);
        for (unsigned q = q0; q < q1; ++q) x.fp[q] = side_a ? group[q - q0] : b_planes[q];
        x.dsc = side_a ? t.scale_a : nullptr; x.reversed = 0; x.Zv = g.Zv;
        return x;
    };
    for (unsigned q0 = 0; q0 < PN; q0 += p.lean) {
        const unsigned q1 = sbn4::algo::min<unsigned>(PN, q0 + p.lean);
        for (unsigned q = q0; q < q1; ++q) c.hp[q] = group[q - q0];
        if (width > 1) {
            LeanTeamRun s{};
            s.view = team_part(team, 0, width);
            s.spans = base + l.worker_at;
            s.span = l.per_worker;
            s.rows[0] = StreamRows{rows_ctx(q0, q1, true), transpose_shape(g, an)};
            s.rows[0].shape.a = a;
            s.rows[1] = StreamRows{rows_ctx(q0, q1, false), transpose_shape(g, bn)};
            s.rows[1].shape.a = y;
            {   // the rows' plane stores as the product's team rows (NT across CCDs, cached up to 2 MiB / 1 MiB planes)
                const size_t threshold = width > 8 ? 0 : width > 4 ? size_t(2) << 20 : size_t(1) << 20;
                s.rows[0].context.nts = s.rows[1].context.nts = g.plane_bytes >= threshold;
            }
            s.strips = g.C / stream_row_grain;
            s.c = &c;
            s.tile = tile;
            s.tile_lo = q0 * g.nblk; s.tile_hi = q1 * g.nblk;
            s.irow_lo = q0 * ng; s.irow_hi = q1 * ng;
            s.e = &ec;
            s.tasks = q1 == PN ? uint64_t(tasks) : 0;
            team_run(s.view, lean_team_rank, &s);
            continue;
        }
        for (int side = 0; side < 2; ++side) {
            Ctx x = rows_ctx(q0, q1, side == 0);
            XposeCtx xs = transpose_shape(g, side == 0 ? an : bn);
            xs.a = side == 0 ? a : y;
            if (p.streamed) {
                StreamRows call{x, xs};
                run(0, xs.C, stream_row_grain, false, stream_rows, &call, worker);
            } else {
                xs.xp = p.borrow_output ? reinterpret_cast<uint8_t *>(r) : base + l.transpose_at;
                run(0, xs.C / xs.tr, 1, false, xpose_fn, &xs, worker);
                x.a = xs.a; x.an = xs.an; x.natv = xs.natv; x.xp = xs.xp; x.xrs = xs.xrs; x.xs = xs.xs; x.xp_row0 = 0;
                run(0, xs.C, UR, false, rows_fn<8, 0>, &x, worker);
            }
        }
        run(q0 * g.nblk, q1 * g.nblk, 8, true, tile, &c, worker);
        run(q0 * ng, q1 * ng, 1, false, irow_fn<ARM_LIN>, &c, worker);
    }
    if (width <= 1) {
        auto emit = [](void *ctx, uint64_t lo, uint64_t hi, int w, frame *f) {
            for (uint64_t i = lo; i < hi; ++i) { frame_scope m(*f); emit_fn<8>(ctx, int(i), w, f); }
        };
        run(0, uint64_t(tasks), 1, true, emit, &ec, worker);
    }
    emit_join(ec);
}

void execute(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a, const core::limb *b, void *work,
             team_view team, const void *cached, size_t actual_an = 0) {
    NTT48_STAMP(63, 0);
    Plan g{};
    SBN4_INVARIANT(geometry(p, g), "ntt48 plan geometry replay");
    const size_t an = actual_an ? actual_an : p.an;
    SBN4_INVARIANT(an <= p.an && (!p.square || an == p.an), "ntt48: actual_an within plan.an");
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
    const size_t bn = p.square ? an : p.bn;
    const core::limb *y = p.square ? a : b;

    if (p.flat && p.middle) {
        // The transposed recipe per prime (flat_product_fn<2>: a = the short side forward, the long side reversed
        // through the transposed inverse, the transposed pointwise and forward), the reversed emit of the trunk window
        // into the work, then the window's bits.
        for (unsigned k = 0; k < PN; ++k) b_planes[k] = pool + k * l.plane_pitch;
        FlatCtx c{};
        c.pl = &g; c.primes = t.primes; c.constants = t.flat;
        c.a[0] = b; c.an[0] = p.bn; c.b[0] = a; c.bn[0] = an;
        c.lead_b = p.lead; c.total_b = size_t(p.lead) + p.an + p.top;
        for (unsigned term = 0; term < 2; ++term) { c.k[term] = t.k[term]; c.rec[term] = t.kr[term]; }
        for (unsigned k = 0; k < PN; ++k) c.output[k] = b_planes[k];
        if (cached) {   // the short side's stored spectrum (middle_forward), packed: its forward is skipped
            const uint8_t *planes = middle_planes(cached);
            for (unsigned k = 0; k < PN; ++k)
                c.cached[0][k] = reinterpret_cast<const V *>(planes + k * middle_spectrum_plane(g));
            c.packed_cache[0] = true;
        }
        if (flat_decode_once(g)) {   // as the product's (v4 2026-10-25): the long side in natural order, unpacked reversed
            c.decoded = true;
            c.bslot = (g.natv_a + 3) & ~size_t(3);
            const bool stream = size_t(PN) * (c.bslot + g.natv_y) * 48 >= flat_stream_plane_bytes;
            if (!cached) flat_decode_all(b_planes, 0, b, p.bn, t.flat->a, g, stream);
            flat_decode_all(b_planes, c.bslot, a, an, t.flat->b, g, stream, p.lead, c.total_b);
        }
        auto fn = t.scaled ? flat_product_fn<2, true> : flat_product_fn<2, false>;
        auto *window = reinterpret_cast<uint64_t *>(base + l.window_at);
        // The window: bits [s, s + 64 len) of the trunk window, s = 64 (bn - 1 + lead) - T t0 (query_middle). With s a
        // whole number of limbs (T t0 a multiple of 64: T % 8 == 0) the emit writes limbs [w0, w0 + len) straight
        // into r, those below into the work and those above into the tail (v4 2026-10-25: no copy of the window).
        const size_t len = p.an - p.bn + 1, s0 = 64 * (p.bn - 1 + p.lead) - size_t(g.T) * g.t0, w0 = s0 / 64;
        const bool direct = s0 % 64 == 0;
        Plan eg = g;
        EmitCtx e{};
        e.pl = &g; e.PS = t.primes; e.G = &t.garner; e.rp = window; e.tail = tail; e.spill = spill;
        if (direct) {
            eg.outcap = w0 + len;
            e.pl = &eg; e.rp = r; e.head = w0; e.headbuf = window; e.tail = window + w0 + 8;
            std::memset(window, 0, (g.nl - len + 24) * 8);
        }
        e.och = emit_och(g, p);
        e.nch = int((g.ntp + e.och - 1) / e.och); e.EK = &t.emit.EK; e.RG = &t.emit.RG; e.reversed = 1; e.vlim = g.Zw;
        for (unsigned k = 0; k < PN; ++k) e.plane[k] = b_planes[k];
        EmitMap map;
        e.map = &map;
        const int tasks = emit_tasks(map, g, e.nch, 1);
        if (const unsigned fw = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1); fw > 1) {
            if (fw >= 2 * PN && g.M2 > CR_BLK_MIN && (!cached || g.M2 >= 32768) && !c.decoded && (g.full || g.lbv > g.M2 / 2)) {
                DualFlatTeamRun s{};
                s.view = team_part(team, 0, fw);
                s.spans = base + l.worker_at;
                s.span = l.per_worker;
                s.c = &c;
                s.dual_fn = t.scaled ? flat_dual_prime<2, true> : flat_dual_prime<2, false>;
                s.e = &e;
                s.tasks = uint64_t(tasks);
                NTT48_STAMP(63, 1);
                team_run(s.view, dual_flat_team_rank, &s);
                NTT48_STAMP(63, 2);
            } else {
                c.packa = flat_middle_packed(g, p.width);   // one transform buffer per rank (flat_middle_packed_a)
                FlatTeamRun s{};
                s.view = team_part(team, 0, fw);
                s.spans = base + l.worker_at;
                s.span = l.per_worker;
                s.c = &c;
                s.product = fn;
                s.e = &e;
                s.tasks = uint64_t(tasks);
                team_run(s.view, flat_team_rank, &s);
            }
        } else {
            run(0, PN, 1, false, fn, &c, worker);
            auto emit = [](void *ctx, uint64_t lo, uint64_t hi, int w, frame *f) {
                for (uint64_t i = lo; i < hi; ++i) { frame_scope m(*f); emit_fn<8>(ctx, int(i), w, f); }
            };
            run(0, uint64_t(tasks), 1, false, emit, &e, worker);
        }
        emit_join(e);
        if (direct) return;
        const __m512i sh = _mm512_set1_epi64(int64_t(s0 % 64));
        size_t j = 0;
        for (; j + 8 <= len; j += 8)
            _mm512_storeu_si512(r + j, _mm512_shrdv_epi64(_mm512_loadu_si512(window + w0 + j),
                                                          _mm512_loadu_si512(window + w0 + j + 1), sh));
        if (j < len)
            _mm512_mask_storeu_epi64(r + j, __mmask8((1u << (len - j)) - 1),
                                     _mm512_shrdv_epi64(_mm512_loadu_si512(window + w0 + j),
                                                        _mm512_loadu_si512(window + w0 + j + 1), sh));
        return;
    }
    if (p.flat) {
        for (unsigned k = 0; k < PN; ++k) b_planes[k] = pool + k * l.plane_pitch;
        FlatCtx c{};
        c.pl = &g; c.primes = t.primes; c.constants = t.flat;
        c.a[0] = a; c.an[0] = an; c.b[0] = y; c.bn[0] = bn;
        if (cached) {   // b's stored spectrum (middle_forward: the a slot's decode and forward, packed); a in the b slot
            const uint8_t *planes = middle_planes(cached);
            for (unsigned k = 0; k < PN; ++k)
                c.cached[0][k] = reinterpret_cast<const V *>(planes + k * middle_spectrum_plane(g));
            c.packed_cache[0] = true;
            c.a[0] = nullptr; c.an[0] = p.bn; c.b[0] = a; c.bn[0] = an;
        }
        for (unsigned term = 0; term < 2; ++term) { c.k[term] = t.k[term]; c.rec[term] = t.kr[term]; }
        for (unsigned k = 0; k < PN; ++k) c.output[k] = b_planes[k];
        if (flat_decode_once(g)) {
            c.decoded = true;
            if (cached) {   // a alone, in the a slot's room (natv_a vectors), decoded as the b slot's
                c.bslot = 0;
                flat_decode_all(b_planes, 0, a, an, t.flat->b, g, size_t(PN) * g.natv_a * 48 >= flat_stream_plane_bytes);
            } else {
                c.bslot = (g.natv_a + 3) & ~size_t(3);
                const bool stream = size_t(PN) * (c.bslot + (p.square ? 0 : g.natv_y)) * 48 >= flat_stream_plane_bytes;
                flat_decode_all(b_planes, 0, a, an, t.flat->a, g, stream);
                if (!p.square) flat_decode_all(b_planes, c.bslot, y, bn, t.flat->b, g, stream);
            }
        }
        auto fn = p.square ? (t.scaled ? flat_product_fn<1, true> : flat_product_fn<1, false>)
                           : (t.scaled ? flat_product_fn<0, true> : flat_product_fn<0, false>);
        if (const unsigned fw = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1); fw > 1) {
            EmitCtx e{};
            e.pl = &g; e.PS = t.primes; e.G = &t.garner; e.rp = r; e.tail = tail; e.spill = spill;
            e.och = emit_och(g, p);
            e.nch = int((g.ntp + e.och - 1) / e.och); e.EK = &t.emit.EK; e.RG = &t.emit.RG; e.reversed = 0; e.vlim = g.Zw;
            for (unsigned k = 0; k < PN; ++k) e.plane[k] = b_planes[k];
            EmitMap map;
            e.map = &map;
            if (fw >= 2 * PN && g.M2 > CR_BLK_MIN && (!cached || g.M2 >= 16384) && !c.decoded && (g.full || g.lbv > g.M2 / 2)) {
                DualFlatTeamRun s{};
                s.view = team_part(team, 0, fw);
                s.spans = base + l.worker_at;
                s.span = l.per_worker;
                s.c = &c;
                s.dual_fn = p.square ? (t.scaled ? flat_dual_prime<1, true> : flat_dual_prime<1, false>)
                                     : (t.scaled ? flat_dual_prime<0, true> : flat_dual_prime<0, false>);
                s.e = &e;
                s.tasks = uint64_t(emit_tasks(map, g, e.nch, 0));
#ifdef SBN4_NTT48_TEAM_TRACE
                if (sbn4_ntt48_knob[15]) {
                    team_run(s.view, dual_flat_team_rank, &(s.tasks = 0, s));
                    return;
                }
#endif
                NTT48_STAMP(63, 1);
                team_run(s.view, dual_flat_team_rank, &s);
                NTT48_STAMP(63, 2);
                emit_join(e);
                NTT48_STAMP(63, 3);
                if (g.ring_rn) fold_cyc(r, g.ring_rn, tail, g.nl - g.outcap);
                return;
            }
            // One transform buffer per rank: A's spectrum waits packed in its plane (8 ranks with two buffers fill the
            // CCD's L3 from ~185K limbs: 1.26-1.48 of Bailey there; one buffer 0.89-1.00, the same below).
            c.packa = true;
            FlatTeamRun s{};
            s.view = team_part(team, 0, fw);
            s.spans = base + l.worker_at;
            s.span = l.per_worker;
            s.c = &c;
            s.product = fn;
            s.e = &e;
            s.tasks = uint64_t(emit_tasks(map, g, e.nch, 0));
#ifdef SBN4_NTT48_TEAM_TRACE
            if (sbn4_ntt48_knob[15]) {   // the primes alone (counter probes; the product is not formed)
                team_run(s.view, flat_team_rank, &(s.tasks = 0, s));
                return;
            }
#endif
            NTT48_STAMP(63, 1);
            team_run(s.view, flat_team_rank, &s);
            NTT48_STAMP(63, 2);
            emit_join(e);
            NTT48_STAMP(63, 3);
            if (g.ring_rn) fold_cyc(r, g.ring_rn, tail, g.nl - g.outcap);   // the ring's carry out of 2^(64c), wrapped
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

    if (p.middle) {
        // The transposed recipe on Bailey's layout (ARM_TMP): the short side's forward rows, the long side's reversed
        // transposed inverse rows (stream_rows_mid / rows_fn<8, 1>, with its lead zero limbs), the tile's transposed
        // columns and products (block_fn4<8, 1>, row-major into spare-recycled product planes when fused, else in
        // place), then fused transposed forward + reversed emit (irowemit_mid_fn) or irow_fn<ARM_TMP> + emit_fn.
        for (unsigned k = 0; k < PN; ++k) { a_planes[k] = pool + k * l.plane_pitch; b_planes[k] = pool + (PN + k) * l.plane_pitch; }
        if (p.fused)
            for (unsigned k = 0; k < l.prime_batch; ++k) spares[k] = pool + (2 * PN + k) * l.plane_pitch;
        if (cached)   // the short side's stored spectrum (middle_forward: rows and columns): no rows, the tile skips its columns
            for (unsigned k = 0; k < PN; ++k)
                a_planes[k] = const_cast<uint8_t *>(bailey_planes(cached, l)) + k * l.plane_pitch;
        CcxGate gates[4]{};
        Ctx c{};
        c.codec_mode = p.codec_mode; c.pl = &g; c.PS = t.primes; c.gates = gates; c.smalltw = 1;
        c.hbs = g.bstride; c.obs = g.bstride_o; c.rpf = 4; c.ipf = 2; c.tpf = 2;
        c.nts = g.plane_bytes >= (size_t(1) << 20); c.prm = p.fused; c.rms = padded_row_stride(g.lbw * SLOT, 1);
        c.frontier[0] = cached != nullptr && !p.rows_stored;
        for (unsigned term = 0; term < 2; ++term) { c.leaf_k[term] = t.k[term]; c.leaf_rec[term] = t.kr[term]; }
        const unsigned width = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
        if (width > 1) {   // the product's team rows' store policy (NT across CCDs, cached up to 2 MiB / 1 MiB planes)
            const size_t threshold = width > 8 ? 0 : width > 4 ? size_t(2) << 20 : size_t(1) << 20;
            c.nts = g.plane_bytes >= threshold;
        }
        // the short side b: forward rows with the plane scale, as the product's
        Ctx ca = c;
        for (unsigned k = 0; k < PN; ++k) ca.fp[k] = a_planes[k];
        ca.dsc = t.scale_a; ca.reversed = 0; ca.Zv = g.Zv;
        XposeCtx xs = transpose_shape(g, p.bn);
        xs.a = b;
        // the long side a: transposed inverse rows, reversed
        for (unsigned k = 0; k < PN; ++k) c.fp[k] = b_planes[k];
        c.dsc = nullptr; c.reversed = 1; c.Zv = g.Zv; c.a = a; c.an = an; c.lead = p.lead; c.xp = nullptr;
        auto *window = reinterpret_cast<uint64_t *>(base + l.window_at);
        const size_t len = p.an - p.bn + 1, s0 = 64 * (p.bn - 1 + p.lead) - size_t(g.T) * g.t0, w0 = s0 / 64;
        const bool direct = s0 % 64 == 0;
        Plan eg = g;
        EmitCtx e{};
        e.pl = &g; e.PS = t.primes; e.G = &t.garner; e.rp = window; e.tail = tail; e.spill = spill;
        if (direct) {
            eg.outcap = w0 + len;
            e.pl = &eg; e.rp = r; e.head = w0; e.headbuf = window; e.tail = window + w0 + 8;
            std::memset(window, 0, (g.nl - len + 24) * 8);
        }
        e.och = emit_och(g, p);
        e.nch = int((g.ntp + e.och - 1) / e.och); e.EK = &t.emit.EK; e.RG = &t.emit.RG; e.reversed = 1; e.vlim = g.Zw;
        for (unsigned k = 0; k < PN; ++k) e.plane[k] = b_planes[k];
        EmitMap map;
        e.map = &map;
        const int tasks = emit_tasks(map, g, e.nch, 1);
        auto tile = t.scaled ? block_fn4<8, 1, 0, 0, true> : block_fn4<8, 1, 0, 0, false>;
        FuseCtx fu{};
        if (p.fused) {
            fu.c = &c; fu.EK = &t.emit.EK; fu.jrn = journal;
            fu.nts = direct && len * 8 >= (size_t(1) << 20);   // the window's whole lines streamed (as the product's output)
            if (direct) { fu.rp = r; fu.head = w0; fu.headbuf = window; fu.outcap = w0 + len; fu.tail = window + w0 + 8; }
            else {   // the trunk window into the work, then the shifted copy (the fused pass leaves its top limbs unwritten)
                fu.rp = window; fu.head = 0; fu.outcap = g.nl; fu.tail = tail;
                std::memset(window, 0, (g.nl + 24) * 8);
            }
            fu.W = int(sbn4::algo::min<size_t>(width > 1 ? width : 1, g.C / fuse_row_grain(g.T)));
        }
        if (width > 1) {
            MiddleTeamRun s{};
            s.view = team_part(team, 0, width);
            s.spans = base + l.worker_at;
            s.span = l.per_worker;
            s.rows = StreamRows{ca, xs};
            s.strips = cached ? 0 : g.C / stream_row_grain;
            for (unsigned k = 0; k < PN; ++k) {
                c.hp[k] = a_planes[k];
                c.op[k] = p.fused ? (k >= 2 ? b_planes[k - 2] : spares[k]) : nullptr;
            }
            s.c = &c;
            s.mid_items = (g.C / CR_ROWW + UR - 1) / UR;
            s.tile = tile;
            s.nbi = (g.nblk + 7) & ~size_t(7);
            s.tile_items = uint64_t(PN) * g.nblk;
            s.irow_items = uint64_t(PN) * (g.nrows / IROW_G);
            s.e = &e;
            s.tasks = uint64_t(tasks);
            s.f = p.fused ? &fu : nullptr;
            NTT48_STAMP(63, 1);
            team_run(s.view, middle_team_rank, &s);
            NTT48_STAMP(63, 2);
        } else {
            if (cached) {
            } else if (p.streamed) {
                StreamRows call{ca, xs};
                run(0, xs.C, stream_row_grain, false, stream_rows, &call, worker);
            } else {
                xs.xp = base + l.transpose_at;
                run(0, xs.C / xs.tr, 1, false, xpose_fn, &xs, worker);
                ca.a = b; ca.an = xs.an; ca.natv = xs.natv; ca.xp = xs.xp; ca.xrs = xs.xrs; ca.xs = xs.xs; ca.xp_row0 = 0;
                run(0, xs.C, UR, false, rows_fn<8, 0>, &ca, worker);
            }
            if (p.streamed) run(0, g.C / CR_ROWW, UR, false, stream_rows_mid, &c, worker);
            else run(0, g.C / CR_ROWW, UR, false, rows_fn<8, 1>, &c, worker);
            for (unsigned k = 0; k < PN; ++k) { c.hp[k] = a_planes[k]; c.op[k] = nullptr; }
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
                run(0, uint64_t(fu.W), 1, false, irowemit_mid_fn<8>, &fu, worker);
            } else {
                run(0, PN * g.nblk, 8, true, tile, &c, worker);
                run(0, PN * (g.nrows / IROW_G), 1, false, irow_fn<ARM_TMP>, &c, worker);
                auto emit = [](void *ctx, uint64_t lo, uint64_t hi, int w, frame *f) {
                    for (uint64_t i = lo; i < hi; ++i) { frame_scope m(*f); emit_fn<8>(ctx, int(i), w, f); }
                };
                run(0, uint64_t(tasks), 1, true, emit, &e, worker);
            }
        }
        if (p.fused) fuse_join_mid(fu, g);
        else emit_join(e);
        NTT48_STAMP(63, 3);
        if (direct) return;
        const __m512i sh = _mm512_set1_epi64(int64_t(s0 % 64));
        size_t j = 0;
        for (; j + 8 <= len; j += 8)
            _mm512_storeu_si512(r + j, _mm512_shrdv_epi64(_mm512_loadu_si512(window + w0 + j),
                                                          _mm512_loadu_si512(window + w0 + j + 1), sh));
        if (j < len)
            _mm512_mask_storeu_epi64(r + j, __mmask8((1u << (len - j)) - 1),
                                     _mm512_shrdv_epi64(_mm512_loadu_si512(window + w0 + j),
                                                        _mm512_loadu_si512(window + w0 + j + 1), sh));
        return;
    }
    if (p.lean) {
        execute_lean(p, g, t, l, base, r, a, an, y, bn, worker, team);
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
    const unsigned width = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    if (width > 1) {
        TeamRun s{};
        s.view = team_part(team, 0, width);
        s.spans = base + l.worker_at;
        s.span = l.per_worker;
        c.dsc = t.scale_a; c.reversed = 0; c.Zv = g.Zv;
        for (unsigned k = 0; k < PN; ++k) c.fp[k] = a_planes[k];
        s.rows[0] = StreamRows{c, transpose_shape(g, an)};
        s.rows[0].shape.a = a;
        s.operands = 1;
        if (cached) {   // b's stored spectrum (rows and columns) in the A planes: a's rows into the y planes alone
            for (unsigned k = 0; k < PN; ++k) a_planes[k] = const_cast<uint8_t *>(bailey_planes(cached, l)) + k * l.plane_pitch;
            c.dsc = nullptr;
            for (unsigned k = 0; k < PN; ++k) c.fp[k] = b_planes[k];
            s.rows[0] = StreamRows{c, transpose_shape(g, an)};
            s.rows[0].shape.a = a;
            c.frontier[0] = !p.rows_stored;   // rows alone: the tile transforms A's columns
        } else if (!p.square) {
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
        if (sbn4_ntt48_knob[1]) per_rank = sbn4::algo::min<unsigned>(unsigned(sbn4_ntt48_knob[1]), fuse_items_per_rank_max);
        if (sbn4_ntt48_knob[2]) c.fused_start_skew_us = unsigned(sbn4_ntt48_knob[2] - 1);
        if (sbn4_ntt48_knob[5]) s.core_ranks = sbn4::algo::min<unsigned>(width, unsigned(sbn4_ntt48_knob[5]));
        if (sbn4_ntt48_knob[8]) c.nts = s.rows[0].context.nts = s.rows[1].context.nts = c.tile_nts = 0;   // cached plane stores
        if (sbn4_ntt48_knob[10]) s.rows[0].context.nts = s.rows[1].context.nts = 0;   // the rows' stores only
        if (sbn4_ntt48_knob[11]) s.rows[0].context.nts = s.rows[1].context.nts = 1;   // the rows' stores NT at any size
#endif
        FuseCtx f{};
        f.c = &c; f.EK = &t.emit.EK; f.rp = r; f.tail = tail; f.nts = g.outcap * 8 >= (size_t(1) << 20);
        // Items of whole row grains: at most C / grain of them (wider teams leave ranks idle in this pass).
        f.W = int(sbn4::algo::min<size_t>(width * per_rank, g.C / fuse_row_grain(g.T))); f.prefix = 0; f.jrn = journal;
#ifdef SBN4_NTT48_TEAM_TRACE
        if (sbn4_ntt48_knob[9]) f.nts = 0;   // cached output stores
#endif
        s.f = &f;
#ifdef SBN4_NTT48_TEAM_TRACE
        if (sbn4_ntt48_knob[15]) {   // 1: rows and tile, 2: rows alone (counter probes; the product is not formed)
            f.W = 0;
            if (sbn4_ntt48_knob[15] >= 2) s.nbi = 0;
            team_run(s.view, team_rank, &s);
            return;
        }
#endif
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
    if (cached) {   // b's stored spectrum (rows and columns) in the A planes: a's rows into the y planes, the tile skips A's
        for (unsigned k = 0; k < PN; ++k) a_planes[k] = const_cast<uint8_t *>(bailey_planes(cached, l)) + k * l.plane_pitch;
        rows(a, an, b_planes, nullptr);
        c.frontier[0] = !p.rows_stored;   // rows alone: the tile transforms A's columns
    } else {
        rows(a, an, a_planes, t.scale_a);
        if (!p.square) rows(y, bn, b_planes, nullptr);
    }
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

// ---- stored spectra (docs/design/spectrum.md): a Flat middle plan's short side ----
// The short side's spectrum per prime as flat_product_fn<2> makes its A (decoded with the side-a constants, forward,
// padded), as packed 48-byte slots: PN planes of lbw slots, each 64-byte aligned. 0: the plan has none (Bailey, not a
// middle product).
// A plan whose short side can be stored: a middle plan, or a linear Flat product (not a square, not a ring).
// A two-term dot's plan, a ring's too (its operands' spectra are stored). A linear Bailey product (2026-11-03, the
// series merges' shared operands): b's rows and columns in the A planes, as a middle plan's short side (a plan that
// borrows its output for the transpose has no room for the forward's: not storable).
bool storable(const ntt48_plan &p) {
    return p.middle || (p.flat && !p.square) ||
           (!p.flat && !p.square && (!p.ring || p.mac) && !p.lean && (p.streamed || !p.borrow_output));   // (lean: none)
}

size_t middle_spectrum_bytes(const ntt48_plan &p) {
    Plan g{};
    if (!storable(p) || !geometry(p, g)) return 0;
    if (!p.flat) {
        const layout l = work_layout(p, g);
        return PN * l.plane_pitch + l.alignment;
    }
    return PN * middle_spectrum_plane(g) + 64;
}

namespace {
// count short sides (b[j] -> planes[j]); the (prime, side) forwards are claimed prime-major.
struct MiddleForward {
    const Plan *g;
    const Tables *t;
    const core::limb *b[plan::ntt48_forward_max];
    size_t bn;
    uint8_t *planes[plan::ntt48_forward_max];
    unsigned count;
    uint8_t *spans;
    size_t span;
    TeamCounter next;
};
void middle_forward_prime(const MiddleForward &m, unsigned j, unsigned q, frame &f) {
    const Plan &g = *m.g;
    V *x = f.template take<V>(g.M2 + 16);
    flat_decode(x, m.b[j], m.bn, m.t->flat->a, g, q);
    flat_forward(x, g, flat_input_vectors(m.bn, g.T), m.t->primes->P[q], m.t->primes->V[q]);
    flat_pad_frequency(x, g);
    const Pk52 pack = pk52_mk();
    uint8_t *out = m.planes[j] + q * middle_spectrum_plane(g);
    for (size_t v = 0; v < g.lbw; ++v) stslot<48>(out + 48 * v, x[v], pack, m.t->primes->V[q]);
}
void middle_forward_rank(void *ptr, unsigned w, unsigned) {
    auto &m = *static_cast<MiddleForward *>(ptr);
    frame f(m.spans + size_t(w) * m.span, m.span);
    const uint64_t all = uint64_t(PN) * m.count;
    for (uint64_t i = claim(m.next, 1); i < all; i = claim(m.next, 1)) {
        frame_scope s(f);
        middle_forward_prime(m, unsigned(i % m.count), unsigned(i / m.count), f);
    }
}
// Bailey on a team: the short side's row strips, a barrier, then A's column items (acol_fn4).
struct BaileyForwardTeam {
    team_view view;
    uint8_t *spans;
    size_t span;
    StreamRows rows;
    size_t strips;
    Ctx *c;
    uint64_t items;
    TeamCounter next[2];
};
void bailey_forward_rank(void *ptr, unsigned w, unsigned) {
    auto &s = *static_cast<BaileyForwardTeam *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    for (uint64_t i = claim(s.next[0], 1); i < s.strips; i = claim(s.next[0], 1)) {
        frame_scope m(f);
        stream_rows(&s.rows, i * stream_row_grain, (i + 1) * stream_row_grain, int(w), &f);
    }
    team_barrier(s.view, w);
    for (uint64_t i = claim(s.next[1], 8); i < s.items; i = claim(s.next[1], 8)) {
        frame_scope m(f);
        acol_fn4<8>(s.c, i, sbn4::algo::min<uint64_t>(i + 8, s.items), int(w), &f);
    }
}
// Bailey: the short side's forward rows into the stored A planes as execute's middle branch runs them, then their
// columns in place.
void bailey_middle_forward(const ntt48_plan &p, const Plan &g, const Tables &t, void *storage, const core::limb *b,
                           void *work, team_view team) {
    const layout l = work_layout(p, g);
    auto *base = static_cast<uint8_t *>(work);
    frame worker(base + l.worker_at, l.per_worker);
    uint8_t *planes = const_cast<uint8_t *>(bailey_planes(storage, l));
    CcxGate gates[4]{};
    Ctx c{};
    c.codec_mode = p.codec_mode; c.pl = &g; c.PS = t.primes; c.gates = gates; c.smalltw = 1;
    c.hbs = g.bstride; c.obs = g.bstride_o; c.rpf = 4; c.ipf = 2; c.tpf = 2;
    c.nts = g.plane_bytes >= (size_t(1) << 20); c.prm = 0; c.rms = padded_row_stride(g.lbw * SLOT, 1);
    for (unsigned term = 0; term < 2; ++term) { c.leaf_k[term] = t.k[term]; c.leaf_rec[term] = t.kr[term]; }
    const unsigned width = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    if (width > 1) {
        const size_t threshold = width > 8 ? 0 : width > 4 ? size_t(2) << 20 : size_t(1) << 20;
        c.nts = g.plane_bytes >= threshold;
    }
    Ctx ca = c;
    for (unsigned k = 0; k < PN; ++k) ca.fp[k] = planes + k * l.plane_pitch;
    ca.dsc = t.scale_a; ca.reversed = 0; ca.Zv = g.Zv;
    XposeCtx xs = transpose_shape(g, p.bn);
    xs.a = b;
    for (unsigned k = 0; k < PN; ++k) { c.hp[k] = planes + k * l.plane_pitch; c.op[k] = nullptr; }
    if (width > 1) {
        BaileyForwardTeam s{};
        s.view = team_part(team, 0, width);
        s.spans = base + l.worker_at;
        s.span = l.per_worker;
        s.rows = StreamRows{ca, xs};
        s.strips = g.C / stream_row_grain;
        s.c = &c;
        s.items = p.rows_stored ? 0 : uint64_t(PN) * g.nblk;   // rows alone: no column pass
        team_wake(s.view);
        team_run(s.view, bailey_forward_rank, &s);
        return;
    }
    if (p.streamed) {
        StreamRows call{ca, xs};
        run(0, xs.C, stream_row_grain, false, stream_rows, &call, worker);
    } else {
        xs.xp = base + l.transpose_at;
        run(0, xs.C / xs.tr, 1, false, xpose_fn, &xs, worker);
        ca.a = b; ca.an = xs.an; ca.natv = xs.natv; ca.xp = xs.xp; ca.xrs = xs.xrs; ca.xs = xs.xs; ca.xp_row0 = 0;
        run(0, xs.C, UR, false, rows_fn<8, 0>, &ca, worker);
    }
    if (!p.rows_stored) run(0, uint64_t(PN) * g.nblk, 8, true, acol_fn4<8>, &c, worker);
}
}  // namespace

// The short sides b[j] (p.bn limbs each, j < count) into storage[j] (middle_spectrum_bytes each); work as execute's
// (its worker spans); on the plan's ranks of team: Flat, the ranks claim whole (prime, side) forwards, count x PN of
// them (2026-11-01: count sides at once, the primes' rounds of one side no longer idle the team between them);
// Bailey, one side after the other.
void middle_forward(const ntt48_plan &p, const void *tables, void *const *storage, const core::limb *const *b,
                    unsigned count, void *work, team_view team) {
    Plan g{};
    SBN4_INVARIANT(storable(p) && geometry(p, g), "ntt48 stored spectrum: a middle plan or a linear Flat product");
    SBN4_INVARIANT(count >= 1 && count <= plan::ntt48_forward_max, "ntt48 stored spectra: 1 .. ntt48_forward_max sides");
    if (!p.flat) {
        for (unsigned j = 0; j < count; ++j)
            bailey_middle_forward(p, g, *static_cast<const Tables *>(tables), storage[j], b[j], work, team);
        return;
    }
    const layout l = work_layout(p, g);
    auto *base = static_cast<uint8_t *>(work);
    MiddleForward m{&g, static_cast<const Tables *>(tables), {}, p.bn, {}, count, base + l.worker_at, l.per_worker, {}};
    for (unsigned j = 0; j < count; ++j) m.b[j] = b[j], m.planes[j] = const_cast<uint8_t *>(middle_planes(storage[j]));
    const unsigned fw = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    if (fw > 1) {
        team_run(team_part(team, 0, fw), middle_forward_rank, &m);
        return;
    }
    frame f(base + l.worker_at, l.per_worker);
    for (unsigned j = 0; j < count; ++j)
        for (unsigned q = 0; q < PN; ++q) {
            frame_scope s(f);
            middle_forward_prime(m, j, q, f);
        }
}

// The two-term dot (v3's MAC2): per prime flat_product_fn<3> with both stored spectra in the a slots (packed, as
// middle_forward stores them) and a0, a1 decoded in the b slots, the two pointwise products summed, one inverse; then
// the emit (a ring's carry out of 2^(64c) wrapped); on a team (2026-11-01, the GCD's top levels) the ranks claim the
// primes' products, then the emit's chunks.
namespace {
// A dot's execution state: its products' context (the pool's planes, the tail cleared) and its emit's.
struct MacRun {
    Plan g{};
    layout l{};
    uint8_t *base = nullptr;
    FlatCtx c{};
    void (*product)(void *, uint64_t, uint64_t, int, scratch *) = nullptr;
    EmitCtx e{};
    EmitMap map;
    int tasks = 0;
};
void mac_setup_at(MacRun &m, const ntt48_plan &p, const Tables &t, core::limb *r, const core::limb *a0, const void *s0,
                  const core::limb *a1, const void *s1, uint8_t *pool, uint64_t *tail, uint64_t (*spill)[8], bool team) {
    SBN4_INVARIANT(p.mac && p.flat && !p.middle && geometry(p, m.g), "ntt48 mac: a Flat plan of two terms");
    const Plan &g = m.g;
    m.l = work_layout(p, g);
    std::memset(tail, 0, m.l.tail);
    uint8_t *planes[PN];
    for (unsigned k = 0; k < PN; ++k) planes[k] = pool + k * m.l.plane_pitch;
    FlatCtx &c = m.c;
    c.pl = &g; c.primes = t.primes; c.constants = t.flat;
    const void *stored[2] = {s0, s1};
    const core::limb *x[2] = {a0, a1};
    for (unsigned term = 0; term < 2; ++term) {
        const uint8_t *sp = middle_planes(stored[term]);
        for (unsigned k = 0; k < PN; ++k) c.cached[term][k] = reinterpret_cast<const V *>(sp + k * middle_spectrum_plane(g));
        c.packed_cache[term] = true;
        c.a[term] = nullptr; c.an[term] = p.bn; c.b[term] = x[term]; c.bn[term] = p.an;
        c.k[term] = t.k[term]; c.rec[term] = t.kr[term];
    }
    for (unsigned k = 0; k < PN; ++k) c.output[k] = planes[k];
    m.product = t.scaled ? flat_product_fn<3, true> : flat_product_fn<3, false>;
    EmitCtx &e = m.e;
    e.pl = &g; e.PS = t.primes; e.G = &t.garner; e.rp = r; e.tail = tail;
    e.spill = spill;
    e.och = team ? emit_och(g, p) : OCH;
    e.nch = int((g.ntp + e.och - 1) / e.och); e.EK = &t.emit.EK; e.RG = &t.emit.RG; e.reversed = 0; e.vlim = g.Zw;
    for (unsigned k = 0; k < PN; ++k) e.plane[k] = planes[k];
    e.map = &m.map;
    m.tasks = emit_tasks(m.map, g, e.nch, 0);
}
void mac_setup(MacRun &m, const ntt48_plan &p, const Tables &t, core::limb *r, const core::limb *a0, const void *s0,
               const core::limb *a1, const void *s1, void *work, bool team) {
    SBN4_INVARIANT(p.mac && p.flat && !p.middle && geometry(p, m.g), "ntt48 mac: a Flat plan of two terms");
    m.l = work_layout(p, m.g);
    m.base = static_cast<uint8_t *>(work);
    mac_setup_at(m, p, t, r, a0, s0, a1, s1, m.base + m.l.pool_at,
                 reinterpret_cast<uint64_t *>(m.base + m.l.tail_at),
                 m.l.spill ? reinterpret_cast<uint64_t (*)[8]>(m.base + m.l.spill_at) : nullptr, team);
}
struct MacBatchLayout {
    size_t pool_at[4], tail_at[4], spill_at[4];
    size_t worker_at, per_worker, total;
};
MacBatchLayout mac_batch_layout(const ntt48_plan &p, const Plan &g, unsigned ndots, unsigned extra_bufs) {
    const layout l = work_layout(p, g);
    const size_t width = p.width > 1 ? p.width : 1;
    const size_t transform = (2 + extra_bufs) * (g.M2 + 16) * 64;
    size_t pw = up(sbn4::algo::max(transform, size_t(PN) * (OCH / 8 + 3) * 64), 64);
    if (width > 1) pw = up(pw, 4096);
    MacBatchLayout bl{};
    bl.per_worker = pw;
    sizer w;
    for (unsigned d = 0; d < ndots; ++d) {
        w.take(l.pool, l.alignment); bl.pool_at[d] = w.at - l.pool;
        w.take(l.tail); bl.tail_at[d] = w.at - l.tail;
        w.take(l.spill); bl.spill_at[d] = w.at - l.spill;
    }
    w.take(pw * width, width > 1 ? 4096 : 64); bl.worker_at = w.at - pw * width;
    bl.total = w.ok ? up(w.at, 64) : 0;
    return bl;
}
void mac_join(MacRun &m, core::limb *r) {
    emit_join(m.e);
    if (m.g.ring_rn) fold_cyc(r, m.g.ring_rn, m.e.tail, m.g.nl - m.g.outcap);
}
unsigned mac_width(const ntt48_plan &p, team_view team) {
    return sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
}
void mac_team(MacRun &m, team_view team, unsigned fw) {
    FlatTeamRun s{};
    s.view = team_part(team, 0, fw);
    s.spans = m.base + m.l.worker_at;
    s.span = m.l.per_worker;
    s.c = &m.c;
    s.product = m.product;
    s.e = &m.e;
    s.tasks = uint64_t(m.tasks);
    team_run(s.view, flat_team_rank, &s);
}

// The stored sides' forwards and the first dot on them in one team region (2026-11-01): the forwards in claim order
// (the dot's two sides first, prime-major, then the others'), a flag per (side, prime) when stored; a free rank
// takes the dot's next prime product once both its sides' forwards of that prime are done, else the next forward;
// the forwards all claimed, the remaining products (each waiting for its sides); a barrier, the emit's chunks.
struct ForwardMacRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    const MiddleForward *m;
    uint8_t order[plan::ntt48_forward_max * PN][2];   // (side, prime) by claim
    uint64_t forwards;
    unsigned j0, j1;
    FlatCtx *c;
    void (*product)(void *, uint64_t, uint64_t, int, scratch *);
    EmitCtx *e;
    uint64_t tasks;
    TeamCounter next[3];   // claims: forwards, products, emit chunks
    std::atomic<uint32_t> stored[plan::ntt48_forward_max][PN];
};
void forward_mac_rank(void *ptr, unsigned w, unsigned) {
    auto &s = *static_cast<ForwardMacRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    auto ready = [&](uint64_t q) {
        return s.stored[s.j0][q].load(std::memory_order_acquire) && s.stored[s.j1][q].load(std::memory_order_acquire);
    };
    auto product = [&](uint64_t q) {
        frame_scope m(f);
        s.product(s.c, q, q + 1, int(w), &f);
    };
    NTT48_STAMP(w, 0);
    for (;;) {
        uint64_t q = s.next[1].v.load(std::memory_order_relaxed);
        if (q < PN && ready(q)) {
            if (s.next[1].v.compare_exchange_weak(q, q + 1, std::memory_order_relaxed)) product(q);
            continue;
        }
        const uint64_t i = claim(s.next[0], 1);
        if (i >= s.forwards) break;
        {
            frame_scope m(f);
            middle_forward_prime(*s.m, s.order[i][0], s.order[i][1], f);
        }
        _mm_sfence();
        s.stored[s.order[i][0]][s.order[i][1]].store(1, std::memory_order_release);
    }
    for (uint64_t q = claim(s.next[1], 1); q < PN; q = claim(s.next[1], 1)) {
        for (unsigned k = 0; !ready(q); ++k) {   // the backoff of team::wait_at_least
            if (k >= 4096) _mm_pause();
            if (k >= (1u << 20)) team::yield();
        }
        product(q);
    }
    NTT48_STAMP(w, 1);
    team_barrier(s.view, w);
    NTT48_STAMP(w, 4);
    for (uint64_t i = claim(s.next[2], 1); i < s.tasks; i = claim(s.next[2], 1)) {
        frame_scope m(f);
        emit_fn<8>(s.e, int(i), int(w), &f);
    }
    NTT48_STAMP(w, 5);
}
}  // namespace

void bailey_mac(const ntt48_plan &p, const Plan &g, const Tables &t, core::limb *r, const core::limb *a0,
                const void *s0, const core::limb *a1, const void *s1, void *work, team_view team) {
    SBN4_INVARIANT(p.mac && !p.flat && !p.middle && p.streamed && p.fused,
                   "ntt48 bailey_mac: a streamed fused Bailey MAC2 plan");
    const layout l = work_layout(p, g);
    auto *base = static_cast<uint8_t *>(work);
    uint8_t *pool = base + l.pool_at;
    auto *tail = reinterpret_cast<uint64_t *>(base + l.tail_at);
    uint8_t *journal = base + l.journal_at;
    std::memset(tail, 0, l.tail);
    if (journal) std::memset(journal, 0, l.journal);
    uint8_t *fp[PN], *fp1[PN], *spares[PN]{};
    for (unsigned k = 0; k < PN; ++k) {
        fp[k] = pool + k * l.plane_pitch;
        fp1[k] = pool + (PN + k) * l.plane_pitch;
    }
    for (unsigned k = 0; k < l.prime_batch; ++k) spares[k] = pool + (2 * PN + k) * l.plane_pitch;
    const uint8_t *sp0 = bailey_planes(s0, l), *sp1 = bailey_planes(s1, l);
    CcxGate gates[4]{};
    Ctx c{};
    c.codec_mode = p.codec_mode; c.pl = &g; c.PS = t.primes; c.gates = gates; c.smalltw = 1;
    c.hbs = g.bstride; c.obs = g.bstride_o; c.rpf = 4; c.ipf = 2; c.tpf = 2;
    c.nts = g.plane_bytes >= (size_t(1) << 20);
    c.prm = 1; c.rms = padded_row_stride(g.lbw * SLOT, 1);
    c.frontier[0] = 1; c.frontier[1] = 1;
    for (unsigned term = 0; term < 2; ++term) { c.leaf_k[term] = t.k[term]; c.leaf_rec[term] = t.kr[term]; }
    const unsigned width = sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, team.t ? team.width : 1);
    if (width > 1) {
        const size_t threshold = width > 8 ? 0 : width > 4 ? size_t(2) << 20 : size_t(1) << 20;
        c.nts = g.plane_bytes >= threshold;
    }
    c.dsc = nullptr; c.reversed = 0; c.Zv = g.Zv;
    for (unsigned k = 0; k < PN; ++k) {
        c.hp[k] = sp0 + k * l.plane_pitch;
        c.hp1[k] = sp1 + k * l.plane_pitch;
        c.fp[k] = fp[k];
        c.fp1[k] = fp1[k];
        c.op[k] = nullptr;
    }
    auto tile = t.scaled ? block_fn4<8, 0, 0, 2, true> : block_fn4<8, 0, 0, 2, false>;
    FuseCtx f{};
    f.c = &c; f.EK = &t.emit.EK; f.rp = r; f.tail = tail; f.nts = g.outcap * 8 >= (size_t(1) << 20);
    f.prefix = 0; f.jrn = journal;
    if (width > 1) {
        for (unsigned k = 0; k < PN; ++k) c.op[k] = k >= 2 ? fp[k - 2] : spares[k];
        TeamRun s{};
        s.view = team_part(team, 0, width);
        s.spans = base + l.worker_at;
        s.span = l.per_worker;
        s.operands = 2;
        s.rows[0] = StreamRows{c, transpose_shape(g, p.an)};
        s.rows[0].shape.a = a0;
        Ctx c1 = c;
        for (unsigned k = 0; k < PN; ++k) c1.fp[k] = fp1[k];
        s.rows[1] = StreamRows{c1, transpose_shape(g, p.an)};
        s.rows[1].shape.a = a1;
        s.strips = g.C / stream_row_grain;
        s.c = &c;
        s.tile = tile;
        s.nbi = (g.nblk + 7) & ~size_t(7);
        s.tile_grain = 8;
        s.core_ranks = width;
        f.W = int(sbn4::algo::min<size_t>(width, g.C / fuse_row_grain(g.T)));
        s.f = &f;
        team_run(s.view, team_rank, &s);
    } else {
        frame worker(base + l.worker_at, l.per_worker);
        StreamRows r0{c, transpose_shape(g, p.an)};
        r0.shape.a = a0;
        run(0, g.C, stream_row_grain, false, stream_rows, &r0, worker);
        Ctx c1 = c;
        for (unsigned k = 0; k < PN; ++k) c1.fp[k] = fp1[k];
        StreamRows r1{c1, transpose_shape(g, p.an)};
        r1.shape.a = a1;
        run(0, g.C, stream_row_grain, false, stream_rows, &r1, worker);
        uint8_t *spare[PN]{};
        for (unsigned k = 0; k < l.prime_batch; ++k) spare[k] = spares[k];
        const size_t nbi = (g.nblk + 7) & ~size_t(7);
        for (unsigned first = 0; first < PN; first += unsigned(l.prime_batch)) {
            const unsigned count = first + l.prime_batch <= PN ? unsigned(l.prime_batch) : PN - first;
            for (unsigned k = 0; k < count; ++k) c.op[first + k] = spare[k];
            run(first * nbi, (first + count) * nbi, 8, true, tile, &c, worker);
            for (unsigned k = 0; k < count; ++k) spare[k] = fp[first + k];
        }
        f.W = 1;
        run(0, 1, 1, false, irowemit_fn<8>, &f, worker);
    }
    fuse_join(f, g);
    if (g.ring_rn) fold_cyc(r, g.ring_rn, tail, g.nl - g.outcap);
}

void mac(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a0, const void *s0,
         const core::limb *a1, const void *s1, void *work, team_view team) {
    if (!p.flat) {
        Plan g{};
        SBN4_INVARIANT(geometry(p, g), "ntt48 bailey_mac: geometry replay");
        bailey_mac(p, g, *static_cast<const Tables *>(tables), r, a0, s0, a1, s1, work, team);
        return;
    }
    const unsigned fw = mac_width(p, team);
    MacRun m;
    mac_setup(m, p, *static_cast<const Tables *>(tables), r, a0, s0, a1, s1, work, fw > 1);
    if (fw > 1) {
        mac_team(m, team, fw);
    } else {
        frame worker(m.base + m.l.worker_at, m.l.per_worker);
        run(0, PN, 1, false, m.product, &m.c, worker);
        auto emit = [](void *ctx, uint64_t lo, uint64_t hi, int w, frame *f) {
            for (uint64_t i = lo; i < hi; ++i) { frame_scope s(*f); emit_fn<8>(ctx, int(i), w, f); }
        };
        run(0, uint64_t(m.tasks), 1, false, emit, &m.e, worker);
    }
    mac_join(m, r);
}

// middle_forward of the count sides, then mac(r, a0, storage[j0], a1, storage[j1]) (the same results); on a team in
// one region (ForwardMacRun).
void forward_mac(const ntt48_plan &p, const void *tables, void *const *storage, const core::limb *const *b,
                 unsigned count, core::limb *r, const core::limb *a0, unsigned j0, const core::limb *a1, unsigned j1,
                 void *work, team_view team) {
    if (!p.flat) {
        SBN4_INVARIANT(j0 < count && j1 < count, "ntt48 forward_mac: the dot's sides among the forwarded");
        middle_forward(p, tables, storage, b, count, work, team);
        mac(p, tables, r, a0, storage[j0], a1, storage[j1], work, team);
        return;
    }
    const unsigned fw = mac_width(p, team);
    SBN4_INVARIANT(j0 < count && j1 < count, "ntt48 forward_mac: the dot's sides among the forwarded");
    if (fw <= 1) {
        middle_forward(p, tables, storage, b, count, work, team);
        return mac(p, tables, r, a0, storage[j0], a1, storage[j1], work, team);
    }
    SBN4_INVARIANT(count >= 1 && count <= plan::ntt48_forward_max, "ntt48 stored spectra: 1 .. ntt48_forward_max sides");
    const auto &t = *static_cast<const Tables *>(tables);
    MacRun m;
    mac_setup(m, p, t, r, a0, storage[j0], a1, storage[j1], work, true);
    SBN4_INVARIANT(storable(p), "ntt48 stored spectrum: a linear Flat product");
    MiddleForward fwd{&m.g, &t, {}, p.bn, {}, count, m.base + m.l.worker_at, m.l.per_worker, {}};
    for (unsigned j = 0; j < count; ++j) fwd.b[j] = b[j], fwd.planes[j] = const_cast<uint8_t *>(middle_planes(storage[j]));
    ForwardMacRun s{};
    s.view = team_part(team, 0, fw);
    s.spans = m.base + m.l.worker_at;
    s.span = m.l.per_worker;
    s.m = &fwd;
    unsigned n = 0;
    for (unsigned q = 0; q < PN; ++q) {
        s.order[n][0] = uint8_t(j0), s.order[n++][1] = uint8_t(q);
        if (j1 != j0) s.order[n][0] = uint8_t(j1), s.order[n++][1] = uint8_t(q);
    }
    for (unsigned q = 0; q < PN; ++q)
        for (unsigned j = 0; j < count; ++j)
            if (j != j0 && j != j1) s.order[n][0] = uint8_t(j), s.order[n++][1] = uint8_t(q);
    s.forwards = n;
    s.j0 = j0, s.j1 = j1;
    s.c = &m.c;
    s.product = m.product;
    s.e = &m.e;
    s.tasks = uint64_t(m.tasks);
    team_run(s.view, forward_mac_rank, &s);
    mac_join(m, r);
}

// Batched work bytes for forward_mac2 (ndots=2, extra_bufs=0 on team; p.work_bytes on 1 rank) and
// mac_mat (ndots=4 on team / 2 on 1 rank, extra_bufs=1).
size_t mac_batch_work_bytes(const ntt48_plan &p, unsigned ndots, unsigned extra_bufs) {
    Plan g{};
    if (!p.mac || p.middle || !geometry(p, g)) return 0;
    if (!p.flat) return p.work_bytes;
    if (p.width <= 1 && extra_bufs == 0) return p.work_bytes;
    const unsigned slots = p.width > 1 ? ndots : sbn4::algo::min(ndots, 2u);
    return mac_batch_layout(p, g, slots, extra_bufs).total;
}

namespace {
// Two stored sides + two independent MAC2 dots in one team region across up to 16 ranks.
struct ForwardMac2Run {
    team_view view;
    uint8_t *spans;
    size_t span;
    const MiddleForward *m;
    uint8_t order[2 * PN][2];
    uint64_t forwards;
    FlatCtx *c[2];
    void (*product)(void *, uint64_t, uint64_t, int, scratch *);
    EmitCtx *e[2];
    uint64_t tasks;
    TeamCounter next[3];   // forwards (2*PN), products (2*PN), emit chunks (2*tasks)
    std::atomic<uint32_t> stored[2][PN];
};
void forward_mac2_rank(void *ptr, unsigned w, unsigned) {
    auto &s = *static_cast<ForwardMac2Run *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    auto ready = [&](uint64_t q) {
        return s.stored[0][q].load(std::memory_order_acquire) && s.stored[1][q].load(std::memory_order_acquire);
    };
    auto product = [&](uint64_t id) {
        const unsigned dot = unsigned(id & 1);
        const uint64_t q = id >> 1;
        frame_scope m(f);
        s.product(s.c[dot], q, q + 1, int(w), &f);
    };
    for (;;) {
        uint64_t id = s.next[1].v.load(std::memory_order_relaxed);
        if (id < 2 * PN && ready(id >> 1)) {
            if (s.next[1].v.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) product(id);
            continue;
        }
        const uint64_t i = claim(s.next[0], 1);
        if (i >= s.forwards) break;
        {
            frame_scope m(f);
            middle_forward_prime(*s.m, s.order[i][0], s.order[i][1], f);
        }
        _mm_sfence();
        s.stored[s.order[i][0]][s.order[i][1]].store(1, std::memory_order_release);
    }
    for (uint64_t id = claim(s.next[1], 1); id < 2 * PN; id = claim(s.next[1], 1)) {
        const uint64_t q = id >> 1;
        for (unsigned k = 0; !ready(q); ++k) {
            if (k >= 4096) _mm_pause();
            if (k >= (1u << 20)) team::yield();
        }
        product(id);
    }
    team_barrier(s.view, w);
    const uint64_t total_emit = 2 * s.tasks;
    for (uint64_t i = claim(s.next[2], 1); i < total_emit; i = claim(s.next[2], 1)) {
        const unsigned dot = unsigned(i / s.tasks);
        const int ci = int(i % s.tasks);
        frame_scope m(f);
        emit_fn<8>(s.e[dot], ci, int(w), &f);
    }
}

// 2x2 matrix composition (4 stored sides + 2 fused rows x PN primes -> 4 outputs) in one team region across up to 16 ranks.
struct MacMatRun {
    team_view view;
    uint8_t *spans;
    size_t span;
    const MiddleForward *m;
    uint8_t order[4 * PN][2];
    uint64_t forwards;
    FlatCtx *c[4];
    void (*row_fn)(const FlatCtx &, const FlatCtx &, unsigned, int, frame *);
    EmitCtx *e[4];
    uint64_t tasks;
    TeamCounter next[3];   // forwards (4*PN), row-prime tasks (2*PN), emit chunks (4*tasks)
    std::atomic<uint32_t> stored[4][PN];
};
void mac_mat_rank(void *ptr, unsigned w, unsigned) {
    auto &s = *static_cast<MacMatRun *>(ptr);
    frame f(s.spans + size_t(w) * s.span, s.span);
    auto ready = [&](uint64_t q) {
        return s.stored[0][q].load(std::memory_order_acquire) && s.stored[1][q].load(std::memory_order_acquire) &&
               s.stored[2][q].load(std::memory_order_acquire) && s.stored[3][q].load(std::memory_order_acquire);
    };
    auto run_row = [&](uint64_t id) {
        const unsigned row = unsigned(id & 1);
        const unsigned q = unsigned(id >> 1);
        frame_scope m(f);
        s.row_fn(*s.c[2 * row], *s.c[2 * row + 1], q, int(w), &f);
    };
    for (;;) {
        uint64_t id = s.next[1].v.load(std::memory_order_relaxed);
        if (id < 2 * PN && ready(id >> 1)) {
            if (s.next[1].v.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) run_row(id);
            continue;
        }
        const uint64_t i = claim(s.next[0], 1);
        if (i >= s.forwards) break;
        {
            frame_scope m(f);
            middle_forward_prime(*s.m, s.order[i][0], s.order[i][1], f);
        }
        _mm_sfence();
        s.stored[s.order[i][0]][s.order[i][1]].store(1, std::memory_order_release);
    }
    for (uint64_t id = claim(s.next[1], 1); id < 2 * PN; id = claim(s.next[1], 1)) {
        const uint64_t q = id >> 1;
        for (unsigned k = 0; !ready(q); ++k) {
            if (k >= 4096) _mm_pause();
            if (k >= (1u << 20)) team::yield();
        }
        run_row(id);
    }
    team_barrier(s.view, w);
    const uint64_t total_emit = 4 * s.tasks;
    for (uint64_t i = claim(s.next[2], 1); i < total_emit; i = claim(s.next[2], 1)) {
        const unsigned d = unsigned(i / s.tasks);
        const int ci = int(i % s.tasks);
        frame_scope m(f);
        emit_fn<8>(s.e[d], ci, int(w), &f);
    }
}
}  // namespace

void forward_mac2(const ntt48_plan &p, const void *tables, void *const storage[2], const core::limb *const b[2],
                  core::limb *r0, const core::limb *x00, unsigned j00, const core::limb *x01, unsigned j01,
                  core::limb *r1, const core::limb *x10, unsigned j10, const core::limb *x11, unsigned j11,
                  void *work, team_view team) {
    SBN4_INVARIANT(j00 < 2 && j01 < 2 && j10 < 2 && j11 < 2, "ntt48 forward_mac2: side indices in [0, 2)");
    if (!p.flat) {
        Plan g{};
        SBN4_INVARIANT(geometry(p, g), "ntt48 bailey_forward_mac2: geometry replay");
        const auto &t = *static_cast<const Tables *>(tables);
        middle_forward(p, tables, storage, b, 2, work, team);
        bailey_mac(p, g, t, r0, x00, storage[j00], x01, storage[j01], work, team);
        bailey_mac(p, g, t, r1, x10, storage[j10], x11, storage[j11], work, team);
        return;
    }
    const unsigned fw = mac_width(p, team);
    if (fw <= 1) {
        middle_forward(p, tables, storage, b, 2, work, team);
        mac(p, tables, r0, x00, storage[j00], x01, storage[j01], work, team);
        mac(p, tables, r1, x10, storage[j10], x11, storage[j11], work, team);
        return;
    }
    const auto &t = *static_cast<const Tables *>(tables);
    Plan g{};
    SBN4_INVARIANT(p.mac && p.flat && !p.middle && geometry(p, g), "ntt48 forward_mac2: a Flat MAC2 plan");
    const MacBatchLayout bl = mac_batch_layout(p, g, 2, 0);
    const layout l = work_layout(p, g);
    auto *base = static_cast<uint8_t *>(work);
    MacRun m[2];
    mac_setup_at(m[0], p, t, r0, x00, storage[j00], x01, storage[j01], base + bl.pool_at[0],
                 reinterpret_cast<uint64_t *>(base + bl.tail_at[0]),
                 l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + bl.spill_at[0]) : nullptr, true);
    mac_setup_at(m[1], p, t, r1, x10, storage[j10], x11, storage[j11], base + bl.pool_at[1],
                 reinterpret_cast<uint64_t *>(base + bl.tail_at[1]),
                 l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + bl.spill_at[1]) : nullptr, true);
    MiddleForward fwd{&m[0].g, &t, {}, p.bn, {}, 2, base + bl.worker_at, bl.per_worker, {}};
    for (unsigned j = 0; j < 2; ++j) fwd.b[j] = b[j], fwd.planes[j] = const_cast<uint8_t *>(middle_planes(storage[j]));
    ForwardMac2Run s{};
    s.view = team_part(team, 0, fw);
    s.spans = base + bl.worker_at;
    s.span = bl.per_worker;
    s.m = &fwd;
    unsigned n = 0;
    for (unsigned q = 0; q < PN; ++q) {
        s.order[n][0] = 0, s.order[n++][1] = uint8_t(q);
        s.order[n][0] = 1, s.order[n++][1] = uint8_t(q);
    }
    s.forwards = n;
    s.c[0] = &m[0].c; s.c[1] = &m[1].c;
    s.product = m[0].product;
    s.e[0] = &m[0].e; s.e[1] = &m[1].e;
    s.tasks = uint64_t(m[0].tasks);
    team_run(s.view, forward_mac2_rank, &s);
    mac_join(m[0], r0);
    mac_join(m[1], r1);
}

void mac_mat(const ntt48_plan &p, const void *tables, void *const s1[4], const core::limb *const b[4],
             const core::limb *const a[4], core::limb *const r[4], void *work, team_view team) {
    if (!p.flat) {
        Plan g{};
        SBN4_INVARIANT(geometry(p, g), "ntt48 bailey_mac_mat: geometry replay");
        const auto &t = *static_cast<const Tables *>(tables);
        middle_forward(p, tables, s1, b, 4, work, team);
        for (unsigned row = 0; row < 2; ++row)
            for (unsigned col = 0; col < 2; ++col)
                bailey_mac(p, g, t, r[2 * row + col], a[2 * row], s1[col], a[2 * row + 1], s1[2 + col], work, team);
        return;
    }
    const unsigned fw = mac_width(p, team);
    const auto &t = *static_cast<const Tables *>(tables);
    Plan g{};
    SBN4_INVARIANT(p.mac && p.flat && !p.middle && geometry(p, g), "ntt48 mac_mat: a Flat MAC2 plan");
    auto row_fn = t.scaled ? flat_mac_row_prime<true> : flat_mac_row_prime<false>;
    auto *base = static_cast<uint8_t *>(work);
    const layout l = work_layout(p, g);
    if (fw <= 1) {
        const MacBatchLayout bl = mac_batch_layout(p, g, 2, 1);
        frame worker(base + bl.worker_at, bl.per_worker);
        MiddleForward fwd{&g, &t, {}, p.bn, {}, 4, base + bl.worker_at, bl.per_worker, {}};
        for (unsigned j = 0; j < 4; ++j) fwd.b[j] = b[j], fwd.planes[j] = const_cast<uint8_t *>(middle_planes(s1[j]));
        for (unsigned j = 0; j < 4; ++j)
            for (unsigned q = 0; q < PN; ++q) { frame_scope sc(worker); middle_forward_prime(fwd, j, q, worker); }
        for (unsigned row = 0; row < 2; ++row) {
            MacRun m[2];
            mac_setup_at(m[0], p, t, r[2 * row], a[2 * row], s1[0], a[2 * row + 1], s1[2], base + bl.pool_at[0],
                         reinterpret_cast<uint64_t *>(base + bl.tail_at[0]),
                         l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + bl.spill_at[0]) : nullptr, false);
            mac_setup_at(m[1], p, t, r[2 * row + 1], a[2 * row], s1[1], a[2 * row + 1], s1[3], base + bl.pool_at[1],
                         reinterpret_cast<uint64_t *>(base + bl.tail_at[1]),
                         l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + bl.spill_at[1]) : nullptr, false);
            for (unsigned q = 0; q < PN; ++q) { frame_scope sc(worker); row_fn(m[0].c, m[1].c, q, 0, &worker); }
            for (unsigned col = 0; col < 2; ++col) {
                for (int ci = 0; ci < m[col].tasks; ++ci) { frame_scope sc(worker); emit_fn<8>(&m[col].e, ci, 0, &worker); }
                mac_join(m[col], r[2 * row + col]);
            }
        }
        return;
    }
    const MacBatchLayout bl = mac_batch_layout(p, g, 4, 1);
    MacRun m[4];
    for (unsigned row = 0; row < 2; ++row) {
        mac_setup_at(m[2 * row], p, t, r[2 * row], a[2 * row], s1[0], a[2 * row + 1], s1[2], base + bl.pool_at[2 * row],
                     reinterpret_cast<uint64_t *>(base + bl.tail_at[2 * row]),
                     l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + bl.spill_at[2 * row]) : nullptr, true);
        mac_setup_at(m[2 * row + 1], p, t, r[2 * row + 1], a[2 * row], s1[1], a[2 * row + 1], s1[3],
                     base + bl.pool_at[2 * row + 1], reinterpret_cast<uint64_t *>(base + bl.tail_at[2 * row + 1]),
                     l.spill ? reinterpret_cast<uint64_t (*)[8]>(base + bl.spill_at[2 * row + 1]) : nullptr, true);
    }
    MiddleForward fwd{&m[0].g, &t, {}, p.bn, {}, 4, base + bl.worker_at, bl.per_worker, {}};
    for (unsigned j = 0; j < 4; ++j) fwd.b[j] = b[j], fwd.planes[j] = const_cast<uint8_t *>(middle_planes(s1[j]));
    MacMatRun s{};
    s.view = team_part(team, 0, fw);
    s.spans = base + bl.worker_at;
    s.span = bl.per_worker;
    s.m = &fwd;
    unsigned n = 0;
    for (unsigned q = 0; q < PN; ++q)
        for (unsigned j = 0; j < 4; ++j) s.order[n][0] = uint8_t(j), s.order[n++][1] = uint8_t(q);
    s.forwards = n;
    for (unsigned d = 0; d < 4; ++d) s.c[d] = &m[d].c, s.e[d] = &m[d].e;
    s.row_fn = row_fn;
    s.tasks = uint64_t(m[0].tasks);
    team_run(s.view, mac_mat_rank, &s);
    for (unsigned d = 0; d < 4; ++d) mac_join(m[d], r[d]);
}

}  // namespace sbn4::ntt48::SBN4_P48_NS
