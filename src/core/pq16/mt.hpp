// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 products on a team (bench/runs/2026-10-22_mt/PLAN.md P1-0 .. P2): the serial floating-point graph cut into
// phases separated by team barriers. Only the order of independent butterflies and where tiles are stored change,
// so the spectra and the product are bit-identical to the serial path (pq16_mt_check compares them phase by phase).
//
// It covers the wide-codec CT shapes (vx_multiply<B,S>, e.g. ct-16b-M1) with radix M = 1, and M = 3, 5, 7 where
// the branch plan is the classic one (pq16_odd_plan_of: lg n >= 14). With M = 1, after the input pass (decode + the
// radix-4 stem) the four quarters of the branch are independent transforms; one more radix-8 level (stage 0, length
// n/4) cuts them into 32 sub-blocks of H = n/32 points (Q = n/256 tiles of 8 points). With M > 1 the input is the
// radix-M PFA butterfly into M branches of n points; each branch then runs the same radix-4 level (a pass of its own)
// and stage 0. The PQ mirror pairs group gl with 3 g0 - 1 - gl inside each octave [g0, 2 g0) of the group index
// (engine.hpp pq16_pw_rng), so the units closed under it are the head unit (blocks 0 and 1, with the head groups and
// every octave below 2 H / 64 groups) and the pairs {a + i, 2a - 1 - i} of each block octave [a, 2a), a = 2, 4, 8, 16:
// 16 units of two blocks in branch 0. The cross pointwise of branches b and M - b pairs group gl with n/64 - 1 - gl
// (ct.hpp ct_pointwise): units {(b, k), (M - b, 31 - k)}, 32 per pair. A rank takes whole units: their forward suffix
// (both operands), the pointwise product with the inverse leaves, and the inverse suffix, with no barrier in between.
//
// Modes (vx_mt_plan):
//  - rows (the default where the geometry allows): the stage-0 items t of a quarter are split over the ranks in
//    runs [t0, t1) of L = Q / T tiles, the same runs in every (quarter, eighth). Rank r works through its runs in
//    chunks of C tiles: it decodes the input of a chunk and runs stage 0 on it; after the units, it runs the inverse
//    stage 0 of a chunk and packs the chunk's output. Short runs (L <= 16) go through a compact staging block between
//    the two steps: the runs of one rank sit at power-of-two strides in the spectra (eighths n/32 points apart), so
//    short ones all fall into a few L1 sets (IPC 1.35 against 7 serial, ~2 L1 misses per line of data at width 8,
//    n 16384); longer runs stream in place (M > 1: staged up to L = 8). Only the units exchange data. The emit is
//    parallel (P1b): each run of a front (M = 1: the quarters, runs by eighth; M > 1: the M residues, runs by quarter
//    and eighth) is packed from a zero carry chain into rank-own logical limbs and summarized (segcarry.hpp); after a
//    barrier every rank chains the transfers and repairs its own runs, and after the region the caller closes the
//    fronts. (Row buffers per rank, the first form of this mode, cost a gather copy in the units and stores into lines
//    other cores had read; claude/README.md.)
//  - quarters (M = 1, width 2 only): the units are the quarters {Q0, Q1} (head) and {Q2, Q3}; no stage-0 split.
//  - shared (M = 1, fallback for small branches): the stage-0 split in place in the spectrum.
// Phases: input (+ stage 0) | stage 0 (shared) | units | inverse stage 0 (+ the emit part) | the repairs (rows); then
// the caller's emit after the region (rows: the front closure; else the serial emit). The linear product and the minus
// ring (cyclic) share the split.
#pragma once
#include "core/pq16/segcarry.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>

#ifdef SBN4_MT_PROFILE
extern "C" {
extern uint64_t sbn4_mt_stamp[64][16];
extern int sbn4_mt_mode;  // 0 automatic, else force a mode (1 quarters, 2 shared, 3 rows) where it applies
extern int sbn4_mt_staged;  // rows: 0 automatic, 1 in place, 2 staged
extern int sbn4_mt_chunk;   // rows in place: tiles per chunk (0 automatic)
}
#define MT_STAMP(rank, k) (sbn4_mt_stamp[rank][k] = __rdtsc())
#else
#define MT_STAMP(rank, k) ((void)0)
#endif

namespace sbn4::core::pq16 {

enum class mt_mode : uint8_t { none = 0, quarters = 1, shared = 2, rows = 3 };

struct mt_unit {
    uint32_t blk[2];          // sub-blocks of H points (branch b's block k: 32 b + k)
    uint32_t base, gl0, gl1;  // pointwise: octave base (points) and the gl range; base 0 = the head unit
    uint32_t head_groups;     // head unit: the groups [0, head_groups) it covers
    uint32_t pair;            // 0: branch 0's mirror pointwise; b: the cross pointwise of branches b and M - b
};

// Rows mode: the logical limbs of the parallel emit (N B / 32 limbs in all, B <= 20, one page-aligned share per rank),
// each rank's staging tiles (M = 1: C = 8 tiles of every (quarter, eighth), 32 KiB; M > 1: C = 4 tiles of every
// (branch, quarter, eighth), 16 KiB a branch), its segment summaries, transfers and chains (32 M of each), and their
// scratch bytes. The logical limbs sit in the second spectrum D where the product has one of its own (two operands:
// no phase reads D after the units' barrier, and the emit writes them after it) and it holds them; else their own
// take (`logical`; the forward alone emits nothing and takes none).
inline constexpr size_t mt_logical_limbs(unsigned N, unsigned T) { return (size_t(N) * 20 / 32 / T + 511) / 512 * 512; }
inline constexpr bool mt_logical_in_d_fits(unsigned N, unsigned T) {
    return 8 * size_t(T) * mt_logical_limbs(N, T) + 4096 <= 16 * size_t(N);   // D's 2N doubles from its first page
}
inline constexpr size_t mt_stage_doubles(unsigned M) { return M == 1 ? 32 * 8 * 16 : size_t(M) * 32 * 4 * 16; }
inline constexpr size_t mt_rank_segments(unsigned N, unsigned n) { return 32 * size_t(N / n); }
inline constexpr size_t mt_rows_bytes(unsigned N, unsigned n, unsigned T, bool logical = true) {
    return 8 * size_t(T) * ((logical ? mt_logical_limbs(N, T) : 0) + mt_stage_doubles(N / n)) +
           size_t(T) * mt_rank_segments(N, n) *
               (sizeof(segcarry::segment) + sizeof(segcarry::transfer) + sizeof(q_chain)) +
           4 * 4096;  // the alignment of the two page-aligned and three line-aligned takes (< 2 pages + 192 bytes), and
                      // a page vx_mt_setup does not require (the serial quote's own slack may fall short of it)
}

template <unsigned B, bool S> struct vx_mt {
    const CtTables *t = nullptr;
    const pq16_plan *pl = nullptr;
    pq16_shape sh{};
    uint64_t *r = nullptr;
    const uint64_t *a = nullptr, *b = nullptr;
    size_t an = 0, bn = 0;
    bool square = false, cyclic = false;
    // stored spectra (docs/design/spectrum.md): skip_d, D is given (a square's, or b's stored spectrum) and not
    // transformed; fwd_only, only b's forward into D (A unused), no pointwise, inverse or emit
    bool skip_d = false, fwd_only = false;
    double *A = nullptr, *D = nullptr;  // the spectra (natural layout)
    uint64_t *tail = nullptr;
    alignas(64) uint64_t tail_a[16], tail_b[16];
    uint32_t wrap_a = 0, wrap_b = 0;
    mt_mode mode = mt_mode::none;
    unsigned n = 0, M = 1, d = 0, H = 0, units = 0, Q = 0, L = 0;
    pq16_odd_plan op{};  // M > 1: the branch plan
    mt_unit unit[16 + 3 * 32];
    ::sbn4::team_view tm{};   // the ranks it runs on (width T)
    bool ok = false;
    // rows mode, the parallel emit (P1b): every rank packs its runs (front f, eighth e) into its own logical limbs
    // from a zero chain, summarizes each (segcarry.hpp) and stores the provisional limbs; after a barrier every rank
    // chains the transfers of all segments and repairs its own; after the region the caller closes the fronts as
    // vx_emit does.
    unsigned F = 4, R = 8;                  // fronts, runs (segments) per front and rank
    uint64_t *logical = nullptr;            // rank r's segments that reach past the product, at + r * logical_rank
    size_t logical_rank = 0;
    double *staging = nullptr;              // rank r's staging tiles at + r * mt_stage_doubles(M); null: in place
    unsigned C = 0;                         // tiles per chunk (vx_mt_setup)
    segcarry::segment *segs = nullptr;      // [rank F R + f R + run]
    segcarry::transfer *tr = nullptr;       // their transfers alone, read by every rank
    q_chain *chains = nullptr;              // the runs' chains while a rank packs them
    q_chain last[7];                        // front f's chain after its last segment (rank T - 1, the last run)
    segcarry::wide out[7];                  // front f's outgoing carry (rank 0)
    uint8_t tail_nonzero[8] = {};           // rank r found a nonzero limb of its own past the product in front F
};

// The d = 1 geometry (stage 0 split, 32 sub-blocks per branch) and its units.
template <unsigned B, bool S> static void vx_mt_units_d1(vx_mt<B, S> &c, unsigned T) {
    c.d = 1;
    c.H = c.n / 32;
    c.Q = c.n / 256;
    c.L = c.Q / T;
    const unsigned Gs = c.H / 64;
    c.units = 0;
    c.unit[c.units++] = {{0, 1}, 0, 0, 0, 2 * Gs, 0};
    for (unsigned a = 2; a <= 16; a *= 2)
        for (unsigned i = 0; i < a / 2; ++i)
            c.unit[c.units++] = {{a + i, 2 * a - 1 - i}, 64 * a * Gs, (a + i) * Gs, (a + i + 1) * Gs, 0, 0};
    for (unsigned b = 1; b <= c.M / 2; ++b)
        for (unsigned k = 0; k < 32; ++k)
            c.unit[c.units++] = {{32 * b + k, 32 * (c.M - b) + 31 - k}, 0, k * Gs, (k + 1) * Gs, 0, b};
}
// M > 1: rows only, where the branch plan is the classic one (its first two levels are the radix-4 pass and stage 0).
static inline bool vx_mt_classic(const pq16_odd_plan &op, const pq16_shape &sh, unsigned n) {
    return op.cnt >= 3 && op.radix[0] == 4 && op.radix[1] == 8 && op.len[1] == n / 4 && op.len[2] == n / 32 &&
           op.leaf == sh.leaf;
}
template <unsigned B, bool S> static mt_mode vx_mt_plan_m(vx_mt<B, S> &c, unsigned T, bool rows_room) {
    const unsigned n = c.n;
    c.op = pq16_odd_plan_of(n);
    const bool classic = vx_mt_classic(c.op, c.sh, n);
#ifdef SBN4_MT_PROFILE
    const bool width = T == 1 || T == 2 || T == 4 || T == 8;  // the rows phases on one rank (profiling only)
#else
    const bool width = T == 2 || T == 4 || T == 8;
#endif
    const bool rows = width && classic && (rows_room || T == 1) && n % (1024 * T) == 0 &&
                      n / 32 >= (c.op.leaf == 128 ? 128u : 64u);
    c.mode = rows ? mt_mode::rows : mt_mode::none;
    if (rows) vx_mt_units_d1(c, T);
    return c.mode;
}
// Whether vx_mt_plan below gives a branch n of radix M a split for width T (2, 4, 8) when the frame has the rows'
// room (pq16_team_scratch_bytes): from the shape alone, for a route that picks shapes for a team.
static inline bool vx_mt_splits(unsigned M, unsigned n, unsigned T) {
    if (T != 2 && T != 4 && T != 8) return false;
    const pq16_shape sh = pq16_shape_of(n);
    if (M == 1) return (sh.cnt >= 1 && n / 32 >= (sh.leaf == 128 ? 128u : 64u)) || (T == 2 && n >= 512);
    if (M != 3 && M != 5 && M != 7) return false;
    const pq16_odd_plan op = pq16_odd_plan_of(n);
    return vx_mt_classic(op, sh, n) && n % (1024 * T) == 0 && n / 32 >= (op.leaf == 128 ? 128u : 64u);
}
// The split for width T of a branch n of radix M (rows_room: the frame has room for the emit's logical limbs; want:
// a mode to take where it applies, for tests and profiles).
template <unsigned B, bool S> static mt_mode vx_mt_plan(vx_mt<B, S> &c, unsigned T, bool rows_room,
                                                       mt_mode want = mt_mode::none) {
    const unsigned n = c.n, G = n / 64;
    c.sh = pq16_shape_of(n);
    if (c.M > 1) return vx_mt_plan_m(c, T, rows_room);
    const bool d1 = c.sh.cnt >= 1 && n / 32 >= (c.sh.leaf == 128 ? 128u : 64u);
    const bool team = T == 2 || T == 4 || T == 8;
    const bool rows = team && d1 && rows_room && n % (1024 * T) == 0, quarters = T == 2 && n >= 512;
    // measured 2026-10-22 (claude/README.md, prepared tables, CCD1): rows wins from n 32768 at width 2 and from 8192
    // at 4 and 8; below, the quarters (2) and the shared stage-0 split (4, 8)
    mt_mode m = mt_mode::none;
    if (rows && n >= (T == 2 ? 32768u : 8192u)) m = mt_mode::rows;
    else if (quarters) m = mt_mode::quarters;
    else if (team && d1) m = mt_mode::shared;
#ifdef SBN4_MT_PROFILE
    else if (T == 1 && d1) m = mt_mode::shared;  // the d = 1 phases on one rank (profiling only)
    if (sbn4_mt_mode) want = mt_mode(sbn4_mt_mode);
#endif
    if (m != mt_mode::none && ((want == mt_mode::quarters && quarters) || (want == mt_mode::shared && d1) ||
                               (want == mt_mode::rows && rows)))
        m = want;
    c.mode = m;
    if (m == mt_mode::none) return m;
    if (m == mt_mode::quarters) {
        c.d = 0;
        c.H = n / 4;
        c.units = 2;
        c.unit[0] = {{0, 1}, 0, 0, 0, G / 2, 0};
        c.unit[1] = {{2, 3}, 64 * (G / 2), G / 2, G / 2 + G / 4, 0, 0};
        return m;
    }
    vx_mt_units_d1(c, T);
    return m;
}

// One radix-8 butterfly of stage 0 from tiles in[] to tiles out[] (pq16_r8_stage_rng's body, the same operations).
static inline void vx_mt_r8_item(const double *const in[8], double *const out[8], const double *twp, int twc, int inv) {
    qcv v[8];
    for (int i = 0; i < 8; ++i) v[i] = q_ld(in[i]);
    qcv W1, W1o, W2, W4;
    pq16_tw8_get(twp, twc, &W1, &W1o, &W2, &W4);
    if (inv) q_ibf8(v, W1, W1o, W2, W4);
    else q_bf8(v, W1, W1o, W2, W4);
    for (int i = 0; i < 8; ++i) q_st(out[i], v[i]);
}

// ---- rows mode ----
// Tile t (a stage-0 item) of (quarter q, eighth e) in the spectrum X (A or D).
template <unsigned B, bool S> static double *vx_mt_col(const vx_mt<B, S> &c, double *X, unsigned q, unsigned e,
                                                       unsigned t) {
    return X + 2 * (size_t(q) * (c.n / 4) + size_t(e) * (c.n / 32)) + 16 * size_t(t);
}
// Where rank `rank` keeps tile k of (quarter q, eighth e) of its chunk at tile tc between the input and stage 0, and
// between the inverse stage 0 and the emit: its staging block, or in place in the spectrum X.
template <unsigned B, bool S> static double *vx_mt_stg(const vx_mt<B, S> &c, unsigned rank, double *X, unsigned q,
                                                       unsigned e, unsigned tc, unsigned k) {
    if (!c.staging) return vx_mt_col(c, X, q, e, tc + k);
    return c.staging + size_t(rank) * mt_stage_doubles(1) + 16 * ((size_t(q) * 8 + e) * c.C + k);
}
// M > 1: rank `rank`'s staging tile k of branch b, run (quarter, eighth) of its chunk.
template <unsigned B, bool S> static double *vx_mt_stg_m(const vx_mt<B, S> &c, unsigned rank, unsigned b,
                                                         unsigned run, unsigned k) {
    return c.staging + size_t(rank) * mt_stage_doubles(c.M) + 16 * ((size_t(b) * 32 + run) * c.C + k);
}
template <unsigned B, bool S> static void vx_mt_rows_input_stage0(vx_mt<B, S> &c, unsigned rank, unsigned) {
    const unsigned eighth = c.n / 32, t0 = c.L * rank, t1 = t0 + c.L, C = c.C;
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    for (int x = c.skip_d ? 1 : 0; x < (c.fwd_only ? 1 : 2); ++x) {
        double *X = x ? c.A : c.D;
        const uint64_t *in = x ? c.a : c.b, *tail = x ? c.tail_a : c.tail_b;
        const size_t count = x ? c.an : c.bn;
        const uint32_t wrap = x ? c.wrap_a : c.wrap_b;
        for (unsigned tc = t0; tc < t1; tc += C) {
            for (unsigned e = 0; e < 8; ++e)
                for (unsigned k = 0; k < C; k += 4) {
                    const unsigned j = e * eighth + 8 * (tc + k);
                    double *const dst[4] = {vx_mt_stg(c, rank, X, 0, e, tc, k), vx_mt_stg(c, rank, X, 1, e, tc, k),
                                            vx_mt_stg(c, rank, X, 2, e, tc, k), vx_mt_stg(c, rank, X, 3, e, tc, k)};
                    vx_input_pair_to<B, S>(dst, in, count, tail, c.n, j, 0, *c.pl, wrap);
                    vx_input_pair_to<B, S>(dst, in, count, tail, c.n, j, 2, *c.pl, wrap);
                }
            for (unsigned q = 0; q < 4; ++q)
                for (unsigned k = 0; k < C; ++k) {
                    const double *pi[8];
                    double *po[8];
                    for (unsigned e = 0; e < 8; ++e)
                        pi[e] = vx_mt_stg(c, rank, X, q, e, tc, k), po[e] = vx_mt_col(c, X, q, e, tc + k);
                    vx_mt_r8_item(pi, po, tw + (tc + k) * tws, twc, 0);
                }
        }
    }
}
// The inverse stage 0 of rank `rank`'s runs into the spectrum layout at `to` (the gate's phase-by-phase check; the
// product runs it chunk by chunk into the staging block, vx_mt_rows_inverse_emit).
template <unsigned B, bool S> static void vx_mt_rows_istage0_to(vx_mt<B, S> &c, unsigned rank, double *to) {
    const unsigned t0 = c.L * rank, t1 = t0 + c.L;
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    for (unsigned q = 0; q < 4; ++q)
        for (unsigned t = t0; t < t1; ++t) {
            const double *pi[8];
            double *po[8];
            for (unsigned e = 0; e < 8; ++e) pi[e] = vx_mt_col(c, c.A, q, e, t), po[e] = vx_mt_col(c, to, q, e, t);
            vx_mt_r8_item(pi, po, tw + t * tws, twc, 1);
        }
}
// The front geometry of the emit (vx_emit's): M = 1 the four quarters, M > 1 the M residues of n points.
template <unsigned B, bool S> struct vx_mt_front_geometry {
    size_t size, limbs_front;
    unsigned terms;
};
template <unsigned B, bool S> static vx_mt_front_geometry<B, S> vx_mt_fronts(const vx_mt<B, S> &c) {
    const unsigned N = c.t->shape.nfull;
    return {c.cyclic ? size_t(N) * B / 32 : c.an + c.bn, size_t(c.M == 1 ? c.n / 4 : c.n) * B / 32,
            c.cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(c.an, c.bn) / B + 1)) : N};
}
// The first point of run `run` of a front (rank 0's part of it): M = 1 eighth e = run, M > 1 (quarter, eighth) =
// (run / 8, run % 8).
template <unsigned B, bool S> static size_t vx_mt_run_point(const vx_mt<B, S> &c, unsigned run) {
    return c.M == 1 ? size_t(run) * (c.n / 32) : size_t(run / 8) * (c.n / 4) + size_t(run % 8) * (c.n / 32);
}
static inline segcarry::wide vx_mt_trailing(const q_chain &ch) {
    uint64_t high;
    std::memcpy(&high, reinterpret_cast<const char *>(&ch.prev_hi) + 56, sizeof high);
    return segcarry::wide(high) + ch.cin;
}
// Store one repaired or provisional limb of the emit at its logical position: the product, the signed tail window
// past the product, or nowhere (vx_store's targets; the tail's shadow below `size` is never read).
static inline void vx_mt_put(const vx_target &t, size_t pos, uint64_t v) {
    if (pos < t.size) t.r[pos] = v;
    else if (t.tail && pos >= t.tail_base && pos < t.tail_end) t.tail[pos - t.tail_base] = v;
}
// Where rank `rank` packs the segment of front f, run `run`: straight into the product when all of it lies there,
// else into its logical limbs (stored by vx_mt_rows_store).
template <unsigned B, bool S> static uint64_t *vx_mt_seg_target(const vx_mt<B, S> &c, unsigned rank, unsigned f,
                                                                unsigned run, size_t limbs_front, size_t size) {
    const size_t seg_limbs = size_t(8 * c.L) * B / 32;
    const size_t start = f * limbs_front + (vx_mt_run_point(c, run) + 8 * size_t(c.L) * rank) * B / 32;
    if (start + seg_limbs <= size) return c.r + start;
    return c.logical + size_t(rank) * c.logical_rank + (size_t(f) * c.R + run) * seg_limbs;
}
// After rank `rank` packed every run: summarize each run (the segment), keep its transfer, store the provisional limbs
// of a segment packed into its logical limbs (the product, the tail window), keep the chain of each front's last run
// (rank T - 1).
template <unsigned B, bool S> static void vx_mt_rows_store(vx_mt<B, S> &c, unsigned rank, unsigned T,
                                                          const vx_fronts<B, S> &fr) {
    const auto g = vx_mt_fronts(c);
    const size_t seg_limbs = size_t(8 * c.L) * B / 32, base = size_t(rank) * c.F * c.R;
    for (unsigned f = 0; f < c.F; ++f)
        for (unsigned run = 0; run < c.R; ++run) {
            const size_t i = f * c.R + run;
            const uint64_t *p = vx_mt_seg_target(c, rank, f, run, g.limbs_front, g.size);
            c.segs[base + i] = segcarry::summarize(p, seg_limbs, vx_mt_trailing(c.chains[base + i]));
            c.tr[base + i] = c.segs[base + i].carry;
            const size_t start = f * g.limbs_front + (vx_mt_run_point(c, run) + 8 * size_t(c.L) * rank) * B / 32;
            if (p != c.r + start) {
                const size_t direct = start < g.size ? std::min(seg_limbs, g.size - start) : 0;
                std::memcpy(c.r + start, p, 8 * direct);
                for (size_t k = direct; k < seg_limbs; ++k) vx_mt_put(fr.target, start + k, p[k]);
            }
            if (rank == T - 1 && run == c.R - 1) c.last[f] = c.chains[base + i];
        }
}
// Rank `rank`'s inverse stage 0 and its part of the emit, chunk by chunk: the chunk's inverse stage 0 from the
// spectrum into the staging block, then for every eighth the r22 output stage of the four quarters and the pack of
// the four fronts. Each (front, eighth) run is one segment, packed from a zero chain into the rank's logical limbs,
// then summarized and stored.
template <unsigned B, bool S> static void vx_mt_rows_inverse_emit(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const auto g = vx_mt_fronts(c);
    vx_fronts<B, S> fr(c.r, g.size, c.tail, 4, g.limbs_front, g.terms);
    const unsigned eighth = c.n / 32, t0 = c.L * rank, t1 = t0 + c.L, C = c.C;
    const size_t seg_limbs = size_t(8 * c.L) * B / 32;
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    alignas(64) qcv stage[7 * vx_seg / 8];
    q_chain *ch = c.chains + size_t(rank) * c.F * c.R;  // [f R + eighth]
    for (unsigned i = 0; i < c.F * c.R; ++i) ch[i] = q_chain{};
    vx_fronts<B, S> zf = fr;
    for (unsigned tc = t0; tc < t1; tc += C) {
        for (unsigned q = 0; q < 4; ++q)
            for (unsigned k = 0; k < C; ++k) {
                const double *pi[8];
                double *po[8];
                for (unsigned e = 0; e < 8; ++e)
                    pi[e] = vx_mt_col(c, c.A, q, e, tc + k), po[e] = vx_mt_stg(c, rank, c.A, q, e, tc, k);
                vx_mt_r8_item(pi, po, tw + (tc + k) * tws, twc, 1);
            }
        for (unsigned e = 0; e < 8; ++e)
            for (unsigned k0 = 0; k0 < C; k0 += vx_seg / 8) {  // the stage holds vx_seg points of each front
                const unsigned kn = std::min(C - k0, vx_seg / 8);
                const double *const qp[4] = {
                    vx_mt_stg(c, rank, c.A, 0, e, tc, k0), vx_mt_stg(c, rank, c.A, 1, e, tc, k0),
                    vx_mt_stg(c, rank, c.A, 2, e, tc, k0), vx_mt_stg(c, rank, c.A, 3, e, tc, k0)};
                vx_r22_out_at(stage, qp, e * eighth + 8 * (tc + k0), 8 * kn, c.n, *c.pl);
                for (unsigned f = 0; f < 4; ++f) {
                    zf.target = {vx_mt_seg_target(c, rank, f, e, g.limbs_front, g.size), seg_limbs, nullptr, 0, 0};
                    vx_pack_seg<B, S>(zf, ch[f * 8 + e], f, stage + f * (vx_seg / 8), 8 * (tc + k0 - t0), 8 * kn);
                }
        }
    }
    vx_mt_rows_store(c, rank, T, fr);
}
// M > 1: rank `rank`'s inverse stage 0 and radix-4 level of every branch, chunk by chunk in place, and for every
// (quarter, eighth) run the radix-M output stage and the pack of the M fronts (one segment per front and run).
template <unsigned M, unsigned B, bool S> static void vx_mt_rows_inverse_emit_m(vx_mt<B, S> &c, unsigned rank,
                                                                              unsigned T) {
    const auto g = vx_mt_fronts(c);
    vx_fronts<B, S> fr(c.r, g.size, c.tail, M, g.limbs_front, g.terms);
    const unsigned n = c.n, eighth = n / 32, t0 = c.L * rank, t1 = t0 + c.L, C = c.C;
    const size_t seg_limbs = size_t(8 * c.L) * B / 32;
    const double *tw8 = c.pl->tw8[__builtin_ctz(n / 4)], *tw22 = c.pl->tw22[__builtin_ctz(n)];
    const int twc = pq16_twc(n / 4);
    const size_t tws = pq16_tw_step(twc);
    alignas(64) qcv stage[7 * vx_seg / 8];
    q_chain *ch = c.chains + size_t(rank) * c.F * c.R;  // [f R + quarter 8 + eighth]
    for (unsigned i = 0; i < c.F * c.R; ++i) ch[i] = q_chain{};
    vx_fronts<B, S> zf = fr;
    const int twc22 = pq16_twc(n);
    const size_t tws22 = pq16_tw_step(twc22);
    for (unsigned tc = t0; tc < t1; tc += C) {
        for (unsigned b = 0; b < M; ++b) {
            double *X = c.A + 2 * size_t(b) * n;
            for (unsigned q = 0; q < 4; ++q)
                for (unsigned k = 0; k < C; ++k) {
                    const double *pi[8];
                    double *po[8];
                    for (unsigned e = 0; e < 8; ++e) {
                        po[e] = vx_mt_col(c, X, q, e, tc + k);
                        pi[e] = po[e];
                        if (c.staging) po[e] = vx_mt_stg_m(c, rank, b, q * 8 + e, k);
                    }
                    vx_mt_r8_item(pi, po, tw8 + (tc + k) * tws, twc, 1);
                }
            for (unsigned e = 0; e < 8; ++e) {  // the radix-4 level, one iteration (16 points of a quarter) at a time
                const uint32_t i0 = (e * eighth + 8 * tc) / 16;
                for (unsigned k = 0; k < C; k += 2) {
                    double *const p[4] = {
                        c.staging ? vx_mt_stg_m(c, rank, b, e, k) : vx_mt_col(c, X, 0, e, tc + k),
                        c.staging ? vx_mt_stg_m(c, rank, b, 8 + e, k) : vx_mt_col(c, X, 1, e, tc + k),
                        c.staging ? vx_mt_stg_m(c, rank, b, 16 + e, k) : vx_mt_col(c, X, 2, e, tc + k),
                        c.staging ? vx_mt_stg_m(c, rank, b, 24 + e, k) : vx_mt_col(c, X, 3, e, tc + k)};
                    pq16_r22_item(p, tw22 + (i0 + k / 2) * tws22, twc22, 1);
                }
            }
        }
        for (unsigned run = 0; run < 32; ++run)
            for (unsigned k0 = 0; k0 < C; k0 += vx_seg / 8) {  // the stage holds vx_seg points of each front
                const unsigned kn = std::min(C - k0, vx_seg / 8), j0 = unsigned(vx_mt_run_point(c, run)) + 8 * (tc + k0);
                const double *bp[M];
                for (unsigned b = 0; b < M; ++b)
                    bp[b] = c.staging ? vx_mt_stg_m(c, rank, b, run, k0) : c.A + 2 * (size_t(b) * n + j0);
                vx_radix_out_at<M>(stage, bp, j0, 8 * kn, *c.t);
                for (unsigned f = 0; f < M; ++f) {
                    zf.target = {vx_mt_seg_target(c, rank, f, run, g.limbs_front, g.size), seg_limbs, nullptr, 0, 0};
                    vx_pack_seg<B, S>(zf, ch[f * 32 + run], f, stage + f * (vx_seg / 8), 8 * (tc + k0 - t0), 8 * kn);
                }
        }
    }
    vx_mt_rows_store(c, rank, T, fr);
}
// M > 1: the inverse stage 0 and radix-4 level of rank `rank`'s runs of every branch, in place in Y (a copy of the
// spectrum; the gate's phase-by-phase check when the product stages them).
template <unsigned B, bool S> static void vx_mt_rows_inverse_m_in(vx_mt<B, S> &c, unsigned rank, double *Y) {
    const unsigned n = c.n, eighth = n / 32, t0 = c.L * rank, t1 = t0 + c.L;
    const double *tw8 = c.pl->tw8[__builtin_ctz(n / 4)], *tw22 = c.pl->tw22[__builtin_ctz(n)];
    const int twc = pq16_twc(n / 4);
    const size_t tws = pq16_tw_step(twc);
    for (unsigned b = 0; b < c.M; ++b) {
        double *X = Y + 2 * size_t(b) * n;
        for (unsigned q = 0; q < 4; ++q)
            for (unsigned t = t0; t < t1; ++t) {
                double *p[8];
                for (unsigned e = 0; e < 8; ++e) p[e] = vx_mt_col(c, X, q, e, t);
                vx_mt_r8_item(p, p, tw8 + t * tws, twc, 1);
            }
        for (unsigned e = 0; e < 8; ++e)
            pq16_mem_ir22_rng(X, n, tw22, (e * eighth + 8 * t0) / 16, (e * eighth + 8 * t1) / 16);
    }
}
// M > 1: rank `rank`'s input groups, radix-4 level and stage 0 of every branch, chunk by chunk (in place, or through
// the staging block when the runs are short).
template <unsigned M, unsigned B, bool S> static void vx_mt_rows_forward_m(vx_mt<B, S> &c, unsigned rank) {
    const unsigned n = c.n, eighth = n / 32, t0 = c.L * rank, t1 = t0 + c.L, C = c.C;
    const double *tw8 = c.pl->tw8[__builtin_ctz(n / 4)], *tw22 = c.pl->tw22[__builtin_ctz(n)];
    const int twc = pq16_twc(n / 4), twc22 = pq16_twc(n);
    const size_t tws = pq16_tw_step(twc), tws22 = pq16_tw_step(twc22);
    for (int x = c.skip_d ? 1 : 0; x < (c.fwd_only ? 1 : 2); ++x) {
        double *X = x ? c.A : c.D;
        const uint64_t *in = x ? c.a : c.b, *tail = x ? c.tail_a : c.tail_b;
        const size_t count = x ? c.an : c.bn;
        const uint32_t wrap = x ? c.wrap_a : c.wrap_b;
        const bool half = count <= cyclic_period(c.t->shape) / 2;
        for (unsigned tc = t0; tc < t1; tc += C) {
            for (unsigned run = 0; run < 32; ++run)
                for (unsigned k = 0; k < C; ++k) {
                    const unsigned j = unsigned(vx_mt_run_point(c, run)) + 8 * (tc + k);
                    double *dst[M];
                    for (unsigned b = 0; b < M; ++b)
                        dst[b] = c.staging ? vx_mt_stg_m(c, rank, b, run, k) : X + 2 * (size_t(b) * n + j);
                    if (half) vx_input_m_to<M, B, S, true>(dst, in, count, tail, wrap, j, *c.t);
                    else vx_input_m_to<M, B, S, false>(dst, in, count, tail, wrap, j, *c.t);
                }
            for (unsigned b = 0; b < M; ++b) {
                double *Y = X + 2 * size_t(b) * n;
                for (unsigned e = 0; e < 8; ++e) {  // the radix-4 level, one iteration at a time
                    const uint32_t i0 = (e * eighth + 8 * tc) / 16;
                    for (unsigned k = 0; k < C; k += 2) {
                        double *const p[4] = {
                            c.staging ? vx_mt_stg_m(c, rank, b, e, k) : vx_mt_col(c, Y, 0, e, tc + k),
                            c.staging ? vx_mt_stg_m(c, rank, b, 8 + e, k) : vx_mt_col(c, Y, 1, e, tc + k),
                            c.staging ? vx_mt_stg_m(c, rank, b, 16 + e, k) : vx_mt_col(c, Y, 2, e, tc + k),
                            c.staging ? vx_mt_stg_m(c, rank, b, 24 + e, k) : vx_mt_col(c, Y, 3, e, tc + k)};
                        pq16_r22_item(p, tw22 + (i0 + k / 2) * tws22, twc22, 0);
                    }
                }
                for (unsigned q = 0; q < 4; ++q)
                    for (unsigned k = 0; k < C; ++k) {
                        const double *pi[8];
                        double *po[8];
                        for (unsigned e = 0; e < 8; ++e) {
                            po[e] = vx_mt_col(c, Y, q, e, tc + k);
                            pi[e] = c.staging ? vx_mt_stg_m(c, rank, b, q * 8 + e, k) : po[e];
                        }
                        vx_mt_r8_item(pi, po, tw8 + (tc + k) * tws, twc, 0);
                    }
            }
        }
    }
}
// Every rank after all parts: the incoming carry of each of its segments and their repairs; rank 0 also each front's
// outgoing carry. In a front the segments run in position order (run, rank). A segment whose high words are not all
// ones passes a constant carry (its transfer has no threshold), so the carry into a segment is found from the nearest
// such predecessor (almost always the one before it) forward: a rank reads about one other rank's transfer per
// segment, not all of them (reading all, every rank, cost 1.4-3 us at width 8 for radix 3-7). The walk back also stops
// at the rank's previous segment, whose carry it knows: past the product the balanced codec's segments are all ones
// until the carry clears them, and walking to the run's start from each of them cost up to 11 us a product (radix 3,
// 8500 of 12287 limbs: 256 segments a front at width 8).
template <unsigned B, bool S> static void vx_mt_rows_repair(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const auto g = vx_mt_fronts(c);
    const vx_fronts<B, S> fr(c.r, g.size, c.tail, c.F, g.limbs_front, g.terms);
    const size_t seg_limbs = size_t(8 * c.L) * B / 32, per_rank = size_t(c.F) * c.R;
    for (unsigned f = 0; f < c.F; ++f) {
        const segcarry::wide initial = S && !c.cyclic && f == 0 ? segcarry::wide(fr.m) : 0;
        auto at = [&](unsigned idx) -> const segcarry::transfer & {
            return c.tr[size_t(idx % T) * per_rank + f * c.R + idx / T];
        };
        unsigned known = 0;  // the carry into position `known` of the front's order (rising with idx)
        segcarry::wide known_cy = initial;
        auto incoming = [&](unsigned idx) {  // the carry into position idx of the front's order
            unsigned k = idx;
            while (k > known && at(k - 1).threshold != segcarry::never) --k;
            segcarry::wide cy = k == known ? known_cy : at(k - 1).base;
            for (; k < idx; ++k) cy = segcarry::apply(at(k), cy);
            known = idx, known_cy = cy;
            return cy;
        };
        for (unsigned run = 0; run < c.R; ++run) {
            const segcarry::wide cy = incoming(run * T + rank);
            if (!cy) continue;
            const size_t start = f * g.limbs_front + (vx_mt_run_point(c, run) + 8 * size_t(c.L) * rank) * B / 32;
            segcarry::repair(c.segs[rank * per_rank + f * c.R + run], cy, [&](size_t k, uint64_t v) noexcept {
                if (k < seg_limbs) vx_mt_put(fr.target, start + k, v);
            });
        }
        if (rank == 0) c.out[f] = incoming(c.R * T);
    }
    if constexpr (S) {   // front F's limbs past the product must end zero: each rank checks its own, while they are hot
        if (c.cyclic || !fr.target.tail) return;
        const size_t end_F = size_t(fr.F + 1) * g.limbs_front;
        bool nonzero = false;
        for (unsigned run = 0; run < c.R; ++run) {
            const size_t start = fr.F * g.limbs_front + (vx_mt_run_point(c, run) + 8 * size_t(c.L) * rank) * B / 32;
            for (size_t pos = std::max(start, g.size), hi = std::min(start + seg_limbs, end_F); pos < hi; ++pos)
                nonzero |= c.tail[pos - fr.target.tail_base] != 0;
        }
        c.tail_nonzero[rank] = nonzero;
    }
}
// After the region: the original front closure, each front's last chain bridged to its outgoing carry.
template <unsigned B, bool S> static bool vx_mt_rows_close(vx_mt<B, S> &c) {
    const auto g = vx_mt_fronts(c);
    vx_fronts<B, S> fr(c.r, g.size, c.tail, c.F, g.limbs_front, g.terms);
    q_chain chains[7]{};
    for (unsigned f = 0; f < c.F; ++f) {
        chains[f] = c.last[f];
        uint64_t high;
        std::memcpy(&high, reinterpret_cast<const char *>(&chains[f].prev_hi) + 56, sizeof high);
        SBN4_INVARIANT(c.out[f] >= high && c.out[f] - high <= UINT32_MAX, "segment carry bridges to the front chain");
        chains[f].cin = unsigned(c.out[f] - high);
    }
    if (c.cyclic) return q_chains_close_cyc(c.r, int64_t(g.size), chains, c.F, g.limbs_front) != 0;
    bool tail_zero = true;   // the ranks' checks (vx_mt_rows_repair); a carry that reaches the tail rescans it
    for (uint8_t x : c.tail_nonzero) tail_zero &= !x;
    return fr.close(chains, c.F, g.limbs_front, tail_zero);
}

// ---- shared and quarters modes (the spectra in place) ----
template <unsigned B, bool S> static void vx_mt_input(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const unsigned steps = c.n / 4 / 32, s0 = steps * rank / T, s1 = steps * (rank + 1) / T;
    if (!c.skip_d)
        for (unsigned s = s0; s < s1; ++s) {
            vx_input_pair<B, S>(c.D, c.b, c.bn, c.tail_b, c.n, 32 * s, 0, *c.pl, c.wrap_b);
            vx_input_pair<B, S>(c.D, c.b, c.bn, c.tail_b, c.n, 32 * s, 2, *c.pl, c.wrap_b);
        }
    if (!c.fwd_only)
    for (unsigned s = s0; s < s1; ++s) {
        vx_input_pair<B, S>(c.A, c.a, c.an, c.tail_a, c.n, 32 * s, 0, *c.pl, c.wrap_a);
        vx_input_pair<B, S>(c.A, c.a, c.an, c.tail_a, c.n, 32 * s, 2, *c.pl, c.wrap_a);
    }
}
// Stage 0 (radix 8, length n/4) over the whole branch, items split over the ranks.
template <unsigned B, bool S> static void vx_mt_stage0(vx_mt<B, S> &c, unsigned rank, unsigned T, int inv) {
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const size_t items = c.n / 64, k0 = items * rank / T, k1 = items * (rank + 1) / T;
    if (!inv && !c.skip_d) pq16_r8_stage_rng(c.D, len, tw, 0, k0, k1);
    if (!c.fwd_only) pq16_r8_stage_rng(c.A, len, tw, inv, k0, k1);
}

// ---- the units (every mode) ----
template <unsigned B, bool S> static void vx_mt_forward_unit(vx_mt<B, S> &c, const mt_unit &u) {
    for (unsigned k = 0; k < 2; ++k) {
        const size_t at = 2 * size_t(u.blk[k]) * c.H;
        if (c.M > 1) {  // the branch plan from its third level (the radix-4 level and stage 0 are the rows')
            if (!c.skip_d) pq16_odd_fwd_rec(c.D + at, c.H, &c.op, 2, 0, c.pl);
            if (!c.fwd_only) pq16_odd_fwd_rec(c.A + at, c.H, &c.op, 2, 0, c.pl);
            continue;
        }
        if (!c.skip_d) pq16_fwd_rec(c.D + at, c.H, &c.sh, c.d, 0, c.pl);
        if (!c.fwd_only) pq16_fwd_rec(c.A + at, c.H, &c.sh, c.d, 0, c.pl);
    }
}
template <bool Sq> static void vx_mt_pointwise_unit(double *A, double *Bs, const mt_unit &u, double sc_d, uint32_t leaf,
                                                    const pq16_plan *pl) {
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    if (u.base) {
        pq16_pw_rng<Sq>(A, Bs, pl, sc, qsc, leaf, u.base, u.gl0, u.gl1);
        return;
    }
    // the head unit: pq16_pointwise_ileaves_t up to its groups
    q_pw_head<Sq>(A, Bs, pl, sc, qsc);
    q_pw_groups<Sq>(A, Bs, 1, 1, pl, sc, qsc);
    if (leaf == 128u) pq16_ileaf128_run(A, 128u, pl);
    else {
        q_ileaf_group(A, 0, leaf, pl);
        q_ileaf_group(A, 1, leaf, pl);
    }
    for (uint32_t base = 128; base / 64 < u.head_groups; base <<= 1) {
        const uint32_t g0 = base / 64u;
        pq16_pw_rng<Sq>(A, Bs, pl, sc, qsc, leaf, base, g0, g0 + base / 128u);
    }
}
// The cross pointwise of a unit {(b, k), (M - b, 31 - k)} (ct_pointwise's loop over its groups).
template <bool Sq> static void vx_mt_pointwise_cross(double *A, double *Bs, const mt_unit &u, unsigned n,
                                                     const CtTables &t, double sc_d, uint32_t leaf,
                                                     const pq16_plan *pl) {
    const unsigned b = u.pair, M = t.shape.radix;
    double *L = A + 2 * size_t(b) * n, *R = A + 2 * size_t(M - b) * n, *x = Bs + 2 * size_t(b) * n,
           *y = Bs + 2 * size_t(M - b) * n;
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    for (unsigned gl = u.gl0; gl < u.gl1; ++gl) {
        const unsigned gr = n / 64 - 1 - gl;
        q_pw_groups_cross<Sq>(L, R, x, y, gl, gr, pl, t.phase_re[b], t.phase_im[b], sc, qsc);
        if (leaf != 128) {
            q_ileaf_group(L, gl, leaf, pl);
            q_ileaf_group(R, gr, leaf, pl);
        } else if (gl & 1) {
            pq16_ileaf128_run(L + 128 * size_t(gl - 1), 128, pl);
            pq16_ileaf128_run(R + 128 * size_t(gr), 128, pl);
        }
    }
}
template <unsigned B, bool S> static void vx_mt_pointwise(vx_mt<B, S> &c, const mt_unit &u) {
    const double sc = 1. / c.t->shape.nfull;
    if (u.pair) {
        if (c.A == c.D) vx_mt_pointwise_cross<true>(c.A, c.D, u, c.n, *c.t, sc, c.sh.leaf, c.pl);
        else vx_mt_pointwise_cross<false>(c.A, c.D, u, c.n, *c.t, sc, c.sh.leaf, c.pl);
        return;
    }
    if (c.A == c.D) vx_mt_pointwise_unit<true>(c.A, c.D, u, sc, c.sh.leaf, c.pl);
    else vx_mt_pointwise_unit<false>(c.A, c.D, u, sc, c.sh.leaf, c.pl);
}
template <unsigned B, bool S> static void vx_mt_inverse_unit(vx_mt<B, S> &c, const mt_unit &u) {
    for (unsigned k = 0; k < 2; ++k) {
        double *p = c.A + 2 * size_t(u.blk[k]) * c.H;
        if (c.M > 1) pq16_odd_inv_rec(p, c.H, &c.op, 2, 0, c.pl);
        else pq16_inv_rec(p, c.H, &c.sh, c.d, 0, c.pl);
    }
}
template <unsigned B, bool S> static void vx_mt_units(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const unsigned u0 = c.units * rank / T, u1 = c.units * (rank + 1) / T;
    for (unsigned u = u0; u < u1; ++u) {
        vx_mt_forward_unit(c, c.unit[u]);
        if (c.fwd_only) continue;
        vx_mt_pointwise(c, c.unit[u]);
        vx_mt_inverse_unit(c, c.unit[u]);
    }
}

// The emit after the region: rows mode's closure, else the serial emit.
template <unsigned B, bool S> static void vx_mt_emit(vx_mt<B, S> &c) {
    if (c.mode == mt_mode::rows) {
        c.ok = vx_mt_rows_close(c);
        return;
    }
    const unsigned N = c.t->shape.nfull;
    c.ok = vx_emit<B, S>(c.r, c.cyclic ? size_t(N) * B / 32 : c.an + c.bn, c.A, *c.t, c.tail,
                         c.cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(c.an, c.bn) / B + 1)) : N, c.cyclic);
}

// Phase k of rank `rank`: 0 input (+ stage 0 in rows mode), 1 stage 0 (shared), 2 units, 3 inverse stage 0 (+ the
// emit part in rows mode), 4 the repairs (rows mode).
template <unsigned B, bool S> static void vx_mt_phase(vx_mt<B, S> &c, unsigned phase, unsigned rank, unsigned T) {
    switch (phase) {
    case 0:
        if (c.M == 3) vx_mt_rows_forward_m<3>(c, rank);
        else if (c.M == 5) vx_mt_rows_forward_m<5>(c, rank);
        else if (c.M == 7) vx_mt_rows_forward_m<7>(c, rank);
        else if (c.mode == mt_mode::rows) vx_mt_rows_input_stage0(c, rank, T);
        else vx_mt_input(c, rank, T);
        return;
    case 1:
        if (c.mode == mt_mode::shared) vx_mt_stage0(c, rank, T, 0);
        return;
    case 2:
        vx_mt_units(c, rank, T);
        return;
    case 3:
        if (c.M == 3) vx_mt_rows_inverse_emit_m<3>(c, rank, T);
        else if (c.M == 5) vx_mt_rows_inverse_emit_m<5>(c, rank, T);
        else if (c.M == 7) vx_mt_rows_inverse_emit_m<7>(c, rank, T);
        else if (c.mode == mt_mode::rows) vx_mt_rows_inverse_emit(c, rank, T);
        else if (c.mode == mt_mode::shared) vx_mt_stage0(c, rank, T, 1);
        return;
    case 4:
        if (c.mode == mt_mode::rows) vx_mt_rows_repair(c, rank, T);
        return;
    }
}
template <unsigned B, bool S> static bool vx_mt_has_phase(const vx_mt<B, S> &c, unsigned phase) {
    return phase == 0 || phase == 2 || (phase == 1 && c.mode == mt_mode::shared) ||
           (phase == 3 && c.mode != mt_mode::quarters && !c.fwd_only);
}

// The region: every rank runs the phases with a barrier after each, then (rows) its repairs; the caller emits after
// the region. Stamps: 2k at the start of phase k, 12 + k at its end, 2k + 1 after its barrier (k = 0..3), 9 at the end.
template <unsigned B, bool S> static void vx_mt_region(void *p, unsigned rank, unsigned T) {
    auto &c = *static_cast<vx_mt<B, S> *>(p);
    for (unsigned ph = 0; ph < 4; ++ph) {
        MT_STAMP(rank, 2 * ph);
        if (!vx_mt_has_phase(c, ph)) continue;
        vx_mt_phase(c, ph, rank, T);
        MT_STAMP(rank, 12 + ph);
        ::sbn4::team_barrier(c.tm, rank);
        MT_STAMP(rank, 2 * ph + 1);
    }
    if (!c.fwd_only) vx_mt_phase(c, 4, rank, T);
    MT_STAMP(rank, 9);
}

// The common part of vx_multiply's set-up: spectra, tail, input tails, wrapped carries.
// cached: b's stored spectrum (b's limbs unread), the preserved operand.
template <unsigned B, bool S> static void vx_mt_alloc(vx_mt<B, S> &c, uint64_t *r, const uint64_t *a, size_t an,
                                                     const uint64_t *b, size_t bn, const CtTables &t, frame &f,
                                                     bool cyclic, const double *cached = nullptr) {
    c.t = &t;
    c.pl = t.core;
    c.r = r;
    c.a = a;
    c.b = b;
    c.an = an;
    c.bn = bn;
    c.square = !cached && a == b && an == bn;
    c.skip_d = c.square || cached;
    c.cyclic = cyclic;
    c.n = t.shape.branch;
    c.M = t.shape.radix;
    pq16_spectra(f.take((c.skip_d ? 16 : 32) * size_t(t.shape.nfull) + PQ16_SPECTRA_SLACK), t.shape.nfull, c.skip_d,
                 &c.A, &c.D);
    if (cached) c.D = const_cast<double *>(cached);   // the pointwise reads D and overwrites A only
    if (S && !cyclic) c.tail = f.template take<uint64_t>(vx_tail_limbs(t.shape));
    c.wrap_a = S && an == cyclic_period(t.shape) ? uint32_t(a[an - 1] >> 63) : 0;
    q_tail_init(c.tail_a, a, int64_t(an));
    if (!cached) {
        c.wrap_b = S && bn == cyclic_period(t.shape) ? uint32_t(b[bn - 1] >> 63) : 0;
        q_tail_init(c.tail_b, b, int64_t(bn));
    }
}
// ... plus the split, with the emit's logical limbs when the frame has room for them (rows mode).
template <unsigned B, bool S> static bool vx_mt_split(vx_mt<B, S> &c, const CtTables &t, frame &f, unsigned T,
                                                     mt_mode want);
template <unsigned B, bool S> static bool vx_mt_setup(vx_mt<B, S> &c, uint64_t *r, const uint64_t *a, size_t an,
                                                     const uint64_t *b, size_t bn, const CtTables &t, frame &f,
                                                     bool cyclic, unsigned T, mt_mode want = mt_mode::none,
                                                     const double *cached = nullptr) {
    const unsigned M = t.shape.radix;
    if (M != 1 && M != 3 && M != 5 && M != 7) return false;
    vx_mt_alloc(c, r, a, an, b, bn, t, f, cyclic, cached);
    return vx_mt_split(c, t, f, T, want);
}
// b's forward alone into D (a stored spectrum's storage; vx_forward's layout), the split as a product's.
template <unsigned B, bool S> static bool vx_mt_setup_forward(vx_mt<B, S> &c, double *D, const uint64_t *b, size_t bn,
                                                             const CtTables &t, frame &f, unsigned T) {
    const unsigned M = t.shape.radix;
    if (M != 1 && M != 3 && M != 5 && M != 7) return false;
    c.t = &t;
    c.pl = t.core;
    c.a = c.b = b;
    c.an = c.bn = bn;
    c.fwd_only = true;
    c.n = t.shape.branch;
    c.M = M;
    c.D = D;
    c.wrap_b = S && bn == cyclic_period(t.shape) ? uint32_t(b[bn - 1] >> 63) : 0;
    q_tail_init(c.tail_b, b, int64_t(bn));
    return vx_mt_split(c, t, f, T, mt_mode::none);
}
// ... the split, with the emit's logical limbs when the frame has room for them (rows mode).
template <unsigned B, bool S> static bool vx_mt_split(vx_mt<B, S> &c, const CtTables &t, frame &f, unsigned T,
                                                     mt_mode want) {
    const unsigned M = t.shape.radix, N = t.shape.nfull;
    const bool in_d = !c.skip_d && !c.fwd_only && mt_logical_in_d_fits(N, T), own = !c.fwd_only && !in_d;
    const bool rows_room = T > 1 && f.room(4096) >= mt_rows_bytes(N, c.n, T, own) - 4096;  // the alignments, a spare page
    if (vx_mt_plan(c, T, rows_room, want) == mt_mode::none) return false;
    if (c.mode == mt_mode::rows) {
        c.F = M == 1 ? 4 : M;
        c.R = M == 1 ? 8 : 32;
        const size_t segments = size_t(T) * c.F * c.R;
        c.segs = static_cast<segcarry::segment *>(f.take(sizeof(segcarry::segment) * segments, 64));
        c.tr = static_cast<segcarry::transfer *>(f.take(sizeof(segcarry::transfer) * segments, 64));
        c.chains = static_cast<q_chain *>(f.take(sizeof(q_chain) * segments, 64));
        c.logical_rank = mt_logical_limbs(N, T);
        c.logical = own ? static_cast<uint64_t *>(f.take(8 * c.logical_rank * T, 4096))
                    : in_d ? reinterpret_cast<uint64_t *>((uintptr_t(c.D) + 4095) & ~uintptr_t(4095)) : nullptr;
        // staged while the runs are short. M = 1: 0.77-0.81x of in place at L 4-8, 0.93-0.99x at 16, 1.04-1.09x from 32
        // (claude/mtmul/sweep-staged-1.txt); M > 1: 0.72-0.80x at L 8, 1.00-1.07x at 16 (sweep-radix-staged-1.txt)
        bool staged = c.L <= (M == 1 ? 16u : 8u);
#ifdef SBN4_MT_PROFILE
        if (sbn4_mt_staged) staged = sbn4_mt_staged == 2;
#endif
        // chunks: M = 1 in place streams longer ones (L 256 / 128 / 64 at C 32 / 32 / 16: 0.96 / 0.96 / 0.99 of C 8);
        // radix 3-7 stay at 8 (16-32 lose up to 1.2x at width 8: claude/mtmul/sweep-chunk-1.txt)
        c.C = staged ? (M > 1 ? 4 : c.L % 8 == 0 ? 8 : 4) : M == 1 && c.L >= 128 ? 32 : M == 1 && c.L >= 64 ? 16 : 8;
#ifdef SBN4_MT_PROFILE
        if (sbn4_mt_chunk && !staged && c.L % unsigned(sbn4_mt_chunk) == 0) c.C = unsigned(sbn4_mt_chunk);
#endif
        if (staged) c.staging = static_cast<double *>(f.take(8 * mt_stage_doubles(M) * T, 4096));
    }
    return true;
}

#ifdef SBN4_MT_PROFILE
// Diagnostic: every rank repeats only phase `phase` (0 input + stage 0 rows, 3 inverse stage 0) `reps` times.
template <unsigned B, bool S> struct vx_mt_rep {
    vx_mt<B, S> *c;
    unsigned reps, phase;
};
template <unsigned B, bool S> static void vx_mt_rep_region(void *p, unsigned rank, unsigned T) {
    auto &x = *static_cast<vx_mt_rep<B, S> *>(p);
    MT_STAMP(rank, 0);
    for (unsigned rep = 0; rep < x.reps; ++rep) vx_mt_phase(*x.c, x.phase, rank, T);
    MT_STAMP(rank, 1);
}
template <unsigned B, bool S> static bool vx_mt_phase_bench(const uint64_t *a, size_t an, const CtTables &t, frame &f,
                                                           ::sbn4::team_view tm, unsigned reps, unsigned phase) {
    const unsigned T = tm.width;
    frame_scope mark(f);
    vx_mt<B, S> c;
    if (!vx_mt_setup(c, nullptr, a, an, a, an, t, f, false, T)) return false;
    c.tm = tm;
    vx_mt_rep<B, S> x{&c, reps, phase};
    ::sbn4::team_run(tm, vx_mt_rep_region<B, S>, &x);
    return true;
}
#endif

// The mode a team product (two operands; one: a square or a stored spectrum) or ring of width T takes with `bytes` of
// scratch (none: no split): the frame takes of vx_mt_alloc and vx_mt_setup's plan, without the operands.
template <unsigned B, bool S> static mt_mode vx_mt_mode_for(const CtTables &t, void *scratch, size_t bytes, unsigned T,
                                                           bool cyclic, bool one) {
    const unsigned M = t.shape.radix, N = t.shape.nfull;
    if (M != 1 && M != 3 && M != 5 && M != 7) return mt_mode::none;
    frame f(scratch, bytes);
    vx_mt<B, S> c;
    c.t = &t;
    c.pl = t.core;
    c.n = t.shape.branch;
    c.M = M;
    c.cyclic = cyclic;
    f.take((one ? 16 : 32) * size_t(N) + PQ16_SPECTRA_SLACK);
    if (S && !cyclic) f.template take<uint64_t>(vx_tail_limbs(t.shape));
    const bool rows_room = T > 1 && f.room(4096) >= mt_rows_bytes(N, c.n, T, one || !mt_logical_in_d_fits(N, T)) - 4096;
    return vx_mt_plan(c, T, rows_room);
}

// The product on the ranks of tm, a view of width T (2, 4, 8): false if this shape or width has no split (the caller
// then runs the serial path).
template <unsigned B, bool S> static bool vx_multiply_team(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b,
                                                           size_t bn, const CtTables &t, frame &f, bool cyclic,
                                                           ::sbn4::team_view tm, bool &ok, const double *cached = nullptr) {
    const unsigned T = tm.width;
    frame_scope mark(f);
    vx_mt<B, S> c;
    if (!vx_mt_setup(c, r, a, an, b, bn, t, f, cyclic, T, mt_mode::none, cached)) return false;
    c.tm = tm;
    ::sbn4::team_run(tm, vx_mt_region<B, S>, &c);
    vx_mt_emit(c);
    ok = c.ok;
    return true;
}
// b's forward transform into D on the ranks of tm (the stored spectrum, bit-identical to vx_forward's): false if this
// shape or width has no split.
template <unsigned B, bool S> static bool vx_forward_team(double *D, const uint64_t *b, size_t bn, const CtTables &t,
                                                          frame &f, ::sbn4::team_view tm) {
    frame_scope mark(f);
    vx_mt<B, S> c;
    if (!vx_mt_setup_forward(c, D, b, bn, t, f, tm.width)) return false;
    c.tm = tm;
    ::sbn4::team_run(tm, vx_mt_region<B, S>, &c);
    return true;
}

// P1-0: the same split executed serially rank by rank (mode `want` where it applies), compared with the serial path's
// spectra after the forward transforms, after the pointwise product and after the inverse, and the products. Returns a
// bit mask of mismatches: 1 forward, 2 pointwise, 4 inverse, 8 product, 16 no split.
template <unsigned B, bool S> static unsigned vx_mt_check(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b,
                                                         size_t bn, const CtTables &t, frame &f, unsigned T,
                                                         mt_mode want, bool cyclic) {
    frame_scope mark(f);
    const unsigned M = t.shape.radix, N = t.shape.nfull, n = t.shape.branch;
    if (M != 1 && M != 3 && M != 5 && M != 7) return 16;
    const size_t spec = 2 * size_t(N), size = cyclic ? size_t(N) * B / 32 : an + bn;
    uint64_t *r0 = f.template take<uint64_t>(size);
    vx_mt<B, S> s, c;
    vx_mt_alloc(s, r0, a, an, b, bn, t, f, cyclic);
    if (!vx_mt_setup(c, r, a, an, b, bn, t, f, cyclic, T, want)) return 16;
    unsigned bad = 0;
    // reference: vx_multiply's steps
    const auto forward = [&](double *X, const uint64_t *x, size_t xn) {
        switch (M) {
        case 1: vx_forward<1, B, S>(X, x, xn, t); break;
        case 3: vx_forward<3, B, S>(X, x, xn, t); break;
        case 5: vx_forward<5, B, S>(X, x, xn, t); break;
        default: vx_forward<7, B, S>(X, x, xn, t); break;
        }
    };
    if (!s.square) forward(s.D, b, bn);
    forward(s.A, a, an);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 0, k, T);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 1, k, T);
    for (unsigned u = 0; u < c.units; ++u) vx_mt_forward_unit(c, c.unit[u]);
    if (std::memcmp(c.A, s.A, 8 * spec) || (!c.square && std::memcmp(c.D, s.D, 8 * spec))) bad |= 1;
    switch (M) {
    case 1: ct_pointwise<1>(s.A, s.D, t); break;
    case 3: ct_pointwise<3>(s.A, s.D, t); break;
    case 5: ct_pointwise<5>(s.A, s.D, t); break;
    default: ct_pointwise<7>(s.A, s.D, t); break;
    }
    for (unsigned u = 0; u < c.units; ++u) vx_mt_pointwise(c, c.unit[u]);
    if (std::memcmp(c.A, s.A, 8 * spec)) bad |= 2;
    for (unsigned br = 0; br < M; ++br) {
        double *p = s.A + 2 * size_t(br) * n;
        if (M != 1) pq16_odd_inv(p, n, t.core);
        else pq16_inv_r8_only(p, n, t.core);
    }
    for (unsigned u = 0; u < c.units; ++u) vx_mt_inverse_unit(c, c.unit[u]);
    if (c.staging) {  // the product keeps the inverse stage 0 (M > 1: and the radix-4 level) in its staging blocks:
                      // redo it into a copy
        double *back = f.template take<double>(spec);
        if (M == 1)
            for (unsigned k = 0; k < T; ++k) vx_mt_rows_istage0_to(c, k, back);
        else {
            std::memcpy(back, c.A, 8 * spec);
            for (unsigned k = 0; k < T; ++k) vx_mt_rows_inverse_m_in(c, k, back);
        }
        if (std::memcmp(back, s.A, 8 * spec)) bad |= 4;
    }
    for (unsigned k = T; k-- > 0;) vx_mt_phase(c, 3, k, T);  // ranks in reverse: the emit parts are independent
    for (unsigned k = T; k-- > 0;) vx_mt_phase(c, 4, k, T);
    if (!c.staging && std::memcmp(c.A, s.A, 8 * spec)) bad |= 4;
    s.ok = vx_emit<B, S>(s.r, size, s.A, t, s.tail,
                         cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(an, bn) / B + 1)) : N, cyclic);
    vx_mt_emit(c);
    if (!s.ok || !c.ok || std::memcmp(r, r0, 8 * size)) bad |= 8;
    return bad;
}

}  // namespace sbn4::core::pq16
