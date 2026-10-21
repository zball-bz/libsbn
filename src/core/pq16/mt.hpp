// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 products on a team (bench/runs/2026-10-22_mt/PLAN.md P1-0 / P1a): the serial floating-point graph cut into
// phases separated by team barriers. Only the order of independent butterflies and where tiles are stored change,
// so the spectra and the product are bit-identical to the serial path (pq16_mt_check compares them phase by phase).
//
// This first cut covers the wide-codec CT shapes with radix M = 1 (vx_multiply<B,S>, e.g. ct-16b-M1). After the
// input pass (decode + the radix-4 stem) the four quarters of the branch are independent transforms; one more
// radix-8 level (stage 0, length n/4) cuts them into 32 sub-blocks of H = n/32 points (Q = n/256 tiles of 8 points).
// The PQ mirror pairs group gl with 3 g0 - 1 - gl inside each octave [g0, 2 g0) of the group index (engine.hpp
// pq16_pw_rng), so the units closed under it are the head unit (blocks 0 and 1, with the head groups and every octave
// below 2 H / 64 groups) and the pairs {a + i, 2a - 1 - i} of each block octave [a, 2a), a = 2, 4, 8, 16: 16 units of
// two blocks. A rank takes whole units: their forward suffix (both operands), the pointwise product with the inverse
// leaves, and the inverse suffix, with no barrier in between.
//
// Modes (vx_mt_plan):
//  - rows (the default where the geometry allows): the stage-0 items t of a quarter are split over the ranks in
//    runs [t0, t1) of L = Q / T tiles, the same runs in every (quarter, eighth). Rank r works through its runs in
//    chunks of C tiles: it decodes the input of a chunk and runs stage 0 on it; after the units, it runs the inverse
//    stage 0 of a chunk and packs the chunk's output. Short runs (L <= 16) go through a compact staging block between
//    the two steps: the runs of one rank sit at power-of-two strides in the spectra (eighths n/32 points apart), so
//    short ones all fall into a few L1 sets (IPC 1.35 against 7 serial, ~2 L1 misses per line of data at width 8,
//    n 16384); longer runs stream in place. Only the units exchange data. The emit is parallel (P1b): each (front, eighth) run is packed from a zero carry chain into
//    rank-own logical limbs and summarized (segcarry.hpp); after a barrier rank 0 chains the summaries, repairs the
//    few limbs a carry reaches, and closes the fronts. (Row buffers per rank, the first form of this mode, cost a
//    gather copy in the units and stores into lines other cores had read; claude/README.md.)
//  - quarters (width 2 only): the units are the quarters {Q0, Q1} (head) and {Q2, Q3}; no stage-0 split.
//  - shared (fallback for small branches): the stage-0 split in place in the spectrum.
// Phases: input (+ stage 0) | stage 0 (shared) | units | inverse stage 0 (+ the emit part) | emit (rank 0).
#pragma once
#include "core/pq16/segcarry.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

#ifdef SBN4_MT_PROFILE
extern "C" {
extern uint64_t sbn4_mt_stamp[64][16];
extern int sbn4_mt_mode;  // 0 automatic, else force a mode (1 quarters, 2 shared, 3 rows) where it applies
extern int sbn4_mt_staged;  // rows: 0 automatic, 1 in place, 2 staged
}
#define MT_STAMP(rank, k) (sbn4_mt_stamp[rank][k] = __rdtsc())
#else
#define MT_STAMP(rank, k) ((void)0)
#endif

namespace sbn4::core::pq16 {

enum class mt_mode : uint8_t { none = 0, quarters = 1, shared = 2, rows = 3 };

struct mt_unit {
    uint32_t blk[2];          // sub-blocks of H points
    uint32_t base, gl0, gl1;  // pointwise: octave base (points) and the gl range; base 0 = the head unit
    uint32_t head_groups;     // head unit: the groups [0, head_groups) it covers
};

// Rows mode: the logical limbs of the parallel emit (n B / 32 limbs in all, B <= 20, one page-aligned share per rank),
// each rank's staging tiles (C = 8 tiles of every (quarter, eighth), 32 KiB), and their scratch bytes.
inline constexpr size_t mt_logical_limbs(unsigned n, unsigned T) { return (size_t(n) * 20 / 32 / T + 511) / 512 * 512; }
inline constexpr size_t mt_stage_doubles = 32 * 8 * 16;
inline constexpr size_t mt_rows_bytes(unsigned n, unsigned T) {
    return 8 * size_t(T) * (mt_logical_limbs(n, T) + mt_stage_doubles) + 2 * 4096;
}

template <unsigned B, bool S> struct vx_mt {
    const CtTables *t = nullptr;
    const pq16_plan *pl = nullptr;
    pq16_shape sh{};
    uint64_t *r = nullptr;
    const uint64_t *a = nullptr, *b = nullptr;
    size_t an = 0, bn = 0;
    bool square = false, cyclic = false;
    double *A = nullptr, *D = nullptr;  // the spectra (natural layout)
    uint64_t *tail = nullptr;
    alignas(64) uint64_t tail_a[16], tail_b[16];
    uint32_t wrap_a = 0, wrap_b = 0;
    mt_mode mode = mt_mode::none;
    unsigned n = 0, d = 0, H = 0, units = 0, Q = 0, L = 0;
    mt_unit unit[16];
    ::sbn4::team *tm = nullptr;
    bool ok = false;
    // rows mode, the parallel emit (P1b): every rank packs its runs (front f, eighth e) into its own logical limbs
    // from a zero chain, summarizes each (segcarry.hpp) and stores the provisional limbs; after a barrier every rank
    // chains the transfers of all segments and repairs its own; after the region the caller closes the fronts as
    // vx_emit does.
    uint64_t *logical = nullptr;            // rank r's 32 segments at + r * logical_rank
    size_t logical_rank = 0;
    double *staging = nullptr;              // rank r's staging tiles at + r * mt_stage_doubles; null: in place
    unsigned C = 0;                         // tiles per chunk (8, or 4 when L is not a multiple of 8)
    segcarry::segment segs[8][32];          // [rank][f * 8 + e]
    alignas(64) segcarry::transfer tr[8][32];  // their transfers alone, read by every rank
    q_chain last[4];                        // front f's chain after its last segment (rank T - 1, eighth 7)
    segcarry::wide out[4];                  // front f's outgoing carry (rank 0)
};

// The split for width T of an M = 1 branch n (rows_room: the frame has room for the emit's logical limbs; want: a
// mode to take where it applies, for tests and profiles).
template <unsigned B, bool S> static mt_mode vx_mt_plan(vx_mt<B, S> &c, unsigned T, bool rows_room,
                                                       mt_mode want = mt_mode::none) {
    const unsigned n = c.n, G = n / 64;
    c.sh = pq16_shape_of(n);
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
        c.unit[0] = {{0, 1}, 0, 0, 0, G / 2};
        c.unit[1] = {{2, 3}, 64 * (G / 2), G / 2, G / 2 + G / 4, 0};
        return m;
    }
    c.d = 1;
    c.H = n / 32;
    c.Q = n / 256;
    c.L = c.Q / T;
    const unsigned Gs = c.H / 64;
    c.units = 0;
    c.unit[c.units++] = {{0, 1}, 0, 0, 0, 2 * Gs};
    for (unsigned a = 2; a <= 16; a *= 2)
        for (unsigned i = 0; i < a / 2; ++i)
            c.unit[c.units++] = {{a + i, 2 * a - 1 - i}, 64 * a * Gs, (a + i) * Gs, (a + i + 1) * Gs, 0};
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
    return c.staging + size_t(rank) * mt_stage_doubles + 16 * ((size_t(q) * 8 + e) * c.C + k);
}
template <unsigned B, bool S> static void vx_mt_rows_input_stage0(vx_mt<B, S> &c, unsigned rank, unsigned) {
    const unsigned eighth = c.n / 32, t0 = c.L * rank, t1 = t0 + c.L, C = c.C;
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    for (int x = c.square ? 1 : 0; x < 2; ++x) {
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
// The front geometry of the emit (vx_emit's, M = 1).
template <unsigned B, bool S> struct vx_mt_front_geometry {
    size_t size, limbs_front;
    unsigned terms;
};
template <unsigned B, bool S> static vx_mt_front_geometry<B, S> vx_mt_fronts(const vx_mt<B, S> &c) {
    const unsigned N = c.t->shape.nfull;
    return {c.cyclic ? size_t(N) * B / 32 : c.an + c.bn, size_t(c.n / 4) * B / 32,
            c.cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(c.an, c.bn) / B + 1)) : N};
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
// Rank `rank`'s inverse stage 0 and its part of the emit, chunk by chunk: the chunk's inverse stage 0 from the
// spectrum into the staging block, then for every eighth the r22 output stage of the four quarters and the pack of
// the four fronts. Each (front, eighth) run is one segment, packed from a zero chain into the rank's logical limbs,
// then summarized and stored.
template <unsigned B, bool S> static void vx_mt_rows_inverse_emit(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const auto g = vx_mt_fronts(c);
    vx_fronts<B, S> fr(c.r, g.size, c.tail, 4, g.limbs_front, g.terms);
    const unsigned eighth = c.n / 32, t0 = c.L * rank, t1 = t0 + c.L, C = c.C;
    const size_t seg_limbs = size_t(8 * c.L) * B / 32;
    uint64_t *lg = c.logical + size_t(rank) * c.logical_rank;
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    alignas(64) qcv stage[7 * vx_seg / 8];
    q_chain ch[4][8]{};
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
        for (unsigned e = 0; e < 8; ++e) {
            const double *const qp[4] = {vx_mt_stg(c, rank, c.A, 0, e, tc, 0), vx_mt_stg(c, rank, c.A, 1, e, tc, 0),
                                         vx_mt_stg(c, rank, c.A, 2, e, tc, 0), vx_mt_stg(c, rank, c.A, 3, e, tc, 0)};
            vx_r22_out_at(stage, qp, e * eighth + 8 * tc, 8 * C, c.n, *c.pl);
            for (unsigned f = 0; f < 4; ++f) {
                zf.target = {lg + size_t(f * 8 + e) * seg_limbs, seg_limbs, nullptr, 0, 0};
                vx_pack_seg<B, S>(zf, ch[f][e], f, stage + f * (vx_seg / 8), 8 * (tc - t0), 8 * C);
            }
        }
    }
    for (unsigned e = 0; e < 8; ++e)
        for (unsigned f = 0; f < 4; ++f) {
            const uint64_t *p = lg + size_t(f * 8 + e) * seg_limbs;
            c.segs[rank][f * 8 + e] = segcarry::summarize(p, seg_limbs, vx_mt_trailing(ch[f][e]));
            c.tr[rank][f * 8 + e] = c.segs[rank][f * 8 + e].carry;
            const size_t start = f * g.limbs_front + size_t(e * eighth + 8 * t0) * B / 32;
            const size_t direct = start < g.size ? std::min(seg_limbs, g.size - start) : 0;
            std::memcpy(c.r + start, p, 8 * direct);
            for (size_t i = direct; i < seg_limbs; ++i) vx_mt_put(fr.target, start + i, p[i]);
            if (rank == T - 1 && e == 7) c.last[f] = ch[f][e];
        }
}
// Every rank after all parts: the incoming carry of each segment (front by front, in position order, from the
// transfers alone) and the repairs of its own segments; rank 0 keeps each front's outgoing carry.
template <unsigned B, bool S> static void vx_mt_rows_repair(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const auto g = vx_mt_fronts(c);
    const vx_fronts<B, S> fr(c.r, g.size, c.tail, 4, g.limbs_front, g.terms);
    const unsigned eighth = c.n / 32;
    const size_t seg_limbs = size_t(8 * c.L) * B / 32;
    for (unsigned f = 0; f < 4; ++f) {
        segcarry::wide cy = S && !c.cyclic && f == 0 ? segcarry::wide(fr.m) : 0;
        for (unsigned e = 0; e < 8; ++e)
            for (unsigned rk = 0; rk < T; ++rk) {
                if (rk == rank && cy) {
                    const size_t start = f * g.limbs_front + size_t(e * eighth + 8 * c.L * rk) * B / 32;
                    segcarry::repair(c.segs[rank][f * 8 + e], cy, [&](size_t k, uint64_t v) noexcept {
                        if (k < seg_limbs) vx_mt_put(fr.target, start + k, v);
                    });
                }
                cy = segcarry::apply(c.tr[rk][f * 8 + e], cy);
            }
        if (rank == 0) c.out[f] = cy;
    }
}
// After the region: the original front closure, each front's last chain bridged to its outgoing carry.
template <unsigned B, bool S> static bool vx_mt_rows_close(vx_mt<B, S> &c) {
    const auto g = vx_mt_fronts(c);
    vx_fronts<B, S> fr(c.r, g.size, c.tail, 4, g.limbs_front, g.terms);
    q_chain chains[7]{};
    for (unsigned f = 0; f < 4; ++f) {
        chains[f] = c.last[f];
        uint64_t high;
        std::memcpy(&high, reinterpret_cast<const char *>(&chains[f].prev_hi) + 56, sizeof high);
        SBN4_INVARIANT(c.out[f] >= high && c.out[f] - high <= UINT32_MAX, "segment carry bridges to the front chain");
        chains[f].cin = unsigned(c.out[f] - high);
    }
    if (c.cyclic) return q_chains_close_cyc(c.r, int64_t(g.size), chains, 4, g.limbs_front) != 0;
    return fr.close(chains, 4, g.limbs_front);
}

// ---- shared and quarters modes (the spectra in place) ----
template <unsigned B, bool S> static void vx_mt_input(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const unsigned steps = c.n / 4 / 32, s0 = steps * rank / T, s1 = steps * (rank + 1) / T;
    if (!c.square)
        for (unsigned s = s0; s < s1; ++s) {
            vx_input_pair<B, S>(c.D, c.b, c.bn, c.tail_b, c.n, 32 * s, 0, *c.pl, c.wrap_b);
            vx_input_pair<B, S>(c.D, c.b, c.bn, c.tail_b, c.n, 32 * s, 2, *c.pl, c.wrap_b);
        }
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
    if (!inv && !c.square) pq16_r8_stage_rng(c.D, len, tw, 0, k0, k1);
    pq16_r8_stage_rng(c.A, len, tw, inv, k0, k1);
}

// ---- the units (every mode) ----
template <unsigned B, bool S> static void vx_mt_forward_unit(vx_mt<B, S> &c, const mt_unit &u) {
    for (unsigned k = 0; k < 2; ++k) {
        const size_t at = 2 * size_t(u.blk[k]) * c.H;
        if (!c.square) pq16_fwd_rec(c.D + at, c.H, &c.sh, c.d, 0, c.pl);
        pq16_fwd_rec(c.A + at, c.H, &c.sh, c.d, 0, c.pl);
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
template <unsigned B, bool S> static void vx_mt_pointwise(vx_mt<B, S> &c, const mt_unit &u) {
    const double sc = 1. / c.t->shape.nfull;
    if (c.A == c.D) vx_mt_pointwise_unit<true>(c.A, c.D, u, sc, c.sh.leaf, c.pl);
    else vx_mt_pointwise_unit<false>(c.A, c.D, u, sc, c.sh.leaf, c.pl);
}
template <unsigned B, bool S> static void vx_mt_inverse_unit(vx_mt<B, S> &c, const mt_unit &u) {
    for (unsigned k = 0; k < 2; ++k) pq16_inv_rec(c.A + 2 * size_t(u.blk[k]) * c.H, c.H, &c.sh, c.d, 0, c.pl);
}
template <unsigned B, bool S> static void vx_mt_units(vx_mt<B, S> &c, unsigned rank, unsigned T) {
    const unsigned u0 = c.units * rank / T, u1 = c.units * (rank + 1) / T;
    for (unsigned u = u0; u < u1; ++u) {
        vx_mt_forward_unit(c, c.unit[u]);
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
        if (c.mode == mt_mode::rows) vx_mt_rows_input_stage0(c, rank, T);
        else vx_mt_input(c, rank, T);
        return;
    case 1:
        if (c.mode == mt_mode::shared) vx_mt_stage0(c, rank, T, 0);
        return;
    case 2:
        vx_mt_units(c, rank, T);
        return;
    case 3:
        if (c.mode == mt_mode::rows) vx_mt_rows_inverse_emit(c, rank, T);
        else if (c.mode == mt_mode::shared) vx_mt_stage0(c, rank, T, 1);
        return;
    case 4:
        if (c.mode == mt_mode::rows) vx_mt_rows_repair(c, rank, T);
        return;
    }
}
template <unsigned B, bool S> static bool vx_mt_has_phase(const vx_mt<B, S> &c, unsigned phase) {
    return phase == 0 || phase == 2 || (phase == 1 && c.mode == mt_mode::shared) ||
           (phase == 3 && c.mode != mt_mode::quarters);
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
        team_barrier(c.tm, rank);
        MT_STAMP(rank, 2 * ph + 1);
    }
    vx_mt_phase(c, 4, rank, T);
    MT_STAMP(rank, 9);
}

// The common part of vx_multiply's set-up: spectra, tail, input tails, wrapped carries.
template <unsigned B, bool S> static void vx_mt_alloc(vx_mt<B, S> &c, uint64_t *r, const uint64_t *a, size_t an,
                                                     const uint64_t *b, size_t bn, const CtTables &t, frame &f,
                                                     bool cyclic) {
    c.t = &t;
    c.pl = t.core;
    c.r = r;
    c.a = a;
    c.b = b;
    c.an = an;
    c.bn = bn;
    c.square = a == b && an == bn;
    c.cyclic = cyclic;
    c.n = t.shape.branch;
    pq16_spectra(f.take((c.square ? 16 : 32) * size_t(t.shape.nfull) + PQ16_SPECTRA_SLACK), t.shape.nfull, c.square,
                 &c.A, &c.D);
    if (S && !cyclic) c.tail = f.template take<uint64_t>(vx_tail_limbs(t.shape));
    c.wrap_a = S && an == cyclic_period(t.shape) ? uint32_t(a[an - 1] >> 63) : 0;
    c.wrap_b = S && bn == cyclic_period(t.shape) ? uint32_t(b[bn - 1] >> 63) : 0;
    q_tail_init(c.tail_a, a, int64_t(an));
    q_tail_init(c.tail_b, b, int64_t(bn));
}
// ... plus the split, with the emit's logical limbs when the frame has room for them (rows mode).
template <unsigned B, bool S> static bool vx_mt_setup(vx_mt<B, S> &c, uint64_t *r, const uint64_t *a, size_t an,
                                                     const uint64_t *b, size_t bn, const CtTables &t, frame &f,
                                                     bool cyclic, unsigned T, mt_mode want = mt_mode::none) {
    if (t.shape.radix != 1) return false;
    vx_mt_alloc(c, r, a, an, b, bn, t, f, cyclic);
    const bool rows_room = T > 1 && f.room(4096) >= mt_rows_bytes(c.n, T) - 4096;  // two page alignments, one spare
    if (vx_mt_plan(c, T, rows_room, want) == mt_mode::none) return false;
    if (c.mode == mt_mode::rows) {
        c.logical_rank = mt_logical_limbs(c.n, T);
        c.logical = static_cast<uint64_t *>(f.take(8 * c.logical_rank * T, 4096));
        c.C = c.L % 8 == 0 ? 8 : 4;
        // staged while the runs are short: 0.77-0.81x of in place at L 4-8, 0.93-0.99x at 16, 1.04-1.09x from 32
        // (claude/mtmul/sweep-staged-1.txt)
        bool staged = c.L <= 16;
#ifdef SBN4_MT_PROFILE
        if (sbn4_mt_staged) staged = sbn4_mt_staged == 2;
#endif
        if (staged) c.staging = static_cast<double *>(f.take(8 * mt_stage_doubles * T, 4096));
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
                                                           ::sbn4::team *tm, unsigned T, unsigned reps, unsigned phase) {
    frame_scope mark(f);
    vx_mt<B, S> c;
    if (!vx_mt_setup(c, nullptr, a, an, a, an, t, f, false, T)) return false;
    c.tm = tm;
    vx_mt_rep<B, S> x{&c, reps, phase};
    team_run(tm, T, vx_mt_rep_region<B, S>, &x);
    return true;
}
#endif

// Test only: the mode a team product of width T takes with `bytes` of scratch (none: no split).
template <unsigned B, bool S> static mt_mode vx_mt_mode_for(const CtTables &t, size_t an, size_t bn, void *scratch,
                                                           size_t bytes, unsigned T) {
    frame f(scratch, bytes);
    vx_mt<B, S> c;
    std::vector<uint64_t> a(an), b(bn);
    if (!vx_mt_setup(c, nullptr, a.data(), an, b.data(), bn, t, f, false, T)) return mt_mode::none;
    return c.mode;
}

// The product on a team of width T (2, 4, 8): false if this shape or width has no split (the caller then runs the
// serial path).
template <unsigned B, bool S> static bool vx_multiply_team(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b,
                                                           size_t bn, const CtTables &t, frame &f, bool cyclic,
                                                           ::sbn4::team *tm, unsigned T, bool &ok) {
    frame_scope mark(f);
    vx_mt<B, S> c;
    if (!vx_mt_setup(c, r, a, an, b, bn, t, f, cyclic, T)) return false;
    c.tm = tm;
    team_run(tm, T, vx_mt_region<B, S>, &c);
    vx_mt_emit(c);
    ok = c.ok;
    return true;
}

// P1-0: the same split executed serially rank by rank (mode `want` where it applies), compared with the serial path's
// spectra after the forward transforms, after the pointwise product and after the inverse, and the products. Returns a
// bit mask of mismatches: 1 forward, 2 pointwise, 4 inverse, 8 product, 16 no split.
template <unsigned B, bool S> static unsigned vx_mt_check(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b,
                                                         size_t bn, const CtTables &t, frame &f, unsigned T,
                                                         mt_mode want) {
    frame_scope mark(f);
    if (t.shape.radix != 1) return 16;
    const unsigned N = t.shape.nfull, n = t.shape.branch;
    const size_t spec = 2 * size_t(N);
    uint64_t *r0 = f.template take<uint64_t>(an + bn);
    vx_mt<B, S> s, c;
    vx_mt_alloc(s, r0, a, an, b, bn, t, f, false);
    if (!vx_mt_setup(c, r, a, an, b, bn, t, f, false, T, want)) return 16;
    unsigned bad = 0;
    // reference: vx_multiply's steps
    if (!s.square) vx_forward<1, B, S>(s.D, b, bn, t);
    vx_forward<1, B, S>(s.A, a, an, t);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 0, k, T);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 1, k, T);
    for (unsigned u = 0; u < c.units; ++u) vx_mt_forward_unit(c, c.unit[u]);
    if (std::memcmp(c.A, s.A, 8 * spec) || (!c.square && std::memcmp(c.D, s.D, 8 * spec))) bad |= 1;
    ct_pointwise<1>(s.A, s.D, t);
    for (unsigned u = 0; u < c.units; ++u) vx_mt_pointwise(c, c.unit[u]);
    if (std::memcmp(c.A, s.A, 8 * spec)) bad |= 2;
    pq16_inv_r8_only(s.A, n, t.core);
    for (unsigned u = 0; u < c.units; ++u) vx_mt_inverse_unit(c, c.unit[u]);
    if (c.mode == mt_mode::rows) {  // the product keeps the inverse stage 0 in its staging blocks: redo it into a copy
        double *back = f.template take<double>(spec);
        for (unsigned k = 0; k < T; ++k) vx_mt_rows_istage0_to(c, k, back);
        if (std::memcmp(back, s.A, 8 * spec)) bad |= 4;
    }
    for (unsigned k = T; k-- > 0;) vx_mt_phase(c, 3, k, T);  // ranks in reverse: the emit parts are independent
    for (unsigned k = T; k-- > 0;) vx_mt_phase(c, 4, k, T);
    if (c.mode != mt_mode::rows && std::memcmp(c.A, s.A, 8 * spec)) bad |= 4;
    s.ok = vx_emit<B, S>(s.r, an + bn, s.A, t, s.tail, N, false);
    vx_mt_emit(c);
    if (!s.ok || !c.ok || std::memcmp(r, r0, 8 * (an + bn))) bad |= 8;
    return bad;
}

}  // namespace sbn4::core::pq16
