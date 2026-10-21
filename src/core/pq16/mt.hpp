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
//    runs [t0, t1) of L = Q / T tiles; rank r keeps its runs of every (quarter, eighth) in a row buffer of its own
//    (one contiguous, page aligned slab per rank and operand), so the row phases (input + stage 0, inverse stage 0,
//    the emit) write only memory no other rank touches, and the two exchanges of the four-step order are bulk reads:
//    a unit's owner gathers its sub-blocks from the row buffers into the spectrum, the inverse stage 0 reads the
//    spectrum and writes its row buffer. (bench/runs/2026-10-22_mt/claude/probe: 8 cores rewriting 1 KiB chunks
//    dealt round robin over one buffer write 35 GB/s each, contiguous shares 175-181 GB/s; the stage-0 split done in
//    the spectrum itself is such an interleave.)
//  - quarters (width 2 only): the units are the quarters {Q0, Q1} (head) and {Q2, Q3}; no stage-0 split.
//  - shared (fallback for small branches): the stage-0 split in place in the spectrum.
// Phases: input (+ stage 0) | stage 0 (shared) | units | inverse stage 0 | emit (rank 0, serial in P1a).
#pragma once
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

#ifdef SBN4_MT_PROFILE
extern "C" {
extern uint64_t sbn4_mt_stamp[64][16];
extern int sbn4_mt_mode;  // 0 automatic, else force a mode (1 quarters, 2 shared, 3 rows) where it applies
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

// Row buffers of a split: rank r's slab of each operand (doubles; whole pages plus one, so the data can start at the
// spectra's page offsets, 2048 and 2304 bytes, away from the page-aligned root tables: pq16_spectra's 4K aliasing),
// and their scratch bytes.
inline constexpr size_t mt_slab_doubles(unsigned n, unsigned T) { return (2 * size_t(n) / T + 511) / 512 * 512 + 512; }
inline constexpr size_t mt_rows_bytes(unsigned n, unsigned T) { return 2 * 8 * size_t(T) * mt_slab_doubles(n, T) + 8192; }

template <unsigned B, bool S> struct vx_mt {
    const CtTables *t = nullptr;
    const pq16_plan *pl = nullptr;
    pq16_shape sh{};
    uint64_t *r = nullptr;
    const uint64_t *a = nullptr, *b = nullptr;
    size_t an = 0, bn = 0;
    bool square = false, cyclic = false;
    double *A = nullptr, *D = nullptr;    // the spectra (natural layout)
    double *RA = nullptr, *RD = nullptr;  // rows: the row buffers, rank r's slab at + r * slab
    size_t slab = 0;
    uint64_t *tail = nullptr;
    alignas(64) uint64_t tail_a[16], tail_b[16];
    uint32_t wrap_a = 0, wrap_b = 0;
    mt_mode mode = mt_mode::none;
    unsigned n = 0, d = 0, H = 0, units = 0, Q = 0, L = 0;
    mt_unit unit[16];
    ::sbn4::team *tm = nullptr;
    bool ok = false;
};

// The split for width T of an M = 1 branch n (rows_room: the frame has room for row buffers).
template <unsigned B, bool S> static mt_mode vx_mt_plan(vx_mt<B, S> &c, unsigned T, bool rows_room) {
    const unsigned n = c.n, G = n / 64;
    c.sh = pq16_shape_of(n);
    const bool d1 = c.sh.cnt >= 1 && n / 32 >= (c.sh.leaf == 128 ? 128u : 64u);
    const bool rows = d1 && rows_room && n % (1024 * T) == 0;
    mt_mode m = mt_mode::none;
    if (T == 2) m = rows ? mt_mode::rows : n >= 512 ? mt_mode::quarters : mt_mode::none;
    else if (T == 4 || T == 8) m = rows ? mt_mode::rows : d1 ? mt_mode::shared : mt_mode::none;
#ifdef SBN4_MT_PROFILE
    else if (T == 1) m = d1 ? mt_mode::shared : mt_mode::none;  // the d = 1 phases on one rank (profiling only)
    if (sbn4_mt_mode && m != mt_mode::none) {
        const mt_mode want = mt_mode(sbn4_mt_mode);
        if (want == mt_mode::quarters && T == 2) m = want;
        if (want == mt_mode::shared && d1) m = want;
        if (want == mt_mode::rows && rows) m = want;
    }
#endif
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
// Rank `rank`'s tile t (a stage-0 item of its run) of (quarter q, eighth e) in row buffer R.
template <unsigned B, bool S> static double *vx_mt_tile(const vx_mt<B, S> &c, double *R, unsigned rank, unsigned q,
                                                        unsigned e, unsigned t) {
    return R + size_t(rank) * c.slab + 16 * ((size_t(q) * 8 + e) * c.L + (t - c.L * rank));
}
// Ask for ownership of a range ahead of writing it: lines another core read since our last write need an
// invalidation round trip each; issued together they overlap (the stores themselves would take them one by one).
static inline void vx_mt_own(const double *p, size_t doubles) {
    for (size_t i = 0; i < doubles; i += 8) asm volatile("prefetchw %0" ::"m"(p[i]));  // no prfchw in the target flags
}
template <unsigned B, bool S> static void vx_mt_rows_input_stage0(vx_mt<B, S> &c, unsigned rank, unsigned) {
    const unsigned eighth = c.n / 32, t0 = c.L * rank, t1 = t0 + c.L;
#ifndef SBN4_MT_NO_OWN
    vx_mt_own(c.RA + size_t(rank) * c.slab, 512 * c.L);
    if (!c.square) vx_mt_own(c.RD + size_t(rank) * c.slab, 512 * c.L);
#endif
    for (unsigned e = 0; e < 8; ++e)
        for (unsigned j = e * eighth + 8 * t0; j < e * eighth + 8 * t1; j += 32) {
            const unsigned t = (j - e * eighth) / 8;
            if (!c.square) {
                double *const dst[4] = {vx_mt_tile(c, c.RD, rank, 0, e, t), vx_mt_tile(c, c.RD, rank, 1, e, t),
                                        vx_mt_tile(c, c.RD, rank, 2, e, t), vx_mt_tile(c, c.RD, rank, 3, e, t)};
                vx_input_pair_to<B, S>(dst, c.b, c.bn, c.tail_b, c.n, j, 0, *c.pl, c.wrap_b);
                vx_input_pair_to<B, S>(dst, c.b, c.bn, c.tail_b, c.n, j, 2, *c.pl, c.wrap_b);
            }
            double *const dst[4] = {vx_mt_tile(c, c.RA, rank, 0, e, t), vx_mt_tile(c, c.RA, rank, 1, e, t),
                                    vx_mt_tile(c, c.RA, rank, 2, e, t), vx_mt_tile(c, c.RA, rank, 3, e, t)};
            vx_input_pair_to<B, S>(dst, c.a, c.an, c.tail_a, c.n, j, 0, *c.pl, c.wrap_a);
            vx_input_pair_to<B, S>(dst, c.a, c.an, c.tail_a, c.n, j, 2, *c.pl, c.wrap_a);
        }
    MT_STAMP(rank, 10);
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    for (int x = c.square ? 1 : 0; x < 2; ++x) {
        double *R = x ? c.RA : c.RD;
        for (unsigned q = 0; q < 4; ++q)
            for (unsigned t = t0; t < t1; ++t) {
                double *p[8];
                for (unsigned e = 0; e < 8; ++e) p[e] = vx_mt_tile(c, R, rank, q, e, t);
                vx_mt_r8_item(p, p, tw + t * tws, twc, 0);
            }
    }
}
// A unit's owner copies its sub-blocks' runs from every rank's row buffer into the spectra.
template <unsigned B, bool S> static void vx_mt_rows_gather(vx_mt<B, S> &c, const mt_unit &u, unsigned T) {
    for (unsigned k = 0; k < 2; ++k) {
        const unsigned b = u.blk[k], q = b / 8, e = b % 8;
        for (int x = c.square ? 1 : 0; x < 2; ++x) {
            double *R = x ? c.RA : c.RD, *X = x ? c.A : c.D;
            double *to = X + 2 * (size_t(q) * (c.n / 4) + size_t(e) * (c.n / 32));
            for (unsigned rk = 0; rk < T; ++rk)
                std::memcpy(to + 16 * size_t(c.L) * rk, vx_mt_tile(c, R, rk, q, e, c.L * rk), 128 * size_t(c.L));
        }
    }
}
template <unsigned B, bool S> static void vx_mt_rows_istage0(vx_mt<B, S> &c, unsigned rank, unsigned) {
    const unsigned t0 = c.L * rank, t1 = t0 + c.L;
    const uint32_t len = c.sh.len[0];
    const double *tw = c.pl->tw8[__builtin_ctz(len)];
    const int twc = pq16_twc(len);
    const size_t tws = pq16_tw_step(twc);
    for (unsigned q = 0; q < 4; ++q)
        for (unsigned t = t0; t < t1; ++t) {
            const double *in[8];
            double *out[8];
            for (unsigned e = 0; e < 8; ++e) {
                in[e] = c.A + 2 * (size_t(q) * (c.n / 4) + size_t(e) * (c.n / 32)) + 16 * size_t(t);
                out[e] = vx_mt_tile(c, c.RA, rank, q, e, t);
            }
            vx_mt_r8_item(in, out, tw + t * tws, twc, 1);
        }
}
// vx_emit for M = 1 reading the quarters of each segment from the row buffers (segments within one run).
template <unsigned B, bool S> static bool vx_mt_rows_emit(vx_mt<B, S> &c) {
    const CtTables &t = *c.t;
    const unsigned n = c.n, N = t.shape.nfull, fronts = 4, len = n / 4, eighth = n / 32;
    const size_t size = c.cyclic ? size_t(N) * B / 32 : c.an + c.bn;
    const unsigned terms = c.cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(c.an, c.bn) / B + 1)) : N;
    q_chain chains[7]{};
    const size_t limbs_front = size_t(len) * B / 32;
    vx_fronts<B, S> fr(c.r, size, c.tail, fronts, limbs_front, terms);
    if (!c.cyclic) fr.init(chains[0]);
    alignas(64) qcv stage[7 * vx_seg / 8];
    const unsigned seg = std::min(vx_seg, 8 * c.L);
    for (unsigned j0 = 0; j0 < len; j0 += seg) {
        const unsigned e = j0 / eighth, tt = (j0 - e * eighth) / 8, rank = tt / c.L;
        const double *const qp[4] = {vx_mt_tile(c, c.RA, rank, 0, e, tt), vx_mt_tile(c, c.RA, rank, 1, e, tt),
                                     vx_mt_tile(c, c.RA, rank, 2, e, tt), vx_mt_tile(c, c.RA, rank, 3, e, tt)};
        vx_r22_out_at(stage, qp, j0, seg, n, *c.pl);
        for (unsigned s = 0; s < fronts; ++s)
            vx_pack_seg<B, S>(fr, chains[s], s, stage + s * (vx_seg / 8), size_t(s) * len + j0, seg);
    }
    if (c.cyclic) return q_chains_close_cyc(c.r, int64_t(size), chains, fronts, limbs_front) != 0;
    return fr.close(chains, fronts, limbs_front);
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
        if (c.mode == mt_mode::rows) vx_mt_rows_gather(c, c.unit[u], T);
        vx_mt_forward_unit(c, c.unit[u]);
        vx_mt_pointwise(c, c.unit[u]);
        vx_mt_inverse_unit(c, c.unit[u]);
    }
}

template <unsigned B, bool S> static void vx_mt_emit(vx_mt<B, S> &c) {
    if (c.mode == mt_mode::rows) {
        c.ok = vx_mt_rows_emit(c);
        return;
    }
    const unsigned N = c.t->shape.nfull;
    c.ok = vx_emit<B, S>(c.r, c.cyclic ? size_t(N) * B / 32 : c.an + c.bn, c.A, *c.t, c.tail,
                         c.cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(c.an, c.bn) / B + 1)) : N, c.cyclic);
}

// Phase k of rank `rank`: 0 input (+ stage 0 in rows mode), 1 stage 0 (shared), 2 units, 3 inverse stage 0.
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
        if (c.mode == mt_mode::rows) vx_mt_rows_istage0(c, rank, T);
        else if (c.mode == mt_mode::shared) vx_mt_stage0(c, rank, T, 1);
        return;
    }
}
template <unsigned B, bool S> static bool vx_mt_has_phase(const vx_mt<B, S> &c, unsigned phase) {
    return phase == 0 || phase == 2 || (phase == 1 && c.mode == mt_mode::shared) ||
           (phase == 3 && c.mode != mt_mode::quarters);
}

// The region: every rank runs the phases with a barrier after each; rank 0 emits.
// Stamps: 2k at the start of phase k, 2k + 1 after its barrier (k = 0..3), 9 after the emit, 10 input done (rows).
template <unsigned B, bool S> static void vx_mt_region(void *p, unsigned rank, unsigned T) {
    auto &c = *static_cast<vx_mt<B, S> *>(p);
    for (unsigned ph = 0; ph < 4; ++ph) {
        MT_STAMP(rank, 2 * ph);
        if (!vx_mt_has_phase(c, ph)) continue;
        vx_mt_phase(c, ph, rank, T);
        team_barrier(c.tm, rank);
        MT_STAMP(rank, 2 * ph + 1);
    }
    if (rank == 0) vx_mt_emit(c);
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
// ... plus the split, with row buffers when the frame has room for them (rows mode).
template <unsigned B, bool S> static bool vx_mt_setup(vx_mt<B, S> &c, uint64_t *r, const uint64_t *a, size_t an,
                                                     const uint64_t *b, size_t bn, const CtTables &t, frame &f,
                                                     bool cyclic, unsigned T) {
    if (t.shape.radix != 1) return false;
    vx_mt_alloc(c, r, a, an, b, bn, t, f, cyclic);
    const bool rows_room = T > 1 && f.room(4096) >= 2 * 8 * size_t(T) * mt_slab_doubles(c.n, T);  // whole pages: one alignment
    if (vx_mt_plan(c, T, rows_room) == mt_mode::none) return false;
    if (c.mode == mt_mode::rows) {
        c.slab = mt_slab_doubles(c.n, T);
        c.RA = static_cast<double *>(f.take(8 * c.slab * T, 4096)) + 256;
        c.RD = c.square ? c.RA : static_cast<double *>(f.take(8 * c.slab * T, 4096)) + 288;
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
    ok = c.ok;
    return true;
}

// P1-0: the same split executed serially rank by rank, compared with the serial path's spectra after the forward
// transforms, after the pointwise product and after the inverse (rows: the row buffers put back in place), and the
// products. Returns a bit mask of mismatches: 1 forward, 2 pointwise, 4 inverse, 8 product, 16 no split.
template <unsigned B, bool S> static unsigned vx_mt_check(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b,
                                                         size_t bn, const CtTables &t, frame &f, unsigned T) {
    frame_scope mark(f);
    if (t.shape.radix != 1) return 16;
    const unsigned N = t.shape.nfull, n = t.shape.branch;
    const size_t spec = 2 * size_t(N);
    uint64_t *r0 = f.template take<uint64_t>(an + bn);
    double *back = f.template take<double>(spec);
    vx_mt<B, S> s, c;
    vx_mt_alloc(s, r0, a, an, b, bn, t, f, false);
    if (!vx_mt_setup(c, r, a, an, b, bn, t, f, false, T)) return 16;
    unsigned bad = 0;
    // reference: vx_multiply's steps
    if (!s.square) vx_forward<1, B, S>(s.D, b, bn, t);
    vx_forward<1, B, S>(s.A, a, an, t);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 0, k, T);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 1, k, T);
    for (unsigned u = 0; u < c.units; ++u) {
        if (c.mode == mt_mode::rows) vx_mt_rows_gather(c, c.unit[u], T);
        vx_mt_forward_unit(c, c.unit[u]);
    }
    if (std::memcmp(c.A, s.A, 8 * spec) || (!c.square && std::memcmp(c.D, s.D, 8 * spec))) bad |= 1;
    ct_pointwise<1>(s.A, s.D, t);
    for (unsigned u = 0; u < c.units; ++u) vx_mt_pointwise(c, c.unit[u]);
    if (std::memcmp(c.A, s.A, 8 * spec)) bad |= 2;
    pq16_inv_r8_only(s.A, n, t.core);
    for (unsigned u = 0; u < c.units; ++u) vx_mt_inverse_unit(c, c.unit[u]);
    for (unsigned k = 0; k < T; ++k) vx_mt_phase(c, 3, k, T);
    const double *got = c.A;
    if (c.mode == mt_mode::rows) {
        for (unsigned q = 0; q < 4; ++q)
            for (unsigned e = 0; e < 8; ++e)
                for (unsigned rk = 0; rk < T; ++rk)
                    std::memcpy(back + 2 * (size_t(q) * (n / 4) + size_t(e) * (n / 32)) + 16 * size_t(c.L) * rk,
                                vx_mt_tile(c, c.RA, rk, q, e, c.L * rk), 128 * size_t(c.L));
        got = back;
    }
    if (std::memcmp(got, s.A, 8 * spec)) bad |= 4;
    s.ok = vx_emit<B, S>(s.r, an + bn, s.A, t, s.tail, N, false);
    vx_mt_emit(c);
    if (!s.ok || !c.ok || std::memcmp(r, r0, 8 * (an + bn))) bad |= 8;
    return bad;
}

}  // namespace sbn4::core::pq16
