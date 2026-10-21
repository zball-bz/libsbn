// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 products on a team (bench/runs/2026-10-22_mt/PLAN.md P1-0 / P1a): the serial floating-point graph cut into
// phases separated by team barriers. Only the order of independent butterflies changes, so the spectra and the
// product are bit-identical to the serial path (pq16_mt_check compares them phase by phase).
//
// This first cut covers the wide-codec CT shapes with radix M = 1 (vx_multiply<B,S>, e.g. ct-16b-M1). After the
// input pass (decode + the radix-4 stem) the four quarters of the branch are independent transforms; one more
// radix-8 level (stage 0, length n/4, split by items over the ranks) cuts them into 32 sub-blocks of H = n/32
// points. The PQ mirror pairs group gl with 3 g0 - 1 - gl inside each octave [g0, 2 g0) of the group index
// (engine.hpp pq16_pw_rng), so the units closed under it are the head unit (blocks 0 and 1, with the head groups
// and every octave below 2 H / 64 groups) and the pairs {a + i, 2a - 1 - i} of each block octave [a, 2a), a = 2, 4,
// 8, 16: 16 units of two blocks. A rank takes whole units: their forward suffix (both operands), the pointwise
// product with the inverse leaves, and the inverse suffix, with no barrier in between. Width 2 uses the quarters
// themselves (d = 0): units {Q0, Q1} (the head unit) and {Q2, Q3} (the octave [G/2, G)), and no stage-0 split.
//
// Phases (multiply; a square has no second operand): input | stage 0 forward (d = 1) | units | stage 0 inverse
// (d = 1) | emit (rank 0, serial in P1a).
#pragma once
#include "team/team.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::core::pq16 {

struct mt_unit {
    uint32_t blk[2];         // sub-blocks of H points
    uint32_t base, gl0, gl1;  // pointwise: octave base (points) and the gl range; base 0 = the head unit
    uint32_t head_groups;     // head unit: the groups [0, head_groups) it covers
};

template <unsigned B, bool S> struct vx_mt {
    const CtTables *t = nullptr;
    const pq16_plan *pl = nullptr;
    pq16_shape sh{};
    uint64_t *r = nullptr;
    const uint64_t *a = nullptr, *b = nullptr;
    size_t an = 0, bn = 0;
    bool square = false, cyclic = false;
    double *A = nullptr, *D = nullptr;
    uint64_t *tail = nullptr;
    alignas(64) uint64_t tail_a[16], tail_b[16];
    uint32_t wrap_a = 0, wrap_b = 0;
    unsigned n = 0, d = 0, H = 0, units = 0;
    mt_unit unit[16];
    ::sbn4::team *tm = nullptr;
    bool ok = false;
};

// The split for width T (2, 4 or 8) of an M = 1 branch n; false when the branch is too small for it.
template <unsigned B, bool S> static bool vx_mt_plan(vx_mt<B, S> &c, unsigned T) {
    const unsigned n = c.n, G = n / 64;
    c.sh = pq16_shape_of(n);
    if (T == 2) {
        if (n < 512) return false;
        c.d = 0;
        c.H = n / 4;
        c.units = 2;
        c.unit[0] = {{0, 1}, 0, 0, 0, G / 2};
        c.unit[1] = {{2, 3}, 64 * (G / 2), G / 2, G / 2 + G / 4, 0};
        return true;
    }
    if (T != 4 && T != 8) return false;
    if (c.sh.cnt < 1 || n / 32 < (c.sh.leaf == 128 ? 128u : 64u)) return false;
    c.d = 1;
    c.H = n / 32;
    const unsigned Gs = c.H / 64;
    c.units = 0;
    c.unit[c.units++] = {{0, 1}, 0, 0, 0, 2 * Gs};
    for (unsigned a = 2; a <= 16; a *= 2)
        for (unsigned i = 0; i < a / 2; ++i)
            c.unit[c.units++] = {{a + i, 2 * a - 1 - i}, 64 * a * Gs, (a + i) * Gs, (a + i + 1) * Gs, 0};
    return true;
}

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

template <unsigned B, bool S> static void vx_mt_emit(vx_mt<B, S> &c) {
    const unsigned N = c.t->shape.nfull;
    c.ok = vx_emit<B, S>(c.r, c.cyclic ? size_t(N) * B / 32 : c.an + c.bn, c.A, *c.t, c.tail,
                         c.cyclic ? unsigned(std::max<size_t>(N, 64 * std::min(c.an, c.bn) / B + 1)) : N, c.cyclic);
}

// The region: every rank runs the phases with a barrier between them; rank 0 emits.
template <unsigned B, bool S> static void vx_mt_region(void *p, unsigned rank, unsigned T) {
    auto &c = *static_cast<vx_mt<B, S> *>(p);
    vx_mt_input(c, rank, T);
    team_barrier(c.tm, rank);
    if (c.d) {
        vx_mt_stage0(c, rank, T, 0);
        team_barrier(c.tm, rank);
    }
    vx_mt_units(c, rank, T);
    team_barrier(c.tm, rank);
    if (c.d) {
        vx_mt_stage0(c, rank, T, 1);
        team_barrier(c.tm, rank);
    }
    if (rank == 0) vx_mt_emit(c);
}

// Set up the context exactly as vx_multiply does (spectra, tail, input tails, wrapped carries).
template <unsigned B, bool S> static bool vx_mt_setup(vx_mt<B, S> &c, uint64_t *r, const uint64_t *a, size_t an,
                                                     const uint64_t *b, size_t bn, const CtTables &t, frame &f,
                                                     bool cyclic, unsigned T) {
    if (t.shape.radix != 1) return false;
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
    if (!vx_mt_plan(c, T)) return false;
    pq16_spectra(f.take((c.square ? 16 : 32) * size_t(t.shape.nfull) + PQ16_SPECTRA_SLACK), t.shape.nfull, c.square,
                 &c.A, &c.D);
    if (S && !cyclic) c.tail = f.template take<uint64_t>(vx_tail_limbs(t.shape));
    c.wrap_a = S && an == cyclic_period(t.shape) ? uint32_t(a[an - 1] >> 63) : 0;
    c.wrap_b = S && bn == cyclic_period(t.shape) ? uint32_t(b[bn - 1] >> 63) : 0;
    q_tail_init(c.tail_a, a, int64_t(an));
    q_tail_init(c.tail_b, b, int64_t(bn));
    return true;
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
// transforms, after the pointwise product and after the inverse, and the products. Returns a bit mask of
// mismatches: 1 forward, 2 pointwise, 4 inverse, 8 product, 16 no split.
template <unsigned B, bool S> static unsigned vx_mt_check(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b,
                                                         size_t bn, const CtTables &t, frame &f, unsigned T) {
    frame_scope mark(f);
    const unsigned N = t.shape.nfull, n = t.shape.branch;
    const size_t spec = 2 * size_t(N);
    uint64_t *r0 = f.template take<uint64_t>(an + bn);
    double *A0 = f.template take<double>(spec), *D0 = f.template take<double>(spec);
    unsigned bad = 0;
    // reference: vx_multiply's steps
    {
        frame_scope m2(f);
        vx_mt<B, S> s;
        if (!vx_mt_setup(s, r0, a, an, b, bn, t, f, false, T)) return 16;
        if (!s.square) vx_forward<1, B, S>(s.D, b, bn, t);
        vx_forward<1, B, S>(s.A, a, an, t);
        std::memcpy(A0, s.A, 8 * spec);
        std::memcpy(D0, s.D, 8 * spec);
        vx_mt<B, S> c;
        {
            frame_scope m3(f);
            vx_mt_setup(c, r, a, an, b, bn, t, f, false, T);
            for (unsigned k = 0; k < T; ++k) vx_mt_input(c, k, T);
            if (c.d)
                for (unsigned k = 0; k < T; ++k) vx_mt_stage0(c, k, T, 0);
            for (unsigned u = 0; u < c.units; ++u) vx_mt_forward_unit(c, c.unit[u]);
            if (std::memcmp(c.A, A0, 8 * spec) || (!c.square && std::memcmp(c.D, D0, 8 * spec))) bad |= 1;
            ct_pointwise<1>(s.A, s.D, t);
            for (unsigned u = 0; u < c.units; ++u) vx_mt_pointwise(c, c.unit[u]);
            if (std::memcmp(c.A, s.A, 8 * spec)) bad |= 2;
            pq16_inv_r8_only(s.A, n, t.core);
            for (unsigned u = 0; u < c.units; ++u) vx_mt_inverse_unit(c, c.unit[u]);
            if (c.d)
                for (unsigned k = 0; k < T; ++k) vx_mt_stage0(c, k, T, 1);
            if (std::memcmp(c.A, s.A, 8 * spec)) bad |= 4;
            vx_mt_emit(s);
            vx_mt_emit(c);
            if (!s.ok || !c.ok || std::memcmp(r, r0, 8 * (an + bn))) bad |= 8;
        }
    }
    return bad;
}

}  // namespace sbn4::core::pq16
