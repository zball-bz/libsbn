/* SPDX-License-Identifier: LGPL-3.0-or-later
 * Ported from libsbn v3 src/backend/pq16/engine.hpp: namespace, include paths, checks and the
 * frame adapter only. */
/* Imported from libsbn/include/sbn/detail/engine/pq16.h; retain v2 numerical guards. Tables/frame/team are explicit. */
#pragma once
#include "core/pq16/roots.hpp"
#include "core/pq16/root_bank.hpp"
namespace sbn4::core::pq16 {
#ifndef PQ16_PFA_PARALLEL
#define PQ16_PFA_PARALLEL 0
#endif
#ifndef PQ16_PFA_FINE
#define PQ16_PFA_FINE 0
#endif
// pq16.h - AVX-512 PQ FFT bigint multiply (clean rewrite of fft16.h).
// u64-limb I/O, u16-digit internals. Public entry:
//   pq16_mul_r(rp, ap, an, bp, bn, scratch*)  /  pq16_mul(...) [thread scratch]
// returns 1 on success, 0 if an+bn is outside the supported band (caller
// falls back to the toom route). Persistent twiddle tables live in a
// thread-local plan; ALL per-call workspace comes from scratch.h.
//
// ---- algorithm + optimization inventory (every choice was pinned by
//      microbench + full-mul A/B on the fft16.h ancestor; see bench/) ----
//
// codec    operands are consumed as u16 digits (4 per limb). N complex =
//          2*(an+bn) via even/odd packing and PQ real-convolution recovery:
//          digits (2k, 2k+1) form
//          one complex point, the pointwise step evaluates the product at
//          partner pairs (k, N/2-k) sharing cross-terms (pq_eval_pair).
//          Scale 1/N is folded into the pointwise constants.
// layout   AoSoV tiles of 8 complex per zmm pair [re0..7 | im0..7], 128 B.
//          Forward is DIF, root e^{+2*pi*i/N}, natural in / bit-reversed out.
// stages   fwd: fused u16-decode + radix-2^2 unroll-2 at len N (operands are
//          read straight from the caller's buffers with fault-suppressed
//          masked tails -- no zero-padded copy) -> radix-2^3 passes -> leaf.
//          leaf 32x2/64/128 by lg(n) parity: across-stage + 8x8 transpose +
//          lane-parallel DFT8. Leaves skip the transpose-back ("pi layout"):
//          stored tile q lane t = canonical-BR position t*8+q; the pointwise
//          table is built in pi order and the inverse leaves consume pi
//          directly, so both transposes cancel out of the transform.
//          pointwise is fused with the inverse leaves (mirror group pairs
//          multiplied then immediately inverse-leafed cache-hot); the final
//          inverse radix-2^2 at len N is fused with the u16 emit and a
//          base-2^64 SWAR carry chain per quarter-front + junction fixups,
//          so no canonical coefficient array is ever materialized.
// tables   tw22[lg]/tw8[lg] keyed by stage length, shared across transform
//          sizes; PQ g-table is prefix-stable in canonical-BR index, so the
//          largest build serves every smaller n as a prefix. Stage lengths
//          >= 2^PQ16_TWC_MIN_LG store COMPACT tables (2x smaller; squares
//          derived in-kernel by short-depth reconstruction) -- a few cmuls per group against
//          megabytes of table stream at the DRAM-bound sizes. (A 4x scheme
//          deriving W4 = (W1^2)^2 at ~3 ulp failed v3's adversarial probe
//          at the 2^19 cap by one rounding flip -- do not revisit blindly.)
// blocking r8 stages run through a recursive 3-tier ladder (~L3/L2/L1):
//          stages longer than the tier run as full-span sweeps, everything
//          below recurses per chunk, so each chunk finishes its remaining
//          stages + leaves (and on the inverse side starts them) while
//          cache-resident.
// PFA      Good-Thomas M in {3,5,7} x pow2 branch fills the octave between
//          powers of two (worst-case grid padding 14% instead of 100%).
//          M=3 input decodes 3 stripes with constant lane-residue masked
//          merges; M=5/7 use the twiddle-fixup form (y_b(l) = sum_s w^{b r_s}
//          w^{b l} t_s(l)) with stripe pointers held in residue order so the
//          per-iter relabel is pure GPR renaming and all vector slots are
//          compile-time constants. Pointwise pairs branch b with branch M-b
//          (antipodal mirror) rotating the shared g-table by omega_M^b.
//          M=5/7 emit pre-rotates by conj(w^{b l}) and stages both sub-tiles
//          in an L1 buffer (the register-resident variant spills at M=7).
//          Losing variants removed: radix-3x2 fused input/emit (-6..9%),
//          register-rotating emit (spills), see fft16.h history.
// gates    pow2/PFA-3/5 hold to 2^17; PFA-7 capped at 2^16. All empirical;
//          v4 admits only the shapes the measured envelope records
//          (docs/proofs/pq16-envelope.md). (v3's centered codec for
//          2^17 < N <= 2^19 was removed in v4 2026-10-20: no admitted shape.)






// double-vector companions to the types.h macro set (aligned forms; every
// tile is 64-byte aligned by construction)
#define load_dvec(p)     sb__fn(load_pd)((const void *)(p))
#define store_dvec(p, v) sb__fn(store_pd)((void *)(p), (v))
#define fmadd(a, b, c)   sb__fn(fmadd_pd)((a), (b), (c))
#define fmsub(a, b, c)   sb__fn(fmsub_pd)((a), (b), (c))
#define fnmadd(a, b, c)  sb__fn(fnmadd_pd)((a), (b), (c))   /* -(a*b) + c */
#define fnmsub(a, b, c)  sb__fn(fnmsub_pd)((a), (b), (c))   /* -(a*b) - c */
#define permd(idx, a)    sb__fn(permutexvar_pd)((idx), (a))

// ------------------------------------------------------------------
// complex tile: 8 complex per zmm pair
// ------------------------------------------------------------------
typedef struct { sb_dvec re, im; } qcv;

static inline qcv q_ld(const double *p){
    qcv r = { load_dvec(p), load_dvec(p + 8) };
    return r;
}
static inline void q_st(double *p, qcv x){
    store_dvec(p, x.re); store_dvec(p + 8, x.im);
}
static inline qcv q_add(qcv a, qcv b){
    qcv r = { sb_add(a.re, b.re), sb_add(a.im, b.im) };
    return r;
}
static inline qcv q_sub(qcv a, qcv b){
    qcv r = { sb_sub(a.re, b.re), sb_sub(a.im, b.im) };
    return r;
}
static inline qcv q_mul(qcv a, qcv w){            // a * w
    qcv r = { fmsub(a.re, w.re, sb_mul(a.im, w.im)),
              fmadd(a.re, w.im, sb_mul(a.im, w.re)) };
    return r;
}
static inline qcv q_mulc(qcv a, qcv w){           // a * conj(w)
    qcv r = { fmadd(a.im, w.im, sb_mul(a.re, w.re)),
              fmsub(a.im, w.re, sb_mul(a.re, w.im)) };
    return r;
}
// The +-i factors are folded into the neighbouring products and sums instead of a
// separate 0 - x (which the compiler must keep for the sign of zero): the same
// roundings as the unfolded forms, so every nonzero value is bit-identical; only
// the sign of an exact zero can differ, which no later operation or the final
// rounding can see.
static inline qcv q_mulj(qcv a, qcv w){           // a * (i w)
    qcv r = { fnmsub(a.re, w.im, sb_mul(a.im, w.re)),
              fmsub(a.re, w.re, sb_mul(a.im, w.im)) };
    return r;
}
static inline qcv q_mulcj(qcv a, qcv w){          // a * conj(i w)
    qcv r = { fmsub(a.im, w.re, sb_mul(a.re, w.im)),
              fnmsub(a.im, w.im, sb_mul(a.re, w.re)) };
    return r;
}
static inline qcv q_mjmulc(qcv a, qcv w){         // (-i a) * conj(w)
    qcv r = { fnmadd(a.re, w.im, sb_mul(a.im, w.re)),
              fnmsub(a.re, w.re, sb_mul(a.im, w.im)) };
    return r;
}
static inline qcv q_rev(qcv a){                   // lane reverse
    const sb_vec ix = sb_setr_64(7, 6, 5, 4, 3, 2, 1, 0);
    qcv r = { permd(ix, a.re), permd(ix, a.im) };
    return r;
}

#define PQ16_C8 0x1.6a09e667f3bcdp-1  /* correctly rounded cos(pi/4) */

// rot8[t](a) = a * e^{+2*pi*i*t/8}, t = 1, 3 (t = 0 id, t = 2 = q_j)
static inline qcv q_rot81(qcv a){
    const sb_dvec c = sb_set1_d(PQ16_C8);
    qcv r = { sb_mul(c, sb_sub(a.re, a.im)), sb_mul(c, sb_add(a.re, a.im)) };
    return r;
}
// ------------------------------------------------------------------
// radix-2^2 quad butterflies -- THE shared primitive: the fused input,
// in-memory r22 passes, r8 stages, all leaves and the fused emit are
// instances of these two on different twiddle sets.
// DIF forward: v = { x0+x2+(x1+x3),  ((x0+x2)-(x1+x3))w2,
//                    (x0-x2)w1+(x1-x3)jw1,  ((x0-x2)w1-(x1-x3)jw1)w2 }
// ------------------------------------------------------------------
static inline void q_bf4(qcv v[4], qcv w1, qcv w2){
    qcv b0 = q_add(v[0], v[2]), b2 = q_mul(q_sub(v[0], v[2]), w1);
    qcv b1 = q_add(v[1], v[3]), b3 = q_mulj(q_sub(v[1], v[3]), w1);
    v[0] = q_add(b0, b1); v[1] = q_mul(q_sub(b0, b1), w2);
    v[2] = q_add(b2, b3); v[3] = q_mul(q_sub(b2, b3), w2);
}
static inline void q_ibf4(qcv v[4], qcv w1, qcv w2){
    qcv s  = q_mulc(v[1], w2);
    qcv b0 = q_add(v[0], s), b1 = q_sub(v[0], s);
    s      = q_mulc(v[3], w2);
    qcv b2 = q_add(v[2], s), b3 = q_sub(v[2], s);
    s = q_mulc(b2, w1);
    v[0] = q_add(b0, s); v[2] = q_sub(b0, s);
    s = q_mulcj(b3, w1);
    v[1] = q_add(b1, s); v[3] = q_sub(b1, s);
}

// Zero-upper-half specializations of q_bf4 (exact when omitted quarters are +0.0).
static inline void q_bf4_z23(qcv v[4], qcv a0, qcv a1, qcv w1, qcv w2){
    qcv b2 = q_mul(a0, w1);
    qcv b3 = q_mulj(a1, w1);
    v[0] = q_add(a0, a1);
    v[1] = q_mul(q_sub(a0, a1), w2);
    v[2] = q_add(b2, b3);
    v[3] = q_mul(q_sub(b2, b3), w2);
}
static inline void q_bf4_z123(qcv v[4], qcv a0, qcv w1, qcv w2){
    qcv b2 = q_mul(a0, w1);
    v[0] = a0;
    v[1] = q_mul(a0, w2);
    v[2] = b2;
    v[3] = q_mul(b2, w2);
}

// radix-4 forms of the same two levels: the 4-point DFT (bit-reversed slot order), then
// the roots of slots 1..3 (w^2, w^1, w^3) -- three products per quad instead of four.
static inline void q_bf4r(qcv v[4], qcv w1, qcv w2, qcv w3){
    qcv a = q_add(v[0], v[2]), b = q_sub(v[0], v[2]);
    qcv c = q_add(v[1], v[3]), d = q_sub(v[1], v[3]);
    v[0] = q_add(a, c);
    v[1] = q_mul(q_sub(a, c), w2);
    v[2] = q_mul(qcv{ sb_sub(b.re, d.im), sb_add(b.im, d.re) }, w1);   // b + i d
    v[3] = q_mul(qcv{ sb_add(b.re, d.im), sb_sub(b.im, d.re) }, w3);   // b - i d
}
static inline void q_ibf4r(qcv v[4], qcv w1, qcv w2, qcv w3){
    qcv y2 = q_mulc(v[1], w2), y1 = q_mulc(v[2], w1), y3 = q_mulc(v[3], w3);
    qcv a = q_add(v[0], y2), b = q_sub(v[0], y2);
    qcv c = q_add(y1, y3), d = q_sub(y1, y3);
    v[0] = q_add(a, c); v[2] = q_sub(a, c);
    v[1] = qcv{ sb_add(b.re, d.im), sb_sub(b.im, d.re) };              // b - i d
    v[3] = qcv{ sb_sub(b.re, d.im), sb_add(b.im, d.re) };              // b + i d
}

// radix-2^3 on 8 tiles: level-1 split (W1/W1o rotations) + two quads.
// Outputs: v[0..3] = even half, v[4..7] = odd half (DIF slot order).
static inline void q_bf8(qcv v[8], qcv W1, qcv W1o, qcv W2, qcv W4){
    qcv e[4], o[4];
    e[0] = q_add(v[0], v[4]); e[1] = q_add(v[1], v[5]);
    e[2] = q_add(v[2], v[6]); e[3] = q_add(v[3], v[7]);
    o[0] = q_mul(q_sub(v[0], v[4]), W1);
    o[1] = q_mul(q_sub(v[1], v[5]), W1o);
    o[2] = q_mulj(q_sub(v[2], v[6]), W1);
    o[3] = q_mulj(q_sub(v[3], v[7]), W1o);
    q_bf4(e, W2, W4);
    q_bf4(o, W2, W4);
    for(int i = 0; i < 4; ++i){ v[i] = e[i]; v[4 + i] = o[i]; }
}
static inline void q_ibf8(qcv v[8], qcv W1, qcv W1o, qcv W2, qcv W4){
    q_ibf4(v, W2, W4);
    q_ibf4(v + 4, W2, W4);
    qcv o0 = q_mulc(v[4], W1);
    qcv o1 = q_mulc(v[5], W1o);
    qcv o2 = q_mjmulc(v[6], W1);
    qcv o3 = q_mjmulc(v[7], W1o);
    qcv e0 = v[0], e1 = v[1], e2 = v[2], e3 = v[3];
    v[0] = q_add(e0, o0); v[4] = q_sub(e0, o0);
    v[1] = q_add(e1, o1); v[5] = q_sub(e1, o1);
    v[2] = q_add(e2, o2); v[6] = q_sub(e2, o2);
    v[3] = q_add(e3, o3); v[7] = q_sub(e3, o3);
}

// ------------------------------------------------------------------
// 8x8 double transpose (24 shuffles)
// ------------------------------------------------------------------
static inline void q_tr8(sb_dvec r[8]){
    sb_dvec t0 = sb__fn(unpacklo_pd)(r[0], r[1]);
    sb_dvec t1 = sb__fn(unpackhi_pd)(r[0], r[1]);
    sb_dvec t2 = sb__fn(unpacklo_pd)(r[2], r[3]);
    sb_dvec t3 = sb__fn(unpackhi_pd)(r[2], r[3]);
    sb_dvec t4 = sb__fn(unpacklo_pd)(r[4], r[5]);
    sb_dvec t5 = sb__fn(unpackhi_pd)(r[4], r[5]);
    sb_dvec t6 = sb__fn(unpacklo_pd)(r[6], r[7]);
    sb_dvec t7 = sb__fn(unpackhi_pd)(r[6], r[7]);

    sb_dvec v0 = sb__fn(shuffle_f64x2)(t0, t2, 0x44);  // cols 0,2 lo
    sb_dvec v1 = sb__fn(shuffle_f64x2)(t4, t6, 0x44);
    sb_dvec v2 = sb__fn(shuffle_f64x2)(t0, t2, 0xEE);  // cols 4,6 hi
    sb_dvec v3 = sb__fn(shuffle_f64x2)(t4, t6, 0xEE);
    sb_dvec v4 = sb__fn(shuffle_f64x2)(t1, t3, 0x44);  // cols 1,3
    sb_dvec v5 = sb__fn(shuffle_f64x2)(t5, t7, 0x44);
    sb_dvec v6 = sb__fn(shuffle_f64x2)(t1, t3, 0xEE);  // cols 5,7
    sb_dvec v7 = sb__fn(shuffle_f64x2)(t5, t7, 0xEE);

    r[0] = sb__fn(shuffle_f64x2)(v0, v1, 0x88);
    r[2] = sb__fn(shuffle_f64x2)(v0, v1, 0xDD);
    r[4] = sb__fn(shuffle_f64x2)(v2, v3, 0x88);
    r[6] = sb__fn(shuffle_f64x2)(v2, v3, 0xDD);
    r[1] = sb__fn(shuffle_f64x2)(v4, v5, 0x88);
    r[3] = sb__fn(shuffle_f64x2)(v4, v5, 0xDD);
    r[5] = sb__fn(shuffle_f64x2)(v6, v7, 0x88);
    r[7] = sb__fn(shuffle_f64x2)(v6, v7, 0xDD);
}
static inline void q_tr8cv(qcv v[8]){
    sb_dvec re[8], im[8];
    for(int i = 0; i < 8; ++i){ re[i] = v[i].re; im[i] = v[i].im; }
    q_tr8(re); q_tr8(im);
    for(int i = 0; i < 8; ++i){ v[i].re = re[i]; v[i].im = im[i]; }
}

// ------------------------------------------------------------------
// lane-parallel 8-point DFT across 8 vectors (DIF, e^{+} root, outputs
// in sequential = bit-reversed slot order). Unscaled inverse.
// ------------------------------------------------------------------
static inline void q_dft8(qcv v[8]){
    // The e^{pi i/4} factor c of the odd-index rotations is applied once, by the FMAs of the
    // last level: o1 + o3 = c (u1 + u3), i (o1 - o3) = c i (u1 - u3) with u1 = (1 + i) d1,
    // u3 = (-1 + i) d3.
    const sb_dvec c = sb_set1_d(PQ16_C8);
    qcv e0 = q_add(v[0], v[4]), o0 = q_sub(v[0], v[4]);
    qcv e1 = q_add(v[1], v[5]), d1 = q_sub(v[1], v[5]);
    qcv e2 = q_add(v[2], v[6]);
    qcv o2 = { sb_sub(v[6].im, v[2].im), sb_sub(v[2].re, v[6].re) };   // i (v2 - v6)
    qcv e3 = q_add(v[3], v[7]), d3 = q_sub(v[3], v[7]);
    sb_dvec u1r = sb_sub(d1.re, d1.im), u1i = sb_add(d1.re, d1.im);    // u1
    sb_dvec a3 = sb_add(d3.re, d3.im), b3 = sb_sub(d3.re, d3.im);      // u3 = (-a3, b3)
    qcv s1 = { sb_sub(u1r, a3), sb_add(u1i, b3) };                     // u1 + u3
    qcv t1 = { sb_sub(b3, u1i), sb_add(u1r, a3) };                     // i (u1 - u3)

    qcv ee0 = q_add(e0, e2), eo0 = q_sub(e0, e2);
    qcv ee1 = q_add(e1, e3);
    qcv eo1 = { sb_sub(e3.im, e1.im), sb_sub(e1.re, e3.re) };          // i (e1 - e3)
    qcv oe0 = q_add(o0, o2), oo0 = q_sub(o0, o2);

    v[0] = q_add(ee0, ee1); v[1] = q_sub(ee0, ee1);
    v[2] = q_add(eo0, eo1); v[3] = q_sub(eo0, eo1);
    v[4] = qcv{ fmadd(c, s1.re, oe0.re), fmadd(c, s1.im, oe0.im) };
    v[5] = qcv{ fnmadd(c, s1.re, oe0.re), fnmadd(c, s1.im, oe0.im) };
    v[6] = qcv{ fmadd(c, t1.re, oo0.re), fmadd(c, t1.im, oo0.im) };
    v[7] = qcv{ fnmadd(c, t1.re, oo0.re), fnmadd(c, t1.im, oo0.im) };
}
static inline void q_idft8(qcv v[8]){
    qcv ee0 = q_add(v[0], v[1]), ee1 = q_sub(v[0], v[1]);
    qcv eo0 = q_add(v[2], v[3]), eo1 = q_sub(v[2], v[3]);
    qcv oe0 = q_add(v[4], v[5]), oe1 = q_sub(v[4], v[5]);
    qcv oo0 = q_add(v[6], v[7]), oo1 = q_sub(v[6], v[7]);

    qcv e0 = q_add(ee0, eo0), e2 = q_sub(ee0, eo0);
    qcv e1 = { sb_add(ee1.re, eo1.im), sb_sub(ee1.im, eo1.re) };       // ee1 - i eo1
    qcv e3 = { sb_sub(ee1.re, eo1.im), sb_add(ee1.im, eo1.re) };       // ee1 + i eo1
    qcv o0 = q_add(oe0, oo0), o2 = q_sub(oe0, oo0);
    qcv o1 = { sb_add(oe1.re, oo1.im), sb_sub(oe1.im, oo1.re) };
    qcv o3 = { sb_sub(oe1.re, oo1.im), sb_add(oe1.im, oo1.re) };

    // e^{-pi i/4} o1 = c g1 and e^{-3 pi i/4} o3 = c (p3, -q3), applied by the last level's FMAs
    const sb_dvec c = sb_set1_d(PQ16_C8);
    sb_dvec g1r = sb_add(o1.re, o1.im), g1i = sb_sub(o1.im, o1.re);
    sb_dvec p3 = sb_sub(o3.im, o3.re), q3 = sb_add(o3.re, o3.im);
    v[0] = q_add(e0, o0); v[4] = q_sub(e0, o0);
    v[1] = qcv{ fmadd(c, g1r, e1.re), fmadd(c, g1i, e1.im) };
    v[5] = qcv{ fnmadd(c, g1r, e1.re), fnmadd(c, g1i, e1.im) };
    v[2] = qcv{ sb_add(e2.re, o2.im), sb_sub(e2.im, o2.re) };        // e2 - i o2
    v[6] = qcv{ sb_sub(e2.re, o2.im), sb_add(e2.im, o2.re) };        // e2 + i o2
    v[3] = qcv{ fmadd(c, p3, e3.re), fnmadd(c, q3, e3.im) };
    v[7] = qcv{ fnmadd(c, p3, e3.re), fmadd(c, q3, e3.im) };
}

// ------------------------------------------------------------------
// plan: persistent twiddle tables + decode shuffles (thread-local,
// grown once, shared across transform sizes). NO per-call workspace
// lives here -- that comes from scratch.
// ------------------------------------------------------------------
#define PQ16_MAX_R8 4
#define PQ16_MAX_LG 21

// per-transform stage shape, derived from lg(n) alone
typedef struct {
    uint32_t leaf;               // 32, 64 or 128
    uint32_t cnt;                // number of r8 ancestor stages
    uint32_t len[PQ16_MAX_R8];   // their lengths, descending
} pq16_shape;

static inline pq16_shape pq16_shape_of(uint32_t n){
    unsigned lgn = (unsigned)__builtin_ctz(n);
    pq16_shape s;
    if(lgn == 6){ s.leaf = 64; s.cnt = 0; return s; }   // branch 64 (wide-codec odd radix, 2026-09-09): the leaf alone, no radix-4 stem
    uint32_t leaf_lg = 5u + ((lgn - 7u) % 3u);    // branch >= 128; the radix-4 stem feeds 32/64/128 leaves
    s.leaf = 1u << leaf_lg;
    s.cnt  = (lgn - 2u - leaf_lg) / 3u;
    uint32_t len = n / 4u;
    for(uint32_t i = 0; i < s.cnt; ++i, len /= 8u) s.len[i] = len;
    return s;
}

// Leaf, head, PFA lane-fixup and decode constants. None depends on the
// transform size, so one constant-initialized copy serves every plan
// (v4 2026-10-20: v3 rebuilt them per plan, ~230 extended-precision roots,
// ~180 ns of the ~230 ns preparation of every product). root_bank::root
// composes the same seeds with the same final rounding as pq16_root;
// pq16_envelope compares every entry with pq16_root.
struct pq16_consts {
    alignas(64) double l32w[3 * 16];   // w1, w2, w3 at len 32
    alignas(64) double l64t[7 * 16];   // radix-8 output roots at len 64: slot s = 1..7, lane l = w^(l*bitrev3(s))
    alignas(64) double l128w[12 * 16]; // {W1, W2, W3} at len 128, t = 0..3
    alignas(64) double gh0[16];        // head g-values g(p>>2), p = 0..7: the
                                       // root bitrev(p>>2, lg-2) of 2^lg is 1
                                       // or e^{i pi/4} for every branch
    alignas(64) double wt5[5 * 16];    // PFA lane fixup w_5^{b*(l%5)}
    alignas(64) double wt7[7 * 16];    // PFA lane fixup w_7^{b*(l%7)}
    alignas(64) uint8_t dec[4][64];    // u16 digit decode shuffles
};
constexpr pq16_consts pq16_make_consts(){
    pq16_consts c{};
    // 8 lanes [re x8 | im x8]: root((j + l) * scale + shift) of 2^lg
    auto cv=[](double *d,uint64_t j,uint64_t scale,unsigned lg,uint64_t shift=0){
        for(unsigned l=0;l<8;++l){const auto w=root_bank::root((j+l)*scale+shift,lg);d[l]=w.re;d[8+l]=w.im;}};
    cv(c.l32w,0,1,5);cv(c.l32w+16,0,2,5);cv(c.l32w+32,0,3,5);
    for(unsigned s=1;s<8;++s)cv(c.l64t+16*(s-1),0,((s&1)<<2)|(s&2)|(s>>2),6);
    for(unsigned t=0;t<4;++t){cv(c.l128w+48*t,8*t,1,7);cv(c.l128w+48*t+16,8*t,2,7);cv(c.l128w+48*t+32,8*t,3,7);}
    for(unsigned p=0;p<8;++p){const auto w=root_bank::root(p>>2,3);c.gh0[p]=w.re;c.gh0[8+p]=w.im;}
    // PFA lane-twiddle fixups: wtM[b] lane l = e^{-2*pi*i*b*(l%M)/M}
    for(unsigned b=0;b<5;++b)for(unsigned l=0;l<8;++l){c.wt5[16*b+l]=PQ16_W5_RE[b*l%5];c.wt5[16*b+8+l]=PQ16_W5_IM[b*l%5];}
    for(unsigned b=0;b<7;++b)for(unsigned l=0;l<8;++l){c.wt7[16*b+l]=PQ16_W7_RE[b*l%7];c.wt7[16*b+8+l]=PQ16_W7_IM[b*l%7];}
    // digit decode: parity x tile -> 8 dword slots of (2-byte digit, 2 zero)
    for(unsigned v=0;v<4;++v){
        for(unsigned i=0;i<64;++i)c.dec[v][i]=0x40;   // zero source
        for(unsigned l=0;l<8;++l){const unsigned digit=(v>>1)*16+2*l+(v&1);
            c.dec[v][4*l]=uint8_t(2*digit);c.dec[v][4*l+1]=uint8_t(2*digit+1);}
    }
    return c;
}
inline constexpr pq16_consts pq16_fixed=pq16_make_consts();
static inline const sb_vec *pq16_dec_idx(){return reinterpret_cast<const sb_vec *>(pq16_fixed.dec);}

// Twiddle tables are shared across transform sizes and grown once:
//  - tw22[lg]: len-2^lg r22 unroll-2 table (input + final-emit stage of a
//    size-2^lg transform). Depends on len only.
//  - tw8[lg]:  len-2^lg r8 stage table. Depends on len only.
//  - pq: pi-ordered pointwise g-table. Prefix-stable in the canonical-BR
//    index (bitrev(k,b)/2^b is width-independent), so the largest build
//    serves every smaller n as a prefix.
typedef struct {
    frame *builder;
    uint32_t pq_n;               // pow2 branch size the PQ table covers
    const double *tw22[PQ16_MAX_LG];
    const double *tw8[PQ16_MAX_LG];
    const double *pq;            // compact PQ g-table: per 8-tile group,
                                 // 32 doubles [re x16 | im x16]
    uint32_t ready_mask;           // bit lg set == ensure(2^lg) fully done
                                   // (shared-plan fast path, acquire/release)
} pq16_plan;

// Built tables are page aligned like the root bank's (pq16_spectra); table_bytes
// counts PQ16_TABLE_SLACK per allocation.
#define PQ16_TABLE_SLACK 4096u
static inline void *pq16_alloc(pq16_plan *pl,size_t bytes){
    SBN4_INVARIANT(pl->builder, "pq16 table construction only");
    return pl->builder->take(bytes,PQ16_TABLE_SLACK);
}

// Spectrum placement (v4 2026-10-20). Twiddle tables are page aligned; a loop
// whose twiddle loads march in step with spectrum stores at equal page-multiple
// strides (vx_forward's cross roots, the leaves) makes each load wait on a
// store whenever both sit at nearly the same page offset (4K aliasing): up to
// 7 % per shape, set by wherever the caller's scratch happened to land. The
// first spectrum therefore starts at page offset 2048 and the second 256 bytes
// further into its own page (the old 32-double stagger between the two).
// Needs (square ? 16 : 32) * nfull + PQ16_SPECTRA_SLACK bytes from base.
#define PQ16_SPECTRA_SLACK 8448u
static inline double *pq16_page_at(uintptr_t p, uintptr_t offset){
    return (double *)(((p + 4095 - offset) & ~(uintptr_t)4095) + offset);   // first address >= p at that page offset
}
static inline void pq16_spectra(void *base, uint32_t nfull, bool square, double **a, double **b){
    *a = pq16_page_at((uintptr_t)base, 2048);
    *b = square ? *a : pq16_page_at((uintptr_t)(*a + 2 * (size_t)nfull), 2048 + 256);
}

/* the largest branch the root seed grid must serve (v3 built its shared
 * PQ g-table once at this cap; v4 plans are per call, see plan_ensure) */
#ifndef PQ16_PLAN_CAP_BRANCH
#define PQ16_PLAN_CAP_BRANCH (1u << 19)
#endif

static inline uint32_t pq16_bitrev(uint32_t x, unsigned bits){
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
    x = (x << 16) | (x >> 16);
    return bits ? (x >> (32u - bits)) : 0u;
}

// root e^{+2*pi*i*k/n}
static inline void pq16_root(double *wr, double *wi, uint64_t k, uint64_t n){
    // Preparation only; callers use power-of-two 8 <= n <= 2^19. Reduce in
    // integers, then compose two extended-precision seeds on the first
    // octant. No transcendental calls and no growing recurrence chain.
    static_assert(__LDBL_MANT_DIG__>=64,"pow2 seed composition needs extended precision");
    static_assert(PQ16_PLAN_CAP_BRANCH<=(1u<<PQ16_ROOT_GRID_LOG2),"extend the root seed grid with the numerical domain");
    const unsigned lg=(unsigned)__builtin_ctzll(n);
    k &= n-1;
    const uint64_t quarter=n/4,quadrant=k>>(lg-2);
    k &= quarter-1;
    const bool reflect=k>n/8;
    if(reflect)k=quarter-k;
    const uint64_t index=k<<(PQ16_ROOT_GRID_LOG2-lg);
    const auto *a=PQ16_ROOT_COARSE[index>>8],*b=PQ16_ROOT_FINE[index&255];
    // Fine seed zero is exactly (1,0). All branch <= 2048 roots use it;
    // preserve the same final rounding without four extended multiplies.
    double c,s;
    if(!(index&255)){c=(double)a[0];s=(double)a[1];}
    else{c=(double)(a[0]*b[0]-a[1]*b[1]);s=(double)(a[0]*b[1]+a[1]*b[0]);}
    if(reflect){const double t=c;c=s;s=t;}
    switch(quadrant){
    case 0:*wr=c;*wi=s;break;
    case 1:*wr=-s;*wi=c;break;
    case 2:*wr=-c;*wi=-s;break;
    default:*wr=s;*wi=-c;break;
    }
}
// one twiddle cv: lanes l = root(scale*(j+l), len) at dst[0..7 | 8..15]
static inline void pq16_twcv(double *dst, uint64_t j, uint64_t scale, uint64_t len){
    for(int l = 0; l < 8; ++l)
        pq16_root(dst + l, dst + 8 + l, (j + (uint64_t)l) * scale, len);
}
// same multiplied by e^{+2*pi*i/8}
static inline void pq16_twcv8(double *dst, uint64_t j, uint64_t scale, uint64_t len){
    for(int l = 0; l < 8; ++l){
        pq16_root(dst+l,dst+8+l,(j+(uint64_t)l)*scale+len/8,len);
    }
}


// Tables for stage lengths >= 2^PQ16_TWC_MIN_LG are stored COMPACT (2x
// smaller); the missing entries use one square / one double-constant rot8.
// This is NOT a <=1-component-ulp bound: seed error is propagated and
// arithmetic adds rounding. See docs/twiddle-accuracy-probe-2026-09-07.md.
// The measured envelope covers every admitted shape that uses them.
#ifndef PQ16_TWC_MIN_LG
#define PQ16_TWC_MIN_LG 16
#endif
// len-2^lg r22 unroll-2 table: per iter {w1a, w2a, w1b, w2b}, or compact
// {w1a, w1b} (squares derived)
static inline void pq16_build_tw22(pq16_plan *pl, unsigned lg){
    if(pl->tw22[lg]) return;
    if((pl->tw22[lg]=root_bank::twiddle<false>(lg,lg>=PQ16_TWC_MIN_LG)))return;
    uint32_t len = 1u << lg;
    if(lg >= PQ16_TWC_MIN_LG){
        double *tab = (double *)pq16_alloc(pl,(size_t)len * 4);
        for(uint32_t i = 0; i < len / 64u; ++i){
            pq16_twcv(tab + 32u * i,       16u * i,      1, len);
            pq16_twcv(tab + 32u * i + 16u, 16u * i + 8u, 1, len);
        }
        pl->tw22[lg] = tab;
        return;
    }
    double *tab = (double *)pq16_alloc(pl,(size_t)len * 8);
    for(uint32_t i = 0; i < len / 64u; ++i){
        double  *d = tab + 64u * i;
        uint64_t j = 16u * i;
        pq16_twcv(d + 0,  j,     1, len);
        pq16_twcv(d + 16, j,     2, len);
        pq16_twcv(d + 32, j + 8, 1, len);
        pq16_twcv(d + 48, j + 8, 2, len);
    }
    pl->tw22[lg] = tab;
}
// len-2^lg r8 stage table: per iter {W1, W1*w8, W2, W4}, or compact
// {W1, W2} (W1o = rot8(W1), W4 = W2^2 derived)
static inline void pq16_build_tw8(pq16_plan *pl, unsigned lg){
    if(pl->tw8[lg]) return;
    if((pl->tw8[lg]=root_bank::twiddle<true>(lg,lg>=PQ16_TWC_MIN_LG)))return;
    uint32_t len = 1u << lg;
    if(lg >= PQ16_TWC_MIN_LG){
        double *tab = (double *)pq16_alloc(pl,(size_t)len * 4);
        for(uint32_t i = 0; i < len / 64u; ++i){
            pq16_twcv(tab + 32u * i,       8u * i, 1, len);
            pq16_twcv(tab + 32u * i + 16u, 8u * i, 2, len);
        }
        pl->tw8[lg] = tab;
        return;
    }
    double *tab = (double *)pq16_alloc(pl,(size_t)len * 8);
    for(uint32_t i = 0; i < len / 64u; ++i){
        double  *d = tab + 64u * i;
        uint64_t j = 8u * i;
        pq16_twcv (d + 0,  j, 1, len);
        pq16_twcv8(d + 16, j, 1, len);
        pq16_twcv (d + 32, j, 2, len);
        pq16_twcv (d + 48, j, 4, len);
    }
    pl->tw8[lg] = tab;
}
// stage-length predicate + per-iter table stride
static inline int    pq16_twc(uint32_t len){ return (unsigned)__builtin_ctz(len) >= PQ16_TWC_MIN_LG; }
static inline size_t pq16_tw_step(int twc){ return twc ? 32 : 64; }

// the 4 r22 twiddles for one unroll-2 iter
static inline void pq16_tw22_get(const double *twp, int twc,
                                 qcv *w1a, qcv *w2a, qcv *w1b, qcv *w2b){
    if(!twc){
        *w1a = q_ld(twp);      *w2a = q_ld(twp + 16);
        *w1b = q_ld(twp + 32); *w2b = q_ld(twp + 48);
        return;
    }
    *w1a = q_ld(twp);
    *w1b = q_ld(twp + 16);
    *w2a = q_mul(*w1a, *w1a);
    *w2b = q_mul(*w1b, *w1b);
}
// the 4 r8-stage twiddles
static inline void pq16_tw8_get(const double *twp, int twc,
                                qcv *W1, qcv *W1o, qcv *W2, qcv *W4){
    if(!twc){
        *W1 = q_ld(twp);      *W1o = q_ld(twp + 16);
        *W2 = q_ld(twp + 32); *W4  = q_ld(twp + 48);
        return;
    }
    *W1 = q_ld(twp);
    *W2 = q_ld(twp + 16);
    *W1o = q_rot81(*W1);
    *W4  = q_mul(*W2, *W2);
}

// every table the pow2 branch size needs (PFA shares them: the branch
// transform is plain pow2; the PQ table is keyed by branch too). Stages
// the root bank holds are pointers into it; longer ones are built into
// the caller's tables frame (pl->builder), and the plan is immutable
// afterwards. The PQ g-table is prefix-stable (entries are keyed by the
// width-independent fraction bitrev(k,b)/2^b), so the bank's table
// serves every smaller branch.
#define PQ16_ODD_PLAN 1   /* odd-radix branches run pq16_odd_fwd / pq16_odd_inv (probe bridges key on this) */
typedef struct {
    uint32_t leaf, cnt;
    uint32_t len[PQ16_MAX_R8 + 1];
    uint32_t radix[PQ16_MAX_R8 + 1];
} pq16_odd_plan;
static inline pq16_odd_plan pq16_odd_plan_of(uint32_t n);
static inline void pq16_plan_ensure(pq16_plan *pl,uint32_t branch,int odd_plan){ // odd_plan: also the odd-radix branch plan tables
    SBN4_INVARIANT(pl->builder && !pl->ready_mask, "pq16 immutable table build");
    const unsigned lgc=(unsigned)__builtin_ctz(branch);
    if(branch<=root_bank::pq_branch)pl->pq=root_bank::pq.data();
    else{
        auto *pq=(double *)pq16_alloc(pl,(size_t)branch*4);
        memcpy(pq,root_bank::pq.data(),sizeof(root_bank::pq));
        for(uint32_t g=root_bank::pq_branch/64;g<branch/64;++g)for(uint32_t k=0;k<16;++k)
            pq16_root(pq+32*g+k,pq+32*g+16+k,pq16_bitrev(g*16+k,lgc-2),branch);
        pl->pq=pq;
    }
    pl->pq_n=branch;pq16_build_tw22(pl,lgc);pq16_shape shape=pq16_shape_of(branch);
    for(uint32_t i=0;i<shape.cnt;++i)pq16_build_tw8(pl,(unsigned)__builtin_ctz(shape.len[i]));
    if(odd_plan){const pq16_odd_plan odd=pq16_odd_plan_of(branch); // odd-radix branch plan tables (pow2 shapes skip them)
     for(uint32_t i=0;i<odd.cnt;++i){const unsigned lg=(unsigned)__builtin_ctz(odd.len[i]);if(odd.radix[i]==8)pq16_build_tw8(pl,lg);else pq16_build_tw22(pl,lg);}}
    pl->ready_mask=1u<<lgc;pl->builder=nullptr;
}

// ------------------------------------------------------------------
// operand loaders + u16 digit decode. Operands are read straight from
// their buffers with fault-suppressed masked tails (no padded copy);
// rem = valid limbs remaining at p.
// ------------------------------------------------------------------
// Tail windows (rem < 8) never address past the operand: a fault-suppressed masked load that
// touches an unmapped page costs a microcode assist (~70-140 ns per operand stream measured
// 2026-09-09 with guard-page buffers, 10-25 % of a 128-limb product), and a mapped cache line
// need not belong entirely to the caller's operand. They read a zero-padded copy (q_tail_init).
// The operand's last partial window, zero padded: tail[k] = a[count - 8 + k] where that index is in
// [0, count), else 0, and tail[8 .. 16) = 0. A window a[pos .. pos + 8) with 0 < rem = count - pos < 8
// is then tail[8 - rem .. 16 - rem): one plain load, no masked or page-crossing load in the decode
// loops (2026-10-21: the masked, page-checked tail was inlined into every decode loop, 534 copies in
// the 32 vx_forward instances; moving it out of line as a call cost 4-7 % on the balanced codecs,
// caller-saved zmm spills, bench/runs/2026-10-21_iosize).
static inline void q_tail_init(uint64_t tail[16], const uint64_t *a, int64_t count){
    for(int k = 0; k < 16; ++k){
        const int64_t i = count - 8 + k;
        tail[k] = k < 8 && i >= 0 ? a[i] : 0;
    }
}
static inline sb_vec q_raw8(const uint64_t *p, int64_t rem, const uint64_t *tail){
    if(rem <= 0) return sb_zero(); // a window wholly past the operand
    return sb_load(rem >= 8 ? p : tail + (8 - rem));
}
// tail store of `rem` (< 8) limbs without addressing past them across a page boundary
static inline void q_st_tail(uint64_t *p, sb_vec v, int64_t rem){
    if(rem <= 0) return;
    if(rem >= 8){ sb_store(p, v); return; }
    const uintptr_t addr = (uintptr_t)p;
    if(((addr & 4095u) + 64u) <= 4096u){ sb_store(p, v, 0xFFu >> (8 - rem)); return; }
    alignas(64) uint64_t tmp[8]; sb_store(tmp, v);
    for(int64_t i = 0; i < rem; ++i) p[i] = tmp[i];
}
static inline __mmask8 q_st_mask(int64_t rem){
    return sb_k8(rem >= 8 ? 0xFF : (rem <= 0 ? 0 : (0xFFu >> (8 - rem))));
}

// 8 digits of one zmm -> 8 doubles: digit at dword bytes 0-1, zero-extended.
static inline sb_dvec q_dec1(sb_vec raw, sb_vec idx){
    sb_vec d = sb__fn(permutex2var_epi8)(raw, idx, sb_zero());
    return sb__fn(cvtepu32_pd)(sb__fn(castsi512_si256)(d));
}
// decode one zmm of limbs (16 complex) into 2 tiles
static inline void q_dec2(qcv *t0, qcv *t1, sb_vec raw, const sb_vec *IDX){
    t0->re = q_dec1(raw, IDX[0]); t0->im = q_dec1(raw, IDX[1]);
    t1->re = q_dec1(raw, IDX[2]); t1->im = q_dec1(raw, IDX[3]);
}

// ------------------------------------------------------------------
// forward input stage: fused u16-decode + r22 unroll-2 at len n
// ------------------------------------------------------------------
static void pq16_input_rng(double *data, const uint64_t *src, int64_t cnt,
                           uint32_t n, const pq16_plan *pl,
                           uint32_t i0, uint32_t i1);
/* serial = the range form over [0, l/16) (audit stage 7: the two bodies
 * were verbatim clones; the range form with i0 = 0 folds the offsets) */
static inline void pq16_input_stage(double *data, const uint64_t *src,
                                    int64_t cnt, uint32_t n,
                                    const pq16_plan *pl){
    pq16_input_rng(data, src, cnt, n, pl, 0, (n / 4u) / 16u);
}

/* G5-P4: input over iteration range [i0, i1) -- all four quarter
 * streams advance linearly with i, so a range invocation just offsets
 * the pointers (identical per-i work, disjoint stores). */
typedef struct {
    double *data;
    const uint64_t *src;
    int64_t cnt;
    uint32_t n;
    const pq16_plan *pl;
} pq16_in_fctx;
static void pq16_input_rng(double *data, const uint64_t *src, int64_t cnt,
                           uint32_t n, const pq16_plan *pl,
                           uint32_t i0, uint32_t i1){
    const uint32_t l = n / 4u;
    double *p[4];
    const uint64_t *s[4];
    int64_t r[4];
    for(uint32_t q = 0; q < 4; ++q){
        p[q] = data + 2u * (size_t)l * q + 32u * (size_t)i0;
        s[q] = src + (size_t)q * (l / 2u) + 8u * (size_t)i0;
        r[q] = cnt - (int64_t)q * (int64_t)(l / 2u) - (int64_t)(8u * i0);
    }
    const int twc = pq16_twc(n);
    const double *twp = pl->tw22[__builtin_ctz(n)]
                        + (size_t)i0 * pq16_tw_step(twc);
    const sb_vec *IDX = pq16_dec_idx();
    alignas(64) uint64_t tail[16];
    q_tail_init(tail, src, cnt);
    // Split [i0, i1) monotonically where quarters become all-zero so the hot
    // loops need no per-iteration branches across linear and folded inputs.
    auto split_at = [i0, i1](int64_t rem0) -> uint32_t {
        if(rem0 <= 0) return i0;
        const uint64_t need = (uint64_t)(rem0 + 7) >> 3;
        return need >= (uint64_t)(i1 - i0) ? i1 : i0 + (uint32_t)need;
    };
    const uint32_t e2 = split_at(r[2]);
    const uint32_t e1 = split_at(r[1]);
    const uint32_t e0 = split_at(r[0]);
    uint32_t i = i0;
    for(; i < e2; ++i){
        qcv a[4], b[4];
        for(int q = 0; q < 4; ++q){
            q_dec2(&a[q], &b[q], q_raw8(s[q], r[q], tail), IDX);
            s[q] += 8; r[q] -= 8;
        }
        qcv w1a, w2a, w1b, w2b;
        pq16_tw22_get(twp, twc, &w1a, &w2a, &w1b, &w2b);
        twp += pq16_tw_step(twc);
        q_bf4(a, w1a, w2a);
        q_bf4(b, w1b, w2b);
        for(int q = 0; q < 4; ++q){
            q_st(p[q], a[q]);
            q_st(p[q] + 16, b[q]);
            p[q] += 32;
        }
    }
    for(; i < e1; ++i){
        qcv a0, b0, a1, b1;
        q_dec2(&a0, &b0, q_raw8(s[0], r[0], tail), IDX);
        q_dec2(&a1, &b1, q_raw8(s[1], r[1], tail), IDX);
        s[0] += 8; r[0] -= 8;
        s[1] += 8; r[1] -= 8;
        qcv w1a, w2a, w1b, w2b;
        pq16_tw22_get(twp, twc, &w1a, &w2a, &w1b, &w2b);
        twp += pq16_tw_step(twc);
        qcv a[4], b[4];
        q_bf4_z23(a, a0, a1, w1a, w2a);
        q_bf4_z23(b, b0, b1, w1b, w2b);
        for(int q = 0; q < 4; ++q){
            q_st(p[q], a[q]);
            q_st(p[q] + 16, b[q]);
            p[q] += 32;
        }
    }
    for(; i < e0; ++i){
        qcv a0, b0;
        q_dec2(&a0, &b0, q_raw8(s[0], r[0], tail), IDX);
        s[0] += 8; r[0] -= 8;
        qcv w1a, w2a, w1b, w2b;
        pq16_tw22_get(twp, twc, &w1a, &w2a, &w1b, &w2b);
        twp += pq16_tw_step(twc);
        qcv a[4], b[4];
        q_bf4_z123(a, a0, w1a, w2a);
        q_bf4_z123(b, b0, w1b, w2b);
        for(int q = 0; q < 4; ++q){
            q_st(p[q], a[q]);
            q_st(p[q] + 16, b[q]);
            p[q] += 32;
        }
    }
    if(i < i1){
        const qcv z = { _mm512_setzero_pd(), _mm512_setzero_pd() };
        for(; i < i1; ++i){
            for(int q = 0; q < 4; ++q){
                q_st(p[q], z);
                q_st(p[q] + 16, z);
                p[q] += 32;
            }
        }
    }
}
static void pq16_input_forfn(void *c_, uint64_t lo, uint64_t hi, int w,
                             scratch *ws){
    pq16_in_fctx *c = (pq16_in_fctx *)c_;
    (void)w; (void)ws;
    pq16_input_rng(c->data, c->src, c->cnt, c->n, c->pl,
                   (uint32_t)lo, (uint32_t)hi);
}
static inline void pq16_input_stage_w(double *data, const uint64_t *src,
                                      int64_t cnt, uint32_t n,
                                      const pq16_plan *pl,
                                      sbn_team *t, int nthr){
    const uint32_t iters = (n / 4u) / 16u;
    if(t && nthr > 1 && iters >= 128){
        pq16_in_fctx c = { data, src, cnt, n, pl };
        sbn_parallel_for(t, nthr, 0, iters, 16, SBN_FOR_STATIC,
                         pq16_input_forfn, &c);
    }else{
        pq16_input_rng(data, src, cnt, n, pl, 0, iters);
    }
}

// ------------------------------------------------------------------
// in-memory r22 unroll-2 stage at len n (PFA branch first stage)
// ------------------------------------------------------------------
/* mem_r22 over iteration range [i0, i1) (the team split, core/pq16/mt.hpp) */
static inline void pq16_mem_r22_rng(double *data, uint32_t n, const double *tw, uint32_t i0, uint32_t i1){
    const uint32_t l = n / 4u;
    double *p[4];
    for(int s = 0; s < 4; ++s) p[s] = data + 2u * (size_t)l * (uint32_t)s + 32u * (size_t)i0;
    const int twc = pq16_twc(n);
    tw += (size_t)i0 * pq16_tw_step(twc);
    for(uint32_t i = i0; i < i1; ++i){
        qcv w1a, w2a, w1b, w2b;
        pq16_tw22_get(tw, twc, &w1a, &w2a, &w1b, &w2b);
        tw += pq16_tw_step(twc);
        for(int u = 0; u < 2; ++u){
            qcv v[4];
            for(int s = 0; s < 4; ++s) v[s] = q_ld(p[s] + 16 * u);
            q_bf4(v, u ? w1b : w1a, u ? w2b : w2a);
            for(int s = 0; s < 4; ++s) q_st(p[s] + 16 * u, v[s]);
        }
        for(int s = 0; s < 4; ++s) p[s] += 32;
    }
}
static inline void pq16_mem_r22(double *data, uint32_t n, const double *tw){
    pq16_mem_r22_rng(data, n, tw, 0, (n / 4u) / 16u);
}
/* one iteration of mem_r22 / mem_ir22 (16 points of each quarter) at quarter pointers p[], twiddles at tw (that
 * iteration's): the team split's staging blocks (core/pq16/mt.hpp); the same operations as the passes */
static inline void pq16_r22_item(double *const p[4], const double *tw, int twc, int inv){
    qcv w1a, w2a, w1b, w2b;
    pq16_tw22_get(tw, twc, &w1a, &w2a, &w1b, &w2b);
    for(int u = 0; u < 2; ++u){
        qcv v[4];
        for(int s = 0; s < 4; ++s) v[s] = q_ld(p[s] + 16 * u);
        if(inv) q_ibf4(v, u ? w1b : w1a, u ? w2b : w2a);
        else    q_bf4(v, u ? w1b : w1a, u ? w2b : w2a);
        for(int s = 0; s < 4; ++s) q_st(p[s] + 16 * u, v[s]);
    }
}
static void pq16_mem_ir22_rng(double *data, uint32_t n, const double *tw,
                              uint32_t i0, uint32_t i1);
static inline void pq16_mem_ir22(double *data, uint32_t n, const double *tw){
    pq16_mem_ir22_rng(data, n, tw, 0, (n / 4u) / 16u);
}

/* G5-P4: mem_ir22 over iteration range [i0, i1) -- the four quarter
 * streams and the twiddle pointer advance linearly with i */
static void pq16_mem_ir22_rng(double *data, uint32_t n, const double *tw,
                              uint32_t i0, uint32_t i1){
    const uint32_t l = n / 4u;
    double *p[4];
    for(int s = 0; s < 4; ++s)
        p[s] = data + 2u * (size_t)l * (uint32_t)s + 32u * (size_t)i0;
    const int twc = pq16_twc(n);
    tw += (size_t)i0 * pq16_tw_step(twc);
    for(uint32_t i = i0; i < i1; ++i){
        qcv w1a, w2a, w1b, w2b;
        pq16_tw22_get(tw, twc, &w1a, &w2a, &w1b, &w2b);
        tw += pq16_tw_step(twc);
        for(int u = 0; u < 2; ++u){
            qcv v[4];
            for(int s = 0; s < 4; ++s) v[s] = q_ld(p[s] + 16 * u);
            q_ibf4(v, u ? w1b : w1a, u ? w2b : w2a);
            for(int s = 0; s < 4; ++s) q_st(p[s] + 16 * u, v[s]);
        }
        for(int s = 0; s < 4; ++s) p[s] += 32;
    }
}

// ------------------------------------------------------------------
// PFA (Good-Thomas) radix-M butterflies, M in {3, 5, 7}.
// omega_M^k = exp(-2*pi*i*k/M) tables (reference int_fft values).
// ------------------------------------------------------------------
// radix-3 Winograd (e^- DFT convention)
template<bool Half=false>static inline void q_pfa3(const qcv *x, qcv *y, int inv){
    const sb_dvec ch = sb_set1_d(-0.5);
    const sb_dvec sh = sb_set1_d(-PQ16_W3_IM[1]);
    qcv s = Half?x[1]:q_add(x[1], x[2]), d = Half?x[1]:q_sub(x[1], x[2]);
    y[0] = q_add(x[0], s);
    qcv u = { fmadd(ch, s.re, x[0].re), fmadd(ch, s.im, x[0].im) };
    qcv v = { sb_mul(sh, d.re), sb_mul(sh, d.im) };
    if(!inv){
        y[1].re = sb_add(u.re, v.im); y[1].im = sb_sub(u.im, v.re);
        y[2].re = sb_sub(u.re, v.im); y[2].im = sb_add(u.im, v.re);
    }else{
        y[1].re = sb_sub(u.re, v.im); y[1].im = sb_add(u.im, v.re);
        y[2].re = sb_add(u.re, v.im); y[2].im = sb_sub(u.im, v.re);
    }
}

// radix-5 Winograd (5 real mults, 17 adds)
template<bool Half=false>static inline void q_pfa5(const qcv *x, qcv *y, int inv){
    const sb_dvec CP  = sb_set1_d(-0.25);
    const sb_dvec CM  = sb_set1_d(PQ16_W5_CM);
    const sb_dvec S1  = sb_set1_d(-PQ16_W5_IM[1]);
    const sb_dvec S1p = sb_set1_d(PQ16_W5_S1P);
    const sb_dvec S2m = sb_set1_d(PQ16_W5_S2M);
    qcv u14 = Half?x[1]:q_add(x[1], x[4]), v14 = Half?x[1]:q_sub(x[1], x[4]);
    qcv u25 = Half?x[2]:q_add(x[2], x[3]), v25 = Half?x[2]:q_sub(x[2], x[3]);
    qcv us = q_add(u14, u25), um = q_sub(u14, u25), vs = q_sub(v14, v25);
    qcv m1 = { sb_mul(us.re, CP),   sb_mul(us.im, CP) };
    qcv m2 = { sb_mul(um.re, CM),   sb_mul(um.im, CM) };
    qcv m3 = { sb_mul(vs.re, S1),   sb_mul(vs.im, S1) };
    qcv m4 = { sb_mul(v25.re, S1p), sb_mul(v25.im, S1p) };
    qcv m5 = { sb_mul(v14.re, S2m), sb_mul(v14.im, S2m) };
    qcv I14 = q_add(m3, m4), I23 = q_add(m3, m5);
    qcv mid = q_add(x[0], m1);
    qcv R14 = q_add(mid, m2), R23 = q_sub(mid, m2);
    y[0] = q_add(x[0], us);
    if(!inv){
        y[1].re = sb_add(R14.re, I14.im); y[1].im = sb_sub(R14.im, I14.re);
        y[4].re = sb_sub(R14.re, I14.im); y[4].im = sb_add(R14.im, I14.re);
        y[2].re = sb_add(R23.re, I23.im); y[2].im = sb_sub(R23.im, I23.re);
        y[3].re = sb_sub(R23.re, I23.im); y[3].im = sb_add(R23.im, I23.re);
    }else{
        y[1].re = sb_sub(R14.re, I14.im); y[1].im = sb_add(R14.im, I14.re);
        y[4].re = sb_add(R14.re, I14.im); y[4].im = sb_sub(R14.im, I14.re);
        y[2].re = sb_sub(R23.re, I23.im); y[2].im = sb_add(R23.im, I23.re);
        y[3].re = sb_add(R23.re, I23.im); y[3].im = sb_sub(R23.im, I23.re);
    }
}

// radix-7 direct form (chained FMAs; this is the precision-critical one:
// it fails first, see the PQ16_PFA7_MAX_N gate)
template<bool Half=false>static inline void q_pfa7(const qcv *x, qcv *y, int inv){
    const sb_dvec C1 = sb_set1_d(PQ16_W7_RE[1]);
    const sb_dvec C2 = sb_set1_d(PQ16_W7_RE[2]);
    const sb_dvec C3 = sb_set1_d(PQ16_W7_RE[3]);
    const sb_dvec S1 = sb_set1_d(-PQ16_W7_IM[1]);
    const sb_dvec S2 = sb_set1_d(-PQ16_W7_IM[2]);
    const sb_dvec S3 = sb_set1_d(-PQ16_W7_IM[3]);
    qcv u16 = Half?x[1]:q_add(x[1], x[6]), v16 = Half?x[1]:q_sub(x[1], x[6]);
    qcv u25 = Half?x[2]:q_add(x[2], x[5]), v25 = Half?x[2]:q_sub(x[2], x[5]);
    qcv u34 = Half?x[3]:q_add(x[3], x[4]), v34 = Half?x[3]:q_sub(x[3], x[4]);
    qcv R1, R2, R3, I1, I2, I3;
#define PQ16_R(dst, cA, cB, cC) \
    dst.re = fmadd(cC, u34.re, fmadd(cB, u25.re, fmadd(cA, u16.re, x[0].re))); \
    dst.im = fmadd(cC, u34.im, fmadd(cB, u25.im, fmadd(cA, u16.im, x[0].im)))
    PQ16_R(R1, C1, C2, C3);
    PQ16_R(R2, C2, C3, C1);
    PQ16_R(R3, C3, C1, C2);
#undef PQ16_R
    I1.re = fmadd(S3, v34.re, fmadd(S2, v25.re, sb_mul(S1, v16.re)));
    I1.im = fmadd(S3, v34.im, fmadd(S2, v25.im, sb_mul(S1, v16.im)));
    I2.re = fmsub(S2, v16.re, fmadd(S1, v34.re, sb_mul(S3, v25.re)));
    I2.im = fmsub(S2, v16.im, fmadd(S1, v34.im, sb_mul(S3, v25.im)));
    I3.re = fmadd(S3, v16.re, fmsub(S2, v34.re, sb_mul(S1, v25.re)));
    I3.im = fmadd(S3, v16.im, fmsub(S2, v34.im, sb_mul(S1, v25.im)));
    y[0].re = sb_add(sb_add(x[0].re, u16.re), sb_add(u25.re, u34.re));
    y[0].im = sb_add(sb_add(x[0].im, u16.im), sb_add(u25.im, u34.im));
#define PQ16_P(ya, yb, R, I) \
    if(!inv){ ya.re = sb_add(R.re, I.im); ya.im = sb_sub(R.im, I.re); \
              yb.re = sb_sub(R.re, I.im); yb.im = sb_add(R.im, I.re); } \
    else    { ya.re = sb_sub(R.re, I.im); ya.im = sb_add(R.im, I.re); \
              yb.re = sb_add(R.re, I.im); yb.im = sb_sub(R.im, I.re); }
    PQ16_P(y[1], y[6], R1, I1)
    PQ16_P(y[2], y[5], R2, I2)
    PQ16_P(y[3], y[4], R3, I3)
#undef PQ16_P
}

template<bool Half=false>static inline void q_pfa_bfly(const qcv *x, qcv *y, uint32_t M, int inv){
    if(M == 3)      q_pfa3<Half>(x, y, inv);
    else if(M == 5) q_pfa5<Half>(x, y, inv);
    else            q_pfa7<Half>(x, y, inv);
}

// lane-residue merge masks: km[d] selects lanes l with l % M == d
static inline void q_kmasks(uint8_t km[8], uint32_t M){
    for(uint32_t d = 0; d < M; ++d){
        uint8_t m = 0;
        for(uint32_t l = 0; l < 8; ++l)
            if(l % M == d) m |= (uint8_t)(1u << l);
        km[d] = m;
    }
}
// assemble the residue-(shifted) view: lane l takes y[(ph + l) mod M]
static inline qcv q_lane_merge(const qcv *y, uint32_t M, uint32_t ph,
                               const uint8_t *km){
    qcv o = y[0];
    for(uint32_t j = 0; j < M; ++j){
        uint32_t d = (j + M - ph) % M;
        o.re = sb__fn(mask_mov_pd)(o.re, sb_k8(km[d]), y[j].re);
        o.im = sb__fn(mask_mov_pd)(o.im, sb_k8(km[d]), y[j].im);
    }
    return o;
}

// PFA input, merge form (wins at M = 3): decode M natural-order stripes
// (stripe s = complex [s*n, (s+1)*n)) and apply the radix-M DFT across the
// a = k mod M dimension. Lane l of the stripe with lane-0 residue r has
// residue (r+l) mod M, so the per-residue inputs x[a] assemble from the
// stripes by constant lane-residue masks.
__attribute__((always_inline))
static inline void q_pfa_input_merge(double *data, const uint64_t *src,
                                     int64_t cnt, uint32_t n, uint32_t M,
                                     const pq16_plan *){
    uint8_t km[8]; q_kmasks(km, M);
    const uint64_t *s[7]; double *p[7]; uint32_t r[7]; int64_t rm[7];
    for(uint32_t b = 0; b < M; ++b){
        s[b]  = src + (size_t)b * (n / 2u);
        rm[b] = cnt - (int64_t)b * (int64_t)(n / 2u);
        p[b]  = data + 2u * (size_t)n * b;
        r[b]  = (uint32_t)(((uint64_t)b * n) % M);
    }
    const sb_vec *IDX = pq16_dec_idx();
    alignas(64) uint64_t tail[16];
    q_tail_init(tail, src, cnt);
    for(uint32_t i = 0; i < n / 16u; ++i){
        qcv t0[7], t1[7];
        for(uint32_t b = 0; b < M; ++b){
            if(rm[b] > 0) q_dec2(&t0[b], &t1[b], q_raw8(s[b], rm[b], tail), IDX);
            else{ t0[b] = { _mm512_setzero_pd(), _mm512_setzero_pd() }; t1[b] = t0[b]; }
            s[b] += 8;
            rm[b] -= 8;
        }
        for(int u = 0; u < 2; ++u){
            const qcv *t = u ? t1 : t0;
            qcv x[7], y[7];
            for(uint32_t a = 0; a < M; ++a){
                x[a] = t[0];
                for(uint32_t b = 0; b < M; ++b){
                    uint32_t ru = (r[b] + (uint32_t)(8 * u)) % M;
                    uint32_t d  = (a + M - ru) % M;
                    x[a].re = sb__fn(mask_mov_pd)(x[a].re, sb_k8(km[d]), t[b].re);
                    x[a].im = sb__fn(mask_mov_pd)(x[a].im, sb_k8(km[d]), t[b].im);
                }
            }
            q_pfa_bfly(x, y, M, 0);
            for(uint32_t b = 0; b < M; ++b)
                q_st(p[b] + 16 * u, y[b]);
        }
        for(uint32_t b = 0; b < M; ++b){
            p[b] += 32;
            r[b] = (r[b] + 16u) % M;
        }
    }
}
// twiddle-fixup form (wins at M = 5, 7): the M-DFT runs directly on
// residue-relabeled stripe vectors, y[b](l) = sum_s w^{b r_s} w^{b l}
// t_s(l), so the M^2 lane merges collapse to M constant per-lane cmuls.
// Stripe POINTERS are held in residue order (sp[rho] = stripe whose lane-0
// residue is currently rho) and rotated by the constant 16 mod M each
// iteration: every vector-slot index is compile-time constant, the runtime
// relabel is pure GPR pointer renaming. Sub-tile 1 relabels by 8 mod M.
__attribute__((always_inline))
static inline void q_pfa_input_tw(double *data, const uint64_t *src,
                                  int64_t cnt, uint32_t n, uint32_t M,
                                  const double *wt, const pq16_plan *){
    const uint64_t *sp[7]; double *p[7]; int64_t rm[7];
    for(uint32_t b = 0; b < M; ++b){
        uint32_t rho = (uint32_t)(((uint64_t)b * n) % M);
        sp[rho] = src + (size_t)b * (n / 2u);
        rm[rho] = cnt - (int64_t)b * (int64_t)(n / 2u);
        p[b] = data + 2u * (size_t)n * b;
    }
    const sb_vec *IDX = pq16_dec_idx();
    alignas(64) uint64_t tail[16];
    q_tail_init(tail, src, cnt);
    const uint32_t sh8 = 8u % M, sh16 = 16u % M;
    for(uint32_t i = 0; i < n / 16u; ++i){
        qcv t0[7], t1[7], x[7], y[7];
        for(uint32_t rho = 0; rho < M; ++rho){
            q_dec2(&t0[rho], &t1[rho], q_raw8(sp[rho], rm[rho], tail), IDX);
            sp[rho] += 8;
            rm[rho] -= 8;
        }
        q_pfa_bfly(t0, y, M, 0);
        for(uint32_t b = 0; b < M; ++b){
            qcv w = q_ld(wt + 16u * b);
            q_st(p[b], q_mul(y[b], w));
        }
        for(uint32_t rho = 0; rho < M; ++rho)
            x[(rho + sh8) % M] = t1[rho];
        q_pfa_bfly(x, y, M, 0);
        for(uint32_t b = 0; b < M; ++b){
            qcv w = q_ld(wt + 16u * b);
            q_st(p[b] + 16, q_mul(y[b], w));
            p[b] += 32;
        }
        const uint64_t *tp[7]; int64_t tr[7];
        for(uint32_t rho = 0; rho < M; ++rho){
            tp[(rho + sh16) % M] = sp[rho];
            tr[(rho + sh16) % M] = rm[rho];
        }
        for(uint32_t rho = 0; rho < M; ++rho){ sp[rho] = tp[rho]; rm[rho] = tr[rho]; }
    }
}
// literal-M dispatch so the impls specialize (x[]/y[] enregister, the
// residue arithmetic strength-reduces). Merge vs tw split is end-to-end
// measured (bench/pfa_io_bench + full-mul A/B).
static inline void q_pfa_input(double *data, const uint64_t *src, int64_t cnt,
                               uint32_t n, uint32_t M, const pq16_plan *pl){
    switch(M){
    case 3:  q_pfa_input_merge(data, src, cnt, n, 3u, pl); break;
    case 5:  q_pfa_input_tw(data, src, cnt, n, 5u, pq16_fixed.wt5, pl); break;
    default: q_pfa_input_tw(data, src, cnt, n, 7u, pq16_fixed.wt7, pl); break;
    }
}

// ------------------------------------------------------------------
// radix-2^3 ancestor passes at length len
// ------------------------------------------------------------------
/* G5-P4: one r8 stage over the FLATTENED (block x group) item range
 * [k0, k1) -- every item touches its own disjoint 8x16-double slots,
 * the parallel decomposition unit for the above-tier full-span sweeps.
 * inv selects the inverse butterfly. Bit-identical to the nested loops
 * (same ops, same per-item twiddles, disjoint writes). */
static void pq16_r8_stage_rng(double *data, uint32_t len, const double *tw,
                              int inv, size_t k0, size_t k1){
    const size_t st = 2u * (size_t)(len / 8u);
    const int twc = pq16_twc(len);
    const size_t gpb = (size_t)(len / 64u);
    const size_t tws = pq16_tw_step(twc);
    for(size_t k = k0; k < k1; ++k){
        const size_t b = k / gpb;
        const uint32_t t = (uint32_t)(k % gpb);
        double *p[8];
        p[0] = data + 2u * (size_t)len * b + 16u * (size_t)t;
        for(int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = tw + (size_t)t * tws;
        qcv v[8];
        for(int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
        qcv W1, W1o, W2, W4;
        pq16_tw8_get(twp, twc, &W1, &W1o, &W2, &W4);
        if(inv) q_ibf8(v, W1, W1o, W2, W4);
        else    q_bf8(v, W1, W1o, W2, W4);
        for(int i = 0; i < 8; ++i) q_st(p[i], v[i]);
    }
}

__attribute__((always_inline))
static inline void pq16_r8_stage(double *data, uint32_t n, uint32_t len,
                                 const double *tw){
    const size_t st = 2u * (size_t)(len / 8u);       // doubles per eighth
    const int twc = pq16_twc(len);
    for(uint32_t base = 0; base < n; base += len){
        double *p[8];
        p[0] = data + 2u * (size_t)base;
        for(int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = tw;
        for(uint32_t t = 0; t < len / 64u; ++t){
            qcv v[8];
            for(int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(twp, twc, &W1, &W1o, &W2, &W4);
            twp += pq16_tw_step(twc);
            q_bf8(v, W1, W1o, W2, W4);
            for(int i = 0; i < 8; ++i){ q_st(p[i], v[i]); p[i] += 16; }
        }
    }
}
__attribute__((always_inline))
static inline void pq16_ir8_stage(double *data, uint32_t n, uint32_t len,
                                  const double *tw){
    const size_t st = 2u * (size_t)(len / 8u);
    const int twc = pq16_twc(len);
    for(uint32_t base = 0; base < n; base += len){
        double *p[8];
        p[0] = data + 2u * (size_t)base;
        for(int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = tw;
        for(uint32_t t = 0; t < len / 64u; ++t){
            qcv v[8];
            for(int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(twp, twc, &W1, &W1o, &W2, &W4);
            twp += pq16_tw_step(twc);
            q_ibf8(v, W1, W1o, W2, W4);
            for(int i = 0; i < 8; ++i){ q_st(p[i], v[i]); p[i] += 16; }
        }
    }
}

// ------------------------------------------------------------------
// leaves. Output: stored tile slot q lane t = canonical-BR t*8+q (pi
// layout, no transpose-back -- the pointwise + inverse leaves consume it)
// ------------------------------------------------------------------
static inline void q_l64const(qcv lt[7], const pq16_plan *){
    for(int s = 0; s < 7; ++s) lt[s] = q_ld(pq16_fixed.l64t + 16 * s);
}

// 64-point body: 8 tiles, across radix-8 (8-point DFT, then the 7 output roots) + transpose + DFT8
static inline void q_body64(qcv v[8], const qcv lt[7]){
    q_dft8(v);
    for(int s = 1; s < 8; ++s) v[s] = q_mul(v[s], lt[s - 1]);
    q_tr8cv(v);
    q_dft8(v);
}
static inline void q_ibody64(qcv v[8], const qcv lt[7]){
    q_idft8(v);
    q_tr8cv(v);
    for(int s = 1; s < 8; ++s) v[s] = q_mulc(v[s], lt[s - 1]);
    q_idft8(v);
}

// Two leaves interleaved (2026-10-21): one leaf is a chain of dependent levels whose ops do not
// fill the FP scheduler's window (IPC ~2.9); two independent leaves in one body reach IPC
// ~3.7 at the cost of some spills: 79.6 -> 70.5 cycles per leaf forward, 79.7 -> 67.5
// inverse (bench/runs/2026-10-21_pq16io/leafbench.cpp). The operations per leaf are unchanged.
template<bool Inv>
static inline void q_leaf64_two(double *p, double *q, const qcv lt[7]){
    qcv v[8], w[8];
    for(int i = 0; i < 8; ++i){ v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
    if constexpr(!Inv){
        q_dft8(v); q_dft8(w);
        for(int s = 1; s < 8; ++s){ v[s] = q_mul(v[s], lt[s - 1]); w[s] = q_mul(w[s], lt[s - 1]); }
        q_tr8cv(v); q_tr8cv(w);
        q_dft8(v); q_dft8(w);
    }else{
        q_idft8(v); q_idft8(w);
        q_tr8cv(v); q_tr8cv(w);
        for(int s = 1; s < 8; ++s){ v[s] = q_mulc(v[s], lt[s - 1]); w[s] = q_mulc(w[s], lt[s - 1]); }
        q_idft8(v); q_idft8(w);
    }
    for(int i = 0; i < 8; ++i){ q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
}
template<bool Inv>
static inline void q_leaf64_one(double *p, const qcv lt[7]){
    qcv v[8];
    for(int i = 0; i < 8; ++i) v[i] = q_ld(p + 16 * i);
    if constexpr(!Inv) q_body64(v, lt); else q_ibody64(v, lt);
    for(int i = 0; i < 8; ++i) q_st(p + 16 * i, v[i]);
}
template<bool Inv>
static inline void pq16_leaf64_pairs(double *d, uint32_t span, const pq16_plan *pl){
    qcv lt[7]; q_l64const(lt, pl);
    const uint32_t cnt = span / 64u;
    uint32_t g = 0;
    for(; g + 2 <= cnt; g += 2) q_leaf64_two<Inv>(d + 128u * (size_t)g, d + 128u * (size_t)(g + 1), lt);
    if(g < cnt) q_leaf64_one<Inv>(d + 128u * (size_t)g, lt);
}
static inline void pq16_leaf64_run(double *d, uint32_t span, const pq16_plan *pl){ pq16_leaf64_pairs<false>(d, span, pl); }
static inline void pq16_ileaf64_run(double *d, uint32_t span, const pq16_plan *pl){ pq16_leaf64_pairs<true>(d, span, pl); }

// two 32-point blocks batched (8 tiles): per-block across-r22, combined
// transpose + DFT8. Lanes 0..3 = block A sub-blocks, 4..7 = block B.
static inline void pq16_leaf32x2_one(double *p, qcv W1, qcv W2, qcv W3){
    qcv v[8];
    for(int i = 0; i < 8; ++i) v[i] = q_ld(p + 16 * i);
    q_bf4r(v, W1, W2, W3);
    q_bf4r(v + 4, W1, W2, W3);
    q_tr8cv(v);
    q_dft8(v);
    for(int i = 0; i < 8; ++i) q_st(p + 16 * i, v[i]);
}
static inline void pq16_ileaf32x2_one(double *p, qcv W1, qcv W2, qcv W3){
    qcv v[8];
    for(int i = 0; i < 8; ++i) v[i] = q_ld(p + 16 * i);
    q_idft8(v);
    q_tr8cv(v);
    q_ibf4r(v, W1, W2, W3);
    q_ibf4r(v + 4, W1, W2, W3);
    for(int i = 0; i < 8; ++i) q_st(p + 16 * i, v[i]);
}
// two 32x2 batches interleaved (as q_leaf64_two): 68.5 -> 58.7 cycles per 64 points forward,
// 70.0 -> 57.9 inverse. Only where the inputs were stored long before (the leaf runs after the
// r8 stages): right after their stores (the 128 leaf's r22 part, the pointwise's groups) the
// second leaf's early loads conflict with those stores (resyncs, store-to-load interlocks) and
// the pair is 5-19 % slower than two leaves in sequence; one pointwise between the stores and the
// pair is not enough either (leaf 64 shapes +3-5 %).
template<bool Inv>
static inline void q_leaf32x2_two(double *p, double *q, qcv W1, qcv W2, qcv W3){
    qcv v[8], w[8];
    for(int i = 0; i < 8; ++i){ v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
    if constexpr(!Inv){
        q_bf4r(v, W1, W2, W3); q_bf4r(w, W1, W2, W3); q_bf4r(v + 4, W1, W2, W3); q_bf4r(w + 4, W1, W2, W3);
        q_tr8cv(v); q_tr8cv(w);
        q_dft8(v); q_dft8(w);
    }else{
        q_idft8(v); q_idft8(w);
        q_tr8cv(v); q_tr8cv(w);
        q_ibf4r(v, W1, W2, W3); q_ibf4r(w, W1, W2, W3); q_ibf4r(v + 4, W1, W2, W3); q_ibf4r(w + 4, W1, W2, W3);
    }
    for(int i = 0; i < 8; ++i){ q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
}
template<bool Inv>
static inline void pq16_leaf32x2_pairs(double *d, uint32_t span){
    const qcv W1 = q_ld(pq16_fixed.l32w), W2 = q_ld(pq16_fixed.l32w + 16), W3 = q_ld(pq16_fixed.l32w + 32);
    const uint32_t cnt = span / 64u;
    uint32_t g = 0;
    for(; g + 2 <= cnt; g += 2) q_leaf32x2_two<Inv>(d + 128u * (size_t)g, d + 128u * (size_t)(g + 1), W1, W2, W3);
    if(g < cnt){
        if constexpr(Inv) pq16_ileaf32x2_one(d + 128u * (size_t)g, W1, W2, W3);
        else pq16_leaf32x2_one(d + 128u * (size_t)g, W1, W2, W3);
    }
}
static inline void pq16_leaf32x2_run(double *d, uint32_t span, const pq16_plan *){ pq16_leaf32x2_pairs<false>(d, span); }
static inline void pq16_ileaf32x2_run(double *d, uint32_t span, const pq16_plan *){ pq16_leaf32x2_pairs<true>(d, span); }

// 128-point leaf: across-r22 at len 128 (2 levels, streaming over 4-tile
// groups) + two 32x2 batches (5 levels each). Two register-clean L1
// passes; the r2 + two-64-body form needed three and spilled.
static inline void pq16_leaf128_run(double *d, uint32_t span, const pq16_plan *){
    qcv W1_32 = q_ld(pq16_fixed.l32w), W2_32 = q_ld(pq16_fixed.l32w + 16), W3_32 = q_ld(pq16_fixed.l32w + 32);
    for(uint32_t g = 0; g < span / 128u; ++g){
        double *p = d + 256u * (size_t)g;
        for(int t = 0; t < 4; ++t){
            qcv v[4] = { q_ld(p + 16 * t),       q_ld(p + 16 * (t + 4)),
                         q_ld(p + 16 * (t + 8)), q_ld(p + 16 * (t + 12)) };
            qcv W1 = q_ld(pq16_fixed.l128w + 48 * t);
            qcv W2 = q_ld(pq16_fixed.l128w + 48 * t + 16);
            qcv W3 = q_ld(pq16_fixed.l128w + 48 * t + 32);
            q_bf4r(v, W1, W2, W3);
            q_st(p + 16 * t,        v[0]);
            q_st(p + 16 * (t + 4),  v[1]);
            q_st(p + 16 * (t + 8),  v[2]);
            q_st(p + 16 * (t + 12), v[3]);
        }
        pq16_leaf32x2_one(p,       W1_32, W2_32, W3_32);
        pq16_leaf32x2_one(p + 128, W1_32, W2_32, W3_32);
    }
}
static inline void pq16_ileaf128_run(double *d, uint32_t span, const pq16_plan *){
    qcv W1_32 = q_ld(pq16_fixed.l32w), W2_32 = q_ld(pq16_fixed.l32w + 16), W3_32 = q_ld(pq16_fixed.l32w + 32);
    for(uint32_t g = 0; g < span / 128u; ++g){
        double *p = d + 256u * (size_t)g;
        pq16_ileaf32x2_one(p,       W1_32, W2_32, W3_32);
        pq16_ileaf32x2_one(p + 128, W1_32, W2_32, W3_32);
        for(int t = 0; t < 4; ++t){
            qcv v[4] = { q_ld(p + 16 * t),       q_ld(p + 16 * (t + 4)),
                         q_ld(p + 16 * (t + 8)), q_ld(p + 16 * (t + 12)) };
            qcv W1 = q_ld(pq16_fixed.l128w + 48 * t);
            qcv W2 = q_ld(pq16_fixed.l128w + 48 * t + 16);
            qcv W3 = q_ld(pq16_fixed.l128w + 48 * t + 32);
            q_ibf4r(v, W1, W2, W3);
            q_st(p + 16 * t,        v[0]);
            q_st(p + 16 * (t + 4),  v[1]);
            q_st(p + 16 * (t + 8),  v[2]);
            q_st(p + 16 * (t + 12), v[3]);
        }
    }
}

static inline void pq16_leaf_run(double *d, uint32_t span, uint32_t leaf,
                                 const pq16_plan *pl){
    if(leaf == 64u)      pq16_leaf64_run(d, span, pl);
    else if(leaf == 32u) pq16_leaf32x2_run(d, span, pl);
    else                 pq16_leaf128_run(d, span, pl);
}
static inline void pq16_ileaf_run(double *d, uint32_t span, uint32_t leaf,
                                  const pq16_plan *pl){
    if(leaf == 64u)      pq16_ileaf64_run(d, span, pl);
    else if(leaf == 32u) pq16_ileaf32x2_run(d, span, pl);
    else                 pq16_ileaf128_run(d, span, pl);
}

// ------------------------------------------------------------------
// drivers. Recursive blocking ladder (~L3-slice / L2 / L1 of tile data):
// stages too long for the current tier run as full-span sweeps, everything
// below recurses into tier-sized chunks so a chunk's remaining stages +
// leaves happen while cache-resident.
// ------------------------------------------------------------------
#ifndef PQ16_BLOCK
#define PQ16_BLOCK 2048u    /* L1 tier: 32 KB of tile data */
#endif
#ifndef PQ16_BLOCK2
#define PQ16_BLOCK2 32768u  /* L2 tier: 512 KB */
#endif
#ifndef PQ16_BLOCK3
#define PQ16_BLOCK3 131072u /* L3 tier: 2 MB */
#endif
static const uint32_t PQ16_TIERS[3] = { PQ16_BLOCK3, PQ16_BLOCK2, PQ16_BLOCK };

static void pq16_fwd_rec(double *d, uint32_t span, const pq16_shape *sh,
                         uint32_t s, unsigned tier, const pq16_plan *pl){
    while(tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if(tier == 3){
        for(uint32_t ss = s; ss < sh->cnt; ++ss)
            pq16_r8_stage(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])]);
        pq16_leaf_run(d, span, sh->leaf, pl);
        return;
    }
    uint32_t chunk = PQ16_TIERS[tier];
    while(s < sh->cnt && sh->len[s] > chunk){
        pq16_r8_stage(d, span, sh->len[s], pl->tw8[__builtin_ctz(sh->len[s])]);
        s++;
    }
    for(uint32_t base = 0; base < span; base += chunk)
        pq16_fwd_rec(d + 2u * (size_t)base, chunk, sh, s, tier + 1u, pl);
}
static void pq16_inv_rec(double *d, uint32_t span, const pq16_shape *sh,
                         uint32_t s, unsigned tier, const pq16_plan *pl){
    while(tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if(tier == 3){
        for(uint32_t ss = sh->cnt; ss-- > s; )
            pq16_ir8_stage(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])]);
        return;
    }
    uint32_t chunk = PQ16_TIERS[tier];
    uint32_t s1 = s;
    while(s1 < sh->cnt && sh->len[s1] > chunk) s1++;
    for(uint32_t base = 0; base < span; base += chunk)
        pq16_inv_rec(d + 2u * (size_t)base, chunk, sh, s1, tier + 1u, pl);
    for(uint32_t ss = s1; ss-- > s; )
        pq16_ir8_stage(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])]);
}

static inline void pq16_fwd_core(double *data, uint32_t n, const pq16_plan *pl){
    pq16_shape sh = pq16_shape_of(n);
    pq16_fwd_rec(data, n, &sh, 0, 0, pl);
}
// inverse r8 stages only (leaves already applied by the fused pointwise)
static inline void pq16_inv_r8_only(double *data, uint32_t n, const pq16_plan *pl){
    pq16_shape sh = pq16_shape_of(n);
    pq16_inv_rec(data, n, &sh, 0, 0, pl);
}

// ------------------------------------------------------------------
// odd-radix branch plan (2026-09-08). The pow2 branch of a CT / PFA /
// right-angle product runs its stages from this list instead of the
// separate r22 pass + shape_of: radix-8 full-span stages, in-cache radix-4
// stages (the r22 kernel per block) and the 32-point leaf wherever the level
// count allows -- the fused 32x2 pointwise leaf is the cheapest one, and a
// radix-4 pass over the whole branch costs more per level than a radix-8
// stage. lg n <= 10 and >= 14 keep the classic split (r22 pass, then
// shape_of) bit-identically. Measured on the odd-radix public points
// (bench/probes/odd_radix_2026-09-08, 5 rounds): lg 11 -1.8..-4.4 %,
// lg 12 -1.3..-3.4 %, lg 13 -2.7 %. The wide (W > 1) PFA drivers keep the
// classic split; both table sets are built at prepare.
// ------------------------------------------------------------------
static inline pq16_odd_plan pq16_odd_plan_of(uint32_t n){
    const unsigned lgn = (unsigned)__builtin_ctz(n);
    pq16_odd_plan p; p.cnt = 0;
    if(lgn == 6){ p.leaf = 64; return p; }   // branch 64: the 64-point leaf is the whole branch transform
    if(lgn == 11){ p.radix[0] = 8; p.radix[1] = 8; p.cnt = 2; p.leaf = 32; }
    else if(lgn == 12){ p.radix[0] = 8; p.radix[1] = 4; p.radix[2] = 4; p.cnt = 3; p.leaf = 32; }
    else if(lgn == 13){ p.radix[0] = 8; p.radix[1] = 8; p.radix[2] = 4; p.cnt = 3; p.leaf = 32; }
    else{
        const pq16_shape sh = pq16_shape_of(n);
        p.radix[p.cnt++] = 4;
        for(uint32_t i = 0; i < sh.cnt; ++i) p.radix[p.cnt++] = 8;
        p.leaf = sh.leaf;
    }
    uint32_t len = n;
    for(uint32_t i = 0; i < p.cnt; ++i){ p.len[i] = len; len /= p.radix[i]; }
    return p;
}
static inline uint32_t pq16_odd_leaf(uint32_t n){ return pq16_odd_plan_of(n).leaf; }
static inline void pq16_odd_stage(double *d, uint32_t span, const pq16_odd_plan *p,
                                  uint32_t s, const pq16_plan *pl, int inv){
    const uint32_t len = p->len[s];
    const unsigned lg = (unsigned)__builtin_ctz(len);
    if(p->radix[s] == 8){
        if(inv) pq16_ir8_stage(d, span, len, pl->tw8[lg]);
        else    pq16_r8_stage(d, span, len, pl->tw8[lg]);
    }else{
        for(uint32_t b = 0; b < span; b += len){
            if(inv) pq16_mem_ir22(d + 2u * (size_t)b, len, pl->tw22[lg]);
            else    pq16_mem_r22(d + 2u * (size_t)b, len, pl->tw22[lg]);
        }
    }
}
static void pq16_odd_fwd_rec(double *d, uint32_t span, const pq16_odd_plan *p,
                             uint32_t s, unsigned tier, const pq16_plan *pl){
    while(tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if(tier == 3){
        for(uint32_t ss = s; ss < p->cnt; ++ss) pq16_odd_stage(d, span, p, ss, pl, 0);
        pq16_leaf_run(d, span, p->leaf, pl);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[tier];
    while(s < p->cnt && p->len[s] > chunk){ pq16_odd_stage(d, span, p, s, pl, 0); s++; }
    for(uint32_t base = 0; base < span; base += chunk)
        pq16_odd_fwd_rec(d + 2u * (size_t)base, chunk, p, s, tier + 1u, pl);
}
static void pq16_odd_inv_rec(double *d, uint32_t span, const pq16_odd_plan *p,
                             uint32_t s, unsigned tier, const pq16_plan *pl){
    while(tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if(tier == 3){
        for(uint32_t ss = p->cnt; ss-- > s; ) pq16_odd_stage(d, span, p, ss, pl, 1);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[tier];
    uint32_t s1 = s;
    while(s1 < p->cnt && p->len[s1] > chunk) s1++;
    for(uint32_t base = 0; base < span; base += chunk)
        pq16_odd_inv_rec(d + 2u * (size_t)base, chunk, p, s1, tier + 1u, pl);
    for(uint32_t ss = s1; ss-- > s; ) pq16_odd_stage(d, span, p, ss, pl, 1);
}
// whole forward of one odd-radix branch after its M-stage (all stages + leaf)
static inline void pq16_odd_fwd(double *data, uint32_t n, const pq16_plan *pl){
    const pq16_odd_plan p = pq16_odd_plan_of(n);
    pq16_odd_fwd_rec(data, n, &p, 0, 0, pl);
}
// whole inverse of one odd-radix branch after the pointwise-fused leaves (natural order out)
static inline void pq16_odd_inv(double *data, uint32_t n, const pq16_plan *pl){
    const pq16_odd_plan p = pq16_odd_plan_of(n);
    pq16_odd_inv_rec(data, n, &p, 0, 0, pl);
}

/* ---- G5-P4: wide drivers -------------------------------------------
 * The tier-0 recursion decomposes exactly: above-L3-tier full-span r8
 * sweeps (flattened item ranges, disjoint slots) then span/BLOCK3
 * INDEPENDENT chunk descents (each stays serial = cache-resident,
 * identical to the serial recursion on its subrange). Serial fallback
 * (t == NULL / nthr <= 1 / span <= one chunk) is the stock recursion. */
typedef struct {
    double *d;
    const double *tw;
    uint32_t len;
    int inv;
} pq16_sweep_fctx;
static void pq16_sweep_forfn(void *c_, uint64_t lo, uint64_t hi, int w,
                             scratch *ws){
    pq16_sweep_fctx *c = (pq16_sweep_fctx *)c_;
    (void)w; (void)ws;
    pq16_r8_stage_rng(c->d, c->len, c->tw, c->inv, (size_t)lo, (size_t)hi);
}
static void pq16_sweep_w(double *d, uint32_t span, uint32_t len,
                         const double *tw, int inv, sbn_team *t, int nthr){
    const size_t items = ((size_t)span / len) * (len / 64u);
    if(t && nthr > 1 && items >= 64){
        pq16_sweep_fctx c = { d, tw, len, inv };
        sbn_parallel_for(t, nthr, 0, items, 16, SBN_FOR_STATIC,
                         pq16_sweep_forfn, &c);
    }else{
        pq16_r8_stage_rng(d, len, tw, inv, 0, items);
    }
}
typedef struct {
    double *d;
    const pq16_shape *sh;
    const pq16_plan *pl;
    uint32_t s, chunk;
    unsigned tier;
    int inv;
} pq16_chunk_fctx;
static void pq16_chunk_taskfn(void *c_, int i, int w, scratch *ws){
    pq16_chunk_fctx *c = (pq16_chunk_fctx *)c_;
    (void)w; (void)ws;
    double *d = c->d + 2u * (size_t)i * c->chunk;
    if(c->inv) pq16_inv_rec(d, c->chunk, c->sh, c->s, c->tier + 1u, c->pl);
    else       pq16_fwd_rec(d, c->chunk, c->sh, c->s, c->tier + 1u, c->pl);
}
/* pick the chunk tier for a wide descent: L3 chunks when they already
 * feed nthr tasks, else drop to the L2 tier (more tasks; each worker's
 * chunk goes L2-resident in its own core -- the full-span sweeps do
 * the same total traffic either way, order is irrelevant on disjoint
 * slots). Returns the tier index, or 3 = too small, stay serial. */
static inline unsigned pq16_chunk_tier(uint32_t n, int nthr){
    if(n > PQ16_TIERS[0] && n / PQ16_TIERS[0] >= (uint32_t)nthr) return 0;
    if(n > PQ16_TIERS[1]) return 1;
    return 3;
}
static inline unsigned pq16_pfa_tier(uint32_t n,uint32_t M,int nthr){
    const unsigned tier=pq16_chunk_tier(n,nthr);
    if constexpr(PQ16_PFA_FINE)if(tier==3 && nthr>1 && n>=8192 && M%unsigned(nthr))return 2;
    return tier;
}
static void pq16_fwd_core_w(double *data, uint32_t n, const pq16_plan *pl,
                            sbn_team *t, int nthr){
    pq16_shape sh = pq16_shape_of(n);
    const unsigned ct = t && nthr > 1 ? pq16_chunk_tier(n, nthr) : 3;
    if(ct == 3){
        pq16_fwd_rec(data, n, &sh, 0, 0, pl);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[ct];
    uint32_t s = 0;
    while(s < sh.cnt && sh.len[s] > chunk){
        pq16_sweep_w(data, n, sh.len[s],
                     pl->tw8[__builtin_ctz(sh.len[s])], 0, t, nthr);
        s++;
    }
    pq16_chunk_fctx c = { data, &sh, pl, s, chunk, ct, 0 };
    const int nt = (int)(n / chunk);
    sbn_run_tasks(t, nthr, nt, pq16_chunk_taskfn, &c);
}
static void pq16_inv_r8_only_w(double *data, uint32_t n, const pq16_plan *pl,
                               sbn_team *t, int nthr){
    pq16_shape sh = pq16_shape_of(n);
    const unsigned ct = t && nthr > 1 ? pq16_chunk_tier(n, nthr) : 3;
    if(ct == 3){
        pq16_inv_rec(data, n, &sh, 0, 0, pl);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[ct];
    uint32_t s1 = 0;
    while(s1 < sh.cnt && sh.len[s1] > chunk) s1++;
    pq16_chunk_fctx c = { data, &sh, pl, s1, chunk, ct, 1 };
    const int nt = (int)(n / chunk);
    sbn_run_tasks(t, nthr, nt, pq16_chunk_taskfn, &c);
    for(uint32_t ss = s1; ss-- > 0; )
        pq16_sweep_w(data, n, sh.len[ss],
                     pl->tw8[__builtin_ctz(sh.len[ss])], 1, t, nthr);
}
// PFA forward: radix-M input, then mem_r22 + core per branch
static inline void pq16_pfa_fwd(double *data, const uint64_t *src, int64_t cnt,
                                uint32_t n, uint32_t M, const pq16_plan *pl){
    q_pfa_input(data, src, cnt, n, M, pl);
    for(uint32_t b = 0; b < M; ++b)
        pq16_odd_fwd(data + 2u * (size_t)n * b, n, pl);
}

/* G5-P4: PFA branch transforms as independent tasks (each branch stays
 * a serial cache-resident descent; branches never touch each other) */
typedef struct {
    double *data;
    const double *tw;
    uint32_t n;
    const pq16_plan *pl;
    int inv;                        /* 0: mem_r22+fwd; 1: inv+mem_ir22 */
} pq16_branch_fctx;
static void pq16_branch_taskfn(void *c_, int b, int w, scratch *ws){
    pq16_branch_fctx *c = (pq16_branch_fctx *)c_;
    (void)w; (void)ws;
    double *d = c->data + 2u * (size_t)c->n * (uint32_t)b;
    if(c->inv){
        pq16_inv_r8_only(d, c->n, c->pl);
        pq16_mem_ir22(d, c->n, c->tw);
    }else{
        pq16_mem_r22(d, c->n, c->tw);
        pq16_fwd_core(d, c->n, c->pl);
    }
}
/* flattened (branch x chunk) grid: phase 1 = per-branch mem_r22 (+ any
 * above-chunk sweeps, which are empty for PFA branch sizes at the L2
 * tier: len[0] = n/4 <= 32768 whenever n <= 2^17); phase 2 = all
 * branches' chunk descents pulled off one task counter */
typedef struct {
    double *data;
    const pq16_shape *sh;
    const pq16_plan *pl;
    const double *tw;
    uint32_t n, s, chunk;
    unsigned tier;
    int inv, nchunk;
} pq16_pfa_fctx;
static void pq16_pfa_r22_taskfn(void *c_, int b, int w, scratch *ws){
    pq16_pfa_fctx *c = (pq16_pfa_fctx *)c_;
    (void)w; (void)ws;
    double *d = c->data + 2u * (size_t)c->n * (uint32_t)b;
    if(c->inv){
        for(uint32_t ss = c->s; ss-- > 0; )
            pq16_r8_stage_rng(d, c->sh->len[ss],
                              c->pl->tw8[__builtin_ctz(c->sh->len[ss])], 1,
                              0, ((size_t)c->n / c->sh->len[ss])
                                 * (c->sh->len[ss] / 64u));
        pq16_mem_ir22(d, c->n, c->tw);
    }else{
        pq16_mem_r22(d, c->n, c->tw);
        for(uint32_t ss = 0; ss < c->s; ++ss)
            pq16_r8_stage_rng(d, c->sh->len[ss],
                              c->pl->tw8[__builtin_ctz(c->sh->len[ss])], 0,
                              0, ((size_t)c->n / c->sh->len[ss])
                                 * (c->sh->len[ss] / 64u));
    }
}
static void pq16_pfa_chunk_taskfn(void *c_, int i, int w, scratch *ws){
    pq16_pfa_fctx *c = (pq16_pfa_fctx *)c_;
    (void)w; (void)ws;
    const uint32_t b = (uint32_t)(i / c->nchunk), k = (uint32_t)(i % c->nchunk);
    double *d = c->data + 2u * (size_t)c->n * b + 2u * (size_t)k * c->chunk;
    if(c->inv) pq16_inv_rec(d, c->chunk, c->sh, c->s, c->tier + 1u, c->pl);
    else       pq16_fwd_rec(d, c->chunk, c->sh, c->s, c->tier + 1u, c->pl);
}
static inline void pq16_pfa_fwd_w(double *data, const uint64_t *src,
                                  int64_t cnt, uint32_t n, uint32_t M,
                                  const pq16_plan *pl,
                                  sbn_team *t, int nthr){
    q_pfa_input(data, src, cnt, n, M, pl);
    const unsigned ct = t && nthr > 1 ? pq16_pfa_tier(n,M,nthr) : 3;
    if(ct == 3){
        if(t && nthr > 1){       /* branch tasks only (small branches) */
            pq16_branch_fctx c = { data, pl->tw22[__builtin_ctz(n)], n,
                                   pl, 0 };
            sbn_run_tasks(t, nthr, (int)M,
                          pq16_branch_taskfn, &c);
        }else{
            const double *tw = pl->tw22[__builtin_ctz(n)];
            for(uint32_t b = 0; b < M; ++b){
                double *d = data + 2u * (size_t)n * b;
                pq16_mem_r22(d, n, tw);
                pq16_fwd_core(d, n, pl);
            }
        }
        return;
    }
    pq16_shape sh = pq16_shape_of(n);
    const uint32_t chunk = PQ16_TIERS[ct];
    uint32_t s = 0;
    while(s < sh.cnt && sh.len[s] > chunk) s++;
    pq16_pfa_fctx c = { data, &sh, pl, pl->tw22[__builtin_ctz(n)],
                        n, s, chunk, ct, 0, (int)(n / chunk) };
    sbn_run_tasks(t, nthr, (int)M,
                  pq16_pfa_r22_taskfn, &c);
    const int nt = (int)M * c.nchunk;
    sbn_run_tasks(t, nthr, nt, pq16_pfa_chunk_taskfn, &c);
}

// ------------------------------------------------------------------
// PQ pointwise multiply (in pi layout, A *= B elementwise-PQ).
// Per-group twiddle reconstruction from the compact g-table: lane t of
// stored vector (g, q) needs g[g*16 + 2t + (q>>2)] (one vpermt2pd per
// component, hoisted per group) and the 1 +- g pattern by q & 3.
// ------------------------------------------------------------------
// paired 8-lane PQ eval (partner positions k, N/2-k share cross-terms)
static inline void q_pq_pair(qcv *outl, qcv *outr, qcv x, qcv xn, qcv y, qcv yn,
                             qcv w, sb_dvec sc, sb_dvec qsc){
    qcv pql = q_mul(x, y);
    qcv pqr = q_mul(xn, yn);
    qcv dp = { sb_sub(x.re, xn.re), sb_add(x.im, xn.im) };
    qcv dq = { sb_sub(y.re, yn.re), sb_add(y.im, yn.im) };
    qcv t = q_mul(dp, dq);
    qcv c = q_mul(t, w);
    sb_dvec qcr = sb_mul(qsc, c.re);
    sb_dvec qci = sb_mul(qsc, c.im);
    outl->re = fmsub(pql.re, sc, qcr);
    outl->im = fmsub(pql.im, sc, qci);
    outr->re = fmsub(pqr.re, sc, qcr);
    outr->im = fmadd(pqr.im, sc, qci);
}
// the same for a square (y = x): the same operations, without the second operand's loads,
// lane reversals and difference
static inline void q_pq_pair_sq(qcv *outl, qcv *outr, qcv x, qcv xn, qcv w, sb_dvec sc, sb_dvec qsc){
    qcv pql = q_mul(x, x);
    qcv pqr = q_mul(xn, xn);
    qcv dp = { sb_sub(x.re, xn.re), sb_add(x.im, xn.im) };
    qcv t = q_mul(dp, dp);
    qcv c = q_mul(t, w);
    sb_dvec qcr = sb_mul(qsc, c.re);
    sb_dvec qci = sb_mul(qsc, c.im);
    outl->re = fmsub(pql.re, sc, qcr);
    outl->im = fmsub(pql.im, sc, qci);
    outr->re = fmsub(pqr.re, sc, qcr);
    outr->im = fmadd(pqr.im, sc, qci);
}
// single-sided 8-lane PQ eval: each lane uses its own twiddle
static inline qcv q_pq_eval(qcv x, qcv xn, qcv y, qcv yn, qcv w,
                            sb_dvec sc, sb_dvec qsc){
    qcv pq = q_mul(x, y);
    qcv dp = { sb_sub(x.re, xn.re), sb_add(x.im, xn.im) };
    qcv dq = { sb_sub(y.re, yn.re), sb_add(y.im, yn.im) };
    qcv c = q_mul(q_mul(dp, dq), w);
    qcv z = { fmsub(pq.re, sc, sb_mul(qsc, c.re)),
              fmsub(pq.im, sc, sb_mul(qsc, c.im)) };
    return z;
}

typedef struct { sb_dvec gr[2], gi[2]; } q_gsel;
static inline q_gsel q_pq_gsel(const double *gblk){
    const sb_vec IE = sb_setr_64(0, 2, 4, 6, 8, 10, 12, 14);
    const sb_vec IO = sb_setr_64(1, 3, 5, 7, 9, 11, 13, 15);
    sb_dvec r0 = load_dvec(gblk),      r1 = load_dvec(gblk + 8);
    sb_dvec i0 = load_dvec(gblk + 16), i1 = load_dvec(gblk + 24);
    q_gsel s;
    s.gr[0] = sb__fn(permutex2var_pd)(r0, IE, r1);
    s.gr[1] = sb__fn(permutex2var_pd)(r0, IO, r1);
    s.gi[0] = sb__fn(permutex2var_pd)(i0, IE, i1);
    s.gi[1] = sb__fn(permutex2var_pd)(i0, IO, i1);
    return s;
}
static inline qcv q_pq_w(const q_gsel *s, uint32_t q){
    sb_dvec gr = s->gr[q >> 2], gi = s->gi[q >> 2];
    const sb_dvec one = sb_set1_d(1.0);
    const sb_dvec nz  = sb_set1_d(-0.0);
    qcv w;
    switch(q & 3u){
    case 0:  w.re = sb_add(one, gr); w.im = gi; break;
    case 1:  w.re = sb_sub(one, gr); w.im = sb__fn(xor_pd)(gi, nz); break;
    case 2:  w.re = sb_sub(one, gi); w.im = gr; break;
    default: w.re = sb_add(one, gi); w.im = sb__fn(xor_pd)(gr, nz); break;
    }
    return w;
}
// gsel with the PFA branch rotation g' = g * w3 (w3 = omega_M^b)
static inline q_gsel q_pq_gsel_rot(const double *gblk, double w3r, double w3i){
    q_gsel s = q_pq_gsel(gblk);
    const sb_dvec vr = sb_set1_d(w3r), vi = sb_set1_d(w3i);
    for(int b = 0; b < 2; ++b){
        sb_dvec nr = fmsub(s.gr[b], vr, sb_mul(s.gi[b], vi));
        sb_dvec ni = fmadd(s.gr[b], vi, sb_mul(s.gi[b], vr));
        s.gr[b] = nr; s.gi[b] = ni;
    }
    return s;
}
// head twiddle for canonical positions 0..7 (lane p), from the gh0
// g-values rotated by w3; the per-lane 1 +- g pattern (case = p & 3) is
// applied with constant blend/sign masks
static inline qcv q_pq_head_w(const pq16_plan *, double w3r, double w3i){
    sb_dvec gr = load_dvec(pq16_fixed.gh0), gi = load_dvec(pq16_fixed.gh0 + 8);
    const sb_dvec vr = sb_set1_d(w3r), vi = sb_set1_d(w3i);
    sb_dvec gr2 = fmsub(gr, vr, sb_mul(gi, vi));
    sb_dvec gi2 = fmadd(gr, vi, sb_mul(gi, vr));
    const sb_dvec one = sb_set1_d(1.0);
    const sb_dvec sre = sb__fn(setr_pd)(0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0);
    const sb_dvec sim = sb__fn(setr_pd)(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    qcv w;
    w.re = sb_add(one, sb__fn(xor_pd)(sb__fn(mask_blend_pd)(sb_k8(0xCC), gr2, gi2), sre));
    w.im = sb__fn(xor_pd)(sb__fn(mask_blend_pd)(sb_k8(0xCC), gi2, gr2), sim);
    return w;
}

// the part8 lane map (pairing pattern of canonical positions 0..7) and the
// column-gather index for stored group 0 lane 0
#define PQ16_P8()  sb_setr_64(0, 1, 3, 2, 7, 6, 5, 4)
#define PQ16_COL() _mm256_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112)
static inline qcv q_perm8(qcv a, sb_vec P8){
    qcv r = { permd(P8, a.re), permd(P8, a.im) };
    return r;
}

// pointwise over stored group 0 (canonical positions [0, 64)). Lane 0
// holds the first 8 positions: their pairing is part8 across slots,
// evaluated single-sided per lane (gather column, permute, scatter).
// Lanes 1..7 are the conjugate-mirror pairing of bases 8/16/32, which in
// stored coords is slot-reverse (q <-> 7-q) with the SAME part8 pattern as
// a lane map -- four masked pq_pair calls.
template<bool Sq>static inline void q_pw_head(double *A, double *B, const pq16_plan *pl,
                                            sb_dvec sc, sb_dvec qsc){
    const sb_vec P8 = PQ16_P8();
    const __m256i COL = PQ16_COL();

    qcv x, y;
    x.re = sb__fn(i32gather_pd)(COL, A, 8);
    x.im = sb__fn(i32gather_pd)(COL, A + 8, 8);
    if constexpr(Sq) y = x;
    else{ y.re = sb__fn(i32gather_pd)(COL, B, 8); y.im = sb__fn(i32gather_pd)(COL, B + 8, 8); }
    qcv w  = q_pq_head_w(pl, 1.0, 0.0);
    qcv xn = q_perm8(x, P8);
    qcv yn = Sq ? xn : q_perm8(y, P8);
    qcv z = q_pq_eval(x, xn, y, yn, w, sc, qsc);
    sb__fn(i32scatter_pd)(A, COL, z.re, 8);
    sb__fn(i32scatter_pd)(A + 8, COL, z.im, 8);

    q_gsel gs = q_pq_gsel(pl->pq);
    for(uint32_t q = 0; q < 4; ++q){
        size_t vl = q, vr = 7u - q;
        qcv xq  = q_ld(A + 16u * vl);
        qcv xnq = q_perm8(q_ld(A + 16u * vr), P8);
        qcv wq  = q_pq_w(&gs, q);
        qcv outl, outr;
        if constexpr(Sq) q_pq_pair_sq(&outl, &outr, xq, xnq, wq, sc, qsc);
        else q_pq_pair(&outl, &outr, xq, xnq, q_ld(B + 16u * vl), q_perm8(q_ld(B + 16u * vr), P8), wq, sc, qsc);
        sb__fn(mask_store_pd)(A + 16u * vl,     sb_k8(0xFE), outl.re);
        sb__fn(mask_store_pd)(A + 16u * vl + 8, sb_k8(0xFE), outl.im);
        outr = q_perm8(outr, P8);
        sb__fn(mask_store_pd)(A + 16u * vr,     sb_k8(0xFE), outr.re);
        sb__fn(mask_store_pd)(A + 16u * vr + 8, sb_k8(0xFE), outr.im);
    }
}

// pointwise one group pair: stored vec (gl, q) <-> rev(vec (gr, 7-q)).
// gl == gr handles the in-group mirror (base 64): q = 0..3 only.
template<bool Sq>static inline void q_pw_groups(double *A, double *B, uint32_t gl, uint32_t gr,
                                              const pq16_plan *pl, sb_dvec sc, sb_dvec qsc){
    uint32_t qe = gl == gr ? 4u : 8u;
    q_gsel gs = q_pq_gsel(pl->pq + 32u * (size_t)gl);
    for(uint32_t q = 0; q < qe; ++q){
        size_t vl = (size_t)gl * 8u + q, vr = (size_t)gr * 8u + 7u - q;
        qcv x  = q_ld(A + 16u * vl);
        qcv xn = q_rev(q_ld(A + 16u * vr));
        qcv w  = q_pq_w(&gs, q);
        qcv outl, outr;
        if constexpr(Sq) q_pq_pair_sq(&outl, &outr, x, xn, w, sc, qsc);
        else q_pq_pair(&outl, &outr, x, xn, q_ld(B + 16u * vl), q_rev(q_ld(B + 16u * vr)), w, sc, qsc);
        q_st(A + 16u * vl, outl);
        q_st(A + 16u * vr, q_rev(outr));
    }
}

// inverse leaf over one 64-cx stored group (or its 128 block for leaf128)
static inline void q_ileaf_group(double *A, uint32_t g, uint32_t leaf,
                                 const pq16_plan *pl){
    if(leaf == 128u) pq16_ileaf128_run(A + 256u * (size_t)(g >> 1), 128u, pl);
    else             pq16_ileaf_run(A + 128u * (size_t)g, 64u, leaf, pl);
}

// fused pointwise + inverse leaves: each mirror pair of groups is
// multiplied and immediately inverse-leafed while cache-hot. For leaf128
// the pair structure is block-aligned (gl even, partner descending), so
// leaves run once per touched block.
/* the octave gl-range body (audit stage 7: was pasted in the serial
 * octave walk AND pq16_pw_forfn; one range core serves both). gl, gr
 * mirror-pair inside octave `base`; leaf128's (even, odd) coupling is
 * the caller's grain contract. */
template<bool Sq>static inline void pq16_pw_rng(double *A, double *B, const pq16_plan *pl,
                               sb_dvec sc, sb_dvec qsc, uint32_t leaf,
                               uint32_t base, uint32_t gl0, uint32_t gl1){
    const uint32_t g0 = base / 64u;
    for(uint32_t gl = gl0; gl < gl1; ++gl){
        uint32_t gr = 3u * g0 - 1u - gl;
        q_pw_groups<Sq>(A, B, gl, gr, pl, sc, qsc);
        if(leaf != 128u){
            q_ileaf_group(A, gl, leaf, pl);
            q_ileaf_group(A, gr, leaf, pl);
        }else if(base == 128u){
            // gl, gr are the two halves of one 128-block (block-scale
            // analog of the base-64 in-group mirror)
            pq16_ileaf128_run(A + 256u * (size_t)(gl >> 1), 128u, pl);
        }else if(gl & 1u){   // both blocks of the pair now complete
            pq16_ileaf128_run(A + 256u * (size_t)((gl - 1u) >> 1), 128u, pl);
            pq16_ileaf128_run(A + 256u * (size_t)(gr >> 1), 128u, pl);
        }
    }
}
// Sq: the square (B == A), see q_pq_pair_sq
template<bool Sq>static inline void pq16_pointwise_ileaves_t(double *A, double *B, uint32_t n,
                                                           double sc_d, uint32_t leaf,
                                                           const pq16_plan *pl){
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);

    q_pw_head<Sq>(A, B, pl, sc, qsc);            // group 0
    q_pw_groups<Sq>(A, B, 1, 1, pl, sc, qsc);    // base 64: in-group mirror
    if(leaf == 128u) pq16_ileaf128_run(A, 128u, pl);
    else { q_ileaf_group(A, 0, leaf, pl); q_ileaf_group(A, 1, leaf, pl); }

    for(uint32_t base = 128; base < n; base <<= 1){
        const uint32_t g0 = base / 64u;
        pq16_pw_rng<Sq>(A, B, pl, sc, qsc, leaf, base, g0, g0 + base / 128u);
    }
}
static inline void pq16_pointwise_ileaves(double *A, double *B, uint32_t n,
                                          double sc_d, uint32_t leaf,
                                          const pq16_plan *pl){
    if(A == B) pq16_pointwise_ileaves_t<true>(A, B, n, sc_d, leaf, pl);
    else       pq16_pointwise_ileaves_t<false>(A, B, n, sc_d, leaf, pl);
}

/* G5-P4: the octave inner loop as a gl-range (mirror pairs colocate by
 * construction: worker owns [gl_lo, gl_hi) and derives gr; each pair
 * touches only groups gl/gr -- disjoint across gl. leaf128's (even,
 * odd) gl coupling is respected by STATIC grain 2 from an even g0. */
typedef struct {
    double *A, *B;
    const pq16_plan *pl;
    double sc_d;
    uint32_t leaf, base, n;
} pq16_pw_fctx;
static void pq16_pw_forfn(void *c_, uint64_t lo, uint64_t hi, int w,
                          scratch *ws){
    pq16_pw_fctx *c = (pq16_pw_fctx *)c_;
    (void)w; (void)ws;
    const sb_dvec sc = sb_set1_d(c->sc_d), qsc = sb_set1_d(0.25 * c->sc_d);
    if(c->A == c->B) pq16_pw_rng<true>(c->A, c->B, c->pl, sc, qsc, c->leaf, c->base, (uint32_t)lo, (uint32_t)hi);
    else             pq16_pw_rng<false>(c->A, c->B, c->pl, sc, qsc, c->leaf, c->base, (uint32_t)lo, (uint32_t)hi);
}
static inline void pq16_pointwise_ileaves_w(double *A, double *B, uint32_t n,
                                            double sc_d, uint32_t leaf,
                                            const pq16_plan *pl,
                                            sbn_team *t, int nthr){
    if(!t || nthr <= 1){
        pq16_pointwise_ileaves(A, B, n, sc_d, leaf, pl);
        return;
    }
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    if(A == B){ q_pw_head<true>(A, B, pl, sc, qsc); q_pw_groups<true>(A, B, 1, 1, pl, sc, qsc); }
    else      { q_pw_head<false>(A, B, pl, sc, qsc); q_pw_groups<false>(A, B, 1, 1, pl, sc, qsc); }
    if(leaf == 128u) pq16_ileaf128_run(A, 128u, pl);
    else { q_ileaf_group(A, 0, leaf, pl); q_ileaf_group(A, 1, leaf, pl); }
    pq16_pw_fctx c = { A, B, pl, sc_d, leaf, 0, n };
    for(uint32_t base = 128; base < n; base <<= 1){
        const uint32_t g0 = base / 64u, ngl = base / 128u;
        c.base = base;
        if(ngl >= 32)
            sbn_parallel_for(t, nthr, g0, g0 + ngl, 2, SBN_FOR_STATIC,
                             pq16_pw_forfn, &c);
        else
            pq16_pw_forfn(&c, g0, g0 + ngl, 0, NULL);
    }
}

// ------------------------------------------------------------------
// PFA cross-pair pointwise: primary positions in branch L pair with the
// mirrored positions of branch R (the (b, M-b) antipodal pair), twiddle g
// rotated by the constant w3 = omega_M^b. Unlike self-pairs every (L, R)
// pairing is distinct: the full group/slot range is iterated and both
// heads are evaluated single-sidedly.
// ------------------------------------------------------------------
template<bool Sq>static inline void q_pw_head_cross(double *L, double *R, double *oL, double *oR,
                                                  const pq16_plan *pl, double w3r, double w3i,
                                                  sb_dvec sc, sb_dvec qsc){
    const sb_vec P8 = PQ16_P8();
    const __m256i COL = PQ16_COL();

    // lane 0: positions 0..7 of both branches, partner = part8 of the other
    qcv xl, yl, xr, yr;
    xl.re = sb__fn(i32gather_pd)(COL, L, 8);  xl.im = sb__fn(i32gather_pd)(COL, L + 8, 8);
    xr.re = sb__fn(i32gather_pd)(COL, R, 8);  xr.im = sb__fn(i32gather_pd)(COL, R + 8, 8);
    if constexpr(Sq){ yl = xl; yr = xr; }
    else{
        yl.re = sb__fn(i32gather_pd)(COL, oL, 8); yl.im = sb__fn(i32gather_pd)(COL, oL + 8, 8);
        yr.re = sb__fn(i32gather_pd)(COL, oR, 8); yr.im = sb__fn(i32gather_pd)(COL, oR + 8, 8);
    }
    qcv xrp = q_perm8(xr, P8), yrp = Sq ? xrp : q_perm8(yr, P8);
    qcv xlp = q_perm8(xl, P8), ylp = Sq ? xlp : q_perm8(yl, P8);
    qcv wl = q_pq_head_w(pl, w3r, w3i);
    qcv wr = q_pq_head_w(pl, w3r, -w3i);
    qcv zl = q_pq_eval(xl, xrp, yl, yrp, wl, sc, qsc);
    qcv zr = q_pq_eval(xr, xlp, yr, ylp, wr, sc, qsc);
    sb__fn(i32scatter_pd)(L, COL, zl.re, 8);
    sb__fn(i32scatter_pd)(L + 8, COL, zl.im, 8);
    sb__fn(i32scatter_pd)(R, COL, zr.re, 8);
    sb__fn(i32scatter_pd)(R + 8, COL, zr.im, 8);

    // lanes 1..7, full slot range: L (q, t) <-> R (7-q, part8-lane)
    q_gsel gs = q_pq_gsel_rot(pl->pq, w3r, w3i);
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = q, vr = 7u - q;
        qcv x  = q_ld(L + 16u * vl);
        qcv xn = q_perm8(q_ld(R + 16u * vr), P8);
        qcv w = q_pq_w(&gs, q);
        qcv outl, outr;
        if constexpr(Sq) q_pq_pair_sq(&outl, &outr, x, xn, w, sc, qsc);
        else q_pq_pair(&outl, &outr, x, xn, q_ld(oL + 16u * vl), q_perm8(q_ld(oR + 16u * vr), P8), w, sc, qsc);
        sb__fn(mask_store_pd)(L + 16u * vl,     sb_k8(0xFE), outl.re);
        sb__fn(mask_store_pd)(L + 16u * vl + 8, sb_k8(0xFE), outl.im);
        outr = q_perm8(outr, P8);
        sb__fn(mask_store_pd)(R + 16u * vr,     sb_k8(0xFE), outr.re);
        sb__fn(mask_store_pd)(R + 16u * vr + 8, sb_k8(0xFE), outr.im);
    }
}

template<bool Sq>static inline void q_pw_groups_cross(double *L, double *R, double *oL, double *oR,
                                                    uint32_t gl, uint32_t gr, const pq16_plan *pl,
                                                    double w3r, double w3i, sb_dvec sc, sb_dvec qsc){
    q_gsel gs = q_pq_gsel_rot(pl->pq + 32u * (size_t)gl, w3r, w3i);
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = (size_t)gl * 8u + q, vr = (size_t)gr * 8u + 7u - q;
        qcv x  = q_ld(L + 16u * vl);
        qcv xn = q_rev(q_ld(R + 16u * vr));
        qcv w  = q_pq_w(&gs, q);
        qcv outl, outr;
        if constexpr(Sq) q_pq_pair_sq(&outl, &outr, x, xn, w, sc, qsc);
        else q_pq_pair(&outl, &outr, x, xn, q_ld(oL + 16u * vl), q_rev(q_ld(oR + 16u * vr)), w, sc, qsc);
        q_st(L + 16u * vl, outl);
        q_st(R + 16u * vr, q_rev(outr));
    }
}

// fused cross pointwise + inverse leaves on both branches
template<bool Sq>static inline void pq16_pointwise_cross_ileaves_t(double *L, double *R,
                                                                 double *oL, double *oR,
                                                                 uint32_t n, double sc_d,
                                                                 double w3r, double w3i,
                                                                 uint32_t leaf,
                                                                 const pq16_plan *pl){
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);

    q_pw_head_cross<Sq>(L, R, oL, oR, pl, w3r, w3i, sc, qsc);          // group 0
    q_pw_groups_cross<Sq>(L, R, oL, oR, 1, 1, pl, w3r, w3i, sc, qsc);  // base 64
    if(leaf == 128u){
        pq16_ileaf128_run(L, 128u, pl);
        pq16_ileaf128_run(R, 128u, pl);
    }else{
        q_ileaf_group(L, 0, leaf, pl); q_ileaf_group(L, 1, leaf, pl);
        q_ileaf_group(R, 0, leaf, pl); q_ileaf_group(R, 1, leaf, pl);
    }
    for(uint32_t base = 128; base < n; base <<= 1){
        uint32_t g0 = base / 64u;
        for(uint32_t gl = g0; gl < 2u * g0; ++gl){       // full range
            uint32_t gr = 3u * g0 - 1u - gl;
            q_pw_groups_cross<Sq>(L, R, oL, oR, gl, gr, pl, w3r, w3i, sc, qsc);
            if(leaf != 128u){
                q_ileaf_group(L, gl, leaf, pl);
                q_ileaf_group(R, gr, leaf, pl);
            }else if(gl & 1u){
                pq16_ileaf128_run(L + 256u * (size_t)((gl - 1u) >> 1), 128u, pl);
                pq16_ileaf128_run(R + 256u * (size_t)(gr >> 1), 128u, pl);
            }
        }
    }
}
static inline void pq16_pointwise_cross_ileaves(double *L, double *R, double *oL, double *oR, uint32_t n,
                                                double sc_d, double w3r, double w3i, uint32_t leaf,
                                                const pq16_plan *pl){
    if(oL == L && oR == R) pq16_pointwise_cross_ileaves_t<true>(L, R, oL, oR, n, sc_d, w3r, w3i, leaf, pl);
    else                   pq16_pointwise_cross_ileaves_t<false>(L, R, oL, oR, n, sc_d, w3r, w3i, leaf, pl);
}

// ------------------------------------------------------------------
// v4 (2026-10-31): the two-term pointwise of a dot (core/pq16.cpp dot_spectra), D = A0 B0 + A1 B1 on the same stored
// groups as the kernels above, the two pairs' outputs summed in registers, then the inverse leaves once on D (they are
// linear). The dot ran each pair's pointwise with its own leaves on a copy of its stored spectrum and summed the two
// whole spectra: two leaf passes, an addition pass and two copies (a dot of 2560 x 2560 limbs 21 us against 8 us for a
// product's pointwise, inverse and emit). D may be A0 (each slot's loads precede its stores, as in place); the other
// sources are read only.
// ------------------------------------------------------------------
static inline void q_pw2_head(double *D, const double *A0, const double *B0, const double *A1, const double *B1,
                              const pq16_plan *pl, sb_dvec sc, sb_dvec qsc){
    const sb_vec P8 = PQ16_P8();
    const __m256i COL = PQ16_COL();
    const qcv w = q_pq_head_w(pl, 1.0, 0.0);
    qcv z[2];
    for(unsigned t = 0; t < 2; ++t){
        const double *A = t ? A1 : A0, *B = t ? B1 : B0;
        qcv x, y;
        x.re = sb__fn(i32gather_pd)(COL, A, 8); x.im = sb__fn(i32gather_pd)(COL, A + 8, 8);
        y.re = sb__fn(i32gather_pd)(COL, B, 8); y.im = sb__fn(i32gather_pd)(COL, B + 8, 8);
        z[t] = q_pq_eval(x, q_perm8(x, P8), y, q_perm8(y, P8), w, sc, qsc);
    }
    q_gsel gs = q_pq_gsel(pl->pq);
    qcv outl[4], outr[4];
    for(uint32_t q = 0; q < 4; ++q){
        size_t vl = q, vr = 7u - q;
        qcv wq = q_pq_w(&gs, q), l0, r0, l1, r1;
        q_pq_pair(&l0, &r0, q_ld(A0 + 16u * vl), q_perm8(q_ld(A0 + 16u * vr), P8), q_ld(B0 + 16u * vl),
                  q_perm8(q_ld(B0 + 16u * vr), P8), wq, sc, qsc);
        q_pq_pair(&l1, &r1, q_ld(A1 + 16u * vl), q_perm8(q_ld(A1 + 16u * vr), P8), q_ld(B1 + 16u * vl),
                  q_perm8(q_ld(B1 + 16u * vr), P8), wq, sc, qsc);
        outl[q] = q_add(l0, l1), outr[q] = q_perm8(q_add(r0, r1), P8);
    }
    const qcv zs = q_add(z[0], z[1]);   // lane 0 of slots 0..7 (the stores below keep lanes 1..7)
    sb__fn(i32scatter_pd)(D, COL, zs.re, 8);
    sb__fn(i32scatter_pd)(D + 8, COL, zs.im, 8);
    for(uint32_t q = 0; q < 4; ++q){
        size_t vl = q, vr = 7u - q;
        sb__fn(mask_store_pd)(D + 16u * vl,     sb_k8(0xFE), outl[q].re);
        sb__fn(mask_store_pd)(D + 16u * vl + 8, sb_k8(0xFE), outl[q].im);
        sb__fn(mask_store_pd)(D + 16u * vr,     sb_k8(0xFE), outr[q].re);
        sb__fn(mask_store_pd)(D + 16u * vr + 8, sb_k8(0xFE), outr[q].im);
    }
}
static inline void q_pw2_groups(double *D, const double *A0, const double *B0, const double *A1, const double *B1,
                                uint32_t gl, uint32_t gr, const pq16_plan *pl, sb_dvec sc, sb_dvec qsc){
    uint32_t qe = gl == gr ? 4u : 8u;
    q_gsel gs = q_pq_gsel(pl->pq + 32u * (size_t)gl);
    for(uint32_t q = 0; q < qe; ++q){
        size_t vl = (size_t)gl * 8u + q, vr = (size_t)gr * 8u + 7u - q;
        qcv w = q_pq_w(&gs, q), l0, r0, l1, r1;
        q_pq_pair(&l0, &r0, q_ld(A0 + 16u * vl), q_rev(q_ld(A0 + 16u * vr)), q_ld(B0 + 16u * vl),
                  q_rev(q_ld(B0 + 16u * vr)), w, sc, qsc);
        q_pq_pair(&l1, &r1, q_ld(A1 + 16u * vl), q_rev(q_ld(A1 + 16u * vr)), q_ld(B1 + 16u * vl),
                  q_rev(q_ld(B1 + 16u * vr)), w, sc, qsc);
        q_st(D + 16u * vl, q_add(l0, l1));
        q_st(D + 16u * vr, q_rev(q_add(r0, r1)));
    }
}
static inline void pq16_pointwise2_ileaves(double *D, const double *A0, const double *B0, const double *A1,
                                           const double *B1, uint32_t n, double sc_d, uint32_t leaf,
                                           const pq16_plan *pl){
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    q_pw2_head(D, A0, B0, A1, B1, pl, sc, qsc);           // group 0
    q_pw2_groups(D, A0, B0, A1, B1, 1, 1, pl, sc, qsc);   // base 64: in-group mirror
    if(leaf == 128u) pq16_ileaf128_run(D, 128u, pl);
    else { q_ileaf_group(D, 0, leaf, pl); q_ileaf_group(D, 1, leaf, pl); }
    for(uint32_t base = 128; base < n; base <<= 1){
        const uint32_t g0 = base / 64u;
        for(uint32_t gl = g0; gl < g0 + base / 128u; ++gl){   // as pq16_pw_rng
            uint32_t gr = 3u * g0 - 1u - gl;
            q_pw2_groups(D, A0, B0, A1, B1, gl, gr, pl, sc, qsc);
            if(leaf != 128u){
                q_ileaf_group(D, gl, leaf, pl);
                q_ileaf_group(D, gr, leaf, pl);
            }else if(base == 128u){
                pq16_ileaf128_run(D + 256u * (size_t)(gl >> 1), 128u, pl);
            }else if(gl & 1u){
                pq16_ileaf128_run(D + 256u * (size_t)((gl - 1u) >> 1), 128u, pl);
                pq16_ileaf128_run(D + 256u * (size_t)(gr >> 1), 128u, pl);
            }
        }
    }
}
// The cross pairs (branches L, R of D; L0, R0 of A0, oL0, oR0 of B0, the same of A1, B1).
static inline void q_pw2_head_cross(double *DL, double *DR, const double *const S[8], const pq16_plan *pl, double w3r,
                                    double w3i, sb_dvec sc, sb_dvec qsc){
    const sb_vec P8 = PQ16_P8();
    const __m256i COL = PQ16_COL();
    const qcv wl = q_pq_head_w(pl, w3r, w3i), wr = q_pq_head_w(pl, w3r, -w3i);
    qcv zl = {}, zr = {};
    for(unsigned t = 0; t < 2; ++t){
        const double *L = S[4 * t], *R = S[4 * t + 1], *oL = S[4 * t + 2], *oR = S[4 * t + 3];
        qcv xl, yl, xr, yr;
        xl.re = sb__fn(i32gather_pd)(COL, L, 8);  xl.im = sb__fn(i32gather_pd)(COL, L + 8, 8);
        xr.re = sb__fn(i32gather_pd)(COL, R, 8);  xr.im = sb__fn(i32gather_pd)(COL, R + 8, 8);
        yl.re = sb__fn(i32gather_pd)(COL, oL, 8); yl.im = sb__fn(i32gather_pd)(COL, oL + 8, 8);
        yr.re = sb__fn(i32gather_pd)(COL, oR, 8); yr.im = sb__fn(i32gather_pd)(COL, oR + 8, 8);
        const qcv l = q_pq_eval(xl, q_perm8(xr, P8), yl, q_perm8(yr, P8), wl, sc, qsc);
        const qcv r = q_pq_eval(xr, q_perm8(xl, P8), yr, q_perm8(yl, P8), wr, sc, qsc);
        zl = t ? q_add(zl, l) : l, zr = t ? q_add(zr, r) : r;
    }
    q_gsel gs = q_pq_gsel_rot(pl->pq, w3r, w3i);
    qcv outl[8], outr[8];
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = q, vr = 7u - q;
        qcv w = q_pq_w(&gs, q), sl = {}, sr = {};
        for(unsigned t = 0; t < 2; ++t){
            const double *L = S[4 * t], *R = S[4 * t + 1], *oL = S[4 * t + 2], *oR = S[4 * t + 3];
            qcv l, r;
            q_pq_pair(&l, &r, q_ld(L + 16u * vl), q_perm8(q_ld(R + 16u * vr), P8), q_ld(oL + 16u * vl),
                      q_perm8(q_ld(oR + 16u * vr), P8), w, sc, qsc);
            sl = t ? q_add(sl, l) : l, sr = t ? q_add(sr, r) : r;
        }
        outl[q] = sl, outr[q] = q_perm8(sr, P8);
    }
    sb__fn(i32scatter_pd)(DL, COL, zl.re, 8);
    sb__fn(i32scatter_pd)(DL + 8, COL, zl.im, 8);
    sb__fn(i32scatter_pd)(DR, COL, zr.re, 8);
    sb__fn(i32scatter_pd)(DR + 8, COL, zr.im, 8);
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = q, vr = 7u - q;
        sb__fn(mask_store_pd)(DL + 16u * vl,     sb_k8(0xFE), outl[q].re);
        sb__fn(mask_store_pd)(DL + 16u * vl + 8, sb_k8(0xFE), outl[q].im);
        sb__fn(mask_store_pd)(DR + 16u * vr,     sb_k8(0xFE), outr[q].re);
        sb__fn(mask_store_pd)(DR + 16u * vr + 8, sb_k8(0xFE), outr[q].im);
    }
}
static inline void q_pw2_groups_cross(double *DL, double *DR, const double *const S[8], uint32_t gl, uint32_t gr,
                                      const pq16_plan *pl, double w3r, double w3i, sb_dvec sc, sb_dvec qsc){
    q_gsel gs = q_pq_gsel_rot(pl->pq + 32u * (size_t)gl, w3r, w3i);
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = (size_t)gl * 8u + q, vr = (size_t)gr * 8u + 7u - q;
        qcv w = q_pq_w(&gs, q), sl = {}, sr = {};
        for(unsigned t = 0; t < 2; ++t){
            const double *L = S[4 * t], *R = S[4 * t + 1], *oL = S[4 * t + 2], *oR = S[4 * t + 3];
            qcv l, r;
            q_pq_pair(&l, &r, q_ld(L + 16u * vl), q_rev(q_ld(R + 16u * vr)), q_ld(oL + 16u * vl),
                      q_rev(q_ld(oR + 16u * vr)), w, sc, qsc);
            sl = t ? q_add(sl, l) : l, sr = t ? q_add(sr, r) : r;
        }
        q_st(DL + 16u * vl, sl);
        q_st(DR + 16u * vr, q_rev(sr));
    }
}
// As pq16_pointwise_cross_ileaves on D's branches DL, DR; S: L, R, oL, oR of the first pair, then of the second.
static inline void pq16_pointwise2_cross_ileaves(double *DL, double *DR, const double *const S[8], uint32_t n,
                                                 double sc_d, double w3r, double w3i, uint32_t leaf,
                                                 const pq16_plan *pl){
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    q_pw2_head_cross(DL, DR, S, pl, w3r, w3i, sc, qsc);
    q_pw2_groups_cross(DL, DR, S, 1, 1, pl, w3r, w3i, sc, qsc);
    if(leaf == 128u){
        pq16_ileaf128_run(DL, 128u, pl);
        pq16_ileaf128_run(DR, 128u, pl);
    }else{
        q_ileaf_group(DL, 0, leaf, pl); q_ileaf_group(DL, 1, leaf, pl);
        q_ileaf_group(DR, 0, leaf, pl); q_ileaf_group(DR, 1, leaf, pl);
    }
    for(uint32_t base = 128; base < n; base <<= 1){
        uint32_t g0 = base / 64u;
        for(uint32_t gl = g0; gl < 2u * g0; ++gl){
            uint32_t gr = 3u * g0 - 1u - gl;
            q_pw2_groups_cross(DL, DR, S, gl, gr, pl, w3r, w3i, sc, qsc);
            if(leaf != 128u){
                q_ileaf_group(DL, gl, leaf, pl);
                q_ileaf_group(DR, gr, leaf, pl);
            }else if(gl & 1u){
                pq16_ileaf128_run(DL + 256u * (size_t)((gl - 1u) >> 1), 128u, pl);
                pq16_ileaf128_run(DR + 256u * (size_t)(gr >> 1), 128u, pl);
            }
        }
    }
}

// ------------------------------------------------------------------
// v4 (2026-10-31): the rows of a matrix product on stored spectra in one pass (libsbn v3's FFT matrix episode,
// src/backend/pq16/matrix.hpp): row r of R has the spectra A[r][0], A[r][1]; D_rc = A_r0 B_0c + A_r1 B_1c for c < C
// (C = 1: a matrix times a vector), written over A_rc (C = 1: over A_r0, A_r1 read only), B read only, each group of
// every input read once and every output's inverse leaves fused. Every slot's loads precede its stores. A composition's
// four dots read 16 spectra and wrote 4; its rows read 8 (an application's or adjustment's two dots 8, their rows 6).
// lo, hi: the branch offsets of a cross pair (the self branch: 0).
// A team's part (v4 2026-11-01): every part runs the passes' units (a group pair's slots and the leaves of its groups,
// of every row and column) in the same order and takes those whose first group's position (in groups, all branches
// in order: N / 64 of them) lies in [lo, hi); a unit's groups are its own, so the parts write disjoint groups.
// nullptr: every unit.
// ------------------------------------------------------------------
struct q_part {
    uint32_t lo, hi, at;
};
static inline bool q_take(q_part *pt, uint32_t groups){
    if(!pt) return true;
    const bool own = pt->at >= pt->lo && pt->at < pt->hi;
    pt->at += groups;
    return own;
}
template<unsigned C> static inline void q_pwr_head(double *const A[2], const double *const B[2][2], const pq16_plan *pl,
                                                   sb_dvec sc, sb_dvec qsc){
    const sb_vec P8 = PQ16_P8();
    const __m256i COL = PQ16_COL();
    const qcv w = q_pq_head_w(pl, 1.0, 0.0);
    qcv x[2], z[C];
    for(unsigned k = 0; k < 2; ++k){
        x[k].re = sb__fn(i32gather_pd)(COL, A[k], 8); x[k].im = sb__fn(i32gather_pd)(COL, A[k] + 8, 8);
    }
    for(unsigned c = 0; c < C; ++c)
        for(unsigned k = 0; k < 2; ++k){
            qcv y;
            y.re = sb__fn(i32gather_pd)(COL, B[k][c], 8); y.im = sb__fn(i32gather_pd)(COL, B[k][c] + 8, 8);
            const qcv t = q_pq_eval(x[k], q_perm8(x[k], P8), y, q_perm8(y, P8), w, sc, qsc);
            z[c] = k ? q_add(z[c], t) : t;
        }
    q_gsel gs = q_pq_gsel(pl->pq);
    qcv outl[C][4], outr[C][4];
    for(uint32_t q = 0; q < 4; ++q){
        size_t vl = q, vr = 7u - q;
        const qcv wq = q_pq_w(&gs, q);
        qcv xa[2], xn[2];
        for(unsigned k = 0; k < 2; ++k) xa[k] = q_ld(A[k] + 16u * vl), xn[k] = q_perm8(q_ld(A[k] + 16u * vr), P8);
        for(unsigned c = 0; c < C; ++c){
            qcv sl, sr;
            for(unsigned k = 0; k < 2; ++k){
                qcv l, r;
                q_pq_pair(&l, &r, xa[k], xn[k], q_ld(B[k][c] + 16u * vl), q_perm8(q_ld(B[k][c] + 16u * vr), P8), wq, sc, qsc);
                sl = k ? q_add(sl, l) : l, sr = k ? q_add(sr, r) : r;
            }
            outl[c][q] = sl, outr[c][q] = q_perm8(sr, P8);
        }
    }
    for(unsigned c = 0; c < C; ++c){
        double *D = A[c];
        sb__fn(i32scatter_pd)(D, COL, z[c].re, 8);
        sb__fn(i32scatter_pd)(D + 8, COL, z[c].im, 8);
        for(uint32_t q = 0; q < 4; ++q){
            size_t vl = q, vr = 7u - q;
            sb__fn(mask_store_pd)(D + 16u * vl,     sb_k8(0xFE), outl[c][q].re);
            sb__fn(mask_store_pd)(D + 16u * vl + 8, sb_k8(0xFE), outl[c][q].im);
            sb__fn(mask_store_pd)(D + 16u * vr,     sb_k8(0xFE), outr[c][q].re);
            sb__fn(mask_store_pd)(D + 16u * vr + 8, sb_k8(0xFE), outr[c][q].im);
        }
    }
}
template<unsigned C> static inline void q_pwr_groups(double *const A[2], const double *const B[2][2], uint32_t gl,
                                                     uint32_t gr, const pq16_plan *pl, sb_dvec sc, sb_dvec qsc){
    uint32_t qe = gl == gr ? 4u : 8u;
    q_gsel gs = q_pq_gsel(pl->pq + 32u * (size_t)gl);
    for(uint32_t q = 0; q < qe; ++q){
        size_t vl = (size_t)gl * 8u + q, vr = (size_t)gr * 8u + 7u - q;
        const qcv w = q_pq_w(&gs, q);
        qcv xa[2], xn[2], sl[C], sr[C];
        for(unsigned k = 0; k < 2; ++k) xa[k] = q_ld(A[k] + 16u * vl), xn[k] = q_rev(q_ld(A[k] + 16u * vr));
        for(unsigned c = 0; c < C; ++c)
            for(unsigned k = 0; k < 2; ++k){
                qcv l, r;
                q_pq_pair(&l, &r, xa[k], xn[k], q_ld(B[k][c] + 16u * vl), q_rev(q_ld(B[k][c] + 16u * vr)), w, sc, qsc);
                sl[c] = k ? q_add(sl[c], l) : l, sr[c] = k ? q_add(sr[c], r) : r;
            }
        for(unsigned c = 0; c < C; ++c){
            q_st(A[c] + 16u * vl, sl[c]);
            q_st(A[c] + 16u * vr, q_rev(sr[c]));
        }
    }
}
// The self branch (as pq16_pointwise2_ileaves; the branch at offset 0).
template<unsigned C> static inline void pq16_pointwise_rows_ileaves(double *const (*A)[2], const double *const B[2][2],
                                                                    unsigned R, uint32_t n, double sc_d, uint32_t leaf,
                                                                    const pq16_plan *pl, q_part *pt = nullptr){
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    if(q_take(pt, 2u)){   // groups 0, 1
        for(unsigned r = 0; r < R; ++r) q_pwr_head<C>(A[r], B, pl, sc, qsc);           // group 0
        for(unsigned r = 0; r < R; ++r) q_pwr_groups<C>(A[r], B, 1, 1, pl, sc, qsc);   // base 64: in-group mirror
        for(unsigned r = 0; r < R; ++r)
            for(unsigned c = 0; c < C; ++c){
                if(leaf == 128u) pq16_ileaf128_run(A[r][c], 128u, pl);
                else { q_ileaf_group(A[r][c], 0, leaf, pl); q_ileaf_group(A[r][c], 1, leaf, pl); }
            }
    }
    for(uint32_t base = 128; base < n; base <<= 1){
        const uint32_t g0 = base / 64u, ge = g0 + base / 128u;
        for(uint32_t gl = g0; gl < ge; ++gl){   // as pq16_pw_rng; units of two pairs (a 128-leaf's two groups)
            if((gl - g0) % 2u == 0u && !q_take(pt, ge - gl >= 2u ? 4u : 2u)){
                ++gl;
                continue;
            }
            uint32_t gr = 3u * g0 - 1u - gl;
            for(unsigned r = 0; r < R; ++r) q_pwr_groups<C>(A[r], B, gl, gr, pl, sc, qsc);
            for(unsigned r = 0; r < R; ++r)
                for(unsigned c = 0; c < C; ++c){
                    double *D = A[r][c];
                    if(leaf != 128u){
                        q_ileaf_group(D, gl, leaf, pl);
                        q_ileaf_group(D, gr, leaf, pl);
                    }else if(base == 128u){
                        pq16_ileaf128_run(D + 256u * (size_t)(gl >> 1), 128u, pl);
                    }else if(gl & 1u){
                        pq16_ileaf128_run(D + 256u * (size_t)((gl - 1u) >> 1), 128u, pl);
                        pq16_ileaf128_run(D + 256u * (size_t)(gr >> 1), 128u, pl);
                    }
                }
        }
    }
}
// The cross pairs (branches at lo, hi of every spectrum), as q_pw2_head_cross / q_pw2_groups_cross.
template<unsigned C> static inline void q_pwr_head_cross(double *const A[2], const double *const B[2][2], size_t lo,
                                                         size_t hi, const pq16_plan *pl, double w3r, double w3i,
                                                         sb_dvec sc, sb_dvec qsc){
    const sb_vec P8 = PQ16_P8();
    const __m256i COL = PQ16_COL();
    const qcv wl = q_pq_head_w(pl, w3r, w3i), wr = q_pq_head_w(pl, w3r, -w3i);
    qcv zl[C], zr[C];
    for(unsigned c = 0; c < C; ++c)
        for(unsigned k = 0; k < 2; ++k){
            const double *L = A[k] + lo, *R = A[k] + hi, *oL = B[k][c] + lo, *oR = B[k][c] + hi;
            qcv xl, yl, xr, yr;
            xl.re = sb__fn(i32gather_pd)(COL, L, 8);  xl.im = sb__fn(i32gather_pd)(COL, L + 8, 8);
            xr.re = sb__fn(i32gather_pd)(COL, R, 8);  xr.im = sb__fn(i32gather_pd)(COL, R + 8, 8);
            yl.re = sb__fn(i32gather_pd)(COL, oL, 8); yl.im = sb__fn(i32gather_pd)(COL, oL + 8, 8);
            yr.re = sb__fn(i32gather_pd)(COL, oR, 8); yr.im = sb__fn(i32gather_pd)(COL, oR + 8, 8);
            const qcv l = q_pq_eval(xl, q_perm8(xr, P8), yl, q_perm8(yr, P8), wl, sc, qsc);
            const qcv r = q_pq_eval(xr, q_perm8(xl, P8), yr, q_perm8(yl, P8), wr, sc, qsc);
            zl[c] = k ? q_add(zl[c], l) : l, zr[c] = k ? q_add(zr[c], r) : r;
        }
    q_gsel gs = q_pq_gsel_rot(pl->pq, w3r, w3i);
    qcv outl[C][8], outr[C][8];
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = q, vr = 7u - q;
        const qcv w = q_pq_w(&gs, q);
        qcv xl[2], xr[2];
        for(unsigned k = 0; k < 2; ++k) xl[k] = q_ld(A[k] + lo + 16u * vl), xr[k] = q_perm8(q_ld(A[k] + hi + 16u * vr), P8);
        for(unsigned c = 0; c < C; ++c){
            qcv sl, sr;
            for(unsigned k = 0; k < 2; ++k){
                qcv l, r;
                q_pq_pair(&l, &r, xl[k], xr[k], q_ld(B[k][c] + lo + 16u * vl), q_perm8(q_ld(B[k][c] + hi + 16u * vr), P8),
                          w, sc, qsc);
                sl = k ? q_add(sl, l) : l, sr = k ? q_add(sr, r) : r;
            }
            outl[c][q] = sl, outr[c][q] = q_perm8(sr, P8);
        }
    }
    for(unsigned c = 0; c < C; ++c){
        double *DL = A[c] + lo, *DR = A[c] + hi;
        sb__fn(i32scatter_pd)(DL, COL, zl[c].re, 8);
        sb__fn(i32scatter_pd)(DL + 8, COL, zl[c].im, 8);
        sb__fn(i32scatter_pd)(DR, COL, zr[c].re, 8);
        sb__fn(i32scatter_pd)(DR + 8, COL, zr[c].im, 8);
        for(uint32_t q = 0; q < 8; ++q){
            size_t vl = q, vr = 7u - q;
            sb__fn(mask_store_pd)(DL + 16u * vl,     sb_k8(0xFE), outl[c][q].re);
            sb__fn(mask_store_pd)(DL + 16u * vl + 8, sb_k8(0xFE), outl[c][q].im);
            sb__fn(mask_store_pd)(DR + 16u * vr,     sb_k8(0xFE), outr[c][q].re);
            sb__fn(mask_store_pd)(DR + 16u * vr + 8, sb_k8(0xFE), outr[c][q].im);
        }
    }
}
template<unsigned C> static inline void q_pwr_groups_cross(double *const A[2], const double *const B[2][2], size_t lo,
                                                           size_t hi, uint32_t gl, uint32_t gr, const pq16_plan *pl,
                                                           double w3r, double w3i, sb_dvec sc, sb_dvec qsc){
    q_gsel gs = q_pq_gsel_rot(pl->pq + 32u * (size_t)gl, w3r, w3i);
    for(uint32_t q = 0; q < 8; ++q){
        size_t vl = (size_t)gl * 8u + q, vr = (size_t)gr * 8u + 7u - q;
        const qcv w = q_pq_w(&gs, q);
        qcv xl[2], xr[2], sl[C], sr[C];
        for(unsigned k = 0; k < 2; ++k) xl[k] = q_ld(A[k] + lo + 16u * vl), xr[k] = q_rev(q_ld(A[k] + hi + 16u * vr));
        for(unsigned c = 0; c < C; ++c)
            for(unsigned k = 0; k < 2; ++k){
                qcv l, r;
                q_pq_pair(&l, &r, xl[k], xr[k], q_ld(B[k][c] + lo + 16u * vl), q_rev(q_ld(B[k][c] + hi + 16u * vr)), w,
                          sc, qsc);
                sl[c] = k ? q_add(sl[c], l) : l, sr[c] = k ? q_add(sr[c], r) : r;
            }
        for(unsigned c = 0; c < C; ++c){
            q_st(A[c] + lo + 16u * vl, sl[c]);
            q_st(A[c] + hi + 16u * vr, q_rev(sr[c]));
        }
    }
}
// As pq16_pointwise2_cross_ileaves on every output's branches at lo, hi.
template<unsigned C> static inline void pq16_pointwise_rows_cross_ileaves(double *const (*A)[2], const double *const B[2][2],
                                                                          unsigned R, size_t lo, size_t hi, uint32_t n,
                                                                          double sc_d, double w3r, double w3i,
                                                                          uint32_t leaf, const pq16_plan *pl,
                                                                          q_part *pt = nullptr){
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    if(q_take(pt, 4u)){   // groups 0, 1 of both branches
        for(unsigned r = 0; r < R; ++r) q_pwr_head_cross<C>(A[r], B, lo, hi, pl, w3r, w3i, sc, qsc);
        for(unsigned r = 0; r < R; ++r) q_pwr_groups_cross<C>(A[r], B, lo, hi, 1, 1, pl, w3r, w3i, sc, qsc);
        for(unsigned r = 0; r < R; ++r)
            for(unsigned c = 0; c < C; ++c){
                double *DL = A[r][c] + lo, *DR = A[r][c] + hi;
                if(leaf == 128u){
                    pq16_ileaf128_run(DL, 128u, pl);
                    pq16_ileaf128_run(DR, 128u, pl);
                }else{
                    q_ileaf_group(DL, 0, leaf, pl); q_ileaf_group(DL, 1, leaf, pl);
                    q_ileaf_group(DR, 0, leaf, pl); q_ileaf_group(DR, 1, leaf, pl);
                }
            }
    }
    for(uint32_t base = 128; base < n; base <<= 1){
        uint32_t g0 = base / 64u;
        for(uint32_t gl = g0; gl < 2u * g0; ++gl){   // units of two (a 128-leaf's two groups)
            if((gl - g0) % 2u == 0u && !q_take(pt, 2u * g0 - gl >= 2u ? 4u : 2u)){
                ++gl;
                continue;
            }
            uint32_t gr = 3u * g0 - 1u - gl;
            for(unsigned r = 0; r < R; ++r) q_pwr_groups_cross<C>(A[r], B, lo, hi, gl, gr, pl, w3r, w3i, sc, qsc);
            for(unsigned r = 0; r < R; ++r)
                for(unsigned c = 0; c < C; ++c){
                    double *DL = A[r][c] + lo, *DR = A[r][c] + hi;
                    if(leaf != 128u){
                        q_ileaf_group(DL, gl, leaf, pl);
                        q_ileaf_group(DR, gr, leaf, pl);
                    }else if(gl & 1u){
                        pq16_ileaf128_run(DL + 256u * (size_t)((gl - 1u) >> 1), 128u, pl);
                        pq16_ileaf128_run(DR + 256u * (size_t)(gr >> 1), 128u, pl);
                    }
                }
        }
    }
}

// ------------------------------------------------------------------
// emit layer: round, pack 2 tiles -> 8 limbs (lo/hi), SWAR carry chain.
// ------------------------------------------------------------------
// unsigned magic-bias round (clips negatives to 0): x in [0, 2^51)
static inline sb_vec q_mround(sb_dvec x){
    const sb_vec bias = sb_set1_64(0x4330000000000000LL);
    x = sb__fn(max_pd)(x, sb_dzero());
    return sb_sub(sb_as_ivec(sb_add(x, sb_as_dvec(bias))), bias);
}
typedef struct { sb_vec lo, hi; } q_lohi;
// 2 tiles of (re, im) integer coefficient pairs -> 8 packed u64 limbs.
// Wide split: each digit may carry up to 64 bits (lo + hi parts), so the
// codec band is precision-, not container-, limited.
template<bool PairFits64=false>
static inline q_lohi q_pack2i(sb_vec re0, sb_vec im0, sb_vec re1, sb_vec im1){
    sb_vec ul0 = sb_add(re0, sb_slli(im0, 16));
    sb_vec ul1 = sb_add(re1, sb_slli(im1, 16));
    const sb_vec IE = sb_setr_64(0, 2, 4, 6, 8, 10, 12, 14);
    const sb_vec IO = sb_setr_64(1, 3, 5, 7, 9, 11, 13, 15);
    sb_vec elo = sb__fn(permutex2var_epi64)(ul0, IE, ul1);
    sb_vec olo = sb__fn(permutex2var_epi64)(ul0, IO, ul1);
    q_lohi r;
    r.lo = sb_add(elo, sb_slli(olo, 32));
    const sb_vec carry=sb_maskz(sb_ltu(r.lo,elo),sb_set1_64(1));
    if constexpr(PairFits64){
        // C=ell*(2^16-1)^2, ell<=2^16 => C*(1+2^16)<2^64.
        // The first coefficient pair has no high half. The second
        // combine and the eventual inter-limb carry remain exact.
        r.hi=sb_add(sb_srli(olo,32),carry);
    }else{
        const sb_vec uh0=sb_add(sb_srli(im0,48),sb_maskz(sb_ltu(ul0,re0),sb_set1_64(1)));
        const sb_vec uh1=sb_add(sb_srli(im1,48),sb_maskz(sb_ltu(ul1,re1),sb_set1_64(1)));
        const sb_vec ehi=sb__fn(permutex2var_epi64)(uh0,IE,uh1);
        const sb_vec ohi=sb__fn(permutex2var_epi64)(uh0,IO,uh1);
        r.hi=sb_add(sb_add(ehi,sb_srli(olo,32)),sb_add(sb_slli(ohi,32),carry));
    }
    return r;
}
template<bool PairFits64=false>
static inline q_lohi q_pack2(qcv t0, qcv t1,size_t output_limb=0){
#ifdef PQ16_COEFFICIENT_OBSERVER
    alignas(64) double o0[16],o1[16];q_st(o0,t0);q_st(o1,t1);
    PQ16_COEFFICIENT_OBSERVER(output_limb,o0,o1);
#else
    (void)output_limb;
#endif
    if constexpr(PairFits64){
        // An interior-binade bias rounds tiny negative FFT errors to zero
        // without max(x,0). Its integer bit pattern vanishes after <<16,
        // so subtract the bias only once per coefficient pair.
        constexpr uint64_t bits=0x4338000000000000ull;
        static_assert((bits<<16)==0);
        const sb_vec bias=sb_set1_64(bits);const sb_dvec db=sb_as_dvec(bias);
        const sb_vec ul0=sb_sub(sb_add(sb_as_ivec(sb_add(t0.re,db)),sb_slli(sb_as_ivec(sb_add(t0.im,db)),16)),bias);
        const sb_vec ul1=sb_sub(sb_add(sb_as_ivec(sb_add(t1.re,db)),sb_slli(sb_as_ivec(sb_add(t1.im,db)),16)),bias);
        const sb_vec IE=sb_setr_64(0,2,4,6,8,10,12,14),IO=sb_setr_64(1,3,5,7,9,11,13,15);
        const sb_vec elo=sb__fn(permutex2var_epi64)(ul0,IE,ul1),olo=sb__fn(permutex2var_epi64)(ul0,IO,ul1);
        q_lohi q;q.lo=sb_add(elo,sb_slli(olo,32));q.hi=sb_add(sb_srli(olo,32),sb_maskz(sb_ltu(q.lo,elo),sb_set1_64(1)));
        return q;
    }
    return q_pack2i<PairFits64>(q_mround(t0.re), q_mround(t0.im),
                    q_mround(t1.re), q_mround(t1.im));
}

// SWAR carry chain: each step adds the previous step's hi (lane-shifted)
// into this step's lo and resolves the 8-lane carry ripple with a
// generate/propagate mask trick (one 8-bit add does the ripple).
typedef struct { sb_vec prev_hi; unsigned cin; } q_chain;
static inline sb_vec q_chain_step(q_chain *c, q_lohi p){
    sb_vec his = sb_alignr64(p.hi, c->prev_hi, 7);
    sb_vec sum = sb_add(p.lo, his);
    unsigned g  = (unsigned)sb_ltu(sum, his);
    unsigned pr = (unsigned)sb_eq(sum, sb_ones());
    unsigned cn = pr + ((g << 1) | c->cin);
    unsigned cy = cn ^ pr;
    sum = sb_add(sum, sb_set1_64(1), sb_k8(cy), sum);
    c->cin = (cn >> 8) & 1u;
    c->prev_hi = p.hi;
    return sum;
}
// close nf parallel front chains over rp[0, rl): front f's trailing carry
// (hi lane 7 + carry-in) ripples into front f+1; the carry past rl must
// vanish (returns 0 otherwise -- defensive, indicates a precision fault)
static inline int q_chains_close(uint64_t *rp, int64_t rl, const q_chain *ch,
                                 uint32_t nf, size_t limbs_front){
    for(uint32_t f = 0; f < nf; ++f){
        uint64_t hi7;
        memcpy(&hi7, (const char *)&ch[f].prev_hi + 56, 8);
        unsigned __int128 c = (unsigned __int128)hi7 + ch[f].cin;
        if((size_t)(f + 1) * limbs_front >= (size_t)rl){
            if(c) return 0;
            continue;
        }
        uint64_t *q = rp + (size_t)(f + 1) * limbs_front;
        uint64_t *qe = rp + rl;
        while(c && q < qe){ c += *q; *q++ = (uint64_t)c; c >>= 64; }
        if(c) return 0;
    }
    return 1;
}
// cyclic close (wrap / middle-product use, rl == nf*limbs_front): any
// carry surviving past rl re-enters at limb 0 -- the emitted array is
// then the product mod 2^(64*rl) - 1. Terminates in <= 2 sweeps (a full
// first sweep only survives an all-0xFF array, which it zeroes).
static inline int q_chains_close_cyc(uint64_t *rp, int64_t rl,
                                     const q_chain *ch, uint32_t nf,
                                     size_t limbs_front){
    uint64_t *qe = rp + rl;
    for(uint32_t f = 0; f < nf; ++f){
        uint64_t hi7;
        memcpy(&hi7, (const char *)&ch[f].prev_hi + 56, 8);
        unsigned __int128 c = (unsigned __int128)hi7 + ch[f].cin;
        uint64_t *q = (size_t)(f + 1) * limbs_front >= (size_t)rl
                    ? rp : rp + (size_t)(f + 1) * limbs_front;
        while(c){
            while(c && q < qe){ c += *q; *q++ = (uint64_t)c; c >>= 64; }
            q = rp;
        }
    }
    return 1;
}

// final inverse r22 at len n FUSED with the u16 emit: 4 quarter-fronts,
// each with its own carry chain. cyc: close the carry
// chains cyclically (mod 2^(64 rl) - 1) instead of demanding vanish.
template<bool PairFits64=false>
static inline int pq16_inv_final_emit(uint64_t *rp, int64_t rl, double *data,
                                      uint32_t n, const pq16_plan *pl,
                                      int cyc){
    const size_t limbs_q = n / 8u;                   // limbs per quarter
    q_chain ch[4];
    int64_t rem[4];
    for(int f = 0; f < 4; ++f){
        ch[f].prev_hi = sb_zero(); ch[f].cin = 0;
        rem[f] = rl - (int64_t)((size_t)f * limbs_q);
    }
    // named per-front state: a front-indexed o[4][2] defeats SROA here
    // (clang keeps it in memory, ~20 spills in the hot loop)
    double *p0 = data;
    double *p1 = data + 2u * (size_t)(n / 4u);
    double *p2 = data + 4u * (size_t)(n / 4u);
    double *p3 = data + 6u * (size_t)(n / 4u);
    size_t off0 = 0;
    size_t off1 = 1u * limbs_q;
    size_t off2 = 2u * limbs_q;
    size_t off3 = 3u * limbs_q;
    const double *twp = pl->tw22[__builtin_ctz(n)];
    const int twc = pq16_twc(n);
    for(uint32_t t = 0; t < n / 64u; ++t){
        qcv o0[2], o1[2], o2[2], o3[2];
        qcv w1a, w2a, w1b, w2b;
        pq16_tw22_get(twp, twc, &w1a, &w2a, &w1b, &w2b);
        twp += pq16_tw_step(twc);
        for(int u = 0; u < 2; ++u){
            qcv v[4] = { q_ld(p0 + 16 * u), q_ld(p1 + 16 * u),
                         q_ld(p2 + 16 * u), q_ld(p3 + 16 * u) };
            q_ibf4(v, u ? w1b : w1a, u ? w2b : w2a);
            o0[u] = v[0]; o1[u] = v[1]; o2[u] = v[2]; o3[u] = v[3];
        }
        p0 += 32; p1 += 32; p2 += 32; p3 += 32;
        q_lohi q;
        q = q_pack2<PairFits64>(o0[0], o0[1],off0);
        {const auto out=q_chain_step(&ch[0],q);if(rem[0]>0)q_st_tail(rp+off0,out,rem[0]);}
        q = q_pack2<PairFits64>(o1[0], o1[1],off1);
        {const auto out=q_chain_step(&ch[1],q);if(rem[1]>0)q_st_tail(rp+off1,out,rem[1]);}
        q = q_pack2<PairFits64>(o2[0], o2[1],off2);
        {const auto out=q_chain_step(&ch[2],q);if(rem[2]>0)q_st_tail(rp+off2,out,rem[2]);}
        q = q_pack2<PairFits64>(o3[0], o3[1],off3);
        {const auto out=q_chain_step(&ch[3],q);if(rem[3]>0)q_st_tail(rp+off3,out,rem[3]);}
        off0 += 8; off1 += 8; off2 += 8; off3 += 8;
        rem[0] -= 8; rem[1] -= 8; rem[2] -= 8; rem[3] -= 8;
    }
    return cyc ? q_chains_close_cyc(rp, rl, ch, 4, limbs_q) : q_chains_close(rp, rl, ch, 4, limbs_q);
}

// ------------------------------------------------------------------
// PFA inverse output, fused with the emit -- M branch
// streams, inverse radix-M per tile, lane-shuffle into M natural-order
// region fronts (region b = natural complex [b*n, (b+1)*n)), one carry
// chain each. Region b's tile at step t takes butterfly output
// y[(b*n + 8t) mod M] lane-shifted by the residue masks.
// ------------------------------------------------------------------
// merge form (M = 3). Both sub-tiles of all fronts cannot stay in
// registers; the shuffled outputs stage through an L1 buffer.
template<bool PairFits64=false>
__attribute__((always_inline))
static inline int q_pfa_emit_merge(uint64_t *rp, int64_t rl, double *data,
                                   uint32_t n, uint32_t M, int cyc){
    uint8_t km[8]; q_kmasks(km, M);
    const double *br[7]; size_t offsets[7]; uint32_t phi[7];
    int64_t rme[7];
    q_chain ch[7];
    const size_t limbs_b = (size_t)n / 2u;
    for(uint32_t b = 0; b < M; ++b){
        br[b]  = data + 2u * (size_t)n * b;
        offsets[b] = (size_t)b * limbs_b;
        rme[b] = rl - (int64_t)((size_t)b * limbs_b);
        phi[b] = (uint32_t)(((uint64_t)b * n) % M);
        ch[b].prev_hi = sb_zero(); ch[b].cin = 0;
    }
    alignas(64) double stage[7 * 2 * 16];
    for(uint32_t t = 0; t < n / 8u; t += 2){
        for(int u = 0; u < 2; ++u){
            qcv x[7], y[7];
            for(uint32_t b = 0; b < M; ++b){
                x[b] = q_ld(br[b]);
                br[b] += 16;
            }
            q_pfa_bfly(x, y, M, 1);
            for(uint32_t b = 0; b < M; ++b){
                uint32_t ph = (phi[b] + (uint32_t)(8 * u)) % M;
                q_st(stage + 32u * b + 16u * (uint32_t)u, q_lane_merge(y, M, ph, km));
            }
        }
        for(uint32_t b = 0; b < M; ++b){
            const q_lohi q=q_pack2<PairFits64>(q_ld(stage+32u*b),q_ld(stage+32u*b+16u),offsets[b]);
            const auto out=q_chain_step(&ch[b],q);if(rme[b]>0)q_st_tail(rp+offsets[b],out,rme[b]);
            offsets[b] += 8; rme[b] -= 8;
            phi[b] = (phi[b] + 16u) % M;
        }
    }
    return cyc ? q_chains_close_cyc(rp, rl, ch, M, limbs_b) : q_chains_close(rp, rl, ch, M, limbs_b);
}
// twiddle-fixup form (M = 5, 7): pre-rotate by conj(w^{b l}), inverse-DFT
// over relabeled branches; the region output is then a pure index relabel
// (rg[phi] rotates by 16 mod M, all vector slots stay constant).
template<bool PairFits64=false>
__attribute__((always_inline))
static inline int q_pfa_emit_tw(uint64_t *rp, int64_t rl, double *data,
                                uint32_t n, uint32_t M, const double *wt,
                                int cyc){
    const double *br[7]; size_t offsets[7];
    int64_t rme[7];
    q_chain ch[7];
    const size_t limbs_b = (size_t)n / 2u;
    for(uint32_t b = 0; b < M; ++b){
        br[b]  = data + 2u * (size_t)n * b;
        offsets[b] = (size_t)b * limbs_b;
        rme[b] = rl - (int64_t)((size_t)b * limbs_b);
        ch[b].prev_hi = sb_zero(); ch[b].cin = 0;
    }
    uint32_t rg[7];
    for(uint32_t b = 0; b < M; ++b)
        rg[(uint32_t)(((uint64_t)b * n) % M)] = b;
    const uint32_t sh8 = 8u % M, sh16 = 16u % M;
    alignas(64) double stage[7 * 2 * 16];
    for(uint32_t t = 0; t < n / 8u; t += 2){
        for(int u = 0; u < 2; ++u){
            qcv x[7], y[7];
            for(uint32_t b = 0; b < M; ++b){
                qcv w = q_ld(wt + 16u * b);
                x[b] = q_mulc(q_ld(br[b]), w);
                br[b] += 16;
            }
            q_pfa_bfly(x, y, M, 1);
            for(uint32_t j = 0; j < M; ++j){
                uint32_t slot = u ? rg[(j + M - sh8) % M] : rg[j];
                q_st(stage + 32u * slot + 16u * (uint32_t)u, y[j]);
            }
        }
        for(uint32_t b = 0; b < M; ++b){
            const q_lohi q=q_pack2<PairFits64>(q_ld(stage+32u*b),q_ld(stage+32u*b+16u),offsets[b]);
            const auto out=q_chain_step(&ch[b],q);if(rme[b]>0)q_st_tail(rp+offsets[b],out,rme[b]);
            offsets[b] += 8; rme[b] -= 8;
        }
        uint32_t tmp[7];
        for(uint32_t j = 0; j < M; ++j) tmp[(j + sh16) % M] = rg[j];
        for(uint32_t j = 0; j < M; ++j) rg[j] = tmp[j];
    }
    return cyc ? q_chains_close_cyc(rp, rl, ch, M, limbs_b) : q_chains_close(rp, rl, ch, M, limbs_b);
}
template<bool PairFits64=false>
static inline int pq16_pfa_emit(uint64_t *rp, int64_t rl, double *data,
                                uint32_t n, uint32_t M, const pq16_plan *,
                                int cyc){
    switch(M){
    case 3:  return q_pfa_emit_merge<PairFits64>(rp, rl, data, n, 3u, cyc);
    case 5:  return q_pfa_emit_tw<PairFits64>(rp, rl, data, n, 5u, pq16_fixed.wt5, cyc);
    default: return q_pfa_emit_tw<PairFits64>(rp, rl, data, n, 7u, pq16_fixed.wt7, cyc);
    }
}

// ------------------------------------------------------------------
// size chooser + public entry
// ------------------------------------------------------------------
/* the historical TLS singleton is now an alias of the SHARED plan
 * (G5-P0b; storage in src/plans.cpp -- link libsbn.a). Kept as a macro
 * so every `&pq16_tls_plan` call site stays verbatim. */


// smallest supported transform >= need: pow2 N or M*2^L (M = 3: branch >=
// 256; M = 5, 7: branch >= 128). Ties prefer the smaller M / pow2.
#ifndef PQ16_PFA7_MIN_BRANCH
#define PQ16_PFA7_MIN_BRANCH 128u
#endif
// largest supported transform (complex points); probed empirically with
// adversarial operands: pow2 and PFA-3/5 hold to 2^17, the
// direct-form radix-7 butterfly's longer FMA chains break first at
// N = 7*2^14, so PFA-7 is precision-capped at 2^16.
#ifndef PQ16_MAX_N
#define PQ16_MAX_N (1u << 17)
#endif
#ifndef PQ16_PFA7_MAX_N
#define PQ16_PFA7_MAX_N (1u << 16)
#endif
typedef struct { uint32_t nfull, branch, M; } pq16_size;

static inline pq16_size pq16_choose(uint32_t need, uint32_t maxn, uint32_t minimum_pow2=512){
    uint32_t p2 = minimum_pow2;
    while(p2 < need) p2 <<= 1;
    pq16_size best = { p2, p2, 1 };
    static const uint32_t Ms[3] = { 3, 5, 7 };
    for(int i = 0; i < 3; ++i){
        uint32_t M = Ms[i];
        uint32_t br = M == 3 ? 256u : 128u;
        while(M * br < need) br <<= 1;
        if(M == 7u && br < PQ16_PFA7_MIN_BRANCH) continue;
        if(M == 7u && M * br > PQ16_PFA7_MAX_N) continue;
        if(M * br < best.nfull && M * br <= maxn){
            best.nfull = M * br; best.branch = br; best.M = M;
        }
    }
    return best;
}

// rp[0 .. an+bn) = {ap, an} * {bp, bn}. Returns 1 on success, 0 if the
// size is outside the supported band. rp must not overlap the inputs.
// Workspace comes from sc; the twiddle tables persist thread-locally.
// Linear-product geometry choice INCLUDING the band/precision guards;
// nfull == 0 means out of band (caller falls back).
static inline pq16_size pq16_lin_choose(uint64_t an, uint64_t bn, uint32_t minimum_pow2=512){
    pq16_size z = { 0, 0, 0 };
    if(!an || !bn) return z;
    const uint64_t need = 2u * (an + bn);                 // complex points
    if(need > PQ16_MAX_N) return z;                       // precision cap
    return pq16_choose((uint32_t)need, PQ16_MAX_N, minimum_pow2);
}

// The ONE pointwise -> inverse -> emit tail shared by every pipeline user
// (pq16_mul_r, pq16_mulmid_r, the ring product, the interface apply --
// historically FOUR hand-expanded copies; A12b collapse). A is CONSUMED
// (the product lands in it); B is preserved. cyc = emit the full ring
// (cyclic digit length 2*nfull), else the linear value. Emits rl limbs
// DIRECTLY into rp. Returns 1, or 0 on the emit's carry-past-rl safety net.
static inline int pq16_conv_emit(uint64_t *rp, int64_t rl, double *A,
                                 const double *B, uint32_t n, uint32_t M,
                                 uint32_t nfull, int cyc, pq16_plan *pl){
    // v4 (2026-10-20): cyc == 3 is the ring (cyc == 1) with the narrow pair pack: the caller
    // proves every coefficient a sum of at most 2^16 digit products (the shorter operand at most
    // 2^16 digits; a wrapped coefficient has no more terms than that), which is all the narrow
    // pack needs (q_pack2<true>); the linear product proves it by nfull <= 2^16.
    const bool narrow = (!cyc && nfull<=(1u<<16)) || cyc==3;
    if(cyc==3) cyc=1;
    if(M == 1u){
        pq16_pointwise_ileaves(A, (double *)B, n, 1.0 / (double)n,
                               pq16_shape_of(n).leaf, pl);
        pq16_inv_r8_only(A, n, pl);
        if(narrow)
            return pq16_inv_final_emit<true>(rp,rl,A,n,pl,cyc);
        return pq16_inv_final_emit(rp, rl, A, n, pl, cyc);
    }
    const double sc_d = 1.0 / (double)nfull;
    const double *wrt = M == 3 ? PQ16_W3_RE : M == 5 ? PQ16_W5_RE : PQ16_W7_RE;
    const double *wit = M == 3 ? PQ16_W3_IM : M == 5 ? PQ16_W5_IM : PQ16_W7_IM;
    const uint32_t pwleaf = pq16_odd_leaf(n);
    // branch 0 self-pairs; branches (b, M-b) cross-pair with omega_M^b
    pq16_pointwise_ileaves(A, (double *)B, n, sc_d, pwleaf, pl);
    for(uint32_t b = 1; b <= M / 2u; ++b){
        const uint32_t b2 = M - b;
        pq16_pointwise_cross_ileaves(
            A + 2u * (size_t)n * b,           A + 2u * (size_t)n * b2,
            (double *)B + 2u * (size_t)n * b, (double *)B + 2u * (size_t)n * b2,
            n, sc_d, wrt[b], wit[b], pwleaf, pl);
    }
    for(uint32_t b = 0; b < M; ++b)
        pq16_odd_inv(A + 2u * (size_t)n * b, n, pl);
    if(narrow)
        return pq16_pfa_emit<true>(rp,rl,A,n,M,pl,cyc);
    return pq16_pfa_emit(rp, rl, A, n, M, pl, cyc);
}

/* G5-P4: conv_emit with wide inverse legs -- pointwise and the emits
 * stay serial (mirror-pair bands / carry-chain fronts are the recorded
 * P4 remainder); M == 1 fans the inverse r8 chunks, M > 1 runs the
 * per-branch inverse+ir22 as tasks. Bit-identical to pq16_conv_emit. */
struct pq16_pair_tasks {double *A,*B;uint32_t n,M,leaf;pq16_plan *plan;double scale;};
static void pq16_pair_task(void *arg,int pair,int,scratch *){
    const auto &c=*static_cast<pq16_pair_tasks *>(arg);
    if(!pair){pq16_pointwise_ileaves(c.A,c.B,c.n,c.scale,c.leaf,c.plan);return;}
    const unsigned b=unsigned(pair),other=c.M-b;
    const double *wr=c.M==3?PQ16_W3_RE:c.M==5?PQ16_W5_RE:PQ16_W7_RE;
    const double *wi=c.M==3?PQ16_W3_IM:c.M==5?PQ16_W5_IM:PQ16_W7_IM;
    pq16_pointwise_cross_ileaves(c.A+2ul*c.n*b,c.A+2ul*c.n*other,c.B+2ul*c.n*b,c.B+2ul*c.n*other,c.n,c.scale,wr[b],wi[b],c.leaf,c.plan);
}
static inline int pq16_conv_emit_w(uint64_t *rp, int64_t rl, double *A,
                                   const double *B, uint32_t n, uint32_t M,
                                   uint32_t nfull, int cyc, pq16_plan *pl,
                                   sbn_team *t, int nthr){
    if(!t || nthr <= 1)
        return pq16_conv_emit(rp, rl, A, B, n, M, nfull, cyc, pl);
    const bool narrow = (!cyc && nfull<=(1u<<16)) || cyc==3;   // as pq16_conv_emit
    if(cyc==3) cyc=1;
    if(M == 1u){
        pq16_pointwise_ileaves_w(A, (double *)B, n, 1.0 / (double)n,
                                 pq16_shape_of(n).leaf, pl, t, nthr);
        pq16_inv_r8_only_w(A, n, pl, t, nthr);
        if(narrow)
            return pq16_inv_final_emit<true>(rp,rl,A,n,pl,cyc);
        return pq16_inv_final_emit(rp, rl, A, n, pl, cyc);
    }
    const double sc_d = 1.0 / (double)nfull;
    const double *wrt = M == 3 ? PQ16_W3_RE : M == 5 ? PQ16_W5_RE : PQ16_W7_RE;
    const double *wit = M == 3 ? PQ16_W3_IM : M == 5 ? PQ16_W5_IM : PQ16_W7_IM;
    const uint32_t pwleaf = pq16_shape_of(n).leaf;
    if constexpr(PQ16_PFA_PARALLEL){
        pq16_pair_tasks jobs{A,(double *)B,n,M,pwleaf,pl,sc_d};sbn_run_tasks(t,nthr,int((M+1)/2),pq16_pair_task,&jobs);
    }else{
        pq16_pointwise_ileaves(A, (double *)B, n, sc_d, pwleaf, pl);
        for(uint32_t b = 1; b <= M / 2u; ++b){
            const uint32_t b2 = M - b;
            pq16_pointwise_cross_ileaves(A+2ul*n*b,A+2ul*n*b2,(double *)B+2ul*n*b,(double *)B+2ul*n*b2,n,sc_d,wrt[b],wit[b],pwleaf,pl);
        }
    }
    {
        const unsigned ct = pq16_pfa_tier(n,M,nthr);
        if(ct == 3){
            pq16_branch_fctx c = { A, pl->tw22[__builtin_ctz(n)], n, pl, 1 };
            sbn_run_tasks(t, nthr, (int)M,
                          pq16_branch_taskfn, &c);
        }else{
            /* chunk grid first (inverse = post-order), then per-branch
             * trailing sweeps + mem_ir22 */
            pq16_shape sh = pq16_shape_of(n);
            const uint32_t chunk = PQ16_TIERS[ct];
            uint32_t s1 = 0;
            while(s1 < sh.cnt && sh.len[s1] > chunk) s1++;
            pq16_pfa_fctx c = { A, &sh, pl, pl->tw22[__builtin_ctz(n)],
                                n, s1, chunk, ct, 1, (int)(n / chunk) };
            const int nt = (int)M * c.nchunk;
            sbn_run_tasks(t, nthr, nt,
                          pq16_pfa_chunk_taskfn, &c);
            sbn_run_tasks(t, nthr, (int)M,
                          pq16_pfa_r22_taskfn, &c);
        }
    }
    if(narrow)
        return pq16_pfa_emit<true>(rp,rl,A,n,M,pl,cyc);
    return pq16_pfa_emit(rp, rl, A, n, M, pl, cyc);
}

/* G5-P4 core: t/nthr fan the input + forward + inverse legs out; the
 * pointwise and emits stay serial. */
static inline int pq16_mul_core(uint64_t *rp,
                                const uint64_t *ap, ptrdiff_t an,
                                const uint64_t *bp, ptrdiff_t bn,
                                scratch *sc, sbn_team *t, int nthr, pq16_plan *pl, pq16_size fs){
    if(an <= 0 || bn <= 0) return 0;
    if(!fs.nfull) return 0;
    SBN4_REQUIRE(2u*(uint64_t(an)+uint64_t(bn))<=fs.nfull, "pq16 planned length");
    const uint32_t n = fs.branch, M = fs.M, nfull = fs.nfull;

    SBN4_REQUIRE(pl->ready_mask==(1u<<__builtin_ctz(n)) && pl->pq_n>=n, "pq16 prepared basis");

    SCRATCH(sc);
    const bool square=ap==bp && an==bn;
    double *da, *db;
    pq16_spectra(SALLOC(sc, uint8_t, (square?16:32) * (size_t)nfull + PQ16_SPECTRA_SLACK), nfull, square, &da, &db);
    const int64_t rl = (int64_t)(an + bn);
    // B first so A's spectrum is the cache-hot one when the pointwise
    // consumes and overwrites it; inverse leaves are fused into the
    // pointwise pass. Pointwise -> inverse -> emit = pq16_conv_emit (the
    // shared pipeline tail).
    if(M == 1){
        if(!square){pq16_input_stage_w(db, bp, bn, n, pl, t, nthr);
            pq16_fwd_core_w(db, n, pl, t, nthr);}
        pq16_input_stage_w(da, ap, an, n, pl, t, nthr);
        pq16_fwd_core_w(da, n, pl, t, nthr);
    }else{
        if(!square)pq16_pfa_fwd_w(db, bp, bn, n, M, pl, t, nthr);
        pq16_pfa_fwd_w(da, ap, an, n, M, pl, t, nthr);
    }
    return pq16_conv_emit_w(rp, rl, da, db, n, M, nfull, 0, pl, t, nthr);
}


}
