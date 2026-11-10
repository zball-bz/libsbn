// SPDX-License-Identifier: LGPL-3.0-or-later
// fp sqrt above 512 limbs to fp_sqrt_root_max (km_root) and of a short x (short_root): their runs, which the sqrt
// entries in plan/fp_km.cpp take by the route; the buffers' sizes and quotes in plan/fp_parts.hpp.
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

namespace fp_parts {

// km_root (docs/proofs/fp-large.md §7), 512 < k <= fp_sqrt_root_max: s0 = the block root at h0 = 512 limbs (grid
// e_s - h0), y = 1/s0 at hy = k + 5 - h0 limbs (grid e_r - hy), the residual's window [p0, p0 + L) of s0^2 (p0 = 2 h0 - k -
// 4, L = hy + 1) by the middle product of [0^(k+3-h0), S0, 0, 0] (k + 5 limbs) by S0, minus x's limbs there; t = y r / 2
// = floor(Y |R| / B^(hy + 2)) / 2 at grid L2 - 1; s = S0 B^w +- t (w = k + 1 - h0), z its top k limbs. Buffers: S0 (h0),
// Y (hy), A (k + 5), W (L), PR (2 hy + 1: Y |R|), Q (k + 1).
status sqrt_ext_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const int64_t nxf = fp::len(x.ns), e_s = (x.e + 1) >> 1, e_r = (2 - x.e) >> 1, c0 = x.e + 2 * e_r;
    const int64_t h0 = fp_sqrt_root_seed, hy = k + 5 - h0, L = hy + 1, w = k + 1 - h0, sa = k + 3 - h0;
    const sqrt_ext_bufs sz = sqrt_ext_sizes(k);
    if (e.stack.room(1) < sqrt_ext_own_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *S0 = opt_take(e.stack, sz.s0), *Y = opt_take(e.stack, sz.y), *A = opt_take(e.stack, sz.a);
    limb *W = opt_take(e.stack, sz.w), *PR = opt_take(e.stack, sz.pr), *Q = opt_take(e.stack, sz.q);
    const fxr s = sbn4_fp_sqrt(S0, &x, 64 * (e_s - h0) + 2);   // s0: h0 limbs at e_s, top limb nonzero
    SBN4_INVARIANT(s.e == e_s && fp::len(s.ns) == h0, "fp sqrt: the root seed's limbs");
    const fx s0{S0, s.e, s.ns};
    place_seed(Y, hy, sbn4_fp_inv(Y, &s0, 64 * (e_r - hy) + 2), e_r);   // 1/s0 <= B^(1 - e_s) = B^e_r
    // the window of s0^2 at [p0, p0 + L) (p0 = 2 h0 - k - 4): the middle product of S0 B^sa by S0
    exec_zero(e, A, size_t(sa));
    exec_copy(e, A + sa, S0, size_t(h0));
    A[sa + h0] = A[sa + h0 + 1] = 0;
    status st = mulmid_fresh(e, W, A, size_t(k + 5), S0, size_t(h0), tu, A, size_t(k + 7));   // A: its spare
    if (!st.ok()) return st;
    // r = x - s0^2 there: x's limbs from nx - k - 2 - c0 (x at s0^2's grid is x B^(2 h0 + c0 - 2 - nx)), signed
    (void)sub_from_on(e, W, x.d, nxf, nxf - k - 2 - c0, L);
    const bool pos = !(W[L - 1] >> 63);
    if (!pos) negate_on(e, W, L);
    // t = floor(Y |R| / B^(hy + 2)) / 2, w + 2 limbs
    st = mul_call(e, PR, W, size_t(L), Y, size_t(hy), tu);
    if (!st.ok()) return st;
    limb *T = PR + (hy + 2);   // 2 hy + 1 - (hy + 2) = hy - 1 = w + 3 limbs, the top one zero
    SBN4_CHECKED_INVARIANT(!T[w + 2], "fp sqrt: the extension's correction within w + 2 limbs");
    halve(T, w + 3);
    exec_copy(e, Q + w, S0, size_t(h0));
    newton_update(e, Q, h0, w, T, pos);
    exec_copy(e, z, Q + 1, size_t(k));
    int64_t zn = k, ze = e_s;
    while (zn && !z[zn - 1]) --zn, --ze;
    out = zn ? fxr{ze, uint64_t(zn)} : fxr{0, 0};
    return ok_status();
}

// ---- sqrt of a short x (fp_method::short_root; docs/proofs/fp-large.md §8) ----

// y = 1 / sqrt(x) at k + 2 limbs (grid L2y = floor((2 - ex) / 2) - k - 2) by rsqrt's route, then z = floor(x y / B^drop)
// at grid L2 = ceil(ex / 2) - k: drop = nx + 1 (+ 1 for an odd ex) limbs of the exact product, at most k limbs left.
status sqrt_short_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    const int64_t nx = fp::len(x.ns), ky = k + 2, L2 = ((x.e + 1) >> 1) - k, L2y = ((2 - x.e) >> 1) - ky;
    if (e.stack.room(1) < sqrt_short_own_bytes(k, nx)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *Y = e.stack.take<limb>(size_t(ky)), *P = e.stack.take<limb>(size_t(ky + nx));
    fxr y;
    const status st = fp_rsqrt_fresh(e, y, Y, x, 64 * L2y + 2, tu);
    if (!st.ok()) return st;
    const int64_t ny = fp::len(y.ns), drop = L2 - (x.e - nx + y.e - ny);
    P[ny] = core::mul_1(P, Y, size_t(ny), x.d[0]);
    if (nx == 2) P[ny + 1] = sbn4_addmul_1(P + 1, Y, long(ny), x.d[1]);
    int64_t zn = nx + ny - drop;
    while (zn > 0 && !P[drop + zn - 1]) --zn;
    SBN4_CHECKED_INVARIANT(drop >= 0 && zn <= k, "fp sqrt short: x y within k limbs at grid L2");
    exec_copy(e, z, P + drop, size_t(zn));
    out = {L2 + zn, uint64_t(zn)};
    return ok_status();
}

}  // namespace fp_parts

}  // namespace sbn4::plan
