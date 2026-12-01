// SPDX-License-Identifier: LGPL-3.0-or-later
// 8-lane AVX-512 IFMA General EECM/ECM engine (1038-bit limit, D in 2..20 via core::mont::ring8_wide<D, true>):
//   - Stage 1: Standard Edwards (a = +1: x^2 + y^2 = 1 + d*x^2*y^2) BBLP Theorem 5.3 curves in HWCD extended
//     coordinates with chunked signed w-NAF (mixed affine additions, ~7.0 M/bit, zero branch divergence across lanes)
//     and vertical 8-lane batch inversion (1 invmod per 8 * nodd table points!).
//   - Birational map: u = (Z + Y) / (Z - Y), a24 = (1 - d)^-1 in one vertical 8-lane batch_inv.
//   - Stage 2A: 8-lane SIMD affine Montgomery BSGS with on-the-fly prime filtering and twin-pair deduplication,
//     odd-only baby steps (+[2]Q), affine giant stride (+[D]Q), and exact per-lane zero-collision backtracking.
// Zero heap allocation, zero TLS; strictly ISA-isolated inside src/factor/avx512/.
#include "factor/ecm_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/mont/ring8_wide.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/mod.hpp"
#include <cstring>
#include <immintrin.h>

namespace sbn4::factor::detail {

namespace {

template <unsigned D>
using Ring8 = core::mont::ring8_wide<D, true>;

template <unsigned D>
using Val8 = typename Ring8<D>::value;

// Pack 8 standard [0, N) residues (8 * nm limbs) into one 8-lane Montgomery value in [0, 2N).
template <unsigned D>
Val8<D> pack_to_mont(const Ring8<D> &R, const core::limb *src_8xnm, size_t nm) noexcept {
    alignas(64) uint64_t buf[8 * D];
    uint64_t dig[D];
    for (unsigned l = 0; l < 8; ++l) {
        core::mont::limbs_to_digits52(dig, D, src_8xnm + size_t(l) * nm, nm);
        for (unsigned j = 0; j < D; ++j) buf[8 * j + l] = dig[j];
    }
    return R.to(Ring8<D>::load(buf));
}

// Unpack one 8-lane Montgomery value into 8 canonical standard [0, N) residues (8 * nm limbs).
template <unsigned D>
void unpack_from_mont(const Ring8<D> &R, const Val8<D> &v, core::limb *dst_8xnm, size_t nm) noexcept {
    alignas(64) uint64_t buf[8 * D];
    const Val8<D> c = R.canonical(R.from(v));
    Ring8<D>::store(c, buf);
    uint64_t dig[D];
    for (unsigned l = 0; l < 8; ++l) {
        for (unsigned j = 0; j < D; ++j) dig[j] = buf[8 * j + l];
        core::mont::digits52_to_limbs(dst_8xnm + size_t(l) * nm, nm, dig, D);
    }
}

// Extract one single lane `l` as a canonical standard [0, N) residue into dst_nm[0..nm).
template <unsigned D>
void extract_lane_std(const Ring8<D> &R, const Val8<D> &v, unsigned l, core::limb *dst_nm, size_t nm) noexcept {
    alignas(64) uint64_t buf[8 * D];
    const Val8<D> c = R.canonical(R.from(v));
    Ring8<D>::store(c, buf);
    uint64_t dig[D];
    for (unsigned j = 0; j < D; ++j) dig[j] = buf[8 * j + l];
    core::mont::digits52_to_limbs(dst_nm, nm, dig, D);
}

// Check 8-lane value `v` across all active lanes via a single plan::batch_inv_one call (1 invmod for all 8 curves!).
// If any active lane shares a non-trivial factor with N, sets found = true and writes factor_out[0..factor_limbs).
// Any active lane that is 0 mod N is cleared from `active_mask` if `deactivate_zero` is true.
template <unsigned D>
status check_8lane_gcd(const Ring8<D> &R, const exec &e, const core::limb *n, size_t nm, const Val8<D> &v,
                       uint8_t &active_mask, bool deactivate_zero, core::limb *factor_out, size_t &factor_limbs,
                       bool &found, const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (active_mask == 0) return ok_status();

    frame_scope sc(e.stack);
    auto *std_v = e.stack.take<core::limb>(8 * nm);
    auto *inv_v = e.stack.take<core::limb>(8 * nm);
    const Val8<D> masked = Ring8<D>::select(active_mask, v, R.one);
    unpack_from_mont<D>(R, masked, std_v, nm);

    for (unsigned tries = 0; tries < 8 && active_mask != 0; ++tries) {
        bool all_inv = false;
        size_t bad = 0;
        size_t fn = 0;
        status st = plan::batch_inv_one(e, inv_v, std_v, 8, n, nm, all_inv, bad, factor_out, &fn, tu);
        if (!st.ok()) return st;
        if (all_inv) return ok_status();

        // Check if gcd returned by batch_inv_one is non-trivial (1 < g < n).
        size_t sn = nm;
        while (sn && n[sn - 1] == 0) --sn;
        while (fn && factor_out[fn - 1] == 0) --fn;
        if (fn > 0 && !(fn == 1 && factor_out[0] == 1) &&
            !(fn == sn && std::memcmp(factor_out, n, sn * sizeof(core::limb)) == 0)) {
            factor_limbs = fn;
            found = true;
            return ok_status();
        }
        // gcd == n on lane `bad`: replace lane `bad` with 1 in std_v and check remaining lanes!
        if (deactivate_zero) active_mask = uint8_t(active_mask & ~(1u << bad));
        std::memset(std_v + bad * nm, 0, nm * sizeof(core::limb));
        std_v[bad * nm] = 1;
    }
    return ok_status();
}

// Vertical 8-lane batch inversion: inverts `cnt` 8-lane values Z[0..cnt) into invZ[0..cnt) using ONLY ONE invmod!
// (invZ may alias Z.) Inactive lanes (~active_mask) are treated as 1 so they never poison active lanes.
// If any active lane's Z[k] shares a non-trivial factor with N -> sets found = true immediately!
// If an active lane hits 0 mod N on some Z[k] (all prime factors simultaneously), scans Z[0..cnt) on that lane to
// isolate any factor; if truly degenerate 0 mod N, clears that lane from active_mask and continues the other lanes.
template <unsigned D>
status batch_inv_8lane(const Ring8<D> &R, const exec &e, const core::limb *n, size_t nm, Val8<D> *invZ,
                       const Val8<D> *Z, size_t cnt, uint8_t &active_mask, core::limb *factor_out,
                       size_t &factor_limbs, bool &found, const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (cnt == 0 || active_mask == 0) return ok_status();

    frame_scope sc(e.stack);
    auto *pref = e.stack.take<Val8<D>>(cnt);
    auto *tot_std = e.stack.take<core::limb>(8 * nm);
    auto *inv_std = e.stack.take<core::limb>(8 * nm);
    auto *elem_std = e.stack.take<core::limb>(nm);

    size_t sn = nm;
    while (sn && n[sn - 1] == 0) --sn;

    for (unsigned pass = 0; pass < 8 && active_mask != 0; ++pass) {
        pref[0] = Ring8<D>::select(active_mask, Z[0], R.one);
        for (size_t k = 1; k < cnt; ++k) {
            const Val8<D> zk = Ring8<D>::select(active_mask, Z[k], R.one);
            pref[k] = R.mul(pref[k - 1], zk);
        }
        unpack_from_mont<D>(R, pref[cnt - 1], tot_std, nm);

        bool all_inv = false;
        size_t bad = 0;
        size_t fn = 0;
        status st = plan::batch_inv_one(e, inv_std, tot_std, 8, n, nm, all_inv, bad, factor_out, &fn, tu);
        if (!st.ok()) return st;

        if (all_inv) {
            Val8<D> cur_inv = pack_to_mont<D>(R, inv_std, nm);
            for (size_t k = cnt; k-- > 1;) {
                const Val8<D> zk = Ring8<D>::select(active_mask, Z[k], R.one);
                invZ[k] = R.mul(cur_inv, pref[k - 1]);
                cur_inv = R.mul(cur_inv, zk);
            }
            invZ[0] = cur_inv;
            return ok_status();
        }

        // Non-invertible lane `bad`: check if gcd is already a non-trivial factor!
        while (fn && factor_out[fn - 1] == 0) --fn;
        if (fn > 0 && !(fn == 1 && factor_out[0] == 1) &&
            !(fn == sn && std::memcmp(factor_out, n, sn * sizeof(core::limb)) == 0)) {
            factor_limbs = fn;
            found = true;
            return ok_status();
        }

        // gcd == N on lane `bad`: two distinct prime factors may have collided inside Z[0..cnt), OR one Z[k] == 0 mod N.
        // Scan Z[0..cnt) on lane `bad` to isolate any non-trivial factor!
        for (size_t k = 0; k < cnt; ++k) {
            extract_lane_std<D>(R, Z[k], unsigned(bad), elem_std, nm);
            bool all_n = false;
            st = check_gcd_factor(e, elem_std, nm, n, nm, factor_out, factor_limbs, found, all_n, tu);
            if (!st.ok() || found) return st;
        }

        // Truly degenerate 0 mod N on lane `bad`: deactivate lane `bad` and retry remaining active lanes.
        active_mask = uint8_t(active_mask & ~(1u << bad));
    }
    return ok_status();
}

// ============================================================================
// Standard Edwards (a = +1: x^2 + y^2 = 1 + d*x^2*y^2) HWCD 8-lane kernels
// ============================================================================

template <unsigned D>
struct ed_point3 {
    Val8<D> X, Y, Z;
};

template <unsigned D>
struct ed_point4 {
    Val8<D> X, Y, Z, T;
};

template <unsigned D>
struct ed_affine_entry {
    Val8<D> x, y, s, dt;   // s = x + y, dt = d * x * y
};

// Pure doubling (X:Y:Z) -> (X:Y:Z) without T: 3M + 4S, independent of d!
template <unsigned D>
[[gnu::noinline]] void ed_dbl_3to3(const Ring8<D> &R, ed_point3<D> &P) noexcept {
    const Val8<D> A = R.sqr(P.X);
    const Val8<D> B = R.sqr(P.Y);
    const Val8<D> ZZ = R.sqr(P.Z);
    const Val8<D> C = R.add(ZZ, ZZ);
    const Val8<D> G = R.add(A, B);
    const Val8<D> H = R.sub(A, B);
    const Val8<D> F = R.sub(G, C);
    const Val8<D> XY = R.add(P.X, P.Y);
    const Val8<D> E = R.sub(R.sqr(XY), G);
    P.X = R.mul(E, F);
    P.Y = R.mul(G, H);
    P.Z = R.mul(F, G);
}

// Doubling (X:Y:Z) -> (X:Y:Z:T) producing T before an addition: 4M + 4S.
template <unsigned D>
[[gnu::noinline]] void ed_dbl_3to4(const Ring8<D> &R, ed_point4<D> &out, const ed_point3<D> &P) noexcept {
    const Val8<D> A = R.sqr(P.X);
    const Val8<D> B = R.sqr(P.Y);
    const Val8<D> ZZ = R.sqr(P.Z);
    const Val8<D> C = R.add(ZZ, ZZ);
    const Val8<D> G = R.add(A, B);
    const Val8<D> H = R.sub(A, B);
    const Val8<D> F = R.sub(G, C);
    const Val8<D> XY = R.add(P.X, P.Y);
    const Val8<D> E = R.sub(R.sqr(XY), G);
    out.X = R.mul(E, F);
    out.Y = R.mul(G, H);
    out.Z = R.mul(F, G);
    out.T = R.mul(E, H);
}

// Signed mixed addition (X1:Y1:Z1:T1) +/- (x2, y2, s2=x2+y2, dt2=d*x2*y2) -> (X3:Y3:Z3): 7M, 0S!
template <unsigned D>
[[gnu::noinline]] void ed_madd_signed_4to3(const Ring8<D> &R, ed_point3<D> &out, const ed_point4<D> &P1,
                                           const ed_affine_entry<D> &Q, bool neg) noexcept {
    const Val8<D> A = R.mul(P1.X, Q.x);
    const Val8<D> B = R.mul(P1.Y, Q.y);
    const Val8<D> C = R.mul(P1.T, Q.dt);
    Val8<D> E, F, G, H;
    if (!neg) {
        const Val8<D> XY = R.add(P1.X, P1.Y);
        E = R.sub(R.sub(R.mul(XY, Q.s), A), B);
        F = R.sub(P1.Z, C);
        G = R.add(P1.Z, C);
        H = R.sub(B, A);
    } else {
        const Val8<D> XY = R.sub(P1.X, P1.Y);
        E = R.add(R.sub(R.mul(XY, Q.s), A), B);
        F = R.add(P1.Z, C);
        G = R.sub(P1.Z, C);
        H = R.add(B, A);
    }
    out.X = R.mul(E, F);
    out.Y = R.mul(G, H);
    out.Z = R.mul(F, G);
}

// Extended projective addition P1 + P2 -> P3 with precomputed dT2 = d*T2 and XY2 = X2+Y2: 8M (table build only).
template <unsigned D>
[[gnu::noinline]] void ed_add_4to4_pre(const Ring8<D> &R, ed_point4<D> &out, const ed_point4<D> &P1,
                                       const ed_point4<D> &P2, const Val8<D> &dT2, const Val8<D> &XY2) noexcept {
    const Val8<D> A = R.mul(P1.X, P2.X);
    const Val8<D> B = R.mul(P1.Y, P2.Y);
    const Val8<D> C = R.mul(P1.T, dT2);
    const Val8<D> D_ = R.mul(P1.Z, P2.Z);
    const Val8<D> E = R.sub(R.sub(R.mul(R.add(P1.X, P1.Y), XY2), A), B);
    const Val8<D> F = R.sub(D_, C);
    const Val8<D> G = R.add(D_, C);
    const Val8<D> H = R.sub(B, A);
    out.X = R.mul(E, F);
    out.Y = R.mul(G, H);
    out.Z = R.mul(F, G);
    out.T = R.mul(E, H);
}

// ============================================================================
// Montgomery x-only 8-lane kernels (for Tier 2A SIMD BSGS)
// ============================================================================

template <unsigned D>
[[gnu::noinline]] void mont8_xdbl(const Ring8<D> &R, Val8<D> &X2, Val8<D> &Z2, const Val8<D> &X1, const Val8<D> &Z1,
                                  const Val8<D> &a24) noexcept {
    const Val8<D> s = R.add(X1, Z1);
    const Val8<D> d = R.sub(X1, Z1);
    const Val8<D> u = R.sqr(s);
    const Val8<D> v = R.sqr(d);
    const Val8<D> w = R.sub(u, v);
    X2 = R.mul(u, v);
    Z2 = R.mul(w, R.add(v, R.mul(a24, w)));
}

// Montgomery xadd with normalized affine difference (Xd : 1): 3M + 2S (ladder: R0 + R1 given R1 - R0 = B).
template <unsigned D>
[[gnu::noinline]] void mont8_xadd_z1(const Ring8<D> &R, Val8<D> &X3, Val8<D> &Z3, const Val8<D> &X1, const Val8<D> &Z1,
                                     const Val8<D> &X2, const Val8<D> &Z2, const Val8<D> &Xd) noexcept {
    const Val8<D> u = R.mul(R.sub(X1, Z1), R.add(X2, Z2));
    const Val8<D> v = R.mul(R.add(X1, Z1), R.sub(X2, Z2));
    const Val8<D> s = R.add(u, v);
    const Val8<D> t = R.sub(u, v);
    X3 = R.sqr(s);
    Z3 = R.mul(Xd, R.sqr(t));
}

// Montgomery differential progression step: P3 = P1 + P2 where P2 = (xB : 1) has Ap = xB + 1, Am = xB - 1
// and P1 - P2 = (Xd : Zd) is projective: 4M + 2S.
template <unsigned D>
[[gnu::noinline]] void mont8_xadd_step(const Ring8<D> &R, Val8<D> &X3, Val8<D> &Z3, const Val8<D> &X1,
                                       const Val8<D> &Z1, const Val8<D> &Ap, const Val8<D> &Am, const Val8<D> &Xd,
                                       const Val8<D> &Zd) noexcept {
    const Val8<D> u = R.mul(R.sub(X1, Z1), Ap);
    const Val8<D> v = R.mul(R.add(X1, Z1), Am);
    const Val8<D> s = R.add(u, v);
    const Val8<D> t = R.sub(u, v);
    X3 = R.mul(Zd, R.sqr(s));
    Z3 = R.mul(Xd, R.sqr(t));
}

// Montgomery ladder from affine base (xB : 1) computing ([k]B, [k+1]B) for k >= 1.
template <unsigned D>
void mont8_ladder_pair(const Ring8<D> &R, Val8<D> &X0, Val8<D> &Z0, Val8<D> &X1, Val8<D> &Z1, const Val8<D> &xB,
                       const Val8<D> &a24, uint64_t k) noexcept {
    SBN4_INVARIANT(k >= 1, "mont8_ladder_pair: k >= 1");
    X0 = xB;
    Z0 = R.one;
    mont8_xdbl<D>(R, X1, Z1, X0, Z0, a24);
    const unsigned top = 63u - unsigned(__builtin_clzll(k));
    for (unsigned bit = top; bit-- > 0;) {
        Val8<D> tX, tZ;
        if ((k >> bit) & 1u) {
            mont8_xadd_z1<D>(R, tX, tZ, X0, Z0, X1, Z1, xB);
            X0 = tX;
            Z0 = tZ;
            mont8_xdbl<D>(R, tX, tZ, X1, Z1, a24);
            X1 = tX;
            Z1 = tZ;
        } else {
            mont8_xadd_z1<D>(R, tX, tZ, X0, Z0, X1, Z1, xB);
            X1 = tX;
            Z1 = tZ;
            mont8_xdbl<D>(R, tX, tZ, X0, Z0, a24);
            X0 = tX;
            Z0 = tZ;
        }
    }
}

// ============================================================================
// Tier 2A: 8-lane SIMD affine Montgomery BSGS with prime filtering & backtrack
// ============================================================================
template <unsigned D>
status mont8_stage2_bsgs(const Ring8<D> &R, const exec &e, ecm_batch8_io &io, const Val8<D> &xQ, const Val8<D> &a24,
                         uint8_t &active_mask, const plan::tuning &tu) noexcept {
    if (active_mask == 0 || io.d_F == 0 || io.j_hi < io.j_lo) return ok_status();
    const size_t d_F = io.d_F;
    const uint64_t D_w = io.D_wheel;
    const uint64_t half_d = D_w / 2;
    const size_t nm = io.nm;

    frame_scope sc(e.stack);

    // 1. Precompute [2]Q and giant stride [D_w]Q, normalizing both in ONE vertical 8-lane batch_inv!
    Val8<D> x2Q, xD;
    {
        Val8<D> z2d[2], z2d_inv[2];
        Val8<D> x2p, dX, d1X, d1Z;
        mont8_xdbl<D>(R, x2p, z2d[0], xQ, R.one, a24);
        mont8_ladder_pair<D>(R, dX, z2d[1], d1X, d1Z, xQ, a24, D_w);
        status st = batch_inv_8lane<D>(R, e, io.n, nm, z2d_inv, z2d, 2, active_mask, io.factor_out, io.factor_limbs,
                                       io.found, tu);
        if (!st.ok() || io.found || active_mask == 0) {
            if (io.found) io.stage = 2;
            return st;
        }
        x2Q = R.mul(x2p, z2d_inv[0]);
        xD = R.mul(dX, z2d_inv[1]);
    }
    const Val8<D> Ap2 = R.add(x2Q, R.one);
    const Val8<D> Am2 = R.sub(x2Q, R.one);
    const Val8<D> ApD = R.add(xD, R.one);
    const Val8<D> AmD = R.sub(xD, R.one);

    // 2. Baby steps [i]Q for odd i in babies[0..d_F) stepping by +[2]Q (half the steps!), then ONE batch_inv!
    auto *Xb = e.stack.take<Val8<D>>(d_F);
    auto *Zb = e.stack.take<Val8<D>>(d_F);
    auto *xb = e.stack.take<Val8<D>>(d_F);

    size_t b_idx = 0;
    if (b_idx < d_F && io.babies[b_idx] == 1) {
        Xb[0] = xQ;
        Zb[0] = R.one;
        ++b_idx;
    }
    if (b_idx < d_F && half_d > 3) {
        Val8<D> pX = xQ, pZ = R.one, cX, cZ, nX, nZ;
        mont8_xadd_z1<D>(R, cX, cZ, x2Q, R.one, xQ, R.one, xQ);   // [3]Q
        if (io.babies[b_idx] == 3) {
            Xb[b_idx] = cX;
            Zb[b_idx] = cZ;
            ++b_idx;
        }
        for (uint64_t m = 5; m < half_d && b_idx < d_F; m += 2) {
            mont8_xadd_step<D>(R, nX, nZ, cX, cZ, Ap2, Am2, pX, pZ);
            pX = cX;
            pZ = cZ;
            cX = nX;
            cZ = nZ;
            if (m == io.babies[b_idx]) {
                Xb[b_idx] = cX;
                Zb[b_idx] = cZ;
                ++b_idx;
            }
        }
    }
    {
        auto *Zb_inv = e.stack.take<Val8<D>>(d_F);
        status st = batch_inv_8lane<D>(R, e, io.n, nm, Zb_inv, Zb, d_F, active_mask, io.factor_out, io.factor_limbs,
                                       io.found, tu);
        if (!st.ok() || io.found || active_mask == 0) {
            if (io.found) io.stage = 2;
            return st;
        }
        for (size_t i = 0; i < d_F; ++i) xb[i] = R.mul(Xb[i], Zb_inv[i]);
    }

    // Build O(1) lookup table r -> baby_idx (0xFFFF if not coprime to D_w).
    auto *baby_lut = e.stack.take<uint16_t>(size_t(half_d));
    for (size_t r = 0; r < size_t(half_d); ++r) baby_lut[r] = 0xFFFFu;
    for (size_t i = 0; i < d_F; ++i) baby_lut[io.babies[i]] = uint16_t(i);

    // 3. Initialize giant walker at j = io.j_lo (j_lo >= 1 guaranteed).
    Val8<D> gpX = R.zero(), gpZ = R.zero(), gcX, gcZ;
    bool at_j1 = (io.j_lo == 1);
    if (at_j1) {
        gcX = xD;
        gcZ = R.one;
    } else {
        mont8_ladder_pair<D>(R, gpX, gpZ, gcX, gcZ, xD, a24, io.j_lo - 1);
    }

    // 4. Process giant steps in blocks of G_BLK = 64:
    //    - 1 vertical 8-lane batch_inv per 64 giant steps (= 1 invmod per 512 affine points!)
    //    - On-the-fly prime sieve over the block's integer span -> deduplicated hit bitset per giant step
    //    - Exact per-lane zero-collision backtracking after each giant step!
    constexpr size_t G_BLK = 64;
    const size_t mask_words = (d_F + 63) / 64;
    auto *Xg = e.stack.take<Val8<D>>(G_BLK);
    auto *Zg = e.stack.take<Val8<D>>(G_BLK);
    auto *Zg_inv = e.stack.take<Val8<D>>(G_BLK);
    auto *xg = e.stack.take<Val8<D>>(G_BLK);
    auto *hits = e.stack.take<uint64_t>(G_BLK * mask_words);
    auto *lane_tmp = e.stack.take<core::limb>(nm);

    Val8<D> acc = R.one;

    for (uint64_t j_cur = io.j_lo; j_cur <= io.j_hi && active_mask != 0;) {
        if (io.stop_flag && io.stop_flag->load(std::memory_order_relaxed)) return ok_status();

        const size_t blk = size_t(sbn4::algo::min(uint64_t(G_BLK), io.j_hi - j_cur + 1));

        // Step `blk` giant steps in AVX-512.
        for (size_t g = 0; g < blk; ++g) {
            Xg[g] = gcX;
            Zg[g] = gcZ;
            if (j_cur + g < io.j_hi) {
                if (at_j1) {
                    gpX = gcX;
                    gpZ = gcZ;
                    mont8_xdbl<D>(R, gcX, gcZ, gpX, gpZ, a24);
                    at_j1 = false;
                } else {
                    Val8<D> nX, nZ;
                    mont8_xadd_step<D>(R, nX, nZ, gcX, gcZ, ApD, AmD, gpX, gpZ);
                    gpX = gcX;
                    gpZ = gcZ;
                    gcX = nX;
                    gcZ = nZ;
                }
            }
        }

        // Batch-invert all `blk` giant Z-coordinates across all 8 curves in ONE invmod!
        status st = batch_inv_8lane<D>(R, e, io.n, nm, Zg_inv, Zg, blk, active_mask, io.factor_out, io.factor_limbs,
                                       io.found, tu);
        if (!st.ok() || io.found || active_mask == 0) {
            if (io.found) io.stage = 2;
            return st;
        }
        for (size_t g = 0; g < blk; ++g) xg[g] = R.mul(Xg[g], Zg_inv[g]);

        // Sieve primes in [lo_p, hi_p] and mark deduplicated (g, b) hits!
        std::memset(hits, 0, blk * mask_words * sizeof(uint64_t));
        const uint64_t lo_raw = (j_cur * D_w >= half_d) ? (j_cur * D_w - half_d + 1) : 1;
        const uint64_t lo_p = sbn4::algo::max(io.B1 + 1, lo_raw);
        const uint64_t hi_p = sbn4::algo::min(io.B2, (j_cur + blk - 1) * D_w + half_d - 1);
        if (lo_p <= hi_p) {
            frame_scope psc(e.stack);
            nt::prime_sieve_plan sp{};
            nt::prime_limits lim{};
            lim.threads = 1;
            st = nt::prime_sieve_query(lo_p, hi_p + 1, lim, sp);
            if (!st.ok()) return st;
            const uint64_t span_len = hi_p - lo_p + 1;
            const size_t cap = size_t(sbn4::algo::min(span_len, uint64_t(span_len / 2 + 256)));
            auto *primes = e.stack.take<uint64_t>(cap);
            const exec ser{e.stack, {}};
            const uint64_t np = nt::prime_sieve_generate(sp, ser, primes, cap);
            const uint64_t cnt_p = sbn4::algo::min(np, uint64_t(cap));
            for (uint64_t idx = 0; idx < cnt_p; ++idx) {
                const uint64_t p = primes[idx];
                const uint64_t q = (p + half_d) / D_w;
                if (q < j_cur || q >= j_cur + blk) continue;
                const uint64_t center = q * D_w;
                const uint64_t r = (p >= center) ? (p - center) : (center - p);
                if (r == 0 || r >= half_d) continue;
                const uint16_t b = baby_lut[r];
                if (b == 0xFFFFu) continue;
                const size_t g = size_t(q - j_cur);
                hits[g * mask_words + (b >> 6)] |= uint64_t(1) << (b & 63u);
            }
        }

        // Accumulate (xg[g] - xb[b]) for every hit pair (g, b), with exact per-lane zero-collision backtracking!
        for (size_t g = 0; g < blk && active_mask != 0; ++g) {
            const uint64_t *row = hits + g * mask_words;
            uint64_t any_hit = 0;
            for (size_t w = 0; w < mask_words; ++w) any_hit |= row[w];
            if (!any_hit) continue;

            const Val8<D> acc_before = acc;
            for (size_t w = 0; w < mask_words; ++w) {
                uint64_t m = row[w];
                while (m) {
                    const unsigned bit = unsigned(__builtin_ctzll(m));
                    m &= m - 1;
                    const size_t b = (w << 6) + bit;
                    acc = R.mul(acc, R.sub(xg[g], xb[b]));
                }
            }

            // Check if any active lane dropped to 0 mod N during this giant step!
            const uint8_t zmask = uint8_t(R.is_zero(acc) & active_mask);
            if (zmask) {
                Val8<D> fixed_acc = acc;
                for (unsigned l = 0; l < 8; ++l) {
                    if (!((zmask >> l) & 1u)) continue;
                    // Replay hits for giant step `g` from `acc_before` to isolate the exact collision on lane `l`!
                    Val8<D> cur = acc_before;
                    for (size_t w = 0; w < mask_words; ++w) {
                        uint64_t m = row[w];
                        while (m) {
                            const unsigned bit = unsigned(__builtin_ctzll(m));
                            m &= m - 1;
                            const size_t b = (w << 6) + bit;
                            const Val8<D> diff = R.sub(xg[g], xb[b]);
                            const Val8<D> nxt = R.mul(cur, diff);
                            if ((R.is_zero(nxt) >> l) & 1u) {
                                bool all_n = false;
                                extract_lane_std<D>(R, cur, l, lane_tmp, nm);
                                st = check_gcd_factor(e, lane_tmp, nm, io.n, nm, io.factor_out, io.factor_limbs,
                                                      io.found, all_n, tu);
                                if (!st.ok() || io.found) {
                                    if (io.found) io.stage = 2;
                                    return st;
                                }
                                extract_lane_std<D>(R, diff, l, lane_tmp, nm);
                                st = check_gcd_factor(e, lane_tmp, nm, io.n, nm, io.factor_out, io.factor_limbs,
                                                      io.found, all_n, tu);
                                if (!st.ok() || io.found) {
                                    if (io.found) io.stage = 2;
                                    return st;
                                }
                                // Degenerate diff == 0 mod N on lane l: keep `cur` unchanged on lane l!
                            } else {
                                cur = nxt;
                            }
                        }
                    }
                    fixed_acc = Ring8<D>::select(uint8_t(1u << l), cur, fixed_acc);
                }
                acc = fixed_acc;
            }
        }

        j_cur += blk;
    }

    // Final GCD check across all 8 lanes in ONE invmod!
    status st = check_8lane_gcd<D>(R, e, io.n, nm, acc, active_mask, false, io.factor_out, io.factor_limbs, io.found,
                                   tu);
    if (io.found) io.stage = 2;
    return st;
}

// ============================================================================
// Full 8-lane batch driver for digit width D (Stage 1 + map + optional Stage 2A)
// ============================================================================
template <unsigned D>
[[gnu::noinline]] status ecm_edwards8_batch_d(const exec &e, ecm_batch8_io &io, const plan::tuning &tu) noexcept {
    core::mont::wide_moduli<D> wm{};
    if (!core::mont::wide_setup_same<D, true>(io.n, io.nm, wm))
        return status{code::unsupported, subject::domain, 0, io.bits, 52u * D - 2u};
    const Ring8<D> R(wm, true);

    const Val8<D> d = pack_to_mont<D>(R, io.d_arr, io.nm);
    ed_point3<D> P{
        pack_to_mont<D>(R, io.x1_arr, io.nm),
        pack_to_mont<D>(R, io.y1_arr, io.nm),
        R.one,
    };

    uint8_t active_mask = 0xFFu;
    const stage1_wnaf_schedule &sched = *io.sched;

    // Stage 1A: power-of-2 doublings (e2 pure 3M+4S doublings).
    for (uint32_t i = 0; i < sched.e2; ++i) ed_dbl_3to3<D>(R, P);

    // Stage 1B: chunked signed w-NAF odd prime powers.
    const size_t nodd = size_t(1) << (sched.w - 2);   // odd multiples [1]P, [3]P, ..., [2*nodd - 1]P
    frame_scope sc(e.stack);
    auto *proj_tbl = e.stack.take<ed_point4<D>>(nodd);
    auto *Z_arr = e.stack.take<Val8<D>>(nodd);
    auto *Z_inv = e.stack.take<Val8<D>>(nodd);
    auto *tbl = e.stack.take<ed_affine_entry<D>>(nodd);

    for (size_t c = 0; c < sched.nchunks && active_mask != 0; ++c) {
        if (io.stop_flag && io.stop_flag->load(std::memory_order_relaxed)) return ok_status();

        const wnaf_chunk &ch = sched.chunks[c];
        if (ch.top_digit == 0) continue;

        // Build extended [1]P = (X*Z : Y*Z : Z^2 : X*Y) without any inversion!
        proj_tbl[0].X = R.mul(P.X, P.Z);
        proj_tbl[0].Y = R.mul(P.Y, P.Z);
        proj_tbl[0].Z = R.sqr(P.Z);
        proj_tbl[0].T = R.mul(P.X, P.Y);

        if (nodd > 1) {
            ed_point4<D> P2;
            ed_dbl_3to4<D>(R, P2, P);
            const Val8<D> dT2 = R.mul(d, P2.T);
            const Val8<D> XY2 = R.add(P2.X, P2.Y);
            for (size_t k = 1; k < nodd; ++k)
                ed_add_4to4_pre<D>(R, proj_tbl[k], proj_tbl[k - 1], P2, dT2, XY2);
        }

        // Normalize all `nodd` odd multiples across all 8 curves in ONE single invmod!
        for (size_t k = 0; k < nodd; ++k) Z_arr[k] = proj_tbl[k].Z;
        status st = batch_inv_8lane<D>(R, e, io.n, io.nm, Z_inv, Z_arr, nodd, active_mask, io.factor_out,
                                       io.factor_limbs, io.found, tu);
        if (!st.ok() || io.found || active_mask == 0) {
            if (io.found) io.stage = 1;
            return st;
        }
        for (size_t k = 0; k < nodd; ++k) {
            const Val8<D> x = R.mul(proj_tbl[k].X, Z_inv[k]);
            const Val8<D> y = R.mul(proj_tbl[k].Y, Z_inv[k]);
            tbl[k].x = x;
            tbl[k].y = y;
            tbl[k].s = R.add(x, y);
            tbl[k].dt = R.mul(d, R.mul(x, y));
        }

        // Execute signed w-NAF chunk (zero branch divergence across all 8 SIMD lanes!).
        const size_t top_idx = size_t((ch.top_digit - 1) >> 1);
        P.X = tbl[top_idx].x;
        P.Y = tbl[top_idx].y;
        P.Z = R.one;

        ed_point4<D> P4;
        for (size_t s = 0; s < ch.nsteps; ++s) {
            if ((s & 1023u) == 0 && io.stop_flag && io.stop_flag->load(std::memory_order_relaxed)) return ok_status();
            const wnaf_step stp = ch.steps[s];
            for (uint16_t k = 1; k < stp.skip; ++k) ed_dbl_3to3<D>(R, P);
            ed_dbl_3to4<D>(R, P4, P);
            const bool neg = (stp.digit < 0);
            const size_t idx = size_t((unsigned(neg ? -stp.digit : stp.digit) - 1u) >> 1);
            ed_madd_signed_4to3<D>(R, P, P4, tbl[idx], neg);
        }
        for (uint32_t k = 0; k < ch.trailing_dbls; ++k) ed_dbl_3to3<D>(R, P);

        // Check Stage 1 hit (X == 0 mod p) after each chunk (1 invmod per ~16K-bit chunk = negligible overhead).
        st = check_8lane_gcd<D>(R, e, io.n, io.nm, P.X, active_mask, true, io.factor_out, io.factor_limbs, io.found,
                                tu);
        if (!st.ok() || io.found || active_mask == 0) {
            if (io.found) io.stage = 1;
            return st;
        }
    }

    // If Stage 1 had 0 chunks (e.g. B1 == 2), still check P.X!
    if (sched.nchunks == 0 && active_mask != 0) {
        status st = check_8lane_gcd<D>(R, e, io.n, io.nm, P.X, active_mask, true, io.factor_out, io.factor_limbs,
                                       io.found, tu);
        if (!st.ok() || io.found || active_mask == 0) {
            if (io.found) io.stage = 1;
            return st;
        }
    }

    if (!io.run_bsgs && !io.need_mont_out) return ok_status();
    if (active_mask == 0) {
        if (io.need_mont_out) std::memset(io.mont_w_arr, 0, 8 * io.nm * sizeof(core::limb));
        return ok_status();
    }

    // Birational map to Montgomery x-only: u = (Z + Y) / (Z - Y), a24 = (1 - d)^-1 in ONE vertical batch_inv!
    const Val8<D> U = R.add(P.Z, P.Y);
    Val8<D> denoms[2] = {R.sub(P.Z, P.Y), R.sub(R.one, d)};
    Val8<D> inv_den[2];
    status st = batch_inv_8lane<D>(R, e, io.n, io.nm, inv_den, denoms, 2, active_mask, io.factor_out, io.factor_limbs,
                                   io.found, tu);
    if (!st.ok() || io.found) {
        if (io.found) io.stage = 1;
        return st;
    }
    if (active_mask == 0) {
        if (io.need_mont_out) std::memset(io.mont_w_arr, 0, 8 * io.nm * sizeof(core::limb));
        return ok_status();
    }

    const Val8<D> xQ = R.mul(U, inv_den[0]);
    const Val8<D> a24 = inv_den[1];

    if (io.need_mont_out) {
        unpack_from_mont<D>(R, xQ, io.mont_u_arr, io.nm);
        unpack_from_mont<D>(R, a24, io.mont_a24_arr, io.nm);
        // Write w = 1 for active lanes, w = 0 for deactivated lanes so Stage 2B skips inactive curves cleanly!
        std::memset(io.mont_w_arr, 0, 8 * io.nm * sizeof(core::limb));
        for (unsigned l = 0; l < 8; ++l) {
            if ((active_mask >> l) & 1u) io.mont_w_arr[size_t(l) * io.nm] = 1;
        }
    }

    if (io.run_bsgs) return mont8_stage2_bsgs<D>(R, e, io, xQ, a24, active_mask, tu);
    return ok_status();
}

}  // namespace

status ecm_edwards8_batch_avx512(const exec &e, ecm_batch8_io &io, const plan::tuning &tu) noexcept {
    // Choose minimum digit count D in [2, 20] such that bits <= 52*D - 2 (lazy ring8_wide bound).
    const unsigned D = unsigned((io.bits + 2 + 51) / 52);
    const unsigned D_clamped = D < 2 ? 2u : D;
    switch (D_clamped) {
        case 2:  return ecm_edwards8_batch_d<2>(e, io, tu);
        case 3:  return ecm_edwards8_batch_d<3>(e, io, tu);
        case 4:  return ecm_edwards8_batch_d<4>(e, io, tu);
        case 5:  return ecm_edwards8_batch_d<5>(e, io, tu);
        case 6:  return ecm_edwards8_batch_d<6>(e, io, tu);
        case 7:  return ecm_edwards8_batch_d<7>(e, io, tu);
        case 8:  return ecm_edwards8_batch_d<8>(e, io, tu);
        case 9:  return ecm_edwards8_batch_d<9>(e, io, tu);
        case 10: return ecm_edwards8_batch_d<10>(e, io, tu);
        case 11: return ecm_edwards8_batch_d<11>(e, io, tu);
        case 12: return ecm_edwards8_batch_d<12>(e, io, tu);
        case 13: return ecm_edwards8_batch_d<13>(e, io, tu);
        case 14: return ecm_edwards8_batch_d<14>(e, io, tu);
        case 15: return ecm_edwards8_batch_d<15>(e, io, tu);
        case 16: return ecm_edwards8_batch_d<16>(e, io, tu);
        case 17: return ecm_edwards8_batch_d<17>(e, io, tu);
        case 18: return ecm_edwards8_batch_d<18>(e, io, tu);
        case 19: return ecm_edwards8_batch_d<19>(e, io, tu);
        case 20: return ecm_edwards8_batch_d<20>(e, io, tu);
        default: return status{code::unsupported, subject::size_limit, 0, io.bits, 1038};
    }
}

}  // namespace sbn4::factor::detail
