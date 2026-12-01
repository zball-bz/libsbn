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
// plan/gcd.hpp, docs/design/gcd.md section 4), included there at its place in namespace sbn4::plan, after the GCD's
// entries. The extended GCD (GMP mpn_gcdext, gcdext_lehmer_n, gcdext_hook, compute_v, gcdext_1; mpz_gcdext) on the
// engine of plan/gcd_engine.inc, the deferred column, its quote and entries. After it: plan/gcd_jacobi.inc.

// ---- the extended GCD (GMP mpn_gcdext, gcdext_lehmer_n, gcdext_hook, compute_v, gcdext_1; mpz_gcdext) ----

namespace {

// One row of the accumulated reduction's cofactors (GMP's gcdext: the input pair A, B and the reduced pair a, b have
// a = u1 A (mod B), b = -u0 A (mod B)); room for the pair's limbs + 3, zero above un.
struct cofactors {
    limb *u0, *u1;
    size_t un;
};

// GMP gcdext_hook: the GCD found (its cofactor the smaller of +u1 and -u0 when a = b), or u0 += q u1 (d = 0; u1 += q
// u0 for d = 1). A long quotient's product by blocks (the quotient and the cofactor add up to the pair's limbs).
struct gcdext_hook {
    const engine &E;
    cofactors &c;
    const slot &blocks;
    limb *tp;              // room for the pair's limbs + 3
    limb *gp, *up;         // the results when found
    size_t gn = 0;
    ptrdiff_t usize = 0;

    void found(const limb *g, size_t n, int d, const limb *, size_t) noexcept {
        std::memcpy(gp, g, n * sizeof(limb));
        gn = n;
        size_t un = c.un;
        if (d < 0) d = compare(c.u0, c.u1, un) < 0;
        const limb *u = d ? c.u0 : c.u1;
        un = norm(u, un);
        std::memcpy(up, u, un * sizeof(limb));
        usize = d ? -ptrdiff_t(un) : ptrdiff_t(un);
    }
    void quotient(const limb *q, size_t qn, unsigned d) noexcept {
        limb *u0 = c.u0, *u1 = c.u1;
        if (d) std::swap(u0, u1);
        qn = norm(q, qn);
        if (!qn) return;
        size_t un = c.un;
        limb cy;
        if (qn == 1) {
            cy = q[0] == 1 ? core::add_n(u0, u0, u1, un) : core::addmul_1(u0, u1, un, q[0]);
        } else {
            size_t u1n = norm(u1, un);
            if (!u1n) return;
            slot_product_blocks(E.e, tp, q, qn, u1, u1n, blocks, E.rule);
            u1n += qn;
            u1n -= tp[u1n - 1] == 0;
            if (u1n >= un) {
                cy = add(u0, tp, u1n, u0, un);
                un = u1n;
            } else {
                cy = add(u0, u0, un, tp, u1n);
            }
        }
        u0[un] = cy;
        c.un = un + (cy > 0);
    }
};


// GMP mpn_gcdext_1: g = gcd(a, b) = u a + v b (a, b > 0).
limb gcdext_1(int64_t &up, int64_t &vp, limb a, limb b) noexcept {
    int64_t u0 = 1, v0 = 0, u1 = 0, v1 = 1;
    if (a < b) goto divide_by_b;
    for (;;) {
        {
            const limb q = a / b;
            a -= q * b;
            if (!a) {
                up = u1, vp = v1;
                return b;
            }
            u0 -= int64_t(q) * u1;
            v0 -= int64_t(q) * v1;
        }
    divide_by_b : {
        const limb q = b / a;
        b -= q * a;
        if (!b) {
            up = u0, vp = v0;
            return a;
        }
        u1 -= int64_t(q) * u0;
        v1 -= int64_t(q) * v0;
    }
    }
}

// GMP gcdext_lehmer_n: g = gcd(a, b) (n limbs, one top limb nonzero; a, b overwritten) and the cofactor u of a (up with
// room n + 3, usize signed): g = u a + v b. The GCD's limbs returned.
size_t lehmer_room(size_t n, const slot &blocks) noexcept { return sbn4::algo::max(n + 3, blocks.an + blocks.bn + 1); }
uint64_t hook_bytes(size_t n, const slot &blocks) noexcept {
    return sbn4::algo::max(engine::divide_bytes(n), limbs_bytes(n + 2) + engine::result_bytes(blocks) + slot_bytes(blocks));
}
uint64_t lehmer_bytes(size_t n, const slot &blocks) noexcept {
    return 2 * limbs_bytes(n + 3) + limbs_bytes(lehmer_room(n, blocks)) + hook_bytes(n, blocks);
}
size_t gcdext_lehmer(const engine &E, limb *gp, limb *up, ptrdiff_t &usize, limb *ap, limb *bp, size_t n,
                     const slot &blocks) noexcept {
    frame_scope scope(E.e.stack);
    limb *u0 = E.e.stack.take<limb>(n + 3), *u1 = E.e.stack.take<limb>(n + 3);
    limb *tp = E.e.stack.take<limb>(lehmer_room(n, blocks));
    std::memset(u0, 0, (n + 3) * sizeof(limb));
    std::memset(u1, 0, (n + 3) * sizeof(limb));
    u1[0] = 1;
    cofactors c{u0, u1, 1};
    gcdext_hook hook{E, c, blocks, tp, gp, up};
    while (n >= 2) {
        const limb mask = ap[n - 1] | bp[n - 1];
        limb ah, al, bh, bl;
        if (mask >> 63) {
            ah = ap[n - 1], al = ap[n - 2], bh = bp[n - 1], bl = bp[n - 2];
        } else if (n == 2) {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (ap[1] << sh) | (ap[0] >> (64 - sh)), al = ap[0] << sh;
            bh = (bp[1] << sh) | (bp[0] >> (64 - sh)), bl = bp[0] << sh;
        } else {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (ap[n - 1] << sh) | (ap[n - 2] >> (64 - sh)), al = (ap[n - 2] << sh) | (ap[n - 3] >> (64 - sh));
            bh = (bp[n - 1] << sh) | (bp[n - 2] >> (64 - sh)), bl = (bp[n - 2] << sh) | (bp[n - 3] >> (64 - sh));
        }
        word_matrix H;
        if (core::gcd::head_matrix<33>(ah, al, bh, bl, &H)) {
            n = core::gcd::rows_reduce(ap, bp, n, H, core::gcd::small_split(n));
            const size_t m = c.un + 1;
            core::gcd::rows_compose(c.u0, c.u1, m, H, core::gcd::leaf_split(m));
            c.un += (c.u0[c.un] | c.u1[c.un]) != 0;
        } else {
            n = E.subdiv(ap, bp, n, 0, hook);
            if (!n) {
                usize = hook.usize;
                return hook.gn;
            }
        }
    }
    SBN4_INVARIANT(ap[0] && bp[0], "gcdext: the Lehmer steps end on two nonzero words");
    size_t un = c.un;
    if (ap[0] == bp[0]) {
        gp[0] = ap[0];
        if (compare(c.u0, c.u1, un) < 0) {
            un = norm(c.u0, un);
            std::memcpy(up, c.u0, un * sizeof(limb));
            usize = -ptrdiff_t(un);
        } else {
            un = norm(c.u1, un);
            std::memcpy(up, c.u1, un * sizeof(limb));
            usize = ptrdiff_t(un);
        }
        return 1;
    }
    int64_t u, v;
    gp[0] = gcdext_1(u, v, ap[0], bp[0]);
    if (u == 0) {   // v = 1
        un = norm(c.u0, un);
        std::memcpy(up, c.u0, un * sizeof(limb));
        usize = -ptrdiff_t(un);
        return 1;
    }
    if (v == 0) {   // u = 1
        un = norm(c.u1, un);
        std::memcpy(up, c.u1, un * sizeof(limb));
        usize = ptrdiff_t(un);
        return 1;
    }
    bool negate;
    if (u > 0) {
        negate = false;
        v = -v;
    } else {
        negate = true;
        u = -u;
    }
    limb uh = core::mul_1(up, c.u1, un, limb(u));
    const limb vh = core::addmul_1(up, c.u0, un, limb(v));
    if (uh | vh) {
        uh += vh;
        up[un++] = uh;
        if (uh < vh) up[un++] = 1;
    }
    un = norm(up, un);
    usize = negate ? -ptrdiff_t(un) : ptrdiff_t(un);
    return 1;
}

// r = a / b exactly (b's top limb nonzero, an >= bn; r has an - bn + 1 limbs): plan::fdiv_residue within the room, else
// the schoolbook.
uint64_t divexact_bytes(size_t an, size_t bn) noexcept {
    return limbs_bytes(bn) + limbs_bytes(core::div_school_work(bn)) + limbs_bytes(an - bn + 3);
}
void divexact(const engine &E, limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    if (bn > 2 && fdiv_residue(E.e, r, nullptr, a, an, b, bn, residue_want::exact, *E.rule.tu).ok()) return;
    frame_scope scope(E.e.stack);
    limb *rem = E.e.stack.take<limb>(bn), *q = E.e.stack.take<limb>(an - bn + 3);
    E.divide(q, rem, a, an, b, bn);
    std::memcpy(r, q, (an - bn + 1) * sizeof(limb));
}

// GMP compute_v: |v| = |g - u a| / b (u of signed size usize, v of the opposite sign; a, b of n limbs, b nonzero);
// vp has room for n + 2 limbs. v's limbs returned (0 for v = 0).
size_t compute_v_room(size_t n, const slot &s) noexcept { return sbn4::algo::max(2 * n + 2, s.an + s.bn + 1); }
uint64_t compute_v_bytes(size_t n, const slot &s) noexcept {
    return limbs_bytes(compute_v_room(n, s)) + sbn4::algo::max(slot_bytes(s), divexact_bytes(2 * n + 1, n));
}
size_t compute_v(const engine &E, limb *vp, const limb *ap, const limb *bp, size_t n, const limb *gp, size_t gn,
                 const limb *up, ptrdiff_t usize, const slot &s) noexcept {
    frame_scope scope(E.e.stack);
    size_t size = size_t(usize < 0 ? -usize : usize);
    const size_t an = norm(ap, n), bn = norm(bp, n);
    limb *tp = E.e.stack.take<limb>(compute_v_room(n, s));
    slot_product(E.e, tp, ap, an, up, size, s, E.rule);
    size += an;
    if (usize > 0) {   // |v| = (u a - g) / b
        SBN4_INVARIANT(!sub(tp, tp, size, gp, gn), "gcdext: u a >= g");
        size = norm(tp, size);
        if (!size) return 0;
    } else {   // |v| = (g + |u| a) / b
        SBN4_INVARIANT(!add(tp, tp, size, gp, gn), "gcdext: g + |u| a fits");
        size -= tp[size - 1] == 0;
    }
    size_t vn = size + 1 - bn;
    divexact(E, vp, tp, size, bp, bn);
    vn -= vp[vn - 1] == 0;
    return vn;
}

// At most this many outer steps (each removes about a third of the pair: about 40 at 2^28 limbs).
constexpr unsigned history_max = 128;

// The extended GCD's shape: the longer operand's limbs L, the shorter's N (the pair), and the HGCD's top part.
struct ext_shape {
    size_t L, N, top;
};
ext_shape ext_of(size_t na, size_t nb) noexcept {
    const size_t L = sbn4::algo::max(na, nb), N = sbn4::algo::min(na, nb);
    return {L, N, sbn4::algo::max<size_t>(N - N / 3, 1)};   // the first step's top N - N / 2, then n - n / 3
}
// The engine's level 0 (engine::outer_depth): twice the steps' top bound, so level 1 is that bound.
size_t ext_levels(const ext_shape &o) noexcept { return 2 * o.top; }

// The slots of an extended GCD of shape o: a matrix on the cofactor vector, a long quotient's update of an outer
// step's matrix, the Lehmer finish's block products and compute_v, the first quotient times x.
struct ext_slots {
    slot vec, vblocks, outer_q, small_blocks, lehmer_mul, first;
};
ext_slots ext_slots_of(const ext_shape &o, size_t finish, const mul_rule &rule, bool small = false,
                       bool need_y = true) noexcept {
    const size_t f = sbn4::algo::min(o.N, finish);
    ext_slots s{};
    s.small_blocks = slot_of((f + 3) / 2, (f + 3) / 2, rule);
    if (!small || need_y) s.lehmer_mul = slot_of(f + 3, f + 3, rule);
    if (need_y && o.L > o.N) s.first = slot_of(o.L - o.N + 1, o.N + 1, rule);
    if (small) return s;
    s.vec = slot_of(o.N + 2, matrix_limbs(o.top), rule);
    // An outer division step's matrix can be long; a matrix and the row then add up to at most N + 2 history_max + 2
    // limbs (history_bytes): by blocks of the shorter.
    const size_t half = (o.N + 2 * history_max + 4) / 2;
    s.vblocks = slot_of(half, half, rule);
    s.outer_q = slot_of(o.N + 1, 2, rule);
    return s;
}

// ---- the deferred column (libsbn v3, src/gcd/deferred.cpp; docs/design/gcd.md section 5) ----
// The outer steps' matrices stay in the frame, packed; the Lehmer finish gives the small pair's cofactor row (lu, lv)
// (GMP's choice), and that row goes back through the matrices from the last to the first: with (x, y) = sigma (X, -Y),
// X, Y >= 0, each M = (u00 u01; u10 u11) gives (X, Y) <- (X u11 + Y u10, X u01 + Y u00) (row times M^-1; the signs
// alternate, so the magnitudes add). Both cofactors exactly, no division; each step's products as long as the row.

struct history {
    struct entry {
        const limb *u[2][2];
        size_t n;
        frame::mark mark;
    };
    entry e[history_max];
    unsigned count = 0;
};

// The history's limbs: sum of the matrices' n + 1, four entries each; sum n <= N + 2 count (GMP hgcd_matrix_mul: a
// product's size is at least the sum of the factors' less two; the whole reduction's entries are at most N limbs).
uint64_t history_bytes(size_t N) noexcept { return limbs_bytes(4 * (N + 3 * size_t(history_max))) + 64 * history_max; }

// M (taken at mark, entries cap apart) packed to 4 (n + 1) limbs in place, kept.
void keep(frame &f, frame::mark mark, const matrix &M, history &h) noexcept {
    SBN4_INVARIANT(h.count < history_max, "gcdext: the outer steps' history");
    limb *base = M.u[0][0];
    const size_t w = M.n + 1;
    for (unsigned i = 0; i < 4; ++i) {
        limb *src = M.u[i / 2][i % 2], *dst = base + i * w;
        if (dst != src) std::memmove(dst, src, w * sizeof(limb));
    }
    f.rewind(mark);
    SBN4_INVARIANT(f.take<limb>(4 * w) == base, "gcdext: a packed matrix stays in place");
    history::entry &x = h.e[h.count++];
    for (unsigned i = 0; i < 4; ++i) x.u[i / 2][i % 2] = base + i * w;
    x.n = M.n, x.mark = mark;
}

// The cofactor row's magnitudes X, Y (room for the pair's limbs + 2) through one matrix.
struct row {
    limb *X, *Y;
    size_t xn, yn;
};
size_t column_room(const slot &s, const slot &b) noexcept { return sbn4::algo::max(s.an + s.bn, b.an + b.bn) + 1; }
uint64_t column_bytes(const slot &s, const slot &b) noexcept {
    return 3 * limbs_bytes(column_room(s, b)) + sbn4::algo::max(slot_bytes(s), engine::result_bytes(b) + slot_bytes(b));
}
void column_update(const engine &E, row &v, const history::entry &m, const slot &s, const slot &b) noexcept {
    const size_t vn = sbn4::algo::max(v.xn, v.yn), mn = m.n, k = vn + mn;
    // Fast path: 2-term dot (PQ16 or batched NTT48 forward_mac2) when both sides are at least dot_min and the dot's
    // scratch fits inside the already-quoted frame room (zero quote growth, halves forward/inverse FFTs).
    if (sbn4::algo::min(v.xn, v.yn) > 0 && sbn4::algo::min(vn, mn) >= E.dot_min) {
        if (vn + mn < gcd_dot_ring) {
            spectrum_plan q{};
            if (E.dot_plan(vn, mn, q)) {
                const bool team = E.team_dot(q);
                const uint64_t need =
                    take_bytes(q.table_bytes, 128) + (team ? 6 : 4) * take_bytes(q.spectrum_bytes) +
                    2 * limbs_bytes(k + 1) +
                    (team ? E.tails_bytes(q) : sbn4::algo::max(spectrum_dot_bytes(q, true), take_bytes(q.forward_bytes)));
                if (need <= E.e.stack.room(128)) {
                    frame_scope scope(E.e.stack);
                    const void *tables = spectrum_tables(q, E.e.stack);
                    void *sa = E.e.stack.take(q.spectrum_bytes, 64), *sb = E.e.stack.take(q.spectrum_bytes, 64);
                    void *s0 = E.e.stack.take(q.spectrum_bytes, 64), *s1 = E.e.stack.take(q.spectrum_bytes, 64);
                    limb *t0 = E.e.stack.take<limb>(k + 1), *t2 = E.e.stack.take<limb>(k + 1);
                    if (v.xn < vn) std::memset(v.X + v.xn, 0, (vn - v.xn) * sizeof(limb));
                    if (v.yn < vn) std::memset(v.Y + v.yn, 0, (vn - v.yn) * sizeof(limb));
                    const size_t terms = sbn4::algo::min(vn, mn);
                    if (team) {
                        void *s2 = E.e.stack.take(q.spectrum_bytes, 64), *s3 = E.e.stack.take(q.spectrum_bytes, 64);
                        dot_tasks j;
                        j.p = &q, j.tables = tables, j.nf = 6, j.nr = 2, j.cols = 1, j.nt = 2;
                        j.fused_tail = q.nfull <= 2048;
                        void *const sp[6] = {sa, sb, s0, s1, s2, s3};
                        const limb *const src[6] = {v.X, v.Y, m.u[1][1], m.u[1][0], m.u[0][1], m.u[0][0]};
                        for (unsigned i = 0; i < 6; ++i) j.spec[i] = sp[i], j.src[i] = src[i], j.srcn[i] = i < 2 ? vn : mn;
                        j.a[0][0] = s0, j.a[0][1] = s1, j.a[1][0] = s2, j.a[1][1] = s3, j.b[0][0] = sa, j.b[1][0] = sb;
                        j.r[0] = t0, j.r[1] = t2, j.ta[0] = s0, j.ta[1] = s2, j.rn = k + 1, j.terms = terms;
                        j.scratch_bytes = spectrum_dot_tail_bytes(q);
                        j.scratch = static_cast<uint8_t *>(E.e.stack.take(E.dot_ranks() * j.scratch_bytes, 64));
                        E.run_tasks(j);
                    } else {
                        spectrum_forward(q, tables, E.e, sa, v.X, vn);
                        spectrum_forward(q, tables, E.e, sb, v.Y, vn);
                        spectrum_forward(q, tables, E.e, s0, m.u[1][1], mn);
                        spectrum_forward(q, tables, E.e, s1, m.u[1][0], mn);
                        spectrum_dot(q, tables, E.e, t0, k + 1, s0, sa, s1, sb, terms, true);
                        spectrum_forward(q, tables, E.e, s0, m.u[0][1], mn);
                        spectrum_forward(q, tables, E.e, s1, m.u[0][0], mn);
                        spectrum_dot(q, tables, E.e, t2, k + 1, s0, sa, s1, sb, terms, true);
                    }
                    v.xn = norm(t0, k + 1), v.yn = norm(t2, k + 1);
                    exec_copy(E.e, v.X, t0, v.xn);
                    exec_copy(E.e, v.Y, t2, v.yn);
                    return;
                }
            }
        } else {
            ntt48_plan q{};
            if (E.mac_plan(mn + 1, vn, q)) {
                const uint64_t need = engine::mac_common_bytes(q, 2, ntt48_mac_pair_work_bytes(q)) + 2 * limbs_bytes(k + 1);
                if (need <= E.e.stack.room(128)) {
                    frame_scope scope(E.e.stack);
                    frame tf(E.e.stack.take(q.table_bytes), q.table_bytes);
                    const team_view tv = E.mac_team(q);
                    const void *tables = ntt48_prepare(q, tf, tv);
                    void *sa = E.e.stack.take(ntt48_spectrum_bytes(q)), *sb = E.e.stack.take(ntt48_spectrum_bytes(q));
                    void *work = E.e.stack.take(ntt48_mac_pair_work_bytes(q), sbn4::algo::max<uint64_t>(q.work_alignment, 64));
                    limb *t0 = E.e.stack.take<limb>(k + 1), *t2 = E.e.stack.take<limb>(k + 1);
                    if (v.xn < vn) std::memset(v.X + v.xn, 0, (vn - v.xn) * sizeof(limb));
                    if (v.yn < vn) std::memset(v.Y + v.yn, 0, (vn - v.yn) * sizeof(limb));
                    void *const sp[2] = {sa, sb};
                    const limb *const in_b[2] = {v.X, v.Y};
                    ntt48_forward_mac2(q, tables, sp, in_b, t0, m.u[1][1], 0, m.u[1][0], 1, t2, m.u[0][1], 0,
                                       m.u[0][0], 1, work, tv);
                    v.xn = norm(t0, k + 1), v.yn = norm(t2, k + 1);
                    exec_copy(E.e, v.X, t0, v.xn);
                    exec_copy(E.e, v.Y, t2, v.yn);
                    return;
                }
            }
        }
    }
    if (E.rule.threads >= 2 && E.e.team.t && E.e.team.width >= 2 &&
        sbn4::algo::min({v.xn, v.yn, mn}) >= 24 && sbn4::algo::max(vn, mn) <= 768) {
        const size_t stride = (k + 7) & ~size_t(7);
        if (4 * limbs_bytes(stride) + 2 * limbs_bytes(k + 1) <= E.e.stack.room(64)) {
            frame_scope scope(E.e.stack);
            limb *t = E.e.stack.take<limb>(4 * stride);
            struct job {
                limb *out;
                const limb *z[2], *u[4];
                size_t zn[2], mn, stride;
            } j{t, {v.X, v.Y}, {m.u[1][1], m.u[1][0], m.u[0][1], m.u[0][0]}, {v.xn, v.yn}, mn, stride};
            const unsigned w = sbn4::algo::min(4u, sbn4::algo::min(E.rule.threads, E.e.team.width));
            team_run(team_part(E.e.team, 0, w), [](void *p, unsigned r, unsigned width) {
                const auto &jb = *static_cast<const job *>(p);
                for (unsigned idx = r; idx < 4; idx += width)
                    core::mul_u52(jb.out + size_t(idx) * jb.stride, jb.z[idx & 1], jb.zn[idx & 1], jb.u[idx], jb.mn);
            }, &j);
            auto combine = [&](limb *dst, size_t off0, size_t off1) {
                const size_t l0 = v.xn + mn, l1 = v.yn + mn;
                limb *p0 = t + off0 * stride, *p1 = t + off1 * stride;
                if (l0 < k) std::memset(p0 + l0, 0, (k - l0) * sizeof(limb));
                if (l1 < k) std::memset(p1 + l1, 0, (k - l1) * sizeof(limb));
                dst[k] = core::add_n(dst, p0, p1, k);
            };
            limb *out0 = E.e.stack.take<limb>(k + 1), *out2 = E.e.stack.take<limb>(k + 1);
            combine(out0, 0, 1);
            combine(out2, 2, 3);
            v.xn = norm(out0, k + 1), v.yn = norm(out2, k + 1);
            std::memcpy(v.X, out0, v.xn * sizeof(limb));
            std::memcpy(v.Y, out2, v.yn * sizeof(limb));
            return;
        }
    }
    frame_scope scope(E.e.stack);
    const size_t room = column_room(s, b);
    limb *t0 = E.e.stack.take<limb>(room), *t1 = E.e.stack.take<limb>(room), *t2 = E.e.stack.take<limb>(room);
    SBN4_INVARIANT(k + 1 <= room, "gcdext: a row step within its room");
    auto term = [&](limb *t, const limb *z, size_t zn, const limb *u) {
        if (zn <= s.an && m.n <= s.bn) slot_product(E.e, t, z, zn, u, m.n, s, E.rule);
        else slot_product_blocks(E.e, t, z, zn, u, m.n, b, E.rule);
        std::memset(t + zn + m.n, 0, (k - zn - m.n + 1) * sizeof(limb));
    };
    term(t0, v.X, v.xn, m.u[1][1]);
    term(t1, v.Y, v.yn, m.u[1][0]);
    t0[k] += core::add_n(t0, t0, t1, k);
    term(t2, v.X, v.xn, m.u[0][1]);
    term(t1, v.Y, v.yn, m.u[0][0]);
    t2[k] += core::add_n(t2, t2, t1, k);
    v.xn = norm(t0, k + 1), v.yn = norm(t2, k + 1);
    std::memcpy(v.X, t0, v.xn * sizeof(limb));
    std::memcpy(v.Y, t2, v.yn * sizeof(limb));
}

// The outer step's hook when the HGCD makes no progress: the quotients into the step's matrix; the GCD found (d: 0 g
// is a's, 1 b's, -1 a = b at the start).
struct record_hook {
    const engine &E;
    matrix &M;
    const slot &s;
    const limb *g = nullptr;
    size_t gn = 0;
    int d = 0;
    void quotient(const limb *q, size_t qn, unsigned dd) noexcept {
        qn = norm(q, qn);
        if (qn) E.update_q(M, q, qn, dd, s);
    }
    void found(const limb *gp, size_t n, int dd, const limb *, size_t) noexcept { g = gp, gn = n, d = dd; }
};

// The row (X, Y, sigma) through the history from the top down, each matrix released after its use.
void row_back(const engine &E, history &h, row &v, const ext_slots &S) noexcept {
    while (h.count) {
        const history::entry &m = h.e[--h.count];
        column_update(E, v, m, S.vec, S.vblocks);
        E.e.stack.rewind(m.mark);
    }
}

// A row start: (1, 0) (g is a's), (0, 1) (g is b's) or the Lehmer finish's.
void row_unit(row &v, bool b_side, bool &negative) noexcept {
    v.X[0] = b_side ? 0 : 1, v.Y[0] = b_side ? 1 : 0;
    v.xn = b_side ? 0 : 1, v.yn = b_side ? 1 : 0;
    negative = b_side;   // x = sigma X, y = -sigma Y: (0, 1) is sigma = -1
}

// The extended GCD of the pair A, B (n limbs; A the reduced longer operand) into g and the cofactor row of the pair as
// it was given: x of A in (X, sigma), y of B in Y; A and B become X and Y (their room: the pair's limbs + 2). The GCD's
// limbs returned. The quotes: gcdext_pair_bytes.
size_t gcdext_pair(const engine &E, const ext_slots &S, size_t finish, limb *gp, limb *A, limb *B, size_t n, row &v,
                   bool &negative, bool need_y) noexcept {
    frame &f = E.e.stack;
    history h;
    const size_t N = n;
    size_t gn = 0;
    int unit = 2;   // 0, 1: the GCD found as a's or b's; -1: a = b (the smaller cofactor); 2: the Lehmer finish
    bool first = true;
    while (n > finish) {
        const size_t pl = first ? n / 2 : n / 3;
        first = false;
        const unsigned k = E.outer_depth(n, pl);
        const frame::mark mark = f.save();
        matrix M = new_matrix(E.e, matrix_limbs(E.lv[k + 1].n));
        size_t nn = E.reduce(A, B, n, pl, M, k, no_observer{});
        if (nn) {
            n = nn;
            keep(f, mark, M, h);
            continue;
        }
        f.rewind(mark);
        M = new_matrix(E.e, N + 4);
        record_hook hook{E, M, S.outer_q};
        nn = E.subdiv(A, B, n, 0, hook);
        if (!nn) {   // the GCD found: the step's quotients so far are in M
            std::memcpy(gp, hook.g, hook.gn * sizeof(limb));
            gn = hook.gn, unit = hook.d;
            keep(f, mark, M, h);
            break;
        }
        n = nn;
        keep(f, mark, M, h);
    }
    if (unit == 2 && compare(A, B, n) == 0) {
        std::memcpy(gp, A, n * sizeof(limb));
        gn = n, unit = -1;
    }
    if (unit == 2) {   // the Lehmer finish on copies (or in-place when h.count == 0 && !need_y): g = lu a + lv b
        if (h.count == 0 && !need_y) {
            frame_scope scope(f);
            limb *lu = f.take<limb>(n + 3);
            ptrdiff_t lus;
            gn = gcdext_lehmer(E, gp, lu, lus, A, B, n, S.small_blocks);
            if (!lus) {   // lu = 0: g = b, x = 0
                row_unit(v, true, negative);
            } else {
                negative = lus < 0;
                v.xn = size_t(negative ? -lus : lus);
                v.yn = 0;
                std::memcpy(v.X, lu, v.xn * sizeof(limb));
            }
            return gn;
        }
        {
            frame_scope scope(f);
            limb *ca = f.take<limb>(n + 2), *cb = f.take<limb>(n + 2), *lu = f.take<limb>(n + 3);
            limb *lv = f.take<limb>(n + 2);
            std::memcpy(ca, A, n * sizeof(limb));
            std::memcpy(cb, B, n * sizeof(limb));
            ptrdiff_t lus;
            gn = gcdext_lehmer(E, gp, lu, lus, ca, cb, n, S.small_blocks);
            if (!lus) {   // lu = 0: g = b, v = 1
                row_unit(v, true, negative);
            } else {
                const size_t lvn = compute_v(E, lv, A, B, n, gp, gn, lu, lus, S.lehmer_mul);
                negative = lus < 0;
                v.xn = size_t(negative ? -lus : lus), v.yn = lvn;
                std::memcpy(v.X, lu, v.xn * sizeof(limb));
                std::memcpy(v.Y, lv, v.yn * sizeof(limb));
            }
        }
        row_back(E, h, v, S);
        return gn;
    }
    if (unit >= 0) {
        row_unit(v, unit == 1, negative);
        row_back(E, h, v, S);
        return gn;
    }
    // a = b: GMP's smaller cofactor of the two (x = u11 from a, -u10 from b): both rows through the history, the
    // smaller x kept. Rare (the reduced pair equal above the finish, or at an outer division step's start).
    {
        frame_scope scope(f);
        limb *X2 = f.take<limb>(N + 2), *Y2 = f.take<limb>(N + 2);
        row w{X2, Y2, 0, 0};
        bool neg2;
        row_unit(w, true, neg2);
        row_unit(v, false, negative);
        for (unsigned i = h.count; i-- > 0;) {
            column_update(E, w, h.e[i], S.vec, S.vblocks);
            column_update(E, v, h.e[i], S.vec, S.vblocks);
        }
        if (w.xn < v.xn || (w.xn == v.xn && compare(w.X, v.X, w.xn) < 0)) {
            std::memcpy(v.X, w.X, w.xn * sizeof(limb));
            std::memcpy(v.Y, w.Y, w.yn * sizeof(limb));
            v.xn = w.xn, v.yn = w.yn, negative = neg2;
        }
    }
    if (h.count) f.rewind(h.e[0].mark);
    return gn;
}

// The takes above the pair (its two buffers taken by the caller).
uint64_t gcdext_pair_bytes(const engine &E, const ext_slots &S, size_t N, size_t finish) noexcept {
    const size_t f = sbn4::algo::min(N, finish);
    const uint64_t lehmer = lehmer_bytes(f, S.small_blocks);
    const uint64_t tail = 3 * limbs_bytes(f + 2) + limbs_bytes(f + 3) +
                          sbn4::algo::max(lehmer, compute_v_bytes(f, S.lehmer_mul));
    if (N <= finish) return tail;
    const uint64_t hgcd_step = E.outer_max();
    const uint64_t subdiv_step = matrix_bytes(N + 4) +
                                 sbn4::algo::max(engine::divide_bytes(N),
                                          limbs_bytes(N + 2) + engine::result_bytes(S.outer_q) + slot_bytes(S.outer_q));
    const uint64_t back = column_bytes(S.vec, S.vblocks);
    const uint64_t equal = 2 * limbs_bytes(N + 2) + back;
    return history_bytes(N) + sbn4::algo::max({hgcd_step, subdiv_step, tail + back, equal});
}

void put(signed_limbs *out, const limb *v, size_t n, bool negative) noexcept {
    if (!out) return;
    std::memmove(out->p, v, n * sizeof(limb));
    out->n = n;
    out->negative = n && negative;
}

}  // namespace

static status quote_gcdext(size_t na, size_t nb, unsigned want, gcd_method m, size_t leaf, size_t finish,
                           const mul_limits &lim, gcd_plan &out, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (!na || !nb || want > 3) return unsupported();
    gcd_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.leaf = uint16_t(leaf), p.finish = uint16_t(m == gcd_method::small ? gcd_small_max : finish);
    p.method = uint8_t(m), p.kind = uint8_t(gcd_kind::gcdext), p.want = uint8_t(want);
    p.dot_min = uint16_t(sbn4::algo::min<size_t>(dot_min, 0xffff)), p.reduce_min = uint16_t(sbn4::algo::min<size_t>(reduce_min, 0xffff));
    const ext_shape o = ext_of(na, nb);
    if (m == gcd_method::small && o.N > gcd_small_max) return unsupported();
    status beyond = ok_status();   // an inner product past the L tier (mul_rule)
    mul_rule rule = rule_of(p, tu);
    rule.beyond = &beyond;
    frame none;
    const exec ex{none};
    const bool small = m == gcd_method::small;
    const engine g(ex, rule, leaf, ext_levels(o), !small, p.dot_min, p.reduce_min);
    const ext_slots S = ext_slots_of(o, p.finish, rule, small);
    // The first quotient (kept for y when the operands differ in length), the pair, then the first remainder or the
    // pair's GCD, then y's product.
    const uint64_t q = o.L > o.N ? limbs_bytes(o.L - o.N + 2) : 0;
    const uint64_t first = o.L > o.N ? sbn4::algo::max(first_remainder_bytes(na, nb, p.threads, tu) - limbs_bytes(o.L - o.N + 2),
                                                uint64_t(0))
                                     : 0;
    const uint64_t y = o.L > o.N ? limbs_bytes(o.L + 3) + engine::result_bytes(S.first) + slot_bytes(S.first) : 0;
    p.frame_bytes = q + 2 * limbs_bytes(o.N + 2) + sbn4::algo::max({first, gcdext_pair_bytes(g, S, o.N, p.finish), y});
    uint64_t stack = small ? 0 : g.stack_need();
    for (const slot *s : {&S.vec, &S.vblocks, &S.outer_q, &S.small_blocks, &S.lehmer_mul, &S.first})
        stack = sbn4::algo::max(stack, s->need.stack);
    p.worker_stack_bytes = stack;
    if (!beyond.ok()) return beyond;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status gcdext_query(size_t na, size_t nb, unsigned want, const mul_limits &lim, gcd_plan &p,
                    const tuning &tu) noexcept {
    SBN4_COUNT_QUERY(gcdext);
    return quote_gcdext(na, nb, want, sbn4::algo::min(na, nb) <= gcdext_small_max ? gcd_method::small : gcd_method::hgcd,
                        gcd_default_leaf(na, nb, lim.threads), gcdext_finish, lim, p, tu, gcd_dot_min,
                        gcd_reduce_min);
}

status gcdext_query_forced(size_t na, size_t nb, unsigned want, gcd_method m, size_t leaf, size_t finish,
                           const mul_limits &lim, gcd_plan &p, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    SBN4_COUNT_QUERY(gcdext);
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote_gcdext(na, nb, want, m, leaf, finish, lim, p, tu, dot_min, reduce_min);
}

size_t gcdext_execute(const gcd_plan &p, const exec &e, limb *g, signed_limbs *x, signed_limbs *y, const limb *a,
                      const limb *b, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    size_t na = p.na, nb = p.nb;
    SBN4_REQUIRE(a[na - 1] && b[nb - 1], "gcdext_execute: the queried lengths' top limbs nonzero");
    if (!(p.want & gcdext_x)) x = nullptr;
    if (!(p.want & gcdext_y)) y = nullptr;
    SBN4_REQUIRE(gcd_apart(g, sbn4::algo::min(na, nb), x, y, a, na, b, nb), "gcdext_execute: g, x, y overlap neither the inputs nor each other");
    // A the longer (mpz_gcdext's order): its cofactor into sx, the other's into ty.
    signed_limbs *sx = x, *ty = y;
    if (na < nb) std::swap(a, b), std::swap(na, nb), std::swap(sx, ty);
    const bool need_y = (ty != nullptr);
    frame &f = e.stack;
    frame_scope scope(f);
    const ext_shape o = ext_of(p.na, p.nb);
    const mul_rule rule = rule_of(p, tu);
    const bool small = gcd_method(p.method) == gcd_method::small;
    const engine E(e, rule, p.leaf, ext_levels(o), !small, p.dot_min, p.reduce_min);
    const ext_slots S = ext_slots_of(o, p.finish, rule, small, need_y);
    limb *q = na > nb ? f.take<limb>(o.L - o.N + 2) : nullptr;
    limb *A = f.take<limb>(o.N + 2), *B = f.take<limb>(o.N + 2);
    std::memcpy(B, b, nb * sizeof(limb));
    size_t qn = 0;
    row v{A, B, 0, 0};
    bool negative = false;
    size_t gn;
    if (na > nb) {   // A = a - q b: x is A's cofactor, y = y' - q x
        frame_scope first(f);
        if (nb <= 2) {
            std::memset(A, 0, nb * sizeof(limb));
            core::div_short(q, A, a, na, 0, b, nb);   // q of na limbs: within its na - nb + 2
        } else if (!fdiv_residue(e, q, A, a, na, b, nb, residue_want::remainder, tu).ok()) {
            limb *work = f.take<limb>(core::div_school_work(nb));
            std::memcpy(A, a + (na - nb + 1), (nb - 1) * sizeof(limb));
            A[nb - 1] = 0;
            core::div_school(q, A, a, na - nb + 1, b, nb, work);
        }
        qn = norm(q, na - nb + 1);
    } else {
        std::memcpy(A, a, na * sizeof(limb));
    }
    if (na > nb && !norm(A, nb)) {   // b | a: g = b, x = 0, y = 1 (the row (0, 1) before the first quotient)
        std::memcpy(g, B, nb * sizeof(limb));
        gn = nb;
        row_unit(v, true, negative);
        qn = 0;   // y = 1 - q 0
    } else {
        gn = gcdext_pair(E, S, p.finish, g, A, B, nb, v, negative, need_y);
    }
    // x = sigma X; y = -sigma (Y + q X).
    if (ty) {
        if (qn && v.xn) {
            frame_scope yscope(f);
            limb *t = f.take<limb>(S.first.an + S.first.bn + 1);   // at least the pair's limbs + 3 (y' fits N + 1)
            slot_product(e, t, q, qn, v.X, v.xn, S.first, rule);
            size_t tn = qn + v.xn;
            const limb c = tn >= v.yn ? add(t, t, tn, v.Y, v.yn) : add(t, v.Y, v.yn, t, tn);
            tn = sbn4::algo::max(tn, v.yn);
            if (c) t[tn++] = c;
            tn = norm(t, tn);
            put(ty, t, tn, !negative);
        } else {
            put(ty, v.Y, v.yn, !negative);
        }
    }
    put(sx, v.X, v.xn, negative);
    return gn;
}

status gcdext_one(const exec &e, limb *g, size_t &gn, signed_limbs *x, signed_limbs *y, const limb *a, size_t na,
                  const limb *b, size_t nb, const tuning &tu) noexcept {
    na = norm(a, na), nb = norm(b, nb);
    SBN4_REQUIRE(gcd_apart(g, na && nb ? sbn4::algo::min(na, nb) : sbn4::algo::max(na, nb), x, y, a, na, b, nb),
                 "gcdext: g, x, y overlap neither the inputs nor each other");
    if (!na || !nb) {   // mpz_gcdext: g = |the other|, its cofactor 1, the zero's 0
        const limb one = 1;
        gn = na | nb;
        if (gn) std::memcpy(g, na ? a : b, gn * sizeof(limb));
        put(x, &one, na ? 1 : 0, false);
        put(y, &one, na ? 0 : (nb ? 1 : 0), false);
        return ok_status();
    }
    const unsigned want = (x ? gcdext_x : 0) | (y ? gcdext_y : 0);
    if (na == 1 && nb == 1) {   // mpn_gcdext on one word: s = u of gcdext_1 (0 for a = b), t = (g - s a) / b
        int64_t u = 0, v = 1;
        g[0] = a[0] == b[0] ? a[0] : gcdext_1(u, v, a[0], b[0]);
        gn = 1;
        if (a[0] == b[0]) u = 0;
        const limb um = limb(u < 0 ? -u : u);
        put(x, &um, um ? 1 : 0, u < 0);
        if (y) {
            const __int128 t = (__int128(g[0]) - __int128(u) * __int128(a[0])) / __int128(b[0]);
            const limb tm = limb(t < 0 ? -t : t);
            put(y, &tm, tm ? 1 : 0, t < 0);
        }
        return ok_status();
    }
    if (sbn4::algo::max(na, nb) <= gcdext_small_max) {   // the Lehmer method in a frame on the machine stack
        gcd_plan p{};
        p.na = na, p.nb = nb, p.threads = 1, p.leaf = uint16_t(gcd_leaf), p.finish = uint16_t(gcd_small_max);
        p.method = uint8_t(gcd_method::small), p.kind = uint8_t(gcd_kind::gcdext), p.want = uint8_t(want);
        p.dot_min = uint16_t(gcd_dot_min), p.reduce_min = uint16_t(gcd_reduce_min);
        alignas(64) unsigned char room[gcdext_small_frame];
        frame f(room, sizeof room);
        p.frame_bytes = sizeof room;
        gn = gcdext_execute(p, exec{f}, g, x, y, a, b, tu);
        return ok_status();
    }
    gcd_plan p;
    const uint64_t room = e.stack.room(1);
    const status st = gcdext_query(na, nb, want, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    if (!st.ok()) return st;
    gn = gcdext_execute(p, e, g, x, y, a, b, tu);
    return ok_status();
}
