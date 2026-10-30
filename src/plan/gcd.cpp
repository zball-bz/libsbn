/* hgcd.c, hgcd_matrix.c, hgcd_step.c, gcd_subdiv_step.c, gcd.c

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

// The GCD on the products (plan/gcd.hpp, docs/design/gcd.md section 4): the control structure of GNU MP's mpn_hgcd,
// mpn_hgcd_step, mpn_gcd_subdiv_step, mpn_hgcd_matrix_{adjust,update_q,mul,mul_1} and mpn_gcd (through libsbn v3,
// src/gcd/hgcd.cpp, leaf.cpp), on libsbn's kernels (core/gcd), products (mul_by_rule) and division (plan/div.hpp), with
// libsbn's storage quotes (each depth's size bound, product slots).
#include "plan/gcd.hpp"
#include "core/div_school.hpp"
#include "core/div_short.hpp"
#include "core/gcd/rows.hpp"
#include "core/word.hpp"
#include "plan/div.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
using core::gcd::word_matrix;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}
status unsupported() noexcept {
    status u;
    u.c = code::unsupported;
    return u;
}

size_t norm(const limb *a, size_t n) noexcept {
    while (n && !a[n - 1]) --n;
    return n;
}

int compare(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    return 0;
}

// r = a + b (an >= bn; r may be a or b); the carry.
limb add(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    limb c = bn ? core::add_n(r, a, b, bn) : 0;
    if (an > bn) {
        if (r != a) std::memcpy(r + bn, a + bn, (an - bn) * sizeof(limb));
        c = c ? core::add_1(r + bn, an - bn, c) : 0;
    }
    return c;
}

// r = a - b (an >= bn; r may be a); the borrow.
limb sub(limb *r, const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    limb c = bn ? core::sub_n(r, a, b, bn) : 0;
    if (an > bn) {
        if (r != a) std::memcpy(r + bn, a + bn, (an - bn) * sizeof(limb));
        c = c ? core::sub_1(r + bn, an - bn, c) : 0;
    }
    return c;
}

// ---- product slots ----

// A product site: its shape bound (an x bn, either order) and the need of that shape's route.
struct slot {
    size_t an = 0, bn = 0;
    mul_need need{};
};

slot slot_of(size_t an, size_t bn, const mul_rule &rule) noexcept {
    slot s;
    s.an = an, s.bn = bn;
    if (an && bn) s.need = mul_need_of(an, bn, false, rule);
    return s;
}

// What a slot takes: the bound's need and the zero-padded copies of its operands.
uint64_t slot_bytes(const slot &s) noexcept { return s.need.frame + limbs_bytes(s.an) + limbs_bytes(s.bn); }

// r[0 .. an + bn) = a b, an <= s.an, bn <= s.bn; r has room for s.an + s.bn limbs (the padded shape's product).
void product(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const slot &s,
             const mul_rule &rule) noexcept {
    SBN4_INVARIANT(an <= s.an && bn <= s.bn, "gcd: a product within its slot's shape");
    if (!an || !bn) {
        std::memset(r, 0, (an + bn) * sizeof(limb));
        return;
    }
    const mul_need need = mul_need_of(an, bn, false, rule);
    if (need.frame <= s.need.frame && need.stack <= s.need.stack) return mul_by_rule(e, r, a, an, b, bn, false, rule);
    frame_scope scope(e.stack);
    limb *A = e.stack.take<limb>(s.an), *B = e.stack.take<limb>(s.bn);
    std::memcpy(A, a, an * sizeof(limb));
    std::memset(A + an, 0, (s.an - an) * sizeof(limb));
    std::memcpy(B, b, bn * sizeof(limb));
    std::memset(B + bn, 0, (s.bn - bn) * sizeof(limb));
    mul_by_rule(e, r, A, s.an, B, s.bn, false, rule);
}

// ---- reduction matrices ----

// Entry limbs of an n-limb HGCD's matrix: at most ceil(n / 2) - 1 (GMP's hgcd_matrix_init), two more for the growth of
// a Lehmer head and a product's carry, one for the leaf's composition guard.
constexpr size_t matrix_limbs(size_t n) noexcept { return (n + 1) / 2 + 3; }

// Four entries of a common length n (each zero above n, up to cap): original = M reduced.
struct matrix {
    limb *u[2][2];
    size_t n, cap;
};

matrix new_matrix(frame &f, size_t cap) noexcept {
    matrix M;
    limb *p = f.take<limb>(4 * cap);
    std::memset(p, 0, 4 * cap * sizeof(limb));
    M.u[0][0] = p, M.u[0][1] = p + cap, M.u[1][0] = p + 2 * cap, M.u[1][1] = p + 3 * cap;
    M.u[0][0][0] = M.u[1][1][0] = 1;
    M.n = 1, M.cap = cap;
    return M;
}
uint64_t matrix_bytes(size_t cap) noexcept { return limbs_bytes(4 * cap); }

// ---- the recursion's depths ----

constexpr unsigned max_depth = 40;

// Depth k: nominal size n (a node there has at most n limbs), its slots.
struct level {
    size_t n;
    slot adj1, adj2, upd, mul;
};

struct engine {
    const exec &e;
    mul_rule rule;
    size_t leaf;
    unsigned depths = 0;
    level lv[max_depth];
    slot outer_adj, outer_upd;   // the outer loop's adjustment (M of the top half), unused update

    engine(const exec &ex, const mul_rule &r, size_t leaf_, size_t top) noexcept : e(ex), rule(r), leaf(leaf_) {
        size_t n = top;
        for (;;) {
            SBN4_INVARIANT(depths < max_depth, "gcd: the recursion's depth");
            level &L = lv[depths++];
            const size_t s = n / 2 + 1, c = n - n / 2;
            L.n = n;
            L.adj1 = slot_of(n / 2, matrix_limbs(c), rule);
            L.adj2 = slot_of(s > 2 ? s - 2 : 1, matrix_limbs(c), rule);
            L.upd = slot_of(n > s ? n - s : 1, matrix_limbs(n), rule);
            L.mul = slot_of(matrix_limbs(n), matrix_limbs(c), rule);
            if (n <= leaf) break;
            n = c;
        }
    }

    // ---- quotes, mirroring the execution below ----

    static uint64_t result_bytes(const slot &s) noexcept { return limbs_bytes(s.an + s.bn + 1); }
    uint64_t step_bytes(unsigned k) const noexcept {
        const size_t n = lv[k].n;
        const uint64_t divide = limbs_bytes(n) + limbs_bytes(core::div_school_work(n));
        const uint64_t update = result_bytes(lv[k].upd) + slot_bytes(lv[k].upd);
        return limbs_bytes(n + 1) + std::max(divide, update);
    }
    uint64_t adjust_bytes(const slot &s) const noexcept { return 2 * result_bytes(s) + slot_bytes(s); }
    uint64_t mul_bytes(const slot &s) const noexcept { return 3 * result_bytes(s) + slot_bytes(s); }
    uint64_t node_bytes(unsigned k) const noexcept {
        const level &L = lv[k];
        if (L.n <= leaf || k + 1 >= depths) return step_bytes(k);
        const uint64_t child = node_bytes(k + 1);
        const uint64_t second = matrix_bytes(matrix_limbs(lv[k + 1].n)) +
                                std::max({child, adjust_bytes(L.adj2), mul_bytes(L.mul)});
        return std::max({child, adjust_bytes(L.adj1), step_bytes(k), second});
    }
    uint64_t stack_need() const noexcept {
        uint64_t s = std::max(outer_adj.need.stack, outer_upd.need.stack);
        for (unsigned k = 0; k < depths; ++k)
            s = std::max({s, lv[k].adj1.need.stack, lv[k].adj2.need.stack, lv[k].upd.need.stack, lv[k].mul.need.stack});
        return s;
    }

    // ---- the matrices ----

    // M = M H (a Lehmer head from the right): each row (x, y) <- (x h00 + y h10, x h01 + y h11).
    void mul_1(matrix &M, const word_matrix &H) const noexcept {
        SBN4_INVARIANT(M.n + 1 <= M.cap, "gcd: a head's composition within the matrix");
        const size_t n = M.n + 1;
        for (unsigned i = 0; i < 2; ++i)
            core::gcd::rows_compose(M.u[i][0], M.u[i][1], n, H, core::gcd::leaf_split(n));
        if (M.u[0][0][M.n] | M.u[0][1][M.n] | M.u[1][0][M.n] | M.u[1][1][M.n]) ++M.n;
    }

    // Column col += q column (1 - col) (GMP hgcd_matrix_update_q).
    void update_q(matrix &M, const limb *q, size_t qn, unsigned col, const slot &s) const noexcept {
        if (qn == 1) {
            const limb c0 = core::addmul_1(M.u[0][col], M.u[0][1 - col], M.n, q[0]);
            const limb c1 = core::addmul_1(M.u[1][col], M.u[1][1 - col], M.n, q[0]);
            M.u[0][col][M.n] = c0;
            M.u[1][col][M.n] = c1;
            M.n += (c0 | c1) != 0;
            SBN4_INVARIANT(M.n < M.cap, "gcd: a quotient's update within the matrix");
            return;
        }
        size_t n = M.n;
        for (; n + qn > M.n; --n)
            if (M.u[0][1 - col][n - 1] | M.u[1][1 - col][n - 1]) break;
        SBN4_INVARIANT(n + qn + 1 <= M.cap, "gcd: a long quotient's update within the matrix");
        frame_scope scope(e.stack);
        limb *t = e.stack.take<limb>(s.an + s.bn + 1);
        limb c[2];
        for (unsigned row = 0; row < 2; ++row) {
            product(e, t, q, qn, M.u[row][1 - col], n, s, rule);
            c[row] = add(M.u[row][col], t, n + qn, M.u[row][col], M.n);
        }
        n += qn;
        if (c[0] | c[1]) {
            M.u[0][col][n] = c[0];
            M.u[1][col][n] = c[1];
            ++n;
        } else {
            n -= (M.u[0][col][n - 1] | M.u[1][col][n - 1]) == 0;
        }
        M.n = n;
        SBN4_INVARIANT(M.n < M.cap, "gcd: a long quotient's update within the matrix");
    }

    // M = M M1 (GMP hgcd_matrix_mul, eight products).
    void mul(matrix &M, const matrix &M1, const slot &s) const noexcept {
        const size_t k = M.n + M1.n;
        SBN4_INVARIANT(k + 1 < M.cap, "gcd: a composed matrix within its room");
        frame_scope scope(e.stack);
        const size_t room = s.an + s.bn + 1;
        limb *t0 = e.stack.take<limb>(room), *t1 = e.stack.take<limb>(room), *t2 = e.stack.take<limb>(room);
        for (unsigned i = 0; i < 2; ++i) {
            product(e, t0, M.u[i][0], M.n, M1.u[0][0], M1.n, s, rule);
            product(e, t2, M.u[i][0], M.n, M1.u[0][1], M1.n, s, rule);
            product(e, t1, M.u[i][1], M.n, M1.u[1][0], M1.n, s, rule);
            M.u[i][0][k] = core::add_n(M.u[i][0], t0, t1, k);
            product(e, t1, M.u[i][1], M.n, M1.u[1][1], M1.n, s, rule);
            M.u[i][1][k] = core::add_n(M.u[i][1], t2, t1, k);
        }
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
    }

    // (a; b) <- M^-1 (a; b) on n limbs whose top n - p are already reduced (GMP hgcd_matrix_adjust): the low p limbs
    // become u11 a - u01 b, u00 b - u10 a. The new length (a[n], b[n] written when it grows).
    size_t adjust(const matrix &M, size_t n, limb *a, limb *b, size_t p, const slot &s) const noexcept {
        SBN4_INVARIANT(p + M.n < n, "gcd: an adjustment's low part below the reduced top");
        frame_scope scope(e.stack);
        const size_t room = s.an + s.bn + 1;
        limb *t0 = e.stack.take<limb>(room), *t1 = e.stack.take<limb>(room);
        product(e, t0, a, p, M.u[1][1], M.n, s, rule);
        product(e, t1, a, p, M.u[1][0], M.n, s, rule);
        std::memcpy(a, t0, p * sizeof(limb));
        limb ah = add(a + p, a + p, n - p, t0 + p, M.n);
        product(e, t0, b, p, M.u[0][1], M.n, s, rule);
        limb cy = sub(a, a, n, t0, p + M.n);
        SBN4_INVARIANT(cy <= ah, "gcd: an adjusted a stays nonnegative");
        ah -= cy;
        product(e, t0, b, p, M.u[0][0], M.n, s, rule);
        std::memcpy(b, t0, p * sizeof(limb));
        limb bh = add(b + p, b + p, n - p, t0 + p, M.n);
        cy = sub(b, b, n, t1, p + M.n);
        SBN4_INVARIANT(cy <= bh, "gcd: an adjusted b stays nonnegative");
        bh -= cy;
        if (ah | bh) {
            a[n] = ah;
            b[n] = bh;
            ++n;
        } else if (!(a[n - 1] | b[n - 1])) {
            --n;
        }
        SBN4_INVARIANT(a[n - 1] | b[n - 1], "gcd: an adjustment loses at most one limb");
        return n;
    }

    // ---- division ----

    // q[0 .. bn - an + 1) = floor(b / a), r[0 .. an) = b mod a (an >= 3, a[an - 1] != 0, bn >= an): plan::fdiv_residue
    // for a long quotient where the frame's room holds its plan, else the schoolbook.
    void divide(limb *q, limb *r, const limb *b, size_t bn, const limb *a, size_t an) const noexcept {
        const size_t qn = bn - an + 1;
        if (qn > 32 && an > 32 &&
            fdiv_residue(e, q, r, b, bn, a, an, residue_want::remainder, *rule.tu).ok())
            return;
        frame_scope scope(e.stack);
        limb *work = e.stack.take<limb>(core::div_school_work(an));
        // R = b's top an - 1 limbs (below a), N = the rest.
        std::memcpy(r, b + qn, (an - 1) * sizeof(limb));
        r[an - 1] = 0;
        core::div_school(q, r, b, qn, a, an, work);
    }

    // ---- the HGCD ----

    // One reduction of a, b (n limbs, top limb of one nonzero) that keeps both above s limbs (GMP gcd_subdiv_step with
    // s > 0 and the HGCD hook): a subtraction, then a division of the larger by the smaller, each quotient into M. The
    // new length, 0 when none is possible.
    size_t subdiv(limb *ap, limb *bp, size_t n, size_t s, matrix &M, unsigned k) const noexcept {
        size_t an = norm(ap, n), bn = norm(bp, n);
        unsigned swapped = 0;
        if (an == bn) {
            const int c = compare(ap, bp, an);
            if (!c) return 0;
            if (c > 0) std::swap(ap, bp), swapped ^= 1;
        } else if (an > bn) {
            std::swap(ap, bp), std::swap(an, bn), swapped ^= 1;
        }
        if (an <= s) return 0;
        SBN4_INVARIANT(!sub(bp, bp, bn, ap, an), "gcd: the larger minus the smaller");
        bn = norm(bp, bn);
        if (bn <= s) {   // undo
            const limb cy = add(bp, ap, an, bp, bn);
            if (cy) bp[an] = cy;
            return 0;
        }
        const limb one = 1;
        if (an == bn) {
            const int c = compare(ap, bp, an);
            update_q(M, &one, 1, swapped, lv[k].upd);
            if (!c) return 0;
            if (c > 0) std::swap(ap, bp), swapped ^= 1;
        } else {
            update_q(M, &one, 1, swapped, lv[k].upd);
            if (an > bn) std::swap(ap, bp), std::swap(an, bn), swapped ^= 1;
        }
        frame_scope scope(e.stack);
        const size_t qn = bn - an + 1;
        limb *q = e.stack.take<limb>(qn + 1);
        {
            frame_scope work(e.stack);
            limb *r = e.stack.take<limb>(an);
            divide(q, r, bp, bn, ap, an);
            std::memcpy(bp, r, an * sizeof(limb));
        }
        bn = norm(bp, an);
        if (bn <= s) {   // the quotient is one too large: add a back
            if (bn) {
                const limb cy = add(bp, ap, an, bp, bn);
                if (cy) bp[an++] = cy;
            } else {
                std::memcpy(bp, ap, an * sizeof(limb));
            }
            SBN4_INVARIANT(!core::sub_1(q, qn, 1), "gcd: a decremented quotient");
        }
        const size_t qt = norm(q, qn);
        if (qt) update_q(M, q, qt, swapped, lv[k].upd);
        return an;
    }

    // One step of the HGCD at depth k (GMP hgcd_step): a Lehmer head on the top two limbs, else subdiv.
    size_t step(size_t n, limb *a, limb *b, size_t s, matrix &M, unsigned k) const noexcept {
        const limb mask = a[n - 1] | b[n - 1];
        SBN4_INVARIANT(mask, "gcd: a step's top limb");
        limb ah, al, bh, bl;
        if (n == s + 1) {
            if (mask < 4) return subdiv(a, b, n, s, M, k);
            ah = a[n - 1], al = a[n - 2], bh = b[n - 1], bl = b[n - 2];
        } else if (mask >> 63) {
            ah = a[n - 1], al = a[n - 2], bh = b[n - 1], bl = b[n - 2];
        } else {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (a[n - 1] << sh) | (a[n - 2] >> (64 - sh));
            al = (a[n - 2] << sh) | (a[n - 3] >> (64 - sh));
            bh = (b[n - 1] << sh) | (b[n - 2] >> (64 - sh));
            bl = (b[n - 2] << sh) | (b[n - 3] >> (64 - sh));
        }
        word_matrix H;
        if (core::gcd::head_matrix<33>(ah, al, bh, bl, &H)) {
            mul_1(M, H);
            return core::gcd::rows_reduce(a, b, n, H, core::gcd::leaf_split(n));
        }
        return subdiv(a, b, n, s, M, k);
    }

    // Reduce a, b (n limbs at depth k, in place) while both keep more than s = n / 2 + 1 limbs (GMP hgcd: until their
    // difference fits s); M (the caller's, room for an n-limb HGCD) accumulates the reduction from the right. The new
    // length, 0 when no reduction was possible.
    size_t hgcd(limb *a, limb *b, size_t n, matrix &M, unsigned k) const noexcept {
        const size_t s = n / 2 + 1;
        if (n <= s) return 0;
        bool success = false;
        size_t nn;
        if (n > leaf && k + 1 < depths) {
            const size_t n2 = (3 * n) / 4 + 1, p = n / 2;
            nn = hgcd(a + p, b + p, n - p, M, k + 1);
            if (nn) {
                n = adjust(M, p + nn, a, b, p, lv[k].adj1);
                success = true;
            }
            while (n > n2) {
                nn = step(n, a, b, s, M, k);
                if (!nn) return success ? n : 0;
                n = nn;
                success = true;
            }
            if (n > s + 2) {
                const size_t p2 = 2 * s - n + 1;
                frame_scope scope(e.stack);
                matrix M1 = new_matrix(e.stack, matrix_limbs(lv[k + 1].n));
                nn = hgcd(a + p2, b + p2, n - p2, M1, k + 1);
                if (nn) {
                    n = adjust(M1, p2 + nn, a, b, p2, lv[k].adj2);
                    mul(M, M1, lv[k].mul);
                    success = true;
                }
            }
        }
        for (;;) {
            nn = step(n, a, b, s, M, k);
            if (!nn) return success ? n : 0;
            n = nn;
            success = true;
        }
    }
};

// ---- the outer loop ----

// The outer loop's sizes: the pair after the first remainder has N limbs.
struct outer_shape {
    size_t N;        // the pair's limbs
    size_t qn;       // the first remainder's quotient limbs (0: balanced)
    size_t top;      // the top half's HGCD size
};

outer_shape outer_of(size_t na, size_t nb) noexcept {
    const size_t N = std::min(na, nb);
    return {N, na == nb ? 0 : std::max(na, nb) - N + 1, N - N / 2};
}

mul_rule rule_of(const gcd_plan &p, const tuning &tu) noexcept { return mul_rule{&tu, p.threads, false}; }

// The division's frame for the first remainder (0 when it takes the schoolbook).
uint64_t first_remainder_bytes(size_t na, size_t nb, unsigned threads, const tuning &tu) noexcept {
    if (na < nb) std::swap(na, nb);
    if (na == nb || nb <= 2) return 0;
    div_plan d;
    const status st = div_query(na, nb, residue_want::remainder, mul_limits{0, threads}, d, tu);
    return st.ok() ? d.frame_bytes : 0;
}

// The loop's takes above the pair: the top half's matrix with its HGCD or adjustment, an exact step, the terminal.
uint64_t hgcd_loop_bytes(const engine &g, size_t N, size_t finish) noexcept {
    const uint64_t terminal = limbs_bytes(core::gcd::small_work(std::min(N, finish), std::min(N, finish)));
    if (N <= finish) return terminal;
    const uint64_t outer_step = limbs_bytes(N + 1) + limbs_bytes(N) + limbs_bytes(core::div_school_work(N));
    const uint64_t body = matrix_bytes(matrix_limbs(N - N / 2)) +
                          std::max(g.node_bytes(0), g.adjust_bytes(g.outer_adj));
    return std::max({body, outer_step, terminal});
}

// GMP gcd_subdiv_step with s = 0 and the GCD hook: one subtraction and one division of the larger by the smaller.
// The new length, or 0 with the GCD's limbs in *gp, *gn.
size_t outer_step(const engine &g, limb *ap, limb *bp, size_t n, const limb **gp, size_t *gn) noexcept {
    size_t an = norm(ap, n), bn = norm(bp, n);
    if (!an || !bn) {
        *gp = an ? ap : bp, *gn = an | bn;
        return 0;
    }
    if (an == bn) {
        const int c = compare(ap, bp, an);
        if (!c) return *gp = ap, *gn = an, 0;
        if (c > 0) std::swap(ap, bp);
    } else if (an > bn) {
        std::swap(ap, bp), std::swap(an, bn);
    }
    SBN4_INVARIANT(!sub(bp, bp, bn, ap, an), "gcd: the larger minus the smaller");
    bn = norm(bp, bn);
    if (an == bn) {
        const int c = compare(ap, bp, an);
        if (!c) return *gp = ap, *gn = an, 0;
        if (c > 0) std::swap(ap, bp);
    } else if (an > bn) {
        std::swap(ap, bp), std::swap(an, bn);
    }
    if (an <= 2) {   // one or two limbs: the rest by the small GCD's short paths
        *gp = nullptr, *gn = 0;
        return std::max(an, bn);
    }
    frame_scope scope(g.e.stack);
    limb *q = g.e.stack.take<limb>(bn - an + 2), *r = g.e.stack.take<limb>(an);
    g.divide(q, r, bp, bn, ap, an);
    std::memcpy(bp, r, an * sizeof(limb));
    if (!norm(bp, an)) return *gp = ap, *gn = an, 0;
    return an;
}

size_t emit(limb *g, const limb *v, size_t n, size_t low) noexcept {
    if (!n) return 0;
    std::memset(g, 0, low * sizeof(limb));
    std::memmove(g + low, v, n * sizeof(limb));
    return low + n;
}

}  // namespace

static status quote(size_t na, size_t nb, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                    gcd_plan &out, const tuning &tu) noexcept {
    if (!na || !nb) return unsupported();
    gcd_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.leaf = uint16_t(leaf), p.finish = uint16_t(finish);
    p.method = uint8_t(m);
    if (m == gcd_method::small) {
        if (std::max(na, nb) > gcd_small_max && std::min(na, nb) > 2) return unsupported();
        p.frame_bytes = limbs_bytes(core::gcd::small_work(na, nb));
    } else {
        const outer_shape o = outer_of(na, nb);
        const mul_rule rule = rule_of(p, tu);
        // A query engine: its exec is never used.
        frame none;
        const exec ex{none};
        engine g(ex, rule, leaf, std::max<size_t>(o.top, 1));
        g.outer_adj = slot_of(o.N / 2, matrix_limbs(o.top), rule);
        const uint64_t first = o.qn ? limbs_bytes(o.qn + 1) + std::max(first_remainder_bytes(na, nb, p.threads, tu),
                                                                       limbs_bytes(core::div_school_work(o.N)))
                                    : 0;
        p.frame_bytes = 2 * limbs_bytes(o.N + 2) + std::max(first, hgcd_loop_bytes(g, o.N, finish));
        p.worker_stack_bytes = g.stack_need();
    }
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status gcd_query(size_t na, size_t nb, const mul_limits &lim, gcd_plan &p, const tuning &tu) noexcept {
    const bool small = std::max(na, nb) <= gcd_small_max || std::min(na, nb) <= 2;
    return quote(na, nb, small ? gcd_method::small : gcd_method::hgcd, gcd_leaf, gcd_finish, lim, p, tu);
}

status gcd_query_forced(size_t na, size_t nb, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                        gcd_plan &p, const tuning &tu) noexcept {
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote(na, nb, m, leaf, finish, lim, p, tu);
}

size_t gcd_execute(const gcd_plan &p, const exec &e, limb *g, const limb *a, const limb *b,
                   const tuning &tu) noexcept {
    size_t na = p.na, nb = p.nb;
    SBN4_REQUIRE(a[na - 1] && b[nb - 1], "gcd_execute: the queried lengths' top limbs nonzero");
    frame_scope scope(e.stack);
    // Common low zero limbs leave both operands' Bezout relation alone; they come back in g.
    size_t low = 0;
    while (low < std::min(na, nb) && !(a[low] | b[low])) ++low;
    a += low, b += low, na -= low, nb -= low;
    if (gcd_method(p.method) == gcd_method::small || std::min(na, nb) <= 2) {
        limb *work = e.stack.take<limb>(core::gcd::small_work(na, nb));
        const size_t n = core::gcd::gcd_small(g + low, a, na, b, nb, work);
        std::memset(g, 0, low * sizeof(limb));
        return n ? low + n : 0;
    }
    if (na < nb) std::swap(a, b), std::swap(na, nb);
    // The recursion's sizes and slots from the queried shape (the quote's): a smaller actual shape stays within them.
    const outer_shape o = outer_of(p.na, p.nb);
    const size_t N = nb;
    limb *A = e.stack.take<limb>(o.N + 2), *B = e.stack.take<limb>(o.N + 2);
    const mul_rule rule = rule_of(p, tu);
    engine eng(e, rule, p.leaf, std::max<size_t>(o.top, 1));
    eng.outer_adj = slot_of(o.N / 2, matrix_limbs(o.top), rule);
    std::memcpy(B, b, nb * sizeof(limb));
    if (na > nb) {   // the first remainder
        frame_scope first(e.stack);
        limb *q = e.stack.take<limb>(o.qn + 1);
        if (!fdiv_residue(e, q, A, a, na, b, nb, residue_want::remainder, tu).ok()) {
            limb *work = e.stack.take<limb>(core::div_school_work(nb));
            std::memcpy(A, a + (na - nb + 1), (nb - 1) * sizeof(limb));
            A[nb - 1] = 0;
            core::div_school(q, A, a, na - nb + 1, b, nb, work);
        }
        if (!norm(A, nb)) return emit(g, B, nb, low);
    } else {
        std::memcpy(A, a, na * sizeof(limb));
    }
    size_t n = N;
    while (n > p.finish) {
        if (std::min(norm(A, n), norm(B, n)) <= 2) break;
        const size_t pl = n / 2;
        size_t nn;
        {
            frame_scope body(e.stack);
            matrix M = new_matrix(e.stack, matrix_limbs(o.top));
            nn = eng.hgcd(A + pl, B + pl, n - pl, M, 0);
            if (nn) n = eng.adjust(M, pl + nn, A, B, pl, eng.outer_adj);
        }
        if (!nn) {
            const limb *gv;
            size_t gn;
            const size_t m = outer_step(eng, A, B, n, &gv, &gn);
            if (!m && gv) return emit(g, gv, gn, low);
            if (!m) break;
            n = m;
        }
    }
    const size_t an = norm(A, n), bn = norm(B, n);
    limb *work = e.stack.take<limb>(core::gcd::small_work(an, bn));
    const size_t gn = core::gcd::gcd_small(g + low, A, an, B, bn, work);
    std::memset(g, 0, low * sizeof(limb));
    return gn ? low + gn : 0;
}

status gcd_one(const exec &e, limb *g, size_t &gn, const limb *a, size_t na, const limb *b, size_t nb,
               const tuning &tu) noexcept {
    na = norm(a, na), nb = norm(b, nb);
    if (!na || !nb) {
        const limb *v = na ? a : b;
        gn = na | nb;
        if (gn) std::memcpy(g, v, gn * sizeof(limb));
        return ok_status();
    }
    if (std::max(na, nb) <= gcd_small_max || std::min(na, nb) <= 2) {
        limb work[2 * ((((64 * (gcd_small_max + 1) + 51) / 52) + 7) & ~size_t(7))];
        gn = core::gcd::gcd_small(g, a, na, b, nb, work);
        return ok_status();
    }
    gcd_plan p;
    const uint64_t room = e.stack.room(1);
    const status st = gcd_query(na, nb, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    if (!st.ok()) return st;
    gn = gcd_execute(p, e, g, a, b, tu);
    return ok_status();
}

}  // namespace sbn4::plan
