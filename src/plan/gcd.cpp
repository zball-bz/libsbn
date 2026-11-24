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

// The GCD on the products (plan/gcd.hpp, docs/design/gcd.md section 4): the control structure of GNU MP's mpn_hgcd,
// mpn_hgcd_appr, mpn_hgcd_reduce, hgcd_matrix_apply, mpn_hgcd_step, mpn_gcd_subdiv_step,
// mpn_hgcd_matrix_{adjust,update_q,mul,mul_1} and mpn_gcd (through libsbn v3, src/gcd/hgcd.cpp, leaf.cpp), on
// libsbn's kernels (core/gcd), products (mul_by_rule, dots on stored spectra) and division (plan/div.hpp), with
// libsbn's storage quotes (each depth's size bound, product slots).
// One translation unit in parts, included in this order at their places: plan/gcd_recursion.inc (matrices, levels, the
// dots and leaves on a team), plan/gcd_engine.inc (the HGCD engine), plan/gcd_ext.inc (the extended GCD),
// plan/gcd_jacobi.inc (the Jacobi symbol); here the limb helpers, the shapes and quotes, the GCD's loop and entries.
#include "common/machine.hpp"
#include "common/query_count.hpp"
#include "common/overlap.hpp"
#include "plan/gcd.hpp"
#include "plan/linear.hpp"
#include "plan/slot.hpp"
#include "core/div_school.hpp"
#include "core/div_short.hpp"
#include "core/gcd/rows.hpp"
#include "core/word.hpp"
#include "plan/div.hpp"
#include "plan/spectrum.hpp"
#include "common/algo.hpp"
#include <atomic>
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

#include "plan/gcd_recursion.inc"   // matrices, levels, the dots and leaves on a team

#include "plan/gcd_engine.inc"   // the HGCD engine

// ---- shapes, quotes ----

mul_rule rule_of(const gcd_plan &p, const tuning &tu) noexcept { return mul_rule{&tu, p.threads, false}; }

// The longer operand's first remainder: the division's frame (0 when it takes the schoolbook) or the schoolbook's work,
// whichever is more, and the quotient.
uint64_t first_remainder_bytes(size_t na, size_t nb, unsigned threads, const tuning &tu) noexcept {
    if (na < nb) std::swap(na, nb);
    if (na == nb) return 0;
    uint64_t d = 0;
    if (nb > 2) {
        div_plan p;
        if (div_query(na, nb, residue_want::remainder, mul_limits{0, threads}, p, tu).ok()) d = p.frame_bytes;
    }
    return limbs_bytes(na - nb + 2) + sbn4::algo::max(d, limbs_bytes(core::div_school_work(nb)));
}

// The first remainder of the longer by the shorter into r (nb limbs): fdiv_residue within the room, else the
// schoolbook (a short divisor: div_short).
void first_remainder(const exec &e, limb *r, const limb *a, size_t na, const limb *b, size_t nb,
                     const tuning &tu) noexcept {
    frame_scope scope(e.stack);
    limb *q = e.stack.take<limb>(na - nb + 2);   // a short divisor's quotient takes na limbs: at most na - nb + 2
    if (nb <= 2) {
        std::memset(r, 0, nb * sizeof(limb));
        core::div_short(q, r, a, na, 0, b, nb);
        return;
    }
    if (fdiv_residue(e, q, r, a, na, b, nb, residue_want::remainder, tu).ok()) return;
    limb *work = e.stack.take<limb>(core::div_school_work(nb));
    std::memcpy(r, a + (na - nb + 1), (nb - 1) * sizeof(limb));
    r[nb - 1] = 0;
    core::div_school(q, r, a, na - nb + 1, b, nb, work);
}

size_t emit(limb *g, const limb *v, size_t n, size_t low) noexcept {
    if (!n) return 0;
    std::memset(g, 0, low * sizeof(limb));
    std::memmove(g + low, v, n * sizeof(limb));
    return low + n;
}

// ---- the GCD's loop ----

struct gcd_found {
    const limb *g = nullptr;
    size_t gn = 0;
    void quotient(const limb *, size_t, unsigned) noexcept {}
    void found(const limb *gp, size_t n, int, const limb *, size_t) noexcept { g = gp, gn = n; }
};

// The loop on the pair A, B (N limbs, the engine's level 0) to the finish: the reduction of the top half (prefix
// n - n / 2) at its level, an exact step where it fails; the takes above the pair.
uint64_t gcd_loop_bytes(const engine &g, size_t N, size_t finish) noexcept {
    const uint64_t terminal = limbs_bytes(core::gcd::small_work(sbn4::algo::min(N, finish), sbn4::algo::min(N, finish)));
    if (N <= finish) return terminal;
    return sbn4::algo::max({g.outer_max(), engine::divide_bytes(N), terminal});
}

}  // namespace

static status quote_gcd(size_t na, size_t nb, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                        gcd_plan &out, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    if (!na || !nb) return unsupported();
    gcd_plan p{};
    p.na = na, p.nb = nb;
    p.threads = lim.threads ? lim.threads : 1;
    p.leaf = uint16_t(leaf), p.finish = uint16_t(finish);
    p.method = uint8_t(m), p.kind = uint8_t(gcd_kind::gcd);
    p.dot_min = uint16_t(sbn4::algo::min<size_t>(dot_min, 0xffff)), p.reduce_min = uint16_t(sbn4::algo::min<size_t>(reduce_min, 0xffff));
    if (m == gcd_method::small) {
        if (sbn4::algo::max(na, nb) > gcd_small_max && sbn4::algo::min(na, nb) > 2) return unsupported();
        p.frame_bytes = limbs_bytes(core::gcd::small_work(na, nb));
    } else {
        const size_t N = sbn4::algo::min(na, nb);
        status beyond = ok_status();   // an inner product past the L tier (mul_rule)
        mul_rule rule = rule_of(p, tu);
        rule.beyond = &beyond;
        frame none;
        const exec ex{none};   // a query's engine: its exec is never used
        const engine g(ex, rule, leaf, N, true, p.dot_min, p.reduce_min);
        p.frame_bytes = 2 * limbs_bytes(N + 2) +
                        sbn4::algo::max(first_remainder_bytes(na, nb, p.threads, tu), gcd_loop_bytes(g, N, finish));
        p.worker_stack_bytes = g.stack_need();
        if (!beyond.ok()) return beyond;
    }
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    out = p;
    return ok_status();
}

status gcd_query(size_t na, size_t nb, const mul_limits &lim, gcd_plan &p, const tuning &tu) noexcept {
    SBN4_COUNT_QUERY(gcd);
    const bool small = sbn4::algo::max(na, nb) < gcd_hgcd_min || sbn4::algo::min(na, nb) <= 2;
    return quote_gcd(na, nb, small ? gcd_method::small : gcd_method::hgcd,
                     gcd_default_leaf(na, nb, lim.threads), gcd_finish, lim, p, tu, gcd_dot_min, gcd_reduce_min);
}

status gcd_query_forced(size_t na, size_t nb, gcd_method m, size_t leaf, size_t finish, const mul_limits &lim,
                        gcd_plan &p, const tuning &tu, size_t dot_min, size_t reduce_min) noexcept {
    SBN4_COUNT_QUERY(gcd);
    if (leaf < 4 || finish < 8 || finish > gcd_small_max || leaf > 0xffff) return unsupported();
    return quote_gcd(na, nb, m, leaf, finish, lim, p, tu, dot_min, reduce_min);
}

// Contract 01: g (gr limbs), x (room max(nb, 1)) and y (max(na, 1)), when given, overlap neither a, b nor each other;
// a and b may overlap (both read only). The checked build's test (inline: unused in release builds).
inline bool gcd_apart(const limb *g, size_t gr, const signed_limbs *x, const signed_limbs *y, const limb *a, size_t na,
                      const limb *b, size_t nb) noexcept {
    const size_t xr = x ? sbn4::algo::max<size_t>(nb, 1) : 0, yr = y ? sbn4::algo::max<size_t>(na, 1) : 0;
    const limb *xp = x ? x->p : nullptr, *yp = y ? y->p : nullptr;
    return disjoint_limbs(g, gr, a, na) && disjoint_limbs(g, gr, b, nb) && disjoint_limbs(xp, xr, a, na) &&
           disjoint_limbs(xp, xr, b, nb) && disjoint_limbs(yp, yr, a, na) && disjoint_limbs(yp, yr, b, nb) &&
           disjoint_limbs(g, gr, xp, xr) && disjoint_limbs(g, gr, yp, yr) && disjoint_limbs(xp, xr, yp, yr);
}

size_t gcd_execute(const gcd_plan &p, const exec &e, limb *g, const limb *a, const limb *b,
                   const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    size_t na = p.na, nb = p.nb;
    SBN4_REQUIRE(a[na - 1] && b[nb - 1], "gcd_execute: the queried lengths' top limbs nonzero");
    SBN4_REQUIRE(gcd_apart(g, sbn4::algo::min(na, nb), nullptr, nullptr, a, na, b, nb), "gcd_execute: g overlaps neither input");
    frame_scope scope(e.stack);
    // Common low zero limbs: they come back in g.
    size_t low = 0;
    while (low < sbn4::algo::min(na, nb) && !(a[low] | b[low])) ++low;
    a += low, b += low, na -= low, nb -= low;
    if (gcd_method(p.method) == gcd_method::small || sbn4::algo::min(na, nb) <= 2) {
        limb *work = e.stack.take<limb>(core::gcd::small_work(na, nb));
        const size_t n = core::gcd::gcd_small(g + low, a, na, b, nb, work);
        std::memset(g, 0, low * sizeof(limb));
        return n ? low + n : 0;
    }
    if (na < nb) std::swap(a, b), std::swap(na, nb);
    // The recursion's sizes and slots from the queried shape (the quote's): a smaller actual shape stays within them.
    const size_t PN = sbn4::algo::min(p.na, p.nb);
    limb *A = e.stack.take<limb>(PN + 2), *B = e.stack.take<limb>(PN + 2);
    const mul_rule rule = rule_of(p, tu);
    const engine eng(e, rule, p.leaf, PN, true, p.dot_min, p.reduce_min);
    std::memcpy(B, b, nb * sizeof(limb));
    if (na > nb) {
        first_remainder(e, A, a, na, b, nb, tu);
        if (!norm(A, nb)) return emit(g, B, nb, low);
    } else {
        std::memcpy(A, a, na * sizeof(limb));
    }
    size_t n = nb;
    while (n > p.finish) {
        if (sbn4::algo::min(norm(A, n), norm(B, n)) <= 2) break;
        const size_t pl = n / 2;
        const unsigned k = eng.outer_depth(n, pl);
        size_t nn;
        {
            frame_scope body(e.stack);
            matrix M = new_matrix(e.stack, matrix_limbs(eng.lv[k + 1].n));
            nn = eng.reduce(A, B, n, pl, M, k, no_observer{});
            if (nn) n = nn;
        }
        if (!nn) {
            gcd_found f;
            const size_t m = eng.subdiv(A, B, n, 0, f);
            if (!m) return emit(g, f.g, f.gn, low);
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
    SBN4_REQUIRE(gcd_apart(g, na && nb ? sbn4::algo::min(na, nb) : sbn4::algo::max(na, nb), nullptr, nullptr, a, na, b, nb),
                 "gcd: g overlaps neither input");
    if (!na || !nb) {
        const limb *v = na ? a : b;
        gn = na | nb;
        if (gn) std::memcpy(g, v, gn * sizeof(limb));
        return ok_status();
    }
    if (sbn4::algo::max(na, nb) < gcd_hgcd_min || sbn4::algo::min(na, nb) <= 2) {   // (small_work: 0 at two limbs, else by the longer)
        limb work[2 * ((((64 * gcd_hgcd_min + 51) / 52) + 7) & ~size_t(7))];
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

#include "plan/gcd_ext.inc"   // the extended GCD

#include "plan/gcd_jacobi.inc"   // the Jacobi symbol

}  // namespace sbn4::plan
