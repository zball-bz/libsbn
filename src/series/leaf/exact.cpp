// SPDX-License-Identifier: LGPL-3.0-or-later
// The exact leaf batch (docs/design/bsplit.md 4.4): a batch's chain of one-term merges by the recipe's merge program on
// exact integers, the leaves directly (exact_part) or by finite differences (leaf/diff.hpp).
//
// A batch [a, b) is a chain of merges with one-term right children. Here every merge runs by the recipe's merge program
// (data: products of a left operand and a right one, summed, an operand added) on exact signed integers: no slots,
// routes, exponent alignment or trims per term, the leaves' constants once per batch, the powers of two kept inside
// the integers until the batch's end (strip_into). Any series_term (constants, linear factors, a(k)) and any merge
// program (common, hyper, binary: its scaled product as the leaf's operand times 2^stride) run here unchanged; a new
// constant or a larger program (Euler's gamma, bsplit.md 4.4) needs no new leaf code. The same exact integers as
// batch()'s (the gate's differential: series_tree::words 2 against 0).
#include "series/engine/internal.hpp"
#include "series/leaf/values.hpp"
#include "series/leaf/exact.hpp"
#include "series/leaf/diff.hpp"

namespace sbn4::series::engine {

// |the product's constant| as an exact integer (its powers of two included) into buf: limbs
uint64_t exact_constant(const struct product &x, limb *buf) noexcept {
    uint64_t n = constant_limbs(x, buf);
    sint v{buf, n, 0};
    sint_shl(v, twos_of(x));
    return v.n;
}
part_plan part_plan_of(const series_term &t, const struct product &X, const limb *cx, uint64_t cn, bool is_p,
                       uint64_t kmax) noexcept {
    part_plan pl{true, cn == 1 && cx[0] == 1, true};
    for (unsigned i = 0; i < X.nf; ++i) {
        const u128 v = u128(X.f[i].alpha) * kmax + (X.f[i].beta > 0 ? uint64_t(X.f[i].beta) : 0);
        if (v >> 64) pl.narrow = false;
    }
    if (is_p) {
        long double am = 0, kk = 1;
        for (unsigned i = 0; i <= t.a_degree; ++i, kk *= (long double)kmax) am += std::fabs((long double)t.a[i]) * kk;
        pl.small_a = am < 4.25e37L;   // 2^125
    }
    return pl;
}
// the leaf's part X at k, exact (its constant cx[0 .. cn), P: times a(k)): into r (room leaf_room); scratch: leaf_room
void exact_part(const series_term &t, const struct product &X, const limb *cx, uint64_t cn, const part_plan &pl,
                bool is_p, uint64_t k, sint &r, limb *scratch) noexcept {
    r.neg = (X.sign0 + X.sign1 * (k & 1)) & 1;
    bool started = false;   // r holds a value (else it is 1)
    auto times = [&](u128 w) {
        if (!started) {
            r.p[0] = limb(w), r.p[1] = limb(w >> 64), r.n = (w >> 64) ? 2 : 1;
            started = true;
            return;
        }
        times_u128(r.p, r.n, w, scratch);
    };
    // the factors' values grouped while their product fits 128 bits, each group one pass over r
    u128 g = 1;
    for (unsigned i = 0; i < X.nf; ++i) {
        const linear_factor &f = X.f[i];
        const u128 base = u128(f.alpha) * k;
        const u128 m = f.beta < 0 ? base - (u128(uint64_t(-(f.beta + 1))) + 1) : base + uint64_t(f.beta);
        for (uint32_t e = 0; e < f.power; ++e) {
            if (pl.narrow) {   // g < 2^64 and m < 2^64: no overflow
                if (g >> 64) times(g), g = m;
                else g *= m;
            } else {
                u128 gm;
                if (__builtin_mul_overflow(g, m, &gm)) times(g), g = m;
                else g = gm;
            }
        }
    }
    if (is_p) {
        // a(k) by Horner, signed: in 128 bits where it stays there, else on limbs (leaf_value's)
        __int128 a = 0;
        bool wide = false;
        if (pl.small_a)
            for (int i = int(t.a_degree); i >= 0; --i) a = a * __int128(k) + t.a[i];
        else
            for (int i = int(t.a_degree); i >= 0 && !wide; --i) {
                __int128 y;
                if (__builtin_mul_overflow(a, __int128(k), &y) || __builtin_add_overflow(y, __int128(t.a[i]), &a)) wide = true;
            }
        if (!wide) {
            if (!a) {
                r.n = 0, r.neg = 0;
                return;
            }
            if (a < 0) r.neg ^= 1;
            const u128 am = u128(a < 0 ? -a : a);
            u128 gm;
            if (!(g >> 64) && !(am >> 64)) g *= am;
            else if (!__builtin_mul_overflow(g, am, &gm)) g = gm;
            else times(g), g = am;
        } else {
            if (g != 1) times(g);
            g = 1;
            limb A[max_a_degree + 3];
            uint64_t an = 0;
            bool aneg = false;
            for (int i = int(t.a_degree); i >= 0; --i) {
                if (an) {   // A *= k, inline (a few limbs)
                    limb c = 0;
                    for (uint64_t i2 = 0; i2 < an; ++i2) {
                        const u128 p = u128(A[i2]) * k + c;
                        A[i2] = limb(p), c = limb(p >> 64);
                    }
                    if (c) A[an++] = c;
                }
                const int64_t ci = t.a[i];
                const limb m = ci < 0 ? limb(-(ci + 1)) + 1 : limb(ci);
                const bool s = ci < 0;
                if (!m) continue;
                if (!an) A[an++] = m, aneg = s;
                else if (aneg == s) {
                    if (core::add_1(A, an, m)) A[an++] = 1;
                } else if (an > 1 || A[0] >= m) {
                    core::sub_1(A, an, m);
                    while (an && !A[an - 1]) --an;
                } else
                    A[0] = m - A[0], aneg = s;
            }
            if (!an) {
                r.n = 0, r.neg = 0;
                return;
            }
            if (aneg) r.neg ^= 1;
            if (!started) {
                for (uint64_t i = 0; i < an; ++i) r.p[i] = A[i];
                r.n = an, started = true;
            } else {
                for (uint64_t i = 0; i < r.n; ++i) scratch[i] = r.p[i];
                if (r.n >= an) core::mul_basecase(r.p, scratch, r.n, A, an);
                else core::mul_basecase(r.p, A, an, scratch, r.n);
                r.n += an;
                while (r.n > 1 && !r.p[r.n - 1]) --r.n;
            }
        }
    }
    if (g != 1 || !started) times(g);
    if (!pl.unit) {   // times the constant
        if (cn == 1) times_u128(r.p, r.n, cx[0], scratch);
        else {
            for (uint64_t i = 0; i < r.n; ++i) scratch[i] = r.p[i];
            if (r.n >= cn) core::mul_basecase(r.p, scratch, r.n, cx, cn);
            else core::mul_basecase(r.p, cx, cn, scratch, r.n);
            r.n += cn;
            while (r.n > 1 && !r.p[r.n - 1]) --r.n;
        }
    }
    sint_trim(r);
}
// The batch [a, b) exactly (level::exact; work: the level's working limbs per part, the integers with their powers of
// two). The frame's takes: the account's too (the same at every node of the level).
void exact_batch(ctx &c, const uint64_t *work, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept {
    const series_term &t = c.F.term;
    const merge_program &pg = c.prog;
    const bool common = c.F.kind == recipe::common;
    const unsigned full = common ? need_t | need_d | need_u : need_t | need_d;
    const uint64_t lr = leaf_room(c.F), wmax = std::max({work[0], work[1], work[2]});
    const auto mk = c.save();
    limb *acc[2][3], *lf[4], *cst[3], *scr = c.take(std::max(wmax, lr) + 4);
    for (auto &v : acc)
        for (unsigned x = 0; x < 3; ++x) v[x] = c.take(work[x] + 2);
    for (limb *&p : lf) p = c.take(lr + (t.stride ? uint64_t(t.stride) / 64 + 2 : 0));
    for (limb *&p : cst) p = c.take(lr);
    if (!c.e) {
        c.restore(mk);
        return;
    }
    sint A[2][3];
    for (unsigned s = 0; s < 2; ++s)
        for (unsigned x = 0; x < 3; ++x) A[s][x] = sint{acc[s][x], 0, 0};
    // The chain by the merge program, one instance per leaf type (R: the leaf's T, D, U and the scaled operand) and per
    // recipe (the program a constant there: its loops and branches folded; any other program by the same code at run
    // time)
    unsigned cur = 0;
    auto chain_of = [&](const merge_program &pg, auto *R, auto &&leaf_at) {
        leaf_at(a);
        for (unsigned x = 0; x < 3; ++x) sint_copy(A[0][x], R[x]);
        for (uint64_t k = a + 1; k < b; ++k) {
            leaf_at(k);
            bool scaled = false;   // R[3] = the scaled operand's 2^stride times (binary: one-term right children)
            const unsigned mask = k + 1 == b ? need : full;
            sint *L = A[cur], *O = A[cur ^ 1];
            for (unsigned x = 0; x < 3; ++x) {
                if (!(mask >> x & 1)) continue;
                const merge_output &o = pg.out[x];
                sint &r = O[x];
                bool first = true;
                for (int8_t q : o.prod) {
                    if (q < 0) continue;
                    const merge_product &mp = pg.prod[q];
                    const sint &l = L[unsigned(mp.a)];
                    const auto *rr = &R[unsigned(mp.b) - 3];
                    if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(rr)>>, sint>) {
                        if (mp.scaled) {
                            if (!scaled) sint_copy(R[3], *rr), sint_shl(R[3], t.stride), scaled = true;
                            rr = &R[3];
                        }
                    }
                    if (first) sint_mul(r, l, *rr), first = false;
                    else sint_addmul(r, l, *rr);
                }
                if (o.plus != operand::none) {
                    const unsigned pi = unsigned(o.plus);
                    if (pi < 3) {
                        if (first) sint_copy(r, L[pi]), first = false;
                        else sint_add(r, L[pi]);
                    } else {
                        if (first) sint_copy(r, R[pi - 3]), first = false;
                        else sint_add(r, R[pi - 3]);
                    }
                }
                if (first) r.n = 0, r.neg = 0;   // (an output without terms: U = 1 of hyper and binary, unused)
                SBN4_CHECKED_INVARIANT(r.n + 2 <= work[x], "series: an exact batch in its work");
            }
            cur ^= 1;
        }
    };
    auto chain_k = [&](auto kc, auto *R, auto &&leaf_at) {   // recipe K's program at compile time
        constexpr recipe K = decltype(kc)::value;
        leaf_at(a);
        for (unsigned x = 0; x < 3; ++x) sint_copy(A[0][x], R[x]);
        for (uint64_t k = a + 1; k < b; ++k) {
            leaf_at(k);
            const unsigned mask = k + 1 == b ? need : full;
            sint *L = A[cur], *O = A[cur ^ 1];
            if (mask & 1) exact_out<K, 0>(O, L, R);
            if (mask & 2) exact_out<K, 1>(O, L, R);
            if constexpr (K == recipe::common)
                if (mask & 4) exact_out<K, 2>(O, L, R);
            for (unsigned x = 0; x < 3; ++x)   // (the passes write up to n + 2 limbs: the level's bound holds them)
                SBN4_CHECKED_INVARIANT(!(mask >> x & 1) || O[x].n + 2 <= work[x], "series: an exact batch in its work");
            cur ^= 1;
        }
    };
    // the word instance with groups: each step's right child the longest run of terms whose node stays a word
    auto chain_grouped = [&](auto kc, wint *W, auto &&leaf_at) {
        constexpr recipe K = decltype(kc)::value;
        wint G[3], X[3];
        uint64_t k = a;
        bool started = false, pending = false;   // pending: X, the term that ended the last group, starts the next
        while (k < b || pending) {
            if (pending) {
                for (unsigned x = 0; x < 3; ++x) G[x] = X[x];
                pending = false;
            } else {
                leaf_at(k++);
                for (unsigned x = 0; x < 3; ++x) G[x] = W[x];
            }
            while (k < b) {
                leaf_at(k++);
                for (unsigned x = 0; x < 3; ++x) X[x] = W[x];
                if (!word_group<K>(G, X)) {
                    pending = true;
                    break;
                }
            }
            if (!started) {
                for (unsigned x = 0; x < 3; ++x) sint_copy(A[0][x], G[x]);
                started = true;
                continue;
            }
            const unsigned mask = k == b && !pending ? need : full;
            sint *L = A[cur], *O = A[cur ^ 1];
            if (mask & 1) exact_out<K, 0>(O, L, G);
            if (mask & 2) exact_out<K, 1>(O, L, G);
            if constexpr (K == recipe::common)
                if (mask & 4) exact_out<K, 2>(O, L, G);
            for (unsigned x = 0; x < 3; ++x)
                SBN4_CHECKED_INVARIANT(!(mask >> x & 1) || O[x].n + 2 <= work[x], "series: an exact batch in its work");
            cur ^= 1;
        }
    };
    auto chain = [&](auto *R, auto &&leaf_at) {
        if constexpr (std::is_same_v<std::remove_pointer_t<decltype(R)>, wint>)
            if (c.opt.words >= 3) switch (c.F.kind) {   // (switch 3: groups, measured before they become 2's)
                    case recipe::common: return chain_grouped(std::integral_constant<recipe, recipe::common>{}, R, leaf_at);
                    case recipe::hyper: return chain_grouped(std::integral_constant<recipe, recipe::hyper>{}, R, leaf_at);
                    default: break;
                }
        switch (c.F.kind) {
            case recipe::common: return chain_k(std::integral_constant<recipe, recipe::common>{}, R, leaf_at);
            case recipe::hyper: return chain_k(std::integral_constant<recipe, recipe::hyper>{}, R, leaf_at);
            default: return chain_of(pg, R, leaf_at);
        }
    };
    // every part of the batch a word (at its last k, the parts' bound; no binary scale): the word instance
    if (c.F.kind != recipe::binary && words_fit(c, b)) {
        wint W[4] = {};
        word_leaf w{};
        diff_gen *const g = c.gen && c.gen->parts == (common ? 7u : 3u) ? c.gen : nullptr;   // (every part's table)
        chain(W, [&](uint64_t k) {
            if (g && !(t.first.present && k == t.begin)) {
                const unsigned l = diff_lane(c, *g, k);
                W[0] = diff_word(g->p[0], l, k), W[1] = diff_word(g->p[1], l, k);
                W[2] = common ? diff_word(g->p[2], l, k) : wint{1, 0};
                return;
            }
            SBN4_INVARIANT(leaf_words(c.F, k, w), "series: an exact batch's word leaf");
            W[0] = wint{w.t, w.tn}, W[1] = wint{w.d, w.dn}, W[2] = common ? wint{w.u, w.un} : wint{1, 0};
        });
    } else {
        uint64_t cn[3] = {0, 0, 0};
        const struct product *X[3] = {&t.P, &t.Q, &t.R};
        part_plan pl[3]{};
        diff_gen *const g = c.gen;
        for (unsigned x = 0; x < 3; ++x)   // (the direct parts')
            if ((x < 2 || common) && !(g && g->parts >> x & 1))
                cn[x] = exact_constant(*X[x], cst[x]), pl[x] = part_plan_of(t, *X[x], cst[x], cn[x], x == 0, b - 1);
        sint R[4];
        for (unsigned x = 0; x < 4; ++x) R[x] = sint{lf[x], 0, 0};
        chain(R, [&](uint64_t k) {   // R[0..2] = T, D, U of the leaf at k
            if (t.first.present && k == t.begin) {
                R[0].p[0] = t.first.t, R[0].n = t.first.t ? 1 : 0, R[0].neg = t.first.t ? t.first.t_negative : 0;
                R[1].p[0] = t.first.d, R[1].n = 1, R[1].neg = 0;
                R[2].p[0] = t.first.u, R[2].n = 1, R[2].neg = 0;
                return;
            }
            if (g) {   // the parts with tables by differences, the rest directly
                const unsigned l = diff_lane(c, *g, k);
                for (unsigned x = 0; x < (common ? 3u : 2u); ++x)
                    if (g->parts >> x & 1) diff_out(g->p[x], l, k, R[x]);
                    else exact_part(t, *X[x], cst[x], cn[x], pl[x], x == 0, k, R[x], scr);
                if (!common) R[2].p[0] = 1, R[2].n = 1, R[2].neg = 0;
                return;
            }
            exact_part(t, t.P, cst[0], cn[0], pl[0], true, k, R[0], scr);
            exact_part(t, t.Q, cst[1], cn[1], pl[1], false, k, R[1], scr);
            if (common) exact_part(t, t.R, cst[2], cn[2], pl[2], false, k, R[2], scr);
            else R[2].p[0] = 1, R[2].n = 1, R[2].neg = 0;
        });
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1) {
            if (x == 2 && !common) outs[x]->p[0] = 1, outs[x]->n = 1, outs[x]->e2 = 0, outs[x]->neg = 0;
            else strip_into(*outs[x], A[cur][x].p, A[cur][x].n, A[cur][x].neg);
        }
    c.restore(mk);
}

}  // namespace sbn4::series::engine
