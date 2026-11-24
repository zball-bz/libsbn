// SPDX-License-Identifier: LGPL-3.0-or-later
// Merges: the recipe's merge program on node values, by its products or on one transform (shared spectra, dots), and
// the hyper merge's shared operand.
#include "common/algo.hpp"
#include "series/engine/internal.hpp"

namespace sbn4::series::engine {

// the operand's value in a merge
const value &operand_value(const node_value &L, const node_value &R, operand o) noexcept {
    switch (o) {
        case operand::lt: return L.t;
        case operand::ld: return L.d;
        case operand::lu: return L.u;
        case operand::rt: return R.t;
        case operand::rd: return R.d;
        default: return R.u;
    }
}

// r = r + y aligned by the exponents, in r's room (the sum's: max(r, y shifted onto the lower exponent) + 2 limbs, as
// add's); y a temporary whose room holds y.n + 1 limbs, shifted in place (destroyed). A merge's sum without a second
// temporary (bsplit.md 4.2's lifetimes: one product straight into the output, the other added into it). The shifts in
// place on the caller; the sum or difference on e's team (plan/linear.hpp).
void add_into(value &r, value &y, const exec *e) noexcept {
    if (!y.n) return;
    if (!r.n) {
        copy(r, y);
        return;
    }
    if (r.e2 > y.e2) {   // r up onto y's exponent: r[sw ..) = r << sb, from the top down; r[0 .. sw) = 0
        const uint64_t s = uint64_t(r.e2 - y.e2), sw = s / 64, sb = s % 64, n = r.n;
        if (!sw && sb) {
            r.p[n] = e ? plan::exec_lshift_inplace_on(*e, r.p, n, unsigned(sb)) : [&]() {
                const limb hi = r.p[n - 1] >> (64 - sb);
                for (uint64_t i = n; i-- > 1;) r.p[i] = r.p[i] << sb | r.p[i - 1] >> (64 - sb);
                r.p[0] <<= sb;
                return hi;
            }();
        } else if (sb) {
            r.p[n + sw] = r.p[n - 1] >> (64 - sb);
            for (uint64_t i = n; i-- > 1;) r.p[i + sw] = r.p[i] << sb | r.p[i - 1] >> (64 - sb);
            r.p[sw] = r.p[0] << sb;
        } else if (sw)
            std::memmove(r.p + sw, r.p, n * 8);
        if (sw) {
            if (e && sw >= exec_copy_min) exec_zero(*e, r.p, sw);
            else std::memset(r.p, 0, sw * 8);
        }
        r.n = n + sw + (sb ? 1 : 0), r.e2 = y.e2;
        while (r.n && !r.p[r.n - 1]) --r.n;
    }
    // y onto r's exponent: at word sw, its bits shifted in place
    const uint64_t s = uint64_t(y.e2 - r.e2), sw = s / 64, sb = s % 64;
    uint64_t yn = y.n;
    if (sb) {
        if (e && yn >= exec_copy_min) {
            const limb hi = plan::exec_lshift_inplace_on(*e, y.p, yn, unsigned(sb));
            y.p[yn++] = hi;
        } else {
            limb c = 0;
            for (uint64_t i = 0; i < yn; ++i) {
                const limb v = y.p[i];
                y.p[i] = v << sb | c;
                c = v >> (64 - sb);
            }
            y.p[yn++] = c;
        }
    }
    while (yn && !y.p[yn - 1]) --yn;
    const uint64_t m = sbn4::algo::max(r.n, sw + yn);
    if (m > r.n) {
        if (e && m - r.n >= exec_copy_min) exec_zero(*e, r.p + r.n, m - r.n);
        else std::memset(r.p + r.n, 0, (m - r.n) * 8);
    }
    if (r.neg == y.neg) {
        const limb c = e ? plan::exec_add_on(*e, r.p + sw, m - sw, y.p, yn) : add_short(r.p + sw, m - sw, y.p, yn);
        r.p[m] = c;
        r.n = m + 1;
    } else {   // |r| - |y| B^sw; below zero: its magnitude, y's sign
        const limb b = e ? plan::exec_sub_on(*e, r.p + sw, m - sw, y.p, yn) : sub_short(r.p + sw, m - sw, y.p, yn);
        if (b) {
            if (e) plan::exec_complement_on(*e, r.p, r.p, m);
            else
                for (uint64_t i = 0; i < m; ++i) r.p[i] = ~r.p[i];
            core::add_1(r.p, m, 1);
            r.neg = y.neg;
        }
        r.n = m;
    }
    trim(r);
}

// ---- A hyper merge's shared operand (2026-11-03, bench/runs/2026-11-03_e) ----
// A product of the merge on the shared transform: its fresh side (transformed in its application, or for a dot's
// side forwarded there), its stored side (forwarded once, read by every product that names it).
struct fused_product {
    operand fresh, stored;
    uint8_t scaled;
    uint64_t shift;   // a dot's: the fresh side's left shift (bits) onto the other product's exponent
    int64_t e2;       // the product's exponent of two
    uint32_t neg;
};
// The merge on one transform where the route runs it (true), else false (the caller runs the products).
bool merge_fused(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
                 node_value &out) noexcept {
    const uint64_t len_r = b - mid;
    if (c.route == merge_route::products || c.route == merge_route::automatic) return false;   // measured: below
    const merge_program &m = c.prog;
    bool needed[4] = {};
    for (unsigned x = 0; x < 3; ++x)
        if (need >> x & 1)
            for (int8_t q : m.out[x].prod)
                if (q >= 0) needed[q] = true;
    unsigned uses[6] = {};
    for (unsigned q = 0; q < m.nprod; ++q)
        if (needed[q]) ++uses[unsigned(m.prod[q].a)], ++uses[unsigned(m.prod[q].b)];
    fused_product fp[4]{};
    bool stored[6] = {}, shared = false, dot = false;
    for (unsigned q = 0; q < m.nprod; ++q) {
        if (!needed[q]) continue;
        const merge_product &mp = m.prod[q];
        const operand st = uses[unsigned(mp.b)] >= 2 ? mp.b : uses[unsigned(mp.a)] >= 2 ? mp.a : mp.b;
        fp[q] = {st == mp.b ? mp.a : mp.b, st, mp.scaled, 0, 0, 0};
        stored[unsigned(st)] = true;
        shared = shared || uses[unsigned(st)] >= 2;
    }
    for (unsigned x = 0; x < 3; ++x)
        if ((need >> x & 1) && m.out[x].prod[1] >= 0) dot = true;
    if (!shared && !dot) return false;
    // a deterministic first look (a function of the range only): fresh and stored sides each at most the node's terms
    // times a leaf's bits; far below series_pq16_min the merge runs its products without the exact bounds' sweeps
    if (2 * (b - a) * c.term_bits(b) / 64 + 64 < series_pq16_min) return false;
    auto val = [&](operand o) -> const value & { return operand_value(L, R, o); };
    if (c.e)
        for (unsigned q = 0; q < m.nprod; ++q)
            if (needed[q] && (!val(fp[q].fresh).n || !val(fp[q].stored).n)) return false;   // a zero: the products
    // exponents, signs and the dots' shifts (accounting: a fresh side may grow by its stored side's limbs)
    const int64_t scale = int64_t(c.F.term.stride) * int64_t(len_r);
    for (unsigned q = 0; q < m.nprod; ++q)
        if (needed[q]) {
            fp[q].e2 = val(fp[q].fresh).e2 + val(fp[q].stored).e2 + (fp[q].scaled ? scale : 0);
            fp[q].neg = val(fp[q].fresh).neg ^ val(fp[q].stored).neg;
        }
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1) || m.out[x].prod[1] < 0) continue;
        fused_product &p0 = fp[m.out[x].prod[0]], &p1 = fp[m.out[x].prod[1]];
        const int64_t lo = sbn4::algo::min(p0.e2, p1.e2);
        p0.shift = uint64_t(p0.e2 - lo), p1.shift = uint64_t(p1.e2 - lo);
    }
    // The transform's sizes from the plan-time bounds only (the same in the account and the run): an operand of part x
    // of its child's range has at most series_bits - series_twos mantissa bits (series_twos exact for D and U, 0 for
    // T); a dot's fresh side shifted onto the other product's exponent at most bits(f0) + max(0, E0 - E1 - e_lo(f1))
    // bits (E: the stored side's exact exponent and the scale; the fresh exponents are at least e_lo).
    auto range_of = [&](operand o, uint64_t &x, uint64_t &y, part &pt) {
        const unsigned i = unsigned(o);
        x = i < 3 ? a : mid, y = i < 3 ? mid : b, pt = part(i % 3);
    };
    uint64_t bits_cache[6], twos_cache[6];
    bool cached[6] = {};
    auto fill = [&](operand o) {
        const unsigned i = unsigned(o);
        if (cached[i]) return;
        uint64_t x, y;
        part pt;
        range_of(o, x, y, pt);
        bits_cache[i] = series_bits(c.F, pt, x, y, c.memo), twos_cache[i] = series_twos(c.F, pt, x, y, c.memo), cached[i] = true;
    };
    auto bits_of = [&](operand o) { fill(o); return bits_cache[unsigned(o)]; };
    auto twos_of_op = [&](operand o) { fill(o); return twos_cache[unsigned(o)]; };
    auto exact_twos = [&](operand o) { return unsigned(o) % 3 != 0; };   // D and U
    uint64_t A = 0, Bn = 0, fb[4] = {}, sb[4] = {};   // per product: its fresh and stored sides' bounds (limbs)
    for (unsigned q = 0; q < m.nprod; ++q) {
        if (!needed[q]) continue;
        uint64_t fbits = bits_of(fp[q].fresh) - twos_of_op(fp[q].fresh);
        for (unsigned x = 0; x < 3; ++x) {
            const merge_output &mo = m.out[x];
            if (!(need >> x & 1) || mo.prod[1] < 0) continue;
            const int other = mo.prod[0] == int8_t(q) ? mo.prod[1] : mo.prod[1] == int8_t(q) ? mo.prod[0] : -1;
            if (other < 0) continue;
            const fused_product &o = fp[other];
            if (!exact_twos(fp[q].stored) || !exact_twos(o.stored)) return false;   // not a shape of the programs
            const int64_t E0 = int64_t(twos_of_op(fp[q].stored)) + (fp[q].scaled ? scale : 0);
            const int64_t E1 = int64_t(twos_of_op(o.stored)) + (o.scaled ? scale : 0) + int64_t(twos_of_op(o.fresh));
            fbits = bits_of(fp[q].fresh) + uint64_t(sbn4::algo::max<int64_t>(0, E0 - E1));
        }
        fb[q] = fbits / 64 + 2, sb[q] = (bits_of(fp[q].stored) - twos_of_op(fp[q].stored)) / 64 + 1;
        A = sbn4::algo::max(A, fb[q] + 1);   // + the dot's spare limb
        Bn = sbn4::algo::max(Bn, sb[q]);
    }
    if (c.e)   // the run's operands within the bounds
        for (unsigned q = 0; q < m.nprod; ++q)
            if (needed[q]) {
                SBN4_INVARIANT(val(fp[q].fresh).n + (fp[q].shift + 63) / 64 + 1 < A + 1 && val(fp[q].stored).n <= Bn,
                               "series: a merge's operands within their plan-time bounds");
            }
    const uint64_t ring = A + Bn;
    merge_route route = c.route;   // a forced route: the transform it names wherever a merge runs one at all
    if (ring < series_pq16_min || route == merge_route::automatic) route = merge_route::products;
    if (route == merge_route::products) return false;
    // PQ16's dots and applications are run (the GCD's dots) to rings of series_pq16_max limbs: no larger even forced
    if (route == merge_route::pq16 && ring > series_pq16_max) return false;
    const uint64_t rn = A + Bn + 1;   // a dot's result: the sum's carry inside
    const auto mk = c.save();
    value *outs[3] = {&out.t, &out.d, &out.u};
    // the fresh sides of the dots: shifted, one complemented where the products' signs differ (over A limbs)
    auto fresh_side = [&](unsigned q, uint64_t width, bool complement) -> limb * {
        limb *t = c.take(width);
        if (!c.e) return t;
        shifted_copy(t, width, val(fp[q].fresh), fp[q].shift);
        if (complement)
            for (uint64_t i = 0; i < A; ++i) t[i] = ~t[i];
        return t;
    };
    // after a dot: the complemented pair's correction r += b1 - b1 B^A, then the sign
    auto finish_dot = [&](unsigned x, limb *r, bool opposite) {
        const fused_product &p0 = fp[m.out[x].prod[0]], &p1 = fp[m.out[x].prod[1]];
        uint32_t neg = p0.neg;
        if (opposite) {
            const value &b1 = val(p1.stored);
            const limb cy = core::add_n(r, r, b1.p, b1.n);
            if (cy) core::add_1(r + b1.n, rn - b1.n, cy);
            const limb bw = core::sub_n(r + A, r + A, b1.p, b1.n);
            const bool below = bw && rn > A + b1.n ? core::sub_1(r + A + b1.n, rn - A - b1.n, bw) : bw != 0;
            if (below) {   // |p0| < |p1|: the magnitude -r mod B^rn, the second product's sign
                for (uint64_t i = 0; i < rn; ++i) r[i] = ~r[i];
                core::add_1(r, rn, 1);
                neg = p1.neg;
            }
        }
        store_result(*outs[x], r, rn, sbn4::algo::min(p0.e2, p1.e2), neg);
    };
    if (route == merge_route::pq16) {
        spectrum_plan p{};
        const spectrum_use use{A, Bn, spectrum_mode::linear};
        if (!(dot ? plan::spectrum_query_dot(A, Bn, p) : plan::spectrum_query(ring, &use, 1, p)).ok()) {
            c.restore(mk);
            return false;
        }
        for (unsigned q = 0; q < m.nprod; ++q) {   // every application on this shape, directly
            if (!needed[q]) continue;
            uint64_t deficit = 0;
            const spectrum_use u{fb[q], sb[q], spectrum_mode::linear};   // the bounds: the same in the account
            if (!plan::spectrum_admits(plan::spectrum_shape(p), u, deficit) || deficit) {
                c.restore(mk);
                return false;
            }
        }
        const void *tables = nullptr;
        if (c.e) tables = plan::spectrum_tables(p, c.e->stack);
        else c.take((p.table_bytes + 7) / 8);
        void *spec[6] = {};
        for (unsigned o = 0; o < 6; ++o) {
            if (!stored[o]) continue;
            spec[o] = c.take((p.spectrum_bytes + 7) / 8);
            if (c.e) plan::spectrum_forward(p, tables, *c.e, spec[o], val(operand(o)).p, val(operand(o)).n);
            else c.need_scratch(p.forward_bytes);
        }
        for (unsigned x = 0; x < 3; ++x) {
            if (!(need >> x & 1)) continue;
            const merge_output &mo = m.out[x];
            if (mo.prod[1] >= 0) {   // a dot: both fresh sides forwarded too (consumed by it)
                const unsigned q0 = unsigned(mo.prod[0]), q1 = unsigned(mo.prod[1]);
                const bool opposite = fp[q0].neg != fp[q1].neg;
                const auto mk2 = c.save();
                limb *a0 = fresh_side(q0, A, false), *a1 = fresh_side(q1, A, opposite);
                void *s0 = c.take((p.spectrum_bytes + 7) / 8), *s1 = c.take((p.spectrum_bytes + 7) / 8);
                limb *r = c.take(rn);
                if (c.e) {
                    plan::spectrum_forward(p, tables, *c.e, s0, a0, A);
                    plan::spectrum_forward(p, tables, *c.e, s1, a1, A);
                    plan::spectrum_dot(p, tables, *c.e, r, rn, s0, spec[unsigned(fp[q0].stored)], s1,
                                       spec[unsigned(fp[q1].stored)], sbn4::algo::min(A, Bn), true);
                    finish_dot(x, r, opposite);
                } else
                    c.need_scratch(sbn4::algo::max(p.forward_bytes, plan::spectrum_dot_bytes(p, true)));
                c.restore(mk2);
                continue;
            }
            const unsigned q = unsigned(mo.prod[0]);
            const value &f = val(fp[q].fresh), &st = val(fp[q].stored);
            if (mo.plus == operand::none) {   // one product: straight into the output
                value &r = *outs[x];
                if (c.e) {
                    plan::spectrum_apply(p, tables, *c.e, r.p, f.p, f.n, spec[unsigned(fp[q].stored)], st.p, st.n,
                                         spectrum_mode::linear);
                    r.n = f.n + st.n, r.e2 = fp[q].e2, r.neg = fp[q].neg;
                    trim(r);
                } else {
                    c.need_scratch(p.apply_bytes);
                    r.n = f.n + st.n;
                }
                continue;
            }
            // a product plus an operand (hyper's T)
            const auto mk2 = c.save();
            value t{};
            t.p = c.take(f.n + st.n + 1);
            if (c.e) {
                plan::spectrum_apply(p, tables, *c.e, t.p, f.p, f.n, spec[unsigned(fp[q].stored)], st.p, st.n,
                                     spectrum_mode::linear);
                t.n = f.n + st.n, t.e2 = fp[q].e2, t.neg = fp[q].neg;
                trim(t);
                add(*outs[x], t, val(mo.plus));
            } else
                c.need_scratch(p.apply_bytes), outs[x]->n = sbn4::algo::max(f.n + st.n, val(mo.plus).n) + 2;
            c.restore(mk2);
        }
        c.restore(mk);
        return true;
    }
    // NTT48: one Flat two-term plan of fresh sides of A + 1 limbs (a dot's carry) and stored sides of Bn
    ntt48_plan q{};
    {
        const unsigned w = sbn4::algo::min(c.width, 8u);
        uint64_t best = UINT64_MAX;
        for (unsigned np = 4; np <= 10; ++np) {
            ntt48_plan t{};
            if (!plan::ntt48_query_mac(A + 1, Bn, np, t, w).ok()) continue;
            const uint64_t cost = plan::ntt48_flat_cost(t, w);
            if (cost < best) best = cost, q = t;
        }
        if (best == UINT64_MAX) {
            c.restore(mk);
            return false;
        }
    }
    const team_view tv = c.e ? team_part(c.e->team, 0, sbn4::algo::min<unsigned>(q.width > 1 ? q.width : 1,
                                                                            c.e->team.t ? c.e->team.width : 1))
                             : team_view{};
    const void *tables = nullptr;
    {
        limb *tb = c.take((q.table_bytes + 7) / 8);
        if (c.e) {
            frame tf(tb, q.table_bytes);
            tables = plan::ntt48_prepare(q, tf, tv);
        }
    }
    void *work = nullptr;
    if (c.e) work = c.e->stack.take(q.work_bytes, sbn4::algo::max<uint64_t>(q.work_alignment, 64));
    else c.at += q.work_bytes + sbn4::algo::max<uint64_t>(q.work_alignment, 64), c.peak = sbn4::algo::max(c.peak, c.at);
    const uint64_t qa = q.an, qb = q.bn;   // A + 1, Bn
    void *spec[6] = {};
    {
        void *st[4];
        const limb *src[4];
        unsigned count = 0;
        const auto mk2 = c.save();
        for (unsigned o = 0; o < 6; ++o) {
            if (!stored[o]) continue;
            spec[o] = c.take((plan::ntt48_spectrum_bytes(q) + 7) / 8);
            st[count] = spec[o];
            limb *pad = c.take(qb);   // the stored side at the plan's bn limbs
            if (c.e) {
                std::memset(pad, 0, qb * 8);
                std::memcpy(pad, val(operand(o)).p, val(operand(o)).n * 8);
            }
            src[count++] = pad;
        }
        if (c.e) plan::ntt48_forward_n(q, tables, st, src, count, work, tv);
        // the padded copies are dead now, but the spectra above them are not: keep the takes (LIFO frame)
        (void)mk2;
    }
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &mo = m.out[x];
        const auto mk2 = c.save();
        limb *r = c.take(sbn4::algo::max(rn, qa + qb));
        if (mo.prod[1] >= 0) {
            const unsigned q0 = unsigned(mo.prod[0]), q1 = unsigned(mo.prod[1]);
            const bool opposite = fp[q0].neg != fp[q1].neg;
            limb *a0 = fresh_side(q0, qa, false), *a1 = fresh_side(q1, qa, opposite);
            if (c.e) {
                plan::ntt48_mac(q, tables, r, a0, spec[unsigned(fp[q0].stored)], a1, spec[unsigned(fp[q1].stored)], work, tv);
                if (rn > qa + qb) std::memset(r + qa + qb, 0, (rn - qa - qb) * 8);
                finish_dot(x, r, opposite);
            }
        } else {
            const unsigned qq = unsigned(mo.prod[0]);
            limb *a = c.take(qa);
            if (c.e) {
                std::memset(a, 0, qa * 8);
                std::memcpy(a, val(fp[qq].fresh).p, val(fp[qq].fresh).n * 8);
                plan::ntt48_apply(q, tables, r, a, spec[unsigned(fp[qq].stored)], work, tv);
                if (mo.plus == operand::none) {
                    store_result(*outs[x], r, qa + qb, fp[qq].e2, fp[qq].neg);
                } else {
                    value t{};
                    t.p = r, t.n = qa + qb, t.e2 = fp[qq].e2, t.neg = fp[qq].neg;
                    trim(t);
                    // the sum into the output (its room holds it; r is apart)
                    add(*outs[x], t, val(mo.plus));
                }
            } else
                outs[x]->n = qa + qb;
        }
        c.restore(mk2);
    }
    c.restore(mk);
    return true;
}
// ---- A merge's shared-operand pairs (hyper's D_R, common's D_R and U_L) ----
// Two products r0 = a0 * b and r1 = a1 * b with b's spectrum stored once: its forward once instead of twice, each
// product an application, on the transform the route of the longer product runs (mul_rule_route): on one rank PQ16 on
// its shape (a fold: on its ring, each application folding as the route's product does), NTT48 on the rule's plan (one
// rank or the merge's team): Flat's packed spectrum, Bailey's rows alone (ntt48_plan::rows_stored). Both products land
// directly in r0 and r1 (no rd copy), and a shorter fresh side pads in place when its room holds max(a0, a1) limbs.
struct shared_plan {
    plan::mul_tier tier = plan::mul_tier::basecase;   // pq16 or ntt48
    plan::spectrum_plan sp{};
    ntt48_plan q{};
    uint64_t bytes = 0;                               // the frame it takes (pad if needed, tables, spectrum, scratch)
    bool need_pad = false;
};
// The shared run of fresh sides an0, an1 on a stored bn into rooms r0_room, r1_room (fresh rooms a0_room, a1_room).
// For NTT48 both output rooms must hold an + bn directly (no temporary copy) and the shorter fresh side must be close
// enough to the longer that padding does not outweigh the saved forward.
bool shared_of(const ctx &c, uint64_t an0, uint64_t an1, uint64_t bn, uint64_t r0_room, uint64_t r1_room,
               uint64_t a0_room, uint64_t a1_room, bool is_bound, shared_plan &s) noexcept {
    s = shared_plan{};
    const uint64_t an = sbn4::algo::max(an0, an1), mn = sbn4::algo::min(an0, an1);
    const uint64_t hi = sbn4::algo::max(an, bn), lo = sbn4::algo::min(an, bn);
    if (lo <= 8 || mn <= 8 || plan::mul_inline_s(hi, lo, c.tu == &plan::default_tuning() && c.width <= 1)) return false;
    core::pq16_shape shape{};
    ntt48_plan q{};
    const plan::mul_tier t = plan::mul_rule_route(hi, lo, c.rule, shape, q);
    constexpr uint64_t slack = 64;   // per take: its alignment
    if ((t == plan::mul_tier::pq16 || t == plan::mul_tier::pq16_fold) && c.width <= 1) {   // a fold: on its ring
        if (3 * (mn + bn) < 2 * (an + bn)) return false;   // shorter side below PQ16 break-even (~2/3)
        const plan::spectrum_use uses[2] = {{an0, bn, plan::spectrum_mode::linear}, {an1, bn, plan::spectrum_mode::linear}};
        if (!plan::spectrum_query_on(shape, uses, 2, s.sp, *c.tu, 1).ok()) return false;
        s.tier = plan::mul_tier::pq16;
        s.bytes = align64(s.sp.table_bytes) + align64(s.sp.spectrum_bytes) +
                  sbn4::algo::max(s.sp.forward_bytes, s.sp.apply_bytes) + 4 * slack;
        return true;
    }
    // NTT48: the route's plan (np, Flat or Bailey, its width) at fresh an and stored bn; Bailey's stored spectrum b's
    // rows alone (rows_stored: the column pass written back cost under load what it saved; rows alone 0.92-0.95).
    // Disabled when ntt_lean > 0 so lean prime-group products never fall back to full 2*np planes + stored spectrum.
    if (t != plan::mul_tier::ntt48 || c.rule.ntt_lean || q.ring || q.square || q.middle || q.mac) return false;
    // At runtime both outputs must hold an + bn directly (no rd copy). In the account (is_bound), a block root's
    // orooms[1] is series_exact_room (4 limbs slack) while a0_room + b_room carries 8 limbs of slack.
    const uint64_t room_slack = is_bound ? 16 : 0;
    if (r0_room + room_slack < an + bn || r1_room + room_slack < an + bn) return false;
    if (5 * (mn + bn) < 4 * (an + bn)) return false;   // require fresh lengths close enough to beat padding
    if (!plan::ntt48_query_candidate(an, bn, false, q.np, q.flat, s.q, q.width > 1 ? q.width : 1).ok()) return false;
    s.q.rows_stored = !s.q.flat;
    if (!plan::ntt48_spectrum_bytes(s.q)) return false;
    s.tier = t;
    s.need_pad = a0_room < an || a1_room < an;
    s.bytes = (s.need_pad ? align64(an * 8) : 0) + align64(s.q.table_bytes) +
              align64(plan::ntt48_spectrum_bytes(s.q)) + s.q.work_bytes + sbn4::algo::max<uint64_t>(s.q.work_alignment, 64) +
              4 * slack;
    return true;
}
// Execute (or account) the shared pair r0 = a0 * b, r1 = a1 * b with b's spectrum stored once.
// In the account (!c.e), quotes at the bound shapes and returns false (caller also accounts the fallback).
// At runtime, runs directly whenever the actual operands' plan fits the remaining frame and alignment; else false.
bool run_shared_pair(ctx &c, value &r0, uint64_t r0_room, value &r1, uint64_t r1_room, const value &a0, uint64_t a0_room,
                     const value &a1, uint64_t a1_room, const value &b, uint64_t b_room) noexcept {
    if (!c.e) {
        shared_plan bound{};
        if (!shared_of(c, a0_room, a1_room, b_room, r0_room, r1_room, a0_room, a1_room, true, bound)) return false;
        c.need_scratch(bound.bytes);
        if (bound.tier == plan::mul_tier::ntt48 && bound.q.width > 1)
            c.stack = sbn4::algo::max<uint64_t>(c.stack, sbn4::algo::max<uint64_t>(bound.q.stack_bytes, plan::mul_worker_stack_max()));
        return false;
    }
    if (!a0.n || !a1.n || !b.n) return false;
    shared_plan s{};
    if (!shared_of(c, a0.n, a1.n, b.n, r0_room, r1_room, a0_room, a1_room, false, s)) return false;
    if (s.bytes > c.e->stack.room()) return false;
    if (s.tier == plan::mul_tier::ntt48 && s.q.flat && ((uintptr_t(r0.p) & 63) || (uintptr_t(r1.p) & 63))) return false;
    const auto mk = c.save();
    if (s.tier == plan::mul_tier::pq16) {
        const void *tables = plan::spectrum_tables(s.sp, c.e->stack);
        void *spec = c.take((s.sp.spectrum_bytes + 7) / 8);
        plan::spectrum_forward(s.sp, tables, *c.e, spec, b.p, b.n);
        plan::spectrum_apply(s.sp, tables, *c.e, r0.p, a0.p, a0.n, spec, b.p, b.n, plan::spectrum_mode::linear, *c.tu);
        plan::spectrum_apply(s.sp, tables, *c.e, r1.p, a1.p, a1.n, spec, b.p, b.n, plan::spectrum_mode::linear, *c.tu);
    } else {
        const uint64_t an = s.q.an;
        const team_view tv = s.q.width > 1 ? team_part(c.e->team, 0, s.q.width) : team_view{};
        if (s.q.width > 1) team_wake(tv);   // parked workers come up while the frame is taken (as ntt48_run)
        limb *pad = s.need_pad ? c.take(an) : nullptr;
        limb *tb = c.take((s.q.table_bytes + 7) / 8);
        frame tf(tb, s.q.table_bytes);
        const void *tables = plan::ntt48_prepare(s.q, tf, tv);
        void *spec = c.take((plan::ntt48_spectrum_bytes(s.q) + 7) / 8);
        void *work = c.e->stack.take(s.q.work_bytes, sbn4::algo::max<uint64_t>(s.q.work_alignment, 64));
        auto fresh = [&](const value &v, uint64_t v_room) -> const limb * {
            if (v.n == an) return v.p;
            if (v_room >= an) {   // pad in place in v's own room (no copy of v.n limbs)
                const uint64_t z = an - v.n;
                if (z >= exec_copy_min) exec_zero(*c.e, v.p + v.n, z);
                else std::memset(v.p + v.n, 0, z * 8);
                return v.p;
            }
            if (an - v.n >= exec_copy_min || v.n >= exec_copy_min) {
                exec_copy(*c.e, pad, v.p, v.n);
                exec_zero(*c.e, pad + v.n, an - v.n);
            } else {
                std::memcpy(pad, v.p, v.n * 8);
                std::memset(pad + v.n, 0, (an - v.n) * 8);
            }
            return pad;
        };
        plan::ntt48_forward(s.q, tables, spec, b.p, work, tv);
        plan::ntt48_apply(s.q, tables, r0.p, fresh(a0, a0_room), spec, work, tv);
        plan::ntt48_apply(s.q, tables, r1.p, fresh(a1, a1_room), spec, work, tv);
    }
    r0.n = a0.n + b.n, r0.e2 = a0.e2 + b.e2, r0.neg = a0.neg ^ b.neg;
    trim(r0);
    r1.n = a1.n + b.n, r1.e2 = a1.e2 + b.e2, r1.neg = a1.neg ^ b.neg;
    trim(r1);
    c.restore(mk);
    return true;
}
// The merge by shared-operand pairs where enabled (hyper: D_R; common: D_R and U_L).
// In the account (!c.e), accounts the shared path(s) and returns false so the caller also accounts the fallback.
bool merge_shared(ctx &c, const node_value &L, const node_value &R, unsigned need, node_value &out,
                  const uint64_t *orooms, const merge_slots &S) noexcept {
    if (!c.opt.shared) return false;
    if (c.F.kind == recipe::hyper && need == (need_t | need_d)) {
        const plan::slot &s0 = S.s[0], &s1 = S.s[1];   // hyper's T_L D_R, D_L D_R
        const uint64_t r0 = sbn4::algo::max(s0.an, s1.an) + s0.bn + 1;
        const auto mk = c.save();
        value p0{};
        p0.p = c.take(r0);
        const bool ran = run_shared_pair(c, p0, r0, out.d, orooms[1], L.t, s0.an, L.d, s1.an, R.d, s0.bn);
        if (ran) add(out.t, p0, R.t, c.e);
        c.restore(mk);
        return ran;
    }
    if (c.F.kind == recipe::common && (need & (need_t | need_d)) == (need_t | need_d)) {
        // common: prod[0] = lt*rd, prod[1] = lu*rt, prod[2] = ld*rd, prod[3] = lu*ru
        const plan::slot &s0 = S.s[0], &s1 = S.s[1], &s2 = S.s[2], &s3 = S.s[3];
        const bool do_u = (need & need_u) != 0;
        const uint64_t r0 = sbn4::algo::max(s0.an, s2.an) + s0.bn + 1;
        if (!c.e) {
            if (do_u) run_shared_pair(c, out.t, orooms[0], out.u, orooms[2], R.t, s1.bn, R.u, s3.bn, L.u, s1.an);
            const auto mk = c.save();
            value p0{};
            p0.p = c.take(r0);
            run_shared_pair(c, p0, r0, out.d, orooms[1], L.t, s0.an, L.d, s2.an, R.d, s0.bn);
            c.need_scratch(plan::slot_room_bytes(s0));   // fallback product(p0) with r0 live
            c.restore(mk);
            return false;   // caller accounts fallback products too
        }
        // Check quickly if either pair can share before committing to the common shared layout (avoid extra branch cost on tiny nodes)
        const uint64_t an_dr = sbn4::algo::max(L.t.n, L.d.n), an_ul = do_u ? sbn4::algo::max(R.t.n, R.u.n) : 0;
        const bool try_dr = L.t.n > 8 && L.d.n > 8 && R.d.n > 8 &&
                            !plan::mul_inline_s(sbn4::algo::max(an_dr, R.d.n), sbn4::algo::min(an_dr, R.d.n),
                                                c.tu == &plan::default_tuning() && c.width <= 1);
        const bool try_ul = do_u && R.t.n > 8 && R.u.n > 8 && L.u.n > 8 &&
                            !plan::mul_inline_s(sbn4::algo::max(an_ul, L.u.n), sbn4::algo::min(an_ul, L.u.n),
                                                c.tu == &plan::default_tuning() && c.width <= 1);
        if (!try_dr && !try_ul) return false;
        // Pair 2 (U_L shared): out.t = U_L * T_R, and out.u = U_L * U_R (if needed)
        if (!try_ul || !run_shared_pair(c, out.t, orooms[0], out.u, orooms[2], R.t, s1.bn, R.u, s3.bn, L.u, s1.an)) {
            product(c, out.t, orooms[0], L.u, R.t, s1);
            if (do_u) product(c, out.u, orooms[2], L.u, R.u, s3);
        }
        // Pair 1 (D_R shared): p0 = T_L * D_R, out.d = D_L * D_R; then out.t += p0
        const auto mk = c.save();
        value p0{};
        p0.p = c.take(r0);
        const bool dr_ran = try_dr && run_shared_pair(c, p0, r0, out.d, orooms[1], L.t, s0.an, L.d, s2.an, R.d, s0.bn);
        if (!dr_ran) product(c, p0, r0, L.t, R.d, s0);
        add_into(out.t, p0, c.e);
        SBN4_INVARIANT(out.t.n <= orooms[0], "series: a sum within its room");
        c.restore(mk);
        if (!dr_ran) product(c, out.d, orooms[1], L.d, R.d, s2);
        return true;
    }
    return false;
}
// out (need) = L o R for L = [a, mid), R = [mid, b): out's rooms orooms (limbs), the products at the slots S
// fused: may run on one transform (a leaf batch's merges, one-term right children, never do: by structure, not size)
// wide: out's D room is the engine's own (store_room's)
void merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
           node_value &out, const uint64_t *orooms, const merge_slots &S, bool fused, bool wide) noexcept {
    (void)wide;
    const merge_program &m = c.prog;
    const uint64_t len_r = b - mid;
    if (!fused) {
    } else if (c.e) {
        if (merge_fused(c, L, R, a, mid, b, need, out)) return;
        if (merge_shared(c, L, R, need, out, orooms, S)) return;
    } else {   // the account: the fused merge, the shared one and the products all (a run falls back on a zero operand)
        const auto mk = c.save();
        node_value o2 = out;
        merge_fused(c, L, R, a, mid, b, need, o2);
        c.restore(mk);
        merge_shared(c, L, R, need, o2, orooms, S);
    }
    value *outs[3] = {&out.t, &out.d, &out.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (!(need >> x & 1)) continue;
        const merge_output &o = m.out[x];
        value &r = *outs[x];
        auto product_into = [&](int8_t q, value &dst, uint64_t room) {
            const merge_product &mp = m.prod[q];
            product(c, dst, room, operand_value(L, R, mp.a), operand_value(L, R, mp.b), S.s[q]);
            if (mp.scaled && dst.n) dst.e2 += int64_t(c.F.term.stride) * int64_t(len_r);
        };
        const unsigned terms = (o.prod[0] >= 0) + (o.prod[1] >= 0) + (o.plus != operand::none);
        if (!terms) continue;   // no such output (U of hyper and binary series: 1)
        if (terms == 1 && o.prod[0] >= 0) {
            product_into(o.prod[0], r, orooms[x]);
            continue;
        }
        // a sum: the second product into the output and the first into a temporary of its slot's padded shape, then
        // added into the output in place (the second temporary saved: lifetimes); a product plus an operand (hyper's
        // T): the product into the temporary, then the sum of both into the output (add: its shift, zeros and sum on
        // the team; add_into's shift in place ran on the caller, 25M limbs at a 16-rank merge of e at 10^9 digits)
        const bool plus = o.prod[1] < 0;
        if (!plus) product_into(o.prod[1], r, orooms[x]);
        const auto mk = c.save();
        value p0{};
        const plan::slot &s0 = S.s[o.prod[0]];
        const uint64_t r0 = uint64_t(s0.an) + s0.bn + 1;
        p0.p = c.take(r0);
        product_into(o.prod[0], p0, r0);
        if (!c.e) r.n = sbn4::algo::max(p0.n, plus ? operand_value(L, R, o.plus).n : r.n) + 2;
        else if (plus) add(r, p0, operand_value(L, R, o.plus), c.e);
        else add_into(r, p0, c.e);
        SBN4_INVARIANT(!c.e || r.n <= orooms[x], "series: a sum within its room");
        c.restore(mk);
    }
}
// a merge at the top node [a, b) of the children's own rooms (the account when the exec is null)
void one_merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
               node_value &out) noexcept {
    uint64_t lr[3], rr[3], orr[3];
    for (unsigned x = 0; x < 3; ++x)
        lr[x] = level_room(c, part(x), a, mid, 0, 0, true), rr[x] = level_room(c, part(x), mid, b, 0, 0, true),
        orr[x] = level_room(c, part(x), a, b, 0, 0, true);
    merge(c, L, R, a, mid, b, need, out, orr, slots_of(c, lr, rr), true);
}

}  // namespace sbn4::series::engine

namespace sbn4::series {

using namespace engine;

uint64_t series_merge_bytes(const series_facts &F, uint64_t a, uint64_t mid, uint64_t b, unsigned need, merge_route rt,
                            unsigned threads) noexcept {
    series_tree t;
    t.route = rt;
    ctx c(F, t, nullptr, threads);
    need_cache cache;
    c.cache = &cache;
    bounds_memo memo;
    c.memo = &memo;
    need &= F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    node_value L{}, R{}, out{};
    const unsigned nl = child_need(c.prog, need, false), nr = child_need(c.prog, need, true);
    value *lp[3] = {&L.t, &L.d, &L.u}, *rp[3] = {&R.t, &R.d, &R.u};
    for (unsigned x = 0; x < 3; ++x) {
        if (nl >> x & 1) lp[x]->n = level_room(c, part(x), a, mid, 0, 0, true);
        if (nr >> x & 1) rp[x]->n = level_room(c, part(x), mid, b, 0, 0, true);
    }
    one_merge(c, L, R, a, mid, b, need, out);
    return c.peak + 64;
}
void series_merge(const series_facts &F, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b,
                  unsigned need, merge_route rt, const exec &e, node_value &out) noexcept {
    series_tree t;
    t.route = rt;
    ctx c(F, t, &e, e.team.t ? e.team.width : 1);
    bounds_memo memo;
    c.memo = &memo;
    need &= F.kind == recipe::common ? need_t | need_d | need_u : need_t | need_d;
    frame_scope scope(e.stack);
    one_merge(c, L, R, a, mid, b, need, out);
}

}  // namespace sbn4::series
