// SPDX-License-Identifier: LGPL-3.0-or-later
// Fraction formatting by the scaled remainder tree (plan/radix_format.hpp, docs/design/radix.md section 3).
#include "plan/radix_format.hpp"
#include "core/word.hpp"
#include "plan/fp.hpp"
#include "plan/fold.hpp"
#include "plan/fp.hpp"
#include "plan/residue.hpp"
#include "plan/mulmid.hpp"
#include "plan/radix_powers.hpp"
#include "plan/spectrum.hpp"
#include "core/radix/gen/radix_recip10.hpp"
#include "common/algo.hpp"
#include <type_traits>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;
using u128 = unsigned __int128;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }
constexpr uint64_t leaf_fragments = 16;
constexpr size_t leaf_limbs = cr::fraction_block_tree_limbs;
constexpr unsigned max_classes = 160, max_powers = 64, max_batches = 16, batch_lanes = 8, max_widths = 14, max_mid = 256;

// One node size of the tree (all nodes of n fragments split alike). Trivial, so that the tree's 160 slots are not
// initialized on every call (21 KB; classify fills the ones it uses).
struct node_class {
    uint64_t n, nl;           // fragments, the left child's
    size_t L;                 // limbs of the value
    bool leaf;
    int left, right;          // the children's classes (-1: none)
    unsigned power;           // index of P(nl) in the tree's powers
    size_t p, Lr, an;
    bool pad;                 // w < p: the middle product's operand is zero-padded below
    uint64_t leaves;          // leaf groups in the subtree
    int batch;                // leaf: its batch (-1: none)
};
static_assert(std::is_trivially_default_constructible_v<node_class>);

struct tree_shape {
    cr::base_info b;
    uint64_t F = 0, seed = 0;
    uint64_t asked = 0;        // the fragments asked for (F above it: padded, shape_of)
    uint64_t leaf_cap = 16;    // a leaf's most fragments
    node_class c[max_classes];
    unsigned count = 0;
    uint64_t power_m[max_powers];
    unsigned powers = 0;
    int batch_class[max_batches];
    unsigned batches = 0;
    bool ok = true;
    unsigned widths[max_widths];        // the team widths parts can have (the rule's, halved: compute_widths)
    unsigned nwidths;
    uint64_t sub[max_classes][max_widths];   // a subtree's frame on each width
    bool stored[max_powers];            // P(m)'s spectrum stored (plan_spectra)
    uint8_t sp_w[max_powers];           // node width at which sp[j] is applied
    spectrum_plan sp[max_powers];
    // the middle products' plans by shape, each queried once (contract 05 "一次规划": classes and the stored-spectrum
    // check share shapes): an x p on w ranks, its frame, tier and PQ16 shape
    struct mid_entry {
        size_t an, p;
        unsigned w;
        uint8_t tier;
        bool ok;
        uint64_t bytes;
        core::pq16_shape shape;
    };
    mid_entry mid[max_mid];
    unsigned nmid = 0;
    mulmid_plan *mid_plans = nullptr;          // execution: the memo's plans themselves (the frame's, set before shape_of)
    uint16_t mid_ix[max_classes][max_widths];  // a class's middle product on each width: its memo entry (subtree_frames)

    unsigned power_of(uint64_t m) noexcept {
        for (unsigned j = 0; j < powers; ++j)
            if (power_m[j] == m) return j;
        SBN4_INVARIANT(powers < max_powers, "radix format: the tree's powers");
        power_m[powers] = m;
        return powers++;
    }
    int classify(uint64_t n, const mul_rule &rule) noexcept {
        for (unsigned j = 0; j < count; ++j)
            if (c[j].n == n) return int(j);
        SBN4_INVARIANT(count < max_classes, "radix format: the tree's node sizes");
        node_class k{};

        k.left = k.right = k.batch = -1;
        k.n = n;
        k.L = cr::node_limbs(b, n);
        k.leaf = n <= leaf_cap && k.L <= leaf_limbs;
        if (k.leaf) {
            k.leaves = 1;
            SBN4_INVARIANT(batches < max_batches, "radix format: the leaf shapes");
            k.batch = int(batches);
            batch_class[batches++] = int(count);
            c[count] = k;
            return int(count++);
        }
        uint64_t nl;
        if (n <= seed) {
            nl = uint64_t(1) << (63 - __builtin_clzll(n - 1));
        } else {
            nl = seed;
            while (2 * nl < n) nl *= 2;
        }
        k.nl = nl;
        k.power = power_of(nl);
        k.p = cr::power_limbs(b, nl);
        k.Lr = cr::node_limbs(b, n - nl);
        k.an = k.Lr + k.p;
        const size_t w = k.L - size_t(b.twos) * nl - k.Lr;
        k.pad = w < k.p;
        const unsigned at = count++;
        c[at] = k;
        const int l = classify(nl, rule), r = classify(n - nl, rule);
        node_class &me = c[at];
        me.left = l, me.right = r;
        me.leaves = c[l].leaves + c[r].leaves;
        return int(at);
    }
};

// The middle product's plan of an x p on w ranks from the shape's memo (queried at its first use: contract 05).
// At execution (t.mid_plans) the plan itself is kept: the nodes run it (node), nothing is queried twice.
unsigned mid_of(tree_shape &t, size_t an, size_t p, unsigned w, const mul_rule &rule, ntt48_plan *out_ntt = nullptr) noexcept {
    for (unsigned i = 0; i < t.nmid; ++i)
        if (t.mid[i].an == an && t.mid[i].p == p && t.mid[i].w == w) {
            SBN4_INVARIANT(!out_ntt, "radix format: spectrum power sizes are distinct");
            return i;
        }
    SBN4_INVARIANT(t.nmid < max_mid, "radix format: the middle products' shapes");
    const unsigned i = t.nmid++;
    tree_shape::mid_entry &m = t.mid[i];
    mulmid_plan mp;
    m.ok = mulmid_query(an, p, mul_limits{0, w}, mp, *rule.tu).ok();
    if (m.ok && rule.ntt_lean && mp.tier == uint8_t(mulmid_tier::ntt48_middle_bailey)) {
        // Under ntt_lean, switch huge Bailey middle products to lean full products when they take less frame.
        mul_rule wr = rule;
        wr.threads = w;
        const mul_need fn = mul_need_of(an, p, false, wr);
        const uint64_t cap = limbs_bytes(an + p) + fn.frame;
        mulmid_plan mp2{};
        if (cap < mp.frame_bytes && mulmid_query(an, p, mul_limits{cap, w}, mp2, *rule.tu).ok()) mp = mp2;
    }
    m.an = an, m.p = p, m.w = w, m.tier = mp.tier, m.bytes = mp.frame_bytes, m.shape = plan_shape(mp.product);
    if (out_ntt) *out_ntt = mp.product.ntt;
    if (t.mid_plans) t.mid_plans[i] = mp;
    return i;
}
// The frame the execution's memo plans take (radix_format_fraction, radix_format_int).
constexpr uint64_t mid_plans_bytes() noexcept { return take_bytes(max_mid * sizeof(mulmid_plan)); }

uint64_t part_overhead(const tree_shape &t) noexcept;
uint64_t middle_bytes(tree_shape &t, unsigned ci, unsigned wi, const mul_rule &rule) noexcept;
bool forks(const node_class &k, unsigned w, const mul_rule &rule) noexcept;
unsigned width_index(const tree_shape &t, unsigned w) noexcept;

void compute_widths(tree_shape &t, const mul_rule &rule) noexcept {
    unsigned todo[max_widths], n = 0;
    t.nwidths = 0;
    todo[n++] = rule.threads ? rule.threads : 1;
    while (n) {   // the widths reachable by halving
        const unsigned w = todo[--n];
        bool seen = false;
        for (unsigned i = 0; i < t.nwidths; ++i) seen = seen || t.widths[i] == w;
        if (seen) continue;
        SBN4_INVARIANT(t.nwidths < max_widths, "radix format: the parts' widths");
        t.widths[t.nwidths++] = w;
        if (w >= 2) todo[n++] = w / 2, todo[n++] = w - w / 2;
    }
    sbn4::algo::sort(t.widths, t.widths + t.nwidths);
}

// The powers whose middle products run on their stored spectra (docs/design/radix.md section 4: every node of a level
// multiplies by the same P): PQ16 (ring or fold) on one rank, and NTT48 middle (Flat or Bailey) on its dominant width
// when reused by at least two nodes (capped to <= 16 MiB per level under rule.lean, disabled under rule.ntt_lean).
constexpr size_t stored_min_limbs = 192;   // below it the middle product's route is never PQ16/NTT48 (no query)
constexpr uint64_t lean_ntt_spec_max_bytes = uint64_t(16) << 20;
[[gnu::noinline]] void plan_spectra(tree_shape &t, const mul_rule &rule) noexcept {
    bool any = false;
    for (unsigned j = 0; j < t.powers; ++j) {
        t.stored[j] = false;
        t.sp_w[j] = 0;
        any = any || cr::power_limbs(t.b, t.power_m[j]) >= stored_min_limbs;
    }
    if (!any) return;
    unsigned order[max_classes];   // by decreasing size: a class's parents come first
    for (unsigned j = 0; j < t.count; ++j) order[j] = j;
    sbn4::algo::sort(order, order + t.count, [&](unsigned x, unsigned y) { return t.c[x].n > t.c[y].n; });
    uint32_t nw[max_classes][max_widths]{};
    const unsigned wroot = rule.threads ? rule.threads : 1;
    nw[0][width_index(t, wroot)] = 1;
    for (unsigned i = 0; i < t.count; ++i) {
        const unsigned ci = order[i];
        const node_class &k = t.c[ci];
        if (k.leaf) continue;
        for (unsigned wi = 0; wi < t.nwidths; ++wi) {
            const uint32_t cnt = nw[ci][wi];
            if (!cnt) continue;
            const unsigned w = t.widths[wi];
            if (forks(k, w, rule)) {
                nw[k.left][width_index(t, w / 2)] += cnt;
                nw[k.right][width_index(t, w - w / 2)] += cnt;
            } else {
                nw[k.left][wi] += cnt;
                nw[k.right][wi] += cnt;
            }
        }
    }
    auto try_ntt48 = [&](unsigned j, size_t an, size_t p, unsigned w, const ntt48_plan &ntt) noexcept {
        if (rule.ntt_lean) return false;
        spectrum_plan sp{};
        if (!spectrum_from_ntt48_middle(ntt, sp)) return false;
        if (rule.lean && sp.spectrum_bytes + sp.table_bytes > lean_ntt_spec_max_bytes) return false;
        (void)an, (void)p;
        t.sp[j] = sp;
        t.stored[j] = true;
        t.sp_w[j] = uint8_t(w);
        return true;
    };
    for (unsigned j = 0; j < t.powers; ++j) {
        const size_t p = cr::power_limbs(t.b, t.power_m[j]);
        if (p < stored_min_limbs) continue;
        // Gather one-rank (w = 1) and multi-rank (w > 1) node counts for this power so a handful of edge w = 1
        // nodes cannot steal the stored spectrum slot from hundreds of w > 1 NTT48 nodes (e.g. m = 81920 at 5B/10B).
        spectrum_use w1_uses[max_classes];
        unsigned w1_nu = 0;
        uint64_t w1_tot = 0, w1_best = 0;
        size_t w1_max_an = 0, w1_best_an = 0;
        if (t.widths[0] == 1) {
            for (unsigned i = 0; i < t.count; ++i) {
                const node_class &k = t.c[i];
                if (k.leaf || k.power != j || !nw[i][0]) continue;
                w1_uses[w1_nu++] = {uint64_t(k.an), uint64_t(k.p), spectrum_mode::middle};
                w1_tot += nw[i][0];
                w1_max_an = sbn4::algo::max(w1_max_an, k.an);
                if (nw[i][0] > w1_best) w1_best = nw[i][0], w1_best_an = k.an;
            }
        }
        uint64_t wm_best = 0;
        size_t wm_best_an = 0;
        unsigned wm_best_w = 0;
        if (!rule.ntt_lean) {
            for (unsigned wi = 0; wi < t.nwidths; ++wi) {
                const unsigned w = t.widths[wi];
                if (w <= 1) continue;
                for (unsigned i = 0; i < t.count; ++i) {
                    const node_class &k = t.c[i];
                    if (k.leaf || k.power != j || !nw[i][wi]) continue;
                    if (nw[i][wi] > wm_best) wm_best = nw[i][wi], wm_best_an = k.an, wm_best_w = w;
                }
            }
        }
        auto try_multi = [&]() noexcept {
            if (rule.ntt_lean || wm_best < 2) return false;
            ntt48_plan ntt{};
            const tree_shape::mid_entry &mp = t.mid[mid_of(t, wm_best_an, p, wm_best_w, rule, &ntt)];
            return mp.ok &&
                   (mp.tier == uint8_t(mulmid_tier::ntt48_middle) || mp.tier == uint8_t(mulmid_tier::ntt48_middle_bailey)) &&
                   try_ntt48(j, wm_best_an, p, wm_best_w, ntt);
        };
        const bool multi_first = !rule.ntt_lean && wm_best >= 2 && wm_best > w1_best;
        if (multi_first && try_multi()) continue;
        // One-rank uses (PQ16 ring/fold, or single-rank NTT48 Flat/Bailey)
        if (t.widths[0] == 1 && w1_tot >= 2 && (w1_tot >= 4 || p >= 1024)) {
            ntt48_plan ntt{};
            const tree_shape::mid_entry &mp = t.mid[mid_of(t, w1_max_an, p, 1, rule, &ntt)];
            if (mp.ok && (mp.tier == uint8_t(mulmid_tier::pq16_ring) || mp.tier == uint8_t(mulmid_tier::pq16_fold))) {
                if (spectrum_query_on(mp.shape, w1_uses, w1_nu, t.sp[j], *rule.tu, 1).ok()) {
                    t.stored[j] = true;
                    t.sp_w[j] = 1;
                }
                continue;
            }
            if (mp.ok && w1_best >= 2 &&
                (mp.tier == uint8_t(mulmid_tier::ntt48_middle) || mp.tier == uint8_t(mulmid_tier::ntt48_middle_bailey))) {
                if (w1_best_an == w1_max_an) {
                    if (try_ntt48(j, w1_best_an, p, 1, ntt)) continue;
                } else {
                    ntt48_plan ntt_b{};
                    const tree_shape::mid_entry &mp_b = t.mid[mid_of(t, w1_best_an, p, 1, rule, &ntt_b)];
                    if (mp_b.ok &&
                        (mp_b.tier == uint8_t(mulmid_tier::ntt48_middle) || mp_b.tier == uint8_t(mulmid_tier::ntt48_middle_bailey)) &&
                        try_ntt48(j, w1_best_an, p, 1, ntt_b))
                        continue;
                }
            }
        }
        if (!multi_first) (void)try_multi();
    }
}

// Every subtree's frame on every width a part can have (the rule's ranks, halved at each fork: 0 .. w / 2 and the
// rest), narrow widths first and small classes first: the right child's value and the middle product on w ranks
// (applying a stored spectrum where planned), then the children one after the other, or forked, each part with its own
// batches and scratch (the parts' frames are sub-frames of the parent's: one take each).
void subtree_frames(tree_shape &t, const mul_rule &rule) noexcept {
    unsigned order[max_classes];
    for (unsigned j = 0; j < t.count; ++j) order[j] = j;
    sbn4::algo::sort(order, order + t.count, [&](unsigned x, unsigned y) { return t.c[x].n < t.c[y].n; });
    const uint64_t overhead = part_overhead(t);
    for (unsigned wi = 0; wi < t.nwidths; ++wi) {
        const unsigned w = t.widths[wi];
        for (unsigned i = 0; i < t.count; ++i) {
            const node_class &k = t.c[order[i]];
            uint64_t &bytes = t.sub[order[i]][wi];
            if (k.leaf) {
                bytes = 0;
                continue;
            }
            const uint64_t own = limbs_bytes(k.Lr + 1) + (k.pad ? limbs_bytes(k.an) : 0), mid = middle_bytes(t, order[i], wi, rule);
            if (forks(k, w, rule)) {
                const unsigned w0 = w / 2, w1 = w - w0;
                const uint64_t b0 = overhead + t.sub[k.left][width_index(t, w0)];
                const uint64_t b1 = overhead + t.sub[k.right][width_index(t, w1)];
                bytes = own + sbn4::algo::max(mid, take_bytes(b0) + take_bytes(b1));
            } else {
                bytes = sbn4::algo::max(t.sub[k.left][wi], own + sbn4::algo::max(mid, t.sub[k.right][wi]));
            }
        }
    }
}

// The tree of F fragments. One leaf call runs eight groups of one shape for about the cost of one (core::radix::
// emit_fraction_block_tree), so a tree that a single call can hold (F at most eight of the base's largest leaves) is
// padded to 8 ceil(F / 8) fragments in eight equal leaves (bench/runs/2026-10-29_radix/rules1.tsv: 0.44-0.94 of the
// halved seed's shape there; above it the lanes fill anyway and the extra digits cost 0-18 %).
void shape_of(tree_shape &t, unsigned base, uint64_t F, const mul_rule &rule) noexcept {
    (void)cr::base_info_of(base, t.b);
    t.asked = F;
    t.leaf_cap = leaf_fragments;
    uint64_t largest = leaf_fragments;   // the base's largest leaf: its value within the leaf kernel's limbs
    while (cr::node_limbs(t.b, largest) > leaf_limbs) --largest;
    if (F > largest && F <= 8 * largest) {
        t.leaf_cap = (F + 7) / 8;
        F = 8 * t.leaf_cap;
    }
    t.F = F;
    t.seed = F;
    while (t.seed > t.leaf_cap) t.seed = (t.seed + 1) / 2;
    (void)t.classify(F, rule);
    compute_widths(t, rule);
    plan_spectra(t, rule);
    subtree_frames(t, rule);
}

// A padded tree's digit buffer (its digits beyond the asked ones, or before them for an integer, go there first).
uint64_t padded_bytes(const tree_shape &t) noexcept { return t.F > t.asked ? take_bytes(64 * t.F) : 0; }

// The powers in ascending order; each P(m) whose P(m / 2) is among them is its square (the ladder s0 2^j), the others
// (s0 itself, 2^i for the small nodes) by radix_power. half[j]: the index of P(m / 2), or -1.
void power_order(const tree_shape &t, unsigned *order, int *half) noexcept {
    for (unsigned j = 0; j < t.powers; ++j) order[j] = j;
    sbn4::algo::sort(order, order + t.powers, [&](unsigned x, unsigned y) { return t.power_m[x] < t.power_m[y]; });
    for (unsigned j = 0; j < t.powers; ++j) {
        half[j] = -1;
        const uint64_t m = t.power_m[j];
        for (unsigned i = 0; i < t.powers; ++i)
            if (!(m & 1) && t.power_m[i] == m / 2) half[j] = int(i);
    }
}
size_t power_room(const tree_shape &t, unsigned j, const int *half) noexcept {
    return half[j] < 0 ? cr::power_limbs(t.b, t.power_m[j]) : 2 * cr::power_limbs(t.b, t.power_m[half[j]]);
}

uint64_t batch_bytes(const node_class &k) noexcept { return limbs_bytes(batch_lanes * ((k.L + 7) & ~size_t(7))); }

// The exact guard word: floor(frac(f b^(64F)) b^8) for f = y / B^yn (section 3.6), from the low product of y and P(F).
uint64_t exact_guard_bytes(const tree_shape &t, size_t yn, const mul_rule &rule) noexcept {
    const int64_t e = int64_t(64) * int64_t(yn) - int64_t(64) * t.b.twos * int64_t(t.F);
    if (e <= 0) return 0;
    const size_t pc = cr::power_limbs(t.b, t.F), k = size_t((e + 63) / 64);
    return limbs_bytes(pc) + sbn4::algo::max(radix_power_bytes(t.b, t.F, rule), limbs_bytes(k + 1) + mullo_need(yn, pc, k, false, rule).frame);
}
uint64_t exact_guard(const exec &e, const tree_shape &t, const limb *y, size_t yn, uint64_t b8, const mul_rule &rule) noexcept {
    const int64_t bits = int64_t(64) * int64_t(yn) - int64_t(64) * t.b.twos * int64_t(t.F);
    if (bits <= 0) return 0;   // f b^(64F) is an integer
    frame_scope scope(e.stack);
    const size_t pc = cr::power_limbs(t.b, t.F), k = size_t((bits + 63) / 64);
    limb *P = e.stack.take<limb>(pc);
    radix_power(e, P, t.b, t.F, rule);
    limb *z = e.stack.take<limb>(k + 1);
    mullo(e, z, y, yn, P, pc, k, false, rule);
    if (bits % 64) z[k - 1] &= (limb(1) << (bits % 64)) - 1;   // the low `bits` bits of y P
    z[k] = core::mul_1(z, z, k, b8);
    // floor(z b^8 / 2^bits)
    const unsigned s = unsigned(bits % 64);
    return s ? (z[k - 1] >> s | z[k] << (64 - s)) : z[k];
}

}  // namespace

// ENCLOSED (section 3.6): the computed digits at D + 8 places (out's, then the last group's guard word g) are within
// [-1, h] of floor(v b^(D + 8)) for every v of the interval: the tree's [-1, 2] at 64F + 8 places (h = 2 when D < 64F,
// the cut taking at most one), and the interval's quarter unit. The D digits hold unless the 8 after them are 0 (the
// predecessor; none when the D are all zero, as v >= floor(v)) or above b^8 - 1 - h (the successor; none when the D are
// all b - 1, as v < floor(X) + 1); else the common prefix with it.
uint64_t radix_enclosed_digits(const uint8_t *out, uint64_t D, uint64_t F, uint64_t g, const cr::DigitPlan &dp) noexcept {
    const uint64_t computed = 64 * F;
    uint8_t tail[cr::word_digits];
    for (unsigned j = cr::word_digits; j-- > 0; g /= dp.base) tail[j] = uint8_t(g % dp.base);
    uint64_t gamma = 0;
    for (uint64_t j = D; j < D + cr::word_digits; ++j)
        gamma = gamma * dp.base + (j < computed ? (dp.identity ? out[j] : dp.decode[out[j]]) : tail[j - computed]);
    const uint64_t h = computed == D ? 3 : 2;
    const auto prefix = [&](uint8_t digit) {   // D digits ending in a run of `digit`: the run and one more go
        uint64_t c = D;
        while (c && out[c - 1] == digit) --c;
        return c ? c - 1 : D;
    };
    if (gamma + h > dp.b8 - 1) return prefix(dp.encode[dp.base - 1]);
    if (gamma == 0) return prefix(dp.encode[0]);
    return D;
}

// +1 / -1 on a digit string of the plan, modulo b^count.
void radix_step_digits(uint8_t *d, size_t count, const cr::DigitPlan &dp, int dir) noexcept {
    const unsigned top = dp.base - 1;
    for (size_t j = count; j-- > 0;) {
        const unsigned v = dp.identity ? d[j] : dp.decode[d[j]];
        if (dir > 0) {
            if (v != top) {
                d[j] = dp.encode[v + 1];
                return;
            }
            d[j] = dp.encode[0];
        } else {
            if (v) {
                d[j] = dp.encode[v - 1];
                return;
            }
            d[j] = dp.encode[top];
        }
    }
}
uint64_t word_of(const uint8_t *d, const cr::DigitPlan &dp) noexcept {
    uint64_t w = 0;
    for (unsigned j = 0; j < 8; ++j) w = w * dp.base + (dp.identity ? d[j] : dp.decode[d[j]]);
    return w;
}
// The carry of the two-sided seam rule (section 3.4): o the left side's overlap, f the right side's exact first word.
int radix_seam_carry(uint64_t o, uint64_t f, uint64_t b8) noexcept {
    const int64_t half = int64_t(b8 / 2);
    const int64_t delta = int64_t((o + b8 - f + uint64_t(half)) % b8) - half;
    SBN4_INVARIANT(delta >= -2 && delta <= 1, "radix format: a seam within the error budget");
    const int64_t s = int64_t(f) + delta;
    return s < 0 ? -1 : s >= int64_t(b8) ? 1 : 0;
}

namespace {

struct batch {
    uint64_t *values;
    cr::FractionBlock blocks[batch_lanes];
    unsigned count;
};

// What every part of a tree run shares: the powers, the stored spectra, the output and the groups' seam words (each
// group's at its index: the leaves left of a subtree are known, so parts running at once write disjoint entries).
struct shared {
    const tree_shape &t;
    const cr::DigitPlan &dp;
    const tuning *tu;
    uint8_t *out;
    const limb *power[max_powers];
    const void *tables[max_powers];   // the stored spectra's tables and spectra (tree_setup)
    void *spec[max_powers];
    uint64_t *first, *overlap, *group_start, *group_n;
    bool lean = false;
    uint8_t ntt_lean = 0;

    // The arrays stay uninitialized (tree_setup fills the entries the tree reads).
    shared(const tree_shape &t_, const cr::DigitPlan &dp_, const tuning *tu_, uint8_t *out_,
           bool lean_ = false, uint8_t ntt_lean_ = 0) noexcept
        : t(t_), dp(dp_), tu(tu_), out(out_), first(nullptr), overlap(nullptr), group_start(nullptr), group_n(nullptr),
          lean(lean_), ntt_lean(ntt_lean_) {}
};

// One part of a run: its exec (frame and team ranks), its products' rule, its leaf batches and the leaf kernel's
// scratch. A team of two ranks or more forks the large nodes' subtrees into two parts (section 8; exec_fork), each with
// half the ranks, its own frame, batches and scratch; a part of one rank runs its subtree alone, the stored spectra
// with it.
constexpr size_t fork_min_limbs = 512;   // smaller subtrees stay with their part
constexpr size_t fork_max_limbs_default = size_t(1) << 23;   // >= 8M limbs: top mulmid already saturates W
constexpr size_t fork_max_limbs_lean = size_t(1) << 20;      // lean budget step: defer forks from 1M limbs
struct part {
    exec e;
    const shared &sh;
    mul_rule rule;
    batch batches[max_batches];
    frame leaf_space;

    part(const exec &e_, const shared &sh_) noexcept
        : e(e_), sh(sh_), rule{sh_.tu, e_.team.t ? e_.team.width : 1u, sh_.lean, false, nullptr, sh_.ntt_lean},
          leaf_space(nullptr, 0) {}
};
unsigned width_of(const exec &e) noexcept { return e.team.t ? e.team.width : 1u; }

// A part's batches and scratch, from its frame (the root part's in tree_setup).
uint64_t part_overhead(const tree_shape &t) noexcept {
    uint64_t bytes = 0, scratch = 0;
    for (unsigned j = 0; j < t.batches; ++j) {
        const node_class &k = t.c[t.batch_class[j]];
        bytes += batch_bytes(k);
        scratch = sbn4::algo::max<uint64_t>(scratch, cr::fraction_block_tree_scratch_bytes(unsigned(k.L), unsigned(k.n)));
    }
    return bytes + take_bytes(scratch);
}
void part_setup(part &q) noexcept {
    const tree_shape &t = q.sh.t;
    size_t scratch = 0;
    for (unsigned j = 0; j < t.batches; ++j) {
        const node_class &k = t.c[t.batch_class[j]];
        q.batches[j].values = q.e.stack.take<limb>(batch_lanes * ((k.L + 7) & ~size_t(7)));
        q.batches[j].count = 0;
        scratch = sbn4::algo::max(scratch, cr::fraction_block_tree_scratch_bytes(unsigned(k.L), unsigned(k.n)));
    }
    q.leaf_space = frame(q.e.stack.take(scratch, 64), scratch);
}

void flush(part &q, unsigned j) noexcept {
    batch &b = q.batches[j];
    if (!b.count) return;
    cr::emit_fraction_block_tree(b.blocks, b.count, q.sh.dp, cr::fraction_block_plan(q.sh.dp.base), q.leaf_space);
    b.count = 0;
}
void flush_all(part &q) noexcept {
    for (unsigned j = 0; j < q.sh.t.batches; ++j) flush(q, j);
}

// The middle product's frame of class k on w ranks (applying a stored spectrum where planned). A PQ16 application is
// held at the full product's quote (one spectrum spare, as before 2026-10-30): with the exact one the parts' frames
// moved and W16 format_fraction ran 5-10 % slower in bands at 100K-210K (bench/runs/2026-10-30_mem).
bool use_stored(const tree_shape &t, const node_class &k, unsigned w) noexcept {
    if (!t.stored[k.power] || w != t.sp_w[k.power]) return false;
    const spectrum_plan &sp = t.sp[k.power];
    return sp.kind == uint8_t(spectrum_kind::pq16) || (k.an == sp.ntt.an && k.p == sp.ntt.bn);
}
uint64_t middle_bytes(tree_shape &t, unsigned ci, unsigned wi, const mul_rule &rule) noexcept {
    const node_class &k = t.c[ci];
    const unsigned w = t.widths[wi];
    t.mid_ix[ci][wi] = 0xffff;
    if (use_stored(t, k, w)) {
        const spectrum_plan &sp = t.sp[k.power];
        return sp.kind == uint8_t(spectrum_kind::pq16) ? sp.apply_bytes + 16 * uint64_t(sp.nfull) : sp.apply_bytes;
    }
    const unsigned i = mid_of(t, k.an, k.p, w, rule);
    t.mid_ix[ci][wi] = uint16_t(i);
    return t.mid[i].bytes;
}
bool forks(const node_class &k, unsigned w, const mul_rule &rule) noexcept {
    const size_t cap = rule.lean ? fork_max_limbs_lean : fork_max_limbs_default;
    return w >= 2 && !k.leaf && k.L >= fork_min_limbs && k.L < cap;
}
unsigned width_index(const tree_shape &t, unsigned w) noexcept {
    for (unsigned i = 0; i < t.nwidths; ++i)
        if (t.widths[i] == w) return i;
    SBN4_INVARIANT(false, "radix format: a part's width among the tree's");
    return 0;
}
// The frame a subtree of class ci takes on w ranks (its part's batches and scratch apart; subtree_frames).
uint64_t subtree_bytes(const tree_shape &t, int ci, unsigned w) noexcept { return t.sub[ci][width_index(t, w)]; }

void node(part &q, int ci, const limb *Y, uint64_t s, uint64_t g) noexcept;
struct fork_job {
    const shared *sh;
    int ci[2];
    const limb *Y[2];
    uint64_t s[2], g[2];
};
void fork_part(void *ctx, unsigned which, const exec &pe) {
    const fork_job &j = *static_cast<const fork_job *>(ctx);
    part q(pe, *j.sh);
    part_setup(q);
    node(q, j.ci[which], j.Y[which], j.s[which], j.g[which]);
    flush_all(q);
}

// The subtree of class ci from its value Y, its digits from fragment s, its groups from index g.
void node(part &q, int ci, const limb *Y, uint64_t s, uint64_t g) noexcept {
    const shared &sh = q.sh;
    const node_class &k = sh.t.c[ci];
    if (k.leaf) {
        batch &b = q.batches[k.batch];
        const size_t stride = (k.L + 7) & ~size_t(7);
        limb *v = b.values + b.count * stride;
        std::memcpy(v, Y, k.L * sizeof(limb));
        sh.group_start[g] = s, sh.group_n[g] = k.n;
        b.blocks[b.count++] = {v, unsigned(k.L), unsigned(k.n), sh.out + 64 * s, sh.first + g, sh.overlap + g};
        if (b.count == batch_lanes) flush(q, unsigned(k.batch));
        return;
    }
    const node_class &l = sh.t.c[k.left];
    const unsigned w = width_of(q.e);
    const bool fork = forks(k, w, q.rule);
    if (!fork) node(q, k.left, Y + (k.L - l.L), s, g);
    frame_scope scope(q.e.stack);
    const size_t top = k.L - size_t(sh.t.b.twos) * k.nl, wd = top - k.Lr;
    const limb *a;
    if (k.pad) {
        limb *A = q.e.stack.take<limb>(k.an);
        const size_t zeros = k.p - wd;
        std::memset(A, 0, zeros * sizeof(limb));
        std::memcpy(A + zeros, Y, top * sizeof(limb));
        a = A;
    } else {
        a = Y + (wd - k.p);
    }
    limb *R = q.e.stack.take<limb>(k.Lr + 1);
    if (use_stored(sh.t, k, w)) {
        spectrum_apply(sh.t.sp[k.power], sh.tables[k.power], q.e, R, a, k.an, sh.spec[k.power], sh.power[k.power], k.p,
                       spectrum_mode::middle, *q.rule.tu);
    } else {
        const unsigned i = sh.t.mid_ix[ci][width_index(sh.t, w)];
        SBN4_INVARIANT(sh.t.mid_plans && i < sh.t.nmid, "radix format: a node's middle product planned with the shape");
        mulmid_execute(sh.t.mid_plans[i], q.e, R, a, sh.power[k.power], *q.rule.tu);
    }
    if (!fork) return node(q, k.right, R + 1, s + k.nl, g + l.leaves);
    const unsigned w0 = w / 2, w1 = w - w0;
    const fork_job j{&sh, {k.left, k.right}, {Y + (k.L - l.L), R + 1}, {s, s + k.nl}, {g, g + l.leaves}};
    exec_fork(q.e, w0, size_t(part_overhead(sh.t) + subtree_bytes(sh.t, k.left, w0)),
              size_t(part_overhead(sh.t) + subtree_bytes(sh.t, k.right, w1)), fork_part, const_cast<fork_job *>(&j));
}

// The bytes every tree run keeps inside its tree scope (its powers, stored spectra, the root part's batches and
// scratch) and the largest of its transient phases besides the root's: building the powers/spectra, or running the
// nodes on the rule's ranks. The four seam arrays live outside the tree scope so exact_guard never stacks on kept.
uint64_t seam_bytes(const tree_shape &t) noexcept { return 4 * limbs_bytes(t.c[0].leaves); }
void tree_bytes(const tree_shape &t, const mul_rule &rule, uint64_t &kept, uint64_t &transient) noexcept {
    uint64_t build = 0;
    unsigned order[max_powers];
    int half[max_powers];
    power_order(t, order, half);
    kept = 0;
    for (unsigned j = 0; j < t.powers; ++j) {
        kept += limbs_bytes(power_room(t, j, half));
        build = sbn4::algo::max(build, half[j] < 0 ? radix_power_bytes(t.b, t.power_m[j], rule)
                                            : radix_power_square_bytes(t.b, t.power_m[half[j]], rule));
    }
    kept += part_overhead(t);
    for (unsigned j = 0; j < t.powers; ++j)
        if (t.stored[j]) {
            kept += t.sp[j].table_bytes + take_bytes(t.sp[j].spectrum_bytes);
            build = sbn4::algo::max(build, t.sp[j].forward_bytes);
        }
    transient = sbn4::algo::max(build, subtree_bytes(t, 0, rule.threads ? rule.threads : 1));
}

void seam_setup(shared &sh, frame &st) noexcept {
    const uint64_t leaves = sh.t.c[0].leaves;
    sh.first = st.take<uint64_t>(leaves);
    sh.overlap = st.take<uint64_t>(leaves);
    sh.group_start = st.take<uint64_t>(leaves);
    sh.group_n = st.take<uint64_t>(leaves);
}

// The tree's setup: powers (ascending: the ladder by squares), stored spectra, the root part's batches and scratch.
// Kept until the tree scope of the caller ends.
void tree_setup(shared &sh, part &root) noexcept {
    const tree_shape &t = sh.t;
    const exec &e = root.e;
    unsigned order[max_powers];
    int half[max_powers];
    power_order(t, order, half);
    for (unsigned i = 0; i < t.powers; ++i) {
        const unsigned j = order[i];
        limb *p = e.stack.take<limb>(power_room(t, j, half));
        if (half[j] < 0) radix_power(e, p, t.b, t.power_m[j], root.rule);
        else radix_power_square(e, p, sh.power[half[j]], t.b, t.power_m[half[j]], root.rule);
        sh.power[j] = p;
    }
    for (unsigned j = 0; j < t.powers; ++j) {
        if (!t.stored[j]) continue;
        sh.tables[j] = spectrum_tables(t.sp[j], e.stack, e.team);
        sh.spec[j] = e.stack.take(size_t(t.sp[j].spectrum_bytes), 64);
        spectrum_forward(t.sp[j], sh.tables[j], e, sh.spec[j], sh.power[j], cr::power_limbs(t.b, t.power_m[j]));
    }
    part_setup(root);
}

// Certification of the last group (section 3.6: exact() gives the exact guard word when the computed one is within
// e = 2 of a word boundary) and the seams right to left (section 3.4), after the tree scope has been rewound.
template <class Exact> uint64_t tree_seams(const shared &sh, Exact exact) noexcept {
    const cr::DigitPlan &dp = sh.dp;
    const uint64_t b8 = dp.b8, G = sh.t.c[0].leaves;
    uint64_t g = sh.overlap[G - 1];
    if (g < 2 || g > b8 - 3) {
        const uint64_t x = exact();
        const int c = radix_seam_carry(g, x, b8);
        if (c) radix_step_digits(sh.out + 64 * sh.group_start[G - 1], size_t(64 * sh.group_n[G - 1]), dp, -c);
        g = x;
    }
    for (uint64_t j = G - 1; j-- > 0;) {
        const uint64_t f = word_of(sh.out + 64 * sh.group_start[j + 1], dp);
        const int c = radix_seam_carry(sh.overlap[j], f, b8);
        if (c) radix_step_digits(sh.out + 64 * sh.group_start[j], size_t(64 * sh.group_n[j]), dp, -c);
    }
    return g;
}

// The integer root (section 3.5): Y = (4a + 3) B^(L - tF) / (4 P(F)) within 2 units, by one fp division at grid
// -(L - tF). The dividend is 4 (a + b^(64F)) + 3, b^(64F) = P(F) B^(tF): the quotient gains the integer B^(tF), which
// grid_limbs drops, and the dividend's length no longer depends on a's top zeros. fp's operands (trimmed to their top
// nonzero limbs) then take at most two lengths each, between the logarithm bounds, and the quote covers every pair.
struct int_root {
    size_t pc, ab, na_lo, na_hi, nb_lo, nb_hi;
    int64_t leps, k;
    uint64_t fp_frame;
};
// frames: the fp divisions' quotes too (fp_frame: one query per operand pair, the quote's part); the sizes alone for
// the room and the run (2026-10-31: root_room planning them a second time cost fresh format_int 1-4 %, 10 % at 1448
// limbs).
int_root int_root_of(const tree_shape &t, const mul_rule &rule, bool frames = true) noexcept {
    const node_class &root = t.c[0];
    int_root q;
    q.pc = cr::power_limbs(t.b, t.F);
    q.ab = size_t(t.b.twos) * t.F + q.pc + 1;
    const auto low = [&](const cr::binary_log_bound &l) {   // floor(64 F log2 x) or below
        return uint64_t((static_cast<unsigned __int128>(l.floor_q56) * (64 * t.F)) >> 56);
    };
    q.na_lo = cr::limbs_for_bits(low(t.b.base_bound) + 3);   // 4 b^(64F) <= dividend < 8 b^(64F)
    q.na_hi = cr::limbs_for_bits(cr::power_bits(t.b.base_bound, 64 * t.F) + 3);
    q.nb_lo = cr::limbs_for_bits(low(t.b.odd_bound) + 3);    // 4 P(F)
    q.nb_hi = q.pc + 1;
    q.leps = -int64_t(64) * int64_t(root.L - size_t(t.b.twos) * t.F);
    q.k = 0;
    q.fp_frame = 0;
    for (size_t na = q.na_lo; na <= q.na_hi; ++na)
        for (size_t nb = q.nb_lo; nb <= q.nb_hi; ++nb) {
            const fp::fx A{nullptr, int64_t(na), uint64_t(na)}, Bv{nullptr, int64_t(nb), uint64_t(nb)};
            const int64_t k = fp::div_need(A, Bv, q.leps);
            q.k = sbn4::algo::max(q.k, k);
            if (frames && k > fp_inline_max && int64_t(nb) > fp_short_limbs) {
                fp_plan fpp{};
                if (fp_div_query(k, int64_t(nb), mul_limits{0, rule.threads}, fpp, *rule.tu).ok())
                    q.fp_frame = sbn4::algo::max(q.fp_frame, fpp.frame_bytes);
            }
        }
    return q;
}
// Decimal roots to gen::radix_recip10_max fragments (owner 2026-10-30): R_F = floor(B^E / 5^(64F)) from the table, the
// root floor((4a + 3) R_F / (4 B^(E - k))), k = L - F, one product (an + 1) x |R_F|, within 2 units below (a < B^an <=
// B^(E - k)).
bool recip_root(const tree_shape &t) noexcept { return t.b.base == 10 && t.F <= gen::radix_recip10_max; }
uint64_t recip_root_bytes(const tree_shape &t, size_t an, const mul_rule &rule) noexcept {
    const auto &r = gen::radix_recip10_index[t.F];
    return limbs_bytes(an + 1) + limbs_bytes(an + 1 + r.limbs) + mul_need_of(an + 1, r.limbs, false, rule).frame;
}
void recip_root_run(const exec &e, limb *Y, const tree_shape &t, const limb *a, size_t an, const mul_rule &rule) noexcept {
    const auto &r = gen::radix_recip10_index[t.F];
    const size_t L = t.c[0].L, k = L - t.F, s = size_t(r.exponent) - k;
    SBN4_INVARIANT(r.exponent >= k + an, "radix format: the reciprocal's exponent covers a");
    frame_scope scope(e.stack);
    limb *A = e.stack.take<limb>(an + 1), *T = e.stack.take<limb>(an + 1 + r.limbs);
    A[an] = core::mul_1(A, a, an, 4);
    (void)core::add_1(A, an + 1, 3);
    mul_by_rule(e, T, gen::radix_recip10_limbs + r.offset, r.limbs, A, an + 1, false, rule);
    const size_t tn = an + 1 + r.limbs;
    for (size_t i = 0; i < L; ++i) {   // Y = floor(T / (4 B^s))
        const limb lo = s + i < tn ? T[s + i] : 0, hi = s + i + 1 < tn ? T[s + i + 1] : 0;
        Y[i] = lo >> 2 | hi << 62;
    }
    SBN4_INVARIANT(s + L + 1 > tn || !(T[s + L] >> 2), "radix format: the root below B^L");
}

// The root's room: Y (L limbs); the fp division's result is written into it in place (its guard limb one below Y, its
// top limb the integer B^(tF) above it): k limbs from one below Y.
size_t root_room(const tree_shape &t, const mul_rule &rule) noexcept {
    const size_t L = t.c[0].L;
    return recip_root(t) ? L : sbn4::algo::max(L + 1, size_t(int_root_of(t, rule, false).k));
}
uint64_t int_root_bytes(const tree_shape &t, size_t an, const mul_rule &rule) noexcept {
    if (recip_root(t)) return recip_root_bytes(t, an, rule);
    const int_root q = int_root_of(t, rule);
    return limbs_bytes(q.ab) + limbs_bytes(q.pc + 1) + sbn4::algo::max(radix_power_bytes(t.b, t.F, rule), q.fp_frame);
}
// Y (in room, root_room limbs) = the root; returns Y.
limb *int_root_run(const exec &e, limb *room, const tree_shape &t, const limb *a, size_t an, const mul_rule &rule) noexcept {
    if (recip_root(t)) {
        recip_root_run(e, room, t, a, an, rule);
        return room;
    }
    const node_class &root = t.c[0];
    const int_root q = int_root_of(t, rule, false);
    const size_t off = size_t(t.b.twos) * t.F;
    SBN4_INVARIANT(an <= off + q.pc, "radix format: a below b^(64F)");
    frame_scope scope(e.stack);
    limb *A = e.stack.take<limb>(q.ab), *Bp = e.stack.take<limb>(q.pc + 1);
    radix_power(e, Bp, t.b, t.F, rule);
    std::memcpy(A, a, an * sizeof(limb));
    std::memset(A + an, 0, (q.ab - an) * sizeof(limb));
    A[q.ab - 1] = core::add_n(A + off, A + off, Bp, q.pc);   // a + P(F) B^(tF)
    const limb over = core::mul_1(A, A, q.ab, 4);
    SBN4_INVARIANT(!over, "radix format: the dividend within its room");
    (void)core::add_1(A, q.ab, 3);
    Bp[q.pc] = core::mul_1(Bp, Bp, q.pc, 4);
    size_t na = q.ab, nb = q.pc + 1;
    while (na > 1 && !A[na - 1]) --na;
    while (nb > 1 && !Bp[nb - 1]) --nb;
    SBN4_INVARIANT(na >= q.na_lo && na <= q.na_hi && nb >= q.nb_lo, "radix format: the integer root's operands within the quote");
    fp::fxr o{};
    const status st = fp_div_call(e, o, room, fp::fx{A, int64_t(na), uint64_t(na)}, fp::fx{Bp, int64_t(nb), uint64_t(nb)}, q.leps,
                              *rule.tu);
    SBN4_INVARIANT(st.ok(), "radix format: the integer root's division within the quote");
    (void)st;
    // the result's lowest limb at grid L2 = -(L - tF) - 1, one below Y (grid -(L - tF)); above its length zero
    const int64_t zn = fp::len(o.ns);
    SBN4_INVARIANT(!zn || o.e - zn == -int64_t(root.L - size_t(t.b.twos) * t.F) - 1, "radix format: the root's grid");
    if (size_t(zn) < root.L + 1) exec_zero(e, room + zn, root.L + 1 - size_t(zn));
    return room + 1;
}

}  // namespace

uint64_t radix_format_fraction_bytes(unsigned base, uint64_t digits, size_t yn, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(digits >= 1 && yn >= 1, "radix format: digits and limbs");
    static_assert(sizeof(tree_shape) < 64 * 1024);
    tree_shape t;
    shape_of(t, base, radix_fragments(digits), rule);
    uint64_t kept, transient;
    tree_bytes(t, rule, kept, transient);
    return seam_bytes(t) + padded_bytes(t) + mid_plans_bytes() +
           sbn4::algo::max(kept + (yn < t.c[0].L ? limbs_bytes(t.c[0].L) : 0) + transient,
                           exact_guard_bytes(t, yn, rule));
}

uint64_t radix_format_fraction(const exec &e, uint8_t *out, const limb *y, size_t yn, uint64_t digits,
                               const cr::DigitPlan &dp, const mul_rule &rule, radix_mode mode) noexcept {
    SBN4_REQUIRE(digits >= 1 && yn >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: digits, limbs, base");
    frame_scope scope(e.stack);
    tree_shape t;
    t.mid_plans = e.stack.take<mulmid_plan>(max_mid);
    shape_of(t, dp.base, radix_fragments(digits), rule);
    const node_class &root = t.c[0];
    uint8_t *to = t.F > t.asked ? e.stack.take<uint8_t>(size_t(64 * t.F)) : out;   // a padded tree's digits, then out's
    shared sh(t, dp, rule.tu, to, rule.lean, rule.ntt_lean);
    seam_setup(sh, e.stack);
    {
        frame_scope tree_sc(e.stack);
        part root_part(e, sh);
        root_part.rule = rule;
        tree_setup(sh, root_part);
        const limb *Y = y + (yn > root.L ? yn - root.L : 0);   // the root: f's top L limbs (truncated), zero-padded below
        if (yn < root.L) {
            limb *Z = e.stack.take<limb>(root.L);
            std::memset(Z, 0, (root.L - yn) * sizeof(limb));
            std::memcpy(Z + (root.L - yn), y, yn * sizeof(limb));
            Y = Z;
        }
        node(root_part, 0, Y, 0, 0);
        flush_all(root_part);
    }
    // both modes certify the last group (2026-11-07: ENCLOSED did not, so its seams' induction had no exact start over
    // two or more groups, contract 03): tree scope rewound so exact_guard does not stack on powers/spectra
    const uint64_t g = tree_seams(sh, [&] { return exact_guard(e, t, y, yn, dp.b8, rule); });
    const uint64_t certified = mode == radix_mode::exact ? digits : radix_enclosed_digits(to, digits, t.F, g, dp);
    if (to != out) std::memcpy(out, to, size_t(64 * t.asked));
    return certified;
}

uint64_t radix_int_fragments(unsigned base, size_t an) noexcept {
    return radix_fragments(cr::integer_digit_capacity(uint64_t(64) * an, base));
}

uint64_t radix_format_int_bytes(unsigned base, size_t an, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(an >= 1, "radix format: an integer of at least one limb");
    tree_shape t;
    shape_of(t, base, radix_int_fragments(base, an), rule);
    uint64_t kept, transient;
    tree_bytes(t, rule, kept, transient);
    return limbs_bytes(root_room(t, rule)) + padded_bytes(t) + mid_plans_bytes() +
           sbn4::algo::max(int_root_bytes(t, an, rule), seam_bytes(t) + kept + transient);
}

size_t radix_format_int(const exec &e, uint8_t *out, const limb *a, size_t an, const cr::DigitPlan &dp,
                        const mul_rule &rule) noexcept {
    SBN4_REQUIRE(an >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: an >= 1, a base 3..63 not a power of two");
    frame_scope scope(e.stack);
    tree_shape t;
    t.mid_plans = e.stack.take<mulmid_plan>(max_mid);
    shape_of(t, dp.base, radix_int_fragments(dp.base, an), rule);
    uint8_t *to = t.F > t.asked ? e.stack.take<uint8_t>(size_t(64 * t.F)) : out;   // a padded tree: leading zeros first
    limb *Y = int_root_run(e, e.stack.take<limb>(root_room(t, rule)), t, a, an, rule);
    shared sh(t, dp, rule.tu, to, rule.lean, rule.ntt_lean);
    seam_setup(sh, e.stack);
    {
        frame_scope tree_sc(e.stack);
        part root_part(e, sh);
        root_part.rule = rule;
        tree_setup(sh, root_part);
        node(root_part, 0, Y, 0, 0);
        flush_all(root_part);
    }
    const uint64_t b8 = dp.b8;
    (void)tree_seams(sh, [&] { return 3 * b8 / 4; });   // frac((a + 3/4) / b^(64F) b^(64F)) = 3/4 exactly
    const size_t count = size_t(64 * t.asked), lead = size_t(64 * (t.F - t.asked));
    const uint8_t zero = dp.encode[0];
    for (size_t j = 0; j < lead; ++j) SBN4_INVARIANT(to[j] == zero, "radix format: a below b^(64F)");
    if (to != out) std::memcpy(out, to + lead, count);
    size_t first = 0;
    while (first < count && out[first] == zero) ++first;
    return first;
}

// The integer by the serial leaf (v3's integer_scaled): the same root, then core::radix::serial_fraction_emit over its L
// limbs for 64 F digits, exact (the root is within 2 units of B^-L of (a + 3/4) / b^(64F), far below the digits' 1/4).
namespace {
void root_shape(tree_shape &t, unsigned base, size_t an) noexcept {   // the root's class alone: what int_root_of reads
    (void)cr::base_info_of(base, t.b);
    t.F = t.seed = radix_int_fragments(base, an);
    t.c[0] = node_class{};
    t.c[0].n = t.F;
    t.c[0].L = cr::node_limbs(t.b, t.F);
    t.count = 1;
}
}  // namespace

uint64_t radix_format_int_serial_bytes(unsigned base, size_t an, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(an >= 1, "radix format: an integer of at least one limb");
    tree_shape t;
    root_shape(t, base, an);
    const size_t L = t.c[0].L;
    return limbs_bytes(root_room(t, rule)) +
           sbn4::algo::max(int_root_bytes(t, an, rule), limbs_bytes(cr::serial_fraction_words(L, 64 * t.F, base)));
}

size_t radix_format_int_serial(const exec &e, uint8_t *out, const limb *a, size_t an, const cr::DigitPlan &dp,
                               const mul_rule &rule) noexcept {
    SBN4_REQUIRE(an >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: an >= 1, a base 3..63 not a power of two");
    frame_scope scope(e.stack);
    tree_shape t;
    root_shape(t, dp.base, an);
    const size_t L = t.c[0].L, count = size_t(64 * t.F);
    limb *Y = int_root_run(e, e.stack.take<limb>(root_room(t, rule)), t, a, an, rule);
    limb *work = e.stack.take<limb>(cr::serial_fraction_words(L, count, dp.base));
    cr::serial_fraction_emit(out, nullptr, Y, L, count, 0, dp, work);
    size_t first = 0;
    while (first < count && out[first] == dp.encode[0]) ++first;
    return first;
}

}  // namespace sbn4::plan
