// SPDX-License-Identifier: LGPL-3.0-or-later
// Fraction formatting by the scaled remainder tree (plan/radix_format.hpp, docs/design/radix.md section 3).
#include "plan/radix_format.hpp"
#include "core/word.hpp"
#include "api/fp.hpp"
#include "plan/fold.hpp"
#include "plan/fp.hpp"
#include "plan/residue.hpp"
#include "plan/mulmid.hpp"
#include "plan/radix_powers.hpp"
#include "plan/spectrum.hpp"
#include "gen/radix_recip10.hpp"
#include <algorithm>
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
constexpr unsigned max_classes = 160, max_powers = 64, max_batches = 16, batch_lanes = 8;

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
    uint64_t middle;          // the middle product's frame
    uint64_t bytes;           // the subtree's frame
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
    uint64_t nodes[max_classes];        // the tree's nodes of each class
    bool stored[max_powers];            // P(m)'s spectrum stored (plan_spectra)
    spectrum_plan sp[max_powers];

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
        mulmid_plan mp;
        SBN4_INVARIANT(mulmid_query(k.an, k.p, mul_limits{0, rule.threads}, mp, *rule.tu).ok(),
                       "radix format: the split's middle product");
        k.middle = mp.frame_bytes;
        const unsigned at = count++;
        c[at] = k;
        const int l = classify(nl, rule), r = classify(n - nl, rule);
        node_class &me = c[at];
        me.left = l, me.right = r;
        me.leaves = c[l].leaves + c[r].leaves;
        me.bytes = std::max(c[l].bytes, limbs_bytes(me.Lr + 1) + (me.pad ? limbs_bytes(me.an) : 0) +
                                            std::max(me.middle, c[r].bytes));
        return int(at);
    }
};

// The powers whose middle products run on their stored spectra (docs/design/radix.md section 4: every node of a level
// multiplies by the same P): those at least four nodes use, or two of at least 1024 limbs (ab_spectra*), where the
// middle product's route is PQ16 (its ring or fold;
// spectrum_query_on with every class's use, on the route's ranks). Then the subtrees' frames again, with the
// applications' frames for those.
constexpr size_t stored_min_limbs = 192;   // below it the middle product's route is never PQ16 (no query)
void plan_spectra(tree_shape &t, const mul_rule &rule) noexcept {
    bool any = false;
    for (unsigned j = 0; j < t.powers; ++j) {
        t.stored[j] = false;
        any = any || cr::power_limbs(t.b, t.power_m[j]) >= stored_min_limbs;
    }
    if (!any) return;   // classify's frames stand
    unsigned order[max_classes];   // by decreasing size: a class's parents come first
    for (unsigned j = 0; j < t.count; ++j) order[j] = j, t.nodes[j] = 0;
    std::sort(order, order + t.count, [&](unsigned x, unsigned y) { return t.c[x].n > t.c[y].n; });
    t.nodes[0] = 1;
    for (unsigned i = 0; i < t.count; ++i) {
        const node_class &k = t.c[order[i]];
        if (!k.leaf) t.nodes[k.left] += t.nodes[order[i]], t.nodes[k.right] += t.nodes[order[i]];
    }
    for (unsigned j = 0; j < t.powers; ++j) {
        t.stored[j] = false;
        spectrum_use uses[max_classes];
        unsigned nu = 0;
        uint64_t total = 0;
        size_t an = 0, p = 0;
        for (unsigned i = 0; i < t.count; ++i) {
            const node_class &k = t.c[i];
            if (k.leaf || k.power != j) continue;
            uses[nu++] = {uint64_t(k.an), uint64_t(k.p), spectrum_mode::middle};
            total += t.nodes[i];
            an = std::max(an, k.an), p = k.p;
        }
        if (total < 2 || (total < 4 && p < 1024) || p < stored_min_limbs) continue;   // two small uses do not repay it
        mulmid_plan mp;
        if (!mulmid_query(an, p, mul_limits{0, rule.threads}, mp, *rule.tu).ok() ||
            (mp.tier != uint8_t(mulmid_tier::pq16_ring) && mp.tier != uint8_t(mulmid_tier::pq16_fold)))
            continue;
        const unsigned w = mp.product.width >= 8 ? 8 : mp.product.width >= 4 ? 4 : mp.product.width >= 2 ? 2 : 1;
        t.stored[j] = spectrum_query_on(plan_shape(mp.product), uses, nu, t.sp[j], *rule.tu, w).ok();
    }
    for (unsigned i = t.count; i-- > 0;) {   // children first
        node_class &k = t.c[order[i]];
        if (k.leaf) continue;
        const uint64_t middle = t.stored[k.power] ? t.sp[k.power].apply_bytes : k.middle;
        k.bytes = std::max(t.c[k.left].bytes, limbs_bytes(k.Lr + 1) + (k.pad ? limbs_bytes(k.an) : 0) +
                                                  std::max(middle, t.c[k.right].bytes));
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
    plan_spectra(t, rule);
}

// A padded tree's digit buffer (its digits beyond the asked ones, or before them for an integer, go there first).
uint64_t padded_bytes(const tree_shape &t) noexcept { return t.F > t.asked ? take_bytes(64 * t.F) : 0; }

// The powers in ascending order; each P(m) whose P(m / 2) is among them is its square (the ladder s0 2^j), the others
// (s0 itself, 2^i for the small nodes) by radix_power. half[j]: the index of P(m / 2), or -1.
void power_order(const tree_shape &t, unsigned *order, int *half) noexcept {
    for (unsigned j = 0; j < t.powers; ++j) order[j] = j;
    std::sort(order, order + t.powers, [&](unsigned x, unsigned y) { return t.power_m[x] < t.power_m[y]; });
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
    return limbs_bytes(pc) + std::max(radix_power_bytes(t.b, t.F, rule), limbs_bytes(k + 1) + mullo_need(yn, pc, k, false, rule).frame);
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

struct run {
    const exec &e;
    const tree_shape &t;
    const cr::DigitPlan &dp;
    const mul_rule &rule;
    uint8_t *out;
    const limb *power[max_powers];
    const void *tables[max_powers];   // the stored spectra's tables and spectra (tree_setup)
    void *spec[max_powers];
    batch batches[max_batches];
    frame *leaf_space;
    uint64_t *first, *overlap, *group_start, *group_n;
    uint64_t groups;

    // The powers and batches stay uninitialized (6.9 KB; tree_setup fills the ones the tree uses).
    run(const exec &e_, const tree_shape &t_, const cr::DigitPlan &dp_, const mul_rule &rule_, uint8_t *out_) noexcept
        : e(e_), t(t_), dp(dp_), rule(rule_), out(out_), leaf_space(nullptr), first(nullptr), overlap(nullptr),
          group_start(nullptr), group_n(nullptr), groups(0) {}
};

void flush(run &r, unsigned j) noexcept {
    batch &q = r.batches[j];
    if (!q.count) return;
    cr::emit_fraction_block_tree(q.blocks, q.count, r.dp, cr::fraction_block_plan(r.dp.base), *r.leaf_space);
    q.count = 0;
}

void node(run &r, int ci, const limb *Y, uint64_t s) noexcept {
    const node_class &k = r.t.c[ci];
    if (k.leaf) {
        batch &q = r.batches[k.batch];
        const size_t stride = (k.L + 7) & ~size_t(7);
        limb *v = q.values + q.count * stride;
        std::memcpy(v, Y, k.L * sizeof(limb));
        const uint64_t g = r.groups++;
        r.group_start[g] = s, r.group_n[g] = k.n;
        q.blocks[q.count++] = {v, unsigned(k.L), unsigned(k.n), r.out + 64 * s, r.first + g, r.overlap + g};
        if (q.count == batch_lanes) flush(r, unsigned(k.batch));
        return;
    }
    const node_class &l = r.t.c[k.left];
    node(r, k.left, Y + (k.L - l.L), s);
    frame_scope scope(r.e.stack);
    const size_t top = k.L - size_t(r.t.b.twos) * k.nl, w = top - k.Lr;
    const limb *a;
    if (k.pad) {
        limb *A = r.e.stack.take<limb>(k.an);
        const size_t zeros = k.p - w;
        std::memset(A, 0, zeros * sizeof(limb));
        std::memcpy(A + zeros, Y, top * sizeof(limb));
        a = A;
    } else {
        a = Y + (w - k.p);
    }
    limb *R = r.e.stack.take<limb>(k.Lr + 1);
    if (r.t.stored[k.power]) {
        spectrum_apply(r.t.sp[k.power], r.tables[k.power], r.e, R, a, k.an, r.spec[k.power], r.power[k.power], k.p,
                       spectrum_mode::middle, *r.rule.tu);
    } else {
        mulmid_plan mp;
        (void)mulmid_query(k.an, k.p, mul_limits{0, r.rule.threads}, mp, *r.rule.tu);
        mulmid_execute(mp, r.e, R, a, r.power[k.power], *r.rule.tu);
    }
    node(r, k.right, R + 1, s + k.nl);
}

// The bytes every tree run keeps (its powers, leaf batches and scratch, the groups' seam words) and the largest of its
// transient phases besides the root's: building the powers, the nodes.
void tree_bytes(const tree_shape &t, const mul_rule &rule, uint64_t &kept, uint64_t &transient) noexcept {
    const node_class &root = t.c[0];
    uint64_t build = 0;
    unsigned order[max_powers];
    int half[max_powers];
    power_order(t, order, half);
    kept = 0;
    for (unsigned j = 0; j < t.powers; ++j) {
        kept += limbs_bytes(power_room(t, j, half));
        build = std::max(build, half[j] < 0 ? radix_power_bytes(t.b, t.power_m[j], rule)
                                            : radix_power_square_bytes(t.b, t.power_m[half[j]], rule));
    }
    uint64_t leaf_scratch = 0;
    for (unsigned j = 0; j < t.batches; ++j) {
        const node_class &k = t.c[t.batch_class[j]];
        kept += batch_bytes(k);
        leaf_scratch = std::max<uint64_t>(leaf_scratch, cr::fraction_block_tree_scratch_bytes(unsigned(k.L), unsigned(k.n)));
    }
    kept += take_bytes(leaf_scratch) + 4 * limbs_bytes(root.leaves);
    for (unsigned j = 0; j < t.powers; ++j)
        if (t.stored[j]) {
            kept += t.sp[j].table_bytes + take_bytes(t.sp[j].spectrum_bytes);
            build = std::max(build, t.sp[j].forward_bytes);
        }
    transient = std::max(build, root.bytes);
}

// The tree's setup: powers (ascending: the ladder by squares), leaf batches, scratch, seam words. Kept until the scope
// of the caller ends.
void tree_setup(run &r, frame &leaf_space_out) noexcept {
    const tree_shape &t = r.t;
    const exec &e = r.e;
    unsigned order[max_powers];
    int half[max_powers];
    power_order(t, order, half);
    for (unsigned i = 0; i < t.powers; ++i) {
        const unsigned j = order[i];
        limb *p = e.stack.take<limb>(power_room(t, j, half));
        if (half[j] < 0) radix_power(e, p, t.b, t.power_m[j], r.rule);
        else radix_power_square(e, p, r.power[half[j]], t.b, t.power_m[half[j]], r.rule);
        r.power[j] = p;
    }
    for (unsigned j = 0; j < t.powers; ++j) {   // the stored spectra
        if (!t.stored[j]) continue;
        r.tables[j] = spectrum_tables(t.sp[j], e.stack, e.team);
        r.spec[j] = e.stack.take(size_t(t.sp[j].spectrum_bytes), 64);
        spectrum_forward(t.sp[j], r.tables[j], e, r.spec[j], r.power[j], cr::power_limbs(t.b, t.power_m[j]));
    }
    size_t leaf_scratch = 0;
    for (unsigned j = 0; j < t.batches; ++j) {
        const node_class &k = t.c[t.batch_class[j]];
        r.batches[j].values = e.stack.take<limb>(batch_lanes * ((k.L + 7) & ~size_t(7)));
        r.batches[j].count = 0;
        leaf_scratch = std::max(leaf_scratch, cr::fraction_block_tree_scratch_bytes(unsigned(k.L), unsigned(k.n)));
    }
    leaf_space_out = frame(e.stack.take(leaf_scratch, 64), leaf_scratch);
    r.leaf_space = &leaf_space_out;
    const uint64_t leaves = t.c[0].leaves;
    r.first = e.stack.take<uint64_t>(leaves);
    r.overlap = e.stack.take<uint64_t>(leaves);
    r.group_start = e.stack.take<uint64_t>(leaves);
    r.group_n = e.stack.take<uint64_t>(leaves);
}

// The nodes from the root Y, then the certification of the last group (section 3.6, settle: exact() gives the exact
// guard word when the computed one is within e = 2 of a word boundary) and the seams right to left (section 3.4).
// Returns the last group's computed guard word.
template <class Exact> uint64_t tree_digits(run &r, const limb *Y, bool settle, Exact exact) noexcept {
    node(r, 0, Y, 0);
    for (unsigned j = 0; j < r.t.batches; ++j) flush(r, j);
    const cr::DigitPlan &dp = r.dp;
    const uint64_t b8 = dp.b8, G = r.groups;
    const uint64_t g = r.overlap[G - 1];
    if (settle && (g < 2 || g > b8 - 3)) {
        const int c = radix_seam_carry(g, exact(), b8);
        if (c) radix_step_digits(r.out + 64 * r.group_start[G - 1], size_t(64 * r.group_n[G - 1]), dp, -c);
    }
    for (uint64_t j = G - 1; j-- > 0;) {
        const uint64_t f = word_of(r.out + 64 * r.group_start[j + 1], dp);
        const int c = radix_seam_carry(r.overlap[j], f, b8);
        if (c) radix_step_digits(r.out + 64 * r.group_start[j], size_t(64 * r.group_n[j]), dp, -c);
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
int_root int_root_of(const tree_shape &t, const mul_rule &rule) noexcept {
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
            q.k = std::max(q.k, k);
            if (k > fp_inline_max && int64_t(nb) > fp_short_limbs) {
                fp_plan fpp{};
                if (fp_div_query(k, int64_t(nb), mul_limits{0, rule.threads}, fpp, *rule.tu).ok())
                    q.fp_frame = std::max(q.fp_frame, fpp.frame_bytes);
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

uint64_t int_root_bytes(const tree_shape &t, size_t an, const mul_rule &rule) noexcept {
    if (recip_root(t)) return recip_root_bytes(t, an, rule);
    const int_root q = int_root_of(t, rule);
    return limbs_bytes(q.ab) + limbs_bytes(q.pc + 1) + limbs_bytes(uint64_t(q.k)) +
           std::max(radix_power_bytes(t.b, t.F, rule), q.fp_frame);
}
void int_root_run(const exec &e, limb *Y, const tree_shape &t, const limb *a, size_t an, const mul_rule &rule) noexcept {
    if (recip_root(t)) return recip_root_run(e, Y, t, a, an, rule);
    const node_class &root = t.c[0];
    const int_root q = int_root_of(t, rule);
    const size_t off = size_t(t.b.twos) * t.F;
    SBN4_INVARIANT(an <= off + q.pc, "radix format: a below b^(64F)");
    frame_scope scope(e.stack);
    limb *A = e.stack.take<limb>(q.ab), *Bp = e.stack.take<limb>(q.pc + 1), *z = e.stack.take<limb>(size_t(q.k));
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
    const status st = fp::div(e, o, z, fp::fx{A, int64_t(na), uint64_t(na)}, fp::fx{Bp, int64_t(nb), uint64_t(nb)}, q.leps,
                              *rule.tu);
    SBN4_INVARIANT(st.ok(), "radix format: the integer root's division within the quote");
    (void)st;
    grid_limbs(Y, root.L, z, o, -int64_t(root.L - size_t(t.b.twos) * t.F));
}

}  // namespace

uint64_t radix_format_fraction_bytes(unsigned base, uint64_t digits, size_t yn, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(digits >= 1 && yn >= 1, "radix format: digits and limbs");
    static_assert(sizeof(tree_shape) < 64 * 1024);
    tree_shape t;
    shape_of(t, base, radix_fragments(digits), rule);
    uint64_t kept, transient;
    tree_bytes(t, rule, kept, transient);
    return kept + (yn < t.c[0].L ? limbs_bytes(t.c[0].L) : 0) + padded_bytes(t) +
           std::max(transient, exact_guard_bytes(t, yn, rule));
}

uint64_t radix_format_fraction(const exec &e, uint8_t *out, const limb *y, size_t yn, uint64_t digits,
                               const cr::DigitPlan &dp, const mul_rule &rule, radix_mode mode) noexcept {
    SBN4_REQUIRE(digits >= 1 && yn >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: digits, limbs, base");
    frame_scope scope(e.stack);
    tree_shape t;
    shape_of(t, dp.base, radix_fragments(digits), rule);
    const node_class &root = t.c[0];
    uint8_t *to = t.F > t.asked ? e.stack.take<uint8_t>(size_t(64 * t.F)) : out;   // a padded tree's digits, then out's
    run r(e, t, dp, rule, to);
    frame leaf_space(nullptr, 0);
    tree_setup(r, leaf_space);
    const limb *Y = y + (yn > root.L ? yn - root.L : 0);   // the root: f's top L limbs (truncated), zero-padded below
    if (yn < root.L) {
        limb *Z = e.stack.take<limb>(root.L);
        std::memset(Z, 0, (root.L - yn) * sizeof(limb));
        std::memcpy(Z + (root.L - yn), y, yn * sizeof(limb));
        Y = Z;
    }
    const bool exact = mode == radix_mode::exact;
    const uint64_t g = tree_digits(r, Y, exact, [&] { return exact_guard(e, t, y, yn, dp.b8, rule); });
    const uint64_t certified = exact ? digits : radix_enclosed_digits(to, digits, t.F, g, dp);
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
    return kept + limbs_bytes(t.c[0].L) + padded_bytes(t) + std::max(transient, int_root_bytes(t, an, rule));
}

size_t radix_format_int(const exec &e, uint8_t *out, const limb *a, size_t an, const cr::DigitPlan &dp,
                        const mul_rule &rule) noexcept {
    SBN4_REQUIRE(an >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: an >= 1, a base 3..63 not a power of two");
    frame_scope scope(e.stack);
    tree_shape t;
    shape_of(t, dp.base, radix_int_fragments(dp.base, an), rule);
    const node_class &root = t.c[0];
    uint8_t *to = t.F > t.asked ? e.stack.take<uint8_t>(size_t(64 * t.F)) : out;   // a padded tree: leading zeros first
    run r(e, t, dp, rule, to);
    frame leaf_space(nullptr, 0);
    tree_setup(r, leaf_space);
    limb *Y = e.stack.take<limb>(root.L);
    int_root_run(e, Y, t, a, an, rule);
    const uint64_t b8 = dp.b8;
    (void)tree_digits(r, Y, true, [&] { return 3 * b8 / 4; });   // frac((a + 3/4) / b^(64F) b^(64F)) = 3/4 exactly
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
    return limbs_bytes(L) + std::max(int_root_bytes(t, an, rule), limbs_bytes(cr::serial_fraction_words(L, 64 * t.F, base)));
}

size_t radix_format_int_serial(const exec &e, uint8_t *out, const limb *a, size_t an, const cr::DigitPlan &dp,
                               const mul_rule &rule) noexcept {
    SBN4_REQUIRE(an >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: an >= 1, a base 3..63 not a power of two");
    frame_scope scope(e.stack);
    tree_shape t;
    root_shape(t, dp.base, an);
    const size_t L = t.c[0].L, count = size_t(64 * t.F);
    limb *Y = e.stack.take<limb>(L);
    int_root_run(e, Y, t, a, an, rule);
    limb *work = e.stack.take<limb>(cr::serial_fraction_words(L, count, dp.base));
    cr::serial_fraction_emit(out, nullptr, Y, L, count, 0, dp, work);
    size_t first = 0;
    while (first < count && out[first] == dp.encode[0]) ++first;
    return first;
}

}  // namespace sbn4::plan
