// SPDX-License-Identifier: LGPL-3.0-or-later
// Fraction formatting by the scaled remainder tree (plan/radix_format.hpp, docs/design/radix.md section 3).
#include "plan/radix_format.hpp"
#include "core/word.hpp"
#include "plan/fold.hpp"
#include "plan/mulmid.hpp"
#include "plan/radix_powers.hpp"
#include <algorithm>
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

// One node size of the tree (all nodes of n fragments split alike).
struct node_class {
    uint64_t n = 0, nl = 0;   // fragments, the left child's
    size_t L = 0;             // limbs of the value
    bool leaf = false;
    int left = -1, right = -1;
    unsigned power = 0;       // index of P(nl) in the tree's powers
    size_t p = 0, Lr = 0, an = 0;
    bool pad = false;         // w < p: the middle product's operand is zero-padded below
    uint64_t middle = 0;      // the middle product's frame
    uint64_t bytes = 0;       // the subtree's frame
    uint64_t leaves = 0;      // leaf groups in the subtree
    int batch = -1;           // leaf: its batch
};

struct tree_shape {
    cr::base_info b;
    uint64_t F = 0, seed = 0;
    node_class c[max_classes];
    unsigned count = 0;
    uint64_t power_m[max_powers];
    unsigned powers = 0;
    int batch_class[max_batches];
    unsigned batches = 0;
    bool ok = true;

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
        node_class k;
        k.n = n;
        k.L = cr::node_limbs(b, n);
        k.leaf = n <= leaf_fragments && k.L <= leaf_limbs;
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

void shape_of(tree_shape &t, unsigned base, uint64_t F, const mul_rule &rule) noexcept {
    (void)cr::base_info_of(base, t.b);
    t.F = F;
    t.seed = F;
    while (t.seed > leaf_fragments) t.seed = (t.seed + 1) / 2;
    (void)t.classify(F, rule);
}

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
    batch batches[max_batches];
    frame *leaf_space;
    uint64_t *first, *overlap, *group_start, *group_n;
    uint64_t groups;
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
    mulmid_plan mp;
    (void)mulmid_query(k.an, k.p, mul_limits{0, r.rule.threads}, mp, *r.rule.tu);
    mulmid_execute(mp, r.e, R, a, r.power[k.power], *r.rule.tu);
    node(r, k.right, R + 1, s + k.nl);
}

}  // namespace

uint64_t radix_format_fraction_bytes(unsigned base, uint64_t digits, size_t yn, const mul_rule &rule) noexcept {
    SBN4_REQUIRE(digits >= 1 && yn >= 1, "radix format: digits and limbs");
    static_assert(sizeof(tree_shape) < 64 * 1024);
    tree_shape t;
    shape_of(t, base, radix_fragments(digits), rule);
    const node_class &root = t.c[0];
    uint64_t bytes = 0, build = 0;
    unsigned order[max_powers];
    int half[max_powers];
    power_order(t, order, half);
    for (unsigned j = 0; j < t.powers; ++j) {
        bytes += limbs_bytes(power_room(t, j, half));
        build = std::max(build, half[j] < 0 ? radix_power_bytes(t.b, t.power_m[j], rule)
                                            : radix_power_square_bytes(t.b, t.power_m[half[j]], rule));
    }
    uint64_t leaf_scratch = 0;
    for (unsigned j = 0; j < t.batches; ++j) {
        const node_class &k = t.c[t.batch_class[j]];
        bytes += batch_bytes(k);
        leaf_scratch = std::max<uint64_t>(leaf_scratch, cr::fraction_block_tree_scratch_bytes(unsigned(k.L), unsigned(k.n)));
    }
    bytes += take_bytes(leaf_scratch) + 4 * limbs_bytes(root.leaves) + (yn < root.L ? limbs_bytes(root.L) : 0);
    return bytes + std::max({build, root.bytes, exact_guard_bytes(t, yn, rule)});
}

void radix_format_fraction(const exec &e, uint8_t *out, const limb *y, size_t yn, uint64_t digits, const cr::DigitPlan &dp,
                           const mul_rule &rule) noexcept {
    SBN4_REQUIRE(digits >= 1 && yn >= 1 && dp.base >= 3 && (dp.base & (dp.base - 1)), "radix format: digits, limbs, base");
    frame_scope scope(e.stack);
    tree_shape t;
    shape_of(t, dp.base, radix_fragments(digits), rule);
    const node_class &root = t.c[0];
    run r{e, t, dp, rule, out, {}, {}, nullptr, nullptr, nullptr, nullptr, nullptr, 0};
    unsigned order[max_powers];   // the tree's powers, ascending: the ladder by squares
    int half[max_powers];
    power_order(t, order, half);
    for (unsigned i = 0; i < t.powers; ++i) {
        const unsigned j = order[i];
        limb *p = e.stack.take<limb>(power_room(t, j, half));
        if (half[j] < 0) radix_power(e, p, t.b, t.power_m[j], rule);
        else radix_power_square(e, p, r.power[half[j]], t.b, t.power_m[half[j]], rule);
        r.power[j] = p;
    }
    size_t leaf_scratch = 0;
    for (unsigned j = 0; j < t.batches; ++j) {
        const node_class &k = t.c[t.batch_class[j]];
        r.batches[j].values = e.stack.take<limb>(batch_lanes * ((k.L + 7) & ~size_t(7)));
        r.batches[j].count = 0;
        leaf_scratch = std::max(leaf_scratch, cr::fraction_block_tree_scratch_bytes(unsigned(k.L), unsigned(k.n)));
    }
    frame leaf_space(e.stack.take(leaf_scratch, 64), leaf_scratch);
    r.leaf_space = &leaf_space;
    r.first = e.stack.take<uint64_t>(root.leaves);
    r.overlap = e.stack.take<uint64_t>(root.leaves);
    r.group_start = e.stack.take<uint64_t>(root.leaves);
    r.group_n = e.stack.take<uint64_t>(root.leaves);
    const limb *Y = y + (yn > root.L ? yn - root.L : 0);   // the root: f's top L limbs (truncated), zero-padded below
    if (yn < root.L) {
        limb *Z = e.stack.take<limb>(root.L);
        std::memset(Z, 0, (root.L - yn) * sizeof(limb));
        std::memcpy(Z + (root.L - yn), y, yn * sizeof(limb));
        Y = Z;
    }
    node(r, 0, Y, 0);
    for (unsigned j = 0; j < t.batches; ++j) flush(r, j);
    // certification of the last group (section 3.6), then the seams right to left (section 3.4)
    const uint64_t b8 = dp.b8, G = r.groups, F = t.F;
    const uint64_t g = r.overlap[G - 1];
    if (g < 2 || g > b8 - 3) {
        const uint64_t exact = exact_guard(e, t, y, yn, b8, rule);
        const int c = radix_seam_carry(g, exact, b8);
        if (c) radix_step_digits(out + 64 * r.group_start[G - 1], size_t(64 * r.group_n[G - 1]), dp, -c);
    }
    for (uint64_t j = G - 1; j-- > 0;) {
        const uint64_t f = word_of(out + 64 * r.group_start[j + 1], dp);
        const int c = radix_seam_carry(r.overlap[j], f, b8);
        if (c) radix_step_digits(out + 64 * r.group_start[j], size_t(64 * r.group_n[j]), dp, -c);
    }
    (void)F;
}

}  // namespace sbn4::plan
