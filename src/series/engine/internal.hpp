// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting engine's internal interface (docs/design/layout.md 4.3): the context of a tree (ctx), its rooms
// and shared types, and the functions its files call across one another.
#pragma once
#include "series/engine.hpp"
#include "series/cancel/cancel.hpp"
#include "series/cancel/factored.hpp"
#include "series/ops.hpp"
#include "api/mul.hpp"
#include "common/check.hpp"
#include "common/machine.hpp"
#include "plan/linear.hpp"
#include "plan/slot.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "plan/tune.hpp"
#include "common/algo.hpp"
#include <cmath>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

namespace sbn4::series::engine {

using u128 = unsigned __int128;
using plan::ntt48_plan;
using plan::spectrum_mode;
using plan::spectrum_plan;
using plan::spectrum_use;
constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }
inline void trim(value &v) noexcept {
    while (v.n && !v.p[v.n - 1]) --v.n;
    if (!v.n) v.neg = 0, v.e2 = 0;
}
// The account's envelope samples (site) on a grid of 1/8 octave in each side, shared by an account's sites of similar
// shapes: a direct-mapped cache of their needs by (loaded, width, grid indices).
struct need_cache {
    static constexpr unsigned size = 1024;
    struct raw {   // a mul_need without its initializers (valid where its key is set)
        uint64_t frame, stack;
        unsigned width;
    };
    uint32_t key[size];   // 0: empty
    raw need[size];
    need_cache() noexcept { std::memset(key, 0, sizeof key); }   // (the keys only: 4 KB an account, not 32)
};
// the bits of |a(k)| at most (k < 2^62): the leaf's room and the first look's bound (wide: a_words limbs a coefficient)
inline constexpr uint64_t a_bits(const series_term &t) noexcept {
    return 128 + 64 * uint64_t(t.a_degree) + (t.a_words >= 2 ? 64 * uint64_t(t.a_words) : 0);
}
struct diff_gen;
struct ctx {
    const series_facts &F;
    merge_program prog;
    series_tree opt;
    const exec *e;          // nullptr: accounting only
    const plan::tuning *tu;
    plan::mul_rule rule;    // the products' (threads: the exec's team width)
    uint64_t leaf;
    merge_route route;
    unsigned width;         // rule.threads
    uint64_t at = 0, peak = 0;
    uint64_t stack = 0;     // the account: the stack every team worker needs (the products', the fork parts')
    double ns = 0;          // the account: the estimate of its trees and the chain's products
    need_cache *cache = nullptr;   // the account's envelope samples (nullptr: none kept)
    const cancel_plan *cp = nullptr;      // the tree's cancellation (series/cancel.hpp; nullptr: none)
    const cancel_prog *ct = nullptr;      // its progressions (a run's)
    bool cancel_on = false;               // the serial subtree cancels (its feed and scratch taken)
    cancel_feed *feed = nullptr;          // the serial subtree's exponent sieve (a run's)
    uint8_t *rows_q = nullptr, *rows_r = nullptr;   // a cancelling node's rows (a run's)
    uint8_t *rec = nullptr;               // its records (a run's)
    uint32_t rec_count = 0;               // records emitted by the last cancelling root in snode
    // Upper-tree factored cancellation (SieveDivExact, series/cancel/factored.hpp): prepared once per tree/chain
    const fac_forms *ff = nullptr;
    const fac_prog_table *fpt = nullptr;
    fac_prog_counts fpc{};
    uint32_t fac_nprimes = 0;             // upper bound of fpt->nprimes (available in both account and run)
    uint32_t fac_nsmall = 0;              // upper bound of fpt->nsmall_primes
    uint64_t fac_max_cancel = 0;          // max prime that can cancel in the tree
    uint64_t fac_span = 0;                // max node length for factored cancellation (0: off)
    uint64_t fac_min_terms = 0;           // min block length for factored cancellation
    uint64_t tree_len = 0;                // full tree length (for depth-to-root K in SieveDivExact)
    bool fac_on = false;                  // active inside serial_root (cursor allocated)
    fac_prog_cursor *fpcur = nullptr;
    bool own_root = false;                // the serial subtree's root rooms are store_room's (a fork's child)
    diff_gen *gen = nullptr;              // the serial subtree's leaf parts by differences (exact_batch; a run's)
    series_small *record = nullptr;       // the one block's decisions: the account records them (bsplit.md 9.2 D)
    const series_small *use = nullptr;    // or the run reads them
    uint64_t small_a = 0, small_b = 0;    // the block they belong to (its tree's root)
    bool small_root(uint64_t a, uint64_t b) const noexcept { return a == small_a && b == small_b; }
    bounds_memo *memo = nullptr;          // the node bounds asked for (bsplit.md 9.2 D): the entry point's, shared by the
                                          // contexts of its thread (an account's parts); a fork part's its own
    ctx(const series_facts &f, const series_tree &o, const exec *ex, unsigned threads,
        const plan::tuning &t = plan::default_tuning()) noexcept
        : F(f), prog(merge_program_of(f.kind)), opt(o), e(ex), tu(&t),
          rule{&t, sbn4::algo::max(threads, 1u), false, false, nullptr, o.ntt_lean},
          leaf(sbn4::algo::max<uint64_t>(o.leaf, 1)), route(o.route), width(sbn4::algo::max(threads, 1u)) {}
    void need_scratch(uint64_t bytes) noexcept { peak = sbn4::algo::max(peak, at + bytes); }   // a callee's own takes
    // an upper bound of one leaf's bits of any part at k <= kmax (the constants, the factors and a(k) at kmax): cheap
    uint64_t term_bits(uint64_t kmax) const noexcept {
        const series_term &t = F.term;
        uint64_t best = 0;
        const unsigned cb[3] = {F.bits_cp, F.bits_cq, F.bits_cr};
        unsigned i = 0;
        for (const product *x : {&t.P, &t.Q, &t.R}) {
            uint64_t b = cb[i++] + (x == &t.P ? a_bits(t) : 0);
            for (unsigned j = 0; j < x->nf; ++j) {
                const u128 v = u128(x->f[j].alpha) * kmax + (x->f[j].beta > 0 ? uint64_t(x->f[j].beta) : 0);
                b += uint64_t(x->f[j].power) * (128 - (v >> 64 ? __builtin_clzll(uint64_t(v >> 64)) : 64 + __builtin_clzll(uint64_t(v) | 1)));
            }
            best = sbn4::algo::max(best, b);
        }
        return best;
    }

    limb *take(uint64_t limbs) noexcept {
        const uint64_t bytes = align64(limbs * 8);
        if (e) return static_cast<limb *>(e->stack.take(bytes, 64));
        at += bytes, peak = sbn4::algo::max(peak, at);
        return nullptr;
    }
    struct mark {
        frame::mark m;
        uint64_t at;
    };
    mark save() noexcept { return {e ? e->stack.save() : frame::mark{0}, at}; }
    void restore(mark k) noexcept {
        if (e) e->stack.rewind(k.m);
        at = k.at;
    }
    uint64_t room(part x, uint64_t a, uint64_t b) const noexcept { return series_exact_room(F, x, a, b, memo); }
};
// r[0 .. rn) += b[0 .. bn) and -= (bn <= rn): the carry or borrow out (on the caller)
inline limb add_short(limb *r, uint64_t rn, const limb *b, uint64_t bn) noexcept {
    const limb c = core::add_n(r, r, b, bn);
    return bn < rn ? core::add_1(r + bn, rn - bn, c) : c;
}
inline limb sub_short(limb *r, uint64_t rn, const limb *b, uint64_t bn) noexcept {
    const limb c = core::sub_n(r, r, b, bn);
    return bn < rn ? core::sub_1(r + bn, rn - bn, c) : c;
}
// The slots of a merge's products (program order): each product's shape bound is its operands' rooms.
struct merge_slots {
    plan::slot s[4];
};
// A leaf's parts at k as signed words, their powers of two folded in: false where one needs more than a word
struct word_leaf {
    limb t, d, u;
    uint32_t tn, dn, un;
};
// The cursor of a cancelling node's records (nullptr: not inside one; rec nullptr at the account).
struct cancel_cursor {
    const uint8_t *rec;
    uint32_t at;
};
// A serial subtree [a, b) halves at the term midpoint, so its level l has nodes of floor(len / 2^l) and
// ceil(len / 2^l) terms only; one bound per level serves them all (bsplit.md 3.5, libsbn v3's stage shape per depth).
// A level's rooms bound every node there: series_bits grows with the node's position and length (every factor and |a|
// grow with k), so the rightmost node of the longer length bounds the others' bits; the node holding the explicit first
// leaf (the leftmost, at begin) separately; the mantissa's exponent of two at least series_twos_min of the shorter
// length (exact series_exact_room for the root). The products' slots per level from those rooms.
constexpr unsigned max_levels = 64;
struct level {
    uint64_t room[3];
    plan::mul_need merge[4];   // the needs of its merges' products (their shapes: the next level's rooms)
    plan::mul_need leaf[4];    // of its leaf batches' (an accumulator in this level's rooms times one leaf)
    uint64_t hi;               // the longer of its two lengths
    uint8_t merges, batches;   // nodes of more than `leaf` terms here; of at most `leaf`
    uint8_t words;             // its batches on words (word_batch): every leaf part of the subtree a word, the rooms
                               // holding the batches' values with their powers of two
    uint64_t work[3];          // its batches' working limbs on exact integers (exact_batch: their powers of two in)
};
// A level table's storage: levels_of constructs the levels it fills (an array of max_levels default-constructed levels
// wrote 12 KB of product needs a serial subtree, bsplit.md 9.2 D)
struct level_table {
    alignas(level) unsigned char raw[sizeof(level) * max_levels];
    level *data() noexcept { return reinterpret_cast<level *>(raw); }
};
inline uint64_t level_lo(uint64_t len, unsigned l) noexcept { return sbn4::algo::max<uint64_t>(len >> l, 1); }
inline uint64_t level_hi(uint64_t len, unsigned l) noexcept { return (len >> l) + ((len & ((uint64_t(1) << l) - 1)) != 0); }

// v's trailing zeros into its exponent (an integer of the word batch into a value)
inline void strip_into(value &dst, const limb *p, uint64_t n, uint32_t neg) noexcept {
    while (n && !p[n - 1]) --n;
    if (!n) {
        dst.n = 0, dst.e2 = 0, dst.neg = 0;
        return;
    }
    uint64_t z = 0;
    while (!p[z]) ++z;
    const unsigned b = unsigned(__builtin_ctzll(p[z]));
    const uint64_t m = n - z;
    for (uint64_t i = 0; i < m; ++i) dst.p[i] = b ? (p[i + z] >> b) | (i + z + 1 < n ? p[i + z + 1] << (64 - b) : 0) : p[i + z];
    dst.n = m;
    while (dst.n && !dst.p[dst.n - 1]) --dst.n;
    dst.e2 = int64_t(64 * z + b), dst.neg = neg;
}

// series_positive_hyper's test, inline for the nodes (snode, the word batch)
inline bool positive_hyper(const series_facts &F) noexcept {
    const series_term &t = F.term;
    return F.kind == recipe::hyper && !t.P.sign0 && !t.P.sign1 && !t.Q.sign0 && !t.Q.sign1 && t.a_degree == 0 &&
           t.a_words < 2 && t.a[0] > 0 && !(t.first.present && t.first.t_negative);
}

// ---- the functions the engine's files call across one another ----

// (engine/values.cpp)
void add(value &r, const value &x, const value &y, const exec *e = nullptr) noexcept;
// (engine/values.cpp)
void copy(value &r, const value &x) noexcept;
// (engine/values.cpp)
void shifted_copy(limb *r, uint64_t n, const value &x, uint64_t s) noexcept;
// (engine/values.cpp)
void store_result(value &dst, const limb *r, uint64_t n, int64_t e2, uint32_t neg) noexcept;
// (engine/values.cpp)
int64_t top_bit(const value &v) noexcept;
// (engine/values.cpp)
void window_from(value &v, int64_t cut) noexcept;
// (leaf/values.cpp)
uint64_t constant_limbs(const product &x, limb *buf) noexcept;
// (leaf/values.cpp)
unsigned twos_of(const product &x) noexcept;
// (leaf/values.cpp)
void leaf_value(const series_term &t, const product &X, bool is_p, uint64_t k, value &v) noexcept;
// (leaf/values.cpp)
uint64_t leaf_room(const series_facts &F) noexcept;
// (leaf/values.cpp)
uint32_t word_mac(limb *r, uint64_t m, const limb *x, uint64_t xn, uint32_t xs, limb d, const limb *y, uint64_t yn,
                  uint32_t ys, limb w) noexcept;
// (engine/product.cpp)
uint64_t operand_room(operand o, const uint64_t *lr, const uint64_t *rr) noexcept;
// (engine/product.cpp)
plan::slot site(const ctx &c, uint64_t an, uint64_t bn) noexcept;
// (engine/product.cpp)
merge_slots slots_of(const ctx &c, const uint64_t *lr, const uint64_t *rr) noexcept;
// (engine/product.cpp)
void product(ctx &c, value &dst, uint64_t dst_room, const value &x, const value &y, const plan::slot &s) noexcept;
// (engine/merge.cpp)
void merge(ctx &c, const node_value &L, const node_value &R, uint64_t a, uint64_t mid, uint64_t b, unsigned need,
           node_value &out, const uint64_t *orooms, const merge_slots &S, bool fused = true, bool wide = false) noexcept;
// (engine/serial.cpp)
uint64_t level_room(const ctx &c, part x, uint64_t a, uint64_t b, uint64_t hi, uint64_t lo, bool root) noexcept;
// (engine/serial.cpp)
uint64_t store_room(const ctx &c, part x, uint64_t a, uint64_t b, uint64_t hi, uint64_t lo, bool root) noexcept;
// (engine/serial.cpp)
bool words_fit(const ctx &c, uint64_t b) noexcept;
// (engine/serial.cpp)
unsigned levels_of(const ctx &c, uint64_t a, uint64_t b, level *lv, bool slots, bool own = false,
                   const series_small *from = nullptr) noexcept;
// (engine/serial.cpp)
void serial_root(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out, bool own) noexcept;
// (leaf/words.cpp)
void word_batch(ctx &c, const uint64_t *rooms, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept;
// (leaf/exact.cpp)
uint64_t exact_constant(const struct product &x, limb *buf) noexcept;
// (leaf/exact.cpp)
void exact_batch(ctx &c, const uint64_t *work, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept;
// (leaf/diff.cpp)
[[gnu::noinline]] void diff_start(const ctx &c, diff_gen &g, uint64_t k0) noexcept;
// (leaf/diff.cpp)
void diff_open(ctx &c, uint64_t a, uint64_t b, diff_gen &g) noexcept;
// (leaf/batch.cpp)
void batch(ctx &c, const uint64_t *rooms, const merge_slots &S, uint64_t a, uint64_t b, unsigned need,
           node_value &out) noexcept;
// (engine/account.cpp)
double product_ns(const plan::tuning &tu, uint64_t an, uint64_t bn, unsigned threads) noexcept;
// (engine/account.cpp)
double merge_ns(const ctx &c, const uint64_t *lr, const uint64_t *rr, unsigned need, unsigned threads) noexcept;
// (engine/account.cpp)
double serial_ns(const ctx &c, uint64_t a, uint64_t b, unsigned need, unsigned threads) noexcept;
// (engine/tree.cpp)
void tree(ctx &c, uint64_t a, uint64_t b, unsigned need, node_value &out) noexcept;
// Prepare/teardown shared factored cancellation tables once across a tree or chain
struct fac_scope_state {
    fac_forms ff_local;
    fac_prog_table fpt_local;
    ctx::mark mk;
    const fac_forms *ff0;
    const fac_prog_table *fpt0;
    fac_prog_counts fpc0;
    uint32_t fnp0, fns0;
    uint64_t fmc0, fsp0, fmt0;
    bool active;
};
void fac_scope_open(ctx &c, uint64_t a, uint64_t b, uint64_t max_block_len, bool by_rule, fac_scope_state &st) noexcept;
void fac_scope_close(ctx &c, const fac_scope_state &st) noexcept;
// (engine/limited.cpp)
void chain(ctx &c, const uint64_t *cut, unsigned m, double bits, node_value &out) noexcept;

}  // namespace sbn4::series::engine
