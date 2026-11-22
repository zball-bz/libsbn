// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's plan (series/plan.hpp).
#include "series/plan.hpp"
#include "common/query_count.hpp"
#include "common/check.hpp"
#include "common/algo.hpp"
namespace sbn4::series {
namespace {

status unsupported_terms() noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = series_limit_terms;
    return s;
}
status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}

// the chain's precision: half of the error to it, half to the tail
double chain_bits(const series_plan &p) noexcept { return p.bits + 1; }

uint64_t exact_limbs(const series_facts &F, uint64_t a, uint64_t b, bounds_memo *mm) noexcept {
    return sbn4::algo::max(series_exact_room(F, part::t, a, b, mm), series_exact_room(F, part::d, a, b, mm));
}

// The end of the block from a (series/plan.hpp): the exact suffix where it holds, else the least m whose exact values
// reach block_fraction of the words kept at m and the floor (monotone in m: the values grow, the words fall).
uint64_t block_end(const series_plan &p, uint64_t a, bounds_memo *mm) noexcept {
    const series_facts &F = p.F;
    const double cb = chain_bits(p);
    if (p.sw.exact_suffix) {
        const uint64_t w = series_kept_words(F, cb, a, 1, mm);
        if (w == UINT64_MAX || exact_limbs(F, a, p.end, mm) + 1 <= w) return p.end;
    }
    auto enough = [&](uint64_t m) {
        const uint64_t w = series_kept_words(F, cb, m, 1, mm);
        const double kept = w == UINT64_MAX ? 1e300 : double(w);
        return double(exact_limbs(F, a, m, mm)) >= sbn4::algo::max(p.sw.block_fraction * kept, double(p.block_floor));
    };
    if (!enough(p.end)) return p.end;
    uint64_t lo = a + 1, hi = p.end;
    while (lo < hi) {
        const uint64_t m = lo + (hi - lo) / 2;
        if (enough(m)) hi = m;
        else lo = m + 1;
    }
    return lo;
}

// the blocks by the rule into cut (when given; series_max_blocks + 1 entries): their count, or past the limit
// series_max_blocks + 1
unsigned blocks_of(const series_plan &p, uint64_t *cut, bounds_memo *mm = nullptr) noexcept {
    uint64_t a = p.F.term.begin;
    unsigned m = 0;
    if (cut) cut[0] = a;
    while (a < p.end) {
        a = block_end(p, a, mm);
        if (++m > series_max_blocks) return m;
        if (cut) cut[m] = a;
    }
    return m;
}

// the quote, the rooms and the estimate of the plan's blocks (the estimate from the account's own decisions)
void quote(series_plan &p, const uint64_t *cut, bounds_memo *mm, status *beyond) noexcept {
    const unsigned m = p.blocks;
    const double cb = chain_bits(p);
    uint64_t stack = 0;
    double ns = 0;
    p.frame_bytes =
        (m + 1) * 8 + 128 + series_limited_bytes(p.F, cut, m, cb, p.sw.tree, p.threads, &stack, &ns, mm, &p.small, beyond);
    p.worker_stack_bytes = stack;
    p.n_room = p.d_room = series_limited_room(p.F, cut, m, cb, mm);
    // one block whose levels the account recorded: the chain's room and the block's truncation (series_chain's, m = 1)
    if (m == 1 && (p.small.on & 2)) {
        p.small.chain_room = p.n_room;
        const uint64_t kept = series_kept_words(p.F, cb, cut[0], 1, mm);
        p.small.chain_words = sbn4::algo::min(kept, series_exact_room(p.F, part::t, cut[0], cut[1], mm));
        p.small.chain_words_d = sbn4::algo::min(kept, series_exact_room(p.F, part::d, cut[0], cut[1], mm));
        p.small.on = 1;
    } else {
        p.small = series_small{};
    }
    p.ns = ns;
}

}  // namespace

status series_query(const series_facts &F, double bits, const series_limits &lim, const series_switches &sw,
                    series_plan &p) noexcept {
    SBN4_COUNT_QUERY(series);
    reset_value(p);
    p.F = F, p.sw = sw, p.bits = bits, p.threads = sbn4::algo::max(lim.threads, 1u);
    if (!(bits > 0) || bits > double(uint64_t(1) << 50)) return unsupported_terms();
    bounds_memo memo;   // the node bounds and tails the terms, the ladder's steps and their accounts ask for again
    p.end = series_terms(F, chain_bits(p), &memo);
    if (!p.end) return unsupported_terms();
    p.end = sbn4::algo::max(p.end, F.term.begin + 1);
    if (!p.sw.tree.leaf) p.sw.tree.leaf = series_auto_leaf(F, p.end, p.sw.tree.words, bits, sw.leaf_rule);
    // the ladder within the memory limit: the switches as given, then half blocks, then no forks, then both
    // (bsplit.md 4.2's memory allowance: the faster plan where the memory holds it; 2026-11-02 at 10^7 digits half
    // blocks took 16-37 % less and 2-8 % longer on 8 ranks, no forks a quarter less on 8 ranks and 3.6-3.9x longer)
    uint64_t cut[series_max_blocks + 1];
    const double fractions[2] = {sw.block_fraction, sbn4::algo::min(double(sw.block_fraction), 0.5)};
    const uint8_t forks[2] = {sw.tree.forks, 0};
    uint64_t least = UINT64_MAX;
    for (unsigned step = 0; step < 4; ++step) {
        p.sw.block_fraction = fractions[step & 1], p.sw.tree.forks = forks[step >> 1];
        if (step && p.sw.block_fraction == fractions[(step - 1) & 1] && p.sw.tree.forks == forks[(step - 1) >> 1]) continue;
        p.block_floor = sbn4::algo::max<uint64_t>(sw.block_min_limbs * p.threads, 1);
        unsigned m;
        while ((m = blocks_of(p, cut, &memo)) > series_max_blocks) p.block_floor *= 2;   // (cut: written to the limit)
        p.blocks = m;
        status beyond = ok_status();   // a product past the L tier (plan::mul_rule)
        quote(p, cut, &memo, &beyond);
        if (!beyond.ok()) return beyond;
        least = sbn4::algo::min(least, p.frame_bytes);
        if (!lim.memory_bytes || p.frame_bytes <= lim.memory_bytes) return ok_status();
    }
    return insufficient(least, lim.memory_bytes);
}

void series_blocks(const series_plan &p, uint64_t *cut) noexcept {
    const unsigned m = blocks_of(p, cut);
    SBN4_INVARIANT(m == p.blocks, "series: the plan's blocks by its rule");
}

void series_execute(const series_plan &p, const exec &e, value &n, value &d) noexcept {
    SBN4_EXECUTION_SCOPE();
    frame_scope scope(e.stack);
    const exec x{e.stack, p.threads > 1 ? team_part(e.team, 0, p.threads) : team_view{}};
    uint64_t *cut = e.stack.take<uint64_t>(p.blocks + 1);
    if (p.blocks == 1) cut[0] = p.F.term.begin, cut[1] = p.end;   // (the rule's one block, without its search)
    else series_blocks(p, cut);
    node_value out{};
    out.t = n, out.d = d;
    series_limited(p.F, cut, p.blocks, chain_bits(p), p.sw.tree, x, out, &p.small);
    n = out.t, d = out.d;
}

}  // namespace sbn4::series
