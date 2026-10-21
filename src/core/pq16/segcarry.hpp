// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer-only segment carry, independent of the PQ16 execution path.
// Proof and codec obligations: bench/runs/2026-10-22_mt/codex/SEGCARRY-PROOF.md.
#pragma once
#include "common/check.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::core::pq16::segcarry {

using wide = unsigned __int128;
inline constexpr wide radix = wide(1) << 64;
inline constexpr wide carry_limit = 2 * radix - 1;
inline constexpr wide never = carry_limit + 1;
// A real zero-boundary q_chain has uint64 hi_lane7 and uint32 cin.
inline constexpr wide raw_high_limit = radix + (wide(1) << 32) - 2;

// base + [c >= threshold], on 0 <= c <= carry_limit.
// threshold == never explicitly represents a constant; threshold is never zero.
// This family has no identity map. Use an explicit initial carry for prefix().
struct transfer {
    wide base;
    wide threshold;
};

inline bool valid(transfer f) noexcept {
    return f.threshold >= 1 && f.threshold <= never && f.base <= carry_limit &&
           (f.threshold == never || f.base < carry_limit);
}

inline wide apply(transfer f, wide c) noexcept {
    SBN4_REQUIRE(valid(f) && c <= carry_limit, "segment carry transfer domain");
    return f.base + wide(c >= f.threshold);
}

// compose(after, before)(c) == after(before(c)). The result is a transfer,
// not a repairable segment: it has no original limbs or repair metadata.
inline transfer compose(transfer after, transfer before) noexcept {
    SBN4_REQUIRE(valid(after) && valid(before), "segment carry composition domain");
    const wide lo = apply(after, before.base);
    if (before.threshold == never || lo == apply(after, before.base + 1))
        return {lo, never};
    return {lo, before.threshold};
}

// Immutable after the producer finishes. words counts the COMPLETE logical
// segment, including words omitted by an output/tail store mask. At least two.
// first_non_ff is the first non-FF word at index >= 2, or words if all are FF.
struct segment {
    transfer carry;
    size_t words;
    uint64_t low[2];
    size_t first_non_ff;
    uint64_t non_ff_word;
};

class builder {
    size_t words_ = 0;
    uint64_t low_[2]{};
    size_t first_non_ff_ = SIZE_MAX;
    uint64_t non_ff_word_ = 0;

public:
    void append(uint64_t word) noexcept {
        SBN4_REQUIRE(words_ < SIZE_MAX, "segment carry length fits size_t");
        if (words_ < 2) low_[words_] = word;
        else if (first_non_ff_ == SIZE_MAX && word != UINT64_MAX) {
            first_non_ff_ = words_;
            non_ff_word_ = word;
        }
        ++words_;
    }

    void append(const uint64_t *p, size_t n) noexcept {
        SBN4_REQUIRE((p || !n) && n <= SIZE_MAX - words_, "segment carry input span");
        size_t i = 0;
        while (i < n && words_ < 2) append(p[i++]);
        while (i < n && first_non_ff_ == SIZE_MAX) append(p[i++]);
        // After the first non-FF high word, no subsequent value is needed.
        // Count the rest without a second full read pass over normal output.
        words_ += n - i;
    }

    // Caller proves S = U + high * radix^words for the unchanged zero-boundary
    // codec. high is hi_lane7 + cin, not cin alone; inject signed bias in prefix.
    segment finish(wide high) const noexcept {
        SBN4_REQUIRE(words_ >= 2 && high <= raw_high_limit, "segment carry raw summary domain");
        wide threshold = never;
        if (first_non_ff_ == SIZE_MAX) {
            // radix^2 - 1 - low128. Compare BEFORE increment: low128 == 0
            // would otherwise wrap to zero. No expression shifts by 128.
            const wide inverted = (wide(~low_[1]) << 64) | ~low_[0];
            if (inverted < carry_limit) threshold = inverted + 1;
        }
        return {{high, threshold}, words_, {low_[0], low_[1]},
                first_non_ff_ == SIZE_MAX ? words_ : first_non_ff_, non_ff_word_};
    }
};

inline segment summarize(const uint64_t *p, size_t n, wide high) noexcept {
    builder b;
    b.append(p, n);
    return b.finish(high);
}

// Store(index,value) writes only this segment's owned output/tail addresses.
// It must not throw. It may clip logical indices that have no actual storage;
// no destination reads are needed, and the immutable summary remains intact.
// The producer has already stored the provisional limbs. Only changed limbs
// are written. A full FF run can require O(words) writes, never a neighbour write.
template<class Store>
inline wide repair(const segment &s, wide c, Store &&store) noexcept {
    SBN4_REQUIRE(s.words >= 2 && s.first_non_ff >= 2 && s.first_non_ff <= s.words &&
                 valid(s.carry) && c <= carry_limit, "segment carry repair domain");
    if (!c) return s.carry.base;
    // The combined low-128 + c may have 129 bits. Each of these sums has
    // at most 65 bits; retain the carry instead of overflowing a wide sum.
    const wide t0 = wide(s.low[0]) + uint64_t(c);
    const wide t1 = wide(s.low[1]) + uint64_t(c >> 64) + (t0 >> 64);
    if (uint64_t(t0) != s.low[0]) store(size_t(0), uint64_t(t0));
    if (uint64_t(t1) != s.low[1]) store(size_t(1), uint64_t(t1));
    if (t1 >> 64) {
        for (size_t i = 2; i < s.first_non_ff; ++i) store(i, uint64_t(0));
        if (s.first_non_ff < s.words) store(s.first_non_ff, s.non_ff_word + 1);
    }
    return apply(s.carry, c);
}

inline wide repair(uint64_t *p, const segment &s, wide c) noexcept {
    SBN4_REQUIRE(p, "segment carry output span");
    return repair(s, c, [p](size_t i, uint64_t word) noexcept { p[i] = word; });
}

// Exclusive incoming carries. Segments and incoming must not overlap. There
// is no allocation and no implicit identity transfer, including at count == 0.
// Finish each front separately, then preserve the original front closure.
inline wide prefix(const segment *segments, size_t count, wide initial, wide *incoming) noexcept {
    SBN4_REQUIRE(initial <= carry_limit && (!count || (segments && incoming)), "segment carry prefix spans");
    wide c = initial;
    for (size_t i = 0; i < count; ++i) {
        incoming[i] = c;
        c = apply(segments[i].carry, c);
    }
    return c;
}

} // namespace sbn4::core::pq16::segcarry
